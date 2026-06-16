""" ImageNet Training Script

This is intended to be a lean and easily modifiable ImageNet training script that reproduces ImageNet
training results with some of the latest networks and training techniques. It favours canonical PyTorch
and standard Python style over trying to be able to 'do it all.' That said, it offers quite a few speed
and training result improvements over the usual PyTorch example scripts. Repurpose as you see fit.

This script was started from an early version of the PyTorch ImageNet example
(https://github.com/pytorch/examples/tree/master/imagenet)

NVIDIA CUDA specific speedups adopted from NVIDIA Apex examplesf
(https://github.com/NVIDIA/apex/tree/master/examples/imagenet)

Hacked together by / Copyright 2023 Ross Wightman (https://github.com/rwightman)

python mamba2vision/train.py \
  --preprocess-root ./adni1/preprocess \
  --class 3 \
  --write-scan-splits-json ./adni1/preprocess/scan_splits_70_15_15.json

# 4-class: CN / EMCI / LMCI / AD
python mamba2vision/train.py \
  --preprocess-root ./adni1/preprocess \
  --class 4 \
  --write-scan-splits-json ./adni1/preprocess/scan_splits_70_15_15_4class.json


python mamba2vision/train.py \
  --preprocess-root ./adni1/preprocess \
  --scan-splits-json ./adni1/preprocess/scan_splits_70_15_15.json \
  --preprocess-view axial \
  --preprocess-tissue gm \
  --val-split val \
  --model mamba2vision_T2 \
  --num-classes 3 \
  --class-map ./mamba2vision/class_map3.txt \
  --input-size 3 224 224 \
  --batch-size 72 \
  --validation-batch-size 52 \
  --lr 1e-4 \
  --warmup-epochs 10 \
  --epochs 500 \
  --amp \
  --workers 4 \
  --class-weight effective \
  --tag 3class_axial_gm \
  --crop-pct 1.0


python mamba2vision/train.py \
  --triview \
  --preprocess-root ./adni1/preprocess,./adni2/preprocess,./adni3/preprocess \
  --scan-splits-json ./adni123/preprocess/scan_splits_4class_adni123_70_15_15_lastcn_emci_lmci_ad.json \
  --preprocess-tissue gm \
  --view-names axial,oblique_coronal,sagittal \
  --model htfv_mamba2_vision_t2 \
  --num-classes 4 \
  --class 4 \
  --input-size 3 224 224 \
  --batch-size 12 \
  --validation-batch-size 8 \
  --encoder-chunk-size 4 \
  --axial-ckpt ../output/train/cn_emci_lmci_ad_axial_gm/20260601-140559-mamba2vision_T2-224/model_best.pth.tar \
  --oblique-ckpt ../output/train/cn_emci_lmci_ad_oblique_coronal_gm/20260602-011253-mamba2vision_T2-224/model_best.pth.tar \
  --sagittal-ckpt ../output/train/cn_emci_lmci_ad_sagittal_gm/20260602-043725-mamba2vision_T2-224/model_best.pth.tar \
  --freeze-htfv-encoders \
  --lr 5e-4 \
  --warmup-epochs 5 \
  --epochs 150 \
  --amp \
  --workers 4 \
  --crop-pct 1.0 \
  --val-split val \
  --tag 4class_htfv_gm_frozen \
  --slice-fea-mode mamba2 \
  --slice-mamba2-depth 2

"""
import argparse
import csv
import time
import yaml
import os
import logging
import re
from collections import OrderedDict, Counter, defaultdict
from contextlib import contextmanager, suppress
from datetime import datetime
from functools import partial
import numpy as np
import torch
import torch.nn as nn
import torchvision.utils
from torch.nn.parallel import DistributedDataParallel as NativeDDP

from timm.data import ImageDataset, create_dataset, create_loader, resolve_data_config, Mixup, FastCollateMixup, AugMixDataset
from timm.models import safe_model_name, resume_checkpoint, load_checkpoint, model_parameters
from timm import utils
from timm.loss import JsdCrossEntropy, BinaryCrossEntropy, SoftTargetCrossEntropy, BinaryCrossEntropy,\
    LabelSmoothingCrossEntropy
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import *
from timm.utils import ApexScaler, NativeScaler
from timm.utils.misc import natural_key
from scheduler.scheduler_factory import create_scheduler
import shutil
from utils.datasets import imagenet_lmdb_dataset
from tensorboard import TensorboardLogger


class OrdinalCrossEntropy(nn.Module):
    """
    Cost-sensitive CrossEntropy with ordinal distance penalty.
    
    For AD progression (CN→EMCI→LMCI→AD), misclassifying CN as AD is worse
    than CN as EMCI. Penalty scales exponentially with ordinal distance.
    
    Loss = CE(logits, target) + alpha_penalty * distance_weight
    
    Implemented as: soft-label smoothing toward neighbors proportional to 
    ordinal distance, with harder penalty on far-off classes.
    
    Alternative (simpler, more effective): multiply per-sample CE loss by 
    a cost factor based on the predicted vs true ordinal distance.
    """
    
    def __init__(self, num_classes=4, alpha=1.5, class_weight=None, beta=1.0):
        """
        Args:
            num_classes: Number of ordinal classes (ordered 0→num_classes-1).
            alpha: Exponential scaling for distance penalty.
                   cost(true, pred) = |true - pred|^alpha
            class_weight: Optional per-class weight tensor (from effective num).
            beta: Weight of the expected-cost ordinal term added to CE.
        """
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta

        # Build cost matrix: cost[i][j] = |i - j|^alpha, normalized per row
        cost = torch.zeros(num_classes, num_classes)
        for i in range(num_classes):
            for j in range(num_classes):
                cost[i, j] = abs(i - j) ** alpha
        row_max = cost.max(dim=1, keepdim=True).values
        row_max[row_max == 0] = 1.0
        cost = cost / row_max
        self.register_buffer('cost_matrix', cost)

        # Standard CE with class weight
        self.ce = nn.CrossEntropyLoss(weight=class_weight, reduction='none')

    def forward(self, logits, target):
        """
        Args:
            logits: (B, C) raw model output
            target: (B,) integer class labels
        """
        # Ensure float32 for loss computation (AMP may pass fp16)
        logits = logits.float()

        # Standard per-sample weighted CE loss.
        # nn.CrossEntropyLoss(weight=w, reduction='none') returns
        #   ce_i = w[target_i] * (-log softmax(logits_i)[target_i])
        # so the minority class already gets a larger CE contribution.
        ce_loss = self.ce(logits, target)  # (B,)

        # EXPECTED ordinal cost using SOFT probabilities (DIFFERENTIABLE).
        # Unlike argmax (which has no gradient), softmax lets the penalty
        # push probability mass away from high-cost (far-off) classes.
        #   expected_cost_i = sum_j softmax(logits_i)[j] * cost[target_i, j]
        probs = torch.softmax(logits, dim=1)        # (B, C)
        cost_rows = self.cost_matrix[target]        # (B, C): cost of each pred given true class
        expected_cost = (probs * cost_rows).sum(dim=1)  # (B,) — differentiable

        # Weight the ordinal penalty by the SAME per-class weight as CE.
        # Without this, ignoring a weak/minority class (MCI / LMCI) is only
        # punished through CE; here BOTH terms grow for the weak class, so the
        # model cannot quietly drop it to lower the average loss.
        if self.ce.weight is not None:
            expected_cost = expected_cost * self.ce.weight[target]  # (B,)

        # CE + beta * (class-weighted) expected_ordinal_cost
        # Gradient flows through expected_cost → model learns to avoid
        # far-off (clinically severe) misclassifications.
        weighted_loss = ce_loss + self.beta * expected_cost

        return weighted_loss.mean()

import models  # noqa: F401 — register custom architectures
from models import create_model

try:
    from apex import amp
    from apex.parallel import DistributedDataParallel as ApexDDP
    from apex.parallel import convert_syncbn_model

    has_apex = True
except ImportError:
    has_apex = False

has_native_amp = False
try:
    if hasattr(torch, 'amp') and callable(getattr(torch.amp, 'autocast', None)):
        has_native_amp = True
    elif getattr(torch.cuda.amp, 'autocast', None) is not None:
        has_native_amp = True
except AttributeError:
    pass


@contextmanager
def _null_autocast(*_args, **_kwargs):
    yield


def _native_amp_autocast_class():
    """Giống timm gốc: torch.cuda.amp.autocast + with amp_autocast(dtype=...)."""
    if hasattr(torch, 'amp') and callable(getattr(torch.amp, 'autocast', None)):
        return partial(torch.amp.autocast, 'cuda')
    return torch.cuda.amp.autocast

try:
    import wandb
    has_wandb = True
except ImportError:
    has_wandb = False

try:
    from functorch.compile import memory_efficient_fusion
    has_functorch = True
except ImportError as e:
    has_functorch = False

torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('train')
DEFAULT_FUSION_SLICE_INDICES = ",".join(str(i) for i in range(20))
config_parser = parser = argparse.ArgumentParser(description='Training Config', add_help=False)
parser.add_argument('-c', '--config', default='', type=str, metavar='FILE',
                    help='YAML config file specifying default arguments')


parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')

# Dataset parameters
group = parser.add_argument_group('Dataset parameters')
# Keep this argument outside of the dataset group because it is positional.
parser.add_argument('--data_dir', metavar='DIR',
                    help='path to dataset')
group.add_argument('--dataset', '-d', metavar='NAME', default='',
                    help='dataset type (default: ImageFolder/ImageTar if empty)')
group.add_argument('--train-split', metavar='NAME', default='train',
                    help='dataset train split (default: train)')
group.add_argument('--val-split', metavar='NAME', default='validation',
                    help='dataset validation split (default: validation)')
group.add_argument('--dataset-download', action='store_true', default=False,
                    help='Allow download of dataset for torch/ and tfds/ datasets that support it.')
group.add_argument('--class-map', default='', type=str, metavar='FILENAME',
                    help='path to class to idx mapping file (default: "")')
parser.add_argument('--tag', default='exp', type=str, metavar='TAG')
# Model parameters
group = parser.add_argument_group('Model parameters')
group.add_argument('--model', default='gc_vit_tiny', type=str, metavar='MODEL',
                    help='Name of model to train (default: "gc_vit_tiny"')
group.add_argument('--pretrained', action='store_true', default=False,
                    help='Start with pretrained version of specified network (if avail)')
group.add_argument('--initial-checkpoint', default='', type=str, metavar='PATH',
                    help='Initialize model from this checkpoint (default: none)')
group.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='Resume full model and optimizer state from checkpoint (default: none)')
group.add_argument('--loadcheckpoint', default='', type=str, metavar='PATH',
                    help='Resume full model and optimizer state from checkpoint (default: none)')
group.add_argument('--no-resume-opt', action='store_true', default=False,
                    help='prevent resume of optimizer state when resuming model')
group.add_argument('--num-classes', type=int, default=None, metavar='N',
                    help='number of label classes (Model default if None)')
group.add_argument('--gp', default=None, type=str, metavar='POOL',
                    help='Global pool type, one of (fast, avg, max, avgmax, avgmaxc). Model default if None.')
group.add_argument('--img-size', type=int, default=None, metavar='N',
                    help='Image patch size (default: None => model default)')
group.add_argument('--input-size', default=None, nargs=3, type=int,
                    metavar='N N N', help='Input all image dimensions (d h w, e.g. --input-size 3 224 224), uses model default if empty')
group.add_argument('--crop-pct', default=0.875, type=float,
                    metavar='N', help='Input image center crop percent (for validation only)')
group.add_argument('--mean', type=float, nargs='+', default=None, metavar='MEAN',
                    help='Override mean pixel value of dataset')
group.add_argument('--std', type=float, nargs='+', default=None, metavar='STD',
                    help='Override std deviation of dataset')
group.add_argument('--interpolation', default='', type=str, metavar='NAME',
                    help='Image resize interpolation type (overrides model)')
group.add_argument('-b', '--batch-size', type=int, default=128, metavar='N',
                    help='Input batch size for training (default: 128)')
group.add_argument('-vb', '--validation-batch-size', type=int, default=None, metavar='N',
                    help='Validation batch size override (default: None)')
group.add_argument('--channels-last', action='store_true', default=False,
                    help='Use channels_last memory layout')
scripting_group = group.add_mutually_exclusive_group()
scripting_group.add_argument('--torchscript', dest='torchscript', action='store_true',
                    help='torch.jit.script the full model')
scripting_group.add_argument('--aot-autograd', default=False, action='store_true',
                    help="Enable AOT Autograd support. (It's recommended to use this option with `--fuser nvfuser` together)")
group.add_argument('--fuser', default='', type=str,
                    help="Select jit fuser. One of ('', 'te', 'old', 'nvfuser')")
group.add_argument('--grad-checkpointing', action='store_true', default=False,
                    help='Enable gradient checkpointing through model blocks/stages')

# Optimizer parameters
group = parser.add_argument_group('Optimizer parameters')
group.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                    help='Optimizer (default: "sgd"')
group.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON',
                    help='Optimizer Epsilon (default: 1e-8, use opt default)')
group.add_argument('--opt-betas', default=[0.9, 0.999], type=float, nargs='+', metavar='BETA',
                    help='Optimizer Betas (default: None, use opt default)')
group.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='Optimizer momentum (default: 0.9)')
group.add_argument('--weight-decay', type=float, default=0.05,
                    help='weight decay (default: 0.05)')
group.add_argument('--clip-grad', type=float, default=5.0, metavar='NORM',
                    help='Clip gradient norm (default: 5.0, no clipping)')
group.add_argument('--clip-mode', type=str, default='norm',
                    help='Gradient clipping mode. One of ("norm", "value", "agc")')
group.add_argument('--layer-decay', type=float, default=None,
                    help='layer-wise learning rate decay (default: None)')

# Learning rate schedule parameters
group = parser.add_argument_group('Learning rate schedule parameters')
group.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER',
                    help='LR scheduler (default: "step"')
parser.add_argument('--lr-ep', action='store_true', default=False,
                        help='using the epoch-based scheduler')
group.add_argument('--lr', type=float, default=1e-3, metavar='LR',
                    help='learning rate (default: 1e-3)')
group.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct',
                    help='learning rate noise on/off epoch percentages')
group.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT',
                    help='learning rate noise limit percent (default: 0.67)')
group.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV',
                    help='learning rate noise std-dev (default: 1.0)')
group.add_argument('--lr-cycle-mul', type=float, default=1.0, metavar='MULT',
                    help='learning rate cycle len multiplier (default: 1.0)')
group.add_argument('--lr-cycle-decay', type=float, default=1.0, metavar='MULT',
                    help='amount to decay each learning rate cycle (default: 0.5)')
group.add_argument('--lr-cycle-limit', type=int, default=1, metavar='N',
                    help='learning rate cycle limit, cycles enabled if > 1')
group.add_argument('--lr-k-decay', type=float, default=1.0,
                    help='learning rate k-decay for cosine/poly (default: 1.0)')
group.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR',
                    help='warmup learning rate (default: 1e-6)')
group.add_argument('--min-lr', type=float, default=5e-6, metavar='LR',
                    help='lower lr bound for cyclic schedulers that hit 0 (5e-6)')
group.add_argument('--epochs', type=int, default=310, metavar='N',
                    help='number of epochs to train (default: 310)')
group.add_argument('--epoch-repeats', type=float, default=0., metavar='N',
                    help='epoch repeat multiplier (number of times to repeat dataset epoch per train epoch).')
group.add_argument('--start-epoch', default=None, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
group.add_argument('--decay-milestones', default=[30, 60], type=int, nargs='+', metavar="MILESTONES",
                    help='list of decay epoch indices for multistep lr. must be increasing')
group.add_argument('--decay-epochs', type=float, default=100, metavar='N',
                    help='epoch interval to decay LR')
group.add_argument('--warmup-epochs', type=int, default=20, metavar='N',
                    help='epochs to warmup LR, if scheduler supports')
group.add_argument('--cooldown-epochs', type=int, default=10, metavar='N',
                    help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
group.add_argument('--patience-epochs', type=int, default=10, metavar='N',
                    help='patience epochs for Plateau LR scheduler (default: 10')
group.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE',
                    help='LR decay rate (default: 0.1)')

# Augmentation & regularization parameters
group = parser.add_argument_group('Augmentation and regularization parameters')
group.add_argument('--no-aug', action='store_true', default=False,
                    help='Disable all training augmentation, override other train aug args')
group.add_argument('--scale', type=float, nargs='+', default=[0.08, 1.0], metavar='PCT',
                    help='Random resize scale (default: 0.08 1.0)')
group.add_argument('--ratio', type=float, nargs='+', default=[3./4., 4./3.], metavar='RATIO',
                    help='Random resize aspect ratio (default: 0.75 1.33)')
group.add_argument('--hflip', type=float, default=0.5,
                    help='Horizontal flip training aug probability')
group.add_argument('--vflip', type=float, default=0.,
                    help='Vertical flip training aug probability')
group.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT',
                    help='Color jitter factor (default: 0.4)')
group.add_argument('--aa', type=str, default="rand-m9-mstd0.5-inc1", metavar='NAME',
                    help='Use AutoAugment policy. "v0" or "original". (default: None)'),
group.add_argument('--aug-repeats', type=float, default=0,
                    help='Number of augmentation repetitions (distributed training only) (default: 0)')
group.add_argument('--aug-splits', type=int, default=0,
                    help='Number of augmentation splits (default: 0, valid: 0 or >=2)')
group.add_argument('--jsd-loss', action='store_true', default=False,
                    help='Enable Jensen-Shannon Divergence + CE loss. Use with `--aug-splits`.')
group.add_argument('--bce-loss', action='store_true', default=False,
                    help='Enable BCE loss w/ Mixup/CutMix use.')
group.add_argument('--bce-target-thresh', type=float, default=None,
                    help='Threshold for binarizing softened BCE targets (default: None, disabled)')
group.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                    help='Random erase prob (default: 0.25)')
group.add_argument('--remode', type=str, default='pixel',
                    help='Random erase mode (default: "pixel")')
group.add_argument('--recount', type=int, default=1,
                    help='Random erase count (default: 1)')
group.add_argument('--resplit', action='store_true', default=False,
                    help='Do not random erase first (clean) augmentation split')
group.add_argument('--mixup', type=float, default=0,
                    help='Mixup alpha; enabled only if > 0 (default: 0 = off).')
group.add_argument('--cutmix', type=float, default=0,
                    help='CutMix alpha; enabled only if > 0 (default: 0 = off).')
group.add_argument('--cutmix-minmax', type=float, nargs='+', default=None,
                    help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
group.add_argument('--mixup-prob', type=float, default=1.0,
                    help='Probability of performing mixup or cutmix when either/both is enabled')
group.add_argument('--mixup-switch-prob', type=float, default=0.5,
                    help='Probability of switching to cutmix when both mixup and cutmix enabled')
group.add_argument('--mixup-mode', type=str, default='batch',
                    help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')
group.add_argument('--mixup-off-epoch', default=0, type=int, metavar='N',
                    help='Turn off mixup after this epoch, disabled if 0 (default: 0)')
group.add_argument('--smoothing', type=float, default=0.1,
                    help='Label smoothing (default: 0.1)')
group.add_argument(
    '--class-weight', default='none',
    choices=('none', 'inverse', 'subject', 'subject-sqrt', 'effective'),
    help='Weighted CE: inverse=theo PNG/lát; subject=theo BN unique (inverse freq); '
         'subject-sqrt=nhẹ hơn; effective=effective-num-samples (Cui et al.). '
         'Khi train PNG đã cân bằng, dùng none — subject thường downweight MCI.',
)
group.add_argument(
    '--class-weight-beta', type=float, default=0.999,
    help='Beta cho --class-weight effective (default 0.999).',
)
group.add_argument(
    '--ordinal-loss', action='store_true', default=False,
    help='Use ordinal-aware cost-sensitive loss. Penalizes predictions far from true class '
         'on the disease progression scale (CN→EMCI→LMCI→AD). Combines with --class-weight.',
)
group.add_argument(
    '--ordinal-alpha', type=float, default=1.5,
    help='Exponential scaling for ordinal distance penalty (default 1.5). '
         'Higher = more aggressive penalty for distant misclassification.',
)
group.add_argument(
    '--ordinal-beta', type=float, default=1.0,
    help='Weight of the (differentiable) expected-ordinal-cost term added to CE '
         '(default 1.0). Higher = stronger pressure to avoid far-off misclassification.',
)
group = parser.add_argument_group('HTFV tri-view (holdout)')
group.add_argument(
    '--triview', action='store_true',
    help='Train HTFVMamba2Vision: 3 view × S lát/scan. Dùng --preprocess-root + --scan-splits-json '
         'hoặc layout ImageFolder + --holdout-splits-json.',
)
group.add_argument(
    '--holdout-splits-json', default='',
    help='JSON holdout (train/val/test subject IDs), vd holdout_splits_AD_CN_MCI.json',
)
group.add_argument(
    '--view-names', default='axial,oblique_coronal_30,sagittal',
    help='Logical view names (comma-separated).',
)
group.add_argument(
    '--view-dirs', default='',
    help='Map view→folder on disk, vd axial:axial,oblique_coronal_30:coronal-30,sagittal:satigal',
)
group.add_argument(
    '--fusion-slice-indices', default=DEFAULT_FUSION_SLICE_INDICES,
    help='Chỉ số lát _00.._19 trong preprocess/raw (HTFV: S lát/view, mặc định 20 lát).',
)
group.add_argument('--encoder-chunk-size', type=int, default=4,
                    help='HTFV: encode bao nhiêu lát/lần để tiết kiệm VRAM (default 4).')
group.add_argument('--axial-ckpt', default='', help='Optional init encoder_axial từ mamba2vision_T2 checkpoint')
group.add_argument('--oblique-ckpt', default='', help='Optional init encoder_oblique')
group.add_argument('--sagittal-ckpt', default='', help='Optional init encoder_sagittal')
group.add_argument(
    '--freeze-htfv-encoders', action='store_true',
    help='Đóng băng 3 encoder (mặc định: train full model kể cả backbone).',
)
group.add_argument(
    '--slice-fea-mode', default='mamba2', choices=['mamba2', 'hba', 'legacy'],
    help='Slice FEA module: mamba2=SliceMamba2FEA (bidirectional Mamba2 scan along slices), '
         'hba=FiveSliceFEA (original HBA+concat), legacy=SliceMambaFEA (GAP+Mamba2+HBA). Default: mamba2.',
)
group.add_argument(
    '--slice-mamba2-depth', type=int, default=2,
    help='Depth (number of Mamba2 blocks) in SliceMamba2FEA (default: 2).',
)
group.add_argument(
    '--slice-mamba2-bidirectional', action='store_true', default=True,
    help='Use bidirectional scan in SliceMamba2FEA (default: True).',
)
group.add_argument(
    '--no-slice-mamba2-bidirectional', dest='slice_mamba2_bidirectional', action='store_false',
    help='Disable bidirectional scan in SliceMamba2FEA (use unidirectional only).',
)
group = parser.add_argument_group('Preprocess raw (adni1/preprocess)')
group.add_argument(
    '--preprocess-root', default='',
    help='Một hoặc nhiều preprocess root, cách nhau bởi dấu phẩy '
         '(vd. ./adni1/preprocess,./adni2/preprocess,./adni3/preprocess). Cần --scan-splits-json.',
)
group.add_argument(
    '--preprocess-view', default='axial',
    help='View folder: axial, oblique_coronal_hippo, sagittal, …, or "all" for 12-class multi-view (default: axial).',
)
group.add_argument(
    '--multiview-views', default='',
    help='12-class mode only: comma-separated view keys '
         '(default: axial,oblique_coronal_hippo,sagittal). '
         'Use with --preprocess-view all --num-classes 12.',
)
group.add_argument(
    '--preprocess-tissue', default='rgb',
    choices=['rgb', 'gm', 'wm', 'csf', 'overlay', 'concat6ch'],
    help='Input PNG: rgb=00.png, gm=00_gm.png, overlay=ghép rgb+gm (3ch), concat6ch=stack rgb+gm (6ch).',
)
group.add_argument(
    '--overlay-tissue', default='gm', choices=['gm', 'wm', 'csf'],
    help='Map mô khi --preprocess-tissue overlay (default: gm → 00_gm.png).',
)
group.add_argument(
    '--overlay-mode', default='multiply', choices=['multiply', 'blend'],
    help='multiply=rgb*(1-α+α*gm) (paper-style); blend=alpha blend rgb+gm.',
)
group.add_argument(
    '--overlay-alpha', type=float, default=0.4,
    help='Trọng số map mô trong overlay (0=chỉ rgb, 1=chỉ gm với blend).',
)
group.add_argument(
    '--scan-splits-json', default='',
    help='JSON train/val/test (rel_path_scan, vd. scan_splits_70_15_15.json).',
)
group.add_argument(
    '--write-scan-splits-json', default='',
    metavar='PATH',
    help='Tạo JSON split scan ngẫu nhiên 70/15/15 rồi thoát (cần --preprocess-root). Lọc label theo --class.',
)
group.add_argument(
    '--class', dest='clinical_class', type=int, default=3, choices=[2, 3, 4, 5],
    help='5=CN/EMCI/MCI/LMCI/AD; 3=CN/MCI/AD; 4=CN/EMCI/LMCI/AD; 2=binary (cần --binary-task).',
)
group.add_argument(
    '--binary-task', dest='binary_task', default='',
    choices=['', 'cn_mci', 'cn_ad', 'mci_ad', 'emci_lmci'],
    help='Binary 2-class: cn_mci (CN/MCI), cn_ad (CN/AD), mci_ad (MCI/AD), emci_lmci (EMCI/LMCI). Label CSV 1-1, không gộp.',
)
group.add_argument(
    '--preprocessing-log', default='',
    help='CSV log (mặc định: {preprocess-root}/preprocessing_log.csv).',
)
group.add_argument(
    '--last-cn', action='store_true', default=False,
    help='Khi --write-scan-splits-json: mỗi subject CN chỉ giữ scan mới nhất (giảm lệch CN).',
)
group.add_argument(
    '--balance-cn', default='', type=str, metavar='LABEL',
    help='Cân bằng CN với label chỉ định (vd. EMCI) bằng cách thêm scan đầu tiên của CN subjects. '
         'Dùng kết hợp với --last-cn: last_cn giữ scan cuối, balance-cn thêm scan đầu nếu CN < target.',
)
group = parser.add_argument_group('Volume (multi-slice) training')
group.add_argument(
    '--volume-slices', action='store_true',
    help='Một sample = S lát liên tiếp / scan; model mamba2vision_volume_* (Conv3d + fused Mamba).',
)
group.add_argument('--num-slices', type=int, default=8, help='Số lát / volume (default 8 → slices 08–15).')
group.add_argument(
    '--slice-indices', default='',
    help='Chỉ số lát trong tên file _XX (vd. 8,9,10,11,12,13,14,15). Mặc định: 08–15.',
)
group.add_argument('--train-interpolation', type=str, default='random',
                    help='Training interpolation (random, bilinear, bicubic default: "random")')
group.add_argument('--drop-rate', type=float, default=0.0, metavar='PCT',
                    help='Dropout rate (default: 0.)')
group.add_argument('--drop-connect', type=float, default=None, metavar='PCT',
                    help='Drop connect rate, DEPRECATED, use drop-path (default: None)')
group.add_argument('--drop-path', type=float, default=None, metavar='PCT',
                    help='Drop path rate (default: None)')
group.add_argument('--drop-block', type=float, default=None, metavar='PCT',
                    help='Drop block rate (default: None)')
group.add_argument('--attn-drop-rate', type=float, default=0.0, metavar='PCT',
                    help='Drop of the attention, gaussian std')

# Batch norm parameters (only works with gen_efficientnet based models currently)
group = parser.add_argument_group('Batch norm parameters', 'Only works with gen_efficientnet based models currently.')
group.add_argument('--bn-momentum', type=float, default=None,
                    help='BatchNorm momentum override (if not None)')
group.add_argument('--bn-eps', type=float, default=None,
                    help='BatchNorm epsilon override (if not None)')
group.add_argument('--sync-bn', action='store_true',
                    help='Enable NVIDIA Apex or Torch synchronized BatchNorm.')
group.add_argument('--dist-bn', type=str, default='reduce',
                    help='Distribute BatchNorm stats between nodes after each epoch ("broadcast", "reduce", or "")')
group.add_argument('--split-bn', action='store_true',
                    help='Enable separate BN layers per augmentation split.')

# Model Exponential Moving Average
group = parser.add_argument_group('Model exponential moving average parameters')
group.add_argument('--model-ema', action='store_true', default=False,
                    help='Enable tracking moving average of model weights')
group.add_argument('--model-ema-force-cpu', action='store_true', default=False,
                    help='Force ema to be tracked on CPU, rank=0 node only. Disables EMA validation.')
group.add_argument('--model-ema-decay', type=float, default=0.9998,
                    help='decay factor for model weights moving average (default: 0.9998)')

# Misc
group = parser.add_argument_group('Miscellaneous parameters')
group.add_argument('--seed', type=int, default=42, metavar='S',
                    help='random seed (default: 42)')
group.add_argument('--worker-seeding', type=str, default='all',
                    help='worker seed mode (default: all)')
group.add_argument('--log-interval', type=int, default=50, metavar='N',
                    help='how many batches to wait before logging training status')
group.add_argument('--recovery-interval', type=int, default=0, metavar='N',
                    help='how many batches to wait before writing recovery checkpoint')
group.add_argument('--checkpoint-hist', type=int, default=1, metavar='N',
                    help='number of checkpoints to keep (default: 3)')
group.add_argument('-j', '--workers', type=int, default=8, metavar='N',
                    help='how many training processes to use (default: 8)')
group.add_argument('--save-images', action='store_true', default=False,
                    help='save images of input bathes every log interval for debugging')
group.add_argument('--amp', action='store_true', default=False,
                    help='use NVIDIA Apex AMP or Native AMP for mixed precision training')
group.add_argument('--apex-amp', action='store_true', default=False,
                    help='Use NVIDIA Apex AMP mixed precision')
group.add_argument('--native-amp', action='store_true', default=False,
                    help='Use Native Torch AMP mixed precision')
group.add_argument('--no-ddp-bb', action='store_true', default=False,
                    help='Force broadcast buffers for native DDP to off.')
group.add_argument('--pin-mem', action='store_true', default=False,
                    help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
group.add_argument('--no-prefetcher', action='store_true', default=False,
                    help='disable fast prefetcher')
group.add_argument('--output', default='', type=str, metavar='PATH',
                    help='path to output folder (default: none, current dir)')
group.add_argument('--experiment', default='', type=str, metavar='NAME',
                    help='name of train experiment, name of sub-folder for output')
group.add_argument('--log_dir', default='./log_dir/', type=str,
                    help='where to store tensorboard')
group.add_argument('--eval-metric', default='subject_vote_top1', type=str, metavar='EVAL_METRIC',
                    help='Best metric (default: "subject_vote_top1"')
group.add_argument('--tta', type=int, default=0, metavar='N',
                    help='Test/inference time augmentation (oversampling) factor. 0=None (default: 0)')
group.add_argument("--local_rank", default=0, type=int)
group.add_argument("--data_len", default=1281167, type=int,help='size of the dataset')

group.add_argument('--use-multi-epochs-loader', action='store_true', default=False,
                    help='use the multi-epochs-loader to save time at the beginning of every epoch')
group.add_argument('--log-wandb', action='store_true', default=False,
                    help='log training and validation metrics to wandb')
group.add_argument('--validate_only', action='store_true', default=False,
                    help='run model validation only')

group.add_argument('--no_saver', action='store_true', default=False,
                    help='Save checkpoints')
group.add_argument('--ampere_sparsity', action='store_true', default=False,
                    help='Save checkpoints')
group.add_argument('--lmdb_dataset', action='store_true', default=False,
                    help='use lmdb dataset')
group.add_argument('--bfloat', action='store_true', default=False,
                    help='use bfloat datatype')
group.add_argument('--mesa',  type=float, default=0.0,
                    help='use memory efficient sharpness optimization, enabled if >0.0')
group.add_argument('--mesa-start-ratio',  type=float, default=0.25,
                    help='when to start MESA, ratio to total training time, def 0.25')
group.add_argument('--early-stop', type=int, default=0, metavar='N',
                    help='Early stopping patience (epochs without improvement). 0=disabled (default: 0). '
                         'Recommended: 20 for mamba2vision slice-level, 10 for HTFV scan-level.')

kl_loss = torch.nn.KLDivLoss(reduction='batchmean').cuda()

CLINICAL_3CLASS_ORDER = ("CN", "MCI", "AD")
CLINICAL_4CLASS_ORDER = ("CN", "EMCI", "LMCI", "AD")
CLINICAL_5CLASS_ORDER = ("CN", "EMCI", "MCI", "LMCI", "AD")


def _is_multiview_preprocess(args) -> bool:
    return (getattr(args, 'preprocess_view', '') or '').strip().lower() in (
        'all', 'multiview', 'all_views',
    )


def _is_12class_multiview(args) -> bool:
    """--preprocess-view all + composite num_classes (views × CN/EMCI/LMCI/AD)."""
    if not _is_multiview_preprocess(args):
        return False
    n = int(getattr(args, 'num_classes', 0) or 0)
    return n >= 8 and n % 4 == 0


def _multiview_num_views(args) -> int:
    from utils.preprocess_slice_dataset import parse_multiview_view_keys
    return len(parse_multiview_view_keys(getattr(args, 'multiview_views', None)))


def _eval_secondary_topk(num_cls: int, args) -> int:
    if _is_12class_multiview(args):
        return 4
    return min(2, max(int(num_cls), 1))


def _clinical_class_map(num_classes: int, binary_task: str = "") -> dict:
    from utils.preprocess_slice_dataset import resolve_clinical_config
    return dict(
        resolve_clinical_config(
            num_classes=int(num_classes),
            binary_task=(binary_task or "").strip(),
        )["class_map"]
    )


def _apply_preprocess_clinical_config(args) -> None:
    """class_map / num_classes từ split JSON, --binary-task, --class-map, hoặc --class."""
    cli_binary_task = (getattr(args, 'binary_task', '') or '').strip()
    split_path = (getattr(args, 'scan_splits_json', '') or '').strip()
    if split_path and os.path.isfile(split_path) and not cli_binary_task:
        from utils.preprocess_slice_dataset import load_scan_splits_meta
        split_path = os.path.abspath(split_path)
        meta = load_scan_splits_meta(split_path)
        if meta.get('class_map'):
            args.class_map = meta['class_map']
            if args.num_classes is None:
                base_n = meta.get('num_classes') or len(set(meta['class_map'].values()))
                # Multi-view mode: auto-compute num_classes = views × base_classes
                if _is_multiview_preprocess(args):
                    args.num_classes = base_n * _multiview_num_views(args)
                else:
                    args.num_classes = base_n
            if meta.get('binary_task') and not (getattr(args, 'binary_task', '') or '').strip():
                args.binary_task = meta['binary_task']
            return
    binary_task = (getattr(args, 'binary_task', '') or '').strip()
    if binary_task:
        from utils.preprocess_slice_dataset import resolve_clinical_config
        cfg = resolve_clinical_config(binary_task=binary_task)
        args.class_map = cfg['class_map']
        if args.num_classes is None:
            args.num_classes = cfg['num_classes']
        return
    if isinstance(args.class_map, str) and args.class_map:
        label_order = _load_class_map_label_order(args.class_map)
        order = label_order or CLINICAL_3CLASS_ORDER
        args.class_map = {name: idx for idx, name in enumerate(order)}
        if args.num_classes is None:
            args.num_classes = len(order)
        return
    n_clinical = int(getattr(args, 'clinical_class', 3) or 3)
    if not isinstance(args.class_map, dict):
        args.class_map = _clinical_class_map(n_clinical, binary_task)
    if args.num_classes is None:
        args.num_classes = n_clinical


def kdloss(y, teacher_scores):
    T = 3
    p = torch.nn.functional.log_softmax(y/T, dim=1)
    q = torch.nn.functional.softmax(teacher_scores/T, dim=1)
    l_kl = 50.0*kl_loss(p, q)
    return l_kl


def _clinical_label_from_folder(name: str) -> str | None:
    """Extract CN/EMCI/LMCI/AD/MCI from a class folder name (e.g. ``1-CN``, ``5-sagittal-AD``)."""
    n = name.upper().strip()
    if n in CLINICAL_5CLASS_ORDER or n in CLINICAL_4CLASS_ORDER or n in CLINICAL_3CLASS_ORDER:
        return n
    for lb in CLINICAL_5CLASS_ORDER + CLINICAL_4CLASS_ORDER + CLINICAL_3CLASS_ORDER:
        if n.endswith(f"-{lb}"):
            return lb
    return None


def _split_class_folders(data_dir: str, train_split: str = "train") -> list[str]:
    train_root = os.path.join(data_dir, train_split)
    if not os.path.isdir(train_root):
        return []
    return sorted(
        [
            d for d in os.listdir(train_root)
            if os.path.isdir(os.path.join(train_root, d))
        ],
        key=natural_key,
    )


def _load_class_map_label_order(class_map_arg: str) -> list[str] | None:
    if not class_map_arg or not os.path.isfile(class_map_arg):
        return None
    with open(class_map_arg, encoding="utf-8") as f:
        labels = [ln.strip() for ln in f if ln.strip()]
    return labels or None


def _resolve_folder_class_map(
    data_dir: str,
    train_split: str = "train",
    class_map_arg: str = "",
) -> dict | None:
    """Map dataset folder names to class indices for timm ImageFolder.

    timm matches ``class_to_idx`` keys against leaf folder names. A clinical
    class-map file (``CN``, ``EMCI``, …) must be expanded to folders like
    ``1-CN`` when the dataset uses prefixed names.
    """
    folders = _split_class_folders(data_dir, train_split)
    if not folders:
        return None

    upper_names = {f: f.upper().strip() for f in folders}
    upper_set = set(upper_names.values())
    if upper_set == set(CLINICAL_5CLASS_ORDER):
        return {name: idx for idx, name in enumerate(CLINICAL_5CLASS_ORDER)}
    if upper_set == set(CLINICAL_4CLASS_ORDER):
        return {name: idx for idx, name in enumerate(CLINICAL_4CLASS_ORDER)}
    if upper_set == set(CLINICAL_3CLASS_ORDER):
        return {name: idx for idx, name in enumerate(CLINICAL_3CLASS_ORDER)}

    label_order = _load_class_map_label_order(class_map_arg)
    if label_order and len(label_order) == len(folders):
        folder_by_lower = {f.lower(): f for f in folders}
        if all(ln.lower() in folder_by_lower for ln in label_order):
            return {folder_by_lower[ln.lower()]: idx for idx, ln in enumerate(label_order)}

    folder_to_clinical = {}
    for f in folders:
        lb = _clinical_label_from_folder(f)
        if lb:
            folder_to_clinical[f] = lb
    if not folder_to_clinical:
        return None

    clinical_set = set(folder_to_clinical.values())
    if label_order:
        label_order_upper = [ln.upper().strip() for ln in label_order]
        if len(label_order_upper) == len(folders) and len(set(label_order_upper)) == len(folders):
            by_lower = {f.lower(): f for f in folders}
            if all(ln.lower() in by_lower for ln in label_order):
                return {by_lower[ln.lower()]: idx for idx, ln in enumerate(label_order)}
        if set(label_order_upper) >= clinical_set:
            clinical_to_idx = {lb: idx for idx, lb in enumerate(label_order_upper)}
            return {
                f: clinical_to_idx[folder_to_clinical[f]]
                for f in folders
                if folder_to_clinical[f] in clinical_to_idx
            }

    if clinical_set == set(CLINICAL_5CLASS_ORDER):
        clinical_to_idx = {lb: idx for idx, lb in enumerate(CLINICAL_5CLASS_ORDER)}
    elif clinical_set == set(CLINICAL_4CLASS_ORDER):
        clinical_to_idx = {lb: idx for idx, lb in enumerate(CLINICAL_4CLASS_ORDER)}
    elif clinical_set == set(CLINICAL_3CLASS_ORDER):
        clinical_to_idx = {lb: idx for idx, lb in enumerate(CLINICAL_3CLASS_ORDER)}
    elif len(folders) == len(clinical_set):
        return {f: idx for idx, f in enumerate(folders)}
    else:
        return None

    return {
        f: clinical_to_idx[folder_to_clinical[f]]
        for f in folders
        if folder_to_clinical[f] in clinical_to_idx
    }


def _infer_clinical_class_map(data_dir: str, train_split: str = "train") -> dict | None:
    """Auto class index: CN/MCI/AD (3-class) or CN/EMCI/LMCI/AD (4-class)."""
    return _resolve_folder_class_map(data_dir, train_split, class_map_arg="")


def _get_class_names(dataset, num_classes=None):
    if hasattr(dataset, 'classes'):
        return list(dataset.classes)
    if hasattr(dataset, 'parser') and hasattr(dataset.parser, 'class_to_idx'):
        return [k for k, v in sorted(dataset.parser.class_to_idx.items(), key=lambda x: x[1])]
    if hasattr(dataset, 'reader') and hasattr(dataset.reader, 'class_to_idx'):
        return [k for k, v in sorted(dataset.reader.class_to_idx.items(), key=lambda x: x[1])]
    if num_classes is not None:
        return [f"class_{i}" for i in range(num_classes)]
    return []


def _clinical_display_names(class_names) -> list[str]:
    """Confusion matrix axis order: CN→…→AD (3- or 4-class clinical)."""
    names = [
        (_clinical_label_from_folder(str(n)) or str(n)).upper().strip()
        for n in (class_names or [])
    ]
    name_set = set(names)
    if name_set == set(CLINICAL_5CLASS_ORDER):
        return list(CLINICAL_5CLASS_ORDER)
    if name_set == set(CLINICAL_4CLASS_ORDER):
        return list(CLINICAL_4CLASS_ORDER)
    if name_set == set(CLINICAL_3CLASS_ORDER):
        return list(CLINICAL_3CLASS_ORDER)
    for order in (CLINICAL_5CLASS_ORDER, CLINICAL_4CLASS_ORDER, CLINICAL_3CLASS_ORDER):
        if name_set and name_set <= set(order):
            return [c for c in order if c in name_set]
    return list(class_names) if class_names else list(CLINICAL_3CLASS_ORDER)


def _class_index_lookup(class_names: list[str]) -> dict[str, int]:
    """Map folder names (``1-CN``) and clinical labels (``CN``) to class indices."""
    lookup: dict[str, int] = {}
    for i, name in enumerate(class_names):
        lookup[str(name).upper()] = i
        clinical = _clinical_label_from_folder(str(name))
        if clinical:
            lookup[clinical.upper()] = i
    return lookup


def _reorder_confusion_matrix(cm: np.ndarray, class_names: list[str], display_names: list[str]) -> np.ndarray:
    name_to_idx = _class_index_lookup(class_names)
    size = len(display_names)
    out = np.zeros((size, size), dtype=np.int64)
    for i, true_name in enumerate(display_names):
        ti = name_to_idx.get(str(true_name).upper())
        if ti is None:
            continue
        for j, pred_name in enumerate(display_names):
            pj = name_to_idx.get(str(pred_name).upper())
            if pj is None:
                continue
            out[i, j] = int(cm[ti, pj])
    return out


def _subject_id_from_sample_path(path: str) -> str:
    """Group slices for majority vote (one vote per ADNI scan / visit).

    Prefer full scan id (``002_S_0413_2006-11-15_14_23_26.0``) so all slices of the
    same visit are voted together. Falls back to subject id (``002_S_0413``) or
    filename without the trailing slice index.

    AIBL paths: .../raw/AIBL/{scan_folder}/view/slice.png
    ADNI paths: .../raw/{scan_folder}/view/slice.png
    ADNI2/3 (symlink raw→.): .../raw/adni2/{scan_folder}/view/slice.png
    """
    norm = (path or "").replace("\\", "/")
    if "/raw/" in norm:
        after_raw = norm.split("/raw/", 1)[1]
        parts = after_raw.split("/")
        # Skip dataset/cohort tag prefixes (AIBL, adni2, adni3, etc.)
        # These are not scan folders — they're parent directories
        idx = 0
        while idx < len(parts) - 1:
            p = parts[idx]
            # If it looks like a cohort/dataset tag (not a scan folder pattern)
            if p.upper() in ("AIBL", "ADNI", "ADNI1", "ADNI2", "ADNI3", "RAW") or (
                p.startswith("adni") and p[-1:].isdigit()
            ):
                idx += 1
            else:
                break
        scan_folder = parts[idx] if idx < len(parts) else parts[0]
        if scan_folder:
            return scan_folder

    base = os.path.basename(path or "")
    m = re.match(
        r"^(\d+_S_\d+_\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2}(?:\.\d+)?)", base,
    )
    if m:
        return m.group(1)
    m = re.match(r"^(\d+_S_\d+)", base)
    if m:
        return m.group(1)
    m = re.match(r"^(.+)_\d{2}\.png$", base, re.IGNORECASE)
    if m:
        return m.group(1)
    return base.rsplit("_", 1)[0]


def _unwrap_dataset(dataset):
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


def _dataset_sample_paths(dataset) -> list[str] | None:
    dataset = _unwrap_dataset(dataset)
    if hasattr(dataset, "samples"):
        samples = dataset.samples
    elif hasattr(dataset, "reader") and hasattr(dataset.reader, "samples"):
        samples = dataset.reader.samples
    elif hasattr(dataset, "parser") and hasattr(dataset.parser, "samples"):
        samples = dataset.parser.samples
    else:
        return None
    paths: list[str] = []
    for sample in samples:
        if isinstance(sample, (tuple, list)) and len(sample) >= 1:
            paths.append(str(sample[0]))
        elif isinstance(sample, str):
            paths.append(sample)
        else:
            return None
    return paths


def _dataset_targets(dataset) -> list[int] | None:
    dataset = _unwrap_dataset(dataset)
    if hasattr(dataset, "targets"):
        return [int(t) for t in dataset.targets]
    if hasattr(dataset, "samples"):
        samples = dataset.samples
    elif hasattr(dataset, "parser") and hasattr(dataset.parser, "samples"):
        samples = dataset.parser.samples
    elif hasattr(dataset, "reader") and hasattr(dataset.reader, "samples"):
        samples = dataset.reader.samples
    else:
        return None

    targets: list[int] = []
    for sample in samples:
        if isinstance(sample, (tuple, list)) and len(sample) >= 2:
            targets.append(int(sample[-1]))
        elif hasattr(sample, "target"):
            targets.append(int(sample.target))
        else:
            return None
    return targets


def _subject_counts_per_class(
    sample_paths: list[str],
    targets: list[int],
    num_classes: int,
) -> np.ndarray:
    """Đếm bệnh nhân unique (XXX_S_XXXX) theo từng class index."""
    subjects_by_class: dict[int, set[str]] = defaultdict(set)
    for path, target in zip(sample_paths, targets):
        cls_idx = int(target)
        if cls_idx < 0 or cls_idx >= num_classes:
            continue
        subjects_by_class[cls_idx].add(_subject_id_from_sample_path(path))
    return np.array(
        [len(subjects_by_class.get(c, set())) for c in range(num_classes)],
        dtype=np.int64,
    )


def _inverse_freq_weights(counts: np.ndarray) -> np.ndarray:
    counts = counts.astype(np.float64)
    weights = counts.sum() / (len(counts) * counts)
    return weights / weights.mean()


def _effective_num_weights(counts: np.ndarray, beta: float) -> np.ndarray:
    counts = counts.astype(np.float64)
    beta = float(beta)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(effective_num, 1e-12)
    return weights / weights.mean()


def _create_class_weight(dataset, args, class_names=None) -> torch.Tensor | None:
    mode = args.class_weight
    if mode == "none":
        return None

    targets = _dataset_targets(dataset)
    if targets is None:
        raise RuntimeError("--class-weight requires a dataset with targets or sample labels.")

    num_classes = args.num_classes
    if num_classes is None:
        raise RuntimeError("--class-weight requires --num-classes.")

    sample_counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)[:num_classes]

    if mode in ("subject", "subject-sqrt", "effective"):
        sample_paths = _dataset_sample_paths(dataset)
        if not sample_paths or len(sample_paths) != len(targets):
            raise RuntimeError(
                f"--class-weight {mode} requires readable image paths (XXX_S_XXXX in filename)."
            )
        counts = _subject_counts_per_class(sample_paths, targets, num_classes)
        count_mode = "subjects"
    else:
        counts = sample_counts
        count_mode = "samples"

    if np.any(counts == 0):
        raise RuntimeError(f"Cannot compute class weights, empty class count(s): {counts.tolist()}")

    if mode == "subject-sqrt":
        weights = np.sqrt(_inverse_freq_weights(counts))
        weights = weights / weights.mean()
    elif mode == "effective":
        weights = _effective_num_weights(counts, getattr(args, "class_weight_beta", 0.999))
    else:
        weights = _inverse_freq_weights(counts)

    if args.local_rank == 0:
        if class_names:
            _logger.info("Class %s counts and weights (%s):", count_mode, mode)
            for i, (cnt, wt) in enumerate(zip(counts, weights)):
                name = class_names[i] if i < len(class_names) else f"class_{i}"
                _logger.info("  [%d] %-6s  count=%5d  weight=%.4f", i, name, int(cnt), float(wt))
        else:
            _logger.info("Class %s counts: %s", count_mode, counts.tolist())
            _logger.info("Class weights (%s): %s", mode, weights.tolist())

        if mode.startswith("subject") or mode == "effective":
            png_balanced = (
                sample_counts.min() > 0
                and (sample_counts.max() / sample_counts.min()) < 1.05
            )
            if png_balanced and weights.max() / max(weights.min(), 1e-8) > 1.25:
                majority = class_names[int(np.argmax(counts))] if class_names else "majority"
                _logger.warning(
                    "Train PNG/lát đã cân bằng nhưng %s downweight lớp có nhiều BN nhất (%s, w=%.2f). "
                    "MCI dễ bị model bỏ qua → thử --class-weight none hoặc --no-train-balance.",
                    mode, majority, float(weights[np.argmax(counts)]),
                )

    return torch.tensor(weights, dtype=torch.float32).cuda()


def _load_htfv_encoder_from_t2(encoder: nn.Module, ckpt_path: str, name: str, local_rank: int = 0):
    if not ckpt_path or not os.path.isfile(ckpt_path):
        if ckpt_path and local_rank == 0:
            _logger.warning('HTFV encoder %s: checkpoint not found: %s', name, ckpt_path)
        return
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt.get('state_dict', ckpt.get('model', ckpt))
    enc_state = OrderedDict()
    for k, v in state.items():
        if k.startswith('head.'):
            continue
        key = k[7:] if k.startswith('module.') else k
        if key.startswith('backbone.'):
            enc_state[key] = v
        else:
            enc_state['backbone.' + key] = v
    missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
    if local_rank == 0:
        _logger.info(
            'HTFV init encoder_%s from %s (missing=%d, unexpected=%d)',
            name, ckpt_path, len(missing), len(unexpected),
        )


def _setup_htfv_model(model: nn.Module, args):
    if not hasattr(model, 'encoder_axial'):
        return

    # HTFVSharedEncoder: single encoder attribute (encoder_axial/oblique/sagittal are properties)
    is_shared = hasattr(model, 'encoder') and not hasattr(model, 'encoder_coronal')
    if is_shared:
        # Load from any available checkpoint (prefer axial_ckpt, fallback to oblique/sagittal)
        ckpt = args.axial_ckpt or args.oblique_ckpt or args.sagittal_ckpt
        if ckpt:
            _load_htfv_encoder_from_t2(model.encoder, ckpt, 'shared', args.local_rank)
    else:
        _load_htfv_encoder_from_t2(model.encoder_axial, args.axial_ckpt, 'axial', args.local_rank)
        _load_htfv_encoder_from_t2(model.encoder_oblique, args.oblique_ckpt, 'oblique', args.local_rank)
        _load_htfv_encoder_from_t2(model.encoder_sagittal, args.sagittal_ckpt, 'sagittal', args.local_rank)

    if args.freeze_htfv_encoders:
        if hasattr(model, 'set_encoder_trainable'):
            model.set_encoder_trainable(False)
        else:
            for enc in (model.encoder_axial, model.encoder_oblique, model.encoder_sagittal):
                for p in enc.parameters():
                    p.requires_grad = False
        if args.local_rank == 0:
            if is_shared:
                _logger.info('HTFV: frozen shared encoder (FEA/MFF/head still trainable)')
            else:
                _logger.info('HTFV: frozen encoder_axial / oblique / sagittal (FEA/MFF/head still trainable)')


def _collapse_multiview_to_clinical(labels: list[int], num_base: int) -> list[int]:
    """Map composite label (view×clinical) → clinical index only."""
    return [int(y) % int(num_base) for y in labels]


def _compute_subject_slice_vote(
    sample_paths: list[str],
    all_targets: list[int],
    all_preds: list[int],
) -> dict:
    """Majority vote over all val slices of the same scan (one vote per visit).

    Every PNG in the val loader for that scan contributes one vote; the predicted
    class is the mode of slice predictions, compared to the mode of slice labels.
    """
    by_scan: dict[str, list[int]] = defaultdict(list)
    for i, path in enumerate(sample_paths):
        if i >= len(all_targets):
            break
        by_scan[_subject_id_from_sample_path(path)].append(i)

    if not by_scan:
        return {"subject_vote_top1": 0.0, "subject_vote_balanced": 0.0, "subject_vote_min_recall": 0.0, "subject_n": 0, "slices_per_scan_avg": 0.0}

    correct = 0
    slice_counts: list[int] = []
    # Per-class subject-level recall tracking (macro / balanced accuracy)
    cls_total: dict[int, int] = defaultdict(int)
    cls_correct: dict[int, int] = defaultdict(int)
    for idxs in by_scan.values():
        slice_counts.append(len(idxs))
        labels = [all_targets[j] for j in idxs]
        preds = [all_preds[j] for j in idxs]
        true_label = Counter(labels).most_common(1)[0][0]
        vote_pred = Counter(preds).most_common(1)[0][0]
        cls_total[true_label] += 1
        if vote_pred == true_label:
            correct += 1
            cls_correct[true_label] += 1
    n_scan = len(by_scan)
    # Balanced subject accuracy = mean of per-class subject recall.
    # This does NOT reward collapsing the hard middle class (e.g. MCI) into
    # the majority class, unlike plain overall accuracy.
    per_class_recall = {
        c: 100.0 * cls_correct[c] / cls_total[c]
        for c in cls_total if cls_total[c] > 0
    }
    balanced = (
        float(sum(per_class_recall.values())) / len(per_class_recall)
        if per_class_recall else 0.0
    )
    # Worst-class subject recall. Selecting the best checkpoint by this metric
    # directly maximizes the WEAKEST class (e.g. MCI / LMCI) and cannot be gamed
    # by trading the hard class for an easy one (unlike mean/balanced accuracy).
    min_recall = min(per_class_recall.values()) if per_class_recall else 0.0
    return {
        "subject_vote_top1": 100.0 * correct / n_scan,
        "subject_vote_balanced": balanced,
        "subject_vote_min_recall": min_recall,
        "subject_per_class_recall": per_class_recall,
        "subject_n": n_scan,
        "slices_per_scan_avg": float(sum(slice_counts)) / n_scan,
    }


SUMMARY_CSV_FIELDS = (
    "epoch",
    "train_loss",
    "eval_loss",
    "eval_top1",
    "eval_top2",
    "eval_subject_vote_top1",
)


def _summary_csv_fields(args) -> tuple[str, ...]:
    if _is_12class_multiview(args):
        return (
            "epoch",
            "train_loss",
            "eval_loss",
            "eval_top1",
            "eval_top4",
            "eval_subject_vote_top1",
            "eval_subject_vote_balanced",
            "eval_subject_vote_min_recall",
            "eval_subject_vote_top1_12class",
        )
    return SUMMARY_CSV_FIELDS


def append_training_summary(
    epoch: int,
    train_metrics: dict,
    eval_metrics: dict | None,
    summary_path: str,
    *,
    write_header: bool = False,
    args=None,
) -> None:
    """Append one row to summary.csv (slim metrics only)."""
    eval_metrics = eval_metrics or {}
    if args is not None and _is_12class_multiview(args):
        row = {
            "epoch": epoch,
            "train_loss": train_metrics.get("loss"),
            "eval_loss": eval_metrics.get("loss"),
            "eval_top1": eval_metrics.get("top1"),
            "eval_top4": eval_metrics.get("top4"),
            "eval_subject_vote_top1": eval_metrics.get("subject_vote_top1"),
            "eval_subject_vote_balanced": eval_metrics.get("subject_vote_balanced"),
            "eval_subject_vote_min_recall": eval_metrics.get("subject_vote_min_recall"),
            "eval_subject_vote_top1_12class": eval_metrics.get("subject_vote_top1_12class"),
        }
        fieldnames = _summary_csv_fields(args)
    else:
        row = {
            "epoch": epoch,
            "train_loss": train_metrics.get("loss"),
            "eval_loss": eval_metrics.get("loss"),
            "eval_top1": eval_metrics.get("top1"),
            "eval_top2": eval_metrics.get("top2"),
            "eval_subject_vote_top1": eval_metrics.get("subject_vote_top1"),
        }
        fieldnames = SUMMARY_CSV_FIELDS
    os.makedirs(os.path.dirname(os.path.abspath(summary_path)) or ".", exist_ok=True)
    need_header = write_header or not os.path.isfile(summary_path)
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        writer.writerow(row)


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: str, title: str = ""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        _logger.warning("matplotlib not installed; skip confusion matrix plot.")
        return

    n = len(class_names)
    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    cm_pct = 100.0 * cm.astype(np.float64) / row_sums

    fig, ax = plt.subplots(figsize=(max(8, n * 1.35), max(7, n * 1.1)), dpi=160)
    tick_fs = 7 if n >= 12 else 10
    cell_fs = 7 if n >= 12 else 10
    im = ax.imshow(cm_pct, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(n):
        row_sum = max(int(cm[i].sum()), 1)
        for j in range(n):
            cnt = int(cm[i, j])
            pct = 100.0 * cnt / row_sum
            txt = f"{cnt}\n({pct:.0f}%)" if cnt else "0"
            color = "white" if cm_pct[i, j] > 50 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=cell_fs)
    ax.tick_params(axis='both', labelsize=tick_fs)

    ax.set_title(title or "Confusion matrix", fontsize=12, pad=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _logger.info("Saved confusion matrix: %s", save_path)


def _parse_args():
    # Do we have a config file to parse?
    args_config, remaining = config_parser.parse_known_args()
    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)

    # The main arg parser parses the rest of the args, the usual
    # defaults will have been overridden if config file specified.
    args = parser.parse_args(remaining)

    # Cache the args as a text string to save them in the output dir later
    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)
    return args, args_text

def main():
    utils.setup_default_logging()
    args, args_text = _parse_args()

    if args.write_scan_splits_json:
        if not args.preprocess_root:
            _logger.error('--write-scan-splits-json requires --preprocess-root')
            exit(1)
        from utils.preprocess_slice_dataset import write_random_scan_splits_json
        binary_task = (getattr(args, 'binary_task', '') or '').strip()
        n_cls = int(getattr(args, 'clinical_class', 3) or 3)
        if n_cls == 2 and not binary_task:
            _logger.error(
                '--class 2 requires --binary-task (cn_mci, cn_ad, or mci_ad) when writing split JSON'
            )
            exit(1)
        doc = write_random_scan_splits_json(
            args.preprocess_root,
            args.write_scan_splits_json,
            log_path=args.preprocessing_log or '',
            seed=args.seed,
            num_classes=n_cls,
            binary_task=binary_task,
            last_cn=bool(getattr(args, 'last_cn', False)),
            balance_cn=(getattr(args, 'balance_cn', '') or '').strip(),
        )
        balance_info = ''
        if doc.get('balance_cn_target'):
            balance_info = (
                f"  balance_cn={doc['balance_cn_target']}"
                f" (train: CN={doc.get('train_cn_scans', '?')}"
                f", {doc['balance_cn_target']}={doc.get('train_target_scans', '?')}"
                f", added={doc.get('balance_cn_added', 0)})"
            )
        _logger.info(
            'Wrote scan splits 70/15/15 (%s, %d-class%s%s%s): train=%d val=%d test=%d -> %s',
            ','.join(doc.get('clinical_classes', [])),
            doc.get('num_classes', n_cls),
            f", task={doc['binary_task']}" if doc.get('binary_task') else '',
            '  last_cn=1' if doc.get('last_cn') else '',
            balance_info,
            len(doc['train']), len(doc['val']), len(doc['test']),
            args.write_scan_splits_json,
        )
        return

    if args.log_wandb:
        if has_wandb:
            wandb.init(project=args.experiment, config=args)
        else:
            _logger.warning("You've requested to log metrics to wandb but package not found. "
                            "Metrics not being logged to wandb, try `pip install wandb`")

    args.prefetcher = not args.no_prefetcher
    args.distributed = False
    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1
    args.device = 'cuda:0'
    args.world_size = 1
    args.rank = 0  # global rank
    if args.distributed:
        args.local_rank = int(os.environ['LOCAL_RANK'])
        args.device = 'cuda:%d' % args.local_rank
        torch.cuda.set_device(args.local_rank)
        # torch.cuda.set_device(rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        args.world_size = torch.distributed.get_world_size()
        args.rank = torch.distributed.get_rank()
        _logger.info('Training in distributed mode with multiple processes, 1 GPU per process. Process %d, total %d. Local rank %d'
                     % (args.rank, args.world_size, args.local_rank))
    else:
        _logger.info('Training with a single process on 1 GPUs.')
    assert args.rank >= 0

    # resolve AMP arguments based on PyTorch / Apex availability
    use_amp = None
    if args.amp:
        # `--amp` chooses native amp before apex (APEX ver not actively maintained)
        if has_native_amp:
            args.native_amp = True
        elif has_apex:
            args.apex_amp = True
    if args.apex_amp and has_apex:
        use_amp = 'apex'
    elif args.native_amp and has_native_amp:
        use_amp = 'native'
    elif args.apex_amp or args.native_amp:
        _logger.warning("Neither APEX or native Torch AMP is available, using float32. "
                        "Install NVIDA apex or upgrade to PyTorch 1.6")

    utils.random_seed(args.seed, args.rank)

    use_preprocess = bool(args.preprocess_root)
    if use_preprocess:
        # Preprocess datasets use plain DataLoader (no timm prefetcher)
        args.prefetcher = False
        args.no_prefetcher = True
        if not args.scan_splits_json:
            _logger.error('--preprocess-root requires --scan-splits-json (hoặc --write-scan-splits-json để tạo)')
            exit(1)
        _apply_preprocess_clinical_config(args)
        if args.local_rank == 0:
            from utils.preprocess_slice_dataset import display_classes_from_map, load_scan_splits_meta
            split_meta = load_scan_splits_meta(os.path.abspath(args.scan_splits_json))
            model_cls = display_classes_from_map(
                args.class_map if isinstance(args.class_map, dict) else {},
                split_meta.get('clinical_classes'),
            )
            bt = (getattr(args, 'binary_task', '') or '').strip()
            _logger.info(
                'Preprocess raw: label→index=%s  model_classes=%s%s',
                args.class_map,
                model_cls,
                f'  binary_task={bt}' if bt else '',
            )
    if args.triview:
        args.prefetcher = False
        args.no_prefetcher = True
        if use_preprocess:
            if not args.scan_splits_json:
                _logger.error('--triview + --preprocess-root requires --scan-splits-json')
                exit(1)
        elif not args.holdout_splits_json:
            _logger.error('--triview (ImageFolder) requires --holdout-splits-json')
            exit(1)
        else:
            _apply_preprocess_clinical_config(args)
            if args.local_rank == 0:
                from utils.preprocess_slice_dataset import display_classes_from_map
                model_cls = display_classes_from_map(
                    args.class_map if isinstance(args.class_map, dict) else {},
                    None,
                )
                bt = (getattr(args, 'binary_task', '') or '').strip()
                _logger.info(
                    'HTFV tri-view: label→index=%s  model_classes=%s%s',
                    args.class_map,
                    model_cls,
                    f'  binary_task={bt}' if bt else '',
                )
    elif args.data_dir:
        folder_map = _resolve_folder_class_map(
            args.data_dir, args.train_split, args.class_map or "",
        )
        if folder_map:
            args.class_map = folder_map
            if args.local_rank == 0:
                _logger.info('Folder class_map (leaf dir -> index): %s', folder_map)
        elif args.class_map and args.local_rank == 0:
            _logger.warning(
                'Could not resolve --class-map to dataset folders under %s/%s; '
                'passing path through to timm (folder names must match the map).',
                args.data_dir, args.train_split,
            )
    if isinstance(args.class_map, dict):
        n_map = len(set(args.class_map.values()))
        # Multi-view mode: num_classes = views × base_classes, skip mismatch warning
        if args.num_classes is None:
            args.num_classes = n_map
        elif args.num_classes != n_map and not _is_multiview_preprocess(args) and args.local_rank == 0:
            _logger.warning(
                '--num-classes=%d but class_map defines %d classes; model head uses %d.',
                args.num_classes, n_map, args.num_classes,
            )

    model_kwargs = dict(
        pretrained=args.pretrained,
        num_classes=args.num_classes,
        global_pool=args.gp,
        bn_momentum=args.bn_momentum,
        bn_eps=args.bn_eps,
        scriptable=args.torchscript,
        checkpoint_path=args.initial_checkpoint,
        drop_rate=args.drop_rate,
    )
    if args.drop_path is not None:
        model_kwargs['drop_path_rate'] = args.drop_path
    if getattr(args, 'volume_slices', False) or 'volume' in (args.model or '').lower():
        model_kwargs['num_slices'] = int(getattr(args, 'num_slices', 8))
    if args.attn_drop_rate and args.attn_drop_rate > 0:
        model_kwargs['attn_drop_rate'] = args.attn_drop_rate
    if args.triview and 'htfv' in (args.model or '').lower():
        from utils.preprocess_slice_dataset import parse_fusion_slice_indices
        n_slices = len(parse_fusion_slice_indices(args.fusion_slice_indices))
        model_kwargs['slices_per_view'] = n_slices
        model_kwargs['in_chans'] = 3
        model_kwargs['encoder_chunk_size'] = int(getattr(args, 'encoder_chunk_size', 4))
        # SliceMamba2FEA configuration
        slice_fea_mode = getattr(args, 'slice_fea_mode', 'mamba2')
        if slice_fea_mode == 'hba':
            model_kwargs['slice_fea_mode'] = 'hba'
            model_kwargs['slice_mamba_depth'] = 0
        elif slice_fea_mode == 'legacy':
            model_kwargs['slice_fea_mode'] = 'legacy'
            model_kwargs['slice_mamba_depth'] = 1
        else:
            model_kwargs['slice_fea_mode'] = 'mamba2'
            model_kwargs['slice_mamba2_depth'] = int(getattr(args, 'slice_mamba2_depth', 2))
            model_kwargs['slice_mamba2_bidirectional'] = bool(getattr(args, 'slice_mamba2_bidirectional', True))
    model = create_model(args.model, **model_kwargs)

    if args.triview and 'htfv' in (args.model or '').lower():
        _setup_htfv_model(model, args)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        if args.local_rank == 0:
            _logger.info('HTFV parameters: trainable=%.2fM / total=%.2fM', trainable / 1e6, total / 1e6)
    
    if args.bfloat:
        args.dtype = torch.bfloat16
    else:
        args.dtype = torch.float16

    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes  # FIXME handle model default vs config num_classes more elegantly

    data_config = resolve_data_config(vars(args), model=model, verbose=args.local_rank == 0)
    # setup augmentation batch splits for contrastive loss or split bn
    num_aug_splits = 0
    if args.aug_splits > 0:
        assert args.aug_splits > 1, 'A split of 1 makes no sense'
        num_aug_splits = args.aug_splits

    # enable split bn (separate bn stats per batch-portion)
    if args.split_bn:
        assert num_aug_splits > 1 or args.resplit
        model = convert_splitbn_model(model, max(num_aug_splits, 2))

    # move model to GPU, enable channels last layout if set
    model.cuda()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    # setup synchronized BatchNorm for distributed training
    if args.distributed and args.sync_bn:
        assert not args.split_bn
        if has_apex and use_amp == 'apex':
            # Apex SyncBN preferred unless native amp is activated
            model = convert_syncbn_model(model)
        else:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if args.local_rank == 0:
            _logger.info(
                'Converted model to use Synchronized BatchNorm. WARNING: You may have issues if using '
                'zero initialized BN layers (enabled by default for ResNets) while sync-bn enabled.')

    if args.torchscript:
        assert not use_amp == 'apex', 'Cannot use APEX AMP with torchscripted model'
        assert not args.sync_bn, 'Cannot use SyncBatchNorm with torchscripted model'
        model = torch.jit.script(model)

    print("filter_bias_and_bn")
    optimizer = create_optimizer_v2(model, **optimizer_kwargs(cfg=args))

    # setup automatic mixed-precision (AMP) loss scaling and op casting
    amp_autocast = _null_autocast
    loss_scaler = None
    if use_amp == 'apex':
        model, optimizer = amp.initialize(model, optimizer, opt_level='O1')
        loss_scaler = ApexScaler()
        if args.local_rank == 0:
            _logger.info('Using NVIDIA APEX AMP. Training in mixed precision.')
    elif use_amp == 'native':
        amp_autocast = _native_amp_autocast_class()
        loss_scaler = NativeScaler()
        if args.local_rank == 0:
            _logger.info('Using native Torch AMP. Training in mixed precision.')
    else:
        if args.local_rank == 0:
            _logger.info('AMP not enabled. Training in float32.')

    # optionally resume from a checkpoint
    resume_epoch = None

    if not os.path.isfile(args.resume):
        args.resume = ""

    if args.resume:
        resume_epoch = resume_checkpoint(
            model, args.resume,
            optimizer=None if args.no_resume_opt else optimizer,
            loss_scaler=None if args.no_resume_opt else loss_scaler,
            log_info=args.local_rank == 0)

    # setup exponential moving average of model weights, SWA could be used here too
    model_ema = None
    if args.model_ema:
        # Important to create EMA model after cuda(), DP wrapper, and AMP but before SyncBN and DDP wrapper
        model_ema = utils.ModelEmaV2(
            model, decay=args.model_ema_decay, device='cpu' if args.model_ema_force_cpu else None)
        if args.resume:
            load_checkpoint(model_ema.module, args.resume, use_ema=True)

    if args.loadcheckpoint:
        _logger.info(f"Loading checkpoint {args.loadcheckpoint}, checking for existing parameters if their shape match")
        new_model_weights = torch.load(args.loadcheckpoint, weights_only=False)["state_dict"]
        current_model = model.state_dict()

        new_state_dict = OrderedDict()
        for k in current_model.keys():
            if k in new_model_weights.keys():
                if new_model_weights[k].size() == current_model[k].size():
                    print(f"loading weights {k} {new_model_weights[k].size()}")
                    new_state_dict[k] = new_model_weights[k]

        model.load_state_dict(new_state_dict, strict=False)
        model_ema.module.load_state_dict(new_state_dict, strict=False)

    if args.distributed:
        if has_apex and use_amp == 'apex':
            # Apex DDP preferred unless native amp is activated
            if args.local_rank == 0:
                _logger.info("Using NVIDIA APEX DistributedDataParallel.")
            model = ApexDDP(model, delay_allreduce=True)
        else:
            if args.local_rank == 0:
                _logger.info("Using native Torch DistributedDataParallel.")
            model = NativeDDP(model, device_ids=[args.local_rank], broadcast_buffers=not args.no_ddp_bb)
        # NOTE: EMA model does not need to be wrapped by DDP

    start_epoch = 0
    if args.start_epoch is not None:
        start_epoch = args.start_epoch
    elif resume_epoch is not None:
        start_epoch = resume_epoch

    use_volume = bool(getattr(args, 'volume_slices', False)) or 'volume' in (args.model or '').lower()
    if use_volume:
        args.prefetcher = False
        args.no_prefetcher = True
        if args.local_rank == 0:
            _logger.info('Volume mode: prefetcher disabled (input shape B×S×C×H×W).')

    if args.triview:
        if use_preprocess:
            from utils.preprocess_slice_dataset import create_preprocess_htfv_loaders
            loader_train, loader_eval, dataset_train, dataset_eval = create_preprocess_htfv_loaders(
                args, data_config, logger=_logger if args.local_rank == 0 else None,
            )
        else:
            from utils.triview_dataset import create_htfv_loaders
            loader_train, loader_eval, dataset_train, dataset_eval = create_htfv_loaders(
                args, data_config, logger=_logger if args.local_rank == 0 else None,
            )
        class_names = list(dataset_train.classes)
        if args.num_classes is None:
            args.num_classes = len(class_names)
        elif len(class_names) != args.num_classes and isinstance(args.class_map, dict):
            from utils.preprocess_slice_dataset import display_classes_from_map, load_scan_splits_meta
            split_meta = {}
            sp = (getattr(args, 'scan_splits_json', '') or '').strip()
            if sp and os.path.isfile(sp):
                split_meta = load_scan_splits_meta(sp)
            class_names = display_classes_from_map(args.class_map, split_meta.get('clinical_classes'))
    elif use_preprocess:
        from utils.preprocess_slice_dataset import create_preprocess_loaders
        loader_train, loader_eval, dataset_train, dataset_eval = create_preprocess_loaders(
            args, data_config, logger=_logger if args.local_rank == 0 else None,
        )
        class_names = list(dataset_train.classes)
        # Multi-view mode: dataset.num_classes reflects the composite (views × base_classes)
        if hasattr(dataset_train, 'num_classes') and dataset_train.num_classes > 0:
            if args.num_classes is None:
                args.num_classes = dataset_train.num_classes
            elif args.num_classes != dataset_train.num_classes and args.local_rank == 0:
                _logger.warning(
                    '--num-classes=%d but dataset has %d composite classes; using dataset value.',
                    args.num_classes, dataset_train.num_classes,
                )
                args.num_classes = dataset_train.num_classes
        elif args.num_classes is None:
            args.num_classes = len(class_names)
        elif len(class_names) != args.num_classes and isinstance(args.class_map, dict):
            from utils.preprocess_slice_dataset import display_classes_from_map, load_scan_splits_meta
            split_meta = {}
            sp = (getattr(args, 'scan_splits_json', '') or '').strip()
            if sp and os.path.isfile(sp):
                split_meta = load_scan_splits_meta(sp)
            class_names = display_classes_from_map(args.class_map, split_meta.get('clinical_classes'))
    elif use_volume:
        from utils.volume_dataset import create_volume_loaders
        class_to_idx = args.class_map if isinstance(args.class_map, dict) else None
        if class_to_idx is None:
            _ds = create_dataset(
                args.dataset, root=args.data_dir, split=args.train_split,
                class_map=args.class_map,
            )
            class_to_idx = _ds.reader.class_to_idx
        loader_train, loader_eval, dataset_train, dataset_eval = create_volume_loaders(
            args, data_config, class_to_idx,
            logger=_logger if args.local_rank == 0 else None,
        )
        class_names = sorted(class_to_idx.keys(), key=lambda k: class_to_idx[k])
        if args.num_classes is None:
            args.num_classes = len(class_names)
    elif args.lmdb_dataset:
        train_dir = os.path.join(args.data_dir, 'train')

        if 'lmdb' in args.data_dir:
            dataset_train = imagenet_lmdb_dataset(
                train_dir, transform=None)
        else:
            if not os.path.exists(train_dir):
                _logger.error('Training folder does not exist at: {}'.format(train_dir))
                exit(1)
            dataset_train = ImageDataset(train_dir)

        eval_dir = os.path.join(args.data_dir, 'val')
        if 'lmdb' in args.data_dir:
            dataset_eval = imagenet_lmdb_dataset(
                eval_dir, transform=None)
        else:
            if not os.path.isdir(eval_dir):
                eval_dir = os.path.join(args.data_dir, 'validation')
                if not os.path.isdir(eval_dir):
                    _logger.error('Validation folder does not exist at: {}'.format(eval_dir))
                    exit(1)
            dataset_eval = ImageDataset(eval_dir)
    else:
        dataset_train = create_dataset(
            args.dataset, root=args.data_dir, split=args.train_split, is_training=True,
            class_map=args.class_map,
            download=args.dataset_download,
            batch_size=args.batch_size,
            repeats=args.epoch_repeats)

        dataset_eval = create_dataset(
            args.dataset, root=args.data_dir, split=args.val_split, is_training=False,
            class_map=args.class_map,
            download=args.dataset_download,
            batch_size=args.batch_size)

    args.data_len = len(dataset_train)
    if args.local_rank == 0:
        _logger.info('Training samples (scans or images): %d', args.data_len)

    lr_scheduler, num_epochs = create_scheduler(args, optimizer)
    if lr_scheduler is not None and start_epoch > 0:
        lr_scheduler.step(start_epoch)
    if args.local_rank == 0:
        _logger.info('Scheduled epochs: %d', num_epochs)

    if not args.triview and not use_volume and not use_preprocess:
        class_names = _get_class_names(dataset_eval, args.num_classes)
    elif use_volume and not class_names:
        class_names = sorted(
            (args.class_map or {}).keys() if isinstance(args.class_map, dict) else [],
            key=lambda k: args.class_map[k],
        )
    if args.local_rank == 0 and class_names:
        _logger.info('Class names (%d): %s', len(class_names), class_names)

    class_weight = _create_class_weight(dataset_train, args, class_names=class_names)

    collate_fn = None
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if use_volume and mixup_active:
        if args.local_rank == 0:
            _logger.warning('Mixup/CutMix disabled for volume input (5D tensor).')
        mixup_active = False
    if mixup_active:
        mixup_args = dict(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.num_classes)
        if args.prefetcher:
            assert not num_aug_splits  # collate conflict (need to support deinterleaving in collate mixup)
            collate_fn = FastCollateMixup(**mixup_args)
        else:
            mixup_fn = Mixup(**mixup_args)

    # wrap dataset in AugMix helper
    if num_aug_splits > 1:
        dataset_train = AugMixDataset(dataset_train, num_splits=num_aug_splits)

    # create data loaders w/ augmentation pipeiine
    if not args.triview and not use_volume and not use_preprocess:
        train_interpolation = args.train_interpolation
        if args.no_aug or not train_interpolation:
            train_interpolation = data_config['interpolation']
        loader_train = create_loader(
            dataset_train,
            input_size=data_config['input_size'],
            batch_size=args.batch_size,
            is_training=True,
            use_prefetcher=args.prefetcher,
            no_aug=args.no_aug,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            re_split=args.resplit,
            scale=args.scale,
            ratio=args.ratio,
            hflip=args.hflip,
            vflip=args.vflip,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            num_aug_repeats=args.aug_repeats,
            num_aug_splits=num_aug_splits,
            interpolation=train_interpolation,
            mean=data_config['mean'],
            std=data_config['std'],
            num_workers=args.workers,
            distributed=args.distributed,
            collate_fn=collate_fn,
            pin_memory=args.pin_mem,
            use_multi_epochs_loader=args.use_multi_epochs_loader,
            worker_seeding=args.worker_seeding,
        )
        loader_eval = create_loader(
            dataset_eval,
            input_size=data_config['input_size'],
            batch_size=args.validation_batch_size or args.batch_size,
            is_training=False,
            use_prefetcher=args.prefetcher,
            interpolation=data_config['interpolation'],
            mean=data_config['mean'],
            std=data_config['std'],
            num_workers=args.workers,
            distributed=args.distributed,
            crop_pct=data_config['crop_pct'],
            pin_memory=args.pin_mem,
        )

    # setup loss function
    if args.jsd_loss:
        assert num_aug_splits > 1  # JSD only valid with aug splits set
        if class_weight is not None:
            _logger.warning('--class-weight is ignored with JSD loss.')
        train_loss_fn = JsdCrossEntropy(num_splits=num_aug_splits, smoothing=args.smoothing)
    elif mixup_active:
        if class_weight is not None:
            _logger.warning('--class-weight is ignored with mixup/cutmix loss.')
        # smoothing is handled with mixup target transform which outputs sparse, soft targets
        if args.bce_loss:
            train_loss_fn = BinaryCrossEntropy(target_threshold=args.bce_target_thresh)
        else:
            train_loss_fn = SoftTargetCrossEntropy()
    elif args.smoothing:
        if args.bce_loss:
            if class_weight is not None:
                _logger.warning('--class-weight is ignored with BCE loss.')
            train_loss_fn = BinaryCrossEntropy(smoothing=args.smoothing, target_threshold=args.bce_target_thresh)
        else:
            if class_weight is not None:
                train_loss_fn = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=args.smoothing)
            else:
                train_loss_fn = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        if getattr(args, 'ordinal_loss', False):
            if _is_12class_multiview(args):
                _logger.warning(
                    'OrdinalCrossEntropy on composite 12-class labels treats view×clinical as '
                    'one ordinal axis (axial-CN far from hippo-CN). Prefer plain CE for 12-class; '
                    'continuing because --ordinal-loss was set.',
                )
            train_loss_fn = OrdinalCrossEntropy(
                num_classes=args.num_classes,
                alpha=getattr(args, 'ordinal_alpha', 1.5),
                class_weight=class_weight,
                beta=getattr(args, 'ordinal_beta', 1.0),
            )
            _logger.info(
                'Using OrdinalCrossEntropy (alpha=%.2f, beta=%.2f, num_classes=%d) + class_weight=%s',
                args.ordinal_alpha, getattr(args, 'ordinal_beta', 1.0),
                args.num_classes, class_weight is not None,
            )
        else:
            train_loss_fn = nn.CrossEntropyLoss(weight=class_weight)
    train_loss_fn = train_loss_fn.cuda()
    validate_loss_fn = train_loss_fn  # dùng chung loss cho val để metric nhất quán

    # setup checkpoint saver and eval metric tracking
    eval_metric = args.eval_metric
    best_metric = None
    best_epoch = None
    saver = None
    output_dir = None
    if args.rank == 0:
        log_dir = args.log_dir  + '_' + args.tag
        os.makedirs(log_dir, exist_ok=True)
        log_writer = TensorboardLogger(save_dir=log_dir)
    else:
        log_writer = None

    if args.rank == 0:
        if args.experiment:
            exp_name = args.experiment
        else:
            exp_name = '-'.join([
                datetime.now().strftime("%Y%m%d-%H%M%S"),
                safe_model_name(args.model),
                str(data_config['input_size'][-1])
            ])
            args.experiment = exp_name

        output_dir = utils.get_outdir(args.output if args.output else f'../output/train/{args.tag}/', exp_name)
        decreasing = True if eval_metric == 'loss' else False
        saver = utils.CheckpointSaver(
            model=model, optimizer=optimizer, args=args, model_ema=model_ema, amp_scaler=loss_scaler,
            checkpoint_dir=output_dir, recovery_dir=output_dir, decreasing=decreasing, max_history=1)
        with open(os.path.join(output_dir, 'args.yaml'), 'w') as f:
            f.write(args_text)

        if 1: #args.copy_code
            # copy .py files
            files = [os.path.join(dp, f) for dp, dn, filenames in os.walk('.') for f in filenames if
                     os.path.splitext(f)[1] == '.py']
            for f in files:
                if "/code_copy/" in f: continue
                new_path = output_dir + "/code_copy/" + f
                os.makedirs(os.path.dirname(new_path), exist_ok=True)
                shutil.copyfile(f, new_path)

    if args.validate_only:
        eval_metrics = validate(
            model, loader_eval, validate_loss_fn, args,
            amp_autocast=amp_autocast, class_names=class_names,
        )
        print(eval_metrics)
        exit()

    test_acc_track=[]
    try:
        for epoch in range(start_epoch, num_epochs):
            if args.distributed and hasattr(loader_train.sampler, 'set_epoch'):
                loader_train.sampler.set_epoch(epoch)

            saver = saver if not args.no_saver else None
            train_metrics = train_one_epoch(
                epoch, model, loader_train, optimizer, train_loss_fn, args,
                lr_scheduler=lr_scheduler, saver=saver, output_dir=output_dir,
                amp_autocast=amp_autocast, loss_scaler=loss_scaler, model_ema=model_ema, mixup_fn=mixup_fn)
            # print(train_metrics.keys())

            if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                if args.local_rank == 0:
                    _logger.info("Distributing BatchNorm running means and vars")
                utils.distribute_bn(model, args.world_size, args.dist_bn == 'reduce')

            eval_metrics = validate(
                model, loader_eval, validate_loss_fn, args,
                amp_autocast=amp_autocast, class_names=class_names,
            )
            if log_writer is not None:
                lrl = [param_group['lr'] for param_group in optimizer.param_groups]
                lr = sum(lrl) / len(lrl)

                metrics_to_log = {
                    'perf/test_acc1': eval_metrics['top1'],
                    'perf/test_loss': eval_metrics['loss'],
                    'perf/train_loss': train_metrics['loss'],
                    'perf/lr': lr,
                }
                if _is_12class_multiview(args):
                    metrics_to_log['perf/test_acc4'] = eval_metrics.get('top4', 0.0)
                else:
                    metrics_to_log['perf/test_acc2'] = eval_metrics.get('top2', 0.0)
                if 'subject_vote_top1' in eval_metrics:
                    metrics_to_log['perf/subject_vote_top1'] = eval_metrics['subject_vote_top1']
                
                log_writer.log_metrics(metrics_to_log, step=epoch)

            test_acc_track.append(eval_metrics['top1'])
            stopif = True if len(test_acc_track)>1 and test_acc_track[-1]<1.0 else False

            if model_ema is not None and not args.model_ema_force_cpu:
                if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                    utils.distribute_bn(model_ema, args.world_size, args.dist_bn == 'reduce')
                ema_eval_metrics = validate(
                    model_ema.module, loader_eval, validate_loss_fn, args,
                    amp_autocast=amp_autocast, log_suffix=' (EMA)', class_names=class_names,
                )
                eval_metrics = ema_eval_metrics


                if log_writer is not None:
                    ema_metrics_to_log = {
                        'perf/test_acc1_ema': eval_metrics['top1'],
                        'perf/test_loss_ema': eval_metrics['loss']
                    }
                    log_writer.log_metrics(ema_metrics_to_log, step=epoch)

            if lr_scheduler is not None and args.lr_ep:
                # step LR for next epoch
                val_metric = None if eval_metrics is None else eval_metrics.get(eval_metric, eval_metrics.get('top1'))
                lr_scheduler.step(epoch + 1, val_metric)

            if output_dir is not None:
                append_training_summary(
                    epoch, train_metrics, eval_metrics,
                    os.path.join(output_dir, "summary.csv"),
                    write_header=(best_metric is None),
                    args=args,
                )

            if saver is not None:
                # save proper checkpoint with eval metric
                save_metric = None if eval_metrics is None else eval_metrics.get(eval_metric, eval_metrics.get('top1'))
                prev_best_epoch = best_epoch
                best_metric, best_epoch = saver.save_checkpoint(epoch, metric=save_metric)
                if (
                    args.local_rank == 0
                    and output_dir is not None
                    and best_epoch == epoch
                    and prev_best_epoch != epoch
                    and eval_metrics.get("confusion_matrix") is not None
                ):
                    if _is_12class_multiview(args):
                        cm_labels = eval_metrics.get(
                            "confusion_labels",
                            class_names if class_names else [f"class_{i}" for i in range(12)],
                        )
                    else:
                        cm_labels = eval_metrics.get(
                            "confusion_labels", _clinical_display_names(class_names),
                        )
                    cm = eval_metrics["confusion_matrix"]
                    _plot_confusion_matrix(
                        cm,
                        cm_labels,
                        os.path.join(output_dir, f"confusion_matrix_best_epoch{epoch}.png"),
                        title=f"Best epoch {epoch} (val)",
                    )


            if not np.isfinite(eval_metrics['loss']) or stopif:
                # if got None then exit
                if args.local_rank == 0:
                    _logger.info("Nan in loss, exit")
                    _logger.error("Nan in loss, exit")

                    input, target = next(iter(loader_eval))
                    input = input.cuda()

                    with torch.autograd.detect_anomaly():
                        with amp_autocast(dtype=args.dtype):
                            output = model(input)

                    print(output)

                exit(1)
                return 0

            # Early stopping check
            early_stop_patience = int(getattr(args, 'early_stop', 0) or 0)
            if early_stop_patience > 0 and best_epoch is not None:
                epochs_no_improve = epoch - best_epoch
                if epochs_no_improve >= early_stop_patience:
                    if args.local_rank == 0:
                        _logger.info(
                            'Early stopping: no improvement for %d epochs (best=%.4f at epoch %d)',
                            epochs_no_improve, best_metric, best_epoch,
                        )
                    break

    except KeyboardInterrupt:
        pass
    except SystemExit:
        pass
    if best_metric is not None:
        _logger.info('*** Best metric: {0} (epoch {1})'.format(best_metric, best_epoch))


def train_one_epoch(
        epoch, model, loader, optimizer, loss_fn, args,
        lr_scheduler=None, saver=None, output_dir=None, amp_autocast=_null_autocast,
        loss_scaler=None, model_ema=None, mixup_fn=None):

    if args.mixup_off_epoch and epoch >= args.mixup_off_epoch:
        if args.prefetcher and loader.mixup_enabled:
            loader.mixup_enabled = False
        elif mixup_fn is not None:
            mixup_fn.mixup_enabled = False

    second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
    batch_time_m = utils.AverageMeter()
    data_time_m = utils.AverageMeter()
    losses_m = utils.AverageMeter()

    model.train()

    end = time.time()
    last_idx = len(loader) - 1
    num_updates = epoch * len(loader)
    num_iters = len(loader)
    display_first = True

    if args.ampere_sparsity:
        model.enforce_mask()

    for batch_idx, (input, target) in enumerate(loader):

        if lr_scheduler is not None and not args.lr_ep:
            lr_scheduler.step_update(num_updates=(epoch * num_iters) + batch_idx + 1)

        if (batch_idx == 0) or (batch_idx % 50 == 0):
            lrl = [param_group['lr'] for param_group in optimizer.param_groups]
            lr = sum(lrl) / len(lrl)

        last_batch = batch_idx == last_idx
        data_time_m.update(time.time() - end)
        if not args.prefetcher:
            input, target = input.cuda(), target.cuda()
            if mixup_fn is not None:
                input, target = mixup_fn(input, target)
        if args.channels_last:
            input = input.contiguous(memory_format=torch.channels_last)

        with amp_autocast(dtype=args.dtype):
            output = model(input)
            loss = loss_fn(output, target)

            if args.mesa>0.0:
                if epoch/args.epochs > args.mesa_start_ratio:
                    with torch.no_grad():
                        ema_output = model_ema.module(input).data.detach()
                    kd = kdloss(output, ema_output)
                    loss += args.mesa * kd

        if not args.distributed:
            losses_m.update(loss.item(), input.size(0))

        optimizer.zero_grad()
        if loss_scaler is not None:
            loss_scaler(
                loss, optimizer,
                clip_grad=args.clip_grad, clip_mode=args.clip_mode,
                parameters=model_parameters(model, exclude_head='agc' in args.clip_mode),
                create_graph=second_order)
        else:
            if args.ampere_sparsity:
                model.enforce_mask(grad=True)

            loss.backward(create_graph=second_order)
            if args.clip_grad is not None:
                utils.dispatch_clip_grad(
                    model_parameters(model, exclude_head='agc' in args.clip_mode),
                    value=args.clip_grad, mode=args.clip_mode)

            optimizer.step()

        if model_ema is not None:
            model_ema.update(model)

        torch.cuda.synchronize()
        num_updates += 1
        batch_time_m.update(time.time() - end)
        if last_batch or batch_idx % args.log_interval == 0:

            lrl = [param_group['lr'] for param_group in optimizer.param_groups]
            lr = sum(lrl) / len(lrl)

            if args.distributed:
                reduced_loss = utils.reduce_tensor(loss.data, args.world_size)
                losses_m.update(reduced_loss.item(), input.size(0))

            if args.local_rank == 0:
                _logger.info(
                    'Train: {} [{:>4d}/{} ({:>3.0f}%)]  '
                    'Loss: {loss.val:#.4g} ({loss.avg:#.3g})  '
                    'Time: {batch_time.val:.3f}s, {rate:>7.2f}/s  '
                    '({batch_time.avg:.3f}s, {rate_avg:>7.2f}/s)  '
                    'LR: {lr:.3e}  '
                    'Data: {data_time.val:.3f} ({data_time.avg:.3f})'.format(
                        epoch,
                        batch_idx, len(loader),
                        100. * batch_idx / last_idx,
                        loss=losses_m,
                        batch_time=batch_time_m,
                        rate=input.size(0) * args.world_size / batch_time_m.val,
                        rate_avg=input.size(0) * args.world_size / batch_time_m.avg,
                        lr=lr,
                        data_time=data_time_m))

                if args.save_images and output_dir:
                    torchvision.utils.save_image(
                        input,
                        os.path.join(output_dir, 'train-batch-%d.jpg' % batch_idx),
                        padding=0,
                        normalize=True)

        if saver is not None and args.recovery_interval and (
                last_batch or (batch_idx + 1) % args.recovery_interval == 0):
            saver.save_recovery(epoch, batch_idx=batch_idx)

        if lr_scheduler is not None and args.lr_ep:
            lr_scheduler.step_update(num_updates=num_updates, metric=losses_m.avg)

        end = time.time()
        # end for

    if hasattr(optimizer, 'sync_lookahead'):
        optimizer.sync_lookahead()

    return OrderedDict([('loss', losses_m.avg)])


def validate(model, loader, loss_fn, args, amp_autocast=_null_autocast, log_suffix='', class_names=None):
    batch_time_m = utils.AverageMeter()
    losses_m = utils.AverageMeter()
    top1_m = utils.AverageMeter()
    top2_m = utils.AverageMeter()
    top4_m = utils.AverageMeter()

    num_cls = args.num_classes or 0
    use_top4 = _is_12class_multiview(args)
    topk_secondary = _eval_secondary_topk(num_cls, args)
    class_correct = torch.zeros(num_cls, dtype=torch.long)
    class_total = torch.zeros(num_cls, dtype=torch.long)
    pred_total = torch.zeros(num_cls, dtype=torch.long)

    model.eval()

    sample_paths = _dataset_sample_paths(loader.dataset)
    slice_targets: list[int] = []
    slice_preds: list[int] = []

    if args.ampere_sparsity:
        model.enforce_mask()

    end = time.time()
    last_idx = len(loader) - 1
    with torch.no_grad():
        for batch_idx, (input, target) in enumerate(loader):
            last_batch = batch_idx == last_idx
            if not args.prefetcher:
                input = input.cuda()
                target = target.cuda()
            if args.channels_last:
                input = input.contiguous(memory_format=torch.channels_last)

            with amp_autocast(dtype=args.dtype):
                output = model(input)
            if isinstance(output, (tuple, list)):
                output = output[0]

            # augmentation reduction
            reduce_factor = args.tta
            if reduce_factor > 1:
                output = output.unfold(0, reduce_factor, reduce_factor).mean(dim=2)
                target = target[0:target.size(0):reduce_factor]

            loss = loss_fn(output.float(), target)
            acc1, acc_topk = utils.accuracy(output, target, topk=(1, min(topk_secondary, output.size(1))))

            if num_cls > 0:
                pred = output.argmax(dim=1)
                for t, p in zip(target.view(-1), pred.view(-1)):
                    ti = int(t.item())
                    pi = int(p.item())
                    if ti < num_cls:
                        class_total[ti] += 1
                        if pi == ti:
                            class_correct[ti] += 1
                    if pi < num_cls:
                        pred_total[pi] += 1

            if sample_paths is not None:
                batch_size = int(target.size(0))
                base = batch_idx * batch_size
                for i in range(batch_size):
                    idx = base + i
                    if idx >= len(sample_paths):
                        break
                    slice_targets.append(int(target[i].item()))
                    slice_preds.append(int(output[i].argmax(dim=-1).item()))

            if args.distributed:
                reduced_loss = utils.reduce_tensor(loss.data, args.world_size)
                acc1 = utils.reduce_tensor(acc1, args.world_size)
                acc_topk = utils.reduce_tensor(acc_topk, args.world_size)
            else:
                reduced_loss = loss.data

            torch.cuda.synchronize()

            losses_m.update(reduced_loss.item(), input.size(0))
            top1_m.update(acc1.item(), output.size(0))
            if use_top4:
                top4_m.update(acc_topk.item(), output.size(0))
            else:
                top2_m.update(acc_topk.item(), output.size(0))

            batch_time_m.update(time.time() - end)
            end = time.time()
            if args.local_rank == 0 and (last_batch or batch_idx % args.log_interval == 0):
                log_name = 'Test' + log_suffix
                topk_line = 'Acc@1: {top1.val:>7.4f} ({top1.avg:>7.4f})'
                if use_top4:
                    topk_line += '  Acc@4: {top4.val:>7.4f} ({top4.avg:>7.4f})'
                elif num_cls >= 2:
                    topk_line += '  Acc@2: {top2.val:>7.4f} ({top2.avg:>7.4f})'
                if use_top4:
                    _logger.info(
                        ('{0}: [{1:>4d}/{2}]  '
                         'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})  '
                         'Loss: {loss.val:>7.4f} ({loss.avg:>6.4f})  '
                         + topk_line).format(
                            log_name, batch_idx, last_idx, batch_time=batch_time_m,
                            loss=losses_m, top1=top1_m, top4=top4_m))
                else:
                    _logger.info(
                        ('{0}: [{1:>4d}/{2}]  '
                         'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})  '
                         'Loss: {loss.val:>7.4f} ({loss.avg:>6.4f})  '
                         + topk_line).format(
                            log_name, batch_idx, last_idx, batch_time=batch_time_m,
                            loss=losses_m, top1=top1_m, top2=top2_m))

    if use_top4:
        metrics = OrderedDict([
            ('loss', losses_m.avg), ('top1', top1_m.avg), ('top4', top4_m.avg),
        ])
    else:
        metrics = OrderedDict([
            ('loss', losses_m.avg), ('top1', top1_m.avg), ('top2', top2_m.avg),
        ])

    if args.local_rank == 0 and num_cls > 0:
        log_name = 'Test' + log_suffix
        for c in range(num_cls):
            total = int(class_total[c])
            if total <= 0:
                continue
            name = class_names[c] if class_names and c < len(class_names) else str(c)
            acc = 100.0 * int(class_correct[c]) / total
            name_w = 20 if use_top4 else 6
            _logger.info(
                '  [%2d] %-{}s  %4d/%4d  %6.2f%%'.format(name_w),
                c, name, int(class_correct[c]), total, acc,
            )
        pred_sum = int(pred_total.sum())
        if pred_sum > 0:
            pred_parts = []
            for c in range(num_cls):
                name = class_names[c] if class_names and c < len(class_names) else str(c)
                pct = 100.0 * int(pred_total[c]) / pred_sum
                pred_parts.append(f'{name}={pct:.1f}%')
            _logger.info('%s Pred distribution: %s', log_name, ', '.join(pred_parts))

    if (
        args.local_rank == 0
        and sample_paths
        and len(slice_targets) == len(sample_paths)
        and len(slice_preds) == len(sample_paths)
    ):
        num_base = getattr(loader.dataset, 'num_base_classes', None)
        log_name = 'Test' + log_suffix
        if use_top4 and num_base:
            clin_targets = _collapse_multiview_to_clinical(slice_targets, num_base)
            clin_preds = _collapse_multiview_to_clinical(slice_preds, num_base)
            subj_clin = _compute_subject_slice_vote(sample_paths, clin_targets, clin_preds)
            subj_12 = _compute_subject_slice_vote(sample_paths, slice_targets, slice_preds)
            _logger.info(
                '%s Subject slice vote (clinical 4-class, majority): Acc@1=%.2f%% '
                '(%d scans, avg %.1f slices/scan)',
                log_name, subj_clin["subject_vote_top1"], subj_clin["subject_n"],
                subj_clin.get("slices_per_scan_avg", 0.0),
            )
            _logger.info(
                '%s Subject slice vote (12-class composite): Acc@1=%.2f%%',
                log_name, subj_12["subject_vote_top1"],
            )
            metrics['subject_vote_top1'] = subj_clin['subject_vote_top1']
            metrics['subject_vote_balanced'] = subj_clin.get('subject_vote_balanced', 0.0)
            metrics['subject_vote_min_recall'] = subj_clin.get('subject_vote_min_recall', 0.0)
            metrics['subject_vote_top1_12class'] = subj_12['subject_vote_top1']
            metrics['subject_clinical_top1'] = subj_clin['subject_vote_top1']
            metrics['subject_n'] = subj_clin['subject_n']
            pcr = subj_clin.get('subject_per_class_recall') or {}
            if pcr:
                pcr_parts = []
                for c in sorted(pcr.keys()):
                    cname = CLINICAL_4CLASS_ORDER[c] if c < len(CLINICAL_4CLASS_ORDER) else str(c)
                    pcr_parts.append(f'{cname}={pcr[c]:.1f}%')
                _logger.info(
                    '%s Subject balanced=%.2f%%  min-recall=%.2f%%  [per-class: %s]',
                    log_name, subj_clin.get('subject_vote_balanced', 0.0),
                    subj_clin.get('subject_vote_min_recall', 0.0), ', '.join(pcr_parts),
                )
        else:
            subj_m = _compute_subject_slice_vote(sample_paths, slice_targets, slice_preds)
            _logger.info(
                '%s Subject slice vote (majority, auxiliary): Acc@1=%.2f%% '
                '(%d scans, avg %.1f slices/scan)',
                log_name, subj_m["subject_vote_top1"], subj_m["subject_n"],
                subj_m.get("slices_per_scan_avg", 0.0),
            )
            metrics['subject_vote_top1'] = subj_m['subject_vote_top1']
            metrics['subject_vote_balanced'] = subj_m.get('subject_vote_balanced', 0.0)
            metrics['subject_vote_min_recall'] = subj_m.get('subject_vote_min_recall', 0.0)
            metrics['subject_clinical_top1'] = subj_m['subject_vote_top1']
            metrics['subject_n'] = subj_m['subject_n']
            pcr = subj_m.get('subject_per_class_recall') or {}
            if pcr:
                pcr_parts = []
                for c in sorted(pcr.keys()):
                    cname = class_names[c] if class_names and c < len(class_names) else str(c)
                    pcr_parts.append(f'{cname}={pcr[c]:.1f}%')
                _logger.info(
                    '%s Subject balanced=%.2f%%  min-recall=%.2f%%  [per-class: %s]',
                    log_name, subj_m.get('subject_vote_balanced', 0.0),
                    subj_m.get('subject_vote_min_recall', 0.0), ', '.join(pcr_parts),
                )

        try:
            from sklearn.metrics import confusion_matrix as sk_confusion_matrix
            cm = sk_confusion_matrix(slice_targets, slice_preds, labels=list(range(num_cls)))
            if use_top4:
                if class_names and len(class_names) == num_cls:
                    display_names = list(class_names)
                else:
                    display_names = [f"class_{i}" for i in range(num_cls)]
                cm_ordered = cm
            else:
                display_names = _clinical_display_names(class_names)
                cm_ordered = _reorder_confusion_matrix(
                    cm, class_names or display_names, display_names,
                )
            metrics['confusion_matrix'] = cm_ordered
            metrics['confusion_labels'] = display_names
        except ImportError:
            _logger.warning('sklearn not installed; skip confusion matrix.')

    elif args.local_rank == 0 and not sample_paths:
        _logger.warning('Subject vote / confusion matrix skipped: cannot read dataset sample paths.')

    return metrics

if __name__ == '__main__':
    main()