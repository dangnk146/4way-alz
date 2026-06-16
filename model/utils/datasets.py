"""Code for getting the data loaders."""

import numpy as np
import torch
import torchvision.datasets as dset
import torchvision.transforms as transforms
try:
    from torch._utils import _accumulate
except ImportError:
    from itertools import accumulate as _accumulate
from timm.data import IterableImageDataset, ImageDataset, create_loader, resolve_data_config, Mixup, FastCollateMixup, AugMixDataset


def get_loaders(args, mode='eval', dataset=None):
    """Get data loaders for required dataset."""
    if dataset is None:
        dataset = args.dataset
    if dataset == 'imagenet':
        return get_imagenet_loader(args, mode)
    else:
        if mode == 'search':
            return get_loaders_search(args)
        elif mode == 'eval':
            return get_loaders_eval(dataset, args)


class Subset_imagenet(torch.utils.data.Dataset):
    r"""
    Subset of a dataset at specified indices.

    Args:
        dataset (Dataset): The whole Dataset
        indices (sequence): Indices in the whole set selected for subset
    """

    def __init__(self, dataset , indices) -> None:
        self.dataset = dataset
        self.indices = indices
        self.transform = None

    def __getitem__(self, idx):
        img, target = self.dataset[self.indices[idx]]

        if self.transform is not None:
            img = self.transform(img)

        return img, target

    def __len__(self):
        return len(self.indices)


def get_loaders_eval(dataset, args):
    """Get train and valid loaders for cifar10/tiny imagenet."""

    if dataset == 'cifar10':
        num_classes = 10
        train_transform, valid_transform = _data_transforms_cifar10(args)
        train_data = dset.CIFAR10(
            root=args.data, train=True, download=True, transform=train_transform)
        valid_data = dset.CIFAR10(
            root=args.data, train=False, download=True, transform=valid_transform)
    elif dataset == 'cifar100':
        num_classes = 100
        train_transform, valid_transform = _data_transforms_cifar10(args)
        train_data = dset.CIFAR100(
            root=args.data, train=True, download=True, transform=train_transform)
        valid_data = dset.CIFAR100(
            root=args.data, train=False, download=True, transform=valid_transform)

    train_sampler, valid_sampler = None, None
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_data)

        valid_sampler = torch.utils.data.distributed.DistributedSampler(
            valid_data)

    train_queue = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler, pin_memory=True, num_workers=16)

    valid_queue = torch.utils.data.DataLoader(
        valid_data, batch_size=args.batch_size, shuffle=False,
        sampler=valid_sampler, pin_memory=True, num_workers=16)

    return train_queue, valid_queue, num_classes


def get_loaders_search(args):
    """Get train and valid loaders for cifar10/tiny imagenet."""

    if args.dataset == 'cifar10':
        num_classes = 10
        train_transform, _ = _data_transforms_cifar10(args)
        train_data = dset.CIFAR10(
            root=args.data, train=True, download=True, transform=train_transform)
    elif args.dataset == 'cifar100':
        num_classes = 100
        train_transform, _ = _data_transforms_cifar10(args)
        train_data = dset.CIFAR100(
            root=args.data, train=True, download=True, transform=train_transform)

    num_train = len(train_data)
    print('Found %d samples' % (num_train))
    sub_num_train = int(np.floor(args.train_portion * num_train))
    sub_num_valid = num_train - sub_num_train

    sub_train_data, sub_valid_data = my_random_split(
        train_data, [sub_num_train, sub_num_valid], seed=0)
    print('Train: Split into %d samples' % (len(sub_train_data)))
    print('Valid: Split into %d samples' % (len(sub_valid_data)))

    train_sampler, valid_sampler = None, None
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            sub_train_data)
        valid_sampler = torch.utils.data.distributed.DistributedSampler(
            sub_valid_data)

    train_queue = torch.utils.data.DataLoader(
        sub_train_data, batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler, pin_memory=True, num_workers=16, drop_last=True)

    valid_queue = torch.utils.data.DataLoader(
        sub_valid_data, batch_size=args.batch_size,
        shuffle=(valid_sampler is None),
        sampler=valid_sampler, pin_memory=True, num_workers=16, drop_last=True)

    return train_queue, valid_queue, num_classes

################################################################################
# ImageNet
################################################################################
def get_imagenet_loader(args, mode='eval', testdir = ""):
    """Get train/val for imagenet."""
    traindir = os.path.join(args.data, 'train')
    validdir = os.path.join(args.data, 'val')
    print("verify testing path")
    if len(testdir) < 2:
        testdir = os.path.join("../ImageNetV2/", 'test')
        # print("\n\n\n loading imagenet v2 \n\n\n")
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    downscale = 1
    val_transform = transforms.Compose([
        transforms.Resize(args.resize//downscale),
        transforms.CenterCrop(args.resolution//downscale),
        transforms.ToTensor(),
        normalize,
    ])
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.resolution//downscale),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    if mode == 'eval':
        if 'lmdb' in args.data:
            train_data = imagenet_lmdb_dataset(
                traindir, transform=train_transform)
            valid_data = imagenet_lmdb_dataset(
                validdir, transform=val_transform)
        else:
            train_data = dset.ImageFolder(traindir, transform=train_transform)
            valid_data = dset.ImageFolder(validdir, transform=val_transform)

        train_sampler, valid_sampler = None, None
        if args.distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_data)

            valid_sampler = torch.utils.data.distributed.DistributedSampler(
                valid_data)

        train_queue = torch.utils.data.DataLoader(
            train_data, batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            pin_memory=True, num_workers=16, sampler=train_sampler, drop_last=True)

        valid_queue = torch.utils.data.DataLoader(
            valid_data, batch_size=args.batch_size, shuffle=(valid_sampler is None),
            pin_memory=True, num_workers=16, sampler=valid_sampler)
    elif mode == 'search':
        if 'lmdb' in args.data:
            train_data = imagenet_lmdb_dataset(
                traindir, transform=val_transform)
        else:
            train_data = dset.ImageFolder(traindir, val_transform)

        num_train = len(train_data)
        print('Found %d samples' % (num_train))
        sub_num_train = int(np.floor(args.train_portion * num_train))
        sub_num_valid = num_train - sub_num_train

        sub_train_data, sub_valid_data = my_random_split(
            train_data, [sub_num_train, sub_num_valid], seed=0)
        print('Train: Split into %d samples' % (len(sub_train_data)))
        print('Valid: Split into %d samples' % (len(sub_valid_data)))

        train_sampler, valid_sampler = None, None
        if args.distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                sub_train_data)
            valid_sampler = torch.utils.data.distributed.DistributedSampler(
                sub_valid_data)

        train_queue = torch.utils.data.DataLoader(
            sub_train_data, batch_size=args.batch_size,
            sampler=train_sampler, shuffle=(train_sampler is None),
            pin_memory=True, num_workers=16, drop_last=True)

        valid_queue = torch.utils.data.DataLoader(
            sub_valid_data, batch_size=args.batch_size,
            sampler=valid_sampler, shuffle=(valid_sampler is None),
            pin_memory=True, num_workers=16, drop_last=False)


    elif mode == 'timm':
        if 'lmdb' in args.data:
            train_data = imagenet_lmdb_dataset(
                traindir, transform=None)
            valid_data = imagenet_lmdb_dataset(
                traindir, transform=val_transform)
        else:
            train_data =  ImageDataset(traindir)
            valid_data = dset.ImageFolder(traindir, transform=val_transform)

        train_interpolation = 'bicubic'
        train_queue = create_loader(
            train_data,
            input_size=args.resize // downscale,
            batch_size=args.batch_size,
            is_training=True,
            use_prefetcher=True,
            no_aug=False,
            re_prob=0.2,
            re_mode="pixel",
            re_count=1,
            re_split=False,
            scale=[0.08, 1.0],
            ratio=[0.75, 1.3333333333333333],
            hflip=0.5,
            vflip=0.0,
            color_jitter=0.4,
            auto_augment="rand-m9-mstd0.5",
            num_aug_splits=0,
            interpolation=train_interpolation,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            num_workers=16,
            distributed=args.distributed,
            collate_fn=None,
            pin_memory=False,
            use_multi_epochs_loader=False
        )

        num_train = len(valid_data)
        print('Found %d samples' % (num_train))
        sub_num_train = int(np.floor(args.train_portion * num_train))
        sub_num_valid = num_train - sub_num_train

        _, sub_valid_data = my_random_split(
            valid_data, [sub_num_train, sub_num_valid], seed=0)

        print('Valid: Split into %d samples' % (len(sub_valid_data)))

        train_sampler, valid_sampler = None, None
        if args.distributed:
            valid_sampler = torch.utils.data.distributed.DistributedSampler(
                sub_valid_data)

        valid_queue = torch.utils.data.DataLoader(
            sub_valid_data, batch_size=args.batch_size,
            shuffle=(valid_sampler is None),
            sampler=valid_sampler, pin_memory=True, num_workers=16, drop_last=False)

    elif mode == 'timm2':
        if 'lmdb' in args.data:
            train_data = imagenet_lmdb_dataset(
                traindir, transform=None)
            valid_data = imagenet_lmdb_dataset(
                traindir, transform=val_transform)
        else:
            train_data =  ImageDataset(traindir)

        valid_data = ImageDataset(testdir)

        train_interpolation = "bicubic"
        train_queue = create_loader(
            train_data,
            input_size=args.resize // downscale,
            batch_size=args.batch_size,
            is_training=True,
            use_prefetcher=True,
            no_aug=False,
            re_prob=0.2,
            re_mode="pixel",
            re_count=1,
            re_split=False,
            scale=[0.08, 1.0],
            ratio=[0.75, 1.3333333333333333],
            hflip=0.5,
            vflip=0.0,
            color_jitter=0.4,
            auto_augment="rand-m9-mstd0.5",
            num_aug_splits=0,
            # interpolation=train_interpolation,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            num_workers=16,
            distributed=args.distributed,
            collate_fn=None,
            pin_memory=False,
            use_multi_epochs_loader=False
        )
        valid_queue = create_loader(
            valid_data,
            input_size=args.resize // downscale,
            batch_size=args.batch_size,
            is_training=False,
            use_prefetcher=True,
            interpolation=train_interpolation,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            num_workers=16,
            distributed=args.distributed,
            crop_pct=0.875,
            color_jitter=0.4,
            pin_memory=False,
        )

    elif mode == 'timm3':
        # with test set from ImageNetV2 test split
        if 'lmdb' in args.data:
            train_data = imagenet_lmdb_dataset(
                traindir, transform=None)
            valid_data = imagenet_lmdb_dataset(
                traindir, transform=val_transform)
        else:
            train_data = ImageDataset(traindir)

        valid_data = ImageDataset(testdir)
        # valid_data = ImageDataset(traindir)

        train_interpolation = 'bicubic'
        train_queue = create_loader(
            train_data,
            input_size=args.resize // downscale,
            batch_size=args.batch_size,
            is_training=True,
            use_prefetcher=True,
            no_aug=False,
            re_prob=0.2,
            re_mode="pixel",
            re_count=1,
            re_split=False,
            scale=[0.08, 1.0],
            ratio=[0.75, 1.3333333333333333],
            hflip=0.5,
            vflip=0.0,
            color_jitter=0.4,
            auto_augment="rand-m9-mstd0.5",
            num_aug_splits=0,
            interpolation=train_interpolation,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            # num_workers=16,
            num_workers=8,
            distributed=args.distributed,
            collate_fn=None,
            pin_memory=False,
            use_multi_epochs_loader=False
        )

        valid_queue = create_loader(
            valid_data,
            input_size=args.resize // downscale,
            batch_size=args.batch_size * 4,
            is_training=True,
            use_prefetcher=True,
            interpolation=train_interpolation,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            # num_workers=16,
            num_workers=8,
            distributed=args.distributed,
            crop_pct=0.875,
            color_jitter=0.0,
            pin_memory=False,
        )

    return train_queue, valid_queue, 1000

################################################################################


def my_random_split(dataset, lengths, seed=0):
    """
    Randomly split a dataset into non-overlapping new datasets of given lengths.

    Arguments:
        dataset (Dataset): Dataset to be split
        lengths (sequence): lengths of splits to be produced
    """
    if sum(lengths) != len(dataset):
        raise ValueError(
            "Sum of input lengths does not equal the length of the input dataset!")
    g = torch.Generator()
    g.manual_seed(seed)
    indices = torch.randperm(sum(lengths), generator=g)
    return [Subset_imagenet(dataset, indices[offset - length:offset]) for offset, length in zip(_accumulate(lengths), lengths)]
################################################################################


def my_random_split_perc(dataset, percent_train, seed=0):
    """
    Randomly split a dataset into non-overlapping new datasets of given lengths.

    Arguments:
        dataset (Dataset): Dataset to be split
        percent_train (float): portion of the dataset to be used for training
    """

    num_train = len(dataset)
    print('Found %d samples' % (num_train))
    sub_num_train = int(np.floor(percent_train * num_train))
    sub_num_valid = num_train - sub_num_train
    dataset_train, dataset_validation = my_random_split(dataset, [sub_num_train, sub_num_valid], seed=seed)
    print('Train: Split into %d samples' % (len(dataset)))


    return [dataset_train, dataset_validation]


################################################################################
# ImageNet - LMDB
################################################################################

import io
import os
try:
    import lmdb
except:
    pass
import torch
from torchvision import datasets
from PIL import Image


def lmdb_loader(path, lmdb_data):
    # In-memory binary streams
    with lmdb_data.begin(write=False, buffers=True) as txn:
        bytedata = txn.get(path.encode('ascii'))
    img = Image.open(io.BytesIO(bytedata))
    return img.convert('RGB')


def imagenet_lmdb_dataset(
        root, transform=None, target_transform=None,
        loader=lmdb_loader):
    if root.endswith('/'):
        root = root[:-1]
    pt_path = os.path.join(
        root + '_faster_imagefolder.lmdb.pt')
    lmdb_path = os.path.join(
        root + '_faster_imagefolder.lmdb')
    if os.path.isfile(pt_path) and os.path.isdir(lmdb_path):
        print('Loading pt {} and lmdb {}'.format(pt_path, lmdb_path))
        data_set = torch.load(pt_path)
    else:
        data_set = datasets.ImageFolder(
            root, None, None, None)
        torch.save(data_set, pt_path, pickle_protocol=4)
        print('Saving pt to {}'.format(pt_path))
        print('Building lmdb to {}'.format(lmdb_path))
        env = lmdb.open(lmdb_path, map_size=1e12)
        with env.begin(write=True) as txn:
            for path, class_index in data_set.imgs:
                with open(path, 'rb') as f:
                    data = f.read()
                txn.put(path.encode('ascii'), data)
    data_set.lmdb_data = lmdb.open(
        lmdb_path, readonly=True, max_readers=1, lock=False, readahead=False,
        meminit=False)
    # reset transform and target_transform
    data_set.samples = data_set.imgs
    data_set.transform = transform
    data_set.target_transform = target_transform
    data_set.loader = lambda path: loader(path, data_set.lmdb_data)
    return data_set


if __name__ == '__main__':
    import torch.distributed as dist
    import argparse
    import matplotlib
    matplotlib.use('tkagg')
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser('Cell search')
    args = parser.parse_args()
    args.data = '/data/datasets/imagenet_lmdb/'
    args.train_portion = 0.9
    args.batch_size = 48
    args.seed = 1
    args.local_rank = 0

    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '6020'
    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend='nccl', init_method='env://', rank=0, world_size=1)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    q1, q2, _ = get_imagenet_loader(args, mode='search')

    iterator = iter(q1)
    input_search, target_search = next(iterator)

    print(len(q1), len(q2))
    ind = 0
    for batch, target in q1:
        """
        img = batch[0].numpy().transpose(1, 2, 0)[:, :, 0]
        plt.imshow(img)
        plt.show()
        plt.pause(1.)
        """
        if ind % 100 == 0:
            print(ind)
        ind += 1

    t1, t2, _ = get_imagenet_loader(args, mode='eval')
    print(len(t1), len(t2))
    for batch, target in t1:
        img = batch[0].numpy().transpose(1, 2, 0)[:, :, 0]
        plt.imshow(img)
        plt.show()
        plt.pause(1.)
        break


################################################################################
# Alzheimer Multi-View Dataset
# Matches HTFVMamba2Vision input: (B, 15, C, H, W) = 3 views × 5 slices
#
# Dataset structure on disk (created by select_top_slices.py):
#   <root>/
#       <label>/                       e.g. CN, MCI, AD
#           <patient_id>/
#               axial/                 00.png … 04.png  (5 slices)
#               oblique_coronal_30/    00.png … 04.png
#               sagittal/              00.png … 04.png
################################################################################

from PIL import Image
import random


class AlzMultiViewDataset(torch.utils.data.Dataset):
    """
    Loads 3 MRI views × 5 slices per patient session as a single stacked tensor.

    Output:
        images : FloatTensor of shape (15, C, H, W)
                 order: [axial_0..4, oblique_coronal_30_0..4, sagittal_0..4]
        label  : int (class index)
    """

    VIEWS_DEFAULT = ("axial", "oblique_coronal_30", "sagittal")

    def __init__(
        self,
        root: str,
        split: str = "train",
        views=None,
        slices: int = 5,
        img_size: int = 224,
        transform=None,
        class_to_idx=None,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.views = list(views or self.VIEWS_DEFAULT)
        self.slices = slices
        self.img_size = img_size
        self.transform = transform

        # We assume the first view has the class folders
        base_view_dir = os.path.join(root, self.views[0], split)
        class_dirs = sorted(
            d for d in os.listdir(base_view_dir) if os.path.isdir(os.path.join(base_view_dir, d))
        )
        if class_to_idx is not None:
            self.class_to_idx = class_to_idx
        else:
            # Use clinical progression order; fall back to alphabetical for unknown labels
            CLINICAL_ORDER = ["CN", "EMCI", "MCI", "LMCI", "AD"]
            ordered = [c for c in CLINICAL_ORDER if c in class_dirs]
            ordered += sorted(c for c in class_dirs if c not in CLINICAL_ORDER)
            self.class_to_idx = {cls: i for i, cls in enumerate(ordered)}
        self.classes = list(self.class_to_idx.keys())

        # Collect valid samples by grouping images by patient session prefix
        self.samples = []
        self.targets = []
        for cls in class_dirs:
            if cls not in self.class_to_idx:
                continue
            label_idx = self.class_to_idx[cls]
            cls_dir = os.path.join(base_view_dir, cls)
            
            # Group files by prefix (e.g., 002_S_0816_2006-09-29_14_09_26.0)
            prefixes = set()
            for fname in os.listdir(cls_dir):
                if fname.endswith(".png"):
                    prefix = fname.rsplit("_", 1)[0]
                    prefixes.add(prefix)
            
            for prefix in sorted(list(prefixes)):
                # Check if this prefix exists in all views
                valid = True
                for view in self.views:
                    view_cls_dir = os.path.join(root, view, split, cls)
                    if not os.path.isdir(view_cls_dir):
                        valid = False
                        break
                    # Check if at least one file with this prefix exists
                    has_files = any(f.startswith(prefix) for f in os.listdir(view_cls_dir) if f.endswith(".png"))
                    if not has_files:
                        valid = False
                        break
                
                if valid:
                    self.samples.append((cls, prefix, label_idx))
                    self.targets.append(label_idx)

        self._base_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cls_name, prefix, label = self.samples[idx]
        all_slices = []
        for view in self.views:
            view_cls_dir = os.path.join(self.root, view, self.split, cls_name)
            # Find all files matching the prefix
            files = sorted([f for f in os.listdir(view_cls_dir) if f.startswith(prefix) and f.endswith(".png")])
            files = files[:self.slices]
            # Pad with last file if fewer than expected
            while len(files) < self.slices:
                files.append(files[-1] if files else "00.png")
            
            for fname in files:
                img_path = os.path.join(view_cls_dir, fname)
                img = Image.open(img_path).convert("RGB")
                tensor = self._base_transform(img)
                if self.transform is not None:
                    tensor = self.transform(tensor)
                all_slices.append(tensor)
        
        # Stack: (15, C, H, W)
        return torch.stack(all_slices, dim=0), label


def create_alz_loaders(
    root: str,
    batch_size: int = 16,
    img_size: int = 224,
    train_ratio: float = 0.8,  # Ignored, splits are read from kfold folders
    num_workers: int = 8,
    seed: int = 42,
    views=None,
    slices: int = 5,
    distributed: bool = False,
    train_aug: bool = True,
    pin_memory: bool = True,
):
    """
    Build train/val DataLoaders for AlzMultiViewDataset reading directly from k-fold splits.
    """
    train_aug_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]) if train_aug else None

    dataset_train = AlzMultiViewDataset(
        root=root,
        split="train",
        views=views,
        slices=slices,
        img_size=img_size,
        transform=train_aug_transform,
    )
    dataset_val = AlzMultiViewDataset(
        root=root,
        split="val",
        views=views,
        slices=slices,
        img_size=img_size,
        transform=None,
        class_to_idx=dataset_train.class_to_idx,
    )

    num_classes = len(dataset_train.classes)

    train_sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset_train)
        if distributed else None
    )
    val_sampler = (
        torch.utils.data.distributed.DistributedSampler(dataset_val, shuffle=False)
        if distributed else None
    )

    loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    loader_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(
        f"[AlzMultiViewDataset] classes={dataset_train.classes} → {dataset_train.class_to_idx}\n"
        f"  Train: {len(dataset_train)}  |  Val: {len(dataset_val)}"
    )

    # Compute inverse-frequency class weights from TRAIN split only
    from collections import Counter
    counts = Counter(dataset_train.targets)
    n_samples = len(dataset_train.targets)
    n_classes = len(dataset_train.classes)
    
    weights = torch.tensor(
        [n_samples / (n_classes * counts.get(c, 1)) for c in range(n_classes)],
        dtype=torch.float32,
    )
    weights = weights / weights.mean()
    cls_names = [k for k, v in sorted(dataset_train.class_to_idx.items(), key=lambda x: x[1])]
    print(f"  Class weights   : { {cls_names[i]: round(weights[i].item(), 4) for i in range(n_classes)} }")

    return loader_train, loader_val, num_classes, weights


################################################################################
# Single-View Alzheimer Dataset
# Each slice is an INDEPENDENT sample → output (C, H, W) per __getitem__
# Used to pre-train 3 separate MambaVision backbones (axial / oblique / sagittal)
################################################################################

class AlzSingleViewDataset(torch.utils.data.Dataset):
    """
    Flattened single-view variant of AlzMultiViewDataset.

    Each patient contributes `slices` independent training samples.
    Output per __getitem__: (FloatTensor[C,H,W], label_int)

    Args:
        root   : dataset root (same structure as AlzMultiViewDataset)
        view   : single view folder name, e.g. "axial"
        slices : number of slices per patient (default 5)
        img_size: resize target
        transform: optional extra per-image transform
        class_to_idx: if None, uses clinical ordering CN→0 MCI→1 AD→2 …
    """

    def __init__(
        self,
        root: str,
        view: str = "axial",
        slices: int = 5,
        img_size: int = 224,
        transform=None,
        class_to_idx=None,
    ):
        super().__init__()
        # Reuse AlzMultiViewDataset just to get the class mapping + valid patients
        _ref = AlzMultiViewDataset(
            root=root,
            views=[view],
            slices=slices,
            img_size=img_size,
            class_to_idx=class_to_idx,
        )
        self.class_to_idx = _ref.class_to_idx
        self.classes      = _ref.classes
        self._base_transform = _ref._base_transform
        self.transform    = transform

        # Build flat sample list: one entry per slice
        self.samples = []   # (img_path, label)
        self.targets = []
        for patient_dir, label in _ref.samples:
            view_dir = os.path.join(patient_dir, view)
            files = sorted(f for f in os.listdir(view_dir) if f.endswith(".png"))[:slices]
            while len(files) < slices:
                files.append(files[-1] if files else "00.png")
            for fname in files:
                self.samples.append((os.path.join(view_dir, fname), label))
                self.targets.append(label)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        tensor = self._base_transform(img)
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, label


def create_alz_single_view_loaders(
    root: str,
    view: str = "axial",
    batch_size: int = 32,
    img_size: int = 224,
    train_ratio: float = 0.8,
    num_workers: int = 8,
    seed: int = 42,
    slices: int = 5,
    distributed: bool = False,
    train_aug: bool = True,
    pin_memory: bool = True,
):
    """
    Build train/val DataLoaders for a single MRI view.
    Stratified 80/20 split at PATIENT level (not slice level) to prevent leakage.

    Returns:
        loader_train, loader_val, num_classes, class_weights
    """
    full_dataset = AlzSingleViewDataset(
        root=root, view=view, slices=slices, img_size=img_size,
    )
    num_classes = len(full_dataset.classes)

    # ── stratified split at PATIENT level ───────────────────────────────────
    # group slice indices by (patient_prefix, label)
    from collections import defaultdict
    rng = random.Random(seed)
    patient_to_indices = defaultdict(list)
    patient_to_label   = {}
    for i, (img_path, label) in enumerate(full_dataset.samples):
        # patient key = parent of view_dir
        patient_key = os.path.basename(os.path.dirname(os.path.dirname(img_path)))
        patient_to_indices[patient_key].append(i)
        patient_to_label[patient_key] = label

    by_class = defaultdict(list)
    for pat, lbl in patient_to_label.items():
        by_class[lbl].append(pat)

    train_indices, val_indices = [], []
    for lbl, pats in by_class.items():
        pats = list(pats)
        rng.shuffle(pats)
        n_train = max(1, int(len(pats) * train_ratio))
        for pat in pats[:n_train]:
            train_indices.extend(patient_to_indices[pat])
        for pat in pats[n_train:]:
            val_indices.extend(patient_to_indices[pat])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    train_aug_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]) if train_aug else None

    class _AugSubset(torch.utils.data.Dataset):
        def __init__(self, base, indices, aug=None):
            self.base = base; self.indices = indices; self.aug = aug
        def __len__(self): return len(self.indices)
        def __getitem__(self, idx):
            img, label = self.base[self.indices[idx]]
            if self.aug: img = self.aug(img)
            return img, label

    dataset_train = _AugSubset(full_dataset, train_indices, aug=train_aug_transform)
    dataset_val   = _AugSubset(full_dataset, val_indices,   aug=None)

    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset_train) if distributed else None
    val_sampler   = torch.utils.data.distributed.DistributedSampler(dataset_val, shuffle=False) if distributed else None

    loader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=batch_size,
        shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=batch_size,
        shuffle=False, sampler=val_sampler,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )

    # class weights from train slices
    from collections import Counter
    counts = Counter(full_dataset.targets[i] for i in train_indices)
    n_samples = len(train_indices)
    weights = torch.tensor(
        [n_samples / (num_classes * counts.get(c, 1)) for c in range(num_classes)],
        dtype=torch.float32,
    )
    weights = weights / weights.mean()
    cls_names = [k for k, v in sorted(full_dataset.class_to_idx.items(), key=lambda x: x[1])]

    print(
        f"[AlzSingleViewDataset] view={view} | classes={full_dataset.classes} → {full_dataset.class_to_idx}\n"
        f"  Slices  train: {len(dataset_train)}  |  val: {len(dataset_val)}\n"
        f"  Class weights: { {cls_names[i]: round(weights[i].item(), 4) for i in range(num_classes)} }"
    )
    return loader_train, loader_val, num_classes, weights
