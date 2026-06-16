#!/usr/bin/env python3
"""Count parameters for mamba2vision / mamba_vision T2 (3-class)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import models  # noqa: F401
from models import create_model


def count_model(name: str, num_classes: int = 3) -> None:
    m = create_model(name, pretrained=False, num_classes=num_classes)
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)

    by_type: dict[str, int] = {}
    for mod in m.modules():
        cn = type(mod).__name__
        if cn in ("BiMamba2VisionMixer", "Mamba2VisionMixer", "MambaVisionMixer", "Attention"):
            n = sum(p.numel() for p in mod.parameters(recurse=False))
            if n:
                by_type[cn] = by_type.get(cn, 0) + n

    def _params_class(class_name: str) -> int:
        return sum(
            p.numel()
            for mod in m.modules()
            if type(mod).__name__ == class_name
            for p in mod.parameters()
        )

    n_bimamba = sum(1 for mod in m.modules() if type(mod).__name__ == "BiMamba2VisionMixer")
    n_sub = sum(
        getattr(mod, "num_directions", 0)
        for mod in m.modules()
        if type(mod).__name__ == "BiMamba2VisionMixer"
    )
    p_bimamba = _params_class("BiMamba2VisionMixer")
    p_attn = _params_class("Attention")
    p_head = sum(p.numel() for p in m.head.parameters()) if hasattr(m, "head") else 0
    p_rest = total - p_bimamba - p_attn - p_head

    print(f"\n=== {name} (num_classes={num_classes}) ===")
    print(f"Total:     {total:>12,}  ({total / 1e6:.4f} M)")
    print(f"Trainable: {trainable:>12,}  ({trainable / 1e6:.4f} M)")
    if n_bimamba:
        dirs = n_sub // n_bimamba if n_bimamba else 0
        print(f"BiMamba2 blocks: {n_bimamba}  ({dirs} hướng/block → {n_sub} Mamba2 sub-mixers)")
        print(f"  └─ params in BiMamba (all directions): {p_bimamba:,} ({p_bimamba/1e6:.3f} M)")
    print(f"Attention blocks:  {p_attn:,} ({p_attn/1e6:.3f} M)")
    print(f"Classifier head:   {p_head:,}")
    print(f"Rest (stem/conv/MLP/norm): {p_rest:,} ({p_rest/1e6:.3f} M)")


if __name__ == "__main__":
    for model_name in ("mamba2vision_T2", "mamba_vision_T2"):
        try:
            count_model(model_name)
        except Exception as e:
            print(f"\n=== {model_name} FAILED ===\n{e}")
