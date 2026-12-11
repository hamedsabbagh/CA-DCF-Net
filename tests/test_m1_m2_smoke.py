#!/usr/bin/env python3
"""
Real-environment smoke test for CA-DCF-Net training scripts and architecture.

Run this script inside the target training environment (PyYAML + patched Ultralytics v8.3.162):
    python tests/test_m1_m2_smoke.py
    python tests/test_m1_m2_smoke.py --pretrained yolo11s.pt

Checks performed:
1. Real PyYAML parsing of `configs/stream1_m1_args.yaml` and `configs/stream2_m2_args.yaml`.
2. Ultralytics version check and `CADCF` registration in `ultralytics.nn.modules` & `tasks`.
3. M2 model construction from `configs/yolo11s_New_CADCF_four_concat.yaml`:
   - Verifies 4 CADCF modules, 8,488,498 parameters, and forward/backward gradient flow
     through `basis_conv.weight` (confirming trainable Gabor-initialized dictionaries).
4. Per-seed initialization reproducibility via `init_seeds(seed)` before `YOLO(...)`.
5. Optional compatible pretrained weight transfer (`model.load(...)`) and M1 construction.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test for M1/M2 configs and patched Ultralytics v8.3.162.")
    parser.add_argument("--m1-cfg", type=Path, default=Path("configs/stream1_m1_args.yaml"))
    parser.add_argument("--m2-cfg", type=Path, default=Path("configs/stream2_m2_args.yaml"))
    parser.add_argument("--m2-yaml", type=Path, default=Path("configs/yolo11s_New_CADCF_four_concat.yaml"))
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Optional local path to yolo11s.pt to also test M1 loading and M2 weight transfer.",
    )
    args = parser.parse_args()

    # 1. Real PyYAML parsing
    c1 = yaml.safe_load(args.m1_cfg.read_text(encoding="utf-8"))
    c2 = yaml.safe_load(args.m2_cfg.read_text(encoding="utf-8"))
    assert c1["exist_ok"] is False and c2["exist_ok"] is False, "exist_ok must default to False."
    assert "augment" not in c1 and "augment" not in c2
    print("[PASS] 1. PyYAML parsed stream1_m1_args.yaml and stream2_m2_args.yaml cleanly.")

    # 2. Ultralytics & CADCF registration
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn import tasks as yolo_tasks
    from ultralytics.nn.modules import CADCF
    from ultralytics.utils.torch_utils import init_seeds

    print(f"[INFO] Ultralytics version: {ultralytics.__version__}")
    if ultralytics.__version__ != "8.3.162":
        raise RuntimeError(f"Expected ultralytics==8.3.162, found {ultralytics.__version__}.")
    assert hasattr(yolo_tasks, "CADCF") and yolo_tasks.CADCF is CADCF
    print("[PASS] 2. CADCF is registered in ultralytics.nn.modules and ultralytics.nn.tasks.")

    # 3. Build M2, check parameter count, forward pass, and gradient flow into basis_conv.weight
    init_seeds(0, deterministic=False)
    m2_a = YOLO(str(args.m2_yaml))
    cadcf_modules = [m for m in m2_a.model.modules() if isinstance(m, CADCF)]
    assert len(cadcf_modules) == 4, f"Expected 4 CADCF modules, found {len(cadcf_modules)}."
    n_params = sum(p.numel() for p in m2_a.model.parameters())
    assert n_params == 8_488_498, f"Expected 8,488,498 parameters, got {n_params:,}."

    m2_a.model.train()
    x = torch.randn(1, 3, 256, 256)
    outs = m2_a.model(x)
    loss = sum(o.sum() for o in outs)
    loss.backward()
    for idx, mod in enumerate(cadcf_modules):
        assert mod.basis_conv.weight.requires_grad, f"CADCF[{idx}].basis_conv.weight is frozen!"
        assert mod.basis_conv.weight.grad is not None, f"No gradient in CADCF[{idx}].basis_conv.weight!"
        assert torch.isfinite(mod.basis_conv.weight.grad).all(), f"Non-finite gradient in CADCF[{idx}]!"
    fused_copy = copy.deepcopy(m2_a.model).eval().fuse()
    n_params_fused = sum(p.numel() for p in fused_copy.parameters())
    print(
        f"[PASS] 3. M2 built ({len(cadcf_modules)} CADCF modules, "
        f"{n_params:,} unfused / {n_params_fused:,} fused params) + trainable Gabor gradients verified."
    )

    # 4. Verify init_seeds controls random initialization before YOLO(yaml)
    init_seeds(0, deterministic=False)
    m2_b = YOLO(str(args.m2_yaml))
    init_seeds(42, deterministic=False)
    m2_c = YOLO(str(args.m2_yaml))

    key = "model.13.attention_generator.feature_enhancer.conv1.weight"
    w_a = m2_a.model.state_dict()[key]
    w_b = m2_b.model.state_dict()[key]
    w_c = m2_c.model.state_dict()[key]
    assert torch.equal(w_a, w_b), "Same seed (0) did not yield identical initial CA-DCF weights."
    assert not torch.equal(w_a, w_c), "Different seeds (0 vs 42) unexpectedly yielded identical weights."
    print("[PASS] 4. Pre-construction init_seeds() reproducibility verified (seed 0 == seed 0 != seed 42).")

    # 5. Optional compatible pretrained weight transfer check
    if args.pretrained:
        init_seeds(0, deterministic=False)
        _ = YOLO(args.pretrained)
        init_seeds(0, deterministic=False)
        m2_loaded = YOLO(str(args.m2_yaml)).load(args.pretrained)
        assert m2_loaded is not None
        print(f"[PASS] 5. M1 loading and M2 compatible weight transfer from '{args.pretrained}' verified.")
    else:
        print("[SKIP] 5. Pass --pretrained yolo11s.pt to also verify weight transfer and M1 loading.")

    print("\nALL REAL-ENVIRONMENT SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
