#!/usr/bin/env python3
"""
Train Stream II (M2): Texture-Aware Expert (YOLOv11s + CA-DCF, K=8).

Loads training hyperparameters from `configs/stream2_m2_args.yaml`, verifies that the
custom `CADCF` module is registered in Ultralytics v8.3.162, seeds RNG state via
`init_seeds()` before model instantiation, transfers compatible pretrained weights from
`yolo11s.pt`, and supports single-seed or multi-seed runs across `{0, 42, 123}`.

Examples
--------
Primary reference run (seed=0):
    python scripts/train_m2_cadcf.py

Three-seed replicated runs (seeds 0, 42, 123):
    python scripts/train_m2_cadcf.py --seeds 0 42 123
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

DEFAULT_CONFIG_PATH = Path("configs/stream2_m2_args.yaml")
CORE_SEEDS = (0, 42, 123)


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file and validate basic structure."""
    if not config_path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}, got {type(cfg).__name__}.")
    return cfg


def verify_cadcf_registration() -> None:
    """Ensure the patched Ultralytics v8.3.162 installation exposes CADCF in modules and tasks."""
    try:
        from ultralytics.nn import tasks as yolo_tasks
        from ultralytics.nn.modules import CADCF as mod_cadcf  # noqa: N813
    except ImportError as exc:
        raise ImportError(
            "Failed to import `CADCF` from `ultralytics.nn.modules`. "
            "Ensure `ultralytics/nn/modules/ca_dcf.py`, `ultralytics/nn/modules/__init__.py`, "
            "and `ultralytics/nn/tasks.py` from this repository are applied to Ultralytics v8.3.162."
        ) from exc

    if not hasattr(yolo_tasks, "CADCF") or yolo_tasks.CADCF is not mod_cadcf:
        raise RuntimeError(
            "`CADCF` is not properly registered in `ultralytics.nn.tasks`. "
            "Verify that the patched `ultralytics/nn/tasks.py` is active."
        )


def build_run_config(
    base_cfg: Dict[str, Any], args: argparse.Namespace, seed: int
) -> tuple[Path, Optional[str], Dict[str, Any]]:
    """Resolve model YAML, pretrained weights, and `model.train(**kwargs)` for a given seed."""
    cfg = dict(base_cfg)

    if args.model is not None:
        cfg["model"] = str(args.model)
    if args.pretrained is not None:
        cfg["pretrained"] = None if args.pretrained.lower() == "none" else args.pretrained
    if args.data is not None:
        cfg["data"] = str(args.data)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.device is not None:
        cfg["device"] = args.device
    if args.project is not None:
        cfg["project"] = str(args.project)
    if args.name is not None:
        cfg["name"] = args.name
    if args.exist_ok:
        cfg["exist_ok"] = True

    model_yaml = Path(str(cfg.pop("model", "configs/yolo11s_New_CADCF_four_concat.yaml")))
    pretrained_val = cfg.pop("pretrained", "yolo11s.pt")
    pretrained_weights: Optional[str] = str(pretrained_val) if pretrained_val else None

    cfg.pop("task", None)
    cfg.pop("mode", None)

    base_name = str(cfg.get("name", "M2_CADCF_TextureExpert_1024"))
    cfg["seed"] = int(seed)
    cfg["name"] = f"{base_name}_seed{seed}"
    return model_yaml, pretrained_weights, cfg


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CA-DCF-Net Stream II (M2): YOLOv11s + CA-DCF Texture-Aware Expert."
    )
    parser.add_argument(
        "--cfg",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to Stream II YAML config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="One or more random seeds to train sequentially (e.g., --seeds 0 42 123). Defaults to config seed.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Override CA-DCF architecture YAML (e.g., for K=4/8/16 sensitivity runs).",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Override compatible pretrained weights (default: yolo11s.pt; pass 'none' to train from scratch).",
    )
    parser.add_argument("--data", type=Path, default=None, help="Override dataset YAML path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override maximum training epochs.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override input image resolution.")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader worker count.")
    parser.add_argument("--device", type=str, default=None, help="CUDA device ID (e.g., '0') or 'cpu'.")
    parser.add_argument("--project", type=Path, default=None, help="Override output project directory.")
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override base run name (suffix '_seed<N>' is appended automatically).",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Allow reusing an existing run output directory.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved training arguments and exit without starting training.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    base_cfg = load_yaml_config(args.cfg)
    raw_seeds: List[int] = args.seeds if args.seeds is not None else [int(base_cfg.get("seed", 0))]
    seeds = list(dict.fromkeys(raw_seeds))

    if args.print_config:
        for seed in seeds:
            model_yaml, pretrained_weights, train_kwargs = build_run_config(base_cfg, args, seed)
            print(
                f"\nStream II (M2) | seed={seed} | "
                f"model_yaml={model_yaml} | pretrained={pretrained_weights}"
            )
            print(json.dumps(train_kwargs, indent=2))
        return 0

    verify_cadcf_registration()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import init_seeds

    for seed in seeds:
        model_yaml, pretrained_weights, train_kwargs = build_run_config(base_cfg, args, seed)
        if not model_yaml.exists():
            raise FileNotFoundError(f"CA-DCF model architecture YAML not found: {model_yaml}")
        data_yaml = Path(train_kwargs["data"])
        if not data_yaml.exists():
            raise FileNotFoundError(
                f"Dataset YAML not found: {data_yaml}. Prepare splits with data/prepare_vindr_splits.py first."
            )

        init_seeds(seed, deterministic=bool(train_kwargs.get("deterministic", False)))

        print(
            f"\n=== Training Stream II (M2: CA-DCF Texture Expert) | seed={seed} | run={train_kwargs['name']} ==="
        )
        model = YOLO(str(model_yaml))
        if pretrained_weights:
            model = model.load(pretrained_weights)
        model.train(**train_kwargs)

    print("\nStream II (M2) training finished for seeds:", seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
