#!/usr/bin/env python3
"""
Dual-Stream Inference and Late-Fusion Strategy for CA-DCF-Net (Model M3).

Implements Section 3.4, Equations (7)-(9), Algorithm 2, and Section 4.3.E of the
CA-DCF-Net manuscript:
1. Two-stage NMS protocol (documented in `eval/chestxdet_label_mapping.json`):
   - Stage 1 (per-stream Ultralytics v8.3.162 inference): Stream I (M1) and Stream II (M2)
     each run multi-label per-stream inference (`multi_label=True`, matching Ultralytics
     `DetectionValidator` for multi-label chest radiographs) with `conf=0.001`, `iou=0.70`
     (`per_stream_nms_iou`), and `max_det=300` (`max_det_per_image`).
   - Stage 2 (dual-stream global late fusion): Pooled candidate boxes from M1 and M2 undergo
     Class-Aware Global NMS at the validation-calibrated threshold `tau_iou = 0.60` (Eq. 9),
     retaining up to `max_det=300` detections sorted by confidence descending.
2. Strict separation of the two evaluation pathways (Section 4.3.E):
   - AP / mAP pathway (`fuse_dual_stream_predictions(..., conf_floor=0.001)`):
     retains confidence-ranked candidates down to `conf_floor = 0.001` so Precision-Recall
     curves are NOT truncated prematurely.
   - Operating-point pathway (`filter_operating_point(..., sconf=0.13)`):
     applies the validation-calibrated operating confidence threshold `s_conf = 0.13`
     EXCLUSIVELY for operating-point Precision, Recall, F1-Score, and final detections.
3. Checkpoint class-alignment verification:
   Before running dual-stream inference, the CLI verifies that M1 and M2 share identical
   class-ID-to-name mappings and match the canonical 14-class VinDr-CXR taxonomy.

Expected per-image tensor layout: shape `(N, 6)` with columns `[x1, y1, x2, y2, conf, cls]`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

VINDR_CANONICAL_NAMES: Dict[int, str] = {
    0: "Aortic enlargement",
    1: "Atelectasis",
    2: "Calcification",
    3: "Cardiomegaly",
    4: "Consolidation",
    5: "ILD",
    6: "Infiltration",
    7: "Lung Opacity",
    8: "Nodule/Mass",
    9: "Other lesion",
    10: "Pleural effusion",
    11: "Pleural thickening",
    12: "Pneumothorax",
    13: "Pulmonary fibrosis",
}


def normalize_model_names(names: Any) -> Dict[int, str]:
    """Convert Ultralytics model `.names` (dict or sequence) into a canonical `{int: str}` dict."""
    if isinstance(names, dict):
        return {int(k): str(v).strip() for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v).strip() for i, v in enumerate(names)}
    raise TypeError(f"Unsupported model.names type: {type(names).__name__}")


def validate_checkpoint_class_alignment(
    m1_names: Any,
    m2_names: Any,
    enforce_vindr_14: bool = True,
) -> Dict[int, str]:
    """Verify M1 and M2 checkpoints have identical class ordering (and match VinDr-CXR 14 classes)."""
    names_m1 = normalize_model_names(m1_names)
    names_m2 = normalize_model_names(m2_names)

    if names_m1 != names_m2:
        raise RuntimeError(
            "Class-name mismatch between M1 and M2 checkpoints; dual-stream fusion is unsafe.\n"
            f"  M1 names: {names_m1}\n"
            f"  M2 names: {names_m2}"
        )

    if enforce_vindr_14 and names_m1 != VINDR_CANONICAL_NAMES:
        raise RuntimeError(
            "Checkpoint class ordering does not match the canonical 14-class VinDr-CXR taxonomy.\n"
            f"  Expected: {VINDR_CANONICAL_NAMES}\n"
            f"  Observed: {names_m1}\n"
            "Pass --skip-vindr-class-check only if intentionally evaluating a non-VinDr taxonomy."
        )

    return names_m1


def _validate_prediction_tensor(preds: torch.Tensor, name: str) -> torch.Tensor:
    """Validate shape (N, 6), dtype, finiteness, xyxy ordering, conf range, and class IDs."""
    if not isinstance(preds, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(preds).__name__}.")
    if preds.ndim != 2 or preds.shape[1] != 6:
        raise ValueError(
            f"{name} must have shape (N, 6) [x1, y1, x2, y2, conf, cls], got {tuple(preds.shape)}."
        )
    if not preds.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {preds.dtype}.")

    if preds.numel() == 0:
        return preds

    if not torch.isfinite(preds).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    x1, y1, x2, y2 = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    if (x2 < x1).any() or (y2 < y1).any():
        raise ValueError(f"{name} contains invalid xyxy bounding boxes (x2 < x1 or y2 < y1).")

    conf = preds[:, 4]
    if (conf < 0.0).any() or (conf > 1.0).any():
        raise ValueError(f"{name} contains confidence scores outside [0.0, 1.0].")

    cls_ids = preds[:, 5]
    if (cls_ids < 0).any() or not torch.equal(cls_ids, torch.floor(cls_ids)):
        raise ValueError(f"{name} contains negative or non-integer class IDs.")

    return preds


def _class_aware_nms_torch(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    classes: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    """Run class-aware NMS using torchvision.ops.batched_nms when available, with pure-PyTorch fallback."""
    try:
        from torchvision.ops import batched_nms

        return batched_nms(boxes, scores, classes.to(dtype=torch.int64), iou_threshold)
    except ImportError:
        device = boxes.device
        keep_all: List[torch.Tensor] = []
        unique_classes = torch.unique(classes.to(dtype=torch.int64))
        for cls_id in unique_classes:
            cls_mask = classes.to(dtype=torch.int64) == cls_id
            cls_indices = torch.nonzero(cls_mask, as_tuple=False).squeeze(1)
            cls_boxes = boxes[cls_indices]
            cls_scores = scores[cls_indices]

            order = torch.argsort(cls_scores, descending=True)
            kept_local: List[int] = []
            while order.numel() > 0:
                i = int(order[0].item())
                kept_local.append(i)
                if order.numel() == 1:
                    break
                rest = order[1:]
                xx1 = torch.maximum(cls_boxes[i, 0], cls_boxes[rest, 0])
                yy1 = torch.maximum(cls_boxes[i, 1], cls_boxes[rest, 1])
                xx2 = torch.minimum(cls_boxes[i, 2], cls_boxes[rest, 2])
                yy2 = torch.minimum(cls_boxes[i, 3], cls_boxes[rest, 3])
                inter = torch.clamp(xx2 - xx1, min=0.0) * torch.clamp(yy2 - yy1, min=0.0)
                area_i = (cls_boxes[i, 2] - cls_boxes[i, 0]) * (cls_boxes[i, 3] - cls_boxes[i, 1])
                area_rest = (cls_boxes[rest, 2] - cls_boxes[rest, 0]) * (cls_boxes[rest, 3] - cls_boxes[rest, 1])
                union = area_i + area_rest - inter
                iou = torch.where(union > 0.0, inter / union, torch.zeros_like(inter))
                order = rest[iou <= iou_threshold]

            keep_all.append(cls_indices[torch.tensor(kept_local, device=device, dtype=torch.long)])

        if not keep_all:
            return torch.empty((0,), device=device, dtype=torch.long)
        combined = torch.cat(keep_all, dim=0)
        final_order = torch.argsort(scores[combined], descending=True)
        return combined[final_order]


def fuse_dual_stream_predictions(
    stream1_preds: torch.Tensor,
    stream2_preds: torch.Tensor,
    tau_iou: float = 0.60,
    conf_floor: float = 0.001,
    max_det: Optional[int] = 300,
) -> torch.Tensor:
    """Fuse Stream I (M1) and Stream II (M2) predictions via Class-Aware Global NMS.

    Produces the confidence-ranked M3 candidate set suitable for standard Precision-Recall
    and AP/mAP evaluation (retaining candidates down to `conf_floor`, NOT truncating at the
    operating point `s_conf = 0.13`). Preserves input `device` and `dtype` even when empty.
    """
    if not (0.0 < tau_iou <= 1.0):
        raise ValueError(f"tau_iou must be in (0.0, 1.0], got {tau_iou}.")
    if not (0.0 <= conf_floor <= 1.0):
        raise ValueError(f"conf_floor must be in [0.0, 1.0], got {conf_floor}.")
    if max_det is not None and max_det <= 0:
        raise ValueError(f"max_det must be a positive integer or None, got {max_det}.")

    s1 = _validate_prediction_tensor(stream1_preds, "stream1_preds")
    s2 = _validate_prediction_tensor(stream2_preds, "stream2_preds")

    if s1.device != s2.device:
        raise ValueError(
            f"Device mismatch: stream1_preds is on {s1.device}, stream2_preds is on {s2.device}."
        )
    if s1.dtype != s2.dtype:
        raise ValueError(
            f"Dtype mismatch: stream1_preds has {s1.dtype}, stream2_preds has {s2.dtype}."
        )

    p1 = s1[s1[:, 4] >= conf_floor] if s1.numel() > 0 else s1
    p2 = s2[s2[:, 4] >= conf_floor] if s2.numel() > 0 else s2

    if p1.numel() == 0 and p2.numel() == 0:
        return s1.new_empty((0, 6))

    pool = torch.cat([p1, p2], dim=0)
    sort_idx = torch.argsort(pool[:, 4], descending=True, stable=True)
    pool = pool[sort_idx]

    keep = _class_aware_nms_torch(
        boxes=pool[:, :4],
        scores=pool[:, 4],
        classes=pool[:, 5],
        iou_threshold=tau_iou,
    )
    fused = pool[keep]
    if fused.shape[0] > 1:
        fused = fused[torch.argsort(fused[:, 4], descending=True, stable=True)]
    if max_det is not None and fused.shape[0] > max_det:
        fused = fused[:max_det]
    return fused


def filter_operating_point(preds: torch.Tensor, sconf: float = 0.13) -> torch.Tensor:
    """Apply the validation-calibrated operating confidence threshold `s_conf` (default 0.13).

    Used EXCLUSIVELY for operating-point Precision, Recall, F1-Score, and deployment/visual
    outputs — NEVER prior to Precision-Recall curve / AP@0.5 computation (Section 4.3.E).
    """
    if not (0.0 <= sconf <= 1.0):
        raise ValueError(f"sconf must be in [0.0, 1.0], got {sconf}.")
    validated = _validate_prediction_tensor(preds, "preds")
    if validated.numel() == 0:
        return validated.new_empty((0, 6))
    return validated[validated[:, 4] >= sconf]


def dual_stream_inference_outputs(
    stream1_preds: torch.Tensor,
    stream2_preds: torch.Tensor,
    tau_iou: float = 0.60,
    conf_floor: float = 0.001,
    sconf: float = 0.13,
    max_det: Optional[int] = 300,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return both M3 evaluation outputs: (map_candidates, operating_point_detections)."""
    fused_for_map = fuse_dual_stream_predictions(
        stream1_preds=stream1_preds,
        stream2_preds=stream2_preds,
        tau_iou=tau_iou,
        conf_floor=conf_floor,
        max_det=max_det,
    )
    operating_preds = filter_operating_point(fused_for_map, sconf=sconf)
    return fused_for_map, operating_preds


def _tensor_to_detection_dicts(preds: torch.Tensor, class_names: Dict[int, str]) -> List[Dict[str, Any]]:
    """Serialize `(N, 6)` tensor `[x1, y1, x2, y2, conf, cls]` into canonical JSON detection dicts."""
    if preds.numel() == 0:
        return []
    arr = preds.detach().cpu().numpy()
    out: List[Dict[str, Any]] = []
    for row in arr:
        cid = int(row[5])
        if cid not in class_names:
            raise ValueError(f"Predicted class_id={cid} not found in checkpoint class_names.")
        out.append(
            {
                "bbox": [float(row[0]), float(row[1]), float(row[2]), float(row[3])],
                "score": float(row[4]),
                "class_id": cid,
                "category_name": class_names[cid],
            }
        )
    return out


def _collect_image_paths(images_source: Path) -> List[Path]:
    """Collect and verify image paths from either a directory or a text manifest file.

    Relative entries in a manifest (including `./images/...` and `./../data/...`) are
    resolved cleanly via `Path` relative to the manifest's parent directory without
    string stripping.
    """
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if images_source.is_dir():
        return sorted(
            p.resolve()
            for p in images_source.iterdir()
            if p.is_file() and p.suffix.lower() in valid_exts
        )
    if images_source.is_file():
        parent = images_source.resolve().parent
        paths: List[Path] = []
        for raw in images_source.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line).expanduser()
            if not p.is_absolute():
                p = (parent / p).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Image listed in manifest does not exist: {p}")
            if p.suffix.lower() not in valid_exts:
                raise ValueError(f"Unsupported image extension in manifest: {p}")
            paths.append(p)
        return paths
    raise FileNotFoundError(f"Image source not found: {images_source}")


@contextmanager
def _multilabel_nms_context(enabled: bool = True):
    """Temporarily enable `multi_label=True` inside Ultralytics `ops.non_max_suppression`.

    In Ultralytics v8.3.162, `model.predict()` invokes `ops.non_max_suppression` with
    `multi_label=False`, whereas `DetectionValidator` (`model.val()`) uses `multi_label=True`.
    Enabling `multi_label=True` prevents suppressing valid overlapping thoracic labels on
    the same candidate anchor box (e.g., co-occurring abnormalities on VinDr-CXR).
    """
    if not enabled:
        yield
        return

    from ultralytics.utils import ops

    orig_nms = ops.non_max_suppression

    def _nms_multilabel(*args: Any, **kwargs: Any) -> Any:
        if len(args) >= 6:
            args = args[:5] + (True,) + args[6:]
        else:
            kwargs["multi_label"] = True
        return orig_nms(*args, **kwargs)

    ops.non_max_suppression = _nms_multilabel
    try:
        yield
    finally:
        ops.non_max_suppression = orig_nms


def run_cli_inference(args: argparse.Namespace) -> int:
    """Run Stream I (M1) and Stream II (M2) checkpoints and save M1, M2, and M3 prediction JSONs."""
    from ultralytics import YOLO

    image_paths = _collect_image_paths(args.images)
    if not image_paths:
        raise ValueError(f"No valid images found at {args.images}")

    m1 = YOLO(str(args.m1_weights))
    m2 = YOLO(str(args.m2_weights))

    class_names = validate_checkpoint_class_alignment(
        m1.names,
        m2.names,
        enforce_vindr_14=not args.skip_vindr_class_check,
    )

    preds_m1_all: Dict[str, List[Dict[str, Any]]] = {}
    preds_m2_all: Dict[str, List[Dict[str, Any]]] = {}
    preds_m3_map_all: Dict[str, List[Dict[str, Any]]] = {}
    preds_m3_op_all: Dict[str, List[Dict[str, Any]]] = {}

    with _multilabel_nms_context(enabled=not args.single_label):
        for img_path in image_paths:
            image_key = img_path.name if args.key_by_filename else img_path.stem
            if image_key in preds_m1_all:
                raise ValueError(f"Duplicate image key '{image_key}' encountered while processing '{img_path}'.")

            res1 = m1.predict(
                source=str(img_path),
                imgsz=args.imgsz,
                conf=args.conf_floor,
                iou=args.stream_nms_iou,
                max_det=args.max_det,
                device=args.device,
                verbose=False,
            )[0]
            res2 = m2.predict(
                source=str(img_path),
                imgsz=args.imgsz,
                conf=args.conf_floor,
                iou=args.stream_nms_iou,
                max_det=args.max_det,
                device=args.device,
                verbose=False,
            )[0]

            t1 = (
                res1.boxes.data.to(dtype=torch.float32)
                if res1.boxes is not None and len(res1.boxes)
                else torch.empty((0, 6), dtype=torch.float32)
            )
            t2 = (
                res2.boxes.data.to(dtype=torch.float32, device=t1.device)
                if res2.boxes is not None and len(res2.boxes)
                else t1.new_empty((0, 6))
            )

            t3_map, t3_op = dual_stream_inference_outputs(
                stream1_preds=t1,
                stream2_preds=t2,
                tau_iou=args.tau_iou,
                conf_floor=args.conf_floor,
                sconf=args.sconf,
                max_det=args.max_det,
            )

            preds_m1_all[image_key] = _tensor_to_detection_dicts(t1, class_names)
            preds_m2_all[image_key] = _tensor_to_detection_dicts(t2, class_names)
            preds_m3_map_all[image_key] = _tensor_to_detection_dicts(t3_map, class_names)
            preds_m3_op_all[image_key] = _tensor_to_detection_dicts(t3_op, class_names)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "m1_predictions.json": preds_m1_all,
        "m2_predictions.json": preds_m2_all,
        "m3_predictions_for_map.json": preds_m3_map_all,
        "m3_predictions_operating_point.json": preds_m3_op_all,
    }
    for fname, payload in outputs.items():
        (args.output_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Saved M1, M2, and M3 predictions for {len(image_paths)} images to '{args.output_dir}' "
        f"(multi_label={not args.single_label}, stream_nms_iou={args.stream_nms_iou}, "
        f"tau_iou={args.tau_iou}, conf_floor={args.conf_floor}, sconf={args.sconf}, max_det={args.max_det})."
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CA-DCF-Net Dual-Stream (M3) inference and export M1/M2/M3 prediction files."
    )
    parser.add_argument("--m1-weights", type=Path, required=True, help="Path to Stream I (M1) checkpoint (.pt).")
    parser.add_argument("--m2-weights", type=Path, required=True, help="Path to Stream II (M2) checkpoint (.pt).")
    parser.add_argument("--images", type=Path, required=True, help="Directory of test images or split manifest (.txt).")
    parser.add_argument("--output-dir", type=Path, default=Path("eval_outputs"), help="Output directory for JSON predictions.")
    parser.add_argument("--imgsz", type=int, default=1024, help="Inference resolution (default: 1024).")
    parser.add_argument("--conf-floor", type=float, default=0.001, help="Low confidence floor for AP/mAP (default: 0.001).")
    parser.add_argument("--stream-nms-iou", type=float, default=0.70, help="Stage-1 per-stream NMS IoU (default: 0.70).")
    parser.add_argument("--tau-iou", type=float, default=0.60, help="Stage-2 dual-stream global NMS IoU (default: 0.60).")
    parser.add_argument("--sconf", type=float, default=0.13, help="Operating-point confidence threshold (default: 0.13).")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections retained per image (default: 300).")
    parser.add_argument("--device", type=str, default=None, help="Device string (e.g., '0' or 'cpu').")
    parser.add_argument(
        "--key-by-filename",
        action="store_true",
        help="Key output JSON by full filename (e.g., '38291.png', recommended for ChestX-Det) instead of stem.",
    )
    parser.add_argument(
        "--single-label",
        action="store_true",
        help="Disable multi_label=True per-stream NMS (reverts to Ultralytics predict() single-label default).",
    )
    parser.add_argument(
        "--skip-vindr-class-check",
        action="store_true",
        help="Skip enforcing exact 14-class VinDr-CXR taxonomy (M1 == M2 alignment is still strictly enforced).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_cli_inference(parse_args()))
