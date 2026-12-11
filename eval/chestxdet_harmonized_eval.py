#!/usr/bin/env python3
"""
Detection Evaluator and Nine-Category Harmonized Zero-Shot External Evaluator
for CA-DCF-Net (ChestX-Det 13-class -> 9 compatible classes, and VinDr-CXR 14-class).

Protocol Alignment (Manuscript Sections 4.3.E, 4.6.5, Table 8, Supplementary Table S2):
1. Official ChestX-Det Annotation Loader (`load_chestxdet_ground_truth`):
   - Loads official ChestX-Det JSON (`file_name`, `syms`, `boxes` in `[x1, y1, x2, y2]`).
   - By default (`verify_reference_counts=True`), verifies exact cohort counts against
     Supplementary Table S2 (553 radiographs, 1,551 compatible GT boxes, 181 excluded GT
     boxes, 1,732 total boxes, and per-class box counts).
   - Emits read-only overlap diagnostics for the many-to-one `Nodule/Mass` remapping
     (reporting exact-duplicate and high-overlap IoU >= 0.90 box pairs without merging boxes).
2. Canonical Label Harmonization (`eval/chestxdet_label_mapping.json`):
   - Maps 8 one-to-one categories and remaps `{Nodule, Diffuse Nodule, Mass} -> Nodule/Mass`
     without modifying or merging ground-truth box coordinates.
   - Excludes ChestX-Det-only GT categories (`Emphysema`, `Fracture`) while retaining ALL
     553 test radiographs in the evaluation cohort.
   - Normalizes VinDr-CXR predictions to the canonical 9-class space, excludes the 5
     VinDr-only classes, and strictly REQUIRES every evaluated radiograph key to exist in
     the predictions JSON (missing keys raise an explicit error; empty lists `[]` represent
     zero detections).
3. Exact Ultralytics v8.3.162 Matching & 101-Point AP@0.5 Behavior:
   - Pairwise IoU uses `float32` with `eps = 1e-7`, matching `ultralytics.utils.metrics.box_iou`
     bit-for-bit across standard and exact-boundary (`IoU == 0.50`) cases.
   - Class-aware one-to-one greedy IoU matching (`IoU >= 0.50`) follows
     `DetectionValidator.match_predictions` (`pred_idx` then `gt_idx` deduplication in
     IoU-descending order).
   - 101-point AP@0.5 uses default `np.argsort(-conf)`, initial precision sentinel `1.0`,
     terminal sentinel `0.0`, precision envelope, and 101-point trapezoidal integration
     (`trapezoid`/`trapz`), matching `ultralytics.utils.metrics.ap_per_class` including
     equal-confidence ties.
   - Verify directly in your `ultralytics==8.3.162` environment via
     `python tests/test_eval_ultralytics_parity.py --gt-json /path/to/ChestX_Det_test.json`.
   - Per Section 4.3.E, categories with zero GT return `NaN` (undefined); overall `mAP@0.5`
     is averaged over the fixed set of C categories (yielding `NaN` if any category has 0 GT
     in a bootstrap replicate — explicitly tracked via `B_valid_mAP`).
4. Strict Separation of AP/mAP vs. Operating-Point P/R/F1:
   - `AP@0.5` and `mAP@0.5` use full confidence-ranked predictions (NEVER truncated at `0.13`).
   - Operating-point Precision, Recall, and `F1 = 2PR / (P + R)` are computed separately at
     `conf >= s_conf` (`0.13`) and `IoU >= 0.50` (Table 8 Note).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MAPPING_PATH = Path("eval/chestxdet_label_mapping.json")
_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")
_ULTRALYTICS_IOU_EPS = np.float32(1e-7)


def load_mapping_rules(mapping_path: Path = DEFAULT_MAPPING_PATH) -> Dict[str, Any]:
    """Load and validate the canonical ChestX-Det <-> VinDr-CXR harmonization mapping JSON."""
    if not mapping_path.exists():
        raise FileNotFoundError(f"Label mapping file not found: {mapping_path}")
    rules = json.loads(mapping_path.read_text(encoding="utf-8"))

    canonical = list(rules["canonical_evaluation_classes"])
    if len(canonical) != int(rules["num_compatible_classes"]):
        raise ValueError(
            f"Mapping inconsistency: num_compatible_classes={rules['num_compatible_classes']}, "
            f"but canonical_evaluation_classes has {len(canonical)} entries."
        )
    if len(canonical) != len(set(canonical)):
        raise ValueError("Duplicate entries in canonical_evaluation_classes.")
    return rules


def _canonical_key(name: str) -> str:
    """Normalize category text for robust case/whitespace-insensitive matching."""
    return " ".join(str(name).strip().lower().split())


def build_label_normalizers(rules: Dict[str, Any]) -> Tuple[Dict[str, str], set, Dict[str, str], set]:
    """Build lookup tables for ChestX-Det GT harmonization and VinDr prediction normalization."""
    canonical_set = set(rules["canonical_evaluation_classes"])

    gt_map: Dict[str, str] = {}
    for src, dst in rules["one_to_one_mappings"].items():
        if dst not in canonical_set:
            raise ValueError(f"one_to_one target '{dst}' is not in canonical_evaluation_classes.")
        gt_map[_canonical_key(src)] = dst
    for dst, srcs in rules["many_to_one_mappings"].items():
        if dst not in canonical_set:
            raise ValueError(f"many_to_one target '{dst}' is not in canonical_evaluation_classes.")
        for src in srcs:
            gt_map[_canonical_key(src)] = dst

    excluded_gt = {_canonical_key(x) for x in rules["excluded_chestxdet_gt_classes"]}

    pred_map: Dict[str, str] = {}
    for cname in rules["canonical_evaluation_classes"]:
        pred_map[_canonical_key(cname)] = cname
    for cid_str, cname in rules.get("vindr_class_id_to_canonical", {}).items():
        if cname in canonical_set:
            pred_map[_canonical_key(cid_str)] = cname
            pred_map[_canonical_key(cname)] = cname

    excluded_pred = {_canonical_key(x) for x in rules["excluded_vindr_prediction_classes"]}
    for cid_str, cname in rules.get("vindr_class_id_to_canonical", {}).items():
        if _canonical_key(cname) in excluded_pred:
            excluded_pred.add(_canonical_key(cid_str))

    return gt_map, excluded_gt, pred_map, excluded_pred


def compute_box_iou_matrix(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape `(N_gt, N_pred)` matching Ultralytics v8.3.162 `box_iou`.

    Uses float32 arithmetic and denominator epsilon (`1e-7`), reproducing
    `ultralytics.utils.metrics.box_iou(box1.float(), box2.float(), eps=1e-7)` identically.
    """
    gt = np.asarray(gt_boxes, dtype=np.float32)
    pr = np.asarray(pred_boxes, dtype=np.float32)
    if gt.shape[0] == 0 or pr.shape[0] == 0:
        return np.zeros((gt.shape[0], pr.shape[0]), dtype=np.float32)

    a1, a2 = gt[:, None, :2], gt[:, None, 2:]
    b1, b2 = pr[None, :, :2], pr[None, :, 2:]

    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), np.float32(0.0), None).prod(axis=2)
    area_gt = (a2 - a1).prod(axis=2)
    area_pr = (b2 - b1).prod(axis=2)
    return (inter / (area_gt + area_pr - inter + np.float32(eps))).astype(np.float32)


def _compute_many_to_one_overlap_diagnostics(
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    target_class: str = "Nodule/Mass",
    high_iou_threshold: float = 0.90,
) -> Dict[str, Any]:
    """Report read-only overlap diagnostics among remapped many-to-one GT boxes (no merging)."""
    exact_pairs_total = 0
    exact_pairs_cross_source = 0
    high_iou_pairs_total = 0
    high_iou_pairs_cross_source = 0
    images_with_exact = 0
    images_with_high_iou = 0

    for gts in gt_by_image.values():
        subset = [g for g in gts if g["category_name"] == target_class]
        if len(subset) < 2:
            continue
        boxes = np.array([g["bbox"] for g in subset], dtype=np.float64)
        sources = [str(g.get("source_label", "")) for g in subset]
        iou_mat = compute_box_iou_matrix(boxes, boxes)

        img_exact = False
        img_high = False
        n = len(subset)
        for i in range(n):
            for j in range(i + 1, n):
                iou_val = float(iou_mat[i, j])
                cross = sources[i] != sources[j]
                is_exact = bool(np.allclose(boxes[i], boxes[j], rtol=0.0, atol=1e-6))
                if is_exact:
                    exact_pairs_total += 1
                    if cross:
                        exact_pairs_cross_source += 1
                    img_exact = True
                if is_exact or iou_val >= high_iou_threshold:
                    high_iou_pairs_total += 1
                    if cross:
                        high_iou_pairs_cross_source += 1
                    img_high = True

        if img_exact:
            images_with_exact += 1
        if img_high:
            images_with_high_iou += 1

    return {
        "target_class": target_class,
        "high_iou_threshold": high_iou_threshold,
        "exact_duplicate_pairs_total": exact_pairs_total,
        "exact_duplicate_pairs_cross_source": exact_pairs_cross_source,
        "high_iou_pairs_total": high_iou_pairs_total,
        "high_iou_pairs_cross_source": high_iou_pairs_cross_source,
        "images_with_exact_duplicates": images_with_exact,
        "images_with_high_iou_pairs": images_with_high_iou,
    }


def verify_chestxdet_cohort_counts(stats: Dict[str, Any], rules: Dict[str, Any]) -> None:
    """Verify loaded ChestX-Det test JSON counts match Supplementary Table S2 references."""
    expected_radiographs = int(rules["evaluation_rules"]["total_test_radiographs_evaluated"])
    ref_boxes = rules["reference_external_gt_box_counts"]

    errors: List[str] = []
    if stats["total_radiographs"] != expected_radiographs:
        errors.append(
            f"total_radiographs: expected {expected_radiographs}, got {stats['total_radiographs']}"
        )
    if stats["compatible_gt_boxes"] != int(ref_boxes["compatible_total"]):
        errors.append(
            f"compatible_gt_boxes: expected {ref_boxes['compatible_total']}, got {stats['compatible_gt_boxes']}"
        )
    if stats["excluded_gt_boxes"] != int(ref_boxes["excluded"]["excluded_total"]):
        errors.append(
            f"excluded_gt_boxes: expected {ref_boxes['excluded']['excluded_total']}, got {stats['excluded_gt_boxes']}"
        )
    total_all = stats["compatible_gt_boxes"] + stats["excluded_gt_boxes"]
    if total_all != int(ref_boxes["all_13_classes_total"]):
        errors.append(
            f"all_13_classes_total: expected {ref_boxes['all_13_classes_total']}, got {total_all}"
        )

    for cname in rules["canonical_evaluation_classes"]:
        expected_c = (
            int(ref_boxes[cname]["total"]) if isinstance(ref_boxes[cname], dict) else int(ref_boxes[cname])
        )
        observed_c = int(stats["per_canonical_class_gt_boxes"][cname])
        if observed_c != expected_c:
            errors.append(f"class '{cname}': expected {expected_c}, got {observed_c}")

    for excl_name in rules["excluded_chestxdet_gt_classes"]:
        expected_e = int(ref_boxes["excluded"][excl_name])
        observed_e = int(stats["per_excluded_class_gt_boxes"][excl_name])
        if observed_e != expected_e:
            errors.append(f"excluded class '{excl_name}': expected {expected_e}, got {observed_e}")

    if errors:
        raise ValueError(
            "Loaded ChestX-Det ground-truth JSON does not match Supplementary Table S2 reference counts:\n  - "
            + "\n  - ".join(errors)
            + "\nPass --allow-custom-subset (or verify_reference_counts=False) only for custom subsets/unit tests."
        )


def load_chestxdet_ground_truth(
    gt_json_path: Path,
    rules: Dict[str, Any],
    key_by_stem: bool = False,
    verify_reference_counts: bool = True,
) -> Tuple[List[str], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load official ChestX-Det test JSON (`file_name`, `syms`, `boxes`) and harmonize GT labels.

    Retains ALL radiographs in the JSON (including images with zero compatible findings)
    and never merges or alters bounding-box coordinates during many-to-one label remapping.
    """
    if not gt_json_path.exists():
        raise FileNotFoundError(f"ChestX-Det annotation JSON not found: {gt_json_path}")

    raw_data = json.loads(gt_json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError(
            "Expected official ChestX-Det JSON format as a list of records "
            "with keys {'file_name', 'syms', 'boxes'}."
        )

    gt_map, excluded_gt, _, _ = build_label_normalizers(rules)

    image_ids: List[str] = []
    gt_by_image: Dict[str, List[Dict[str, Any]]] = {}
    stats: Dict[str, Any] = {
        "total_radiographs": 0,
        "compatible_gt_boxes": 0,
        "excluded_gt_boxes": 0,
        "all_13_classes_gt_boxes": 0,
        "per_canonical_class_gt_boxes": {c: 0 for c in rules["canonical_evaluation_classes"]},
        "per_excluded_class_gt_boxes": {c: 0 for c in rules["excluded_chestxdet_gt_classes"]},
    }

    for record in raw_data:
        if "file_name" not in record or "syms" not in record or "boxes" not in record:
            raise ValueError(
                f"ChestX-Det record missing required keys ('file_name', 'syms', 'boxes'): {list(record.keys())}"
            )
        fname = str(record["file_name"]).strip()
        img_key = Path(fname).stem if key_by_stem else fname
        if img_key in gt_by_image:
            raise ValueError(f"Duplicate radiograph entry '{img_key}' in {gt_json_path}.")

        syms = record["syms"]
        boxes = record["boxes"]
        if len(syms) != len(boxes):
            raise ValueError(
                f"Length mismatch in '{fname}': len(syms)={len(syms)} != len(boxes)={len(boxes)}."
            )

        harmonized_boxes: List[Dict[str, Any]] = []
        for sym, box in zip(syms, boxes):
            if len(box) != 4:
                raise ValueError(f"Expected 4 coordinates [x1, y1, x2, y2] in '{fname}', got {box}.")
            x1, y1, x2, y2 = [float(v) for v in box]
            if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid GT bounding box {box} in '{fname}'.")

            sym_key = _canonical_key(sym)
            if sym_key in excluded_gt:
                stats["excluded_gt_boxes"] += 1
                for orig_excl in rules["excluded_chestxdet_gt_classes"]:
                    if _canonical_key(orig_excl) == sym_key:
                        stats["per_excluded_class_gt_boxes"][orig_excl] += 1
                        break
                continue
            if sym_key not in gt_map:
                raise ValueError(
                    f"Unmapped ChestX-Det GT category '{sym}' in '{fname}'. "
                    "Check eval/chestxdet_label_mapping.json."
                )

            canonical_cls = gt_map[sym_key]
            harmonized_boxes.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "category_name": canonical_cls,
                    "source_label": str(sym),
                }
            )
            stats["compatible_gt_boxes"] += 1
            stats["per_canonical_class_gt_boxes"][canonical_cls] += 1

        image_ids.append(img_key)
        gt_by_image[img_key] = harmonized_boxes

    stats["total_radiographs"] = len(image_ids)
    stats["all_13_classes_gt_boxes"] = stats["compatible_gt_boxes"] + stats["excluded_gt_boxes"]
    stats["nodule_mass_overlap_diagnostics"] = _compute_many_to_one_overlap_diagnostics(gt_by_image)

    if verify_reference_counts:
        verify_chestxdet_cohort_counts(stats, rules)

    return image_ids, gt_by_image, stats


def normalize_vindr_predictions(
    raw_preds_by_image: Dict[str, List[Dict[str, Any]]],
    image_ids: Sequence[str],
    rules: Dict[str, Any],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Normalize VinDr-CXR predictions to the 9 canonical classes and exclude 5 VinDr-only classes.

    Strictly requires every image in `image_ids` to be explicitly present in `raw_preds_by_image`
    (either by exact key or unambiguous filename stem). A missing key raises a ValueError;
    an explicit empty list `[]` represents zero detections on that radiograph.
    """
    _, _, pred_map, excluded_pred = build_label_normalizers(rules)

    stem_lookup: Dict[str, List[str]] = {}
    for k in raw_preds_by_image.keys():
        stem_lookup.setdefault(Path(k).stem, []).append(k)

    resolved_keys: Dict[str, str] = {}
    missing_ids: List[str] = []
    for img_id in image_ids:
        if img_id in raw_preds_by_image:
            resolved_keys[img_id] = img_id
        else:
            stem = Path(img_id).stem
            matches = stem_lookup.get(stem, [])
            if len(matches) == 1:
                resolved_keys[img_id] = matches[0]
            elif len(matches) > 1:
                raise ValueError(
                    f"Ambiguous prediction keys matching stem '{stem}' for image '{img_id}': {matches}"
                )
            else:
                missing_ids.append(img_id)

    if missing_ids:
        sample = missing_ids[:10]
        raise ValueError(
            f"Predictions JSON is missing keys for {len(missing_ids)}/{len(image_ids)} evaluated radiograph(s) "
            f"(e.g., {sample}). Every evaluated image must be present in the predictions JSON "
            "(use an empty list [] for images with zero detections)."
        )

    normalized: Dict[str, List[Dict[str, Any]]] = {}
    counters = {"retained_predictions": 0, "excluded_vindr_only_predictions": 0}

    for img_id in image_ids:
        raw_list = raw_preds_by_image[resolved_keys[img_id]]
        if not isinstance(raw_list, list):
            raise TypeError(
                f"Expected a list of detections for image '{img_id}', got {type(raw_list).__name__}."
            )

        kept: List[Dict[str, Any]] = []
        for det in raw_list:
            box = det["bbox"]
            x1, y1, x2, y2 = [float(v) for v in box]
            score = float(det["score"])
            if not np.isfinite([x1, y1, x2, y2, score]).all() or x2 < x1 or y2 < y1:
                raise ValueError(f"Invalid prediction detection in '{img_id}': {det}")

            raw_label = det.get("category_name", None)
            label_key = _canonical_key(raw_label) if raw_label is not None else None
            cid_key = (
                _canonical_key(str(det["class_id"]))
                if "class_id" in det and det["class_id"] is not None
                else None
            )

            if label_key in excluded_pred or (label_key is None and cid_key in excluded_pred):
                counters["excluded_vindr_only_predictions"] += 1
                continue

            if label_key in pred_map:
                canonical_cls = pred_map[label_key]
            elif cid_key in pred_map:
                canonical_cls = pred_map[cid_key]
            elif cid_key in excluded_pred:
                counters["excluded_vindr_only_predictions"] += 1
                continue
            else:
                raise ValueError(
                    f"Unrecognized VinDr prediction label (category_name={raw_label!r}, "
                    f"class_id={det.get('class_id')!r}) in image '{img_id}'."
                )

            kept.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "score": score,
                    "category_name": canonical_cls,
                }
            )
            counters["retained_predictions"] += 1

        normalized[img_id] = kept

    return normalized, counters


def match_predictions_one_to_one(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Class-aware one-to-one prediction matching identical to Ultralytics v8.3.162.

    Matches `DetectionValidator.match_predictions` (non-scipy path):
    - Pairwise float32 IoU with `eps = 1e-7` (matching `ultralytics.utils.metrics.box_iou`).
    - Class-masked pairs with `IoU >= iou_threshold`.
    - IoU-descending greedy one-to-one deduplication (`pred_idx` then `gt_idx`).
    """
    n_pred = pred_boxes.shape[0]
    tp = np.zeros(n_pred, dtype=bool)
    if n_pred == 0 or gt_boxes.shape[0] == 0:
        return tp

    iou = compute_box_iou_matrix(gt_boxes, pred_boxes)
    correct_class = gt_classes[:, None] == pred_classes[None, :]
    iou = iou * correct_class

    x = np.where(iou >= np.float32(iou_threshold))
    if x[0].shape[0]:
        matches = np.concatenate((np.stack(x, 1), iou[x[0], x[1]][:, None]), 1)
        if x[0].shape[0] > 1:
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        tp[matches[:, 1].astype(np.int64)] = True
    return tp


def compute_ap_ultralytics(
    tp: np.ndarray,
    fp: np.ndarray,
    conf: np.ndarray,
    num_gt: int,
) -> float:
    """Compute 101-point interpolated AP@0.5 identical to Ultralytics v8.3.162 `ap_per_class`.

    - `num_gt <= 0` -> returns `np.nan` (undefined category per Section 4.3.E).
    - `num_gt > 0` and empty predictions -> returns `0.0`.
    - Uses default `np.argsort(-conf_arr)` (matching `ap_per_class` in `ultralytics==8.3.162`
      including exact confidence ties).
    - Precision envelope uses initial sentinel `1.0`, terminal sentinel `0.0`, and 101-point
      trapezoidal integration (`trapezoid` / `trapz`).
    """
    if num_gt <= 0:
        return float("nan")

    tp_arr = np.asarray(tp, dtype=np.float64)
    fp_arr = np.asarray(fp, dtype=np.float64)
    conf_arr = np.asarray(conf, dtype=np.float64)

    if not (tp_arr.shape == fp_arr.shape == conf_arr.shape):
        raise ValueError("tp, fp, and conf must have identical 1D shapes.")
    if conf_arr.size == 0:
        return 0.0

    # Match Ultralytics v8.3.162 `ap_per_class`: default `np.argsort(-conf)`
    order = np.argsort(-conf_arr)
    tpc = np.cumsum(tp_arr[order])
    fpc = np.cumsum(fp_arr[order])

    recall = tpc / (float(num_gt) + 1e-16)
    precision = tpc / (tpc + fpc + 1e-16)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    x = np.linspace(0.0, 1.0, 101)
    ap = _TRAPEZOID(np.interp(x, mrec, mpre), x)
    return float(ap)


def _compute_ap_weighted_presorted(
    tp_sorted: np.ndarray,
    img_sorted: np.ndarray,
    multiplicities: np.ndarray,
    num_gt: int,
) -> float:
    """Fast exact 101-point AP@0.5 using pre-sorted predictions and image multiplicities.

    Mathematically equivalent to replicating each image's predictions `m_i` times and
    running `compute_ap_ultralytics`, while avoiding repeated tiling, concatenation,
    and re-sorting across bootstrap replicates.
    """
    if num_gt <= 0:
        return float("nan")
    if img_sorted.size == 0:
        return 0.0

    w = multiplicities[img_sorted]
    mask = w > 0
    if not np.any(mask):
        return 0.0

    w_m = w[mask].astype(np.float64)
    tpc = np.cumsum(w_m * tp_sorted[mask])
    tot = np.cumsum(w_m)

    recall = tpc / (float(num_gt) + 1e-16)
    precision = tpc / (tot + 1e-16)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    x = np.linspace(0.0, 1.0, 101)
    return float(_TRAPEZOID(np.interp(x, mrec, mpre), x))


def precompute_per_image_matches(
    image_ids: Sequence[str],
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    preds_by_image: Dict[str, List[Dict[str, Any]]],
    class_names: Sequence[str],
    iou_threshold: float = 0.50,
    sconf: float = 0.13,
) -> Dict[str, Any]:
    """Precompute per-image, per-class matching statistics for BOTH AP/mAP and operating-point P/R/F1."""
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    n_classes = len(class_names)
    n_images = len(image_ids)

    ap_tp: List[List[np.ndarray]] = [[np.empty(0, dtype=np.int8) for _ in range(n_images)] for _ in range(n_classes)]
    ap_fp: List[List[np.ndarray]] = [[np.empty(0, dtype=np.int8) for _ in range(n_images)] for _ in range(n_classes)]
    ap_conf: List[List[np.ndarray]] = [
        [np.empty(0, dtype=np.float64) for _ in range(n_images)] for _ in range(n_classes)
    ]

    gt_counts = np.zeros((n_classes, n_images), dtype=np.int64)
    op_tp_counts = np.zeros((n_classes, n_images), dtype=np.int64)
    op_fp_counts = np.zeros((n_classes, n_images), dtype=np.int64)

    for img_idx, img_id in enumerate(image_ids):
        if img_id not in gt_by_image:
            raise KeyError(f"Ground truth missing key for image '{img_id}'.")
        if img_id not in preds_by_image:
            raise KeyError(f"Predictions missing key for image '{img_id}'.")

        gts = gt_by_image[img_id]
        preds = preds_by_image[img_id]

        if gts:
            gt_boxes = np.array([g["bbox"] for g in gts], dtype=np.float32)
            gt_cls = np.array([cls_to_idx[g["category_name"]] for g in gts], dtype=np.int64)
            for c_idx in gt_cls:
                gt_counts[c_idx, img_idx] += 1
        else:
            gt_boxes = np.empty((0, 4), dtype=np.float32)
            gt_cls = np.empty((0,), dtype=np.int64)

        # Pathway A: Full confidence-ranked predictions for AP@0.5 / mAP@0.5 (NO sconf truncation)
        if preds:
            pred_boxes = np.array([p["bbox"] for p in preds], dtype=np.float32)
            pred_scores = np.array([p["score"] for p in preds], dtype=np.float64)
            pred_cls = np.array([cls_to_idx[p["category_name"]] for p in preds], dtype=np.int64)

            order = np.argsort(-pred_scores)
            pred_boxes = pred_boxes[order]
            pred_scores = pred_scores[order]
            pred_cls = pred_cls[order]

            matched_ap = match_predictions_one_to_one(
                gt_boxes=gt_boxes,
                gt_classes=gt_cls,
                pred_boxes=pred_boxes,
                pred_classes=pred_cls,
                iou_threshold=iou_threshold,
            )

            for c_idx in range(n_classes):
                mask = pred_cls == c_idx
                if np.any(mask):
                    tp_c = matched_ap[mask].astype(np.int8)
                    ap_tp[c_idx][img_idx] = tp_c
                    ap_fp[c_idx][img_idx] = (1 - tp_c).astype(np.int8)
                    ap_conf[c_idx][img_idx] = pred_scores[mask]

            # Pathway B: Operating-point matching at conf >= sconf (0.13) for Precision, Recall, F1
            op_mask = pred_scores >= sconf
            if np.any(op_mask):
                op_boxes = pred_boxes[op_mask]
                op_cls = pred_cls[op_mask]
                matched_op = match_predictions_one_to_one(
                    gt_boxes=gt_boxes,
                    gt_classes=gt_cls,
                    pred_boxes=op_boxes,
                    pred_classes=op_cls,
                    iou_threshold=iou_threshold,
                )
                for c_idx in range(n_classes):
                    cmask = op_cls == c_idx
                    if np.any(cmask):
                        n_tp = int(np.sum(matched_op[cmask]))
                        n_tot = int(np.sum(cmask))
                        op_tp_counts[c_idx, img_idx] = n_tp
                        op_fp_counts[c_idx, img_idx] = n_tot - n_tp

    # Pre-sort all predictions per class once (matching Ultralytics v8.3.162 np.argsort(-conf))
    # for fast, duplicate-preserving weighted-cumsum bootstrap evaluation.
    ap_sorted_tp: List[np.ndarray] = []
    ap_sorted_img: List[np.ndarray] = []
    for c_idx in range(n_classes):
        tp_parts: List[np.ndarray] = []
        conf_parts: List[np.ndarray] = []
        img_parts: List[np.ndarray] = []
        for img_idx in range(n_images):
            c_arr = ap_conf[c_idx][img_idx]
            if c_arr.size > 0:
                tp_parts.append(ap_tp[c_idx][img_idx])
                conf_parts.append(c_arr)
                img_parts.append(np.full(c_arr.size, img_idx, dtype=np.int64))
        if conf_parts:
            all_tp = np.concatenate(tp_parts).astype(np.float64)
            all_conf = np.concatenate(conf_parts)
            all_img = np.concatenate(img_parts)
            sort_ord = np.argsort(-all_conf)
            ap_sorted_tp.append(all_tp[sort_ord])
            ap_sorted_img.append(all_img[sort_ord])
        else:
            ap_sorted_tp.append(np.empty(0, dtype=np.float64))
            ap_sorted_img.append(np.empty(0, dtype=np.int64))

    return {
        "image_ids": list(image_ids),
        "class_names": list(class_names),
        "iou_threshold": float(iou_threshold),
        "sconf": float(sconf),
        "ap_tp": ap_tp,
        "ap_fp": ap_fp,
        "ap_conf": ap_conf,
        "ap_sorted_tp": ap_sorted_tp,
        "ap_sorted_img": ap_sorted_img,
        "gt_counts": gt_counts,
        "op_tp_counts": op_tp_counts,
        "op_fp_counts": op_fp_counts,
    }


def evaluate_from_precomputed(
    precomputed: Dict[str, Any],
    image_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute class-wise AP@0.5, fixed-category mAP@0.5, and operating-point P/R/F1.

    Duplicate indices in `image_indices` (from bootstrap resampling with replacement) are
    strictly preserved via exact multiplicity weighting / tiling.

    Note on mAP aggregation policy:
    Overall mAP@0.5 is defined over the fixed set of C categories (Section 4.3.E). If any
    category has 0 GT in a resample, its AP is `NaN` and overall `mAP@0.5` for that replicate
    is `NaN` (excluded from the empirical CI and tracked via `B_valid_mAP`), rather than
    averaging over a shifting subset of present classes.
    """
    class_names: List[str] = precomputed["class_names"]
    n_images = len(precomputed["image_ids"])

    if image_indices is None:
        multiplicities = np.ones(n_images, dtype=np.int64)
    else:
        idx_arr = np.asarray(image_indices, dtype=np.int64)
        multiplicities = np.bincount(idx_arr, minlength=n_images)

    gt_counts = precomputed["gt_counts"]
    op_tp_counts = precomputed["op_tp_counts"]
    op_fp_counts = precomputed["op_fp_counts"]

    cls_gt = gt_counts @ multiplicities
    cls_op_tp = op_tp_counts @ multiplicities
    cls_op_fp = op_fp_counts @ multiplicities

    ap_per_class: Dict[str, float] = {}
    ap_values: List[float] = []
    prec_list: List[float] = []
    rec_list: List[float] = []
    f1_list: List[float] = []
    per_class_operating: Dict[str, Dict[str, float]] = {}

    ap_sorted_tp = precomputed["ap_sorted_tp"]
    ap_sorted_img = precomputed["ap_sorted_img"]

    for c_idx, cname in enumerate(class_names):
        n_gt = int(cls_gt[c_idx])
        ap_val = _compute_ap_weighted_presorted(
            tp_sorted=ap_sorted_tp[c_idx],
            img_sorted=ap_sorted_img[c_idx],
            multiplicities=multiplicities,
            num_gt=n_gt,
        )
        ap_per_class[cname] = ap_val
        ap_values.append(ap_val)

        tp_op = float(cls_op_tp[c_idx])
        fp_op = float(cls_op_fp[c_idx])
        p_c = tp_op / (tp_op + fp_op) if (tp_op + fp_op) > 0.0 else 0.0
        r_c = tp_op / float(n_gt) if n_gt > 0 else 0.0
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0.0 else 0.0

        prec_list.append(p_c)
        rec_list.append(r_c)
        f1_list.append(f1_c)
        per_class_operating[cname] = {
            "gt_boxes": n_gt,
            "tp": int(cls_op_tp[c_idx]),
            "fp": int(cls_op_fp[c_idx]),
            "precision": p_c,
            "recall": r_c,
            "f1": f1_c,
        }

    overall_map = float("nan") if any(np.isnan(v) for v in ap_values) else float(np.mean(ap_values))
    macro_p = float(np.mean(prec_list))
    macro_r = float(np.mean(rec_list))
    overall_f1_from_pr = (2.0 * macro_p * macro_r / (macro_p + macro_r)) if (macro_p + macro_r) > 0.0 else 0.0
    mean_class_f1 = float(np.mean(f1_list))

    return {
        "overall_map50": overall_map,
        "ap50_per_class": ap_per_class,
        "operating_point": {
            "sconf": precomputed["sconf"],
            "precision": macro_p,
            "recall": macro_r,
            "f1_from_macro_pr": overall_f1_from_pr,
            "mean_class_f1": mean_class_f1,
            "per_class": per_class_operating,
        },
    }


def evaluate_chestxdet_harmonized(
    gt_json_path: Path,
    predictions_json_path: Path,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    iou_threshold: Optional[float] = None,
    sconf: Optional[float] = None,
    verify_reference_counts: bool = True,
) -> Dict[str, Any]:
    """Run the complete nine-category harmonized zero-shot ChestX-Det evaluation."""
    rules = load_mapping_rules(mapping_path)
    eval_rules = rules["evaluation_rules"]
    iou_thr = float(eval_rules["matching_iou_threshold"] if iou_threshold is None else iou_threshold)
    op_sconf = float(eval_rules["operating_confidence_threshold_sconf"] if sconf is None else sconf)

    image_ids, gt_by_image, gt_stats = load_chestxdet_ground_truth(
        gt_json_path,
        rules,
        verify_reference_counts=verify_reference_counts,
    )
    raw_preds = json.loads(predictions_json_path.read_text(encoding="utf-8"))
    norm_preds, pred_stats = normalize_vindr_predictions(raw_preds, image_ids, rules)

    precomp = precompute_per_image_matches(
        image_ids=image_ids,
        gt_by_image=gt_by_image,
        preds_by_image=norm_preds,
        class_names=rules["canonical_evaluation_classes"],
        iou_threshold=iou_thr,
        sconf=op_sconf,
    )
    metrics = evaluate_from_precomputed(precomp)
    return {
        "protocol": rules["dataset"],
        "num_evaluated_radiographs": len(image_ids),
        "num_harmonized_categories": len(rules["canonical_evaluation_classes"]),
        "gt_summary": gt_stats,
        "prediction_summary": pred_stats,
        "metrics": metrics,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run nine-category harmonized zero-shot ChestX-Det evaluation for CA-DCF-Net."
    )
    parser.add_argument("--gt-json", type=Path, required=True, help="Official ChestX-Det test annotation JSON.")
    parser.add_argument(
        "--predictions-json",
        type=Path,
        required=True,
        help="Model predictions JSON (confidence-ranked for mAP, e.g., m3_predictions_for_map.json).",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=DEFAULT_MAPPING_PATH,
        help=f"Path to harmonization mapping JSON (default: {DEFAULT_MAPPING_PATH}).",
    )
    parser.add_argument("--iou-threshold", type=float, default=None, help="Override matching IoU (default: 0.50).")
    parser.add_argument("--sconf", type=float, default=None, help="Override operating threshold for P/R/F1 (default: 0.13).")
    parser.add_argument(
        "--allow-custom-subset",
        action="store_true",
        help="Skip enforcing exact Supplementary Table S2 counts (553 images / 1,732 boxes); use only for subsets.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save evaluation summary JSON.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = evaluate_chestxdet_harmonized(
        gt_json_path=args.gt_json,
        predictions_json_path=args.predictions_json,
        mapping_path=args.mapping,
        iou_threshold=args.iou_threshold,
        sconf=args.sconf,
        verify_reference_counts=not args.allow_custom_subset,
    )

    m = result["metrics"]
    op = m["operating_point"]
    diag = result["gt_summary"]["nodule_mass_overlap_diagnostics"]
    print(f"\n=== {result['protocol']} ===")
    print(
        f"Radiographs: {result['num_evaluated_radiographs']} | "
        f"Harmonized categories: {result['num_harmonized_categories']} | "
        f"Compatible GT boxes: {result['gt_summary']['compatible_gt_boxes']} "
        f"(excluded GT: {result['gt_summary']['excluded_gt_boxes']})"
    )
    print(
        f"Nodule/Mass remap overlap diagnostics (unmerged): "
        f"exact_dup_pairs={diag['exact_duplicate_pairs_total']} "
        f"(cross-source={diag['exact_duplicate_pairs_cross_source']}), "
        f"IoU>=0.90_pairs={diag['high_iou_pairs_total']} "
        f"(cross-source={diag['high_iou_pairs_cross_source']})"
    )
    print(f"Overall mAP@0.5 : {m['overall_map50']:.4f}")
    print(
        f"Operating Point (s_conf={op['sconf']:.2f}): "
        f"Precision={op['precision']:.4f} | Recall={op['recall']:.4f} | "
        f"F1(2PR/(P+R))={op['f1_from_macro_pr']:.4f} | Mean Class F1={op['mean_class_f1']:.4f}"
    )
    print("\nClass-wise AP@0.5:")
    for cname, ap in m["ap50_per_class"].items():
        n_gt = op["per_class"][cname]["gt_boxes"]
        print(f"  {cname:<20} (n={n_gt:4d}): {ap:.4f}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation results to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
