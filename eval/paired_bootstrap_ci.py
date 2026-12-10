#!/usr/bin/env python3
"""
Non-Parametric Percentile Bootstrap & Paired Difference Confidence Intervals
(plus Multi-Seed Sample Mean +/- SD Aggregation) for CA-DCF-Net.

Protocol Alignment (Manuscript Section 4.3.E, Tables 3, 5, 8):
- Resampling: Image-level non-parametric percentile bootstrap with replacement
  (B = 1,000 replicates, fixed bootstrap RNG seed = 0, strictly distinct from the
  training seed). Optional cluster/patient-level resampling is supported via `cluster_ids`.
- Duplicate preservation: Per-image matches are precomputed ONCE; each replicate passes
  integer indices with exact multiplicities, guaranteeing an image drawn `k` times
  contributes `k` copies of its GT and predictions.
- Strict input integrity:
  * M1 and M3 precomputed structures must share identical `image_ids`, `class_names`,
    `iou_threshold`, and `sconf`.
  * Missing radiograph keys in prediction JSONs raise an explicit error (empty list `[]`
    is required for images with zero detections).
  * VinDr-CXR test split manifests are verified for uniqueness, 100% membership in DS.csv,
    and expected cohort size (default 3,000 images).
- Fixed-category mAP policy & explicit replicate validity reporting:
  Per Section 4.3.E, any replicate with zero GT for category `c` yields `NaN` for `AP_c`
  and `NaN` for fixed-category overall `mAP@0.5` (unlike Ultralytics' `target_cls` subset
  averaging). All valid replicate counts are explicitly reported under `validity_summary`
  (`B_total`, `B_valid_per_class`, `B_valid_mAP`, `B_valid_delta`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from eval.chestxdet_harmonized_eval import (
        DEFAULT_MAPPING_PATH,
        evaluate_from_precomputed,
        load_chestxdet_ground_truth,
        load_mapping_rules,
        normalize_vindr_predictions,
        precompute_per_image_matches,
    )
except ImportError:
    from chestxdet_harmonized_eval import (  # type: ignore
        DEFAULT_MAPPING_PATH,
        evaluate_from_precomputed,
        load_chestxdet_ground_truth,
        load_mapping_rules,
        normalize_vindr_predictions,
        precompute_per_image_matches,
    )

VINDR_14_CLASSES: List[str] = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Consolidation",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
]


def summarize_percentile_ci(
    observed: float,
    samples: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute two-sided percentile CI [Q_{alpha/2}, Q_{1-alpha/2}] over valid (finite) replicates."""
    arr = np.asarray(samples, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    b_total = int(arr.size)
    b_valid = int(valid.size)
    if b_valid == 0:
        return {
            "observed": float(observed),
            "ci_lower_95": float("nan"),
            "ci_upper_95": float("nan"),
            "b_valid": 0,
            "b_total": b_total,
        }
    q_low = float(np.percentile(valid, 100.0 * (alpha / 2.0)))
    q_high = float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "observed": float(observed),
        "ci_lower_95": q_low,
        "ci_upper_95": q_high,
        "b_valid": b_valid,
        "b_total": b_total,
    }


def compute_multiseed_mean_sd(values: Sequence[float]) -> Dict[str, float]:
    """Compute sample mean and sample standard deviation (ddof=1) across independent training seeds."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        raise ValueError(f"Need at least 2 seed runs to compute sample SD (ddof=1), got {arr.size}.")
    if not np.isfinite(arr).all():
        raise ValueError("Seed metric values must all be finite.")
    return {
        "n_seeds": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)),
    }


def _sample_bootstrap_indices(
    rng: np.random.Generator,
    n_images: int,
    cluster_groups: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """Draw one bootstrap index vector preserving duplicates (image-level or cluster-level)."""
    if cluster_groups is None:
        return rng.integers(0, n_images, size=n_images, dtype=np.int64)
    n_clusters = len(cluster_groups)
    sampled_c = rng.integers(0, n_clusters, size=n_clusters, dtype=np.int64)
    return np.concatenate([cluster_groups[int(c)] for c in sampled_c])


def run_paired_bootstrap_from_precomputed(
    precomp_m1: Dict[str, Any],
    precomp_m3: Dict[str, Any],
    num_bootstrap: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    cluster_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run paired non-parametric percentile bootstrap comparing M3 against M1."""
    if precomp_m1["image_ids"] != precomp_m3["image_ids"]:
        raise ValueError("M1 and M3 precomputed structures must have identical ordered image_ids.")
    if precomp_m1["class_names"] != precomp_m3["class_names"]:
        raise ValueError("M1 and M3 precomputed structures must share identical class_names.")
    for key in ("iou_threshold", "sconf"):
        if float(precomp_m1[key]) != float(precomp_m3[key]):
            raise ValueError(
                f"M1 and M3 must use identical {key}: {precomp_m1[key]} != {precomp_m3[key]}"
            )
    if num_bootstrap <= 0:
        raise ValueError(f"num_bootstrap must be positive, got {num_bootstrap}.")

    image_ids = precomp_m1["image_ids"]
    class_names = precomp_m1["class_names"]
    n_images = len(image_ids)

    cluster_groups: Optional[List[np.ndarray]] = None
    if cluster_ids is not None:
        if len(cluster_ids) != n_images:
            raise ValueError(f"cluster_ids length ({len(cluster_ids)}) != n_images ({n_images}).")
        group_dict: Dict[str, List[int]] = {}
        for idx, cid in enumerate(cluster_ids):
            group_dict.setdefault(str(cid), []).append(idx)
        cluster_groups = [np.array(group_dict[k], dtype=np.int64) for k in sorted(group_dict.keys())]

    obs_m1 = evaluate_from_precomputed(precomp_m1)
    obs_m3 = evaluate_from_precomputed(precomp_m3)

    m1_map = np.empty(num_bootstrap, dtype=np.float64)
    m3_map = np.empty(num_bootstrap, dtype=np.float64)
    delta_map = np.empty(num_bootstrap, dtype=np.float64)

    m1_p = np.empty(num_bootstrap, dtype=np.float64)
    m1_r = np.empty(num_bootstrap, dtype=np.float64)
    m1_f1 = np.empty(num_bootstrap, dtype=np.float64)

    m3_p = np.empty(num_bootstrap, dtype=np.float64)
    m3_r = np.empty(num_bootstrap, dtype=np.float64)
    m3_f1 = np.empty(num_bootstrap, dtype=np.float64)

    delta_f1 = np.empty(num_bootstrap, dtype=np.float64)

    m1_cls = {c: np.empty(num_bootstrap, dtype=np.float64) for c in class_names}
    m3_cls = {c: np.empty(num_bootstrap, dtype=np.float64) for c in class_names}
    delta_cls = {c: np.empty(num_bootstrap, dtype=np.float64) for c in class_names}

    rng = np.random.default_rng(seed)

    for b in range(num_bootstrap):
        sampled_idx = _sample_bootstrap_indices(rng, n_images, cluster_groups=cluster_groups)

        res1 = evaluate_from_precomputed(precomp_m1, image_indices=sampled_idx)
        res3 = evaluate_from_precomputed(precomp_m3, image_indices=sampled_idx)

        m1_map[b] = res1["overall_map50"]
        m3_map[b] = res3["overall_map50"]
        delta_map[b] = res3["overall_map50"] - res1["overall_map50"]

        op1 = res1["operating_point"]
        op3 = res3["operating_point"]
        m1_p[b], m1_r[b], m1_f1[b] = op1["precision"], op1["recall"], op1["f1_from_macro_pr"]
        m3_p[b], m3_r[b], m3_f1[b] = op3["precision"], op3["recall"], op3["f1_from_macro_pr"]
        delta_f1[b] = op3["f1_from_macro_pr"] - op1["f1_from_macro_pr"]

        for cname in class_names:
            ap1 = res1["ap50_per_class"][cname]
            ap3 = res3["ap50_per_class"][cname]
            m1_cls[cname][b] = ap1
            m3_cls[cname][b] = ap3
            delta_cls[cname][b] = ap3 - ap1

    m1_map_ci = summarize_percentile_ci(obs_m1["overall_map50"], m1_map, alpha=alpha)
    m3_map_ci = summarize_percentile_ci(obs_m3["overall_map50"], m3_map, alpha=alpha)
    delta_map_ci = summarize_percentile_ci(
        obs_m3["overall_map50"] - obs_m1["overall_map50"], delta_map, alpha=alpha
    )
    m1_cls_ci = {
        c: summarize_percentile_ci(obs_m1["ap50_per_class"][c], m1_cls[c], alpha=alpha)
        for c in class_names
    }
    m3_cls_ci = {
        c: summarize_percentile_ci(obs_m3["ap50_per_class"][c], m3_cls[c], alpha=alpha)
        for c in class_names
    }
    delta_cls_ci = {
        c: summarize_percentile_ci(
            obs_m3["ap50_per_class"][c] - obs_m1["ap50_per_class"][c], delta_cls[c], alpha=alpha
        )
        for c in class_names
    }

    validity_summary = {
        "B_total": int(num_bootstrap),
        "B_valid_mAP": int(m3_map_ci["b_valid"]),
        "B_valid_mAP_m1": int(m1_map_ci["b_valid"]),
        "B_valid_mAP_m3": int(m3_map_ci["b_valid"]),
        "B_valid_delta": int(delta_map_ci["b_valid"]),
        "B_valid_per_class": {c: int(delta_cls_ci[c]["b_valid"]) for c in class_names},
    }

    return {
        "protocol": {
            "num_images": n_images,
            "num_classes": len(class_names),
            "bootstrap_replicates": num_bootstrap,
            "bootstrap_rng_seed": seed,
            "resampling_unit": "cluster" if cluster_groups is not None else "image",
            "iou_threshold": precomp_m1["iou_threshold"],
            "operating_sconf": precomp_m1["sconf"],
            "confidence_level": 1.0 - alpha,
            "map_zero_gt_policy": "fixed_category_set_nan_if_any_class_missing_gt",
        },
        "validity_summary": validity_summary,
        "m1": {
            "overall_map50": m1_map_ci,
            "precision": summarize_percentile_ci(obs_m1["operating_point"]["precision"], m1_p, alpha=alpha),
            "recall": summarize_percentile_ci(obs_m1["operating_point"]["recall"], m1_r, alpha=alpha),
            "f1_from_macro_pr": summarize_percentile_ci(
                obs_m1["operating_point"]["f1_from_macro_pr"], m1_f1, alpha=alpha
            ),
            "ap50_per_class": m1_cls_ci,
        },
        "m3": {
            "overall_map50": m3_map_ci,
            "precision": summarize_percentile_ci(obs_m3["operating_point"]["precision"], m3_p, alpha=alpha),
            "recall": summarize_percentile_ci(obs_m3["operating_point"]["recall"], m3_r, alpha=alpha),
            "f1_from_macro_pr": summarize_percentile_ci(
                obs_m3["operating_point"]["f1_from_macro_pr"], m3_f1, alpha=alpha
            ),
            "ap50_per_class": m3_cls_ci,
        },
        "paired_delta_m3_minus_m1": {
            "overall_map50": delta_map_ci,
            "f1_from_macro_pr": summarize_percentile_ci(
                obs_m3["operating_point"]["f1_from_macro_pr"] - obs_m1["operating_point"]["f1_from_macro_pr"],
                delta_f1,
                alpha=alpha,
            ),
            "ap50_per_class": delta_cls_ci,
        },
    }


def load_vindr_ground_truth_from_csv(
    csv_path: Path,
    split_ids_path: Path,
    expected_count: Optional[int] = 3000,
) -> Tuple[List[str], Dict[str, List[Dict[str, Any]]]]:
    """Load VinDr-CXR 14-class unmerged ground truth with strict split manifest validation."""
    import pandas as pd

    if not csv_path.exists():
        raise FileNotFoundError(f"VinDr-CXR CSV not found: {csv_path}")
    if not split_ids_path.exists():
        raise FileNotFoundError(f"VinDr-CXR test split manifest not found: {split_ids_path}")

    image_ids: List[str] = []
    for raw in split_ids_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            image_ids.append(Path(line).stem)

    if not image_ids:
        raise ValueError(f"Split manifest is empty: {split_ids_path}")

    if len(image_ids) != len(set(image_ids)):
        n_dup = len(image_ids) - len(set(image_ids))
        raise ValueError(
            f"Split manifest '{split_ids_path}' contains {n_dup} duplicate image_id entry/entries."
        )

    if expected_count is not None and len(image_ids) != int(expected_count):
        raise ValueError(
            f"Expected {expected_count} test images in '{split_ids_path}', got {len(image_ids)}. "
            "Pass --allow-custom-count (or expected_count=None) only for custom subsets."
        )

    df = pd.read_csv(csv_path)
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["class_id"] = df["class_id"].astype(int)

    csv_ids = set(df["image_id"].unique())
    split_set = set(image_ids)
    missing_in_csv = sorted(split_set - csv_ids)
    if missing_in_csv:
        raise ValueError(
            f"{len(missing_in_csv)} image_id(s) in '{split_ids_path}' are absent from '{csv_path}' "
            f"(e.g., {missing_in_csv[:5]})."
        )

    sub = df[df["image_id"].isin(split_set) & (df["class_id"] < 14)]
    gt_by_image: Dict[str, List[Dict[str, Any]]] = {img_id: [] for img_id in image_ids}
    for row in sub.itertuples(index=False):
        cid = int(row.class_id)
        gt_by_image[str(row.image_id)].append(
            {
                "bbox": [float(row.x_min), float(row.y_min), float(row.x_max), float(row.y_max)],
                "category_name": VINDR_14_CLASSES[cid],
            }
        )
    return image_ids, gt_by_image


def _normalize_vindr_14_predictions(
    raw_preds: Dict[str, List[Dict[str, Any]]],
    image_ids: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """Normalize prediction dicts into 14-class VinDr-CXR taxonomy; require 100% key coverage."""
    stem_lookup: Dict[str, List[str]] = {}
    for k in raw_preds.keys():
        stem_lookup.setdefault(Path(k).stem, []).append(k)

    resolved_keys: Dict[str, str] = {}
    missing_ids: List[str] = []
    for img_id in image_ids:
        if img_id in raw_preds:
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
        raise ValueError(
            f"VinDr predictions JSON is missing keys for {len(missing_ids)}/{len(image_ids)} test image(s) "
            f"(e.g., {missing_ids[:10]}). Every test image must exist in the JSON (use [] for zero detections)."
        )

    id_to_name = {i: name for i, name in enumerate(VINDR_14_CLASSES)}
    name_lower = {name.lower(): name for name in VINDR_14_CLASSES}

    out: Dict[str, List[Dict[str, Any]]] = {}
    for img_id in image_ids:
        raw_list = raw_preds[resolved_keys[img_id]]
        if not isinstance(raw_list, list):
            raise TypeError(
                f"Expected list of detections for image '{img_id}', got {type(raw_list).__name__}."
            )
        norm_list: List[Dict[str, Any]] = []
        for det in raw_list:
            cname = det.get("category_name")
            if cname is not None and str(cname).strip().lower() in name_lower:
                canon = name_lower[str(cname).strip().lower()]
            elif "class_id" in det and int(det["class_id"]) in id_to_name:
                canon = id_to_name[int(det["class_id"])]
            else:
                raise ValueError(f"Unknown VinDr-CXR class in '{img_id}': {det}")
            norm_list.append(
                {
                    "bbox": [float(v) for v in det["bbox"]],
                    "score": float(det["score"]),
                    "category_name": canon,
                }
            )
        out[img_id] = norm_list
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute paired image-level percentile bootstrap 95% CIs (M3 vs. M1) for VinDr-CXR or ChestX-Det."
    )
    parser.add_argument(
        "--dataset",
        choices=("vindr", "chestxdet"),
        required=True,
        help="Evaluation benchmark: 'vindr' (14-class internal) or 'chestxdet' (9-category harmonized zero-shot).",
    )
    parser.add_argument("--m1-preds", type=Path, required=True, help="M1 confidence-ranked predictions JSON.")
    parser.add_argument("--m3-preds", type=Path, required=True, help="M3 confidence-ranked predictions JSON.")
    parser.add_argument("--gt-json", type=Path, default=None, help="[chestxdet] Official ChestX-Det test JSON.")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING_PATH, help="[chestxdet] Harmonization mapping JSON.")
    parser.add_argument("--vindr-csv", type=Path, default=None, help="[vindr] Local VinDr-CXR annotation CSV (DS.csv).")
    parser.add_argument("--vindr-test-ids", type=Path, default=None, help="[vindr] Test split manifest (test_ids.txt or test.txt).")
    parser.add_argument(
        "--expected-test-count",
        type=int,
        default=3000,
        help="[vindr] Expected number of images in test split manifest (default: 3000).",
    )
    parser.add_argument(
        "--allow-custom-subset",
        action="store_true",
        help="Disable exact cohort count checks (553/1732 for ChestX-Det, 3000 for VinDr-CXR).",
    )
    parser.add_argument("--replicates", type=int, default=1000, help="Bootstrap replicates B (default: 1000).")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed (default: 0).")
    parser.add_argument("--iou-threshold", type=float, default=0.50, help="Matching IoU threshold (default: 0.50).")
    parser.add_argument("--sconf", type=float, default=0.13, help="Operating threshold for P/R/F1 (default: 0.13).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save bootstrap results JSON.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    raw_m1 = json.loads(args.m1_preds.read_text(encoding="utf-8"))
    raw_m3 = json.loads(args.m3_preds.read_text(encoding="utf-8"))

    if args.dataset == "chestxdet":
        if args.gt_json is None:
            raise ValueError("--gt-json is required when --dataset chestxdet.")
        rules = load_mapping_rules(args.mapping)
        image_ids, gt_by_image, _ = load_chestxdet_ground_truth(
            args.gt_json,
            rules,
            verify_reference_counts=not args.allow_custom_subset,
        )
        preds_m1, _ = normalize_vindr_predictions(raw_m1, image_ids, rules)
        preds_m3, _ = normalize_vindr_predictions(raw_m3, image_ids, rules)
        class_names = rules["canonical_evaluation_classes"]
    else:
        if args.vindr_csv is None or args.vindr_test_ids is None:
            raise ValueError("--vindr-csv and --vindr-test-ids are required when --dataset vindr.")
        exp_cnt = None if args.allow_custom_subset else args.expected_test_count
        image_ids, gt_by_image = load_vindr_ground_truth_from_csv(
            args.vindr_csv,
            args.vindr_test_ids,
            expected_count=exp_cnt,
        )
        preds_m1 = _normalize_vindr_14_predictions(raw_m1, image_ids)
        preds_m3 = _normalize_vindr_14_predictions(raw_m3, image_ids)
        class_names = VINDR_14_CLASSES

    pre1 = precompute_per_image_matches(
        image_ids=image_ids,
        gt_by_image=gt_by_image,
        preds_by_image=preds_m1,
        class_names=class_names,
        iou_threshold=args.iou_threshold,
        sconf=args.sconf,
    )
    pre3 = precompute_per_image_matches(
        image_ids=image_ids,
        gt_by_image=gt_by_image,
        preds_by_image=preds_m3,
        class_names=class_names,
        iou_threshold=args.iou_threshold,
        sconf=args.sconf,
    )

    summary = run_paired_bootstrap_from_precomputed(
        precomp_m1=pre1,
        precomp_m3=pre3,
        num_bootstrap=args.replicates,
        seed=args.seed,
    )

    m1_s = summary["m1"]["overall_map50"]
    m3_s = summary["m3"]["overall_map50"]
    d_s = summary["paired_delta_m3_minus_m1"]["overall_map50"]
    vs = summary["validity_summary"]

    print(
        f"\n=== Paired Bootstrap CI Summary ({args.dataset}, N={len(image_ids)}, "
        f"B={args.replicates}, seed={args.seed}) ==="
    )
    print(
        f"Validity      : B_total={vs['B_total']} | B_valid_mAP={vs['B_valid_mAP']} | "
        f"B_valid_delta={vs['B_valid_delta']}"
    )
    print(
        f"M1 mAP@0.5    : {m1_s['observed']:.4f} (95% CI: {m1_s['ci_lower_95']:.4f} - {m1_s['ci_upper_95']:.4f})"
    )
    print(
        f"M3 mAP@0.5    : {m3_s['observed']:.4f} (95% CI: {m3_s['ci_lower_95']:.4f} - {m3_s['ci_upper_95']:.4f})"
    )
    print(
        f"Delta (M3-M1) : {d_s['observed']:+.4f} (paired 95% CI: {d_s['ci_lower_95']:+.4f} to {d_s['ci_upper_95']:+.4f})"
    )
    print("B_valid_per_class:", vs["B_valid_per_class"])

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved bootstrap summary JSON to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
