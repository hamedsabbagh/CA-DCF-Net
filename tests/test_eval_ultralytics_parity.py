#!/usr/bin/env python3
"""
Strict Direct Numerical Parity Test against Installed Ultralytics v8.3.162.

Run this script inside the target environment with `ultralytics==8.3.162` installed:
    python tests/test_eval_ultralytics_parity.py
    python tests/test_eval_ultralytics_parity.py --gt-json /path/to/ChestX_Det_test.json

Verifies with strict assertions:
1. Exact package version: raises RuntimeError if `ultralytics.__version__ != "8.3.162"`.
2. Direct numerical parity of `eval.chestxdet_harmonized_eval.compute_ap_ultralytics`
   against `ultralytics.utils.metrics.ap_per_class` across:
   - Random multi-class TP/FP/confidence arrays
   - Exact equal-confidence tie arrays (asserted to < 1e-12)
3. Direct numerical parity of `eval.chestxdet_harmonized_eval.match_predictions_one_to_one`
   and `compute_box_iou_matrix` against `ultralytics.utils.metrics.box_iou` (float32 + 1e-7)
   across random cases AND exact boundary IoU cases (`0.4999`, `0.5000` at multiple scales,
   and `0.5001` — ALL strictly asserted).
4. Optional real ChestX-Det ground-truth verification (553 radiographs, 1,551 compatible
   boxes, 181 excluded boxes, 1,732 total boxes, and Nodule/Mass overlap diagnostics).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.chestxdet_harmonized_eval import (  # noqa: E402
    DEFAULT_MAPPING_PATH,
    compute_ap_ultralytics,
    compute_box_iou_matrix,
    load_chestxdet_ground_truth,
    load_mapping_rules,
    match_predictions_one_to_one,
)


def _ultralytics_match_reference(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Reference matching directly invoking `ultralytics.utils.metrics.box_iou` (float32)."""
    from ultralytics.utils.metrics import box_iou

    n_pred = pred_boxes.shape[0]
    tp = np.zeros(n_pred, dtype=bool)
    if n_pred == 0 or gt_boxes.shape[0] == 0:
        return tp

    t_gt = torch.as_tensor(gt_boxes, dtype=torch.float32)
    t_pr = torch.as_tensor(pred_boxes, dtype=torch.float32)
    iou = box_iou(t_gt, t_pr).cpu().numpy()
    correct_class = gt_classes[:, None] == pred_classes[None, :]
    iou = iou * correct_class

    x = np.where(iou >= iou_threshold)
    if x[0].shape[0]:
        matches = np.concatenate((np.stack(x, 1), iou[x[0], x[1]][:, None]), 1)
        if x[0].shape[0] > 1:
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        tp[matches[:, 1].astype(int)] = True
    return tp


def test_ap_parity() -> None:
    from ultralytics.utils.metrics import ap_per_class

    rng = np.random.default_rng(42)

    # 1a. Random multi-class test (distinct confidences)
    n_preds = 400
    n_classes = 9
    tp_flags = rng.integers(0, 2, size=(n_preds, 1)).astype(bool)
    conf = rng.uniform(0.001, 0.999, size=n_preds)
    pred_cls = rng.integers(0, n_classes, size=n_preds)
    target_cls = rng.integers(0, n_classes, size=250)

    _, _, _, _, _, ap_ultra, unique_cls, *_ = ap_per_class(
        tp=tp_flags,
        conf=conf,
        pred_cls=pred_cls,
        target_cls=target_cls,
        plot=False,
    )

    max_diff = 0.0
    for idx, c in enumerate(unique_cls.astype(int)):
        mask = pred_cls == c
        n_gt = int(np.sum(target_cls == c))
        tp_c = tp_flags[mask, 0].astype(np.float64)
        fp_c = 1.0 - tp_c
        ap_ours = compute_ap_ultralytics(tp_c, fp_c, conf[mask], num_gt=n_gt)
        ap_ref = float(ap_ultra[idx, 0])
        diff = abs(ap_ours - ap_ref)
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"AP mismatch on class {c}: ours={ap_ours:.12f}, ultra={ap_ref:.12f}"

    print(f"[PASS] 1a. Multi-class AP@0.5 parity vs Ultralytics ap_per_class: max |diff| = {max_diff:.2e}")

    # 1b. Strict equal-confidence tie parity test (must match < 1e-12)
    tie_cases = [
        (np.array([1, 0, 1, 0, 1, 0], dtype=bool), np.array([0.5, 0.5, 0.5, 0.5, 0.2, 0.2]), 3),
        (
            rng.integers(0, 2, size=80).astype(bool),
            rng.choice([0.1, 0.25, 0.5, 0.75, 0.9], size=80),
            40,
        ),
    ]
    max_tie_diff = 0.0
    for tp_1d, conf_tie, n_gt in tie_cases:
        tp_2d = tp_1d[:, None]
        pcls_tie = np.zeros(len(tp_1d), dtype=int)
        tcls_tie = np.zeros(n_gt, dtype=int)
        _, _, _, _, _, ap_u_tie, *_ = ap_per_class(tp_2d, conf_tie, pcls_tie, tcls_tie, plot=False)
        ap_o_tie = compute_ap_ultralytics(tp_1d.astype(float), 1.0 - tp_1d.astype(float), conf_tie, num_gt=n_gt)
        tie_diff = abs(ap_o_tie - float(ap_u_tie[0, 0]))
        max_tie_diff = max(max_tie_diff, tie_diff)
        assert tie_diff < 1e-12, (
            f"Equal-confidence tie AP mismatch: ours={ap_o_tie:.12f}, ultra={float(ap_u_tie[0, 0]):.12f}"
        )
    print(f"[PASS] 1b. Exact equal-confidence tie AP@0.5 parity strictly asserted: max |diff| = {max_tie_diff:.2e}")


def test_matching_parity() -> None:
    from ultralytics.utils.metrics import box_iou

    rng = np.random.default_rng(7)
    n_cases = 50
    for case_idx in range(n_cases):
        n_gt = int(rng.integers(1, 15))
        n_pr = int(rng.integers(1, 25))
        gt_xy1 = rng.uniform(0, 500, size=(n_gt, 2)).astype(np.float32)
        gt_wh = rng.uniform(20, 150, size=(n_gt, 2)).astype(np.float32)
        gt_boxes = np.hstack([gt_xy1, gt_xy1 + gt_wh])
        gt_cls = rng.integers(0, 5, size=n_gt)

        pr_xy1 = rng.uniform(0, 500, size=(n_pr, 2)).astype(np.float32)
        pr_wh = rng.uniform(20, 150, size=(n_pr, 2)).astype(np.float32)
        pr_boxes = np.hstack([pr_xy1, pr_xy1 + pr_wh])
        pr_cls = rng.integers(0, 5, size=n_pr)

        iou_ours = compute_box_iou_matrix(gt_boxes, pr_boxes)
        iou_ref = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pr_boxes)).cpu().numpy()
        assert np.array_equal(iou_ours, iou_ref), f"Bitwise IoU mismatch on case {case_idx}."

        m_ours = match_predictions_one_to_one(gt_boxes, gt_cls, pr_boxes, pr_cls, iou_threshold=0.50)
        m_ref = _ultralytics_match_reference(gt_boxes, gt_cls, pr_boxes, pr_cls, iou_threshold=0.50)
        assert np.array_equal(m_ours, m_ref), f"Matching mismatch on case {case_idx}."

    print(f"[PASS] 2a. Random float32+eps IoU & 1-to-1 matching parity: {n_cases}/{n_cases} bitwise-exact matches.")

    # 2b. Strict boundary IoU tests around 0.50 (including exact 0.5000 at large AND unit box scales!)
    boundary_cases = [
        ("large_0.4999", np.array([[0.0, 0.0, 100.0, 100.0]]), np.array([[0.0, 0.0, 49.99, 100.0]])),
        ("large_0.5000", np.array([[0.0, 0.0, 100.0, 100.0]]), np.array([[0.0, 0.0, 50.00, 100.0]])),
        ("large_0.5001", np.array([[0.0, 0.0, 100.0, 100.0]]), np.array([[0.0, 0.0, 50.01, 100.0]])),
        ("unit_0.5000", np.array([[0.0, 0.0, 1.0, 1.0]]), np.array([[0.0, 0.0, 0.50, 1.0]])),
    ]
    gt_c = np.array([0], dtype=int)
    pr_c = np.array([0], dtype=int)
    for label, gt_b, pr_b in boundary_cases:
        iou_o = compute_box_iou_matrix(gt_b, pr_b)
        iou_r = box_iou(torch.as_tensor(gt_b, dtype=torch.float32), torch.as_tensor(pr_b, dtype=torch.float32)).numpy()
        assert np.array_equal(iou_o, iou_r), f"Boundary IoU mismatch at {label}: {iou_o} vs {iou_r}"
        mo = match_predictions_one_to_one(gt_b, gt_c, pr_b, pr_c, iou_threshold=0.50)
        mr = _ultralytics_match_reference(gt_b, gt_c, pr_b, pr_c, iou_threshold=0.50)
        assert np.array_equal(mo, mr), f"Boundary match mismatch at {label}: ours={mo}, ultra={mr}"
        print(f"    [OK] Boundary {label}: iou={float(iou_o[0, 0]):.10f}, matched={bool(mo[0])} (identical)")

    print("[PASS] 2b. All boundary IoU cases (0.4999, exact 0.5000 at 100x100 & 1x1, 0.5001) strictly asserted.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict direct parity test against Ultralytics v8.3.162.")
    parser.add_argument(
        "--gt-json",
        type=Path,
        default=None,
        help="Optional path to official ChestX_Det_test.json to verify Table S2 counts and overlap diagnostics.",
    )
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING_PATH)
    args = parser.parse_args()

    import ultralytics

    if ultralytics.__version__ != "8.3.162":
        raise RuntimeError(
            f"Expected ultralytics==8.3.162 for exact manuscript parity, found {ultralytics.__version__}."
        )
    print(f"[PASS] 0. Exact Ultralytics version verified: {ultralytics.__version__}")

    test_ap_parity()
    test_matching_parity()

    if args.gt_json is not None:
        rules = load_mapping_rules(args.mapping)
        image_ids, _, stats = load_chestxdet_ground_truth(
            args.gt_json, rules, verify_reference_counts=True
        )
        print(
            f"[PASS] 3. Official ChestX-Det cohort verified: {len(image_ids)} radiographs, "
            f"{stats['compatible_gt_boxes']} compatible + {stats['excluded_gt_boxes']} excluded = "
            f"{stats['all_13_classes_gt_boxes']} total boxes."
        )
        print("       Nodule/Mass remap overlap diagnostics:", stats["nodule_mass_overlap_diagnostics"])
    else:
        print("[SKIP] 3. Pass --gt-json /path/to/ChestX_Det_test.json to verify the real external cohort.")

    print("\nALL STRICT ULTRALYTICS v8.3.162 PARITY ASSERTIONS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
