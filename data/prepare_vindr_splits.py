#!/usr/bin/env python3
"""
VinDr-CXR Dataset Splitting and YOLO Label Preparation for CA-DCF-Net.

Creates strictly disjoint image-level partitions (10,500 train / 1,500 val / 3,000 test)
from the curated 15,000-image VinDr-CXR annotation table (14 thoracic abnormality classes
plus explicit "No finding" scans, class_id=14), writes Ultralytics-compatible split
manifests (`train.txt`, `val.txt`, `test.txt`) alongside `images/` and `labels/`, and
exports unmerged YOLO `.txt` labels into the shared `labels/` directory.

Note: Public VinDr-CXR annotation tables omit reliable patient_id metadata
(rad_id denotes the annotating radiologist); partitioning is therefore performed at
the image level using a deterministic random shuffle (default seed=0).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

VINDR_CLASS_NAMES: Dict[int, str] = {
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
NO_FINDING_CLASS_ID = 14
NO_FINDING_CLASS_NAME = "No finding"

REQUIRED_COLUMNS = {
    "image_id",
    "class_name",
    "class_id",
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "width",
    "height",
}


def load_annotations(csv_path: Path) -> pd.DataFrame:
    """Load and validate the locally prepared VinDr-CXR annotation table (e.g., DS.csv)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"Annotation CSV is empty: {csv_path}")

    if df["image_id"].isna().any():
        raise ValueError("Found missing values in 'image_id'.")
    df["image_id"] = df["image_id"].astype(str).str.strip()
    if (df["image_id"] == "").any():
        raise ValueError("Found empty strings in 'image_id'.")

    # Validate image dimensions across all rows (including No finding)
    for col in ("width", "height"):
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all() or (vals <= 0).any():
            raise ValueError(f"Column '{col}' must contain positive finite numeric values.")
        df[col] = vals.astype(float)

    dim_counts = df.groupby("image_id")[["width", "height"]].nunique()
    if ((dim_counts["width"] > 1) | (dim_counts["height"] > 1)).any():
        raise ValueError("Found images with inconsistent (width, height) dimensions.")

    # Validate canonical 1-to-1 class_id <-> class_name mapping
    cids = pd.to_numeric(df["class_id"], errors="coerce")
    if cids.isna().any() or not np.all(cids == np.floor(cids)):
        raise ValueError("Column 'class_id' must contain integers.")
    df["class_id"] = cids.astype(int)
    df["class_name"] = df["class_name"].astype(str).str.strip()

    expected_map = {**VINDR_CLASS_NAMES, NO_FINDING_CLASS_ID: NO_FINDING_CLASS_NAME}
    pairs = df[["class_id", "class_name"]].drop_duplicates()
    if pairs["class_id"].duplicated().any() or pairs["class_name"].duplicated().any():
        raise ValueError("Conflicting class_id <-> class_name mappings detected.")
    for row in pairs.itertuples(index=False):
        if expected_map.get(int(row.class_id)) != str(row.class_name):
            raise ValueError(f"Unexpected class mapping: ({row.class_id}, '{row.class_name}').")

    # Confirm explicit No finding images do not overlap with abnormal images
    nf_ids = set(df.loc[df["class_id"] == NO_FINDING_CLASS_ID, "image_id"])
    abn_ids = set(df.loc[df["class_id"] != NO_FINDING_CLASS_ID, "image_id"])
    if nf_ids & abn_ids:
        raise ValueError("Found images labeled as both 'No finding' and abnormal.")

    # Validate abnormal bounding boxes
    abn_mask = df["class_id"] != NO_FINDING_CLASS_ID
    abn = df.loc[abn_mask]
    for col in ("x_min", "y_min", "x_max", "y_max"):
        vals = pd.to_numeric(abn[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy(dtype=float)).all():
            raise ValueError(f"Abnormal rows contain invalid values in '{col}'.")
        df.loc[abn_mask, col] = vals.astype(float)

    abn = df.loc[abn_mask]
    invalid_boxes = (
        (abn["x_min"] < 0)
        | (abn["y_min"] < 0)
        | (abn["x_min"] >= abn["x_max"])
        | (abn["y_min"] >= abn["y_max"])
        | (abn["x_max"] > abn["width"])
        | (abn["y_max"] > abn["height"])
    )
    if invalid_boxes.any():
        raise ValueError(f"Found {int(invalid_boxes.sum())} invalid or out-of-bounds bounding boxes.")

    return df


def split_image_ids(
    df: pd.DataFrame,
    train_count: int = 10500,
    val_count: int = 1500,
    test_count: int = 3000,
    seed: int = 0,
) -> Dict[str, List[str]]:
    """Create strictly disjoint deterministic random image-level train/val/test partitions."""
    if min(train_count, val_count, test_count) <= 0:
        raise ValueError("Split counts must all be positive integers.")

    unique_ids = sorted(df["image_id"].unique().tolist())
    total_requested = train_count + val_count + test_count
    if len(unique_ids) != total_requested:
        raise ValueError(
            f"Expected exactly {total_requested} unique images ({train_count}/{val_count}/{test_count}), "
            f"but found {len(unique_ids)} in the CSV."
        )

    shuffled = list(unique_ids)
    random.Random(seed).shuffle(shuffled)
    splits = {
        "train": shuffled[:train_count],
        "val": shuffled[train_count : train_count + val_count],
        "test": shuffled[train_count + val_count :],
    }

    tr_s, va_s, te_s = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0
    assert len(tr_s | va_s | te_s) == total_requested
    return splits


def write_manifests(
    splits: Dict[str, List[str]],
    dataset_dir: Path,
    splits_dir: Path,
    image_ext: str = ".png",
) -> None:
    """Write Ultralytics manifests (`train/val/test.txt`) in dataset_dir and bare IDs in splits_dir.

    Ultralytics v8.3.162 resolves `./images/<id>.png` in `<dataset_dir>/train.txt` by replacing
    `./` with `<dataset_dir>/` (avoiding `..` which collides with `str.replace('./', parent)`).
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    ext = image_ext if image_ext.startswith(".") else f".{image_ext}"

    for split_name, ids in splits.items():
        (splits_dir / f"{split_name}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        rel_paths = [f"./images/{img_id}{ext}" for img_id in ids]
        (dataset_dir / f"{split_name}.txt").write_text("\n".join(rel_paths) + "\n", encoding="utf-8")


def export_yolo_labels(df: pd.DataFrame, image_ids: Sequence[str], labels_dir: Path) -> Tuple[int, int]:
    """Export unmerged YOLO `.txt` label files into `<dataset_dir>/labels/`."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    grouped = df.groupby("image_id")

    n_files = 0
    n_boxes = 0
    for img_id in image_ids:
        sub = grouped.get_group(img_id)
        abn = sub[sub["class_id"] != NO_FINDING_CLASS_ID]
        lines: List[str] = []

        for row in abn.itertuples(index=False):
            w_img, h_img = float(row.width), float(row.height)
            cx = ((float(row.x_min) + float(row.x_max)) / 2.0) / w_img
            cy = ((float(row.y_min) + float(row.y_max)) / 2.0) / h_img
            bw = (float(row.x_max) - float(row.x_min)) / w_img
            bh = (float(row.y_max) - float(row.y_min)) / h_img
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                raise ValueError(f"Normalized YOLO bbox out of bounds for image_id={img_id}.")
            lines.append(f"{int(row.class_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        content = "\n".join(lines) + ("\n" if lines else "")
        (labels_dir / f"{img_id}.txt").write_text(content, encoding="utf-8")
        n_files += 1
        n_boxes += len(lines)

    return n_files, n_boxes


def summarize_splits(df: pd.DataFrame, splits: Dict[str, List[str]], seed: int) -> Dict:
    """Compute per-split image counts, No finding ratios, and class box prevalences."""
    summary: Dict[str, Dict] = {}
    for name, ids in splits.items():
        sub = df[df["image_id"].isin(set(ids))]
        abn = sub[sub["class_id"] != NO_FINDING_CLASS_ID]
        nf_imgs = int(sub.loc[sub["class_id"] == NO_FINDING_CLASS_ID, "image_id"].nunique())
        total_boxes = int(len(abn))

        per_class = {}
        for cid, cname in VINDR_CLASS_NAMES.items():
            c_sub = abn[abn["class_id"] == cid]
            n_boxes = int(len(c_sub))
            per_class[cname] = {
                "class_id": cid,
                "boxes": n_boxes,
                "images": int(c_sub["image_id"].nunique()),
                "box_prevalence_pct": round(100.0 * n_boxes / total_boxes, 2) if total_boxes else 0.0,
            }

        summary[name] = {
            "total_images": len(ids),
            "no_finding_images": nf_imgs,
            "abnormal_images": int(abn["image_id"].nunique()),
            "abnormal_boxes_unmerged": total_boxes,
            "per_class": per_class,
        }

    return {
        "split_method": "deterministic_random_image_level",
        "seed": seed,
        "splits": summary,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare disjoint VinDr-CXR image-level splits and YOLO labels for CA-DCF-Net."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to VinDr-CXR annotation CSV (DS.csv).")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/VinDr-CXR"),
        help="VinDr-CXR dataset root containing images/ and labels/ (default: data/VinDr-CXR).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("splits"),
        help="Directory for bare image_id lists and split_summary.json (default: splits).",
    )
    parser.add_argument("--skip-labels", action="store_true", help="Write split manifests without exporting labels.")
    parser.add_argument(
        "--counts",
        type=int,
        nargs=3,
        metavar=("TRAIN", "VAL", "TEST"),
        default=[10500, 1500, 3000],
        help="Partition sizes (default: 10500 1500 3000).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for image-level shuffle (default: 0).")
    parser.add_argument("--image-ext", type=str, default=".png", help="Image file extension (default: .png).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    df = load_annotations(args.csv)
    train_n, val_n, test_n = args.counts

    splits = split_image_ids(df, train_n, val_n, test_n, seed=args.seed)
    write_manifests(splits, dataset_dir=args.dataset_dir, splits_dir=args.splits_dir, image_ext=args.image_ext)

    report = summarize_splits(df, splits, seed=args.seed)

    if not args.skip_labels:
        labels_dir = args.dataset_dir / "labels"
        all_ids = splits["train"] + splits["val"] + splits["test"]
        n_files, n_boxes = export_yolo_labels(df, all_ids, labels_dir)
        report["yolo_labels"] = {
            "labels_dir": str(labels_dir),
            "label_files": n_files,
            "boxes_written": n_boxes,
        }

    summary_path = args.splits_dir / "split_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Prepared VinDr-CXR splits (seed={args.seed}):")
    print(f"  Ultralytics manifests : {args.dataset_dir}/{{train,val,test}}.txt")
    print(f"  Bare image_id lists   : {args.splits_dir}/{{train,val,test}}_ids.txt")
    for name in ("train", "val", "test"):
        s = report["splits"][name]
        print(
            f"  {name:<5}: {s['total_images']:5d} images "
            f"({s['no_finding_images']:4d} No finding, {s['abnormal_images']:4d} abnormal, "
            f"{s['abnormal_boxes_unmerged']:5d} boxes)"
        )
    if not args.skip_labels:
        lbl = report["yolo_labels"]
        print(f"Exported {lbl['label_files']} YOLO label files ({lbl['boxes_written']} boxes) to '{lbl['labels_dir']}'.")
    print(f"Saved summary metadata to '{summary_path}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
