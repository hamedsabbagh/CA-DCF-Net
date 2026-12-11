#!/usr/bin/env python3
"""
VinDr-CXR Radiograph CLAHE Contrast Enhancement and Metadata Builder (DS.csv).

Implements the radiographic preprocessing pipeline described in Section 4.1 of the
CA-DCF-Net manuscript:
1. Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to grayscale
   chest radiographs converted from DICOM (`clipLimit=2.0`, `tileGridSize=(8, 8)` by default)
   and saves standardized 3-channel PNG images for Ultralytics YOLOv11 ingestion.
2. Optionally enriches the raw PhysioNet VinDr-CXR annotation table (`train.csv`, which
   omits `width` and `height` columns) by extracting exact pixel dimensions from each
   prepared PNG radiograph and writing the unified `DS.csv` table required by
   `data/prepare_vindr_splits.py`.

Examples
--------
Apply CLAHE and build DS.csv with extracted width/height:
    python data/preprocess_vindr_clahe.py \
      --input-images /path/to/raw_pngs \
      --output-images data/VinDr-CXR/images \
      --raw-csv /path/to/physionet_train.csv \
      --output-csv data/VinDr-CXR/DS.csv

Only extract width/height into DS.csv (if PNGs are already preprocessed):
    python data/preprocess_vindr_clahe.py \
      --input-images data/VinDr-CXR/images \
      --raw-csv /path/to/physionet_train.csv \
      --output-csv data/VinDr-CXR/DS.csv \
      --skip-clahe
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

VALID_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def apply_clahe_grayscale(
    gray_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply OpenCV CLAHE to an 8-bit grayscale radiograph and return an RGB-stacked uint8 array."""
    import cv2

    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_RGB2GRAY)
    if gray_img.dtype != np.uint8:
        arr = gray_img.astype(np.float64)
        mn, mx = float(arr.min()), float(arr.max())
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255.0
        else:
            arr = np.zeros_like(arr)
        gray_img = np.clip(np.rint(arr), 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])))
    enhanced = clahe.apply(gray_img)
    return np.stack([enhanced, enhanced, enhanced], axis=-1)


def process_images(
    input_dir: Path,
    output_dir: Optional[Path],
    skip_clahe: bool = False,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> Dict[str, Tuple[int, int]]:
    """Process radiographs (optionally with CLAHE) and return `{image_id: (width, height)}`."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input image directory not found: {input_dir}")

    img_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS)
    if not img_paths:
        raise ValueError(f"No supported image files found in {input_dir}")

    if not skip_clahe:
        if output_dir is None:
            raise ValueError("--output-images is required unless --skip-clahe is specified.")
        output_dir.mkdir(parents=True, exist_ok=True)

    dims: Dict[str, Tuple[int, int]] = {}
    for img_path in img_paths:
        img_id = img_path.stem
        with Image.open(img_path) as im:
            w, h = im.size
            dims[img_id] = (int(w), int(h))
            if not skip_clahe and output_dir is not None:
                gray = np.array(im.convert("L"))
                enhanced_rgb = apply_clahe_grayscale(
                    gray,
                    clip_limit=clip_limit,
                    tile_grid_size=tile_grid_size,
                )
                Image.fromarray(enhanced_rgb).save(output_dir / f"{img_id}.png")

    return dims


def build_enriched_csv(
    raw_csv_path: Path,
    dims_by_id: Dict[str, Tuple[int, int]],
    output_csv_path: Path,
) -> pd.DataFrame:
    """Attach extracted `(width, height)` columns to the raw PhysioNet VinDr-CXR annotation CSV."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw annotation CSV not found: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    required_raw = {"image_id", "class_name", "class_id", "x_min", "y_min", "x_max", "y_max"}
    missing_cols = required_raw - set(df.columns)
    if missing_cols:
        raise ValueError(f"Raw CSV {raw_csv_path} is missing required columns: {sorted(missing_cols)}")

    df["image_id"] = df["image_id"].astype(str).str.strip()
    csv_ids = set(df["image_id"].unique())
    missing_imgs = sorted(csv_ids - set(dims_by_id.keys()))
    if missing_imgs:
        raise ValueError(
            f"{len(missing_imgs)} image_id(s) in '{raw_csv_path}' were not found in the image directory "
            f"(e.g., {missing_imgs[:5]})."
        )

    df["width"] = df["image_id"].map(lambda i: dims_by_id[i][0]).astype(int)
    df["height"] = df["image_id"].map(lambda i: dims_by_id[i][1]).astype(int)

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    return df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply CLAHE preprocessing (Section 4.1) and build DS.csv with image width/height."
    )
    parser.add_argument("--input-images", type=Path, required=True, help="Directory of input PNG radiographs.")
    parser.add_argument(
        "--output-images",
        type=Path,
        default=None,
        help="Destination directory for CLAHE-enhanced PNGs (required unless --skip-clahe).",
    )
    parser.add_argument("--skip-clahe", action="store_true", help="Skip CLAHE enhancement and only read image sizes.")
    parser.add_argument("--clip-limit", type=float, default=2.0, help="CLAHE clipLimit parameter (default: 2.0).")
    parser.add_argument(
        "--tile-grid-size",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        default=[8, 8],
        help="CLAHE tileGridSize parameter (default: 8 8).",
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="Optional raw PhysioNet train.csv path to enrich with extracted width/height columns.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/VinDr-CXR/DS.csv"),
        help="Destination path for enriched DS.csv (default: data/VinDr-CXR/DS.csv).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    dims = process_images(
        input_dir=args.input_images,
        output_dir=args.output_images,
        skip_clahe=args.skip_clahe,
        clip_limit=args.clip_limit,
        tile_grid_size=(args.tile_grid_size[0], args.tile_grid_size[1]),
    )

    if args.skip_clahe:
        print(f"Scanned dimensions for {len(dims)} radiographs in '{args.input_images}'.")
    else:
        print(
            f"Applied CLAHE (clipLimit={args.clip_limit}, tileGridSize={tuple(args.tile_grid_size)}) "
            f"to {len(dims)} radiographs -> '{args.output_images}'."
        )

    if args.raw_csv is not None:
        df = build_enriched_csv(args.raw_csv, dims, args.output_csv)
        print(f"Wrote enriched annotation table ({len(df)} rows, {df['image_id'].nunique()} images) to '{args.output_csv}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
