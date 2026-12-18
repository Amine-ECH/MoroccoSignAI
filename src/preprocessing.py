"""Data cleaning, blur/corruption filtering, deduplication, split-preserving standardization, and EDA visualization.

Preserves the original train / validation / test split boundaries while enforcing
zero cross-split leakage (disjoint image_id, SHA-256, and perceptual dHash).
Documents every excluded class and reason in reports/excluded_classes_report.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tqdm import tqdm

from src.dataset import DEFAULT_IMG_SIZE, build_transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EXCLUDED_CLASSES = {
    "Guide_Sign": "Heterogeneous directional highway boards containing variable Arabic/French text rather than a single symbolic sign.",
    "other-sign": "Catch-all miscellaneous label unsuitable for a specific Moroccan sign rule explanation.",
}

SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def inspect_crop_quality(img_path: Path, eval_size: int = 96) -> tuple[str, str, float, float] | None:
    """Verify image integrity and compute (sha256, dhash, laplacian_var, mean_luma).

    Returns None if image is corrupted or unreadable.
    """
    try:
        raw_bytes = img_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im2:
            rgb = im2.convert("RGB")
            gray_small = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr_d = np.asarray(gray_small, dtype=np.int16)
            bits = (arr_d[:, 1:] > arr_d[:, :-1]).ravel()
            dhash_int = 0
            for b in bits:
                dhash_int = (dhash_int << 1) | int(bool(b))
            dhash_hex = f"{dhash_int:016x}"

            # Compute focus/blur metric (Laplacian variance) on standardized size
            gray_std = np.asarray(
                rgb.convert("L").resize((eval_size, eval_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            lap_var = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())
            luma_std = float(gray_std.std())
        return sha256, dhash_hex, lap_var, luma_std
    except Exception:
        return None


def deduplicate_preserving_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int]:
    """Remove SHA-256 exact duplicates, dHash near-duplicates, and any cross-split image_id overlap.

    Prioritizes keeping test > val > train so held-out test integrity is never compromised.
    """
    df = df.copy()
    df["_prio"] = df["split"].map(SPLIT_PRIORITY).fillna(9).astype(int)
    df = df.sort_values(["_prio", "crop_id"]).reset_index(drop=True)

    # 1. Exact SHA-256 duplicates across all splits
    n0 = len(df)
    df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
    exact_dups = n0 - len(df)

    # 2. Perceptual dHash duplicates within same class (across or within splits)
    n1 = len(df)
    df = df.drop_duplicates(subset=["category_name", "dhash"], keep="first").reset_index(drop=True)
    near_dups = n1 - len(df)

    # 3. Verify image_id does not appear in more than one split
    img_split_map: dict[str, str] = {}
    keep_mask = []
    cross_split_dropped = 0
    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        sp = str(row["split"])
        if img_id not in img_split_map:
            img_split_map[img_id] = sp
            keep_mask.append(True)
        elif img_split_map[img_id] == sp:
            keep_mask.append(True)
        else:
            keep_mask.append(False)
            cross_split_dropped += 1

    df = df[keep_mask].drop(columns=["_prio"]).reset_index(drop=True)
    return df, exact_dups, near_dups, cross_split_dropped


def compute_train_channel_stats(df: pd.DataFrame, processed_root: Path) -> tuple[list[float], list[float]]:
    """Compute per-channel RGB mean and std strictly on the training split."""
    train_df = df[df["split"] == "train"]
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for rel in tqdm(train_df["processed_relpath"], desc="Computing train mean/std", unit="img"):
        with Image.open(processed_root / rel) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        channel_sum += arr.sum(axis=(0, 1))
        channel_sq_sum += (arr ** 2).sum(axis=(0, 1))
        pixel_count += arr.shape[0] * arr.shape[1]

    mean = channel_sum / pixel_count
    std = np.sqrt(np.maximum(channel_sq_sum / pixel_count - mean ** 2, 1e-8))
    return [round(float(x), 6) for x in mean], [round(float(x), 6) for x in std]


def plot_raw_vs_filtered(raw_df: pd.DataFrame, filtered_df: pd.DataFrame, out_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, max(7, 0.25 * len(filtered_df["category_name"].unique()))))

    raw_counts = raw_df["category_name"].value_counts().head(35)
    sns.barplot(x=raw_counts.values, y=raw_counts.index, ax=axes[0], color="#2a6f97")
    axes[0].set_title(f"Top 35 Raw Sign Classes ({len(raw_df):,} Boxes)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Bounding Box Count")
    axes[0].set_ylabel("Class Name")

    filt_counts = filtered_df["category_name"].value_counts()
    sns.barplot(x=filt_counts.values, y=filt_counts.index, ax=axes[1], color="#006233")
    axes[1].set_title(
        f"Final Selected Classes ({len(filt_counts)} classes, {len(filtered_df):,} clean crops)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Clean Crop Count")
    axes[1].set_ylabel("")
    for idx, val in enumerate(filt_counts.values):
        axes[1].text(val + 5, idx, f"{val:,}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "01_raw_class_distribution.png", dpi=180)
    plt.close(fig)


def plot_quality_and_resolution(raw_df: pd.DataFrame, attr_counts: dict[str, int], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    min_side = np.minimum(raw_df["bbox_w"], raw_df["bbox_h"]).clip(upper=300)
    axes[0].hist(min_side, bins=40, color="#c1272d", edgecolor="white", alpha=0.9)
    axes[0].axvline(32, color="#111111", linestyle="--", linewidth=1.8, label="Min side threshold = 32 px")
    axes[0].set_title("Distribution of Raw Bounding-Box Minimum Side", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Minimum(width, height) [pixels, clipped at 300]")
    axes[0].set_ylabel("Box Count")
    axes[0].legend()

    sns.barplot(x=list(attr_counts.values()), y=list(attr_counts.keys()), ax=axes[1], color="#3d5a80")
    axes[1].set_title("Dataset Cleaning & Filtering Attrition", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Remaining Samples")
    for idx, val in enumerate(attr_counts.values()):
        axes[1].text(val + max(attr_counts.values()) * 0.015, idx, f"{val:,}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "02_bbox_resolution_distribution.png", dpi=180)
    plt.close(fig)


def plot_final_split_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    pivot = (
        df.groupby(["category_name", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_values(by="total", ascending=True)

    fig, ax = plt.subplots(figsize=(12, max(6.5, 0.30 * len(pivot))))
    pivot[["train", "val", "test"]].plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=["#006233", "#e9c46a", "#c1272d"],
    )
    ax.set_title(
        f"Final Cleaned Class Distribution ({len(pivot)} Classes, {len(df):,} Samples — Original Splits Preserved)",
        fontweight="bold",
    )
    ax.set_xlabel("Clean Crop Count")
    ax.set_ylabel("Moroccan Traffic Sign Class")
    for idx, (_, r) in enumerate(pivot.iterrows()):
        ax.text(r["total"] + 5, idx, f"{int(r['total'])} ({int(r['train'])}/{int(r['val'])}/{int(r['test'])})", va="center", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "03_filtered_split_distribution.png", dpi=180)
    plt.savefig(REPORTS_DIR / "final_class_distribution.png", dpi=180)
    plt.close(fig)


def plot_representative_samples(df: pd.DataFrame, processed_root: Path, out_dir: Path) -> None:
    classes = sorted(df["category_name"].unique())
    n = len(classes)
    cols = 6
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    axes_flat = np.asarray(axes).ravel()

    for idx, cls_name in enumerate(classes):
        sample_row = df[(df["category_name"] == cls_name) & (df["split"] == "train")].iloc[0]
        with Image.open(processed_root / sample_row["processed_relpath"]) as im:
            axes_flat[idx].imshow(im)
        axes_flat[idx].set_title(cls_name.replace("-", "\n"), fontsize=8)
        axes_flat[idx].axis("off")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Representative Cleaned Moroccan Traffic Sign Classes (96x96 RGB)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "04_representative_samples_grid.png", dpi=180)
    plt.close(fig)


def plot_cleaned_preview(df: pd.DataFrame, processed_root: Path, out_path: Path, seed: int = 42) -> None:
    """Save a 50-sample random visual contact sheet of the cleaned standardized dataset."""
    rng = random.Random(seed)
    indices = rng.sample(range(len(df)), min(50, len(df)))
    cols = 10
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(22, rows * 2.4))
    axes_flat = np.asarray(axes).ravel()

    for i, row_idx in enumerate(indices):
        row = df.iloc[row_idx]
        with Image.open(processed_root / row["processed_relpath"]) as im:
            axes_flat[i].imshow(im)
        axes_flat[i].set_title(f"{row['category_name']}\n[{row['split']}]", fontsize=8, pad=3)
        axes_flat[i].axis("off")

    for j in range(len(indices), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        f"MoroccoSign AI — Cleaned & Standardized Dataset Preview (50 Random of {len(df):,} Clean Crops)",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_augmentation_preview(
    df: pd.DataFrame, processed_root: Path, mean: list[float], std: list[float], img_size: int, out_dir: Path
) -> None:
    aug = build_transforms(img_size=img_size, mean=tuple(mean), std=tuple(std), train=True)
    mean_arr = np.array(mean).reshape(1, 1, 3)
    std_arr = np.array(std).reshape(1, 1, 3)

    preferred = ["stop", "yield", "maximum-speed-limit-40", "pedestrians-crossing"]
    chosen = [c for c in preferred if c in set(df["category_name"])]
    if len(chosen) < 4:
        chosen = sorted(df["category_name"].unique())[:4]

    fig, axes = plt.subplots(len(chosen), 5, figsize=(11, 2.3 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, cls_name in enumerate(chosen):
        row = df[(df["category_name"] == cls_name) & (df["split"] == "train")].iloc[0]
        with Image.open(processed_root / row["processed_relpath"]) as im:
            orig = im.convert("RGB")
        axes[r, 0].imshow(orig)
        axes[r, 0].set_title(f"{cls_name}\n(original)", fontsize=8)
        axes[r, 0].axis("off")
        for c in range(1, 5):
            t = aug(orig).permute(1, 2, 0).numpy()
            vis = np.clip(t * std_arr + mean_arr, 0.0, 1.0)
            axes[r, c].imshow(vis)
            axes[r, c].set_title(f"aug #{c}", fontsize=8)
            axes[r, c].axis("off")

    fig.suptitle("Training-Only Domain-Safe Data Augmentation (No Horizontal Flip)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "05_augmentation_preview.png", dpi=180)
    plt.close(fig)


def write_excluded_classes_report(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    kept_classes: list[str],
    min_total: int,
    min_train: int,
    min_val: int,
    min_test: int,
) -> list[dict]:
    """Document every excluded class with raw counts, clean split counts, and exact reason."""
    kept_set = set(kept_classes)
    all_classes = sorted(raw_df["category_name"].unique())
    excluded_records = []

    for cls_name in all_classes:
        if cls_name in kept_set:
            continue
        raw_n = int((raw_df["category_name"] == cls_name).sum())
        sub = clean_df[clean_df["category_name"] == cls_name]
        clean_n = int(len(sub))
        tr_n = int((sub["split"] == "train").sum())
        va_n = int((sub["split"] == "val").sum())
        te_n = int((sub["split"] == "test").sum())

        if cls_name in EXCLUDED_CLASSES:
            reason = EXCLUDED_CLASSES[cls_name]
        elif clean_n < min_total:
            reason = f"Too few clean samples ({clean_n} < {min_total} minimum threshold)."
        elif tr_n < min_train:
            reason = f"Insufficient training samples ({tr_n} < {min_train})."
        elif va_n < min_val or te_n < min_test:
            reason = f"Insufficient validation/test split support (val={va_n}, test={te_n}; required >= {min_val}/{min_test})."
        else:
            reason = "Excluded during filtering."

        excluded_records.append(
            {
                "class_name": cls_name,
                "raw_boxes": raw_n,
                "clean_total": clean_n,
                "clean_train": tr_n,
                "clean_val": va_n,
                "clean_test": te_n,
                "reason": reason,
            }
        )

    excl_df = pd.DataFrame(excluded_records)
    excl_df.to_csv(REPORTS_DIR / "excluded_classes.csv", index=False)

    lines = [
        "# Excluded Traffic-Sign Classes Report",
        "",
        f"- **Total Raw Classes:** {len(all_classes)}",
        f"- **Retained Classes for Main CNN:** {len(kept_classes)}",
        f"- **Excluded Classes:** {len(excluded_records)}",
        f"- **Selection Criteria:** Not in heterogeneous/catch-all list (`Guide_Sign`, `other-sign`), clean total >= {min_total}, train >= {min_train}, val >= {min_val}, test >= {min_test}.",
        "",
        "| Class Name | Raw Boxes | Clean Total | Train | Val | Test | Exclusion Reason |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in excluded_records:
        lines.append(
            f"| `{r['class_name']}` | {r['raw_boxes']} | {r['clean_total']} | {r['clean_train']} | {r['clean_val']} | {r['clean_test']} | {r['reason']} |"
        )
    (REPORTS_DIR / "excluded_classes_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return excluded_records


def run_preprocessing(
    min_box_side: int = 32,
    max_aspect_ratio: float = 3.0,
    min_blur_var: float = 20.0,
    min_luma_std: float = 8.0,
    min_class_samples: int = 75,
    min_train_samples: int = 40,
    min_val_samples: int = 4,
    min_test_samples: int = 4,
    img_size: int = DEFAULT_IMG_SIZE,
    random_state: int = 42,
) -> dict:
    """Execute complete cleaning, blur/corruption removal, deduplication, and split-preserving pipeline."""
    meta_path = DATA_INTERIM / "hf_crops_metadata.csv"
    crops_root = DATA_INTERIM / "hf_crops"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing interim metadata at {meta_path}.")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(meta_path)
    total_raw = len(raw_df)

    # 1. Exclude Guide_Sign / other-sign
    df1 = raw_df[~raw_df["category_name"].isin(EXCLUDED_CLASSES)].copy()
    after_excl_guide = len(df1)

    # 2. Annotation quality flags
    df2 = df1[
        (~df1["is_occluded"])
        & (~df1["is_out_of_frame"])
        & (~df1["is_ambiguous"])
        & (~df1["is_dummy"])
    ].copy()
    after_flags = len(df2)

    # 3. Minimum size & aspect ratio filter (drops tiny and severely foreshortened slivers)
    min_side = np.minimum(df2["bbox_w"], df2["bbox_h"])
    aspect = np.maximum(
        df2["bbox_w"] / np.maximum(df2["bbox_h"], 1.0),
        df2["bbox_h"] / np.maximum(df2["bbox_w"], 1.0),
    )
    df3 = df2[(min_side >= min_box_side) & (aspect <= max_aspect_ratio)].copy().reset_index(drop=True)
    after_geom = len(df3)

    # 4. Integrity check + blur/contrast measurement + hashing
    sha_list, dhash_list, lap_vars, luma_stds, valid_idx = [], [], [], [], []
    corrupted_count = 0
    blurry_low_detail_count = 0
    for idx, row in tqdm(df3.iterrows(), total=len(df3), desc="Checking integrity, blur & hashes", unit="img"):
        p = crops_root / row["crop_relpath"]
        res = inspect_crop_quality(p, eval_size=img_size)
        if res is None:
            corrupted_count += 1
            continue
        sha, dh, lv, ls = res
        if lv < min_blur_var or ls < min_luma_std:
            blurry_low_detail_count += 1
            continue
        sha_list.append(sha)
        dhash_list.append(dh)
        lap_vars.append(lv)
        luma_stds.append(ls)
        valid_idx.append(idx)

    clean_df = df3.loc[valid_idx].copy().reset_index(drop=True)
    clean_df["sha256"] = sha_list
    clean_df["dhash"] = dhash_list
    clean_df["laplacian_var"] = lap_vars
    clean_df["luma_std"] = luma_stds
    after_blur = len(clean_df)

    # 5. Deduplicate & enforce disjoint image_id across original splits (test > val > train)
    clean_df, exact_dups_removed, near_dups_removed, cross_split_dropped = deduplicate_preserving_splits(clean_df)
    after_dedup = len(clean_df)

    # 6. Class selection based on clean total AND original split coverage
    kept_classes = []
    for cls_name in sorted(clean_df["category_name"].unique()):
        sub = clean_df[clean_df["category_name"] == cls_name]
        tr_n = int((sub["split"] == "train").sum())
        va_n = int((sub["split"] == "val").sum())
        te_n = int((sub["split"] == "test").sum())
        if len(sub) >= min_class_samples and tr_n >= min_train_samples and va_n >= min_val_samples and te_n >= min_test_samples:
            kept_classes.append(cls_name)

    filtered_df = clean_df[clean_df["category_name"].isin(kept_classes)].copy().reset_index(drop=True)

    # Verify zero image_id overlap across splits
    split_ids = {s: set(filtered_df[filtered_df["split"] == s]["image_id"]) for s in ("train", "val", "test")}
    assert split_ids["train"].isdisjoint(split_ids["val"])
    assert split_ids["train"].isdisjoint(split_ids["test"])
    assert split_ids["val"].isdisjoint(split_ids["test"])

    # Document excluded classes
    excluded_records = write_excluded_classes_report(
        raw_df=raw_df,
        clean_df=clean_df,
        kept_classes=kept_classes,
        min_total=min_class_samples,
        min_train=min_train_samples,
        min_val=min_val_samples,
        min_test=min_test_samples,
    )

    # Assign deterministic sorted label IDs
    class_names = sorted(filtered_df["category_name"].unique())
    name_to_id = {name: i for i, name in enumerate(class_names)}
    filtered_df["label_id"] = filtered_df["category_name"].map(name_to_id)

    # 7. Resize & save standardized 96x96 RGB crops
    processed_relpaths = []
    for _, row in tqdm(filtered_df.iterrows(), total=len(filtered_df), desc=f"Standardizing {img_size}x{img_size}", unit="img"):
        src_path = crops_root / row["crop_relpath"]
        rel_out = f"{row['split']}/{row['category_name']}/{row['crop_id']}.png"
        dst_path = DATA_PROCESSED / rel_out
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_path) as im:
            resized = im.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
            resized.save(dst_path, format="PNG")
        processed_relpaths.append(rel_out)
    filtered_df["processed_relpath"] = processed_relpaths

    # 8. Compute normalization stats strictly on training split
    mean, std = compute_train_channel_stats(filtered_df, DATA_PROCESSED)

    # 9. Save metadata, class mapping, and stats
    filtered_df.to_csv(DATA_PROCESSED / "metadata.csv", index=False)

    split_counts = {s: int((filtered_df["split"] == s).sum()) for s in ("train", "val", "test")}
    per_class_summary = []
    for cid, cname in enumerate(class_names):
        sub = filtered_df[filtered_df["category_name"] == cname]
        per_class_summary.append(
            {
                "label_id": cid,
                "class_name": cname,
                "total": int(len(sub)),
                "train": int((sub["split"] == "train").sum()),
                "val": int((sub["split"] == "val").sum()),
                "test": int((sub["split"] == "test").sum()),
            }
        )

    (MODELS_DIR / "class_mapping.json").write_text(
        json.dumps(
            {
                "num_classes": len(class_names),
                "id_to_label": {str(i): name for i, name in enumerate(class_names)},
                "label_to_id": name_to_id,
                "classes": per_class_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    attr_counts = {
        "1. Raw extracted boxes": total_raw,
        "2. Exclude Guide_Sign & other-sign": after_excl_guide,
        "3. Clean quality flags": after_flags,
        f"4. Min side >= {min_box_side}px & AR <= {max_aspect_ratio}": after_geom,
        f"5. Readable & non-blurry (LapVar >= {min_blur_var})": after_blur,
        "6. Deduplicated & disjoint splits": after_dedup,
        f"7. Retained classes ({len(class_names)})": len(filtered_df),
    }

    stats_payload = {
        "img_size": img_size,
        "channel_mean": mean,
        "channel_std": std,
        "split_strategy": "original_hf_splits_preserved",
        "min_box_side": min_box_side,
        "max_aspect_ratio": max_aspect_ratio,
        "min_blur_var": min_blur_var,
        "min_luma_std": min_luma_std,
        "min_class_samples": min_class_samples,
        "min_train_samples": min_train_samples,
        "min_val_samples": min_val_samples,
        "min_test_samples": min_test_samples,
        "total_raw_boxes": int(total_raw),
        "after_exclude_guide_sign": int(after_excl_guide),
        "after_quality_flags": int(after_flags),
        "after_geometry_filter": int(after_geom),
        "corrupted_removed": int(corrupted_count),
        "blurry_or_low_detail_removed": int(blurry_low_detail_count),
        "exact_sha256_duplicates_removed": int(exact_dups_removed),
        "near_dhash_duplicates_removed": int(near_dups_removed),
        "cross_split_image_overlap_removed": int(cross_split_dropped),
        "final_clean_samples": int(len(filtered_df)),
        "num_classes": len(class_names),
        "excluded_classes_count": len(excluded_records),
        "unique_source_images": int(filtered_df["image_id"].nunique()),
        "split_counts": split_counts,
        "random_state": random_state,
    }
    (DATA_PROCESSED / "preprocessing_stats.json").write_text(
        json.dumps(stats_payload, indent=2), encoding="utf-8"
    )

    # 10. Generate charts & visual previews
    plot_raw_vs_filtered(raw_df, filtered_df, FIGURES_DIR)
    plot_quality_and_resolution(raw_df, attr_counts, FIGURES_DIR)
    plot_final_split_distribution(filtered_df, FIGURES_DIR)
    plot_representative_samples(filtered_df, DATA_PROCESSED, FIGURES_DIR)
    plot_cleaned_preview(filtered_df, DATA_PROCESSED, REPORTS_DIR / "cleaned_dataset_preview.png", seed=random_state)
    plot_augmentation_preview(filtered_df, DATA_PROCESSED, mean, std, img_size, FIGURES_DIR)

    print("\n=== PREPROCESSING SUMMARY ===")
    print(json.dumps(stats_payload, indent=2))
    return stats_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and visualize MoroccoSign AI dataset.")
    parser.add_argument("--min-box-side", type=int, default=32)
    parser.add_argument("--max-aspect-ratio", type=float, default=3.0)
    parser.add_argument("--min-blur-var", type=float, default=20.0)
    parser.add_argument("--min-luma-std", type=float, default=8.0)
    parser.add_argument("--min-class-samples", type=int, default=75)
    parser.add_argument("--min-train-samples", type=int, default=40)
    parser.add_argument("--min-val-samples", type=int, default=4)
    parser.add_argument("--min-test-samples", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_preprocessing(
        min_box_side=args.min_box_side,
        max_aspect_ratio=args.max_aspect_ratio,
        min_blur_var=args.min_blur_var,
        min_luma_std=args.min_luma_std,
        min_class_samples=args.min_class_samples,
        min_train_samples=args.min_train_samples,
        min_val_samples=args.min_val_samples,
        min_test_samples=args.min_test_samples,
        img_size=args.img_size,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
