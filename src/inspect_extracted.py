"""Inspect extracted interim traffic-sign crops, verify integrity, and generate visual gallery & chart."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CROPS_ROOT = PROJECT_ROOT / "data" / "interim" / "hf_crops"
META_CSV = PROJECT_ROOT / "data" / "interim" / "hf_crops_metadata.csv"
SHARDS_JSON = PROJECT_ROOT / "data" / "interim" / "extracted_shards.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def inspect_extracted_images(seed: int = 42) -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not CROPS_ROOT.exists():
        raise FileNotFoundError(f"Extracted crops folder not found: {CROPS_ROOT}")

    split_counts: dict[str, int] = {}
    class_split_counts: dict[str, Counter] = {}
    readable_files: list[tuple[Path, str, str]] = []
    corrupted_files: list[str] = []

    for split in ("train", "val", "test"):
        split_dir = CROPS_ROOT / split
        if not split_dir.exists():
            split_counts[split] = 0
            continue
        files = sorted(split_dir.rglob("*.png"))
        split_counts[split] = len(files)
        cls_counter: Counter = Counter()
        for p in files:
            cls_name = p.parent.name
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im2:
                    im2.load()
                cls_counter[cls_name] += 1
                readable_files.append((p, split, cls_name))
            except Exception:
                corrupted_files.append(str(p))
        class_split_counts[split] = cls_counter

    # Build 50-sample visual gallery
    rng = random.Random(seed)
    sample_n = min(50, len(readable_files))
    sampled = rng.sample(readable_files, sample_n)

    cols = 10
    rows = (sample_n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(22, rows * 2.4))
    axes_flat = np.asarray(axes).ravel()

    for idx, (img_path, split, cls_name) in enumerate(sampled):
        with Image.open(img_path) as im:
            axes_flat[idx].imshow(im.convert("RGB"))
        axes_flat[idx].set_title(f"{cls_name}\n[{split}]", fontsize=8, pad=3)
        axes_flat[idx].axis("off")

    for j in range(sample_n, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        f"MoroccoSign AI — 50 Random Extracted Traffic-Sign Crops (Total Readable: {len(readable_files):,})",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    gallery_path = REPORTS_DIR / "dataset_samples.png"
    plt.savefig(gallery_path, dpi=180)
    plt.close(fig)

    # Build class distribution chart (all extracted classes across train/val/test)
    df_counts = pd.DataFrame(
        {
            split: pd.Series(class_split_counts.get(split, {}))
            for split in ("train", "val", "test")
        }
    ).fillna(0).astype(int)
    df_counts["total"] = df_counts.sum(axis=1)
    df_counts = df_counts.sort_values("total", ascending=True)

    fig_h = max(8, 0.26 * len(df_counts))
    fig2, ax = plt.subplots(figsize=(12, fig_h))
    df_counts[["train", "val", "test"]].plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=["#006233", "#E9C46A", "#C1272D"],
    )
    ax.set_title(
        f"Extracted Traffic-Sign Class Distribution ({len(df_counts)} classes, {len(readable_files):,} crops)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Number of Extracted Sign Crops")
    ax.set_ylabel("Sign Class")
    for idx, (_, r) in enumerate(df_counts.iterrows()):
        ax.text(r["total"] + 5, idx, str(r["total"]), va="center", fontsize=7.5)
    plt.tight_layout()
    dist_path = REPORTS_DIR / "dataset_class_distribution.png"
    plt.savefig(dist_path, dpi=180)
    plt.savefig(FIGURES_DIR / "00_extracted_class_distribution.png", dpi=180)
    plt.close(fig2)

    extracted_shards = []
    if SHARDS_JSON.exists():
        extracted_shards = json.loads(SHARDS_JSON.read_text(encoding="utf-8"))

    summary = {
        "crops_folder": str(CROPS_ROOT),
        "extracted_shards_count": len(extracted_shards),
        "extracted_shards": extracted_shards,
        "split_counts_on_disk": split_counts,
        "total_images_on_disk": int(sum(split_counts.values())),
        "readable_images": len(readable_files),
        "corrupted_images": len(corrupted_files),
        "unique_classes_extracted": int(len(df_counts)),
        "top_10_classes": df_counts.sort_values("total", ascending=False).head(10).to_dict(orient="index"),
        "gallery_path": str(gallery_path),
        "distribution_chart_path": str(dist_path),
    }
    (REPORTS_DIR / "dataset_inspection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    inspect_extracted_images()
