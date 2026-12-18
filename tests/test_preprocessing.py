"""Unit tests for preprocessing leakage prevention, deduplication, and catalog coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.preprocessing import deduplicate_preserving_splits


def test_split_preserving_dedup_prevents_leakage() -> None:
    df = pd.DataFrame(
        [
            {"crop_id": "a1", "image_id": "img1", "split": "train", "category_name": "stop", "sha256": "h1", "dhash": "d1"},
            {"crop_id": "a2", "image_id": "img2", "split": "test", "category_name": "stop", "sha256": "h1", "dhash": "d1"},
            {"crop_id": "b1", "image_id": "img3", "split": "val", "category_name": "yield", "sha256": "h2", "dhash": "d2"},
            {"crop_id": "b2", "image_id": "img3", "split": "train", "category_name": "stop", "sha256": "h3", "dhash": "d3"},
        ]
    )
    cleaned, exact_dups, near_dups, cross_split = deduplicate_preserving_splits(df)

    # Test copy of h1 must survive; train duplicate h1 must be dropped; train img3 cross-split overlap must be dropped
    assert exact_dups == 1
    assert cross_split == 1
    assert set(cleaned["crop_id"]) == {"a2", "b1"}
    train_imgs = set(cleaned[cleaned["split"] == "train"]["image_id"])
    val_imgs = set(cleaned[cleaned["split"] == "val"]["image_id"])
    test_imgs = set(cleaned[cleaned["split"] == "test"]["image_id"])
    assert train_imgs.isdisjoint(val_imgs)
    assert train_imgs.isdisjoint(test_imgs)
    assert val_imgs.isdisjoint(test_imgs)


def test_bilingual_catalog_completeness() -> None:
    catalog_path = Path("backend/sign_catalog.json")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert len(catalog) >= 70
    for key, entry in catalog.items():
        assert entry.get("name_fr"), f"Missing name_fr for {key}"
        assert entry.get("name_ar"), f"Missing name_ar for {key}"
        assert entry.get("category_fr"), f"Missing category_fr for {key}"
        assert entry.get("category_ar"), f"Missing category_ar for {key}"
        assert entry.get("explanation_fr"), f"Missing explanation_fr for {key}"
        assert entry.get("explanation_ar"), f"Missing explanation_ar for {key}"
