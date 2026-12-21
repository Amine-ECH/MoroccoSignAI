"""Integration tests for the MoroccoSign AI FastAPI backend."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app
from src.predict import DEFAULT_CHECKPOINT

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    if DEFAULT_CHECKPOINT.exists():
        assert data["model_loaded"] is True
        assert data["num_classes"] >= 10
        assert "active_model_name" in data and data["active_model_name"]


def test_classes_endpoint() -> None:
    resp = client.get("/api/classes")
    assert resp.status_code == 200
    data = resp.json()
    assert data["num_classes"] >= 10
    first = data["classes"][0]
    assert "name_fr" in first and "name_ar" in first
    assert "explanation_fr" in first and "explanation_ar" in first


def test_predict_rejects_empty_and_invalid_files() -> None:
    if not DEFAULT_CHECKPOINT.exists():
        return
    empty_resp = client.post(
        "/api/predict", files={"file": ("empty.png", b"", "image/png")}
    )
    assert empty_resp.status_code == 400

    bad_resp = client.post(
        "/api/predict", files={"file": ("bad.txt", b"not-an-image", "text/plain")}
    )
    assert bad_resp.status_code == 400


def test_predict_flags_blank_image_as_uncertain() -> None:
    if not DEFAULT_CHECKPOINT.exists():
        return
    blank = Image.new("RGB", (96, 96), color=(128, 128, 128))
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/predict", files={"file": ("blank.png", buf.read(), "image/png")}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_uncertain"] is True
    assert data["status"] == "uncertain"
    assert "name_ar" in data and "name_fr" in data


def test_predict_real_heldout_stop_sign() -> None:
    from pathlib import Path

    if not DEFAULT_CHECKPOINT.exists():
        return
    stop_dir = Path("data/processed/test/stop")
    if not stop_dir.exists():
        return
    sample = next(stop_dir.glob("*.png"), None)
    if sample is None:
        return

    with open(sample, "rb") as fh:
        resp = client.post(
            "/api/predict", files={"file": (sample.name, fh.read(), "image/png")}
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_class"] == "stop"
    assert data["is_uncertain"] is False
    assert data["confidence"] >= 0.80
    assert "قف" in data["name_ar"]
    assert "STOP" in data["name_fr"]
    assert len(data["top_predictions"]) == 3


def test_test_samples_endpoint() -> None:
    resp = client.get("/api/test-samples?limit=4")
    assert resp.status_code == 200
    data = resp.json()
    assert "samples" in data
    if data["samples"]:
        first = data["samples"][0]
        img_resp = client.get(first["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")


def test_model_stats_and_dataset_preview_endpoints() -> None:
    stats_resp = client.get("/api/model-stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["dataset"]["split_counts"]["train"] > 0
    assert stats["dataset"]["split_counts"]["val"] > 0
    assert stats["dataset"]["split_counts"]["test"] > 0
    assert len(stats["figures"]) >= 1
    if stats.get("comparison", {}).get("models"):
        assert len(stats["comparison"]["models"]) == 3
        assert any(m["is_best"] for m in stats["comparison"]["models"])

    fig_url = stats["figures"][0]["url"]
    fig_resp = client.get(fig_url)
    assert fig_resp.status_code == 200
    assert fig_resp.headers["content-type"].startswith("image/png")

    prev_resp = client.get("/api/dataset-preview?limit=10")
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert len(prev["rows"]) == 10
    first_img = client.get(prev["rows"][0]["image_url"])
    assert first_img.status_code == 200
