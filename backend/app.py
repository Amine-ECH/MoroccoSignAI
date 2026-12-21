"""FastAPI backend serving MoroccoSignCNN predictions and bilingual AR/FR explanations."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.predict import DEFAULT_ACTIVE_MODEL, DEFAULT_CATALOG, DEFAULT_CHECKPOINT, SignPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

state: dict[str, Any] = {"predictor": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the active trained model artifact on startup."""
    if DEFAULT_ACTIVE_MODEL.exists() or DEFAULT_CHECKPOINT.exists():
        state["predictor"] = SignPredictor(catalog_path=DEFAULT_CATALOG)
    yield
    state["predictor"] = None


app = FastAPI(
    title="MoroccoSign AI API",
    description="Intelligent Moroccan Traffic Sign Recognition and Bilingual (Arabic/French) Interpretation API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictor() -> SignPredictor:
    predictor = state.get("predictor")
    if predictor is None:
        if not DEFAULT_ACTIVE_MODEL.exists() and not DEFAULT_CHECKPOINT.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model checkpoint not found. Train the model first.",
            )
        predictor = SignPredictor(catalog_path=DEFAULT_CATALOG)
        state["predictor"] = predictor
    return predictor


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return service and model readiness status."""
    predictor = state.get("predictor")
    if predictor is None and (DEFAULT_ACTIVE_MODEL.exists() or DEFAULT_CHECKPOINT.exists()):
        predictor = get_predictor()
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "active_model_id": predictor.model_id if predictor else None,
        "active_model_name": predictor.model_name if predictor else None,
        "num_classes": predictor.num_classes if predictor else 0,
        "img_size": predictor.img_size if predictor else 0,
        "device": str(predictor.device) if predictor else "unloaded",
        "confidence_threshold": predictor.confidence_threshold if predictor else None,
        "entropy_threshold": predictor.entropy_threshold if predictor else None,
    }


@app.get("/api/classes")
def list_classes() -> dict[str, Any]:
    """Return all supported Moroccan traffic sign classes with Arabic & French details."""
    class_map_path = MODELS_DIR / "class_mapping.json"
    catalog = json.loads(DEFAULT_CATALOG.read_text(encoding="utf-8"))

    if class_map_path.exists():
        class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
        entries = []
        for item in class_map["classes"]:
            key = item["class_name"]
            meta = catalog.get(key, {})
            entries.append(
                {
                    "label_id": item["label_id"],
                    "class_key": key,
                    "total_samples": item.get("total", 0),
                    "name_fr": meta.get("name_fr", key),
                    "name_ar": meta.get("name_ar", key),
                    "category_fr": meta.get("category_fr", ""),
                    "category_ar": meta.get("category_ar", ""),
                    "explanation_fr": meta.get("explanation_fr", ""),
                    "explanation_ar": meta.get("explanation_ar", ""),
                }
            )
        return {"num_classes": len(entries), "classes": entries}

    return {"num_classes": len(catalog), "classes": [{"class_key": k, **v} for k, v in catalog.items()]}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    """Analyze an uploaded traffic sign image and return bilingual recognition results."""
    predictor = get_predictor()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 15 MB limit.")

    try:
        with Image.open(io.BytesIO(content)) as im:
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    result = predictor.predict_image(rgb, top_k=3)
    result["filename"] = file.filename
    result["image_dimensions"] = {"width": rgb.width, "height": rgb.height}
    return result


@app.get("/api/test-samples")
def list_test_samples(limit: int = 12) -> dict[str, Any]:
    """List representative held-out test images for live real-model verification."""
    meta_csv = DATA_PROCESSED / "metadata.csv"
    if not meta_csv.exists():
        return {"samples": []}

    import pandas as pd

    df = pd.read_csv(meta_csv)
    test_df = df[df["split"] == "test"]
    # Pick 1 sample per class up to `limit`
    picked = test_df.groupby("category_name", sort=True).first().reset_index().head(limit)
    samples = [
        {
            "crop_id": str(row["crop_id"]),
            "true_class": str(row["category_name"]),
            "image_url": f"/api/test-sample-image/{row['category_name']}/{row['crop_id']}.png",
        }
        for _, row in picked.iterrows()
    ]
    return {"samples": samples}


@app.get("/api/test-sample-image/{class_name}/{filename}")
def get_test_sample_image(class_name: str, filename: str):
    """Serve a held-out test crop image safely (no path traversal)."""
    if ".." in class_name or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid path.")
    target = (DATA_PROCESSED / "test" / class_name / filename).resolve()
    test_root = (DATA_PROCESSED / "test").resolve()
    if not str(target).startswith(str(test_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(target, media_type="image/png")


@app.get("/api/processed-image/{split}/{class_name}/{filename}")
def get_processed_image(split: str, class_name: str, filename: str):
    """Serve a standardized dataset crop image safely for dataset table inspection."""
    if split not in {"train", "val", "test"}:
        raise HTTPException(status_code=400, detail="Invalid split.")
    for part in (class_name, filename):
        if ".." in part or "/" in part or "\\" in part:
            raise HTTPException(status_code=400, detail="Invalid path.")
    target = (DATA_PROCESSED / split / class_name / filename).resolve()
    split_root = (DATA_PROCESSED / split).resolve()
    if not str(target).startswith(str(split_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Processed image not found.")
    return FileResponse(target, media_type="image/png")


@app.get("/api/figures/{filename}")
def get_report_figure(filename: str):
    """Serve evaluation and EDA diagram PNGs from reports/figures/."""
    if ".." in filename or "/" in filename or "\\" in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure filename.")
    figures_root = (PROJECT_ROOT / "reports" / "figures").resolve()
    target = (figures_root / filename).resolve()
    if not str(target).startswith(str(figures_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(target, media_type="image/png")


@app.get("/api/model-stats")
def get_model_stats() -> dict[str, Any]:
    """Return real dataset split counts, training history, evaluation metrics, and diagram URLs."""
    prep_path = DATA_PROCESSED / "preprocessing_stats.json"
    active_path = MODELS_DIR / "active_model.json"
    active_cfg = json.loads(active_path.read_text(encoding="utf-8")) if active_path.exists() else {}

    hist_path = MODELS_DIR / "training_history.json"
    if active_cfg.get("model_id") == "mobilenetv3" and (MODELS_DIR / "mobilenetv3_history.json").exists():
        hist_path = MODELS_DIR / "mobilenetv3_history.json"

    eval_path = PROJECT_ROOT / "reports" / "evaluation_summary.json"
    comp_path = PROJECT_ROOT / "reports" / "model_comparison.json"
    figures_dir = PROJECT_ROOT / "reports" / "figures"

    prep = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}
    hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}
    ev = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}

    figure_specs = [
        ("11_model_comparison_metrics.png", "Comparaison multi-modèles : Précision, Macro-F1 & Dashcam"),
        ("12_model_comparison_tradeoff.png", "Compromis latence CPU & rejet OOD entre les 3 modèles"),
        ("06_training_curves.png", "Courbes d'apprentissage (Loss, Accuracy, Macro-F1)"),
        ("03_filtered_split_distribution.png", "Répartition finale par classe (Train / Val / Test)"),
        ("07_confusion_matrix.png", "Matrice de confusion normalisée (Test)"),
        ("08_per_class_f1.png", "Score F1 par classe sur le jeu de test"),
        ("09_error_analysis.png", "Analyse des erreurs sur le jeu de test"),
        ("10_uncertainty_calibration.png", "Calibration de l'incertitude & rejet OOD"),
    ]
    figures = [
        {"filename": fname, "title": title, "url": f"/api/figures/{fname}"}
        for fname, title in figure_specs
        if (figures_dir / fname).exists()
    ]

    return {
        "dataset": {
            "total_raw_boxes": prep.get("total_raw_boxes", 0),
            "final_clean_samples": prep.get("final_clean_samples", 0),
            "num_classes": prep.get("num_classes", 0),
            "excluded_classes_count": prep.get("excluded_classes_count", 0),
            "unique_source_images": prep.get("unique_source_images", 0),
            "split_counts": prep.get("split_counts", {"train": 0, "val": 0, "test": 0}),
            "blurry_removed": prep.get("blurry_or_low_detail_removed", 0),
            "duplicates_removed": prep.get("exact_sha256_duplicates_removed", 0)
            + prep.get("near_dhash_duplicates_removed", 0),
        },
        "training": {
            "model_name": hist.get("model_name", active_cfg.get("display_name", "MoroccoSignCNN (from scratch)")),
            "device": hist.get("device", "cpu"),
            "img_size": hist.get("img_size", 64),
            "total_parameters": hist.get("param_counts", {}).get("total", 0),
            "best_epoch": hist.get("best_epoch", 0),
            "best_val_acc": hist.get("best_val_acc", 0),
            "best_val_macro_f1": hist.get("best_val_macro_f1", 0),
            "epochs": hist.get("epochs", []),
        },
        "evaluation": ev,
        "active_model": active_cfg,
        "comparison": comp,
        "figures": figures,
    }


@app.get("/api/dataset-preview")
def get_dataset_preview(limit: int = 10) -> dict[str, Any]:
    """Return the first N rows of the cleaned processed dataset metadata."""
    meta_csv = DATA_PROCESSED / "metadata.csv"
    if not meta_csv.exists():
        return {"total_rows": 0, "rows": []}

    import pandas as pd

    safe_limit = max(1, min(limit, 50))
    df = pd.read_csv(meta_csv)
    head_df = df.head(safe_limit)
    rows = []
    for idx, row in head_df.iterrows():
        split = str(row["split"])
        cname = str(row["category_name"])
        cid = str(row["crop_id"])
        rows.append(
            {
                "row_index": int(idx) + 1,
                "crop_id": cid,
                "split": split,
                "category_name": cname,
                "label_id": int(row["label_id"]),
                "image_id": str(row["image_id"]),
                "bbox_w": round(float(row["bbox_w"]), 1),
                "bbox_h": round(float(row["bbox_h"]), 1),
                "laplacian_var": round(float(row["laplacian_var"]), 1)
                if "laplacian_var" in row and pd.notna(row["laplacian_var"])
                else None,
                "image_url": f"/api/processed-image/{split}/{cname}/{cid}.png",
            }
        )
    return {"total_rows": int(len(df)), "columns": list(df.columns), "rows": rows}


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
