"""Train HOG + Spatial HSV Color + PCA + Calibrated RBF SVM baseline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from src.hog_features import extract_hog_hsv_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def load_split_features(df: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load images for a split and compute HOG + HSV feature matrix."""
    sub = df[df["split"] == split].reset_index(drop=True)
    feats = []
    for rel in tqdm(sub["processed_relpath"], desc=f"Extracting HOG+HSV ({split})", unit="img"):
        with Image.open(DATA_PROCESSED / str(rel)) as im:
            feats.append(extract_hog_hsv_features(im))
    X = np.vstack(feats)
    y = sub["label_id"].to_numpy(dtype=np.int64)
    return X, y


def train_hog_svm(pca_components: int = 256, seed: int = 42) -> dict:
    """Tune RBF SVM regularization C on validation split and save best pipeline."""
    t_start = time.perf_counter()
    df = pd.read_csv(DATA_PROCESSED / "metadata.csv")
    class_map = json.loads((MODELS_DIR / "class_mapping.json").read_text(encoding="utf-8"))

    t_feat = time.perf_counter()
    X_train, y_train = load_split_features(df, "train")
    X_val, y_val = load_split_features(df, "val")
    feat_time = time.perf_counter() - t_feat

    # Fit StandardScaler + PCA once on training split only (zero val/test leakage)
    prep_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, whiten=True, random_state=seed)),
        ]
    )
    Z_train = prep_pipe.fit_transform(X_train)
    Z_val = prep_pipe.transform(X_val)

    candidates = []
    best_score = -1.0
    best_cfg = {}

    for c_val in (1.0, 3.0, 10.0):
        t_fit = time.perf_counter()
        svc = SVC(
            kernel="rbf",
            C=c_val,
            gamma="scale",
            class_weight="balanced",
            probability=False,
            random_state=seed,
        )
        svc.fit(Z_train, y_train)
        fit_s = time.perf_counter() - t_fit

        val_pred = svc.predict(Z_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        score = 0.5 * val_acc + 0.5 * val_f1
        print(
            f"HOG+HSV+SVM C={c_val} ({fit_s:.1f}s) | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}",
            flush=True,
        )
        candidates.append(
            {
                "C": c_val,
                "fit_duration_s": round(fit_s, 2),
                "val_acc": round(val_acc, 5),
                "val_macro_f1": round(val_f1, 5),
            }
        )
        if score > best_score:
            best_score = score
            best_cfg = candidates[-1]

    # Calibrate predicted probabilities once for the winning C (3-fold parallel Platt scaling)
    t_cal = time.perf_counter()
    cal_svm = CalibratedClassifierCV(
        estimator=SVC(
            kernel="rbf",
            C=best_cfg["C"],
            gamma="scale",
            class_weight="balanced",
            random_state=seed,
        ),
        method="sigmoid",
        cv=3,
        ensemble=False,
        n_jobs=-1,
    )
    cal_svm.fit(Z_train, y_train)
    cal_val_probs = cal_svm.predict_proba(Z_val)
    cal_val_acc = float(accuracy_score(y_val, np.argmax(cal_val_probs, axis=1)))
    cal_val_f1 = float(f1_score(y_val, np.argmax(cal_val_probs, axis=1), average="macro", zero_division=0))
    print(
        f"Calibrated SVM C={best_cfg['C']} ({time.perf_counter() - t_cal:.1f}s) | "
        f"cal_val_acc={cal_val_acc:.4f} | cal_val_macro_f1={cal_val_f1:.4f}",
        flush=True,
    )
    best_cfg["val_acc"] = round(cal_val_acc, 5)
    best_cfg["val_macro_f1"] = round(cal_val_f1, 5)
    best_pipe = Pipeline(
        [
            ("scaler", prep_pipe.named_steps["scaler"]),
            ("pca", prep_pipe.named_steps["pca"]),
            ("svm", cal_svm),
        ]
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipe,
        "num_classes": int(class_map["num_classes"]),
        "id_to_label": class_map["id_to_label"],
        "img_size": 64,
        "feature_dim": int(X_train.shape[1]),
        "pca_components": pca_components,
        "best_config": best_cfg,
    }
    out_model = MODELS_DIR / "hog_svm_best.joblib"
    joblib.dump(bundle, out_model, compress=3)

    history = {
        "model_name": "HOG + HSV + RBF SVM",
        "feature_dim": int(X_train.shape[1]),
        "pca_components": pca_components,
        "feature_extraction_s": round(feat_time, 2),
        "total_duration_s": round(time.perf_counter() - t_start, 2),
        "best_config": best_cfg,
        "best_val_acc": best_cfg["val_acc"],
        "best_val_macro_f1": best_cfg["val_macro_f1"],
        "trials": candidates,
        "artifact_size_bytes": int(out_model.stat().st_size),
    }
    (MODELS_DIR / "hog_svm_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Saved best HOG+SVM pipeline -> {out_model} ({out_model.stat().st_size / 1e6:.2f} MB)")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HOG + HSV + Calibrated RBF SVM baseline.")
    parser.add_argument("--pca-components", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_hog_svm(pca_components=args.pca_components, seed=args.seed)


if __name__ == "__main__":
    main()
