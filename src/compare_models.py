"""Fair comparative evaluation across all trained MoroccoSign AI models and best-model selection.

Evaluates:
1. MoroccoSignCNN (Custom CNN trained from scratch)
2. MobileNetV3-Small (Fine-tuned ImageNet Transfer Learning)
3. HOG + Spatial HSV + Calibrated RBF SVM (Classical CV + ML)

Outputs:
- reports/model_comparison.json
- reports/model_comparison.md
- reports/figures/11_model_comparison_metrics.png
- reports/figures/12_model_comparison_tradeoff.png
- models/active_model.json (automatically selects the best-performing model)
- models/uncertainty_config.json (updated for the active model)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from src.dataset import TrafficSignDataset, build_transforms
from src.evaluate import (
    calibrate_uncertainty_thresholds,
    collect_predictions,
    compute_entropy_and_confidence,
    evaluate_external_mrscv,
)
from src.hog_features import extract_hog_hsv_features
from src.model import MoroccoSignCNN
from src.train_mobilenet import build_mobilenet_v3_small

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def _evaluate_torch_model(
    model_id: str,
    display_name: str,
    family: str,
    ckpt_path: Path,
    model_builder,
    df: pd.DataFrame,
    device: torch.device,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = int(ckpt["num_classes"])
    img_size = int(ckpt["img_size"])
    mean = tuple(float(x) for x in ckpt["channel_mean"])
    std = tuple(float(x) for x in ckpt["channel_std"])
    id_to_label = {int(k): v for k, v in ckpt["id_to_label"].items()}

    model = model_builder(num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    eval_tf = build_transforms(img_size=img_size, mean=mean, std=std, train=False)
    val_ds = TrafficSignDataset(df[df["split"] == "val"], DATA_PROCESSED, transform=eval_tf, preload_size=img_size)
    test_ds = TrafficSignDataset(df[df["split"] == "test"], DATA_PROCESSED, transform=eval_tf, preload_size=img_size)

    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    val_true, val_probs, val_pred = collect_predictions(model, val_loader, device)
    unc_cfg = calibrate_uncertainty_thresholds(val_true, val_probs, val_pred)

    y_true, test_probs, y_pred = collect_predictions(model, test_loader, device)
    test_conf, test_ent = compute_entropy_and_confidence(test_probs)

    # Measure single-image CPU inference latency (average over 100 test samples)
    lat_samples = [test_ds[i][0].unsqueeze(0).to(device) for i in range(min(100, len(test_ds)))]
    with torch.inference_mode():
        _ = model(lat_samples[0])
        t0 = time.perf_counter()
        for x in lat_samples:
            _ = model(x)
        latency_ms = ((time.perf_counter() - t0) / len(lat_samples)) * 1000.0

    mrscv = evaluate_external_mrscv(
        model, eval_tf, device, id_to_label, unc_cfg["confidence_threshold"], unc_cfg["entropy_threshold"]
    )
    mrscv.pop("ood_confs", None)
    mrscv.pop("ood_ents", None)

    return _assemble_record(
        model_id=model_id,
        display_name=display_name,
        family=family,
        checkpoint_relpath=str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        param_count=int(ckpt.get("param_counts", {}).get("total", 0)),
        artifact_mb=round(ckpt_path.stat().st_size / 1e6, 2),
        img_size=img_size,
        best_epoch=int(ckpt.get("epoch", 0)),
        y_true=y_true,
        test_probs=test_probs,
        y_pred=y_pred,
        test_conf=test_conf,
        test_ent=test_ent,
        unc_cfg=unc_cfg,
        latency_ms=latency_ms,
        mrscv=mrscv,
    )


def _evaluate_hog_svm(df: pd.DataFrame, bundle_path: Path) -> dict:
    bundle = joblib.load(bundle_path)
    pipe = bundle["pipeline"]
    id_to_label = {int(k): v for k, v in bundle["id_to_label"].items()}
    label_to_id = {v: k for k, v in id_to_label.items()}

    def _extract_split(split_name: str):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        feats = []
        for rel in sub["processed_relpath"]:
            with Image.open(DATA_PROCESSED / str(rel)) as im:
                feats.append(extract_hog_hsv_features(im))
        return np.vstack(feats), sub["label_id"].to_numpy(dtype=np.int64), sub

    X_val, val_true, _ = _extract_split("val")
    val_probs = pipe.predict_proba(X_val)
    val_pred = val_probs.argmax(axis=1)
    unc_cfg = calibrate_uncertainty_thresholds(val_true, val_probs, val_pred)

    X_test, y_true, test_sub = _extract_split("test")
    test_probs = pipe.predict_proba(X_test)
    y_pred = test_probs.argmax(axis=1)
    test_conf, test_ent = compute_entropy_and_confidence(test_probs)

    # Single-image latency including feature extraction + PCA + SVM predict_proba
    lat_paths = [DATA_PROCESSED / str(test_sub.iloc[i]["processed_relpath"]) for i in range(min(60, len(test_sub)))]
    t0 = time.perf_counter()
    for p in lat_paths:
        with Image.open(p) as im:
            fv = extract_hog_hsv_features(im).reshape(1, -1)
        _ = pipe.predict_proba(fv)
    latency_ms = ((time.perf_counter() - t0) / len(lat_paths)) * 1000.0

    # External MRSC-V evaluation
    mrscv_root = PROJECT_ROOT / "data" / "raw" / "mrscv" / "extracted"
    all_csvs = list(mrscv_root.rglob("annotations/all.csv"))
    mrscv = {"available": False}
    if all_csvs:
        ann_path = all_csvs[0]
        base_dir = ann_path.parent.parent
        mdf = pd.read_csv(ann_path)
        dash = mdf[mdf["file"].apply(lambda f: (base_dir / str(f)).exists())]
        exact_map = {
            "0190_No_stopping_or_standing": "no-stopping",
            "0436_pedestrian_crossing": "pedestrians-crossing",
            "0191_No_parking": "no-parking",
            "0135_Yield": "yield",
            "0342_Roundabout": "roundabout",
            "0231_Roundabout_Ahead": "roundabout",
            "0142_Stop": "stop",
            "0444_Parking": "parking",
            "0183_Do_not_enter_for_vehicular_traffic": "no-entry",
            "0028_maximum_speed_limit_60": "maximum-speed-limit-60",
            "0017_maximum_speed_limit_40": "maximum-speed-limit-40",
            "0011_maximum_speed_limit_30": "maximum-speed-limit-30",
            "0036_maximum_speed_limit_80": "maximum-speed-limit-80",
            "0339_Keep_right": "keep-right",
            "0114_No_Left_Turn": "no-left-turn",
            "0116_No_Right_Turn": "no-right-turn",
            "0150_no_heavy_goods_vehicles": "no-heavy-goods-vehicles",
            "0178_No_motorcycles": "no-motorcycles",
            "0123_No_U_Turn": "no-u-turn",
            "0203_Dangerous_turn_left": "curve-left",
            "0205_Double_curve_turn_left_first": "double-curve-first-left",
            "0206_Double_curve_turn_right_first": "double-curve-first-right",
        }
        ood_set = {"9999_other_sign", "0023_maximum_speed_limit_50", "0364_Bus_Stop", "0255_Wild_animals_ahead"}
        in_t, in_p, in_c, in_e, ood_c, ood_e = [], [], [], [], [], []
        for _, row in dash.iterrows():
            cls_str = str(row.get("class_folder", ""))
            is_ood = cls_str in ood_set
            mapped = exact_map.get(cls_str)
            if not is_ood and (mapped is None or mapped not in label_to_id):
                continue
            with Image.open(base_dir / str(row["file"])) as im:
                fv = extract_hog_hsv_features(im).reshape(1, -1)
            probs = pipe.predict_proba(fv)
            c, e = compute_entropy_and_confidence(probs)
            if is_ood:
                ood_c.append(float(c[0]))
                ood_e.append(float(e[0]))
            else:
                in_t.append(label_to_id[mapped])
                in_p.append(int(probs.argmax()))
                in_c.append(float(c[0]))
                in_e.append(float(e[0]))

        t_arr, p_arr = np.array(in_t), np.array(in_p)
        c_arr, e_arr = np.array(in_c), np.array(in_e)
        acc_mask = (c_arr >= unc_cfg["confidence_threshold"]) & (e_arr <= unc_cfg["entropy_threshold"])
        oc, oe = np.array(ood_c), np.array(ood_e)
        rej = (oc < unc_cfg["confidence_threshold"]) | (oe > unc_cfg["entropy_threshold"])
        mrscv = {
            "available": True,
            "matched_known_crops": int(len(in_t)),
            "ood_other_sign_crops": int(len(ood_c)),
            "dashcam_overall_acc": round(float((t_arr == p_arr).mean()), 4),
            "dashcam_accepted_coverage": round(float(acc_mask.mean()), 4),
            "dashcam_selective_acc": round(float((t_arr[acc_mask] == p_arr[acc_mask]).mean()), 4) if acc_mask.any() else 0.0,
            "ood_rejection_rate": round(float(rej.mean()), 4),
        }

    return _assemble_record(
        model_id="hog_svm",
        display_name="HOG + HSV + RBF SVM",
        family="Classical ML (HOG + Color + PCA + RBF SVM)",
        checkpoint_relpath=str(bundle_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        param_count=int(bundle.get("feature_dim", 1924)),
        artifact_mb=round(bundle_path.stat().st_size / 1e6, 2),
        img_size=64,
        best_epoch=0,
        y_true=y_true,
        test_probs=test_probs,
        y_pred=y_pred,
        test_conf=test_conf,
        test_ent=test_ent,
        unc_cfg=unc_cfg,
        latency_ms=latency_ms,
        mrscv=mrscv,
    )


def _assemble_record(
    model_id: str,
    display_name: str,
    family: str,
    checkpoint_relpath: str,
    param_count: int,
    artifact_mb: float,
    img_size: int,
    best_epoch: int,
    y_true: np.ndarray,
    test_probs: np.ndarray,
    y_pred: np.ndarray,
    test_conf: np.ndarray,
    test_ent: np.ndarray,
    unc_cfg: dict,
    latency_ms: float,
    mrscv: dict,
) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    top3_preds = np.argsort(test_probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_true[i] in top3_preds[i] for i in range(len(y_true))]))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    acc_mask = (test_conf >= unc_cfg["confidence_threshold"]) & (test_ent <= unc_cfg["entropy_threshold"])
    sel_acc = float((y_true[acc_mask] == y_pred[acc_mask]).mean()) if acc_mask.any() else 0.0

    # Composite academic selection score prioritizing generalization & balance
    mrscv_acc = float(mrscv.get("dashcam_overall_acc", 0.0)) if mrscv.get("available") else acc
    selection_score = round(0.45 * acc + 0.35 * macro_f1 + 0.20 * mrscv_acc, 5)

    return {
        "model_id": model_id,
        "display_name": display_name,
        "family": family,
        "checkpoint_relpath": checkpoint_relpath,
        "param_count": param_count,
        "artifact_mb": artifact_mb,
        "img_size": img_size,
        "best_epoch": best_epoch,
        "test_accuracy": round(acc, 4),
        "test_top3_accuracy": round(top3_acc, 4),
        "test_macro_precision": round(macro_p, 4),
        "test_macro_recall": round(macro_r, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "test_selective_accuracy": round(sel_acc, 4),
        "test_accepted_coverage": round(float(acc_mask.mean()), 4),
        "cpu_latency_ms": round(latency_ms, 2),
        "uncertainty_calibration": unc_cfg,
        "external_mrscv_dashcam": mrscv,
        "selection_score": selection_score,
        "is_best": False,
    }


def plot_comparison_charts(records: list[dict], out_dir: Path) -> None:
    """Create side-by-side comparison bar charts and trade-off visualization."""
    names = [r["display_name"] for r in records]
    x = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    metrics = [
        ("Test Accuracy", [r["test_accuracy"] * 100 for r in records], "#0B5D3B"),
        ("Macro-F1", [r["test_macro_f1"] * 100 for r in records], "#1D4E89"),
        ("Selective Acc", [r["test_selective_accuracy"] * 100 for r in records], "#B4690E"),
        ("MRSC-V Dashcam Acc", [r["external_mrscv_dashcam"].get("dashcam_overall_acc", 0) * 100 for r in records], "#9E2A2B"),
    ]
    for i, (label, vals, color) in enumerate(metrics):
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_title("MoroccoSign AI — 3-Model Fair Benchmark Comparison (Test & Moroccan Dashcams)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "11_model_comparison_metrics.png", dpi=180)
    plt.close(fig)

    # Chart 2: Latency & OOD Rejection comparison
    fig2, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    lats = [r["cpu_latency_ms"] for r in records]
    colors = ["#0B5D3B" if r["is_best"] else "#55606B" for r in records]
    b1 = axes[0].bar(names, lats, color=colors, width=0.5)
    axes[0].set_title("Single-Image CPU Inference Latency (ms, lower is faster)", fontweight="bold", fontsize=10.5)
    axes[0].set_ylabel("Latency (ms)")
    for b in b1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f} ms", ha="center", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    oods = [r["external_mrscv_dashcam"].get("ood_rejection_rate", 0) * 100 for r in records]
    b2 = axes[1].bar(names, oods, color="#9E2A2B", width=0.5)
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Unseen Moroccan Sign (OOD) Rejection Rate (%)", fontweight="bold", fontsize=10.5)
    axes[1].set_ylabel("OOD Rejection (%)")
    for b in b2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_dir / "12_model_comparison_tradeoff.png", dpi=180)
    plt.close(fig2)


def run_comparison() -> dict:
    """Evaluate all available models, write comparison artifacts, and set active best model."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PROCESSED / "metadata.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records: list[dict] = []

    cnn_ckpt = MODELS_DIR / "moroccosign_cnn_best.pt"
    if cnn_ckpt.exists():
        records.append(
            _evaluate_torch_model(
                model_id="custom_cnn",
                display_name="MoroccoSignCNN (Scratch)",
                family="Custom 4-Block CNN (from scratch)",
                ckpt_path=cnn_ckpt,
                model_builder=lambda nc: MoroccoSignCNN(num_classes=nc),
                df=df,
                device=device,
            )
        )

    mob_ckpt = MODELS_DIR / "mobilenetv3_best.pt"
    if mob_ckpt.exists():
        records.append(
            _evaluate_torch_model(
                model_id="mobilenetv3",
                display_name="MobileNetV3-Small",
                family="Pretrained Transfer Learning CNN",
                ckpt_path=mob_ckpt,
                model_builder=lambda nc: build_mobilenet_v3_small(num_classes=nc, pretrained=False),
                df=df,
                device=device,
            )
        )

    svm_bundle = MODELS_DIR / "hog_svm_best.joblib"
    if svm_bundle.exists():
        records.append(_evaluate_hog_svm(df, svm_bundle))

    if not records:
        raise RuntimeError("No trained model artifacts found in models/.")

    # Select best model by composite selection_score
    best_rec = max(records, key=lambda r: r["selection_score"])
    best_rec["is_best"] = True

    active_payload = {
        "model_id": best_rec["model_id"],
        "display_name": best_rec["display_name"],
        "family": best_rec["family"],
        "checkpoint_relpath": best_rec["checkpoint_relpath"],
        "selection_score": best_rec["selection_score"],
        "test_accuracy": best_rec["test_accuracy"],
        "test_macro_f1": best_rec["test_macro_f1"],
        "uncertainty_calibration": best_rec["uncertainty_calibration"],
    }
    (MODELS_DIR / "active_model.json").write_text(json.dumps(active_payload, indent=2), encoding="utf-8")
    (MODELS_DIR / "uncertainty_config.json").write_text(
        json.dumps(best_rec["uncertainty_calibration"], indent=2), encoding="utf-8"
    )

    plot_comparison_charts(records, FIGURES_DIR)

    comparison_payload = {
        "best_model_id": best_rec["model_id"],
        "best_model_name": best_rec["display_name"],
        "selection_criterion": "0.45 * test_accuracy + 0.35 * test_macro_f1 + 0.20 * mrscv_dashcam_acc",
        "models": records,
    }
    (REPORTS_DIR / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# MoroccoSign AI — Multi-Model Comparison Report",
        "",
        f"**Selected Best Model (Active for Deployment):** `{best_rec['display_name']}` (`{best_rec['model_id']}`)",
        f"**Selection Criterion:** `0.45 × Test Accuracy + 0.35 × Macro-F1 + 0.20 × MRSC-V Dashcam Accuracy`",
        "",
        "| Model | Family | Test Acc | Top-3 Acc | Macro-F1 | Selective Acc | MRSC-V Acc | OOD Reject | CPU Latency | Score | Active |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in records:
        m_acc = r["external_mrscv_dashcam"].get("dashcam_overall_acc", 0.0) * 100
        ood_r = r["external_mrscv_dashcam"].get("ood_rejection_rate", 0.0) * 100
        md_lines.append(
            f"| {r['display_name']} | {r['family']} | {r['test_accuracy']*100:.2f}% | "
            f"{r['test_top3_accuracy']*100:.2f}% | {r['test_macro_f1']*100:.2f}% | "
            f"{r['test_selective_accuracy']*100:.2f}% | {m_acc:.2f}% | {ood_r:.2f}% | "
            f"{r['cpu_latency_ms']:.1f} ms | {r['selection_score']:.4f} | {'YES' if r['is_best'] else ''} |"
        )
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(json.dumps(comparison_payload, indent=2))
    return comparison_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all trained MoroccoSign AI models.")
    parser.parse_args()
    run_comparison()


if __name__ == "__main__":
    main()
