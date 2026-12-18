"""Model evaluation, error analysis, uncertainty calibration, and visualization."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.dataset import build_transforms, create_dataloaders, load_normalization_stats
from src.model import MoroccoSignCNN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_RAW = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


@torch.inference_mode()
def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, probs, preds) for a DataLoader."""
    model.eval()
    all_targets, all_probs = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.extend(targets.numpy().tolist())
    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = probs_arr.argmax(axis=1)
    return y_true, probs_arr, y_pred


def compute_entropy_and_confidence(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_confidence, normalized_entropy) arrays."""
    num_classes = probs.shape[1]
    max_conf = probs.max(axis=1)
    max_ent = math.log(num_classes) if num_classes > 1 else 1.0
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / max_ent
    return max_conf, ent


def calibrate_uncertainty_thresholds(
    val_true: np.ndarray,
    val_probs: np.ndarray,
    val_pred: np.ndarray,
) -> dict[str, float]:
    """Select strict confidence & entropy thresholds on validation split to reject uncertain/OOD inputs."""
    conf, ent = compute_entropy_and_confidence(val_probs)
    correct_mask = val_true == val_pred
    best_conf = 0.70
    best_ent = 0.35
    best_score = -1.0
    for c_th in (0.60, 0.65, 0.70, 0.75, 0.80):
        for e_th in (0.25, 0.30, 0.35, 0.40):
            accepted = (conf >= c_th) & (ent <= e_th)
            if accepted.sum() == 0:
                continue
            selective_acc = float((val_true[accepted] == val_pred[accepted]).mean())
            coverage = float(accepted.mean())
            # Favor stricter thresholds when selective accuracy stays >= 99.5% and coverage >= 92%
            score = 0.85 * selective_acc + 0.10 * coverage + 0.05 * c_th
            if coverage >= 0.92 and score > best_score:
                best_score = score
                best_conf = c_th
                best_ent = e_th

    accepted_val = (conf >= best_conf) & (ent <= best_ent)
    return {
        "confidence_threshold": best_conf,
        "entropy_threshold": best_ent,
        "val_correct_mean_conf": round(float(conf[correct_mask].mean()), 4) if correct_mask.any() else 0.0,
        "val_wrong_mean_conf": round(float(conf[~correct_mask].mean()), 4) if (~correct_mask).any() else 0.0,
        "val_selective_acc": round(float((val_true[accepted_val] == val_pred[accepted_val]).mean()), 4)
        if accepted_val.any()
        else 0.0,
        "val_coverage": round(float(accepted_val.mean()), 4),
    }


def plot_training_curves(history_path: Path, out_dir: Path) -> None:
    """Plot training/validation loss, accuracy, macro-F1, and learning rate."""
    hist = json.loads(history_path.read_text(encoding="utf-8"))
    ep = pd.DataFrame(hist["epochs"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(ep["epoch"], ep["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(ep["epoch"], ep["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].axvline(hist["best_epoch"], color="gray", linestyle="--", label=f"Best Epoch ({hist['best_epoch']})")
    axes[0].set_title("Loss Curves", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep["epoch"], ep["train_acc"] * 100, label="Train Acc (%)", marker="o", markersize=3)
    axes[1].plot(ep["epoch"], ep["val_acc"] * 100, label="Val Acc (%)", marker="s", markersize=3)
    axes[1].plot(ep["epoch"], ep["val_macro_f1"] * 100, label="Val Macro-F1 (%)", linestyle=":")
    axes[1].axvline(hist["best_epoch"], color="gray", linestyle="--")
    axes[1].set_title("Accuracy & Macro-F1 Curves", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(ep["epoch"], ep["lr"], color="#c1492f", marker="o", markersize=3)
    axes[2].set_yscale("log")
    axes[2].set_title("Learning Rate Schedule", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate (log)")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "06_training_curves.png", dpi=180)
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], out_dir: Path
) -> None:
    """Plot row-normalized confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig_w = max(10, 0.42 * len(class_names))
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * 0.85))
    sns.heatmap(
        cm_norm,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        cbar_kws={"label": "Recall per True Class"},
    )
    ax.set_title("Normalized Confusion Matrix (Held-Out Test Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=65, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "07_confusion_matrix.png", dpi=180)
    plt.close(fig)


def plot_per_class_f1(report_dict: dict, class_names: list[str], out_dir: Path) -> None:
    """Plot horizontal bar chart of per-class F1-score sorted ascending."""
    rows = [
        {"class": name, "f1": report_dict[name]["f1-score"], "support": report_dict[name]["support"]}
        for name in class_names
        if name in report_dict
    ]
    df_f1 = pd.DataFrame(rows).sort_values("f1", ascending=True)

    fig, ax = plt.subplots(figsize=(11, max(6, 0.28 * len(df_f1))))
    colors = ["#c1272d" if v < 0.70 else "#e9c46a" if v < 0.85 else "#006233" for v in df_f1["f1"]]
    ax.barh(df_f1["class"], df_f1["f1"], color=colors)
    ax.set_xlim(0, 1.08)
    ax.set_title("Per-Class F1-Score on Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.set_xlabel("F1-Score")
    for idx, (_, r) in enumerate(df_f1.iterrows()):
        ax.text(r["f1"] + 0.015, idx, f"{r['f1']:.2f} (n={int(r['support'])})", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "08_per_class_f1.png", dpi=180)
    plt.close(fig)


def plot_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
    id_to_label: dict[int, str],
    processed_root: Path,
    out_dir: Path,
    max_items: int = 16,
) -> None:
    """Visualize misclassified test images with true label, predicted label, and confidence."""
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        return
    # Sort by highest confidence errors first (most instructive failures)
    order = wrong_idx[np.argsort(-conf[wrong_idx])][:max_items]
    cols = 4
    rows = (len(order) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.1))
    axes_flat = np.asarray(axes).ravel()

    for i, sample_idx in enumerate(order):
        rel = test_df.iloc[sample_idx]["processed_relpath"]
        with Image.open(processed_root / rel) as im:
            axes_flat[i].imshow(im)
        t_name = id_to_label[int(y_true[sample_idx])]
        p_name = id_to_label[int(y_pred[sample_idx])]
        axes_flat[i].set_title(
            f"True: {t_name}\nPred: {p_name} ({conf[sample_idx]*100:.1f}%)",
            fontsize=8,
            color="#9b1c1c",
        )
        axes_flat[i].axis("off")

    for j in range(len(order), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(f"Error Analysis: Top Misclassified Test Samples ({len(wrong_idx)} total errors)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "09_error_analysis.png", dpi=180)
    plt.close(fig)


def evaluate_external_mrscv(
    model: torch.nn.Module,
    transform,
    device: torch.device,
    id_to_label: dict[int, str],
    conf_th: float,
    ent_th: float,
) -> dict:
    """Evaluate real-world transfer & OOD rejection on MRSC-V v2.0 public dashcam crops."""
    mrscv_root = DATA_RAW / "mrscv" / "extracted"
    all_csvs = list(mrscv_root.rglob("annotations/all.csv"))
    if not all_csvs:
        return {"available": False}

    ann_path = all_csvs[0]
    base_dir = ann_path.parent.parent
    df = pd.read_csv(ann_path)

    # Filter to rows that actually have an image file present in the open dashcam package
    existing_rows = []
    for _, row in df.iterrows():
        img_p = base_dir / str(row["file"])
        if img_p.exists():
            existing_rows.append(row)
    if not existing_rows:
        return {"available": False}

    dash_df = pd.DataFrame(existing_rows)
    label_to_id = {v: k for k, v in id_to_label.items()}

    def map_mrscv_to_hf(cls_name: str) -> tuple[str | None, bool]:
        """Map MRSC-V class_folder to (hf_class_name, is_known_ood)."""
        raw = str(cls_name).strip()
        if raw in {"9999_other_sign", "0023_maximum_speed_limit_50", "0364_Bus_Stop", "0255_Wild_animals_ahead"}:
            return None, True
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
        mapped = exact_map.get(raw)
        if mapped is not None:
            if mapped in label_to_id:
                return mapped, False
            return None, True
        return None, False

    in_dist_true, in_dist_pred, in_dist_conf, in_dist_ent = [], [], [], []
    ood_conf, ood_ent = [], []

    model.eval()
    with torch.inference_mode():
        for _, row in dash_df.iterrows():
            img_p = base_dir / str(row["file"])
            with Image.open(img_p) as im:
                tensor = transform(im.convert("RGB")).unsqueeze(0).to(device)
            probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()
            c, e = compute_entropy_and_confidence(probs[None, :])
            c_val, e_val = float(c[0]), float(e[0])
            pred_id = int(probs.argmax())

            cls_str = str(row.get("class_folder", row.get("class_name", "")))
            mapped, is_ood = map_mrscv_to_hf(cls_str)
            if is_ood:
                ood_conf.append(c_val)
                ood_ent.append(e_val)
            elif mapped is not None:
                in_dist_true.append(label_to_id[mapped])
                in_dist_pred.append(pred_id)
                in_dist_conf.append(c_val)
                in_dist_ent.append(e_val)

    result: dict = {
        "available": True,
        "total_dashcam_crops": int(len(dash_df)),
        "matched_known_crops": int(len(in_dist_true)),
        "ood_other_sign_crops": int(len(ood_conf)),
    }
    if in_dist_true:
        t_arr = np.array(in_dist_true)
        p_arr = np.array(in_dist_pred)
        c_arr = np.array(in_dist_conf)
        e_arr = np.array(in_dist_ent)
        accepted = (c_arr >= conf_th) & (e_arr <= ent_th)
        result["dashcam_overall_acc"] = round(float((t_arr == p_arr).mean()), 4)
        result["dashcam_accepted_coverage"] = round(float(accepted.mean()), 4)
        result["dashcam_selective_acc"] = (
            round(float((t_arr[accepted] == p_arr[accepted]).mean()), 4) if accepted.any() else 0.0
        )
    if ood_conf:
        oc = np.array(ood_conf)
        oe = np.array(ood_ent)
        rejected = (oc < conf_th) | (oe > ent_th)
        result["ood_rejection_rate"] = round(float(rejected.mean()), 4)
        result["ood_mean_conf"] = round(float(oc.mean()), 4)
        result["ood_mean_entropy"] = round(float(oe.mean()), 4)
        result["ood_confs"] = ood_conf
        result["ood_ents"] = ood_ent
    return result


def plot_uncertainty_calibration(
    test_true: np.ndarray,
    test_pred: np.ndarray,
    test_conf: np.ndarray,
    test_ent: np.ndarray,
    ood_confs: list[float],
    conf_th: float,
    out_dir: Path,
) -> None:
    """Plot confidence distributions for correct, misclassified, and OOD unknown samples."""
    fig, ax = plt.subplots(figsize=(10, 5))
    correct_mask = test_true == test_pred
    ax.hist(test_conf[correct_mask], bins=25, alpha=0.65, label="Test Correct", color="#006233", density=True)
    if (~correct_mask).any():
        ax.hist(test_conf[~correct_mask], bins=20, alpha=0.65, label="Test Misclassified", color="#c1272d", density=True)
    if ood_confs:
        ax.hist(ood_confs, bins=20, alpha=0.55, label="MRSC-V Unknown (other_sign)", color="#e9c46a", density=True)
    ax.axvline(conf_th, color="#111111", linestyle="--", linewidth=2, label=f"Confidence Threshold = {conf_th:.2f}")
    ax.set_title("Uncertainty Calibration: Confidence Separation Across In-Distribution vs Unknown", fontweight="bold")
    ax.set_xlabel("Max Softmax Probability (Confidence)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "10_uncertainty_calibration.png", dpi=180)
    plt.close(fig)


def evaluate_model() -> dict:
    """Run full Phase 5 evaluation and generate all reports and visualizations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_path = MODELS_DIR / "moroccosign_cnn_best.pt"
    history_path = MODELS_DIR / "training_history.json"
    metadata_csv = DATA_PROCESSED / "metadata.csv"
    stats_path = DATA_PROCESSED / "preprocessing_stats.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = int(ckpt["num_classes"])
    id_to_label = {int(k): v for k, v in ckpt["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(num_classes)]

    model = MoroccoSignCNN(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ckpt_img_size = int(ckpt["img_size"])

    _, val_loader, test_loader, df = create_dataloaders(
        metadata_csv=metadata_csv,
        processed_root=DATA_PROCESSED,
        stats_path=stats_path,
        batch_size=64,
        num_workers=0,
        img_size_override=ckpt_img_size,
        preload=True,
    )
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # 1. Calibrate uncertainty thresholds on validation split ONLY
    val_true, val_probs, val_pred = collect_predictions(model, val_loader, device)
    uncertainty_cfg = calibrate_uncertainty_thresholds(val_true, val_probs, val_pred)
    (MODELS_DIR / "uncertainty_config.json").write_text(
        json.dumps(uncertainty_cfg, indent=2), encoding="utf-8"
    )

    # 2. Evaluate on held-out test split
    y_true, test_probs, y_pred = collect_predictions(model, test_loader, device)
    test_conf, test_ent = compute_entropy_and_confidence(test_probs)

    acc = float(accuracy_score(y_true, y_pred))
    top3_preds = np.argsort(test_probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_true[i] in top3_preds[i] for i in range(len(y_true))]))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    conf_th = uncertainty_cfg["confidence_threshold"]
    ent_th = uncertainty_cfg["entropy_threshold"]
    accepted_test = (test_conf >= conf_th) & (test_ent <= ent_th)
    test_selective_acc = (
        float((y_true[accepted_test] == y_pred[accepted_test]).mean()) if accepted_test.any() else 0.0
    )

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    report_txt = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    (REPORTS_DIR / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    # 3. External Moroccan dashcam & OOD evaluation on MRSC-V
    mean, std, _ = load_normalization_stats(stats_path)
    eval_tf = build_transforms(img_size=ckpt_img_size, mean=mean, std=std, train=False)
    mrscv_eval = evaluate_external_mrscv(model, eval_tf, device, id_to_label, conf_th, ent_th)
    ood_confs = mrscv_eval.pop("ood_confs", [])
    mrscv_eval.pop("ood_ents", None)

    # 4. Generate evaluation figures
    plot_training_curves(history_path, FIGURES_DIR)
    plot_confusion_matrix(y_true, y_pred, class_names, FIGURES_DIR)
    plot_per_class_f1(report_dict, class_names, FIGURES_DIR)
    plot_error_analysis(test_df, y_true, y_pred, test_conf, id_to_label, DATA_PROCESSED, FIGURES_DIR)
    plot_uncertainty_calibration(y_true, y_pred, test_conf, test_ent, ood_confs, conf_th, FIGURES_DIR)

    summary = {
        "best_epoch": int(ckpt["epoch"]),
        "test_samples": int(len(y_true)),
        "num_classes": num_classes,
        "test_accuracy": round(acc, 4),
        "test_top3_accuracy": round(top3_acc, 4),
        "test_macro_precision": round(macro_p, 4),
        "test_macro_recall": round(macro_r, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "test_selective_accuracy": round(test_selective_acc, 4),
        "test_accepted_coverage": round(float(accepted_test.mean()), 4),
        "uncertainty_calibration": uncertainty_cfg,
        "external_mrscv_dashcam": mrscv_eval,
    }
    (REPORTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MoroccoSignCNN and generate plots.")
    parser.parse_args()
    evaluate_model()


if __name__ == "__main__":
    main()
