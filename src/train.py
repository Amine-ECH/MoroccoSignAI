"""Training pipeline for MoroccoSignCNN from scratch."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.dataset import create_dataloaders, load_normalization_stats
from src.model import MoroccoSignCNN, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(train_labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute smoothed inverse-sqrt class weights from training split only."""
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / counts) ** 0.5
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float, float]:
    """Run one training or evaluation epoch, returning (loss, accuracy, macro_f1)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            batch_n = targets.size(0)
            total_loss += loss.item() * batch_n
            total_samples += batch_n

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.detach().cpu().tolist())
            all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_model(
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    patience: int = 6,
    img_size: int = 64,
    seed: int = 42,
    num_threads: int = 8,
) -> dict:
    """Train MoroccoSignCNN from scratch with BatchNorm, Dropout, LR scheduling & Early Stopping."""
    set_seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(num_threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata_csv = DATA_PROCESSED / "metadata.csv"
    stats_path = DATA_PROCESSED / "preprocessing_stats.json"
    class_map_path = MODELS_DIR / "class_mapping.json"

    class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
    num_classes = int(class_map["num_classes"])
    id_to_label = class_map["id_to_label"]
    mean, std, _ = load_normalization_stats(stats_path)

    train_loader, val_loader, _, df = create_dataloaders(
        metadata_csv=metadata_csv,
        processed_root=DATA_PROCESSED,
        stats_path=stats_path,
        batch_size=batch_size,
        num_workers=0,
        img_size_override=img_size,
        preload=True,
    )

    train_labels = df[df["split"] == "train"]["label_id"].to_numpy()
    class_weights = compute_class_weights(train_labels, num_classes).to(device)

    model = MoroccoSignCNN(num_classes=num_classes, dropout_fc=0.35).to(device)
    param_counts = count_parameters(model)
    print(f"Device: {device} | Classes: {num_classes} | ImgSize: {img_size}x{img_size}")
    print(f"Model Parameters: total={param_counts['total']:,}, trainable={param_counts['trainable']:,}")
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = MODELS_DIR / "moroccosign_cnn_best.pt"
    history_path = MODELS_DIR / "training_history.json"

    history: list[dict] = []
    best_score = -1.0
    best_epoch = 0
    best_val_acc = 0.0
    best_val_f1 = 0.0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, None, device)
        elapsed = time.perf_counter() - t0

        current_lr = optimizer.param_groups[0]["lr"]
        score = 0.5 * val_acc + 0.5 * val_f1
        scheduler.step(score)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_macro_f1": round(train_f1, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "lr": float(current_lr),
            "duration_s": round(elapsed, 2),
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} | lr={current_lr:.2e}"
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_acc = val_acc
            best_val_f1 = val_f1
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "img_size": img_size,
                    "channel_mean": list(mean),
                    "channel_std": list(std),
                    "id_to_label": id_to_label,
                    "param_counts": param_counts,
                    "best_val_acc": best_val_acc,
                    "best_val_macro_f1": best_val_f1,
                    "seed": seed,
                },
                best_ckpt_path,
            )
        else:
            no_improve += 1

        history_payload = {
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val_acc, 5),
            "best_val_macro_f1": round(best_val_f1, 5),
            "device": str(device),
            "num_classes": num_classes,
            "img_size": img_size,
            "param_counts": param_counts,
            "epochs": history,
        }
        history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
            break

    print(
        f"\nTraining complete. Best epoch={best_epoch} | "
        f"val_acc={best_val_acc:.4f} | val_macro_f1={best_val_f1:.4f} -> {best_ckpt_path}"
    )
    return json.loads(history_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MoroccoSignCNN from scratch.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        img_size=args.img_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
