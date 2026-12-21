"""Fine-tuned MobileNetV3-Small transfer learning model for MoroccoSign AI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.dataset import TrafficSignDataset, build_transforms
from src.model import count_parameters
from src.train import compute_class_weights, run_epoch, set_seed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_mobilenet_v3_small(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create MobileNetV3-Small backbone with a custom classifier head for num_classes."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def train_mobilenet(
    epochs: int = 14,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    img_size: int = 64,
    seed: int = 42,
    num_threads: int = 8,
) -> dict:
    """Fine-tune pretrained MobileNetV3-Small on the standardized Moroccan traffic-sign splits."""
    import pandas as pd

    set_seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(num_threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(DATA_PROCESSED / "metadata.csv")
    class_map = json.loads((MODELS_DIR / "class_mapping.json").read_text(encoding="utf-8"))
    num_classes = int(class_map["num_classes"])
    id_to_label = class_map["id_to_label"]

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    train_ds = TrafficSignDataset(
        train_df,
        DATA_PROCESSED,
        transform=build_transforms(img_size=img_size, mean=IMAGENET_MEAN, std=IMAGENET_STD, train=True),
        preload_size=img_size,
    )
    val_ds = TrafficSignDataset(
        val_df,
        DATA_PROCESSED,
        transform=build_transforms(img_size=img_size, mean=IMAGENET_MEAN, std=IMAGENET_STD, train=False),
        preload_size=img_size,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    train_labels = train_df["label_id"].to_numpy()
    class_weights = compute_class_weights(train_labels, num_classes).to(device)

    model = build_mobilenet_v3_small(num_classes=num_classes, pretrained=True).to(device)
    param_counts = count_parameters(model)
    print(f"MobileNetV3-Small | Device: {device} | ImgSize: {img_size}x{img_size} | Params: {param_counts['total']:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = MODELS_DIR / "mobilenetv3_best.pt"
    history_path = MODELS_DIR / "mobilenetv3_history.json"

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

        history.append(
            {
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
        )
        print(
            f"MobileNet Ep {epoch:02d}/{epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} | lr={current_lr:.2e}",
            flush=True,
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
                    "arch": "mobilenet_v3_small",
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "img_size": img_size,
                    "channel_mean": list(IMAGENET_MEAN),
                    "channel_std": list(IMAGENET_STD),
                    "id_to_label": id_to_label,
                    "param_counts": param_counts,
                    "best_val_acc": best_val_acc,
                    "best_val_macro_f1": best_val_f1,
                    "seed": seed,
                },
                best_ckpt,
            )
        else:
            no_improve += 1

        history_payload = {
            "model_name": "MobileNetV3-Small (Pretrained)",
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
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).", flush=True)
            break

    return json.loads(history_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MobileNetV3-Small for MoroccoSign AI.")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_mobilenet(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        img_size=args.img_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
