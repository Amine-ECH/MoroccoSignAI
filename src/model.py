"""Custom Convolutional Neural Network architecture for MoroccoSign AI.

Single main deep-learning model trained strictly from scratch (no pretrained
weights) using PyTorch, incorporating:
- Double-convolution VGG-style feature blocks
- Batch Normalization (2D and 1D)
- Spatial Dropout2d + Classifier Dropout
- Global Adaptive Average Pooling
- Kaiming normal weight initialization
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two-layer convolutional block with BatchNorm, ReLU, MaxPool, and Dropout2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
        double_conv: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if double_conv:
            layers.extend(
                [
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MoroccoSignCNN(nn.Module):
    """Custom CNN trained from scratch for Moroccan traffic-sign classification."""

    def __init__(self, num_classes: int, dropout_fc: float = 0.35) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout_p=0.05, double_conv=False),     # 64 -> 32
            ConvBlock(32, 64, dropout_p=0.10, double_conv=False),    # 32 -> 16
            ConvBlock(64, 128, dropout_p=0.15, double_conv=True),    # 16 -> 8
            ConvBlock(128, 192, dropout_p=0.20, double_conv=False),  # 8 -> 4
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_fc),
            nn.Linear(192, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    sample_model = MoroccoSignCNN(num_classes=35)
    dummy = torch.randn(2, 3, 96, 96)
    logits = sample_model(dummy)
    counts = count_parameters(sample_model)
    print(f"MoroccoSignCNN output shape: {tuple(logits.shape)}")
    print(f"Parameters: total={counts['total']:,}, trainable={counts['trainable']:,}")
