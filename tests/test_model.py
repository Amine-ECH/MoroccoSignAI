"""Unit tests for MoroccoSignCNN architecture, transforms, and inference logic."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from src.dataset import build_transforms
from src.download_data import compute_padded_crop_box
from src.model import MoroccoSignCNN, count_parameters


def test_model_forward_shape_and_parameters() -> None:
    model = MoroccoSignCNN(num_classes=30)
    x = torch.randn(4, 3, 96, 96)
    out = model(x)
    assert out.shape == (4, 30)
    counts = count_parameters(model)
    assert 400_000 < counts["total"] < 1_500_000
    assert counts["trainable"] == counts["total"]


def test_padded_crop_box_clamping() -> None:
    box = compute_padded_crop_box([0.0, 0.0, 100.0, 100.0], img_w=200, img_h=200, pad_ratio=0.1)
    assert box == (0, 0, 110, 110)

    invalid = compute_padded_crop_box([10.0, 10.0, 0.5, 50.0], img_w=200, img_h=200)
    assert invalid is None


def test_eval_transform_shape() -> None:
    img = Image.fromarray(np.uint8(np.random.randint(0, 255, (120, 80, 3))))
    tf = build_transforms(img_size=96, train=False)
    tensor = tf(img)
    assert tensor.shape == (3, 96, 96)
