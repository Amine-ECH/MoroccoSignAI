"""Shared HOG + spatial HSV color feature extraction for classical ML baseline."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 64


def compute_hog_descriptor(
    gray: np.ndarray,
    cell_size: int = 8,
    block_size: int = 2,
    nbins: int = 9,
) -> np.ndarray:
    """Compute Dalal-Triggs HOG descriptor (8x8 cells, 2x2 blocks, 9 unsigned bins -> 1,764 dims)."""
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)  # unsigned [0, 180)

    n_cells_y = gray.shape[0] // cell_size
    n_cells_x = gray.shape[1] // cell_size
    bin_width = 180.0 / nbins

    # Soft bilinear voting into orientation bins per 8x8 cell
    bin_f = ang / bin_width
    b0 = np.floor(bin_f).astype(np.int32) % nbins
    b1 = (b0 + 1) % nbins
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1

    cells = np.zeros((n_cells_y, n_cells_x, nbins), dtype=np.float32)
    mag_c = mag.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    b0_c = b0.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    b1_c = b1.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    w0_c = w0.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    w1_c = w1.reshape(n_cells_y, cell_size, n_cells_x, cell_size)

    for b in range(nbins):
        cells[:, :, b] = (
            (mag_c * w0_c * (b0_c == b)).sum(axis=(1, 3))
            + (mag_c * w1_c * (b1_c == b)).sum(axis=(1, 3))
        )

    # 2x2 cell block L2-Hys normalization with stride 1
    blocks = []
    eps = 1e-5
    for y in range(n_cells_y - block_size + 1):
        for x in range(n_cells_x - block_size + 1):
            blk = cells[y : y + block_size, x : x + block_size, :].ravel()
            norm = np.sqrt(np.sum(blk ** 2) + eps)
            blk = np.minimum(blk / norm, 0.2)
            norm2 = np.sqrt(np.sum(blk ** 2) + eps)
            blocks.append(blk / norm2)
    return np.concatenate(blocks).astype(np.float32)


def extract_hog_hsv_features(image: Image.Image) -> np.ndarray:
    """Extract 1,924-dim HOG + spatial HSV color histogram feature vector from an image."""
    rgb = np.asarray(
        image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog_vec = compute_hog_descriptor(gray)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    def _hsv_hist(patch: np.ndarray) -> np.ndarray:
        h = cv2.calcHist([patch], [0], None, [16], [0, 180]).ravel()
        s = cv2.calcHist([patch], [1], None, [8], [0, 256]).ravel()
        v = cv2.calcHist([patch], [2], None, [8], [0, 256]).ravel()
        vec = np.concatenate([h, s, v]).astype(np.float32)
        total = float(vec.sum())
        return vec / total if total > 0 else vec

    half = IMG_SIZE // 2
    color_parts = [
        _hsv_hist(hsv),
        _hsv_hist(hsv[:half, :half]),
        _hsv_hist(hsv[:half, half:]),
        _hsv_hist(hsv[half:, :half]),
        _hsv_hist(hsv[half:, half:]),
    ]
    return np.concatenate([hog_vec, *color_parts]).astype(np.float32)
