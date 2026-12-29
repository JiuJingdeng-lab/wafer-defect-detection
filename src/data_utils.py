"""Synthetic wafer map generator and unified data loading interface.

Encodes wafer maps using the WM-811K convention:
    0 = empty (outside wafer circle)
    1 = passing die
    2 = failing die
"""

from __future__ import annotations

from collections import Counter
from typing import Tuple

import numpy as np

from .config import (
    CLASS_NAMES,
    DEFAULT_MAP_SIZE,
    LABEL_TO_ID,
    PIXEL_EMPTY,
    PIXEL_FAIL,
    PIXEL_PASS,
    RANDOM_SEED,
)


def _base_wafer_mask(size: int) -> np.ndarray:
    """Return a boolean mask of dies inside the circular wafer."""
    coords = np.linspace(-1.0, 1.0, size)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return (xx**2 + yy**2) <= 0.92**2


def generate_single_wafer(
    defect_type: str,
    size: int = DEFAULT_MAP_SIZE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a single synthetic wafer map with recognizable geometry."""
    if rng is None:
        rng = np.random.default_rng()

    coords = np.linspace(-1.0, 1.0, size)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx**2 + yy**2)
    mask = rr <= 0.92

    wafer = np.full((size, size), PIXEL_EMPTY, dtype=np.uint8)
    wafer[mask] = PIXEL_PASS

    # Light background random noise on all wafers
    noise_prob = rng.uniform(0.005, 0.025)
    noise = (rng.random((size, size)) < noise_prob) & mask
    wafer[noise] = PIXEL_FAIL

    if defect_type == "Center":
        cx, cy = rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)
        radius = rng.uniform(0.22, 0.36)
        region = (((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2) & mask
        wafer[region & (rng.random((size, size)) < 0.78)] = PIXEL_FAIL

    elif defect_type == "Donut":
        r_inner = rng.uniform(0.28, 0.38)
        r_outer = r_inner + rng.uniform(0.16, 0.24)
        region = (rr >= r_inner) & (rr <= r_outer) & mask
        wafer[region & (rng.random((size, size)) < 0.75)] = PIXEL_FAIL

    elif defect_type == "Edge-Loc":
        angle = rng.uniform(0, 2 * np.pi)
        cx, cy = 0.72 * np.cos(angle), 0.72 * np.sin(angle)
        radius = rng.uniform(0.20, 0.30)
        region = (((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2) & mask
        wafer[region & (rng.random((size, size)) < 0.78)] = PIXEL_FAIL

    elif defect_type == "Edge-Ring":
        r_inner = rng.uniform(0.68, 0.78)
        region = (rr >= r_inner) & mask
        wafer[region & (rng.random((size, size)) < 0.75)] = PIXEL_FAIL

    elif defect_type == "Loc":
        cx, cy = rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45)
        rx, ry = rng.uniform(0.15, 0.26), rng.uniform(0.15, 0.26)
        region = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0) & mask
        wafer[region & (rng.random((size, size)) < 0.80)] = PIXEL_FAIL

    elif defect_type == "Random":
        prob = rng.uniform(0.18, 0.32)
        wafer[(rng.random((size, size)) < prob) & mask] = PIXEL_FAIL

    elif defect_type == "Scratch":
        angle = rng.uniform(0, np.pi)
        offset = rng.uniform(-0.25, 0.25)
        dist = np.abs(np.cos(angle) * yy - np.sin(angle) * xx - offset)
        width = rng.uniform(0.04, 0.08)
        region = (dist <= width) & mask
        wafer[region & (rng.random((size, size)) < 0.88)] = PIXEL_FAIL

    elif defect_type == "Near-full":
        prob = rng.uniform(0.75, 0.92)
        wafer[(rng.random((size, size)) < prob) & mask] = PIXEL_FAIL

    elif defect_type == "none":
        pass  # keep only light background noise

    else:
        raise ValueError(f"Unknown defect_type: {defect_type}")

    return wafer


def generate_synthetic_dataset(
    samples_per_class: int | dict[str, int] = 150,
    size: int = DEFAULT_MAP_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic wafer map dataset.

    Args:
        samples_per_class: Uniform count per class, or dict mapping class name -> count.
        size: Height/width of each square wafer map.
        seed: Random seed for reproducibility.

    Returns:
        X: uint8 array of shape (N, size, size)
        y: int64 array of shape (N,)
    """
    rng = np.random.default_rng(seed)
    wafer_list: list[np.ndarray] = []
    label_list: list[int] = []

    for name in CLASS_NAMES:
        count = (
            samples_per_class[name]
            if isinstance(samples_per_class, dict)
            else samples_per_class
        )
        label_id = LABEL_TO_ID[name]
        for _ in range(count):
            wafer_list.append(generate_single_wafer(name, size=size, rng=rng))
            label_list.append(label_id)

    X = np.stack(wafer_list, axis=0)
    y = np.array(label_list, dtype=np.int64)

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


if __name__ == "__main__":
    X, y = generate_synthetic_dataset(samples_per_class=120, size=DEFAULT_MAP_SIZE)
    counts = Counter(y.tolist())
    print(f"Generated synthetic dataset: X={X.shape}, dtype={X.dtype}, y={y.shape}")
    print("Class distribution:")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  [{idx}] {name:<10s}: {counts[idx]}")
