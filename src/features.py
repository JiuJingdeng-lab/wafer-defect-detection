"""Domain-specific feature extraction for wafer maps.

Extracts compact geometric, radial-ring, and density features so tree-based
models (e.g., LightGBM) can classify wafer defect patterns effectively.
"""

from __future__ import annotations

import numpy as np

from .config import PIXEL_EMPTY, PIXEL_FAIL


def extract_wafer_features(wafer: np.ndarray) -> np.ndarray:
    """Extract a 1D feature vector from a single 2D wafer map.

    Features include:
      - Overall fail density
      - Radial ring fail densities (5 concentric rings from center to edge)
      - Angular sector fail densities (8 sectors around the wafer) + std/max
      - Spatial moments of failing dies (mean radius, std radius, centroid offset)
      - Horizontal/vertical/diagonal projection peak ratios (helps Scratch)
    """
    h, w = wafer.shape
    coords_y = np.linspace(-1.0, 1.0, h)
    coords_x = np.linspace(-1.0, 1.0, w)
    yy, xx = np.meshgrid(coords_y, coords_x, indexing="ij")
    rr = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx)  # [-pi, pi]

    valid = wafer != PIXEL_EMPTY
    fail = wafer == PIXEL_FAIL
    valid_count = max(int(valid.sum()), 1)
    fail_count = int(fail.sum())

    features: list[float] = []

    # 1. Global fail density
    overall_density = fail_count / valid_count
    features.append(overall_density)

    # 2. Concentric radial ring fail densities (5 rings)
    ring_edges = np.linspace(0.0, 0.95, 6)
    ring_densities: list[float] = []
    for r0, r1 in zip(ring_edges[:-1], ring_edges[1:]):
        ring_mask = valid & (rr >= r0) & (rr < r1)
        denom = int(ring_mask.sum())
        d = float((fail & ring_mask).sum() / denom) if denom > 0 else 0.0
        ring_densities.append(d)
    features.extend(ring_densities)
    # Center vs edge contrast
    features.append(ring_densities[0] - ring_densities[-1])
    features.append(float(np.std(ring_densities)))

    # 3. Angular sector fail densities (8 sectors)
    sector_edges = np.linspace(-np.pi, np.pi, 9)
    sector_densities: list[float] = []
    for a0, a1 in zip(sector_edges[:-1], sector_edges[1:]):
        sec_mask = valid & (theta >= a0) & (theta < a1)
        denom = int(sec_mask.sum())
        d = float((fail & sec_mask).sum() / denom) if denom > 0 else 0.0
        sector_densities.append(d)
    features.extend(sector_densities)
    features.append(float(np.std(sector_densities)))
    features.append(float(np.max(sector_densities) - np.min(sector_densities)))

    # 4. Spatial statistics of failing dies
    if fail_count > 0:
        fx = xx[fail]
        fy = yy[fail]
        fr = rr[fail]
        mean_r = float(np.mean(fr))
        std_r = float(np.std(fr))
        centroid_dist = float(np.sqrt(np.mean(fx) ** 2 + np.mean(fy) ** 2))
        spread_x = float(np.std(fx))
        spread_y = float(np.std(fy))
        # Covariance eigenvalue ratio (captures elongated Scratch patterns)
        if fail_count >= 2:
            cov = np.cov(fx, fy)
            eigvals = np.linalg.eigvalsh(cov)
            elongation = float(eigvals[-1] / (eigvals[0] + 1e-6))
        else:
            elongation = 1.0
    else:
        mean_r = std_r = centroid_dist = spread_x = spread_y = 0.0
        elongation = 1.0

    features.extend([mean_r, std_r, centroid_dist, spread_x, spread_y, elongation])

    # 5. Projection peak ratio (row / col max fail count normalized)
    row_max = float(fail.sum(axis=1).max() / max(w, 1))
    col_max = float(fail.sum(axis=0).max() / max(h, 1))
    features.extend([row_max, col_max, max(row_max, col_max)])

    return np.array(features, dtype=np.float32)


def extract_feature_matrix(X: np.ndarray) -> np.ndarray:
    """Convert a batch of wafer maps (N, H, W) into a feature matrix (N, F)."""
    return np.stack([extract_wafer_features(w) for w in X], axis=0)
