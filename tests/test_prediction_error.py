"""Unit tests for the prediction-error module."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Allow running without editable install
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_planner.safety.uncertainty import (
    PredictionErrorConfig,
    PredictionErrorModel,
    get_preset,
    perturb_neighbor_trajectories,
)


def _fake_traj(P=4, H=20, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros((P, H, 4), dtype=np.float64)
    for p in range(P):
        # Straight-ish motion along +x with slight lateral offset per agent
        t = np.arange(H) * 0.1
        x[p, :, 0] = t * (8.0 + 0.5 * p)
        x[p, :, 1] = 1.5 * p + 0.05 * np.sin(t)
        yaw = 0.02 * p
        x[p, :, 2] = np.cos(yaw)
        x[p, :, 3] = np.sin(yaw)
    # sprinkle noise so tests aren't on degenerate geometry
    x[..., :2] += 0.01 * rng.normal(size=x[..., :2].shape)
    return x


def test_zero_preset_is_identity():
    x = _fake_traj()
    y = perturb_neighbor_trajectories(x, "zero", seed=0)
    np.testing.assert_allclose(y, x)


def test_ego_never_perturbed_by_default():
    x = _fake_traj()
    y = perturb_neighbor_trajectories(x, "high", seed=7)
    np.testing.assert_allclose(y[0], x[0])
    # At least one neighbor should move under high uncertainty
    assert np.linalg.norm(y[1:, :, :2] - x[1:, :, :2]) > 1e-3


def test_shape_and_heading_unit():
    x = _fake_traj(P=5, H=16)
    y = perturb_neighbor_trajectories(x, "medium", seed=3)
    assert y.shape == x.shape
    norms = np.linalg.norm(y[..., 2:4], axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_batch_support():
    x = _fake_traj()
    xb = np.stack([x, x], axis=0)
    yb = perturb_neighbor_trajectories(xb, "low", seed=2)
    assert yb.shape == xb.shape
    np.testing.assert_allclose(yb[0, 0], xb[0, 0])  # ego


def test_reproducible_with_seed():
    x = _fake_traj()
    y1 = perturb_neighbor_trajectories(x, "medium", seed=42)
    y2 = perturb_neighbor_trajectories(x, "medium", seed=42)
    y3 = perturb_neighbor_trajectories(x, "medium", seed=43)
    np.testing.assert_allclose(y1, y2)
    assert np.linalg.norm(y1 - y3) > 1e-6


def test_presets_monotone_dispersion():
    """Higher presets should move neighbors farther on average (same seed)."""
    x = _fake_traj(P=6, H=30)
    disp = {}
    for name in ("low", "medium", "high"):
        y = perturb_neighbor_trajectories(x, name, seed=0)
        disp[name] = float(np.mean(np.linalg.norm(y[1:, :, :2] - x[1:, :, :2], axis=-1)))
    assert disp["low"] < disp["medium"] < disp["high"]


def test_temporal_correlation_of_accel():
    """AR(1) accel errors should be positively autocorrelated vs white noise."""
    cfg = get_preset("medium", seed=0)
    model = PredictionErrorModel(cfg)
    a_lon, _, _, _, _, _ = model.sample_body_errors(200)
    # lag-1 autocorrelation
    a = a_lon - a_lon.mean()
    ac1 = float(np.dot(a[1:], a[:-1]) / np.dot(a, a))
    assert ac1 > 0.5  # rho=0.92 → strong correlation


def test_agent_mask():
    x = _fake_traj(P=4, H=10)
    mask = np.array([False, True, False, False])
    y = perturb_neighbor_trajectories(x, "high", seed=1, agent_mask=mask)
    np.testing.assert_allclose(y[0], x[0])
    np.testing.assert_allclose(y[2], x[2])
    np.testing.assert_allclose(y[3], x[3])
    assert np.linalg.norm(y[1, :, :2] - x[1, :, :2]) > 1e-3


def test_get_preset_unknown():
    with pytest.raises(KeyError):
        get_preset("not_a_preset")


def test_config_copy_independent():
    cfg = get_preset("low", seed=1)
    cfg2 = cfg.copy()
    cfg2.sigma_a_lon = 99.0
    assert cfg.sigma_a_lon != 99.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
