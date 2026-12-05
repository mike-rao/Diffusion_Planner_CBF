"""Reproducible uncertainty intensity presets for PredictionErrorConfig.

Presets scale AR(1) acceleration innovations and optional residual noise.
Values are in SI units (m, m/s, m/s^2) in each agent's body frame
(longitudinal along heading, lateral to the left).
"""

from __future__ import annotations

from typing import Dict

from diffusion_planner.safety.uncertainty.prediction_error import PredictionErrorConfig

# Shared temporal correlation (accel AR(1)). Higher => smoother, longer-lived errors.
_RHO = 0.92
_DT = 0.1


def _preset(
    name: str,
    sigma_a_lon: float,
    sigma_a_lat: float,
    sigma_v_lon: float = 0.0,
    sigma_v_lat: float = 0.0,
    sigma_p_lon: float = 0.0,
    sigma_p_lat: float = 0.0,
    seed: int = 0,
) -> PredictionErrorConfig:
    return PredictionErrorConfig(
        name=name,
        seed=seed,
        dt=_DT,
        rho_accel=_RHO,
        sigma_a_lon=sigma_a_lon,
        sigma_a_lat=sigma_a_lat,
        sigma_v_lon=sigma_v_lon,
        sigma_v_lat=sigma_v_lat,
        sigma_p_lon=sigma_p_lon,
        sigma_p_lat=sigma_p_lat,
        integrate_kinematics=True,
        perturb_ego=False,
    )


PRESETS: Dict[str, PredictionErrorConfig] = {
    # Control: identity map
    "zero": _preset("zero", 0.0, 0.0),
    # Mild misprediction (~ comfort-band accel noise)
    "low": _preset(
        "low",
        sigma_a_lon=0.3,
        sigma_a_lat=0.15,
        sigma_v_lon=0.05,
        sigma_v_lat=0.03,
        sigma_p_lon=0.02,
        sigma_p_lat=0.02,
    ),
    # Typical open-loop prediction residual magnitude
    "medium": _preset(
        "medium",
        sigma_a_lon=0.8,
        sigma_a_lat=0.4,
        sigma_v_lon=0.15,
        sigma_v_lat=0.10,
        sigma_p_lon=0.05,
        sigma_p_lat=0.05,
    ),
    # Aggressive / poorly calibrated predictor
    "high": _preset(
        "high",
        sigma_a_lon=1.8,
        sigma_a_lat=0.9,
        sigma_v_lon=0.35,
        sigma_v_lat=0.25,
        sigma_p_lon=0.12,
        sigma_p_lat=0.12,
    ),
}


def get_preset(name: str, seed: int = 0) -> PredictionErrorConfig:
    """Return a copy of a named preset with the given RNG seed."""
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}. Choose from {sorted(PRESETS)}")
    cfg = PRESETS[name].copy()
    cfg.seed = int(seed)
    return cfg
