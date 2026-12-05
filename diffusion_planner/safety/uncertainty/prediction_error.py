"""
Temporally correlated prediction-error model for surrounding-agent futures.

Errors are generated in each agent's body frame (longitudinal / lateral),
optionally integrated from acceleration → velocity → position so that
kinematics stay consistent, then rotated into world (x, y).

Ego (agent index 0) is never modified unless ``perturb_ego=True``.

Trajectory layout matches PC-Diffuser: ``(..., H, 4)`` with
``(x, y, cos(yaw), sin(yaw))``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple, Union

import numpy as np


Array = np.ndarray


@dataclass
class PredictionErrorConfig:
    """Configuration for :class:`PredictionErrorModel`."""

    name: str = "custom"
    seed: int = 0
    dt: float = 0.1

    # AR(1) coefficient for body-frame acceleration errors in [-1, 1].
    rho_accel: float = 0.9

    # Stationary std of acceleration innovations (m/s^2).
    sigma_a_lon: float = 0.0
    sigma_a_lat: float = 0.0

    # Extra white (per-step) velocity residual after integration (m/s).
    sigma_v_lon: float = 0.0
    sigma_v_lat: float = 0.0

    # Extra white (per-step) position residual after integration (m).
    sigma_p_lon: float = 0.0
    sigma_p_lat: float = 0.0

    # If True, a → v → p via discrete integration; else treat a/v/p noises independently.
    integrate_kinematics: bool = True

    # Never touch agent 0 (ego) by default.
    perturb_ego: bool = False

    def copy(self) -> "PredictionErrorConfig":
        return replace(self)

    @property
    def is_zero(self) -> bool:
        return (
            self.sigma_a_lon == 0.0
            and self.sigma_a_lat == 0.0
            and self.sigma_v_lon == 0.0
            and self.sigma_v_lat == 0.0
            and self.sigma_p_lon == 0.0
            and self.sigma_p_lat == 0.0
        )


class PredictionErrorModel:
    """Reusable neighbor-trajectory perturbation model."""

    def __init__(self, config: PredictionErrorConfig):
        self.config = config
        self._rng = np.random.default_rng(config.seed)

    def reseed(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.config.seed = int(seed)
        self._rng = np.random.default_rng(self.config.seed)

    def _ar1(self, n_steps: int, rho: float, sigma: float) -> Array:
        """Generate a length-``n_steps`` AR(1) sequence with stationary variance sigma^2."""
        if sigma <= 0.0 or n_steps <= 0:
            return np.zeros(n_steps, dtype=np.float64)
        innov = sigma * np.sqrt(max(0.0, 1.0 - rho * rho))
        x = np.zeros(n_steps, dtype=np.float64)
        x[0] = self._rng.normal(0.0, sigma)
        for k in range(1, n_steps):
            x[k] = rho * x[k - 1] + self._rng.normal(0.0, innov)
        return x

    def sample_body_errors(self, n_steps: int) -> Tuple[Array, Array, Array, Array, Array, Array]:
        """Sample lon/lat accel, vel, pos error sequences of length ``n_steps``.

        Returns:
            a_lon, a_lat, v_lon, v_lat, p_lon, p_lat  (each shape [H])
        """
        cfg = self.config
        dt = float(cfg.dt)
        a_lon = self._ar1(n_steps, cfg.rho_accel, cfg.sigma_a_lon)
        a_lat = self._ar1(n_steps, cfg.rho_accel, cfg.sigma_a_lat)

        v_lon = np.zeros(n_steps, dtype=np.float64)
        v_lat = np.zeros(n_steps, dtype=np.float64)
        p_lon = np.zeros(n_steps, dtype=np.float64)
        p_lat = np.zeros(n_steps, dtype=np.float64)

        if cfg.integrate_kinematics:
            for k in range(n_steps):
                if k == 0:
                    v_lon[k] = a_lon[k] * dt
                    v_lat[k] = a_lat[k] * dt
                else:
                    v_lon[k] = v_lon[k - 1] + a_lon[k] * dt
                    v_lat[k] = v_lat[k - 1] + a_lat[k] * dt
                if k == 0:
                    p_lon[k] = v_lon[k] * dt
                    p_lat[k] = v_lat[k] * dt
                else:
                    # Trapezoidal-ish: use current vel after accel update
                    p_lon[k] = p_lon[k - 1] + v_lon[k] * dt
                    p_lat[k] = p_lat[k - 1] + v_lat[k] * dt
        else:
            v_lon = self._ar1(n_steps, cfg.rho_accel, cfg.sigma_v_lon)
            v_lat = self._ar1(n_steps, cfg.rho_accel, cfg.sigma_v_lat)
            p_lon = self._ar1(n_steps, cfg.rho_accel, cfg.sigma_p_lon)
            p_lat = self._ar1(n_steps, cfg.rho_accel, cfg.sigma_p_lat)

        # Optional residual white noise on v/p (model mismatch beyond double integrator)
        if cfg.sigma_v_lon > 0:
            v_lon = v_lon + self._rng.normal(0.0, cfg.sigma_v_lon, size=n_steps)
        if cfg.sigma_v_lat > 0:
            v_lat = v_lat + self._rng.normal(0.0, cfg.sigma_v_lat, size=n_steps)
        if cfg.sigma_p_lon > 0:
            p_lon = p_lon + self._rng.normal(0.0, cfg.sigma_p_lon, size=n_steps)
        if cfg.sigma_p_lat > 0:
            p_lat = p_lat + self._rng.normal(0.0, cfg.sigma_p_lat, size=n_steps)

        return a_lon, a_lat, v_lon, v_lat, p_lon, p_lat

    def perturb_agent_trajectory(self, traj: Array) -> Array:
        """Perturb one agent trajectory ``[H, 4]`` → ``[H, 4]``."""
        traj = np.asarray(traj, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[-1] != 4:
            raise ValueError(f"Expected [H,4] trajectory, got {traj.shape}")
        if self.config.is_zero:
            return traj.copy()

        H = traj.shape[0]
        out = traj.copy()
        _, _, _, _, p_lon, p_lat = self.sample_body_errors(H)

        cos_h = traj[:, 2]
        sin_h = traj[:, 3]
        # Body → world: lon along heading, lat to the left
        dx = p_lon * cos_h - p_lat * sin_h
        dy = p_lon * sin_h + p_lat * cos_h
        out[:, 0] = traj[:, 0] + dx
        out[:, 1] = traj[:, 1] + dy
        # Keep heading; re-normalize for numerical safety
        n = np.linalg.norm(out[:, 2:4], axis=-1, keepdims=True)
        n = np.maximum(n, 1e-8)
        out[:, 2:4] = out[:, 2:4] / n
        return out

    def perturb(
        self,
        trajectories: Array,
        agent_mask: Optional[Array] = None,
    ) -> Array:
        """Perturb neighbor trajectories.

        Args:
            trajectories: ``[P, H, 4]`` or ``[B, P, H, 4]``.
            agent_mask: optional bool mask over agents ``[P]`` or ``[B, P]``.
                True = perturb. If None, perturb all agents except ego (index 0)
                unless ``perturb_ego`` is set.

        Returns:
            Perturbed array with the same shape (copy; input is not modified).
        """
        x = np.asarray(trajectories, dtype=np.float64)
        if x.ndim == 3:
            return self._perturb_P(x, agent_mask)
        if x.ndim == 4:
            B = x.shape[0]
            out = np.empty_like(x)
            for b in range(B):
                mask_b = None if agent_mask is None else np.asarray(agent_mask)[b]
                out[b] = self._perturb_P(x[b], mask_b)
            return out
        raise ValueError(f"Expected [P,H,4] or [B,P,H,4], got {x.shape}")

    def _perturb_P(self, x: Array, agent_mask: Optional[Array]) -> Array:
        P, H, D = x.shape
        if D != 4:
            raise ValueError(f"Last dim must be 4, got {D}")
        out = x.copy()
        if self.config.is_zero:
            return out

        if agent_mask is None:
            mask = np.ones(P, dtype=bool)
            if not self.config.perturb_ego:
                mask[0] = False
        else:
            mask = np.asarray(agent_mask, dtype=bool).reshape(P)

        for p in range(P):
            if not mask[p]:
                continue
            out[p] = self.perturb_agent_trajectory(x[p])
        return out


def perturb_neighbor_trajectories(
    trajectories: Array,
    config: Union[PredictionErrorConfig, str],
    seed: Optional[int] = None,
    agent_mask: Optional[Array] = None,
) -> Array:
    """Convenience wrapper: perturb with a config or preset name."""
    if isinstance(config, str):
        from diffusion_planner.safety.uncertainty.presets import get_preset
        cfg = get_preset(config, seed=seed if seed is not None else 0)
    else:
        cfg = config.copy()
        if seed is not None:
            cfg.seed = int(seed)
    return PredictionErrorModel(cfg).perturb(trajectories, agent_mask=agent_mask)
