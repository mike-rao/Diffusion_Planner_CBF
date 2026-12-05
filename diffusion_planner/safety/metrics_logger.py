"""
Week-5 safety metrics logger (side-effect free).

Logs per planner call (JSONL) and per-scenario summaries:
  - intervention_frequency: fraction of filter horizon steps with |a* - a_nom| > eps
  - trajectory_deviation: ADE/FDE between nominal ego traj and CBF-corrected traj
  - minimum_separation: min capsule surface gap to any neighbor (meters)
  - runtime: wall-clock seconds, split into diffusion vs filter

Enable/disable via env:
  PC_DIFFUSER_METRICS=0          # disable
  PC_DIFFUSER_METRICS_DIR=/path  # output directory (default: <PROJECT_ROOT>/metrics_logs)
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from diffusion_planner import PROJECT_ROOT
from diffusion_planner.safety.mpc_cbf.vehicle_params import (
    EGO_LENGTH,
    EGO_WIDTH,
    REAR_AXLE_TO_CENTER,
)

_ACCEL_EPS = 1e-3  # m/s^2 — treat smaller |a*-a_nom| as no intervention


def _segment_distance_sq(p1, p2, q1, q2) -> float:
    """Squared distance between two 2D line segments (numpy)."""
    u = p2 - p1
    v = q2 - q1
    w = p1 - q1
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    eps = 1e-10
    denom = a * c - b * b + eps
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    s = max(0.0, min(1.0, s))
    t = (b * s + e) / (c + eps)
    t = max(0.0, min(1.0, t))
    s = (b * t - d) / (a + eps)
    s = max(0.0, min(1.0, s))
    diff = (p1 + s * u) - (q1 + t * v)
    return float(np.dot(diff, diff))


def capsule_gap(
    ego_xyh,
    nbr_xyh,
    ego_length=EGO_LENGTH,
    ego_width=EGO_WIDTH,
    nbr_length=EGO_LENGTH,
    nbr_width=EGO_WIDTH,
    ego_from_rear=True,
) -> float:
    """Surface-to-surface capsule gap (positive = separated).

    ego_xyh / nbr_xyh: (x, y, heading). Ego pose is rear-axle by default
    (nuPlan / diffusion-planner convention); neighbors are geometric centers.
    """
    ex, ey, eh = ego_xyh
    if ego_from_rear:
        ex = ex + REAR_AXLE_TO_CENTER * np.cos(eh)
        ey = ey + REAR_AXLE_TO_CENTER * np.sin(eh)

    e_hs, e_r = ego_length / 2.0, ego_width / 2.0
    n_hs, n_r = nbr_length / 2.0, nbr_width / 2.0
    ce, se = np.cos(eh), np.sin(eh)
    p1 = np.array([ex - e_hs * ce, ey - e_hs * se])
    p2 = np.array([ex + e_hs * ce, ey + e_hs * se])

    nx, ny, nh = nbr_xyh
    cn, sn = np.cos(nh), np.sin(nh)
    q1 = np.array([nx - n_hs * cn, ny - n_hs * sn])
    q2 = np.array([nx + n_hs * cn, ny + n_hs * sn])
    return float(np.sqrt(_segment_distance_sq(p1, p2, q1, q2) + 1e-10) - e_r - n_r)


def min_capsule_separation_traj(
    trajs: np.ndarray,
    nei_sizes: Optional[List] = None,
) -> float:
    """Min capsule gap over ego+neighbor planned trajectories.

    trajs: [P, H, 4] with (x, y, cos, sin); index 0 = ego.
    nei_sizes: optional list of (length, width) for neighbors.
    """
    P, H, _ = trajs.shape
    if P < 2:
        return float("inf")
    min_gap = float("inf")
    for k in range(H):
        eh = float(np.arctan2(trajs[0, k, 3], trajs[0, k, 2]))
        ego = (float(trajs[0, k, 0]), float(trajs[0, k, 1]), eh)
        for m in range(1, P):
            if nei_sizes is not None and (m - 1) < len(nei_sizes):
                nl, nw = nei_sizes[m - 1]
            else:
                nl, nw = EGO_LENGTH, EGO_WIDTH
            nh = float(np.arctan2(trajs[m, k, 3], trajs[m, k, 2]))
            nbr = (float(trajs[m, k, 0]), float(trajs[m, k, 1]), nh)
            gap = capsule_gap(ego, nbr, nbr_length=float(nl), nbr_width=float(nw))
            if gap < min_gap:
                min_gap = gap
    return min_gap


def ego_traj_deviation(nominal: np.ndarray, corrected: np.ndarray) -> Dict[str, float]:
    """ADE / FDE between ego trajectories in (x, y, cos, sin) form [H, 4]."""
    nom = np.asarray(nominal)[..., :2]
    cor = np.asarray(corrected)[..., :2]
    d = np.linalg.norm(nom - cor, axis=-1)
    return {
        "traj_deviation_ade_m": float(np.mean(d)),
        "traj_deviation_fde_m": float(d[-1]) if len(d) else 0.0,
        "traj_deviation_max_m": float(np.max(d)) if len(d) else 0.0,
    }


@dataclass
class _CallAccum:
    """Accumulators for one planner call."""
    intervention_steps: int = 0
    intervention_total: int = 0
    first_step_intervened: bool = False
    min_separation_m: float = float("inf")
    traj_deviation_ade_m: float = 0.0
    traj_deviation_fde_m: float = 0.0
    traj_deviation_max_m: float = 0.0
    filter_time_s: float = 0.0
    cbf_applications: int = 0
    saw_filter: bool = False


@dataclass
class _ScenarioAccum:
    token: str = ""
    method: str = ""
    n_calls: int = 0
    intervention_steps: int = 0
    intervention_total: int = 0
    first_step_intervened_calls: int = 0
    min_separation_m: float = float("inf")
    traj_dev_ade_sum: float = 0.0
    traj_dev_fde_sum: float = 0.0
    runtime_total_s: float = 0.0
    runtime_diffusion_s: float = 0.0
    runtime_filter_s: float = 0.0
    call_records: List[Dict[str, Any]] = field(default_factory=list)


class SafetyMetricsLogger:
    def __init__(self, out_dir: Optional[Path] = None, enabled: Optional[bool] = None):
        if enabled is None:
            enabled = os.environ.get("PC_DIFFUSER_METRICS", "1") != "0"
        self.enabled = enabled
        if out_dir is None:
            out_dir = Path(os.environ.get(
                "PC_DIFFUSER_METRICS_DIR",
                str(Path(PROJECT_ROOT) / "metrics_logs"),
            ))
        self.out_dir = Path(out_dir)
        self._lock = threading.Lock()
        self._method = "unknown"
        self._token = "unknown"
        self._sim_step = 0
        self._call: Optional[_CallAccum] = None
        self._call_t0: Optional[float] = None
        self._scenario: Optional[_ScenarioAccum] = None
        self._files_ready = False

        if self.enabled:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._calls_path = self.out_dir / "planner_calls.jsonl"
            self._summary_path = self.out_dir / "scenario_summaries.jsonl"

    def _ensure_files(self):
        if not self._files_ready and self.enabled:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._files_ready = True

    def set_method(self, method: str):
        if method:
            self._method = method

    def begin_scenario(self, token: str, method: Optional[str] = None):
        if not self.enabled:
            return
        with self._lock:
            if self._scenario is not None and self._scenario.token and self._scenario.token != token:
                self._flush_scenario_locked()
            if method:
                self._method = method
            self._token = token or "unknown"
            self._sim_step = 0
            self._scenario = _ScenarioAccum(token=self._token, method=self._method)

    def begin_planner_call(self, sim_step: Optional[int] = None):
        if not self.enabled:
            return
        with self._lock:
            if sim_step is not None:
                self._sim_step = sim_step
            self._call = _CallAccum()
            self._call_t0 = time.perf_counter()

    def record_filter_horizon_step(
        self,
        a_des: float,
        a_opt: float,
        min_gap: Optional[float] = None,
        is_first_horizon_step: bool = False,
    ):
        """Called once per LQR-CBF horizon step."""
        if not self.enabled or self._call is None:
            return
        with self._lock:
            c = self._call
            c.saw_filter = True
            c.intervention_total += 1
            intervened = abs(float(a_opt) - float(a_des)) > _ACCEL_EPS
            if intervened:
                c.intervention_steps += 1
            if is_first_horizon_step and intervened:
                c.first_step_intervened = True
            if min_gap is not None and np.isfinite(min_gap):
                c.min_separation_m = min(c.min_separation_m, float(min_gap))

    def record_cbf_application(
        self,
        nominal_ego: np.ndarray,
        corrected_ego: np.ndarray,
        filter_time_s: float,
        min_separation_m: Optional[float] = None,
    ):
        """Called after each apply_cbf (may be multiple times per planner call)."""
        if not self.enabled or self._call is None:
            return
        with self._lock:
            c = self._call
            c.saw_filter = True
            c.cbf_applications += 1
            c.filter_time_s += float(filter_time_s)
            dev = ego_traj_deviation(nominal_ego, corrected_ego)
            # Keep the last (final denoising step) deviation as the call's value.
            c.traj_deviation_ade_m = dev["traj_deviation_ade_m"]
            c.traj_deviation_fde_m = dev["traj_deviation_fde_m"]
            c.traj_deviation_max_m = dev["traj_deviation_max_m"]
            if min_separation_m is not None and np.isfinite(min_separation_m):
                c.min_separation_m = min(c.min_separation_m, float(min_separation_m))

    def record_planned_min_separation(self, min_separation_m: float):
        """For methods without CBF: min gap on the planned trajectories."""
        if not self.enabled or self._call is None:
            return
        if not np.isfinite(min_separation_m):
            return
        with self._lock:
            self._call.min_separation_m = min(
                self._call.min_separation_m, float(min_separation_m)
            )

    def add_filter_time(self, dt_s: float):
        if not self.enabled or self._call is None:
            return
        with self._lock:
            self._call.filter_time_s += float(dt_s)
            self._call.saw_filter = True

    def end_planner_call(self) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        with self._lock:
            if self._call is None or self._call_t0 is None:
                return None
            total = time.perf_counter() - self._call_t0
            c = self._call
            filter_s = c.filter_time_s
            # Diffusion ≈ remainder of the planner forward (includes preprocess).
            diffusion_s = max(0.0, total - filter_s)
            interven_rate = (
                c.intervention_steps / c.intervention_total
                if c.intervention_total > 0
                else 0.0
            )
            min_sep = (
                None if not np.isfinite(c.min_separation_m) else c.min_separation_m
            )
            record = {
                "type": "planner_call",
                "scenario_token": self._token,
                "method": self._method,
                "sim_step": self._sim_step,
                "filter_enabled": c.saw_filter,
                "cbf_applications": c.cbf_applications,
                "intervention_steps": c.intervention_steps,
                "intervention_horizon_steps": c.intervention_total,
                "intervention_frequency": interven_rate,
                "first_step_intervened": bool(c.first_step_intervened),
                "traj_deviation_ade_m": c.traj_deviation_ade_m,
                "traj_deviation_fde_m": c.traj_deviation_fde_m,
                "traj_deviation_max_m": c.traj_deviation_max_m,
                "min_separation_m": min_sep,
                "runtime_total_s": total,
                "runtime_diffusion_s": diffusion_s,
                "runtime_filter_s": filter_s,
            }
            self._append_jsonl(self._calls_path, record)

            if self._scenario is None:
                self._scenario = _ScenarioAccum(token=self._token, method=self._method)
            s = self._scenario
            s.n_calls += 1
            s.intervention_steps += c.intervention_steps
            s.intervention_total += c.intervention_total
            if c.first_step_intervened:
                s.first_step_intervened_calls += 1
            if min_sep is not None:
                s.min_separation_m = min(s.min_separation_m, min_sep)
            s.traj_dev_ade_sum += c.traj_deviation_ade_m
            s.traj_dev_fde_sum += c.traj_deviation_fde_m
            s.runtime_total_s += total
            s.runtime_diffusion_s += diffusion_s
            s.runtime_filter_s += filter_s
            s.call_records.append(record)

            self._sim_step += 1
            self._call = None
            self._call_t0 = None
            return record

    def end_scenario(self):
        if not self.enabled:
            return
        with self._lock:
            self._flush_scenario_locked()

    def _flush_scenario_locked(self):
        s = self._scenario
        if s is None or s.n_calls == 0:
            self._scenario = None
            return
        n = s.n_calls
        summary = {
            "type": "scenario_summary",
            "scenario_token": s.token,
            "method": s.method,
            "n_planner_calls": n,
            "intervention_frequency": (
                s.intervention_steps / s.intervention_total
                if s.intervention_total > 0
                else 0.0
            ),
            "first_step_intervention_rate": s.first_step_intervened_calls / n,
            "traj_deviation_ade_m_mean": s.traj_dev_ade_sum / n,
            "traj_deviation_fde_m_mean": s.traj_dev_fde_sum / n,
            "min_separation_m": (
                None if not np.isfinite(s.min_separation_m) else s.min_separation_m
            ),
            "runtime_total_s_mean": s.runtime_total_s / n,
            "runtime_diffusion_s_mean": s.runtime_diffusion_s / n,
            "runtime_filter_s_mean": s.runtime_filter_s / n,
            "runtime_total_s_sum": s.runtime_total_s,
            "runtime_filter_s_sum": s.runtime_filter_s,
        }
        self._append_jsonl(self._summary_path, summary)
        self._scenario = None

    def _append_jsonl(self, path: Path, obj: Dict[str, Any]):
        self._ensure_files()
        with open(path, "a") as f:
            f.write(json.dumps(obj) + "\n")


_LOGGER: Optional[SafetyMetricsLogger] = None
_LOGGER_LOCK = threading.Lock()


def get_metrics_logger() -> SafetyMetricsLogger:
    global _LOGGER
    with _LOGGER_LOCK:
        if _LOGGER is None:
            _LOGGER = SafetyMetricsLogger()
        return _LOGGER
