"""
Week-5 safety metrics logger (side-effect free).

Per planner call (JSONL) + per-scenario summaries.

Semantics:
  - null  = not applicable (no filter path for this method), OR missing/undefined
  - 0.0   = measured true zero (filter ran; metric applies)
  - filter_enabled=false ⇒ intervention / correction magnitude / traj deviation /
    critical agents / slack / solver failures / constraint violations are null.
  - min_separation_m still applies without a filter (planned capsule clearance).
  - runtime_filter_s is null when no filter; 0.0 only if filter ran with ~0 time.

Enable/disable via env:
  PC_DIFFUSER_METRICS=0
  PC_DIFFUSER_METRICS_DIR=/path   (default: <PROJECT_ROOT>/metrics_logs)
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from diffusion_planner import PROJECT_ROOT
from diffusion_planner.safety.mpc_cbf.vehicle_params import (
    EGO_LENGTH,
    EGO_WIDTH,
    REAR_AXLE_TO_CENTER,
)

_ACCEL_EPS = 1e-3  # m/s^2


def _segment_distance_sq(p1, p2, q1, q2) -> float:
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
    """Signed capsule surface gap (m). Positive = separated, negative = overlap."""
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
    """Min signed capsule gap over ego+neighbor planned trajectories [P,H,4]."""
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
    intervention_steps: int = 0
    intervention_total: int = 0
    first_step_intervened: bool = False
    correction_abs_sum: float = 0.0
    correction_abs_max: float = 0.0
    first_step_correction_abs: Optional[float] = None
    min_separation_m: float = float("inf")
    traj_deviation_ade_m: Optional[float] = None
    traj_deviation_fde_m: Optional[float] = None
    traj_deviation_max_m: Optional[float] = None
    filter_time_s: float = 0.0
    cbf_applications: int = 0
    saw_filter: bool = False
    # Filter diagnostics (LQR-CBF / MPC)
    n_critical_agents: Optional[int] = None
    critical_indices: Optional[List[int]] = None
    slack_steps: int = 0
    solver_failures: int = 0
    constraint_violations: int = 0  # horizon steps with h < 0 (penetration)
    has_accel_loop: bool = False  # True when LQR horizon steps were logged
    has_diagnostics: bool = False
    # Nearest-neighbor vs selective-CBF selection (robustness taxonomy)
    nearest_gap_steps: int = 0
    nearest_not_critical_steps: int = 0
    gap_neg_noncritical_steps: int = 0
    nearest_idx_at_min_gap: Optional[int] = None
    nearest_selected_at_min_gap: Optional[bool] = None
    min_gap_noncritical_m: float = float("inf")


@dataclass
class _ScenarioAccum:
    token: str = ""
    method: str = ""
    n_calls: int = 0
    n_filter_calls: int = 0
    intervention_steps: int = 0
    intervention_total: int = 0
    first_step_intervened_calls: int = 0
    correction_abs_sum: float = 0.0
    correction_abs_count: int = 0
    correction_abs_max: float = 0.0
    min_separation_m: float = float("inf")
    traj_dev_ade_sum: float = 0.0
    traj_dev_fde_sum: float = 0.0
    n_traj_dev: int = 0
    runtime_total_s: float = 0.0
    runtime_diffusion_s: float = 0.0
    runtime_filter_s: float = 0.0
    n_filter_runtime: int = 0
    critical_agents_sum: int = 0
    n_critical_logged: int = 0
    slack_steps_sum: int = 0
    solver_failures_sum: int = 0
    constraint_violations_sum: int = 0
    nearest_gap_steps_sum: int = 0
    nearest_not_critical_steps_sum: int = 0
    gap_neg_noncritical_steps_sum: int = 0
    nearest_miss_calls: int = 0  # calls where min-gap neighbor was not critical
    min_gap_noncritical_m: float = float("inf")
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
        slack_active: bool = False,
        solver_failed: bool = False,
        nearest_idx: Optional[int] = None,
        nearest_is_critical: Optional[bool] = None,
    ):
        """One LQR-CBF (or similar) horizon step."""
        if not self.enabled or self._call is None:
            return
        with self._lock:
            c = self._call
            c.saw_filter = True
            c.has_accel_loop = True
            c.has_diagnostics = True
            c.intervention_total += 1
            da = abs(float(a_opt) - float(a_des))
            c.correction_abs_sum += da
            c.correction_abs_max = max(c.correction_abs_max, da)
            intervened = da > _ACCEL_EPS
            if intervened:
                c.intervention_steps += 1
            if is_first_horizon_step:
                c.first_step_correction_abs = da
                if intervened:
                    c.first_step_intervened = True
            if min_gap is not None and np.isfinite(min_gap):
                gap = float(min_gap)
                if gap < c.min_separation_m:
                    c.min_separation_m = gap
                    if nearest_idx is not None:
                        c.nearest_idx_at_min_gap = int(nearest_idx)
                        if nearest_is_critical is not None:
                            c.nearest_selected_at_min_gap = bool(nearest_is_critical)
                if gap < 0.0:
                    c.constraint_violations += 1
                    if nearest_is_critical is False:
                        c.gap_neg_noncritical_steps += 1
                if nearest_idx is not None:
                    c.nearest_gap_steps += 1
                    if nearest_is_critical is False:
                        c.nearest_not_critical_steps += 1
                        c.min_gap_noncritical_m = min(c.min_gap_noncritical_m, gap)
            if slack_active:
                c.slack_steps += 1
            if solver_failed:
                c.solver_failures += 1

    def record_filter_diagnostics(
        self,
        n_critical_agents: Optional[int] = None,
        solver_failed: bool = False,
        slack_used: bool = False,
        critical_indices: Optional[List[int]] = None,
    ):
        """Call-level diagnostics (e.g. after MPC solve or LQR tracker return)."""
        if not self.enabled or self._call is None:
            return
        with self._lock:
            c = self._call
            c.saw_filter = True
            c.has_diagnostics = True
            if n_critical_agents is not None:
                c.n_critical_agents = int(n_critical_agents)
            if critical_indices is not None:
                c.critical_indices = [int(i) for i in critical_indices]
                if c.n_critical_agents is None:
                    c.n_critical_agents = len(c.critical_indices)
            if solver_failed:
                c.solver_failures += 1
            if slack_used:
                c.slack_steps += 1

    def record_cbf_application(
        self,
        nominal_ego: np.ndarray,
        corrected_ego: np.ndarray,
        filter_time_s: float,
        min_separation_m: Optional[float] = None,
    ):
        """After each apply_cbf (may run multiple times per planner call)."""
        if not self.enabled or self._call is None:
            return
        with self._lock:
            c = self._call
            c.saw_filter = True
            c.cbf_applications += 1
            c.filter_time_s += float(filter_time_s)
            dev = ego_traj_deviation(nominal_ego, corrected_ego)
            c.traj_deviation_ade_m = dev["traj_deviation_ade_m"]
            c.traj_deviation_fde_m = dev["traj_deviation_fde_m"]
            c.traj_deviation_max_m = dev["traj_deviation_max_m"]
            if min_separation_m is not None and np.isfinite(min_separation_m):
                c.min_separation_m = min(c.min_separation_m, float(min_separation_m))

    def record_planned_min_separation(self, min_separation_m: float):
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
            filter_on = c.saw_filter
            filter_s = c.filter_time_s if filter_on else None
            diffusion_s = (
                max(0.0, total - c.filter_time_s) if filter_on else total
            )
            min_sep = (
                None if not np.isfinite(c.min_separation_m) else c.min_separation_m
            )

            if filter_on and c.has_accel_loop and c.intervention_total > 0:
                interven_freq: Optional[float] = (
                    c.intervention_steps / c.intervention_total
                )
                corr_mean: Optional[float] = (
                    c.correction_abs_sum / c.intervention_total
                )
                corr_max: Optional[float] = c.correction_abs_max
                first_corr = c.first_step_correction_abs
                first_intervened: Optional[bool] = bool(c.first_step_intervened)
                interv_steps: Optional[int] = c.intervention_steps
                interv_total: Optional[int] = c.intervention_total
            else:
                # No accel-loop filter (vanilla / guidance / safe_diffuser / MPC-only)
                interven_freq = None
                corr_mean = None
                corr_max = None
                first_corr = None
                first_intervened = None
                interv_steps = None
                interv_total = None

            if filter_on:
                traj_ade = c.traj_deviation_ade_m
                traj_fde = c.traj_deviation_fde_m
                traj_max = c.traj_deviation_max_m
            else:
                traj_ade = traj_fde = traj_max = None

            if filter_on and c.has_diagnostics:
                n_crit = c.n_critical_agents  # may still be None (MPC)
                slack_steps = (
                    c.slack_steps if c.has_accel_loop else None
                )
                solver_failures = c.solver_failures
                constraint_violations = (
                    c.constraint_violations if c.has_accel_loop else None
                )
                critical_indices = c.critical_indices
                nearest_frac_miss = (
                    (c.nearest_not_critical_steps / c.nearest_gap_steps)
                    if c.nearest_gap_steps > 0
                    else None
                )
                nearest_idx_at_min = c.nearest_idx_at_min_gap
                nearest_sel_at_min = c.nearest_selected_at_min_gap
                gap_neg_noncrit = (
                    c.gap_neg_noncritical_steps if c.has_accel_loop else None
                )
                min_gap_noncrit = (
                    None
                    if not np.isfinite(c.min_gap_noncritical_m)
                    else float(c.min_gap_noncritical_m)
                )
            else:
                # No filter, or filter without diagnostics hooks
                n_crit = slack_steps = solver_failures = constraint_violations = None
                critical_indices = None
                nearest_frac_miss = None
                nearest_idx_at_min = None
                nearest_sel_at_min = None
                gap_neg_noncrit = None
                min_gap_noncrit = None

            record = {
                "type": "planner_call",
                "scenario_token": self._token,
                "method": self._method,
                "sim_step": self._sim_step,
                "filter_enabled": filter_on,
                "cbf_applications": c.cbf_applications if filter_on else None,
                # Intervention
                "intervention_steps": interv_steps,
                "intervention_horizon_steps": interv_total,
                "intervention_frequency": interven_freq,
                "first_step_intervened": first_intervened,
                "correction_magnitude_mean_mps2": corr_mean,
                "correction_magnitude_max_mps2": corr_max,
                "first_step_correction_abs_mps2": first_corr,
                # Trajectory deviation
                "traj_deviation_ade_m": traj_ade,
                "traj_deviation_fde_m": traj_fde,
                "traj_deviation_max_m": traj_max,
                # Clearance (always applicable when computable)
                "min_separation_m": min_sep,
                # Runtime
                "runtime_total_s": total,
                "runtime_diffusion_s": diffusion_s,
                "runtime_filter_s": filter_s,
                # Filter diagnostics
                "n_critical_agents": n_crit,
                "critical_indices": critical_indices,
                "slack_steps": slack_steps,
                "solver_failures": solver_failures,
                "constraint_violations": constraint_violations,
                "nearest_not_critical_frac": nearest_frac_miss,
                "nearest_idx_at_min_gap": nearest_idx_at_min,
                "nearest_selected_at_min_gap": nearest_sel_at_min,
                "gap_neg_noncritical_steps": gap_neg_noncrit,
                "min_gap_noncritical_m": min_gap_noncrit,
            }
            self._append_jsonl(self._calls_path, record)

            if self._scenario is None:
                self._scenario = _ScenarioAccum(token=self._token, method=self._method)
            s = self._scenario
            s.n_calls += 1
            s.runtime_total_s += total
            s.runtime_diffusion_s += diffusion_s
            if min_sep is not None:
                s.min_separation_m = min(s.min_separation_m, min_sep)

            if filter_on:
                s.n_filter_calls += 1
                if filter_s is not None:
                    s.runtime_filter_s += filter_s
                    s.n_filter_runtime += 1
                if interv_total is not None:
                    s.intervention_steps += c.intervention_steps
                    s.intervention_total += c.intervention_total
                    s.correction_abs_sum += c.correction_abs_sum
                    s.correction_abs_count += c.intervention_total
                    s.correction_abs_max = max(s.correction_abs_max, c.correction_abs_max)
                if first_intervened:
                    s.first_step_intervened_calls += 1
                if traj_ade is not None:
                    s.traj_dev_ade_sum += traj_ade
                    s.traj_dev_fde_sum += float(traj_fde or 0.0)
                    s.n_traj_dev += 1
                if n_crit is not None:
                    s.critical_agents_sum += n_crit
                    s.n_critical_logged += 1
                if slack_steps is not None:
                    s.slack_steps_sum += slack_steps
                if solver_failures is not None:
                    s.solver_failures_sum += solver_failures
                if constraint_violations is not None:
                    s.constraint_violations_sum += constraint_violations
                if c.nearest_gap_steps > 0:
                    s.nearest_gap_steps_sum += c.nearest_gap_steps
                    s.nearest_not_critical_steps_sum += c.nearest_not_critical_steps
                s.gap_neg_noncritical_steps_sum += c.gap_neg_noncritical_steps
                if nearest_sel_at_min is False:
                    s.nearest_miss_calls += 1
                if min_gap_noncrit is not None:
                    s.min_gap_noncritical_m = min(
                        s.min_gap_noncritical_m, min_gap_noncrit
                    )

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
        has_filter = s.n_filter_calls > 0
        has_accel = s.intervention_total > 0

        summary = {
            "type": "scenario_summary",
            "scenario_token": s.token,
            "method": s.method,
            "n_planner_calls": n,
            "n_filter_calls": s.n_filter_calls,
            "intervention_frequency": (
                s.intervention_steps / s.intervention_total if has_accel else None
            ),
            "first_step_intervention_rate": (
                s.first_step_intervened_calls / s.n_filter_calls
                if has_filter and has_accel
                else None
            ),
            "correction_magnitude_mean_mps2": (
                s.correction_abs_sum / s.correction_abs_count
                if s.correction_abs_count > 0
                else None
            ),
            "correction_magnitude_max_mps2": (
                s.correction_abs_max if s.correction_abs_count > 0 else None
            ),
            "traj_deviation_ade_m_mean": (
                s.traj_dev_ade_sum / s.n_traj_dev if s.n_traj_dev > 0 else None
            ),
            "traj_deviation_fde_m_mean": (
                s.traj_dev_fde_sum / s.n_traj_dev if s.n_traj_dev > 0 else None
            ),
            "min_separation_m": (
                None if not np.isfinite(s.min_separation_m) else s.min_separation_m
            ),
            "runtime_total_s_mean": s.runtime_total_s / n,
            "runtime_diffusion_s_mean": s.runtime_diffusion_s / n,
            "runtime_filter_s_mean": (
                s.runtime_filter_s / s.n_filter_runtime
                if s.n_filter_runtime > 0
                else None
            ),
            "n_critical_agents_mean": (
                s.critical_agents_sum / s.n_critical_logged
                if s.n_critical_logged > 0
                else None
            ),
            "slack_steps_sum": s.slack_steps_sum if has_filter else None,
            "solver_failures_sum": s.solver_failures_sum if has_filter else None,
            "constraint_violations_sum": (
                s.constraint_violations_sum if has_accel else None
            ),
            "nearest_not_critical_frac": (
                s.nearest_not_critical_steps_sum / s.nearest_gap_steps_sum
                if s.nearest_gap_steps_sum > 0
                else None
            ),
            "nearest_miss_call_rate": (
                s.nearest_miss_calls / s.n_filter_calls if has_filter else None
            ),
            "gap_neg_noncritical_steps_sum": (
                s.gap_neg_noncritical_steps_sum if has_accel else None
            ),
            "min_gap_noncritical_m": (
                None
                if not np.isfinite(s.min_gap_noncritical_m)
                else float(s.min_gap_noncritical_m)
            ),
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
