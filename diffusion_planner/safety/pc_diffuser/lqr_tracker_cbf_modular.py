"""
Modularized LQR tracker with CBF collision avoidance.

Separates CBF safety filtering (CBFAccelFilter) from the LQR tracking logic,
so that the CBF filter can be reused independently (e.g. inside nuplan's
LQRTracker.track_trajectory).

CBFAccelFilter: standalone QP that takes a desired acceleration and ego/neighbor
    state and returns a safe acceleration.
LQRTrackerCBF:  composes the standalone LQRTracker + CBFAccelFilter, with its
    own simulation loop for standalone testing.
"""

import casadi as ca
try:
    from debug.visualize_cbf_gradients import frame_buffer  # optional local viz helper
except ImportError:
    frame_buffer = None
import numpy as np
import os
import torch
import time
from contextlib import contextmanager

@contextmanager
def timer(label=""):
    t0 = time.perf_counter()
    yield
    print(f"{label}: {time.perf_counter() - t0:.4f}s")

from diffusion_planner.safety.mpc_cbf.distance_functions import segment_distance_sq_casadi
from diffusion_planner.safety.pc_diffuser.lqr_tracker import (
    LQRTracker, _normalize_angle, _generate_profile,
    compute_velocity_curvature_profiles,
)
    # _generate_profile_batch, compute_velocity_curvature_profiles_batch,
from diffusion_planner.safety.mpc_cbf.vehicle_params import (
    EGO_WHEELBASE, EGO_LENGTH, EGO_WIDTH, REAR_AXLE_TO_CENTER,
)


EGO_HALF_SPINE = EGO_LENGTH / 2
EGO_CAPSULE_RADIUS = EGO_WIDTH / 2


def build_capsule_grad_fn(shift_ego_to_cog=0.0):
    """Compile a CasADi function that returns h and dh/d(xe,ye,ce,se,xn,yn,cn,sn).

    All geometry inputs (half-spine lengths, radii) are symbolic so the
    function works for any vehicle size pair without rebuilding.

    Args:
        shift_ego_to_cog: distance from rear axle to center of gravity (meters).
            When >0, the ego position (xe, ye) is assumed to be at the rear axle
            and is shifted forward along the heading by this amount before computing
            the capsule geometry. Set to REAR_AXLE_TO_CENTER for nuplan vehicles.

    Inputs : xe, ye, ce, se  — ego position + (cos yaw, sin yaw)
                xn, yn, cn, sn  — neighbour centre + (cos yaw, sin yaw)
                hse, re         — ego   half-spine, capsule radius
                hsn, rn         — nbr   half-spine, capsule radius
    Outputs: h    — scalar barrier value  D - (r_e + r_n)  (linear gap distance)
                dh   — [8x1]  [dh/dxe, dh/dye, dh/dce, dh/dse,
                                dh/dxn, dh/dyn, dh/dcn, dh/dsn]
    """
    xe, ye = ca.MX.sym('xe'), ca.MX.sym('ye')
    ce, se = ca.MX.sym('ce'), ca.MX.sym('se')
    xn, yn = ca.MX.sym('xn'), ca.MX.sym('yn')
    cn, sn = ca.MX.sym('cn'), ca.MX.sym('sn')
    hse = ca.MX.sym('hse')   # half-spine, ego
    re  = ca.MX.sym('re')    # capsule radius, ego
    hsn = ca.MX.sym('hsn')   # half-spine, neighbour
    rn  = ca.MX.sym('rn')    # capsule radius, neighbour

    # Shift ego position from rear axle to COG if requested
    xe_cog = xe + shift_ego_to_cog * ce
    ye_cog = ye + shift_ego_to_cog * se

    p1_e = ca.vertcat(xe_cog - hse * ce, ye_cog - hse * se)
    p2_e = ca.vertcat(xe_cog + hse * ce, ye_cog + hse * se)
    p1_n = ca.vertcat(xn - hsn * cn, yn - hsn * sn)
    p2_n = ca.vertcat(xn + hsn * cn, yn + hsn * sn)

    D2     = segment_distance_sq_casadi(p1_e, p2_e, p1_n, p2_n)
    # h_expr = D2 - (re + rn) ** 2
    h_expr = ca.sqrt(D2) - (re + rn)   # linear gap distance, no bias towards far and fast vehicles.

    state_syms = ca.vertcat(xe, ye, ce, se, xn, yn, cn, sn)
    dh_expr    = ca.jacobian(h_expr, state_syms).T   # [8x1] column

    return ca.Function(
        'capsule_h_grad',
        [xe, ye, ce, se, xn, yn, cn, sn, hse, re, hsn, rn],
        [h_expr, dh_expr],
        ['xe', 'ye', 'ce', 'se', 'xn', 'yn', 'cn', 'sn', 'hse', 're', 'hsn', 'rn'],
        ['h', 'dh'],
    )
    

# ============================================================
# CBFAccelFilter — pure safety filter, no LQR, no sim loop
# ============================================================

class CBFAccelFilter:
    """Degree-1 CBF safety filter that modifies longitudinal acceleration only.

    Given a desired acceleration from any controller, solves a QP to find the
    closest safe acceleration satisfying capsule-based CBF constraints w.r.t.
    neighboring vehicles.
    """

    def __init__(
        self,
        dt=0.1,
        wheelbase=EGO_WHEELBASE,
        cbf_alpha=0.7,
        slack_weight=1e4,
        max_neighbors=10,
        safety_margin=0.4,
        selective_cbf=False,
        reachability_threshold=0,
        cooperative_nbr=False,
        nbr_weight=1.0,
        shift_ego_cog=True,
    ):
        self.dt = dt
        self._wheelbase = wheelbase
        self.cbf_alpha = cbf_alpha
        self.slack_weight = slack_weight
        self.max_neighbors = max_neighbors
        self.safety_margin = safety_margin
        self.selective_cbf = selective_cbf
        self.reachability_threshold = reachability_threshold
        self.cooperative_nbr = cooperative_nbr
        self.nbr_weight = nbr_weight

        if shift_ego_cog:
            self._capsule_h_fn = build_capsule_grad_fn(shift_ego_to_cog=REAR_AXLE_TO_CENTER)
        else:
            self._capsule_h_fn = build_capsule_grad_fn()

        self._solver, self._lbg, self._ubg = self._build_qp_solver()

        # Slack tracking
        self.slack_history = []
        self._current_step_slacks = []
        # Perf tracking
        self._t_grad = 0.0
        self._t_qp_solve = 0.0

    def reset_slack_history(self):
        if self._current_step_slacks:
            self.slack_history.append(self._current_step_slacks)
        self._current_step_slacks = []

    def _build_qp_solver(self):
        """Build parametric QP: minimize (a - a_des)^2 + slack_penalty
        subject to CBF constraints on ego + neighbor acceleration.

        Decision vars: [a, a_nbr_0..M-1, slack_0..M-1]  (1 + M + M)
        Parameters: a_des, coeff_a_ego[M], coeff_a_nbr[M], bias[M], v_k
        """
        M = self.max_neighbors
        dt = self.dt

        a = ca.MX.sym('a')
        a_nbr = ca.MX.sym('a_nbr', M)
        slack = ca.MX.sym('slack', M)
        x_dec = ca.vertcat(a, a_nbr, slack)

        a_des = ca.MX.sym('a_des')
        coeff_a_ego = ca.MX.sym('coeff_a_ego', M)
        coeff_a_nbr = ca.MX.sym('coeff_a_nbr', M)
        bias = ca.MX.sym('bias', M)
        v_k = ca.MX.sym('v_k')
        a_nbr_des = ca.MX.sym('a_nbr_des', M)
        p = ca.vertcat(a_des, coeff_a_ego, coeff_a_nbr, bias, v_k, a_nbr_des)

        J = ((a - a_des)**2
            #  + self.nbr_weight * ca.sum1(ca.fabs(a_nbr - a_nbr_des))
             + self.slack_weight * ca.sum1(slack + slack**2))

        g = []
        lbg = []
        ubg = []

        # Velocity non-negative: v_k + a*dt >= 0
        g.append(a*dt + v_k)
        lbg.append(0.0)
        ubg.append(50)

        # CBF constraints: coeff_a_ego[m]*a + coeff_a_nbr[m]*a_nbr[m] + bias[m] + slack[m] >= 0
        for m in range(M):
            g.append(coeff_a_ego[m] * a + coeff_a_nbr[m] * a_nbr[m] + bias[m] + slack[m])
            lbg.append(0.0)
            ubg.append(1e15)
            g.append(slack[m])
            lbg.append(0.0)
            ubg.append(1e15)

        qp = {'x': x_dec, 'f': J, 'g': ca.vertcat(*g), 'p': p}
        opts = {'printLevel': 'none', 'error_on_fail': False}
        return ca.qpsol('qp', 'qpoases', qp, opts), lbg, ubg

    def _compute_barrier(self, ego_x, ego_y, ego_heading, ego_v,
                         nbr_x, nbr_y, nbr_heading, nbr_half_spine, nbr_radius):
        """Compute h(k) = d_capsule - margin."""
        cos_h = np.cos(ego_heading)
        sin_h = np.sin(ego_heading)
        cos_n = np.cos(nbr_heading)
        sin_n = np.sin(nbr_heading)

        d_capsule, _ = self._capsule_h_fn(
            ego_x, ego_y, cos_h, sin_h,
            nbr_x, nbr_y, cos_n, sin_n,
            EGO_HALF_SPINE, EGO_CAPSULE_RADIUS, nbr_half_spine, nbr_radius,
        )
        return float(d_capsule) - self.safety_margin

    def _compute_cbf_constraint(
        self, ego_x, ego_y, ego_heading, ego_v, ego_steering,
        nbr_x, nbr_y, nbr_heading, nbr_half_spine, nbr_radius,
        nbr_x_next, nbr_y_next, nbr_heading_next,
        nbr_x_next2=None, nbr_y_next2=None, nbr_heading_next2=None,
    ):
        """Compute degree-1 CBF constraint: coeff_a_ego * a_ego + coeff_a_nbr * a_nbr + bias >= 0.

        Returns: coeff_a_ego, coeff_a_nbr, bias, h_k (scalars)
        """
        dt = self.dt
        alpha = self.cbf_alpha
        cos_h = np.cos(ego_heading)
        sin_h = np.sin(ego_heading)

        # Nominal next ego state (a=0)
        x1 = ego_x + ego_v * cos_h * dt
        y1 = ego_y + ego_v * sin_h * dt
        heading1 = ego_heading + ego_v * np.tan(ego_steering) / self._wheelbase * dt

        cos_h1 = np.cos(heading1)
        sin_h1 = np.sin(heading1)
        cos_n1 = np.cos(nbr_heading_next)
        sin_n1 = np.sin(nbr_heading_next)

        _tg = time.perf_counter()
        d_cap_nom, dh_nom = self._capsule_h_fn(
            x1, y1, cos_h1, sin_h1,
            nbr_x_next, nbr_y_next, cos_n1, sin_n1,
            EGO_HALF_SPINE, EGO_CAPSULE_RADIUS, nbr_half_spine, nbr_radius,
        )
        self._t_grad += time.perf_counter() - _tg
        d_cap_nom = float(d_cap_nom)
        dh_nom = np.array(dh_nom).flatten()

        # Continuous CBF at k+1: ḣ + α·h ≥ 0, with velocity as control.
        # Full Lie derivative: coeff_v · v, where
        #   coeff_v = ∂h/∂x·cos(θ₁) + ∂h/∂y·sin(θ₁)
        #           + (∂h/∂(sinθ)·cos(θ₁) - ∂h/∂(cosθ)·sin(θ₁))·tan(δ)/L
        tan_delta_over_L = np.tan(ego_steering) / self._wheelbase
        coeff_v_ego = (dh_nom[0] * cos_h1 + dh_nom[1] * sin_h1
                   + (dh_nom[3] * cos_h1 - dh_nom[2] * sin_h1) * tan_delta_over_L)

        h_k1_nom = d_cap_nom - self.safety_margin

        # Neighbor Lie derivative at k+1: ∂h/∂(nbr) · ḟ_nbr
        # Uses k+1→k+2 finite difference for neighbor velocity at k+1
        # TODO: We can use more physically grounded velocity here. 
        nbr_vx1 = (nbr_x_next2 - nbr_x_next) / dt
        nbr_vy1 = (nbr_y_next2 - nbr_y_next) / dt
        nbr_hdot1 = _normalize_angle(nbr_heading_next2 - nbr_heading_next) / dt
        # dh_nom[4:8] = [dh/dxn, dh/dyn, dh/dcn, dh/dsn]
        # ċn = -sin(θn)·θ̇n,  ṡn = cos(θn)·θ̇n
        nbr_lie = (dh_nom[4] * nbr_vx1 + dh_nom[5] * nbr_vy1
                    + (dh_nom[7] * cos_n1 - dh_nom[6] * sin_n1) * nbr_hdot1)

        # Convert v → a via v = v_k + a·dt
        coeff_a_ego = coeff_v_ego * dt
        # Neighbor accel enters through ∂h/∂(nbr_pos) · (a_nbr * dt * [cos θ_n, sin θ_n])
        coeff_a_nbr = (dh_nom[4] * cos_n1 + dh_nom[5] * sin_n1) * dt
        bias = coeff_v_ego * ego_v + nbr_lie + alpha * h_k1_nom

        if abs(coeff_a_ego) < 1e-9:
            coeff_a_ego = 0

        if abs(coeff_a_nbr) < 1e-9:
            coeff_a_nbr = 0

        return coeff_a_ego, coeff_a_nbr, bias

    def predict_collision(self, x, nei_geom):
        """Check which neighbors will collide based on full planned trajectories.

        For each neighbor, checks all future timesteps of the diffusion model's
        predicted trajectories (ego + neighbors). A neighbor is flagged if any
        timestep's capsule distance falls below reachability_threshold.

        Args:
            x:        numpy [P, H, 4] planned trajectories (x, y, cos, sin).
                      Index 0 = ego, indices 1..P-1 = neighbors.
            nei_geom: list of (half_spine, radius) per neighbor, length P-1.

        Returns:
            will_collide: bool array [P-1], True = apply CBF for this neighbor.
        """
        P, H, _ = x.shape
        will_collide = np.zeros(P - 1, dtype=bool)
        half_spine_e = float(EGO_HALF_SPINE)
        r_e = float(EGO_CAPSULE_RADIUS)

        for m in range(P - 1):
            hs_n, r_n = nei_geom[m]
            for k in range(H):
                h_val, _ = self._capsule_h_fn(
                    float(x[0, k, 0]), float(x[0, k, 1]),
                    float(x[0, k, 2]), float(x[0, k, 3]),
                    float(x[m + 1, k, 0]), float(x[m + 1, k, 1]),
                    float(x[m + 1, k, 2]), float(x[m + 1, k, 3]),
                    half_spine_e, r_e, float(hs_n), float(r_n),
                )
                if float(h_val) < self.reachability_threshold:
                    will_collide[m] = True
                    break
        return will_collide

    def filter_accel(
        self,
        accel_des,
        ego_x, ego_y, ego_heading, ego_v, ego_steering,
        neighbors_current,
        neighbors_next,
        neighbors_next2=None,
        will_collide=None,
        nbr_accel_des=None,
    ):
        """Apply CBF safety filter to desired acceleration.

        Args:
            accel_des: desired acceleration from controller
            ego_x, ego_y, ego_heading, ego_v, ego_steering: current ego state
            neighbors_current: list of (x, y, heading, half_spine, radius) at step k
            neighbors_next: list of (x, y, heading, half_spine, radius) at step k+1
            neighbors_next2: list of (x, y, heading, half_spine, radius) at step k+2
                (for neighbor velocity estimation at k+1)
            will_collide: optional bool array [n_neighbors]. When selective_cbf is
                enabled, only neighbors with will_collide[m]=True get CBF constraints.
                Also determines which neighbors get cooperative acceleration control.
            nbr_accel_des: optional array [M] of desired neighbor accelerations (from LQR).
                When provided, the QP penalizes deviation from these.

        Returns:
            accel_safe (float), nbr_accels (array [M]), n_slack_active (int), status (str)
        """
        M = self.max_neighbors
        coeff_a_ego_arr = np.zeros(M)
        coeff_a_nbr_arr = np.zeros(M)
        bias_arr = np.zeros(M)

        n_active = min(len(neighbors_current), M)
        for m in range(n_active):
            nx, ny, nh, nhs, nr = neighbors_current[m]
            nx1, ny1, nh1, _, _ = neighbors_next[m]

            # Selective CBF: skip neighbors not flagged by trajectory-based reachability
            if self.selective_cbf and will_collide is not None and not will_collide[m]:
                bias_arr[m] = 1e6  # trivially satisfied
                continue

            # k+2 neighbor state for velocity at k+1
            nx2, ny2, nh2 = None, None, None
            if neighbors_next2 is not None:
                nx2, ny2, nh2, _, _ = neighbors_next2[m]

            coeff_a_ego, coeff_a_nbr, bias_val = self._compute_cbf_constraint(
                ego_x, ego_y, ego_heading, ego_v, ego_steering,
                nx, ny, nh, nhs, nr,
                nx1, ny1, nh1,
                nx2, ny2, nh2,
            )
            coeff_a_ego_arr[m] = coeff_a_ego
            coeff_a_nbr_arr[m] = coeff_a_nbr
            bias_arr[m] = bias_val

        # Unused slots: trivially satisfied
        for m in range(n_active, M):
            bias_arr[m] = 1e6

        if nbr_accel_des is None:
            nbr_accel_des = np.zeros(M)
        else:
            # Pad/truncate to M
            ad = np.zeros(M)
            ad[:min(len(nbr_accel_des), M)] = nbr_accel_des[:M]
            nbr_accel_des = ad

        p_val = np.concatenate([
            [accel_des],
            coeff_a_ego_arr,
            coeff_a_nbr_arr,
            bias_arr,
            [ego_v],
            nbr_accel_des,
        ])

        # Set bounds on neighbor accel decision variables via lbx/ubx
        # Decision vars: [a, a_nbr_0..M-1, slack_0..M-1]
        lbx = np.full(1 + M + M, -np.inf)
        ubx = np.full(1 + M + M, np.inf)
        # Slack >= 0 (already enforced via constraints, but be safe)
        lbx[1 + M:] = 0.0
        # Neighbor accel bounds: [-2, 1] if cooperative and will_collide, else [0, 0]
        for m in range(M):
            if (self.cooperative_nbr
                    and will_collide is not None
                    and m < len(will_collide)
                    and will_collide[m]):
                lbx[1 + m] = -2.0
                ubx[1 + m] = 1.0
            else:
                lbx[1 + m] = 0.0
                ubx[1 + m] = 0.0

        x0_val = np.concatenate([[accel_des], np.zeros(M), np.zeros(M)])

        sol = self._solver(
            x0=x0_val,
            p=p_val,
            lbg=self._lbg,
            ubg=self._ubg,
            lbx=lbx,
            ubx=ubx,
        )

        status = self._solver.stats()['return_status']
        sol_x = np.array(sol['x']).flatten()
        accel_safe = float(sol_x[0])
        nbr_accels = sol_x[1:1 + M]
        slack_vals = sol_x[1 + M:1 + M + M]

        slack_active = slack_vals[:n_active]
        n_slack = int(np.any(np.abs(slack_active) > 1e-2))

        return accel_safe, nbr_accels, n_slack, status


# ============================================================
# LQRTrackerCBF — composition of LQRTracker + CBFAccelFilter
# ============================================================

class LQRTrackerCBF:
    """LQR tracker with CBF safety filtering.

    Same __call__ interface as the original lqr_tracker_cbf.LQRTrackerCBF,
    but internally delegates to standalone LQRTracker and CBFAccelFilter.
    """

    def __init__(
        self,
        dt=0.1,
        # LQR params
        q_longitudinal=(10.0,),
        r_longitudinal=(1.0,),
        q_lateral=(1.0, 10.0, 0.0),
        r_lateral=(1.0,),
        tracking_horizon=10,
        jerk_penalty=1e-4,
        curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5,
        stopping_velocity=0.2,
        wheelbase=EGO_WHEELBASE,
        # CBF params
        cbf_alpha=0.3,
        slack_weight=1e4,
        max_neighbors=10,
        safety_margin=0,
        one_step=False,
        selective_cbf=False,
        reachability_threshold=0,
        cooperative_nbr=False,
        use_lqr_for_neighbors=False,
        nbr_weight=1.0,
        shift_ego_cog=True,
        prediction_error_preset=None,
        prediction_error_seed=None,
    ):
        self.dt = dt
        self._wheelbase = wheelbase
        self.max_neighbors = max_neighbors
        self.one_step = one_step
        self.use_lqr_for_neighbors = use_lqr_for_neighbors
        self.collision_history = np.zeros(max_neighbors)
        # Neighbor prediction-error stress test (None → env / "zero")
        self.prediction_error_preset = prediction_error_preset
        self.prediction_error_seed = prediction_error_seed

        assert not cooperative_nbr or use_lqr_for_neighbors, \
            "cooperative_nbr requires use_lqr_for_neighbors=True"

        self._lqr = LQRTracker(
            dt=dt,
            q_longitudinal=q_longitudinal,
            r_longitudinal=r_longitudinal,
            q_lateral=q_lateral,
            r_lateral=r_lateral,
            tracking_horizon=tracking_horizon,
            jerk_penalty=jerk_penalty,
            curvature_rate_penalty=curvature_rate_penalty,
            stopping_proportional_gain=stopping_proportional_gain,
            stopping_velocity=stopping_velocity,
            wheelbase=wheelbase,
        )

        self._cbf = CBFAccelFilter(
            dt=dt,
            wheelbase=wheelbase,
            cbf_alpha=cbf_alpha,
            slack_weight=slack_weight,
            max_neighbors=max_neighbors,
            safety_margin=safety_margin,
            selective_cbf=selective_cbf,
            reachability_threshold=reachability_threshold,
            cooperative_nbr=cooperative_nbr,
            nbr_weight=nbr_weight,
            shift_ego_cog=shift_ego_cog,
        )

    @property
    # Q. What's the purpose of making this a property instead of just an attribute? 
    def slack_history(self):
        return self._cbf.slack_history

    def _resolve_prediction_error(self):
        """Return (preset_name, seed). Env vars override constructor/Hydra defaults."""
        env_preset = os.environ.get("PC_DIFFUSER_PRED_ERROR")
        if env_preset is not None and env_preset != "":
            preset = env_preset
        elif self.prediction_error_preset is not None:
            preset = self.prediction_error_preset
        else:
            preset = "zero"
        env_seed = os.environ.get("PC_DIFFUSER_PRED_ERROR_SEED")
        if env_seed is not None and env_seed != "":
            seed = int(env_seed)
        elif self.prediction_error_seed is not None:
            seed = int(self.prediction_error_seed)
        else:
            seed = 0
        return str(preset), int(seed)

    def __call__(self, x, v0, nei_sizes=None, reset_collision_history=False, ego_steering_angle=0.0, **kwargs):
        """Track reference trajectories with CBF collision avoidance.

        Args:
            x: [B, P, H, 4] reference trajectories (x, y, cos, sin)
            v0: [P] initial velocities
            nei_sizes: list of (L, W) per neighbor (len = P-1)
            ego_steering_angle: current steering angle of the ego vehicle (rad)

        Returns:
            x_opt_traj: [1, P, H, 4]
            u_hist: [P, H, 2] (accel, steering_rate)
            status: str
        """
        if reset_collision_history:
            self.collision_history = np.zeros(self.max_neighbors)
            self._cbf.reset_slack_history()

        t_total = time.perf_counter()
        t_setup = 0.0
        t_nbr_lqr_setup = 0.0
        t_ego_lqr_setup = 0.0
        t_ego_lqr = 0.0
        t_nbr_lqr = 0.0
        t_nbr_assembly = 0.0
        t_cbf_qp = 0.0
        t_integrate = 0.0
        self._cbf._t_grad = 0.0
        self._cbf._t_qp_solve = 0.0
        # Sub-timers for neighbor LQR breakdown
        t_nl_closest = 0.0
        t_nl_latstate = 0.0
        t_nl_lonlqr = 0.0
        t_nl_latlqr = 0.0
        t_nl_integ = 0.0

        _ts = time.perf_counter()

        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()

        # Inject neighbor prediction error before critical-agent selection and CBF
        # so the deterministic filter sees the corrupted futures (ego unchanged).
        pe_preset, pe_seed = self._resolve_prediction_error()
        if pe_preset not in ("zero", "", "none", "off"):
            from diffusion_planner.safety.uncertainty import perturb_neighbor_trajectories
            x = perturb_neighbor_trajectories(x, pe_preset, seed=pe_seed)

        B, P, H, _ = x.shape
        dt = self.dt
        M = self.max_neighbors

        if nei_sizes is None:
            nei_sizes = [(EGO_LENGTH, EGO_WIDTH)] * (P - 1)

        # Precompute neighbor capsule geometry
        nei_geom = []
        for m in range(P - 1):
            nei_l, nei_w = nei_sizes[m]
            nei_geom.append((float(nei_l) / 2, float(nei_w) / 2))

        # Selective CBF: precompute which neighbors will collide over full trajectory
        will_collide = None
        if self._cbf.selective_cbf:
            collision_arr = self._cbf.predict_collision(x[0], nei_geom)
            self.collision_history[:len(collision_arr)][collision_arr] = 1
            will_collide = self.collision_history[:len(collision_arr)].astype(bool)
        elif self._cbf.cooperative_nbr:
            # Control all neighbors cooperatively even without selective filtering
            will_collide = np.ones(P - 1, dtype=bool)

        # Make a mutable copy of trajectories for neighbor propagation
        x = np.copy(x)

        # Initialize neighbor velocities from ground truth v0
        n_nbr = min(P - 1, M)
        v0_arr = np.asarray(v0)
        nbr_v = np.abs(v0_arr[1:n_nbr + 1]).copy()

        t_setup = time.perf_counter() - _ts

        # --- Neighbor LQR setup (batched) ---
        _ts = time.perf_counter()
        if self.use_lqr_for_neighbors:
            nbr_refs = []       # per-neighbor: (ref_xy, ref_heading, vel_profile, curv_profile)
            nbr_states = []     # per-neighbor: [x, y, heading, v, steering]
            nbr_closest = []    # per-neighbor closest_idx
            for m in range(n_nbr):
                nr = x[0, m + 1]  # [H, 4]
                nr_xy = nr[:, :2]
                nr_heading = np.arctan2(nr[:, 3], nr[:, 2])
                nr_poses = np.column_stack([nr_xy, nr_heading])
                nr_vel, nr_curv = compute_velocity_curvature_profiles(
                    nr_poses, dt, self._lqr._jerk_penalty, self._lqr._curvature_rate_penalty
                )
                nbr_refs.append((nr_xy, nr_heading, nr_vel, nr_curv))
                nbr_states.append([
                    float(nr[0, 0]), float(nr[0, 1]), float(nr_heading[0]),
                    nbr_v[m], 0.0,  # x, y, heading, v, steering
                ])
                nbr_closest.append(0)

        # --- LQR setup ---
        _ts = time.perf_counter()
        ref = x[0, 0]  # [H, 4]
        ref_xy = ref[:, :2]
        # Q. if tan is bad then use arctang dy/dx?
        ref_heading = np.arctan2(ref[:, 3], ref[:, 2])

        poses = np.column_stack([ref_xy, ref_heading])
        velocity_profile, curvature_profile = compute_velocity_curvature_profiles(
            poses, dt, self._lqr._jerk_penalty, self._lqr._curvature_rate_penalty
        )

        # Initialize ego state
        ego_x = float(ref[0, 0])
        ego_y = float(ref[0, 1])
        ego_heading = float(ref_heading[0])
        ego_v = float(v0[0]) if not isinstance(v0, (int, float)) else float(v0)
        ego_steering = float(ego_steering_angle)

        # Output
        out_traj = ref.copy()
        out_traj[0] = ref[0]
        u_hist = np.zeros((P, H, 2), dtype=np.float64)

        closest_idx = 0
        n_slack_total = 0
        global_status = 'Solve_Succeeded'
        t_ego_lqr_setup = time.perf_counter() - _ts
        call_min_gap = float('inf')
        n_solver_failures = 0

        n_steps = 1 if self.one_step else H - 1
        for k in range(n_steps):
            # --- LQR desired controls ---
            _ts = time.perf_counter()
            closest_idx = self._lqr._find_closest_ref(ego_x, ego_y, ref_xy, closest_idx)

            lateral_state = self._lqr._compute_lateral_state(
                ego_x, ego_y, ego_heading, ego_steering,
                ref_xy[closest_idx, 0], ref_xy[closest_idx, 1], ref_heading[closest_idx],
            )

            lookahead_idx = min(closest_idx + self._lqr._tracking_horizon, len(velocity_profile) - 1)
            v_ref = velocity_profile[lookahead_idx]

            curv_start = closest_idx
            curv_end = min(closest_idx + self._lqr._tracking_horizon, len(curvature_profile))
            curv_slice = curvature_profile[curv_start:curv_end]
            if len(curv_slice) == 0:
                curv_slice = np.zeros(self._lqr._tracking_horizon)
            elif len(curv_slice) < self._lqr._tracking_horizon:
                curv_slice = np.pad(curv_slice, (0, self._lqr._tracking_horizon - len(curv_slice)),
                                    mode='edge')

            a_des = self._lqr._longitudinal_lqr(ego_v, v_ref)

            vel_profile_lat = _generate_profile(
                ego_v, np.full(self._lqr._tracking_horizon, a_des), dt
            )[:self._lqr._tracking_horizon]
            vel_profile_lat = np.maximum(vel_profile_lat, 0.01)

            sr_des = self._lqr._lateral_lqr(lateral_state, vel_profile_lat, curv_slice)
            t_ego_lqr += time.perf_counter() - _ts

            # --- Neighbor LQR step (batched) ---
            _ts = time.perf_counter()
            nbr_a_des_arr = np.zeros(M)
            if self.use_lqr_for_neighbors:
                for m in range(n_nbr):
                    ns = nbr_states[m]  # [x, y, heading, v, steering]
                    nr_xy, nr_heading, nr_vel, nr_curv = nbr_refs[m]

                    nbr_closest[m] = self._lqr._find_closest_ref(
                        ns[0], ns[1], nr_xy, nbr_closest[m])
                    ci = nbr_closest[m]

                    lat = self._lqr._compute_lateral_state(
                        ns[0], ns[1], ns[2], ns[4],
                        nr_xy[ci, 0], nr_xy[ci, 1], nr_heading[ci])

                    li = min(ci + self._lqr._tracking_horizon, len(nr_vel) - 1)
                    cs = ci
                    ce = min(ci + self._lqr._tracking_horizon, len(nr_curv))
                    c_sl = nr_curv[cs:ce]
                    if len(c_sl) == 0:
                        c_sl = np.zeros(self._lqr._tracking_horizon)
                    elif len(c_sl) < self._lqr._tracking_horizon:
                        c_sl = np.pad(c_sl, (0, self._lqr._tracking_horizon - len(c_sl)), mode='edge')

                    a_nbr_des = self._lqr._longitudinal_lqr(ns[3], nr_vel[li])
                    nbr_a_des_arr[m] = a_nbr_des
                    vp = _generate_profile(
                        ns[3], np.full(self._lqr._tracking_horizon, a_nbr_des), dt
                    )[:self._lqr._tracking_horizon]
                    vp = np.maximum(vp, 0.01)
                    sr_nbr = self._lqr._lateral_lqr(lat, vp, c_sl)

                    # Integrate neighbor bicycle model
                    ns[0] += ns[3] * np.cos(ns[2]) * dt
                    ns[1] += ns[3] * np.sin(ns[2]) * dt
                    ns[2] += ns[3] * np.tan(ns[4]) / self._wheelbase * dt
                    ns[3] = max(ns[3] + a_nbr_des * dt, 0.0)
                    ns[4] += sr_nbr * dt

                    nbr_v[m] = ns[3]
                    u_hist[m + 1, k, 0] = a_nbr_des
                    u_hist[m + 1, k, 1] = sr_nbr

            # --- CBF safety filter ---
            _ts = time.perf_counter()
            neighbors_current = []
            neighbors_next = []
            neighbors_next2 = []
            for m in range(min(P - 1, M)):
                hs_n, r_n = nei_geom[m]

                if self.use_lqr_for_neighbors:
                    # Use LQR-tracked neighbor state
                    ns = nbr_states[m]
                    neighbors_current.append((ns[0], ns[1], ns[2], hs_n, r_n))
                    # Predict next state from current LQR velocity
                    nx1 = ns[0] + ns[3] * np.cos(ns[2]) * dt
                    ny1 = ns[1] + ns[3] * np.sin(ns[2]) * dt
                    nh1 = ns[2] + ns[3] * np.tan(ns[4]) / self._wheelbase * dt
                    neighbors_next.append((nx1, ny1, nh1, hs_n, r_n))
                    # k+2 prediction
                    nx2 = nx1 + ns[3] * np.cos(nh1) * dt
                    ny2 = ny1 + ns[3] * np.sin(nh1) * dt
                    nh2 = nh1 + ns[3] * np.tan(ns[4]) / self._wheelbase * dt
                    neighbors_next2.append((nx2, ny2, nh2, hs_n, r_n))
                else:
                    # Original: use diffusion plan positions
                    nbr_cos = float(x[0, m + 1, min(k, H - 1), 2])
                    nbr_sin = float(x[0, m + 1, min(k, H - 1), 3])
                    nbr_heading = np.arctan2(nbr_sin, nbr_cos)

                    neighbors_current.append((
                        float(x[0, m + 1, min(k, H - 1), 0]),
                        float(x[0, m + 1, min(k, H - 1), 1]),
                        nbr_heading, hs_n, r_n,
                    ))

                    k1 = min(k + 1, H - 1)
                    nbr_cos1 = float(x[0, m + 1, k1, 2])
                    nbr_sin1 = float(x[0, m + 1, k1, 3])
                    nbr_heading1 = np.arctan2(nbr_sin1, nbr_cos1)
                    neighbors_next.append((
                        float(x[0, m + 1, k1, 0]),
                        float(x[0, m + 1, k1, 1]),
                        nbr_heading1, hs_n, r_n,
                    ))

                    k2 = min(k + 2, H - 1)
                    nbr_cos2 = float(x[0, m + 1, k2, 2])
                    nbr_sin2 = float(x[0, m + 1, k2, 3])
                    nbr_heading2 = np.arctan2(nbr_sin2, nbr_cos2)
                    neighbors_next2.append((
                        float(x[0, m + 1, k2, 0]),
                        float(x[0, m + 1, k2, 1]),
                        nbr_heading2, hs_n, r_n,
                    ))

            t_nbr_assembly += time.perf_counter() - _ts

            # print(f"{k}, a_des: {a_des}", flush=True)
            _ts = time.perf_counter()
            a_opt, nbr_accels, n_slack, status = self._cbf.filter_accel(
                a_des, ego_x, ego_y, ego_heading, ego_v, ego_steering,
                neighbors_current, neighbors_next, neighbors_next2,
                will_collide=will_collide,
                nbr_accel_des=nbr_a_des_arr,
            )

            solver_failed = 'Succeeded' not in status and 'Success' not in status
            if solver_failed:
                global_status = status
                n_solver_failures += 1
                print(f"QP failed at k={k}: {status}")

            t_cbf_qp += time.perf_counter() - _ts

            n_slack_total += n_slack

            # Metrics: intervention, correction magnitude, clearance, slack, solver
            step_min_gap = None
            nearest_idx = None
            nearest_is_critical = None
            if neighbors_current:
                gaps = []
                for nx, ny, nh, nhs, nr in neighbors_current:
                    gaps.append(self._cbf._compute_barrier(
                        ego_x, ego_y, ego_heading, ego_v, nx, ny, nh, nhs, nr
                    ))
                if gaps:
                    nearest_idx = int(np.argmin(gaps))
                    step_min_gap = float(gaps[nearest_idx])
                    if will_collide is not None and nearest_idx < len(will_collide):
                        nearest_is_critical = bool(will_collide[nearest_idx])
                    if step_min_gap < call_min_gap:
                        call_min_gap = step_min_gap
            try:
                from diffusion_planner.safety.metrics_logger import get_metrics_logger
                get_metrics_logger().record_filter_horizon_step(
                    a_des=a_des,
                    a_opt=a_opt,
                    min_gap=step_min_gap,
                    is_first_horizon_step=(k == 0),
                    slack_active=(n_slack > 0),
                    solver_failed=solver_failed,
                    nearest_idx=nearest_idx,
                    nearest_is_critical=nearest_is_critical,
                )
            except Exception:
                pass

            # Store controls (steering rate passes through from LQR)
            _ts = time.perf_counter()
            u_hist[0, k, 0] = a_opt
            u_hist[0, k, 1] = sr_des

            # Integrate bicycle model
            ego_x += ego_v * np.cos(ego_heading) * dt
            ego_y += ego_v * np.sin(ego_heading) * dt
            ego_heading += ego_v * np.tan(ego_steering) / self._wheelbase * dt
            ego_v += a_opt * dt
            ego_v = max(ego_v, 0.0)
            ego_steering += sr_des * dt

            out_traj[k + 1, 0] = ego_x
            out_traj[k + 1, 1] = ego_y
            out_traj[k + 1, 2] = np.cos(ego_heading)
            out_traj[k + 1, 3] = np.sin(ego_heading)

            # Propagate neighbor trajectories
            for m in range(n_nbr):
                if self.use_lqr_for_neighbors:
                    ns = nbr_states[m]
                    # If cooperative CBF, override neighbor velocity with CBF-modified accel
                    if (self._cbf.cooperative_nbr
                            and will_collide is not None and will_collide[m]):
                        a_nbr_m = float(nbr_accels[m])
                        # Undo the LQR accel, apply CBF accel instead
                        ns[3] = max(ns[3] - u_hist[m + 1, k, 0] * dt + a_nbr_m * dt, 0.0)
                        u_hist[m + 1, k, 0] = a_nbr_m
                        nbr_v[m] = ns[3]
                    # Store LQR-tracked neighbor position in output
                    if k + 1 < H:
                        x[0, m + 1, k + 1, 0] = ns[0]
                        x[0, m + 1, k + 1, 1] = ns[1]
                        x[0, m + 1, k + 1, 2] = np.cos(ns[2])
                        x[0, m + 1, k + 1, 3] = np.sin(ns[2])
                elif (self._cbf.cooperative_nbr
                        and will_collide is not None and will_collide[m]):
                    a_nbr_m = float(nbr_accels[m])
                    nbr_heading_m = np.arctan2(
                        float(x[0, m + 1, min(k, H - 1), 3]),
                        float(x[0, m + 1, min(k, H - 1), 2]),
                    )
                    cos_n = np.cos(nbr_heading_m)
                    sin_n = np.sin(nbr_heading_m)

                    # Update neighbor velocity and position for all future steps
                    nbr_v[m] = max(nbr_v[m] + a_nbr_m * dt, 0.0)
                    if k + 1 < H:
                        new_x = float(x[0, m + 1, min(k, H - 1), 0]) + nbr_v[m] * cos_n * dt
                        new_y = float(x[0, m + 1, min(k, H - 1), 1]) + nbr_v[m] * sin_n * dt
                        dx = new_x - float(x[0, m + 1, k + 1, 0])
                        dy = new_y - float(x[0, m + 1, k + 1, 1])
                        x[0, m + 1, k + 1:, 0] += dx
                        x[0, m + 1, k + 1:, 1] += dy
            t_integrate += time.perf_counter() - _ts

        t_total = time.perf_counter() - t_total

        x_opt = np.copy(x[0])
        x_opt[0] = out_traj

        # For timing
        # print(
        #     f"LQR-CBF: {t_total * 1000:.0f}ms"
        #     f" (setup={t_setup * 1000:.0f}"
        #     f" nbr_lqr_setup={t_nbr_lqr_setup * 1000:.0f}"
        #     f" ego_lqr_setup={t_ego_lqr_setup * 1000:.0f}"
        #     f" ego_lqr={t_ego_lqr * 1000:.0f}"
        #     f" nbr_lqr={t_nbr_lqr * 1000:.0f}"
        #     f"[closest={t_nl_closest * 1000:.0f}"
        #     f" latst={t_nl_latstate * 1000:.0f}"
        #     f" lonlqr={t_nl_lonlqr * 1000:.0f}"
        #     f" latlqr={t_nl_latlqr * 1000:.0f}"
        #     f" integ={t_nl_integ * 1000:.0f}]"
        #     f" nbr_asm={t_nbr_assembly * 1000:.0f}"
        #     f" cbf_qp={t_cbf_qp * 1000:.0f}"
        #     f"[grad={self._cbf._t_grad * 1000:.0f}"
        #     f" solve={self._cbf._t_qp_solve * 1000:.0f}]"
        #     f" integ={t_integrate * 1000:.0f}ms)"
        #     f" | slack: {n_slack_total}/{H - 1}",
        #     flush=True,
        # )

        self._cbf._current_step_slacks.append(n_slack_total)

        # Store first-step action for action replay controller
        from nuplan.planning.simulation.controller.tracker.action_replay_tracker import set_latest_action
        set_latest_action(u_hist[0, 0])  # [2] (accel, steering_rate)

        # Stash metrics for apply_cbf / diagnostics
        self._last_min_separation_m = (
            None if not np.isfinite(call_min_gap) else float(call_min_gap)
        )
        n_critical = (
            int(np.sum(will_collide)) if will_collide is not None else None
        )
        critical_indices = (
            np.flatnonzero(will_collide).astype(int).tolist()
            if will_collide is not None
            else None
        )
        self._last_n_critical_agents = n_critical
        self._last_critical_indices = critical_indices
        self._last_solver_failures = n_solver_failures
        self._last_slack_steps = int(n_slack_total)
        try:
            from diffusion_planner.safety.metrics_logger import get_metrics_logger
            get_metrics_logger().record_filter_diagnostics(
                n_critical_agents=n_critical,
                critical_indices=critical_indices,
            )
        except Exception:
            pass

        return x_opt[None], u_hist, global_status


# ============================================================
# Singleton factory (mirrors receding_mpc.get_mpc pattern)
# ============================================================

_tracker = None


def get_lqr_cbf_tracker(**kwargs):
    global _tracker
    if _tracker is None:
        _tracker = LQRTrackerCBF(**kwargs)
    else:
        # Keep singleton, but allow prediction-error settings to refresh
        if "prediction_error_preset" in kwargs:
            _tracker.prediction_error_preset = kwargs["prediction_error_preset"]
        if "prediction_error_seed" in kwargs:
            _tracker.prediction_error_seed = kwargs["prediction_error_seed"]
    return _tracker


def reset_lqr_cbf_slack_history():
    global _tracker
    if _tracker is not None:
        _tracker._cbf.slack_history.clear()
        _tracker._cbf._current_step_slacks.clear()