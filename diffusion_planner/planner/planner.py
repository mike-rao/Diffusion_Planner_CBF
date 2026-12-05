
import warnings
import time
import torch
import numpy as np
from typing import Deque, Dict, List, Optional, Type
from pathlib import Path
import os

warnings.filterwarnings("ignore")

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.common.utils.interpolatable_state import InterpolatableState
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.observation.observation_type import Observation, DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner, PlannerInitialization, PlannerInput
)

from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.data_process.data_processor import DataProcessor
from diffusion_planner.utils.config import Config
from diffusion_planner import PROJECT_ROOT
from pathlib import Path
from diffusion_planner.feature_builders.nuplan_scenario_render import NuplanScenarioRender
from diffusion_planner.scenario_manager.scenario_manager import ScenarioManager
from diffusion_planner.planner.vis_config import VisConfig
from nuplan.planning.simulation.planner.planner_report import PlannerReport

def identity(ego_state, predictions):
    return predictions

scenario_counter = 0
_planning_step = 0

class DiffusionPlanner(AbstractPlanner):
    requires_scenario: bool = True

    def __init__(
        self,
        config: Config,
        ckpt_path: str,
        past_trajectory_sampling: TrajectorySampling, 
        future_trajectory_sampling: TrajectorySampling,
        enable_ema: bool = True,
        device: str = "cpu",

        eval_dt: float = 0.1,
        eval_num_frames: int = 80,
        vis: VisConfig = None,
        scenario: AbstractScenario = None,
    ):
        # ... [existing init code]
        assert device in ["cpu", "cuda"], f"device {device} not supported"
        if device == "cuda":
            assert torch.cuda.is_available(), "cuda is not available"
            
        self._future_horizon = future_trajectory_sampling.time_horizon # [s] 
        self._step_interval = future_trajectory_sampling.time_horizon / future_trajectory_sampling.num_poses # [s]
        
        self._config = config
        self._ckpt_path = ckpt_path

        self._past_trajectory_sampling = past_trajectory_sampling
        self._future_trajectory_sampling = future_trajectory_sampling

        self._ema_enabled = enable_ema
        self._device = device

        self._planner = Diffusion_Planner(config)

        self.data_processor = DataProcessor(config)

        self.observation_normalizer = config.observation_normalizer

        # Profiling counters
        self._sim_step = 0
        self._cumulative_time = 0.0

        # Slack tracking across scenarios
        self._all_slack_data = []

        # Pluto code
        self._planner_feature_builder = self._planner.get_list_of_required_feature()[0]

        # Runtime stats for the MLPlannerReport
        self._feature_building_runtimes: List[float] = []
        self._inference_runtimes: List[float] = []

        # Add visualization components
        self._eval_dt = eval_dt
        self._eval_num_frames = eval_num_frames
   
        self._scenario_manager: Optional[ScenarioManager] = None
        self._vis = vis if vis is not None else VisConfig()
        self._render = self._vis.enabled
        self._imgs = []
        self._scenario = scenario
        if self._render:
            self._scene_render = NuplanScenarioRender()
            self.video_dir = Path(PROJECT_ROOT) / 'fig' / self._vis.dir
            self.video_dir.mkdir(exist_ok=True, parents=True)

        # Week-5 metrics: method name from vis.dir (scripts set reactive/<method>)
        self._metrics_method = self._infer_metrics_method()
        self._metrics_token = None

    def _infer_metrics_method(self) -> str:
        vis_dir = getattr(self._vis, "dir", "") or ""
        if vis_dir:
            return Path(vis_dir).name
        cfg = self._config
        cbf = getattr(cfg, "cbf", None)
        if cbf is not None and getattr(cbf, "enabled", False):
            if getattr(cbf, "lqr_cbf", False):
                return "pc_diffuser"
            if getattr(cbf, "mpc_cbf", False):
                return "mpc_cbf"
        sd = getattr(cfg, "safe_diffuser", None)
        if sd is not None and getattr(sd, "enabled", False):
            return "safe_diffuser"
        return "vanilla"

    def name(self) -> str:
        """
        Inherited.
        """
        return "diffusion_planner"
    
    def observation_type(self) -> Type[Observation]:
        """
        Inherited.
        """
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        """
        Inherited.
        """
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids

        if self._ckpt_path is not None:
            state_dict:Dict = torch.load(self._ckpt_path, map_location=self._device)
            
            if self._ema_enabled:
                state_dict = state_dict['ema_state_dict']
            else:
                if "model" in state_dict.keys():
                    state_dict = state_dict['model']
            # use for ddp
            model_state_dict = {k[len("module."):]: v for k, v in state_dict.items() if k.startswith("module.")}
            self._planner.load_state_dict(model_state_dict)
        else:
            print("load random model")
        
        self._planner.eval()
        self._planner = self._planner.to(self._device)
        self._initialization = initialization
        
        # Pluto code
        self._scenario_manager = ScenarioManager(
            map_api=self._map_api,
            ego_state=None,
            route_roadblocks_ids=self._route_roadblock_ids,
            radius=self._eval_dt * self._eval_num_frames * 60 / 4.0,
        )
        self._planner_feature_builder.scenario_manager = self._scenario_manager
        if self._render:
            self._scene_render.scenario_manager = self._scenario_manager

    def planner_input_to_model_inputs(self, planner_input: PlannerInput) -> Dict[str, torch.Tensor]:
        history = planner_input.history
        traffic_light_data = list(planner_input.traffic_light_data)
        model_inputs = self.data_processor.observation_adapter(history, traffic_light_data, self._map_api, self._route_roadblock_ids, self._device)

        return model_inputs

    def outputs_to_trajectory(self, outputs: Dict[str, torch.Tensor], ego_state_history: Deque[EgoState]) -> List[InterpolatableState]:    

        predictions = outputs['prediction'][0, 0].detach().cpu().numpy().astype(np.float64) # T, 4
        heading = np.arctan2(predictions[:, 3], predictions[:, 2])[..., None]
        predictions = np.concatenate([predictions[..., :2], heading], axis=-1) 

        states = transform_predictions_to_states(predictions, ego_state_history, self._future_horizon, self._step_interval)

        return states
    
    # Update compute_planner_trajectory()
    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        start_time = time.perf_counter()
        self._feature_building_runtimes.append(time.perf_counter() - start_time)
        start_time = time.perf_counter()
        ego_state = current_input.history.ego_states[-1]
        self._scenario_manager.update_ego_state(ego_state)
        self._scenario_manager.update_drivable_area_map()

        trajectory = self._run_planning_once(current_input)
        self._inference_runtimes.append(time.perf_counter() - start_time)

        return trajectory

    def fix_ego_trajectory_to_ground_truth(self, ego_state, current_input, outputs):
        # BUG: There may be discrepency between the exectued vs. recorded ego state. 
        # Use expert (ground-truth) plan from the scenario log
        # Replace ego prediction with expert (ground-truth) plan from scenario log
        gt_future = self._scenario.get_ego_future_trajectory(
            iteration=current_input.iteration.index,
            time_horizon=self._future_horizon,
            num_samples=int(self._future_horizon / self._step_interval),
        )
        # Transform GT from global to ego-local coordinates
        origin = ego_state.rear_axle.array  # [x, y]
        angle = ego_state.rear_axle.heading
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        gt_global = np.array([[s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading] for s in gt_future])
        gt_local_xy = (gt_global[:, :2] - origin) @ rot.T
        gt_local_heading = gt_global[:, 2] - angle
        gt_ego = torch.tensor(
            np.column_stack([gt_local_xy,
                            np.cos(gt_local_heading),
                            np.sin(gt_local_heading)]),
            dtype=outputs['prediction'].dtype,
            device=outputs['prediction'].device)
        outputs['prediction'][:, 0] = gt_ego  # overwrite ego trajectory in-place

        output_trajectories = outputs['prediction'][:, 0, :, :].detach().cpu().numpy().astype(np.float64)  # [B, T, 4]

        return output_trajectories 

    def _run_planning_once(self, current_input: PlannerInput):
        import time
        from diffusion_planner.safety.metrics_logger import (
            get_metrics_logger,
            min_capsule_separation_traj,
        )

        metrics = get_metrics_logger()
        token = getattr(self._scenario, "token", None) or "unknown"
        if token != self._metrics_token:
            if self._metrics_token is not None:
                metrics.end_scenario()
            metrics.begin_scenario(token, method=self._metrics_method)
            self._metrics_token = token

        metrics.begin_planner_call(sim_step=self._sim_step)

        step_start = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # Preprocess (prints [Preprocess] line if VERBOSE)
        inputs = self.planner_input_to_model_inputs(current_input)
        inputs = self.observation_normalizer(inputs)

        # Forward pass (prints [Forward] line if VERBOSE)
        _, outputs = self._planner(inputs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        step_time = time.time() - step_start

        self._sim_step += 1
        self._cumulative_time += step_time
        avg_time = self._cumulative_time / self._sim_step

        ego_state = current_input.history.ego_states[-1]

        # For methods without CBF logging, still record planned min capsule separation.
        try:
            cbf = getattr(self._config, "cbf", None)
            cbf_on = bool(cbf is not None and getattr(cbf, "enabled", False))
            if not cbf_on:
                pred = outputs["prediction"][0].detach().cpu().numpy()  # [P, T, 4]
                unnorm = self.observation_normalizer.inverse(inputs)
                valid = ~inputs["neighbor_current_mask"][0].bool().cpu().numpy()
                dims = unnorm["neighbor_agents_past"][0, :, -1, [7, 6]].cpu().numpy()
                nei_idx = np.where(valid)[0]
                if len(nei_idx):
                    trajs = np.concatenate(
                        [pred[0:1], pred[1:][nei_idx]], axis=0
                    )
                    nei_sizes = [(float(dims[i, 0]), float(dims[i, 1])) for i in nei_idx]
                    metrics.record_planned_min_separation(
                        min_capsule_separation_traj(trajs, nei_sizes)
                    )
                else:
                    metrics.record_planned_min_separation(float("inf"))
        except Exception:
            pass

        metrics.end_planner_call()

        output_trajectories = outputs['prediction'][:, 0, :, :].detach().cpu().numpy().astype(np.float64)  # [B, P, T, 4] -> [B, T, 4]
                    
        candidate_trajectories = self.output_trajectories_process(output_trajectories, ego_state)   # [B, T, 4] -> [B, T + 1, 3]


        trajectory = InterpolatedTrajectory(
            trajectory=self.outputs_to_trajectory(outputs, current_input.history.ego_states)
        )

        if self._render:
            # Extract valid neighbor predictions using mask set by decoder
            valid_mask = ~inputs["neighbor_current_mask"][0].cpu().numpy()  # True = valid

            # Toggle: True = constant-velocity extrapolation, False = diffusion model predictions
            use_cv_neighbor_pred = False

            if use_cv_neighbor_pred:
                # Constant-velocity extrapolation using unnormalized neighbor past
                unnorm_inputs = self.observation_normalizer.inverse(inputs)
                neighbor_past = unnorm_inputs["neighbor_agents_past"][0].cpu().numpy().astype(np.float64)  # [N_all, T_past, 8]
                neighbor_past = neighbor_past[:outputs['prediction'].shape[1] - 1]  # match predicted neighbor count
                neighbor_past = neighbor_past[valid_mask]
                T_future = outputs['prediction'].shape[2]
                dt = self._step_interval
                if len(neighbor_past) > 0:
                    pos_curr = neighbor_past[:, -1, :2]       # [N_valid, 2] ego-centric x, y
                    vx = neighbor_past[:, -1, 4]              # [N_valid] ego-centric vx
                    vy = neighbor_past[:, -1, 5]              # [N_valid] ego-centric vy
                    heading_curr = np.arctan2(neighbor_past[:, -1, 3], neighbor_past[:, -1, 2])
                    t_steps = np.arange(T_future) * dt        # [T_future]
                    cv_preds = np.zeros((len(neighbor_past), T_future, 3), dtype=np.float64)
                    cv_preds[:, :, 0] = pos_curr[:, 0:1] + vx[:, None] * t_steps[None, :]
                    cv_preds[:, :, 1] = pos_curr[:, 1:2] + vy[:, None] * t_steps[None, :]
                    cv_preds[:, :, 2] = heading_curr[:, None]
                    # ego-centric to global
                    origin = ego_state.rear_axle.array
                    angle = ego_state.rear_axle.heading
                    rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
                    cv_preds[..., :2] = np.matmul(cv_preds[..., :2], rot) + origin
                    cv_preds[..., 2] += angle
                    neighbor_preds_local = self._global_to_local(cv_preds, ego_state)
                else:
                    neighbor_preds_local = None
            else:
                # Use diffusion model's joint neighbor predictions
                neighbor_preds = outputs['prediction'][0, 1:, :, :].detach().cpu().numpy().astype(np.float64)  # [N, T, 4]
                neighbor_preds = neighbor_preds[valid_mask]
                if len(neighbor_preds) > 0:
                    heading = np.arctan2(neighbor_preds[..., 3], neighbor_preds[..., 2])[..., None]
                    neighbor_preds = np.concatenate([neighbor_preds[..., :2], heading], axis=-1)
                    origin = ego_state.rear_axle.array
                    angle = ego_state.rear_axle.heading
                    rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
                    neighbor_preds[..., :2] = np.matmul(neighbor_preds[..., :2], rot) + origin
                    neighbor_preds[..., 2] += angle
                    neighbor_preds_local = self._global_to_local(neighbor_preds, ego_state)
                else:
                    neighbor_preds_local = None

            # Compute collision timesteps using SAT distance
            from diffusion_planner.model.guidance.collision import distance_between_ego_and_neighbors
            with torch.no_grad():
                distances = distance_between_ego_and_neighbors(outputs['prediction'], inputs, shift_cog=True)
            # distances: [valid_neighbors * T], reshape to [N_valid, T] and find timesteps where any neighbor collides
            N_valid = int((~inputs["neighbor_current_mask"][0]).sum().item())
            T_pred = outputs['prediction'].shape[2] - 1  # exclude current state
            if N_valid > 0:
                dist_matrix = distances.reshape(N_valid, T_pred).cpu().numpy()
                collision_timesteps = np.where(dist_matrix.min(axis=0) < 0)[0]
            else:
                collision_timesteps = np.array([], dtype=int)

            self._imgs.append(
                self._scene_render.render_from_simulation(
                    current_input=current_input,
                    initialization=self._initialization,
                    route_roadblock_ids=self._scenario_manager.get_route_roadblock_ids(),
                    scenario=self._scenario,
                    iteration=current_input.iteration.index,
                    planning_trajectory=self._global_to_local(trajectory, ego_state),
                    candidate_trajectories=self._global_to_local(
                        candidate_trajectories[:], ego_state
                    ),
                    candidate_index=0,
                    predictions=neighbor_preds_local,
                    collision_timesteps=collision_timesteps,
                    return_img=True,
                )
            )

            # Diffusion denoising visualization
            if (self._vis.diffusion
                    and "diffusion_intermediates" in outputs
                ):
                self._render_diffusion_intermediates(
                    outputs["diffusion_intermediates"],
                    valid_mask, ego_state, current_input,
                )

        return trajectory

    def _render_diffusion_intermediates(self, intermediates, valid_mask, ego_state, current_input):
        """Render each diffusion denoising step using PLUTO backdrop."""
        import imageio
        import matplotlib.pyplot as plt

        diffusion_imgs = []
        total_steps = len(intermediates)
        print(f"total_steps: {total_steps}", flush=True)

        # Save history length to undo extra appends from repeated render() calls
        history_len = len(self._scene_render._history_trajectory)
        expert_len = len(self._scene_render._expert_history_trajectory)

        for step_idx, x_step in enumerate(intermediates):
            # x_step: [B, P, T, 4] (unnormalized, ego-local x/y/cos/sin)
            is_final = (step_idx == total_steps - 1)

            # Ego trajectory in ego-local coords
            ego_traj_local = x_step[0, 0, :, :2].detach().cpu().numpy()  # [T, 2]

            # Neighbor trajectories for valid neighbors
            neighbor_trajs_raw = x_step[0, 1:, :, :].detach().cpu().numpy()  # [N, T, 4]
            neighbor_trajs_raw = neighbor_trajs_raw[valid_mask]
            if len(neighbor_trajs_raw) > 0:
                ntraj_local = neighbor_trajs_raw[..., :2]  # [N_valid, T, 2]
                neighbor_trajs_local = [ntraj_local[i] for i in range(len(ntraj_local))]
            else:
                neighbor_trajs_local = None

            # Render base PLUTO scene (map, agents, no planning trajectory)
            # return_img=None returns (fig, ax) for us to overlay on
            fig, ax = self._scene_render.render_from_simulation(
                current_input=current_input,
                initialization=self._initialization,
                route_roadblock_ids=self._scenario_manager.get_route_roadblock_ids(),
                scenario=self._scenario,
                iteration=current_input.iteration.index,
                planning_trajectory=None,
                candidate_trajectories=None,
                candidate_index=None,
                predictions=None,
                collision_timesteps=None,
                return_img=None,
            )
            self._scene_render.render_diffusion_frame(
                ax, ego_traj_local, neighbor_trajs_local,
                step_idx, total_steps, is_final=is_final,
            )

            # Capture image
            fig.canvas.draw()
            w, h = fig.get_size_inches() * fig.get_dpi()
            frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(
                int(h), int(w), 3
            )
            diffusion_imgs.append(frame)
            plt.close(fig)

            # Undo history append from render() to avoid duplicates
            self._scene_render._history_trajectory = self._scene_render._history_trajectory[:history_len]
            self._scene_render._expert_history_trajectory = self._scene_render._expert_history_trajectory[:expert_len]

        # Save diffusion denoising video
        vis_suffix = "_diffusion" if self._vis.diffusion else ""
        fname = f"{self._scenario.token}{vis_suffix}.mp4"
        save_path = self.video_dir / fname
        print(f"len(diffusion_imgs): {len(diffusion_imgs)}", flush=True)
        imageio.mimsave(save_path, diffusion_imgs, fps=2)
        print(f"\nSaved PLUTO diffusion denoising video ({total_steps} frames) to {save_path}\n")
        exit()

    def output_trajectories_process(self, output_trajectories, ego_state):
        """
        output_trajectories: [N, T, 4] local x, y, cos, sin

        results:
        candidate_trajectories: [N, T, 3] global x y heading
        """
        heading = np.arctan2(output_trajectories[..., 3], output_trajectories[..., 2])[..., None]
        output_trajectories = np.concatenate([output_trajectories[..., :2], heading], axis=-1)

        # to global
        origin = ego_state.rear_axle.array
        angle = ego_state.rear_axle.heading
        rot_mat = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        output_trajectories[..., :2] = (
            np.matmul(output_trajectories[..., :2], rot_mat) + origin
        )
        output_trajectories[..., 2] += angle

        output_trajectories = np.concatenate(
            [output_trajectories[..., 0:1, :], output_trajectories],
            axis=-2,
        )

        return output_trajectories

    def _global_to_local(self, global_trajectory: np.ndarray, ego_state: EgoState):
        if isinstance(global_trajectory, InterpolatedTrajectory):
            states: List[EgoState] = global_trajectory.get_sampled_trajectory()
            global_trajectory = np.stack(
                [
                    np.array(
                        [state.rear_axle.x, state.rear_axle.y, state.rear_axle.heading]
                    )
                    for state in states
                ],
                axis=0,
            )

        origin = ego_state.rear_axle.array
        angle = ego_state.rear_axle.heading
        rot_mat = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        position = np.matmul(global_trajectory[..., :2] - origin, rot_mat)
        heading = global_trajectory[..., 2] - angle

        return np.concatenate([position, heading[..., None]], axis=-1)

    def generate_planner_report(self, clear_stats: bool = True) -> PlannerReport:
        """
        Called at the end of each scenario
        """
        try:
            from diffusion_planner.safety.metrics_logger import get_metrics_logger
            get_metrics_logger().end_scenario()
            self._metrics_token = None
        except Exception:
            pass

        # Reset planning step counter for diversity visualization
        global _planning_step, scenario_counter
        _planning_step = 0
        scenario_counter += 1

        # Collect slack data before resetting MPC
        import json as _json
        try:
            from diffusion_planner.safety.pc_diffuser.receding_qp import mpc as rmpc
            if rmpc is not None and hasattr(rmpc, 'slack_history'):
                # Flush last sim step buffer
                if rmpc._current_step_slacks:
                    rmpc.slack_history.append(rmpc._current_step_slacks)
                    rmpc._current_step_slacks = []
                self._all_slack_data.append({
                    'scenario': scenario_counter,
                    'slack_history': [list(s) for s in rmpc.slack_history],
                })
                rmpc.slack_history.clear()
        except ImportError:
            pass

        # Collect slack data from LQR-CBF tracker
        try:
            from diffusion_planner.safety.pc_diffuser.lqr_tracker_cbf_modular import _tracker as lqr_cbf
            if lqr_cbf is not None and hasattr(lqr_cbf, '_cbf'):
                cbf = lqr_cbf._cbf
                if cbf._current_step_slacks:
                    cbf.slack_history.append(cbf._current_step_slacks)
                    cbf._current_step_slacks = []
                self._all_slack_data.append({
                    'scenario': scenario_counter,
                    'source': 'lqr_cbf',
                    'slack_history': [list(s) for s in cbf.slack_history],
                })
                cbf.slack_history.clear()
        except ImportError:
            pass

        # Save slack data to JSON (per-run dir via SLACK_LOG_DIR, with file lock)
        import fcntl
        slack_dir = os.environ.get('SLACK_LOG_DIR',
                                   os.path.join(os.path.dirname(__file__), '../../logs'))
        os.makedirs(slack_dir, exist_ok=True)
        slack_path = os.path.join(slack_dir, 'slack_history.json')
        lock_path = slack_path + '.lock'
        with open(lock_path, 'w') as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                existing = []
                if os.path.exists(slack_path):
                    with open(slack_path) as rf:
                        existing = _json.load(rf)
                existing.extend(self._all_slack_data)
                with open(slack_path, 'w') as wf:
                    _json.dump(existing, wf, indent=2)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

        # Reset MPC and prev_ego_state for next scenario
        from diffusion_planner.safety.mpc_cbf.mpc import reset_mpc
        from diffusion_planner.data_process.data_processor import reset_prev_ego_state
        
        reset_mpc()
        reset_prev_ego_state()
        
        # Pluto Code
        if clear_stats:
            self._compute_trajectory_runtimes: List[float] = []
            self._feature_building_runtimes = []
            self._inference_runtimes = []

        if self._render:
            import imageio
            vis_suffix = "_diffusion" if self._vis.diffusion else ""
            fname = f"{self._scenario.token}{vis_suffix}.mp4"
            fpath = self.video_dir / fname
            imageio.mimsave(fpath, self._imgs, fps=10)
            print("\n video saved to ", fpath)

        # Call parent implementation
        return super().generate_planner_report(clear_stats=clear_stats)