# Prediction-error module

Configurable, temporally correlated errors for **surrounding-agent** future trajectories. Ego is left unchanged by default so path-consistent PC-Diffuser filtering can absorb uncertainty through neighbor channels only.

## Model assumptions

1. **Body-frame errors.** For each neighbor, errors are expressed in that agent’s instantaneous heading frame: longitudinal (along `cos/sin`) and lateral (to the left). This keeps “speed error” vs “lane offset” interpretable.
2. **Temporally correlated acceleration.** Longitudinal/lateral acceleration errors follow independent AR(1) processes with shared coefficient `rho_accel` (default `0.92`). Stationary stds are `sigma_a_lon` / `sigma_a_lat`.
3. **Kinematic integration (default).** Velocity and position errors are obtained by discrete integration of those accelerations (`v += a·dt`, `p += v·dt`). This yields physically plausible, smooth path deviations rather than i.i.d. position jitter.
4. **Optional residual noise.** Small white `sigma_v_*` / `sigma_p_*` terms can be added after integration to represent model mismatch beyond a double integrator.
5. **Heading held fixed.** Only `(x, y)` are shifted; `(cos, sin)` are re-normalized but not reoriented. This avoids inconsistent yaw from lateral slip while remaining sufficient for capsule clearance tests.
6. **Ego frozen.** Agent index `0` is never perturbed unless `perturb_ego=True`.
7. **Synthetic, not calibrated.** Presets are reproducible intensity ladders for stress tests / ablations, **not** fitted residual statistics from nuPlan logs. Calibration is future work.
8. **Open-loop.** Perturbations do not react to ego; they model open-loop prediction error on neighbor futures.

## Presets

| Name | Role | Approx. accel std (lon / lat) |
|------|------|-------------------------------|
| `zero` | Control / identity | 0 / 0 |
| `low` | Mild misprediction | 0.3 / 0.15 m/s² |
| `medium` | Typical residual scale | 0.8 / 0.4 m/s² |
| `high` | Aggressive / miscalibrated | 1.8 / 0.9 m/s² |

All non-zero presets use `rho_accel=0.92`, `dt=0.1`. Seeds are set via `get_preset(name, seed=...)`.

## API sketch

```python
from diffusion_planner.safety.uncertainty import (
    get_preset, perturb_neighbor_trajectories, PredictionErrorModel
)

x = ...  # [P,H,4] or [B,P,H,4] — (x, y, cos, sin)
x_pert = perturb_neighbor_trajectories(x, "medium", seed=0)

# Or explicit config
cfg = get_preset("high", seed=1)
model = PredictionErrorModel(cfg)
x_pert = model.perturb(x)
```

## Wiring into PC-Diffuser

Perturbation is applied inside `LQRTrackerCBF.__call__` **before** selective critical-agent
selection and the CBF QP, so both see corrupted neighbor futures (ego unchanged).

Enable via Hydra:

```bash
planner.diffusion_planner.config.cbf.prediction_error_preset=medium
planner.diffusion_planner.config.cbf.prediction_error_seed=0
```

or environment variables (override when constructor args are left null):

```bash
export PC_DIFFUSER_PRED_ERROR=medium
export PC_DIFFUSER_PRED_ERROR_SEED=0
```

Vis sweep (PC-Diffuser only, all presets):

```bash
# from PC-Diffuser repo root, on a GPU node
bash scripts/run_vis_pc_pred_error_2gpu.sh
```

## Tests & visualizations

```bash
cd diffusion-planner-cbf
PYTHONPATH=. python -m pytest tests/test_prediction_error.py -v
PYTHONPATH=. python scripts/visualize_prediction_error.py
# figures → fig/uncertainty/
```
