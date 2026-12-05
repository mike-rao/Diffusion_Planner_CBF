#!/usr/bin/env python3
"""Visualize prediction-error presets on synthetic neighbor futures.

Writes figures under ``fig/uncertainty/`` (or ``--out-dir``).

Example:
  PYTHONPATH=. python scripts/visualize_prediction_error.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diffusion_planner import PROJECT_ROOT
from diffusion_planner.safety.uncertainty import get_preset, perturb_neighbor_trajectories


def make_scene(H: int = 40, dt: float = 0.1) -> np.ndarray:
    """Synthetic [P,H,4] scene: ego + 3 neighbors."""
    P = 4
    t = np.arange(H) * dt
    x = np.zeros((P, H, 4), dtype=np.float64)
    # ego along x
    x[0, :, 0] = 10.0 + 12.0 * t
    x[0, :, 2] = 1.0
    # neighbors: parallel lanes / merging-ish
    specs = [
        (10.0, 3.5, 11.0, 0.0),
        (5.0, -3.5, 10.0, 0.05),
        (15.0, 0.0, 9.0, -0.08),
    ]
    for i, (x0, y0, v, yaw) in enumerate(specs, start=1):
        x[i, :, 0] = x0 + v * t * np.cos(yaw)
        x[i, :, 1] = y0 + v * t * np.sin(yaw)
        x[i, :, 2] = np.cos(yaw)
        x[i, :, 3] = np.sin(yaw)
    return x


def plot_overlay(ax, nominal, perturbed, title: str):
    ax.plot(nominal[0, :, 0], nominal[0, :, 1], "k-", lw=2, label="ego (unperturbed)")
    colors = ["C0", "C1", "C2", "C3"]
    for p in range(1, nominal.shape[0]):
        ax.plot(
            nominal[p, :, 0],
            nominal[p, :, 1],
            color=colors[p % len(colors)],
            ls="--",
            alpha=0.7,
            label=f"nbr{p} nominal",
        )
        ax.plot(
            perturbed[p, :, 0],
            perturbed[p, :, 1],
            color=colors[p % len(colors)],
            ls="-",
            lw=2,
            label=f"nbr{p} perturbed",
        )
        ax.scatter(perturbed[p, -1, 0], perturbed[p, -1, 1], color=colors[p % len(colors)], s=20)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")


def plot_error_timeseries(ax, nominal, perturbed, preset_name: str):
    """Longitudinal / lateral body-frame displacement of neighbor 1."""
    n = nominal[1]
    p = perturbed[1]
    dx = p[:, 0] - n[:, 0]
    dy = p[:, 1] - n[:, 1]
    c, s = n[:, 2], n[:, 3]
    d_lon = dx * c + dy * s
    d_lat = -dx * s + dy * c
    t = np.arange(len(d_lon)) * 0.1
    ax.plot(t, d_lon, label="Δ lon [m]")
    ax.plot(t, d_lat, label="Δ lat [m]")
    ax.set_title(f"{preset_name}: neighbor-1 body-frame position error")
    ax.set_xlabel("t [s]")
    ax.grid(True, alpha=0.3)
    ax.legend()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(PROJECT_ROOT) / "fig" / "uncertainty",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    nominal = make_scene()
    presets = ["zero", "low", "medium", "high"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, name in zip(axes.ravel(), presets):
        pert = perturb_neighbor_trajectories(nominal, name, seed=args.seed)
        plot_overlay(ax, nominal, pert, f"preset={name} (seed={args.seed})")
        # ego unchanged check annotation
        ego_err = np.linalg.norm(pert[0, :, :2] - nominal[0, :, :2])
        ax.text(
            0.02,
            0.98,
            f"ego Δ={ego_err:.2e}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
    out1 = args.out_dir / f"traj_overlay_seed{args.seed}.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)

    fig2, axes2 = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for ax, name in zip(axes2.ravel(), presets):
        pert = perturb_neighbor_trajectories(nominal, name, seed=args.seed)
        plot_error_timeseries(ax, nominal, pert, name)
    out2 = args.out_dir / f"body_errors_seed{args.seed}.png"
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)

    # Multi-sample cloud for medium
    fig3, ax3 = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax3.plot(nominal[0, :, 0], nominal[0, :, 1], "k-", lw=2, label="ego")
    ax3.plot(nominal[1, :, 0], nominal[1, :, 1], "b--", label="nbr1 nominal")
    for s in range(12):
        pert = perturb_neighbor_trajectories(nominal, "medium", seed=s)
        ax3.plot(pert[1, :, 0], pert[1, :, 1], "b-", alpha=0.25)
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.set_title("medium preset: 12 neighbor-1 samples")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    out3 = args.out_dir / "medium_sample_cloud.png"
    fig3.savefig(out3, dpi=150)
    plt.close(fig3)

    print("Wrote:")
    print(" ", out1)
    print(" ", out2)
    print(" ", out3)


if __name__ == "__main__":
    main()
