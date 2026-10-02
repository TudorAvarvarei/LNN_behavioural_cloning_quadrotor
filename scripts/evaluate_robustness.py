#!/usr/bin/env python3
"""Evaluation-only initial-state, noise, timing, dropout, and recovery sweeps."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.io import software_metadata, write_csv, write_json
from analysis.metrics import HoverCriteria
from analysis.models import load_model_bundle
from analysis.plotting import plot_robustness_csv
from analysis.robustness import DEFAULT_INITIAL_CONDITION_SCALES, robustness_summary
from analysis.rollout import (
    HoverPerturbation,
    ObservationDropout,
    ObservationNoise,
    RolloutOptions,
    evaluate_closed_loop,
    generate_scaled_starts,
    scale_initial_condition,
)


def _floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _features(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _triple(value: str) -> tuple[float, float, float]:
    result = tuple(float(item) for item in value.split(","))
    if len(result) != 3:
        raise argparse.ArgumentTypeError("Expected x,y,z.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["initial_conditions", "observation_noise", "dt", "integration_dt", "actuator_delay", "dynamics", "external_moment_blanking", "dropout", "perturbation"],
        required=True,
    )
    parser.add_argument("--levels", type=_floats)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--integration-dt", type=float, help="Fixed physics substep for controller-period sweeps.")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--dwell-time", type=float, default=0.5)
    parser.add_argument("--position-tolerance", type=float, default=0.25)
    parser.add_argument("--velocity-tolerance", type=float, default=0.25)
    parser.add_argument("--attitude-tolerance", type=float, default=0.3)
    parser.add_argument("--angular-rate-tolerance", type=float)
    parser.add_argument("--near-target-scale", type=float, default=2.0)
    parser.add_argument("--scale-component", choices=["all", "position", "velocity", "attitude", "angular_rates"], default="all")
    parser.add_argument("--features", type=_features, default=())
    parser.add_argument("--dropout-mode", choices=["zero", "freeze"], default="zero")
    parser.add_argument("--dropout-trigger", choices=["time", "near_target", "settled_hover"], default="time")
    parser.add_argument("--dropout-onset", type=float, default=1.0)
    parser.add_argument("--model-timespan-mode", choices=["matched", "nominal"], default="matched")
    parser.add_argument("--nominal-model-dt", type=float)
    parser.add_argument("--perturb-position", type=_triple, default=(1.0, 0.0, 0.0))
    parser.add_argument("--perturb-velocity", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--perturb-attitude", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--perturb-rates", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--record-hidden", action="store_true")
    parser.add_argument("--fixed-aerodynamics", action="store_true", help="Randomize rigid-body/actuator parameters but keep aerodynamic coefficients fixed.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    if args.levels is None:
        args.levels = {
            "initial_conditions": list(DEFAULT_INITIAL_CONDITION_SCALES),
            "observation_noise": [0.0, 0.001, 0.003],
            "dt": [0.005, 0.0075, 0.01, 0.015, 0.02],
            "integration_dt": [0.01, 0.005, 0.0025, 0.001],
            "actuator_delay": [0.0, 1.0],
            "dynamics": [0.0, 0.1, 0.2],
            "external_moment_blanking": [0.0, 1.0],
            "dropout": [0.0, 0.1, 0.2, 0.5],
            "perturbation": [0.0, 0.5, 1.0, 1.5],
        }[args.mode]

    device = torch.device(args.device)
    model, config, checkpoint_path, config_path = load_model_bundle(
        args.checkpoint, args.project_root.resolve(), device, config_path=args.config
    )
    criteria = HoverCriteria(
        args.position_tolerance, args.velocity_tolerance, args.attitude_tolerance,
        args.angular_rate_tolerance, args.dwell_time,
    )
    nominal_starts = generate_scaled_starts(args.episodes, args.seed)
    rows = []
    level_key = {
        "initial_conditions": "initial_condition_scale",
        "observation_noise": "observation_noise_std",
        "dt": "evaluation_dt",
        "integration_dt": "integration_dt",
        "actuator_delay": "actuator_delay_steps",
        "dynamics": "dynamics_randomization_factor",
        "external_moment_blanking": "external_moments_blanked",
        "dropout": "dropout_duration",
        "perturbation": "perturbation_scale",
    }[args.mode]

    for level in args.levels:
        options = RolloutOptions(
            dt=args.dt,
            integration_dt=args.integration_dt,
            duration=args.duration,
            record_hidden=args.record_hidden,
        )
        starts = nominal_starts.copy()
        scales = {"position_scale": 1.0, "velocity_scale": 1.0, "attitude_scale": 1.0, "angular_rate_scale": 1.0}
        if args.mode == "initial_conditions":
            selected = ("position", "velocity", "attitude", "angular_rate") if args.scale_component == "all" else (args.scale_component.rstrip("s"),)
            for name in selected:
                scales[f"{name}_scale"] = level
            starts = np.asarray([scale_initial_condition(state, **scales) for state in nominal_starts])
        elif args.mode == "observation_noise":
            options = replace(options, observation_noise=ObservationNoise(level, args.features))
        elif args.mode == "dt":
            options = replace(
                options, dt=level, model_timespan_mode=args.model_timespan_mode,
                nominal_model_dt=args.nominal_model_dt or args.dt,
            )
        elif args.mode == "integration_dt":
            options = replace(options, integration_dt=level)
        elif args.mode == "actuator_delay":
            delay_steps = int(round(level))
            if delay_steps < 0 or not np.isclose(level, delay_steps):
                raise SystemExit("Actuator-delay levels must be non-negative whole numbers of controller steps.")
            options = replace(options, actuator_delay_steps=delay_steps)
        elif args.mode == "dynamics":
            options = replace(
                options,
                dynamics_randomization_factor=level,
                randomize_aerodynamic_coefficients=not args.fixed_aerodynamics,
            )
        elif args.mode == "external_moment_blanking":
            if level not in {0.0, 1.0}:
                raise SystemExit("External-moment blanking levels must be 0 (observed) or 1 (blanked).")
            options = replace(
                options,
                blank_observation_features=("Mx_ext", "My_ext", "Mz_ext") if level == 1.0 else (),
            )
        elif args.mode == "dropout":
            if not args.features:
                raise SystemExit("--features is required for dropout sweeps.")
            options = replace(options, observation_dropout=ObservationDropout(
                args.features, args.dropout_mode, level, args.dropout_onset, args.dropout_trigger
            ))
        elif args.mode == "perturbation":
            scaled = lambda values: tuple(level * value for value in values)
            options = replace(options, perturbation=HoverPerturbation(
                scaled(args.perturb_position), scaled(args.perturb_velocity),
                scaled(args.perturb_attitude), scaled(args.perturb_rates), True, None,
            ))
        condition_dir = args.output_dir / f"{level_key}_{level:g}"
        summary, _, _ = evaluate_closed_loop(
            model, config, checkpoint_path, config_path, args.project_root.resolve(),
            condition_dir, device, args.episodes, args.seed, criteria, options,
            starts=starts, **scales,
            near_target_scale=args.near_target_scale,
        )
        rows.append({level_key: level, **summary, "result_dir": str(condition_dir)})

    nominal_level = {
        "initial_conditions": 1.0,
        "observation_noise": 0.0,
        "dt": args.dt,
        "integration_dt": args.dt,
        "actuator_delay": 0.0,
        "dynamics": 0.0,
        "external_moment_blanking": 0.0,
        "dropout": 0.0,
        "perturbation": 0.0,
    }[args.mode]
    baseline_matches = [index for index, value in enumerate(args.levels) if np.isclose(value, nominal_level)]
    if not baseline_matches:
        raise SystemExit(f"Robustness levels must include the nominal baseline {nominal_level:g}.")
    payload = robustness_summary(rows, level_key, baseline_index=baseline_matches[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "robustness.csv", payload["conditions"])
    write_json(args.output_dir / "robustness.json", payload)
    write_json(args.output_dir / "metadata.json", {
        **software_metadata(args.project_root.resolve()),
        "analysis": "robustness_sweep",
        "mode": args.mode,
        "levels": args.levels,
        "episodes_per_level": args.episodes,
        "evaluation_seed": args.seed,
        "checkpoint_path": str(checkpoint_path),
        "paired_initial_conditions": True,
        "model_timespan_mode": args.model_timespan_mode,
    })
    if args.plot:
        plot_robustness_csv(args.output_dir / "robustness.csv", level_key, args.output_dir / "robustness_success.png")
    print(f"Wrote {len(rows)} paired robustness conditions to {args.output_dir}")


if __name__ == "__main__":
    main()
