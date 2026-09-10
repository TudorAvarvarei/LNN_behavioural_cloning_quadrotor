#!/usr/bin/env python3
"""Run open-loop, closed-loop, and efficiency BC evaluation from the CLI."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.efficiency import benchmark_inference
from analysis.io import software_metadata, write_csv, write_json
from analysis.metrics import HoverCriteria
from analysis.models import architecture_name, load_model_bundle
from analysis.open_loop import evaluate_open_loop, prepare_test_arrays
from analysis.plotting import plot_result_directory
from analysis.rollout import (
    HoverPerturbation,
    ObservationDropout,
    ObservationNoise,
    RolloutOptions,
    evaluate_closed_loop,
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip("-").lower()


def _csv_tuple(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _triple(value: str) -> tuple[float, float, float]:
    values = tuple(float(item) for item in value.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated numbers.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comprehensive fixed-hover BC evaluation.")
    parser.add_argument("--checkpoint", action="append", required=True, help="Checkpoint path/stem; repeat for multiple models.")
    parser.add_argument("--label", action="append", help="Optional label corresponding to each --checkpoint.")
    parser.add_argument("--config", action="append", help="Optional saved YAML corresponding to each checkpoint.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "bc_evaluation")
    parser.add_argument("--mode", choices=["both", "open-loop", "closed-loop", "efficiency"], default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--open-loop-episodes", type=int)
    parser.add_argument("--dataset-path")
    parser.add_argument("--dataset-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--integration-method", default="rk4")
    parser.add_argument("--implicit-iterations", type=int, default=1)
    parser.add_argument("--position-tolerance", type=float, default=0.25, help="Existing simulator default.")
    parser.add_argument("--velocity-tolerance", type=float, default=0.25, help="Existing simulator default.")
    parser.add_argument("--attitude-tolerance", type=float, default=0.3, help="Roll/pitch norm; yaw excluded; existing default.")
    parser.add_argument("--angular-rate-tolerance", type=float, default=None, help="Disabled by default because legacy success did not use it.")
    parser.add_argument("--dwell-time", type=float, default=0.5, help="Evaluation-only dwell requirement in seconds.")
    parser.add_argument("--near-target-scale", type=float, default=2.0, help="Multiplier on final hover tolerances for approach/failure analysis.")
    parser.add_argument("--position-scale", type=float, default=1.0)
    parser.add_argument("--velocity-scale", type=float, default=1.0)
    parser.add_argument("--attitude-scale", type=float, default=1.0)
    parser.add_argument("--angular-rate-scale", type=float, default=1.0)
    parser.add_argument("--record-hidden", action="store_true")
    parser.add_argument("--record-internal", action="store_true")
    parser.add_argument("--observation-noise", type=float, default=0.0, help="Physical-observation standard deviation.")
    parser.add_argument("--noise-features", type=_csv_tuple, default=())
    parser.add_argument("--dropout-features", type=_csv_tuple, default=())
    parser.add_argument("--dropout-mode", choices=["zero", "freeze"], default="zero")
    parser.add_argument("--dropout-duration", type=float, default=0.0)
    parser.add_argument("--dropout-onset", type=float)
    parser.add_argument("--dropout-trigger", choices=["time", "near_target", "settled_hover"], default="time")
    parser.add_argument("--model-timespan-mode", choices=["matched", "nominal"], default="matched")
    parser.add_argument("--nominal-model-dt", type=float)
    parser.add_argument("--timing-jitter-std", type=float, default=0.0)
    parser.add_argument("--perturb-position", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--perturb-velocity", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--perturb-attitude", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--perturb-rates", type=_triple, default=(0.0, 0.0, 0.0))
    parser.add_argument("--perturb-onset", type=float)
    parser.add_argument("--perturb-after-hover", action="store_true")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--timing-iterations", type=int, default=1000)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = args.label or []
    configs = args.config or []
    if labels and len(labels) != len(args.checkpoint):
        raise SystemExit("When supplied, --label must be repeated once per --checkpoint.")
    if configs and len(configs) != len(args.checkpoint):
        raise SystemExit("When supplied, --config must be repeated once per --checkpoint.")
    device = torch.device(args.device)
    comparison_rows = []
    for index, checkpoint in enumerate(args.checkpoint):
        label = labels[index] if labels else Path(checkpoint).stem
        model_dir = args.output_dir / _slug(label)
        config_path = configs[index] if configs else None
        model, config, checkpoint_path, resolved_config = load_model_bundle(
            checkpoint, args.project_root.resolve(), device, config_path=config_path
        )
        combined = {"label": label, "architecture": architecture_name(config), "checkpoint_path": str(checkpoint_path)}

        if args.mode in {"both", "open-loop"}:
            summary, _ = evaluate_open_loop(
                checkpoint_path, args.project_root.resolve(), model_dir / "open_loop", device,
                config_path=resolved_config, dataset_path=args.dataset_path,
                max_episodes=args.open_loop_episodes, seed=args.seed,
                save_predictions=not args.no_save_predictions,
                dataset_split=args.dataset_split,
            )
            combined.update(summary)

        if args.mode in {"both", "closed-loop"}:
            criteria = HoverCriteria(
                position_tolerance=args.position_tolerance,
                velocity_tolerance=args.velocity_tolerance,
                attitude_tolerance=args.attitude_tolerance,
                angular_rate_tolerance=args.angular_rate_tolerance,
                dwell_time=args.dwell_time,
            )
            dropout = None
            if args.dropout_features and args.dropout_duration > 0:
                dropout = ObservationDropout(
                    features=args.dropout_features, mode=args.dropout_mode,
                    duration=args.dropout_duration, onset_time=args.dropout_onset,
                    trigger=args.dropout_trigger,
                )
            perturbation = None
            perturb_values = args.perturb_position + args.perturb_velocity + args.perturb_attitude + args.perturb_rates
            if any(abs(value) > 0 for value in perturb_values):
                perturbation = HoverPerturbation(
                    position_offset=args.perturb_position,
                    velocity_impulse=args.perturb_velocity,
                    attitude_offset=args.perturb_attitude,
                    angular_rate_impulse=args.perturb_rates,
                    after_settled_hover=args.perturb_after_hover or args.perturb_onset is None,
                    onset_time=args.perturb_onset,
                )
            options = RolloutOptions(
                dt=args.dt, duration=args.duration,
                integration_method=args.integration_method,
                implicit_iterations=args.implicit_iterations,
                model_timespan_mode=args.model_timespan_mode,
                nominal_model_dt=args.nominal_model_dt,
                timing_jitter_std=args.timing_jitter_std,
                observation_noise=ObservationNoise(args.observation_noise, args.noise_features),
                observation_dropout=dropout, perturbation=perturbation,
                record_hidden=args.record_hidden, record_internal=args.record_internal,
            )
            summary, _, _ = evaluate_closed_loop(
                model, config, checkpoint_path, resolved_config, args.project_root.resolve(),
                model_dir / "closed_loop", device, args.episodes, args.seed, criteria, options,
                position_scale=args.position_scale, velocity_scale=args.velocity_scale,
                attitude_scale=args.attitude_scale, angular_rate_scale=args.angular_rate_scale,
                near_target_scale=args.near_target_scale,
            )
            combined.update(summary)

        if args.mode in {"both", "efficiency"}:
            inputs, _, _ = prepare_test_arrays(
                config, args.project_root.resolve(), dataset_path=args.dataset_path,
                max_episodes=1, seed=args.seed, dataset_split=args.dataset_split,
            )
            efficiency = benchmark_inference(
                model, torch.as_tensor(inputs), device, checkpoint_path,
                nominal_dt=args.dt, warmup=args.warmup, iterations=args.timing_iterations,
            )
            efficiency_dir = model_dir / "efficiency"
            efficiency_dir.mkdir(parents=True, exist_ok=True)
            write_json(efficiency_dir / "metadata.json", {
                **software_metadata(args.project_root.resolve()),
                "analysis": "controller_inference_efficiency",
                "architecture": architecture_name(config),
                "checkpoint_path": str(checkpoint_path),
                "training_seed": config.get("training", {}).get("seed"),
            })
            write_json(efficiency_dir / "summary.json", efficiency)
            write_csv(efficiency_dir / "summary.csv", [efficiency])
            (efficiency_dir / "figures").mkdir(exist_ok=True)
            combined.update(efficiency)

        write_json(model_dir / "combined_summary.json", combined)
        comparison_rows.append(combined)
        if args.plot:
            for analysis_name in ("open_loop", "closed_loop"):
                directory = model_dir / analysis_name
                if directory.exists():
                    plot_result_directory(directory)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "comparison_summary.csv", comparison_rows)
    write_json(args.output_dir / "comparison_summary.json", {"models": comparison_rows})
    for row in comparison_rows:
        print(row)


if __name__ == "__main__":
    main()
