"""Command-line interface for RoboAdapt."""

import argparse
import json
from pathlib import Path

from . import __version__
from .control import POLICIES, SCRIPTED_BASELINES
from .scenarios import SCENARIOS

DEFAULT_CASES = "clean,shift@0.25,shift@0.7,impulse@0.25,impulse@0.7,delay@0.7,combined@0.55,combined@0.85"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roboadapt", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    modes = parser.add_subparsers(dest="command", required=True)

    demo = modes.add_parser("demo", help="Run one simulated episode")
    demo.add_argument("--policy", choices=POLICIES, default="gated")
    demo.add_argument("--scenario", choices=SCENARIOS, default="shift")
    demo.add_argument("--severity", type=float, default=0.7)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--horizon", type=int, default=100)
    demo.add_argument("--checkpoint", type=Path)
    render = demo.add_mutually_exclusive_group()
    render.add_argument("--viewer", action="store_true", help="Open the native SAPIEN viewer")
    render.add_argument("--video", type=Path, help="Record an MP4")
    demo.add_argument("--render-backend", choices=("cpu", "gpu"), default="cpu")
    demo.add_argument("--manual", action="store_true", help="Inject the chosen scenario with I in the viewer")

    bench = modes.add_parser("benchmark", help="Run matched-seed evaluation and make an HTML report")
    bench.add_argument("--policies", default=",".join(SCRIPTED_BASELINES))
    bench.add_argument("--cases", default=DEFAULT_CASES, help="Comma-separated scenario@severity cases")
    bench.add_argument("--seed-start", type=int, default=0)
    bench.add_argument("--seeds", type=int, default=16, help="Number of consecutive seeds")
    bench.add_argument("--horizon", type=int, default=100)
    bench.add_argument("--trace-seeds", type=int, default=2, help="Record traces for the first N seeds per group")
    bench.add_argument("--rebuild-scene", action="store_true", help="Recreate the physics scene before each episode")
    bench.add_argument("--baseline", choices=POLICIES, help="Paired reference. Defaults to nominal if selected, otherwise the first policy.")
    bench.add_argument("--ppo-checkpoint", type=Path)
    bench.add_argument("--residual-checkpoint", type=Path)
    bench.add_argument("--output", type=Path, required=True)

    factorial = modes.add_parser("factorial", help="Estimate force × replay interactions from a benchmark")
    factorial.add_argument("benchmark", type=Path, help="Directory containing the benchmark artifacts")
    factorial.add_argument("--severity", type=float, required=True)
    factorial.add_argument("--output", type=Path, required=True)

    grasp = modes.add_parser("grasp-stress", help="Compare grasp controllers under directional force pulses")
    grasp.add_argument("--payloads", default="cube", help="Comma-separated payload names")
    grasp.add_argument("--angles", default="0,90,180,270", help="Comma-separated degrees relative to finger-1 opening axis")
    grasp.add_argument("--forces", default="12,18", help="Comma-separated force magnitudes in newtons")
    grasp.add_argument("--onsets", default="early,late", help="Comma-separated onsets: early, late, transport")
    grasp.add_argument("--seed-start", type=int, default=400)
    grasp.add_argument("--seeds", type=int, default=12)
    grasp.add_argument("--horizon", type=int, default=100)
    grasp.add_argument("--trace-seeds", type=int, default=1)
    grasp.add_argument("--workers", type=int, default=1)
    grasp.add_argument("--figures", action="store_true", help="Save publication figures with Matplotlib")
    grasp.add_argument("--output", type=Path, required=True)

    train = modes.add_parser("train", help="Train direct or detector-gated residual PPO")
    train.add_argument("--policy", choices=("ppo", "residual"), default="residual")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--steps", type=int, default=16_384)
    train.add_argument("--rollout-steps", type=int, default=256)
    train.add_argument("--horizon", type=int, default=100)
    train.add_argument("--epochs", type=int, default=4)
    train.add_argument("--minibatch-size", type=int, default=64)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Network device. Simulation uses CPU.")
    train.add_argument("--output", type=Path, required=True, help="Checkpoint file (.pt)")
    return parser


def _benchmark(args) -> dict:
    from .benchmark import Case, run_benchmark

    cases = []
    for entry in args.cases.split(","):
        name, sep, level = entry.strip().partition("@")
        if name != "clean" and not sep:
            raise ValueError(f"Set a severity for {name}")
        cases.append(Case(name, float(level) if sep else 0.0))
    checkpoints = {
        mode: path for mode, path in (("ppo", args.ppo_checkpoint), ("residual", args.residual_checkpoint))
        if path is not None
    }
    policies = [policy.strip() for policy in args.policies.split(",")]
    baseline = args.baseline or ("nominal" if "nominal" in policies else policies[0])
    result = run_benchmark(
        cases=cases, policies=policies,
        seeds=list(range(args.seed_start, args.seed_start + args.seeds)), horizon=args.horizon,
        output=args.output, checkpoints=checkpoints, trace_seeds=args.trace_seeds, baseline=baseline,
        rebuild_scene=args.rebuild_scene,
    )
    return {
        "report": str(args.output / "report.html"),
        "episodes": sum(group["episodes"] for group in result["groups"]),
        "groups": len(result["groups"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            from .media import run_demo

            result = run_demo(
                policy=args.policy, scenario=args.scenario,
                severity=0.0 if args.scenario == "clean" else args.severity,
                seed=args.seed, horizon=args.horizon,
                checkpoint=args.checkpoint, mode="human" if args.viewer else "none",
                video=args.video, render_backend=args.render_backend, manual=args.manual,
            )
        elif args.command == "benchmark":
            result = _benchmark(args)
        elif args.command == "factorial":
            from .factorial import analyze_factorial

            report = analyze_factorial(args.benchmark, args.severity, args.output)
            result = {
                "analysis": str(args.output),
                "severity": report["severity"],
                "paired_policies": [row["policy"] for row in report["policies"]],
                "receiver_cases": list(report["receiver_ablation"]),
                "skipped_policies": report["skipped_policies"],
            }
        elif args.command == "grasp-stress":
            from .grasp_stress import build_cases, run_grasp_stress

            cases = build_cases(
                [name.strip() for name in args.payloads.split(",")],
                [float(value) for value in args.angles.split(",")],
                [float(value) for value in args.forces.split(",")],
                [name.strip() for name in args.onsets.split(",")],
            )
            result = run_grasp_stress(
                cases=cases, seeds=list(range(args.seed_start, args.seed_start + args.seeds)),
                horizon=args.horizon, trace_count=args.trace_seeds, workers=args.workers,
                output=args.output, figures=args.figures,
            )
        else:
            from .ppo import TrainConfig, train

            config = TrainConfig(
                policy=args.policy, seed=args.seed, steps=args.steps, horizon=args.horizon,
                rollout_steps=args.rollout_steps, epochs=args.epochs,
                minibatch_size=args.minibatch_size, device=args.device,
            )
            if args.output.exists():
                raise FileExistsError(f"Choose a new checkpoint path. Existing file at {args.output}")
            result = train(config, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"roboadapt: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
