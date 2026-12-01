"""Matched-seed evaluation, episode metrics and portable report artifacts."""

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__
from .control import LEARNED_POLICIES, POLICIES
from .scenarios import SCENARIOS


@dataclass(frozen=True)
class Case:
    scenario: str
    severity: float

    def __post_init__(self):
        if self.scenario not in SCENARIOS or not 0 <= self.severity <= 1:
            raise ValueError("Cases need a known scenario and severity in [0, 1]")
        if self.scenario == "clean" and self.severity != 0:
            raise ValueError("The clean case has severity 0")


def _rate(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _median(values) -> float | None:
    values = list(values)
    return median(values) if values else None


def paired_difference(rows: list[dict], reference: list[dict]) -> dict:
    ref = {r["seed"]: r["success"] for r in reference}
    diffs = np.asarray([
        int(r["success"]) - int(ref[r["seed"]]) for r in rows if r["seed"] in ref
    ])
    if len(diffs) == 0:
        return {"n": 0, "delta": None, "ci_low": None, "ci_high": None}
    if len(diffs) == 1:
        return {"n": 1, "delta": float(diffs[0]), "ci_low": None, "ci_high": None}
    # With deltas in {-1, 0, 1}, resampling values is equivalent to
    # drawing multinomial counts and does not allocate an array per seed.
    probs = np.bincount(diffs + 1, minlength=3) / len(diffs)
    draws = np.random.default_rng(2701).multinomial(len(diffs), probs, size=10_000)
    estimates = (draws[:, 2] - draws[:, 0]) / len(diffs)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return {"n": len(diffs), "delta": float(diffs.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def summarize(episodes: list[dict], *, baseline: str = "nominal") -> list[dict]:
    groups = defaultdict(list)
    for episode in episodes:
        groups[(episode["policy"], episode["scenario"], episode["severity"])].append(episode)

    summary = []
    for (policy, scenario, severity), rows in groups.items():
        triggered = [r for r in rows if r["event_step"] is not None]
        paired = paired_difference(rows, groups.get((baseline, scenario, severity), []))
        clean = paired_difference(rows, groups.get((policy, "clean", 0), []))
        summary.append({
            "policy": policy, "scenario": scenario, "severity": severity,
            "episodes": len(rows), "triggered": len(triggered),
            "success_rate": _rate(r["success"] for r in rows),
            "triggered_success_rate": _rate(r["success"] for r in triggered),
            "successes": sum(r["success"] for r in rows),
            "triggered_successes": sum(r["success"] for r in triggered),
            "paired_count": paired["n"], "paired_success_delta": paired["delta"],
            "paired_ci_low": paired["ci_low"], "paired_ci_high": paired["ci_high"],
            "paired_vs_clean_count": clean["n"], "paired_vs_clean_delta": clean["delta"],
            "paired_vs_clean_ci_low": clean["ci_low"], "paired_vs_clean_ci_high": clean["ci_high"],
            "false_alarm_rate": _rate(r["false_alarm"] for r in rows),
            "post_event_alarm_rate": _rate(r["post_event_alarm_step"] is not None for r in triggered),
            "median_detection_delay": _median(
                r["post_event_alarm_step"] - r["event_step"] for r in triggered
                if r["post_event_alarm_step"] is not None
            ),
            "median_recovery_steps": _median(
                r["steps"] - r["event_step"] for r in triggered if r["success"]
            ),
            "median_regrasp_steps": _median(
                r["regrasp_step"] - r["event_step"] for r in triggered if r["regrasp_step"] is not None
            ),
            "median_steps": _median(r["steps"] for r in rows),
            "workspace_exit_rate": _rate(r["workspace_exit"] for r in rows),
            "mean_action_effort": sum(r["action_effort"] for r in rows) / len(rows),
            "median_final_goal_error_m": _median(r["final_goal_error_m"] for r in rows),
        })
    return summary


def _checkpoint_digest(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return {"file": path.name, "sha256": digest.hexdigest()}


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_benchmark(
    *, cases: list[Case], policies: list[str], seeds: list[int], horizon: int,
    output: Path, checkpoints: dict[str, Path] | None = None,
    trace_seeds: int = 2, baseline: str = "nominal", rebuild_scene: bool = False,
) -> dict:
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Provide at least one case with no duplicate cases")
    if not policies or len(set(policies)) != len(policies) or not set(policies) <= set(POLICIES):
        raise ValueError("Provide at least one known policy with no duplicates")
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Provide unique seeds in [0, 2**32)")
    if trace_seeds < 0 or horizon < 1:
        raise ValueError("Expected a nonnegative trace count and positive horizon")
    if baseline not in policies:
        raise ValueError("The paired baseline must be included in the selected policies")
    checkpoints = checkpoints or {}
    needed = {"residual" if p.startswith("residual") else p for p in policies if p in LEARNED_POLICIES}
    if missing := needed - checkpoints.keys():
        raise ValueError(f"Missing checkpoints for {', '.join(sorted(missing))}")

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. Existing benchmark at {output}")
    digests = {kind: _checkpoint_digest(checkpoints[kind]) for kind in sorted(needed)}

    from .experiment import Episode

    episodes = []
    traces = []
    trace_set = set(seeds[:trace_seeds])
    for policy in policies:
        ep = Episode(policy=policy, scenario="clean", severity=0, horizon=horizon)
        try:
            predict = None
            if policy in LEARNED_POLICIES:
                from .ppo import load_policy

                kind = "residual" if policy.startswith("residual") else policy
                predict = load_policy(checkpoints[kind], policy=kind, observation_size=ep.observation_size)
            for case in cases:
                for seed in seeds:
                    obs = ep.reset(
                        seed, scenario=case.scenario, severity=case.severity, rebuild_scene=rebuild_scene
                    )
                    while True:
                        obs, _, terminated, truncated, _ = ep.step(None if predict is None else predict(obs))
                        if terminated or truncated:
                            break
                    result = ep.result()
                    episodes.append(result)
                    if seed in trace_set:
                        trace = {k: result[k] for k in ("policy", "scenario", "severity", "seed")}
                        traces.append({**trace, "samples": ep.samples})
            control_hz = ep.control_hz
            physics_hz = ep.physics_hz
        finally:
            ep.close()

    metadata = {
        "tool_version": __version__, "maniskill": version("mani_skill"), "sapien": version("sapien"),
        "task": "PickCube-v1", "robot": "panda", "sim_backend": "cpu", "control_hz": control_hz,
        "physics_hz": physics_hz,
        "horizon": horizon, "baseline": baseline, "policies": policies,
        "seeds": seeds, "cases": [asdict(case) for case in cases],
        "trace_seeds": seeds[:trace_seeds],
        "rebuild_scene": rebuild_scene,
        "checkpoints": digests,
        "bootstrap_resamples": 10_000,
    }
    summary = {"schema_version": 1, "metadata": metadata, "groups": summarize(episodes, baseline=baseline)}
    from .report import write_report

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as stage_dir:
        stage = Path(stage_dir)
        _write_json(stage / "summary.json", summary)
        for name, rows in (("episodes.jsonl", episodes), ("traces.jsonl", traces)):
            with (stage / name).open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
        with (stage / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary["groups"][0]))
            writer.writeheader()
            writer.writerows(summary["groups"])
        write_report(summary, episodes, traces, stage / "report.html")
        stage.rename(output)
    return summary
