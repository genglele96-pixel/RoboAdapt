"""Directional grasp stress experiments with contact telemetry and paired seeds."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import product
from math import cos, radians, sin
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__
from .grasp_analysis import POLICIES, summarize_grasp
from .payloads import PAYLOADS, payload_metadata
from .scenarios import carry_eligible


ONSET_OFFSETS = {"early": 0, "late": 3}
ONSETS = (*ONSET_OFFSETS, "transport")


@dataclass(frozen=True)
class GraspCase:
    payload: str
    onset: str | None = None
    angle_deg: float | None = None
    force_n: float | None = None

    @property
    def clean(self) -> bool:
        return self.onset is None

    @property
    def label(self) -> str:
        if self.clean:
            return f"{self.payload}-clean"
        return f"{self.payload}-{self.onset}-{self.angle_deg:+.12g}deg-{self.force_n:.12g}N"


def build_cases(payloads, angles, forces, onsets) -> list[GraspCase]:
    if not payloads or len(set(payloads)) != len(payloads) or not set(payloads) <= set(PAYLOADS):
        raise ValueError(f"Choose distinct payloads from {', '.join(PAYLOADS)}")
    if not onsets or len(set(onsets)) != len(onsets) or not set(onsets) <= set(ONSETS):
        raise ValueError(f"Choose distinct onsets from {', '.join(ONSETS)}")
    if not angles or not all(np.isfinite(angles)):
        raise ValueError("Expected one or more finite angles in degrees")
    angles = [(angle + 180) % 360 - 180 for angle in angles]
    if len(set(angles)) != len(angles):
        raise ValueError("Angles must be distinct after wrapping into [-180, 180)")
    if not forces or not all(np.isfinite(forces)) or not all(force > 0 for force in forces):
        raise ValueError("Expected one or more positive, finite force magnitudes")
    if len(set(forces)) != len(forces):
        raise ValueError("Force magnitudes must be distinct")
    cases = [
        case for payload in payloads
        for case in (
            GraspCase(payload),
            *(GraspCase(payload, onset, angle, force) for onset, force, angle in product(onsets, forces, angles)),
        )
    ]
    if len({case.label for case in cases}) != len(cases):
        raise ValueError("Angles or forces generate duplicate case labels")
    return cases


def _event(episode, case: GraspCase) -> dict:
    finger = episode.env.agent.finger1_link
    jaw = finger.pose.to_transformation_matrix()[0, :2, 1].cpu().numpy().copy()
    horizontal_component = np.linalg.norm(jaw)
    if horizontal_component < 1e-6:
        raise ValueError("The gripper opening axis has no horizontal projection")
    jaw /= horizontal_component
    angle = radians(case.angle_deg)
    force = case.force_n * np.array([
        cos(angle) * jaw[0] - sin(angle) * jaw[1],
        sin(angle) * jaw[0] + cos(angle) * jaw[1],
        0,
    ])
    episode.request_intervention(force=force)
    return {
        "event_tick": episode.env.physics_ticks + 1,
        "event_cube_xyz": episode.state.cube.tolist(),
        "event_command_phase": episode.controller.phase,
        "force_world_xyz_n": force.tolist(),
        "jaw_world_xy": jaw.tolist(),
    }


def _evaluate(episode, case: GraspCase, seed: int) -> dict:
    episode.reset(seed, scenario="clean" if case.clean else "impulse", severity=0, rebuild_scene=True)
    carry_anchor = None
    event = {}
    while True:
        if not case.clean and not event:
            eligible = carry_eligible(episode.previous, episode.state)
            next_step = episode.steps + 1
            if carry_anchor is None and eligible:
                carry_anchor = next_step
            if case.onset == "transport":
                due = episode.controller.phase == "transport"
            else:
                due = carry_anchor is not None and next_step == carry_anchor + ONSET_OFFSETS[case.onset]
            if eligible and due:
                event = _event(episode, case)
        _, _, terminated, truncated, _ = episode.step()
        if terminated or truncated:
            break

    contact = episode.env.contact_trace.summary()
    return {
        **episode.result(), **asdict(case),
        "case": case.label,
        "clean": case.clean,
        "event_tick": None,
        "event_cube_xyz": None,
        "event_command_phase": None,
        "force_world_xyz_n": None,
        "jaw_world_xy": None,
        **event,
        "early_loss": contact["early_grasp_loss_50ms"],
        "first_loss_ms": contact["first_grasp_loss_ms"],
        "pre_event_force_n": contact["pre_event_contact_normal_n"],
        "episode_peak_normal_force_n": contact["peak_contact_normal_n"],
        **contact,
    }


def _run_policy(job):
    policy, cases, seeds, horizon, trace_count = job
    from .experiment import Episode

    rows, traces, payload_info = [], [], {}
    for payload in dict.fromkeys(case.payload for case in cases):
        episode = Episode(
            policy=policy, scenario="clean", severity=0, horizon=horizon,
            manual=True, contact_telemetry=True, payload=payload,
        )
        try:
            physics_hz, control_hz = episode.physics_hz, episode.control_hz
            for case in cases:
                if case.payload != payload:
                    continue
                for index, seed in enumerate(seeds):
                    row = _evaluate(episode, case, seed)
                    rows.append(row)
                    if index < trace_count and row["event_step"] is not None:
                        traces.append({
                            "policy": policy, "case": case.label, "seed": seed,
                            "samples": episode.env.contact_trace.samples,
                        })
            payload_info[payload] = payload_metadata(episode.env)
        finally:
            episode.close()
    return rows, traces, payload_info, physics_hz, control_hz


def run_grasp_stress(
    *, cases: list[GraspCase], seeds: list[int], horizon: int, trace_count: int,
    workers: int, output: Path, figures: bool = False,
) -> dict:
    if not cases or not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Expected one or more cases and distinct seeds in [0, 2**32)")
    if horizon < 1 or trace_count < 0 or workers < 1:
        raise ValueError("Expected positive horizon and worker count and a nonnegative trace count")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. Existing experiment at {output}")
    if figures:
        from importlib.util import find_spec

        if find_spec("matplotlib") is None:
            raise RuntimeError("Install roboadapt[analysis] to generate grasp figures")
        from .grasp_plot import write_figures

    jobs = [(policy, cases, seeds, horizon, trace_count) for policy in POLICIES]
    if workers == 1:
        results = list(map(_run_policy, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_run_policy, jobs))
    rows = [row for result in results for row in result[0]]
    traces = [trace for result in results for trace in result[1]]
    _, _, payload_info, physics_hz, control_hz = results[0]
    summary = summarize_grasp(rows, physics_hz=physics_hz)
    summary["metadata"] = {
        "tool_version": __version__, "task": "PickCube-v1", "sim_backend": "cpu", "robot": "panda",
        "maniskill": version("mani_skill"), "sapien": version("sapien"),
        "control_hz": control_hz, "physics_hz": physics_hz, "horizon": horizon,
        "seeds": seeds, "trace_seeds": seeds[:trace_count], "payloads": payload_info,
        "onset_offsets_steps": ONSET_OFFSETS, "rebuild_scene": True,
        "transport_onset": "first eligible observation after a transport command",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as stage_dir:
        stage = Path(stage_dir)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (stage / "cells.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary["cells"][0]))
            writer.writeheader()
            writer.writerows(summary["cells"])
        for filename, records in (("episodes.jsonl", rows), ("contact-traces.jsonl", traces)):
            with (stage / filename).open("w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(record, allow_nan=False) + "\n" for record in records)
        figure_names = [path.name for path in write_figures(summary, traces, stage)] if figures else []
        stage.rename(output)
    return {
        "output": str(output), "episodes": len(rows), "contact_traces": len(traces),
        "summary": str(output / "summary.json"), "figures": figure_names,
    }
