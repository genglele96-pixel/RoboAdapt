"""Paired analysis of a force-pulse by command-delay benchmark."""

import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


CELLS = ("clean", "impulse", "delay", "combined")
RECEIVER_POLICIES = ("gated", "guard-gripper", "guard-arm", "guard-both")
OUTCOMES = ("success", "workspace_exit")
INTERACTION = (1, -1, -1, 1)
RECEIVER_EFFECTS = {
    "gripper_main": (-0.5, 0.5, -0.5, 0.5),
    "arm_main": (-0.5, -0.5, 0.5, 0.5),
    "interaction": INTERACTION,
}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 2701


def _read_cells(path: Path, severity: float) -> dict:
    policies = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                policy = row["policy"]
                scenario = row["scenario"]
                level = row["severity"]
                seed = row["seed"]
            except (json.JSONDecodeError, TypeError, KeyError) as error:
                raise ValueError(f"Invalid episode at {path}:{line_number}") from error
            cells = policies.setdefault(policy, {cell: {} for cell in CELLS})
            if scenario not in cells or level != (0.0 if scenario == "clean" else severity):
                continue
            if seed in cells[scenario]:
                raise ValueError(f"Duplicate episode for {policy}/{scenario}/{level}, seed {seed}")
            if any(not isinstance(row.get(outcome), bool) for outcome in OUTCOMES):
                raise ValueError(f"Expected boolean outcomes at {path}:{line_number}")
            cells[scenario][seed] = row
    return policies


def _paired_effect(rows: list[tuple[dict, ...]], outcome: str, weights: tuple) -> dict:
    # The four outcomes for a seed stay together in every bootstrap draw.
    values = np.array([
        sum(row[outcome] * weight for row, weight in zip(group, weights))
        for group in rows
    ])
    n = len(values)
    result = {
        "n": n, "estimate": float(values.mean()) if n else None, "ci_low": None, "ci_high": None,
    }
    if n > 1:
        support, counts = np.unique(values, return_counts=True)
        draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
            n, counts / n, size=BOOTSTRAP_RESAMPLES
        )
        low, high = np.quantile(draws @ support / n, (0.025, 0.975))
        result.update(ci_low=float(low), ci_high=float(high))
    return result


def _cell_summary(rows: list[dict]) -> dict:
    triggered = [row for row in rows if row.get("event_step") is not None]
    result = {"episodes": len(rows), "triggered": len(triggered)}
    for outcome in OUTCOMES:
        result[f"{outcome}_count"] = count = sum(row[outcome] for row in rows)
        result[f"{outcome}_rate"] = count / len(rows) if rows else None
    for window in (1, 2):
        losses = []
        for row in triggered:
            if "first_grip_loss_step" not in row:
                continue
            event_step = row["event_step"]
            last_window_step = event_step + window - 1
            loss_step = row["first_grip_loss_step"]
            lost = loss_step is not None and event_step <= loss_step <= last_window_step
            completed_window = (
                row.get("steps", last_window_step) >= last_window_step
                or row["success"] or row["workspace_exit"]
            )
            if completed_window or lost:
                losses.append(lost)
        result[f"early_grip_loss_{window}_step"] = {
            "count": sum(losses), "n": len(losses),
            "rate": sum(losses) / len(losses) if losses else None,
        }
    for metric in ("stale_open_steps", "grip_guard_steps", "arm_guard_steps", "no_packet_steps"):
        values = [row[metric] for row in rows if row.get(metric) is not None]
        result[metric] = {
            "total": sum(values) if values else None, "n": len(values),
            "mean": sum(values) / len(values) if values else None,
        }
    stale_on_event = [row["stale_open_on_event"] for row in triggered if "stale_open_on_event" in row]
    result["stale_open_on_event"] = {
        "count": sum(stale_on_event), "n": len(stale_on_event),
        "rate": sum(stale_on_event) / len(stale_on_event) if stale_on_event else None,
    }
    return result


def _cohort(rows: list[tuple[dict, ...]], cells: tuple[str, ...]) -> dict:
    return {
        "n": len(rows),
        "cells": {
            cell: _cell_summary([group[index] for group in rows])
            for index, cell in enumerate(cells)
        },
    }


def _common_anchor_status(rows: tuple[dict, ...], disturbed: tuple[dict, ...]) -> str:
    reference = rows[0]
    geometry_fields = ("initial_cube_xyz", "initial_goal_xyz")
    if any(row.get(field) != reference.get(field) for field in geometry_fields for row in rows[1:]):
        return "initial_geometry_mismatch"
    anchor_fields = ("carry_anchor_step", "carry_anchor_signature")
    if any(not all(field in row for field in anchor_fields) for row in rows):
        return "legacy_rows"
    if any(reference.get(field) is None for field in geometry_fields):
        return "initial_geometry_mismatch"
    anchor = reference["carry_anchor_step"]
    signature = reference["carry_anchor_signature"]
    if any(row["carry_anchor_step"] != anchor for row in rows[1:]) or any(
        row["carry_anchor_signature"] != signature for row in rows[1:]
    ):
        return "anchor_mismatch"
    if any(row.get("event_step") != anchor for row in disturbed):
        return "event_mismatch"
    if anchor is None and signature is None:
        return "anchor_unreached"
    if anchor is None or not signature:
        return "anchor_mismatch"
    return "validated"


def _pair_status(rows: tuple[dict, ...]) -> str:
    clean, impulse, delay, combined = rows
    if clean.get("event_step") is not None:
        return "event_mismatch"
    status = _common_anchor_status(rows, rows[1:])
    if status != "validated":
        return status
    force_fields = ("direction_angle_rad", "force_n", "force_duration_s")
    delay_fields = ("delay_steps", "delay_duration_steps")
    combined_parameters = combined.get("intervention", {})
    for row, fields in ((impulse, force_fields), (delay, delay_fields)):
        parameters = row.get("intervention", {})
        if any(
            parameters.get(field) is None or parameters[field] != combined_parameters.get(field)
            for field in fields
        ):
            return "parameter_mismatch"
    return "validated"


def _receiver_status(rows: tuple[dict, ...], cell: str) -> str:
    if cell == "clean" and any(row.get("event_step") is not None for row in rows):
        return "event_mismatch"
    status = _common_anchor_status(rows, () if cell == "clean" else rows)
    if status == "validated":
        parameters = rows[0].get("intervention")
        if not parameters or any(row.get("intervention") != parameters for row in rows[1:]):
            return "parameter_mismatch"
    return status


def _paired_cohorts(cells: dict, validate, summarize) -> dict:
    seeds = set().union(*(set(rows) for rows in cells.values()))
    paired = sorted(seed for seed in seeds if all(seed in rows for rows in cells.values()))
    cohorts = defaultdict(list)
    rows = []
    validated = []
    for seed in paired:
        seed_rows = tuple(cell[seed] for cell in cells.values())
        rows.append(seed_rows)
        status = validate(seed_rows)
        cohorts[status].append(seed)
        if status == "validated":
            validated.append(seed_rows)
    return {
        "all_seed": summarize(rows),
        "validated_carry": summarize(validated),
        "paired_seeds": paired,
        "missing_seeds_by_cell": {cell: sorted(seeds - cell_rows.keys()) for cell, cell_rows in cells.items()},
        "carry_validation": {
            status: {"count": len(cohorts[status]), "seeds": cohorts[status]}
            for status in (
                "validated", "anchor_unreached", "legacy_rows", "initial_geometry_mismatch",
                "anchor_mismatch", "event_mismatch", "parameter_mismatch",
            )
        },
    }


def _disturbance_cohort(rows: list[tuple[dict, ...]]) -> dict:
    return {
        **_cohort(rows, CELLS),
        "interaction": {outcome: _paired_effect(rows, outcome, INTERACTION) for outcome in OUTCOMES},
    }


def _receiver_cohort(rows: list[tuple[dict, ...]]) -> dict:
    return {
        **_cohort(rows, RECEIVER_POLICIES),
        "effects": {
            outcome: {
                name: _paired_effect(rows, outcome, weights)
                for name, weights in RECEIVER_EFFECTS.items()
            }
            for outcome in OUTCOMES
        },
    }


def analyze_factorial(directory: Path, severity: float, output: Path) -> dict:
    """Write force-by-delay interactions for matching four-cell seed cohorts."""
    if not 0 <= severity <= 1:
        raise ValueError("Expected severity in [0, 1]")
    directory, output = Path(directory), Path(output)
    episode_path, summary_path = directory / "episodes.jsonl", directory / "summary.json"
    if output.resolve() in (episode_path.resolve(), summary_path.resolve()):
        raise ValueError("Factorial output must be separate from the benchmark inputs")
    source = json.loads(summary_path.read_text(encoding="utf-8"))
    report = {
        "schema_version": 1,
        "severity": severity,
        "cell_severities": {cell: 0.0 if cell == "clean" else severity for cell in CELLS},
        "interaction_formula": "combined - impulse - delay + clean",
        "receiver_effects": {
            "order": list(RECEIVER_POLICIES),
            "contrast_weights": {name: list(weights) for name, weights in RECEIVER_EFFECTS.items()},
        },
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "seed"},
        "source_metadata": source.get("metadata", {}),
        "policies": [],
        "skipped_policies": [],
        "receiver_ablation": {},
    }
    policy_cells = _read_cells(episode_path, severity)
    for policy, cells in policy_cells.items():
        missing = [cell for cell in CELLS if not cells[cell]]
        if missing:
            report["skipped_policies"].append({"policy": policy, "missing_cells": missing})
        else:
            report["policies"].append({
                "policy": policy,
                **_paired_cohorts(cells, _pair_status, _disturbance_cohort),
            })
    if all(policy in policy_cells and all(policy_cells[policy].values()) for policy in RECEIVER_POLICIES):
        report["receiver_ablation"] = {
            cell: _paired_cohorts(
                {policy: policy_cells[policy][cell] for policy in RECEIVER_POLICIES},
                lambda rows: _receiver_status(rows, cell),
                _receiver_cohort,
            )
            for cell in CELLS
        }

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return report
