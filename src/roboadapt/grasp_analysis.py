"""Descriptive and seed-paired analysis for grasp stress experiments."""

from collections import defaultdict
from collections.abc import Iterable

import numpy as np

BASELINE = "guard-gripper"
POLICIES = (BASELINE, "grasp-centered", "grasp-slow", "grasp-centered-slow")
FACTORS = {
    "centered": (-0.5, 0.5, -0.5, 0.5),
    "slow": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1.0, -1.0, -1.0, 1.0),
}
OUTCOMES = ("success", "workspace_exit", "early_loss")
BOOTSTRAP_SEED = 2701
BOOTSTRAP_DRAWS = 10_000


def _observed_loss(row: dict) -> bool | None:
    return row.get("early_loss") if row.get("event_step") is not None else None


def _quantile(values: Iterable[float], probability: float) -> float | None:
    sample = list(values)
    return float(np.quantile(sample, probability)) if sample else None


def _cell(rows: list[dict], *, clean: bool) -> dict:
    outcomes = {outcome: sum(bool(row[outcome]) for row in rows) for outcome in OUTCOMES[:2]}
    exposed = [row for row in rows if row.get("event_step") is not None]
    losses = [loss for row in exposed if (loss := _observed_loss(row)) is not None]
    first_loss_ms = [ms for row in exposed if (ms := row.get("first_loss_ms")) is not None]
    cycle = [row["steps"] for row in rows]
    peaks = [peak for row in rows if (peak := row.get("episode_peak_normal_force_n")) is not None]
    return {
        "episodes": len(rows),
        "triggered": len(exposed),
        "untriggered": 0 if clean else len(rows) - len(exposed),
        "trigger_rate": None if clean else len(exposed) / len(rows),
        "success_count": outcomes["success"],
        "success_rate": outcomes["success"] / len(rows),
        "workspace_exit_count": outcomes["workspace_exit"],
        "workspace_exit_rate": outcomes["workspace_exit"] / len(rows),
        "early_loss_count": sum(losses),
        "early_loss_n": len(losses),
        "early_loss_rate": sum(losses) / len(losses) if losses else None,
        "first_loss_ms_p50": _quantile(first_loss_ms, 0.5),
        "event_step_p50": _quantile((row["event_step"] for row in exposed), 0.5),
        "event_tick_p50": _quantile(
            (tick for row in exposed if (tick := row.get("event_tick")) is not None), 0.5
        ),
        "event_height_m_p50": _quantile(
            (xyz[2] for row in exposed if (xyz := row.get("event_cube_xyz")) is not None), 0.5
        ),
        "steps_p50": _quantile(cycle, 0.5),
        "steps_p95": _quantile(cycle, 0.95),
        "peak_normal_force_n_count": len(peaks),
        "peak_normal_force_n_p50": _quantile(peaks, 0.5),
        "peak_normal_force_n_p95": _quantile(peaks, 0.95),
    }


def _bootstrap(by_seed: dict[int, list[float]]) -> dict:
    # A seed may have repeated measurements across directions and amplitudes.
    # Give every contributing seed equal weight and keep its cases together.
    values = np.asarray([np.mean(by_seed[seed]) for seed in sorted(by_seed)])
    n = len(values)
    result = {
        "seeds": n,
        "paired_episodes_per_policy": sum(len(sample) for sample in by_seed.values()),
        "estimate": float(values.mean()) if n else None,
        "ci_low": None,
        "ci_high": None,
    }
    if n > 1:
        support, counts = np.unique(values, return_counts=True)
        draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
            n, counts / n, size=BOOTSTRAP_DRAWS
        )
        low, high = np.quantile(draws @ support / n, (0.025, 0.975))
        result.update(ci_low=float(low), ci_high=float(high))
    return result


def _paired_cohort(
    index: dict[tuple[str, str, int], dict],
    policies: tuple[str, ...],
    cases: tuple[str, ...],
) -> dict[int, list[tuple[dict, ...]]]:
    seed_candidates = {seed for policy, case, seed in index if policy in policies and case in cases}
    return {
        seed: [tuple(index[policy, case, seed] for policy in policies) for case in cases]
        for seed in sorted(seed_candidates)
        if all((policy, case, seed) in index for case in cases for policy in policies)
    }


def _effect(cohort: dict[int, list[tuple[dict, ...]]], weights: tuple[float, ...]) -> dict:
    result = {}
    for outcome in OUTCOMES:
        by_seed = defaultdict(list)
        for seed, cases in cohort.items():
            for rows in cases:
                values = [
                    _observed_loss(row) if outcome == "early_loss" else row[outcome] for row in rows
                ]
                if all(value is not None for value in values):
                    by_seed[seed].append(sum(value * weight for value, weight in zip(values, weights)))
        result[outcome] = _bootstrap(by_seed)
    return result


def summarize_grasp(rows: list[dict], *, physics_hz: int) -> dict:
    """Summarize all evaluations and estimate matched controller contrasts.

    Aggregate matching requires each listed case for a seed. Missing early-loss
    observations are excluded per metric and their denominators are retained.
    """
    if not rows or physics_hz <= 0:
        raise ValueError("Expected at least one evaluation and a positive physics frequency")
    index = {}
    groups = defaultdict(list)
    aggregate = defaultdict(list)
    cases = {}
    for row in rows:
        policy, case, seed = row["policy"], row["case"], row["seed"]
        key = (policy, case, seed)
        if key in index:
            raise ValueError(f"Duplicate grasp evaluation for {policy}, {case}, seed {seed}")
        condition = {
            "clean": bool(row.get("clean") or case == "clean"),
            "payload": row.get("payload"),
            "angle_deg": row.get("angle_deg"),
            "force_n": row.get("force_n"),
            "onset": row.get("onset"),
        }
        if cases.setdefault(case, condition) != condition:
            raise ValueError(f"Grasp case {case!r} names different conditions")
        index[key] = row
        groups[policy, case].append(row)
        aggregate[policy, condition["clean"], None].append(row)
        if condition["payload"] is not None:
            aggregate[policy, condition["clean"], condition["payload"]].append(row)

    cells = [
        {"policy": policy, "case": case, **cases[case], **_cell(group, clean=cases[case]["clean"])}
        for (policy, case), group in groups.items()
    ]
    aggregates = [
        {
            "policy": policy,
            "scope": "clean" if clean else "stress",
            "payload": payload,
            **_cell(group, clean=clean),
        }
        for (policy, clean, payload), group in aggregate.items()
    ]
    scopes = [("case", case, condition["payload"], (case,)) for case, condition in cases.items()]
    payloads = tuple(dict.fromkeys(condition["payload"] for condition in cases.values()))
    for label, clean in (("clean", True), ("stress", False)):
        for payload in (None, *(payload for payload in payloads if payload is not None)):
            selection = tuple(
                case for case, condition in cases.items()
                if condition["clean"] == clean and (payload is None or condition["payload"] == payload)
            )
            if selection:
                scopes.append((label, None, payload, selection))

    named_policies = {policy for policy, _ in groups}
    paired = []
    factorial = []
    for scope, case, payload, selection in scopes:
        label = {"scope": scope, "case": case, "payload": payload, "cases": list(selection)}
        for policy in POLICIES[1:]:
            if {BASELINE, policy} <= named_policies:
                cohort = _paired_cohort(index, (BASELINE, policy), selection)
                paired.append({
                    **label,
                    "policy": policy,
                    "baseline": BASELINE,
                    "complete_seeds": len(cohort),
                    "effects": _effect(cohort, (-1.0, 1.0)),
                })
        if set(POLICIES) <= named_policies:
            cohort = _paired_cohort(index, POLICIES, selection)
            factorial.append({
                **label,
                "complete_seeds": len(cohort),
                "effects": {factor: _effect(cohort, weights) for factor, weights in FACTORS.items()},
            })

    return {
        "schema_version": 1,
        "physics_hz": int(physics_hz),
        "early_loss_window_ms": 50,
        "bootstrap": {"unit": "seed", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "cells": cells,
        "aggregates": aggregates,
        "paired": paired,
        "factorial": factorial,
    }
