"""One-shot interventions defined in physical units and control steps."""

from dataclasses import dataclass

import numpy as np

from .control import State


SCENARIOS = ("clean", "shift", "impulse", "delay", "combined", "ordered-combined")
TRAIN_SCENARIOS = ("clean", "shift", "impulse", "delay")
PULSE_SECONDS = 0.02
MAX_DELAY_STEPS = 8


def carry_eligible(previous: State, state: State) -> bool:
    return bool(
        state.grasped and previous.grasped and state.cube[2] > 0.065
        and np.linalg.norm(state.cube - state.goal) > 0.033
    )


@dataclass
class Intervention:
    scenario: str
    severity: float
    direction: np.ndarray
    start_step: int | None = None
    phase: str | None = None
    direction_angle_rad: float = 0.0
    manual: bool = False

    @classmethod
    def seeded(cls, scenario: str, severity: float, seed: int, *, manual: bool = False):
        if scenario not in SCENARIOS or not 0 <= severity <= 1:
            raise ValueError("Expected a known scenario and a severity in [0, 1]")
        # Separate the perturbation RNG from both ManiSkill and the policy.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7163]))
        angle = float(rng.uniform(-np.pi, np.pi))
        direction = np.array([np.cos(angle), np.sin(angle), 0], dtype=np.float32)
        return cls(scenario, severity, direction, direction_angle_rad=angle, manual=manual)

    @property
    def shift_m(self) -> float:
        return 0.015 + 0.12 * self.severity if self.scenario == "shift" else 0.0

    @property
    def force_n(self) -> float:
        return 2.0 + 16.0 * self.severity if self.scenario in ("impulse", "combined", "ordered-combined") else 0.0

    @property
    def delay_steps(self) -> int:
        return (
            1 + round((MAX_DELAY_STEPS - 1) * self.severity)
            if self.scenario in ("delay", "combined", "ordered-combined") else 0
        )

    @property
    def delay_duration_steps(self) -> int:
        return 2 * self.delay_steps if self.delay_steps else 0

    def maybe_start(self, previous: State, state: State, step: int, *, requested=False) -> bool:
        if self.start_step is not None or self.scenario == "clean" or (self.manual and not requested):
            return False
        if self.scenario == "shift":
            distance = np.linalg.norm(state.tcp - state.cube)
            eligible = step >= 2 and not state.grasped and distance <= 0.18
            phase = "approach"
        else:
            eligible = carry_eligible(previous, state)
            phase = "carry"
        if not eligible and not requested:
            return False
        self.start_step = step
        self.phase = phase if eligible else "manual"
        return True

    def active_delay(self, step: int) -> int:
        if self.start_step is not None and step - self.start_step < self.delay_duration_steps:
            return self.delay_steps
        return 0

    def packet_arrives(self, step: int) -> bool:
        if self.scenario != "ordered-combined" or self.start_step is None:
            return True
        return step - self.start_step >= self.delay_steps

    def parameters(self) -> dict:
        return {
            "direction_angle_rad": self.direction_angle_rad,
            "shift_m": self.shift_m,
            "force_n": self.force_n,
            "force_duration_target_s": PULSE_SECONDS if self.force_n else 0.0,
            "delay_steps": self.delay_steps,
            "delay_duration_steps": self.delay_duration_steps,
            "delivery": "ordered" if self.scenario == "ordered-combined" else "history_tap",
            "manual": self.manual,
        }
