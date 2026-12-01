"""Observation-only detection and scripted control for Panda PickCube."""

from dataclasses import dataclass

import numpy as np


PHASES = ("approach", "descend", "close", "lift", "transport")
SCRIPTED_BASELINES = ("nominal", "retry", "gated")
GRASP_VARIANTS = ("grasp-centered", "grasp-slow", "grasp-centered-slow")
COMMAND_GUARDS = {
    "guard-gripper": (False, True),
    "guard-arm": (True, False),
    "guard-both": (True, True),
    **dict.fromkeys(GRASP_VARIANTS, (False, True)),
}
SCRIPTED_POLICIES = SCRIPTED_BASELINES + tuple(COMMAND_GUARDS)
LEARNED_POLICIES = ("ppo", "residual", "residual-always")
POLICIES = SCRIPTED_POLICIES + LEARNED_POLICIES


@dataclass(frozen=True)
class State:
    cube: np.ndarray
    tcp: np.ndarray
    goal: np.ndarray
    grasped: bool
    grasp_width: float


class CommandReceiver:
    """Apply monotonically sequenced commands on the selected actuator channels."""

    def __init__(self, *, guard_arm: bool = False, guard_gripper: bool = False):
        self.guard_arm = guard_arm
        self.guard_gripper = guard_gripper
        self.latest_sequence = 0
        self.gripper_target = 1.0

    def hold(self) -> np.ndarray:
        """Use a zero arm increment and keep the gripper setpoint when no packet arrives."""
        return np.array([0, 0, 0, self.gripper_target], dtype=np.float32)

    def apply(self, sequence: int, received: np.ndarray) -> tuple[np.ndarray, bool, bool, bool]:
        stale = sequence <= self.latest_sequence
        arm_guarded = stale and self.guard_arm
        grip_guarded = stale and self.guard_gripper
        applied = received.copy()
        if arm_guarded:
            applied[:3] = 0
        if grip_guarded:
            applied[3] = self.gripper_target
        self.gripper_target = float(applied[3])
        self.latest_sequence = max(self.latest_sequence, sequence)
        return applied, stale, arm_guarded, grip_guarded


class Observer:
    """Monitor displacement before contact and coherence during carrying."""

    def __init__(self, state: State):
        self.anchor = state.cube.copy()
        self.previous = state
        self.carry_offset: np.ndarray | None = None
        self.loss_run = 0
        self.lag_evidence = 0.0
        self.innovation = 0.0
        self.cooldown_until = 0
        self.cause: str | None = None

    def update(self, state: State, phase: str, command: np.ndarray, step: int) -> str | None:
        cause = None
        if phase in ("approach", "descend", "close"):
            self.carry_offset = None
            self.loss_run = 0
            self.lag_evidence = 0.0
            self.innovation = float(np.linalg.norm((state.cube - self.anchor)[:2]))
            if self.innovation > 0.026 and not state.grasped:
                cause = "displaced"
        else:
            self.loss_run = 0 if state.grasped else self.loss_run + 1
            offset = state.cube - state.tcp
            if self.carry_offset is None and state.grasped:
                self.carry_offset = offset
            slip = (
                0.0 if self.carry_offset is None
                else float(np.linalg.norm(offset - self.carry_offset))
            )
            target_move = 0.05 * command[:3]
            actual_move = state.tcp - self.previous.tcp
            tracking = float(np.linalg.norm(target_move - actual_move))
            self.lag_evidence = max(0.0, min(0.12, self.lag_evidence + tracking - 0.027))
            self.innovation = max(slip, tracking)
            if self.loss_run >= 2 or (not state.grasped and slip > 0.04):
                cause = "grip_lost"
            elif self.lag_evidence > 0.055:
                cause = "tracking_lag"

        self.previous = state
        self.cause = None
        if cause is not None and step >= self.cooldown_until:
            self.cause = cause
            self.cooldown_until = step + 8
            self.lag_evidence = 0.0
        return self.cause

    def reanchor(self, state: State) -> None:
        self.anchor = state.cube.copy()
        self.carry_offset = None
        self.loss_run = 0


class PickController:
    """Freeze the approach waypoint and optionally replan after observed deviations."""

    def __init__(self, state: State, policy: str, *, variant: str | None = None):
        self.policy = policy
        self.center_grasp = variant in ("grasp-centered", "grasp-centered-slow")
        self.lift_increment_limit = 0.35 if variant in ("grasp-slow", "grasp-centered-slow") else 0.70
        self.phase = "approach"
        self.phase_steps = 0
        self.reference = state.cube.copy()
        self.grip_offset = np.zeros(3, dtype=np.float32)
        self.loss_run = 0
        self.retries = 0
        self.residual_until = 0
        self.settle_at: np.ndarray | None = None

    def _transition(self, phase: str) -> None:
        self.phase = phase
        self.phase_steps = 0

    def _replan(self, state: State) -> None:
        self.reference = state.cube.copy()
        self.loss_run = 0
        self.retries += 1
        self._transition("approach")

    def action(
        self, state: State, previous: State, cause: str | None, step: int
    ) -> tuple[np.ndarray, bool]:
        replanned = False
        if self.policy == "gated" and cause:
            self.residual_until = step + 12
            if cause == "displaced" and self.retries < 3:
                self._replan(state)
                replanned = True
            if cause == "grip_lost" and self.retries < 3 and self.settle_at is None:
                self.settle_at = state.tcp.copy()
                self.settle_at[2] = max(0.14, self.settle_at[2])
        elif self.policy == "retry":
            self.loss_run = 0 if state.grasped else self.loss_run + 1
            stalled = self.phase_steps >= {"approach": 13, "descend": 13, "close": 9}.get(
                self.phase, 1000
            )
            lost = self.phase in ("lift", "transport") and self.loss_run >= 4
            if (stalled or lost) and self.retries < 3:
                self._replan(state)
                replanned = True

        if self.settle_at is not None:
            settled = state.cube[2] < 0.035 and np.linalg.norm(state.cube - previous.cube) < 0.008
            if not settled:
                return self._move(state, self.settle_at, 1.0), False
            self.settle_at = None
            self._replan(state)
            self.residual_until = step + 12
            replanned = True

        hover = self.reference + [0, 0, 0.105]
        grasp = self.reference + [0, 0, 0.003]
        lift = self.reference + [0, 0, 0.13]
        if self.phase == "approach" and np.linalg.norm(hover - state.tcp) < 0.016:
            self._transition("descend")
        if self.center_grasp and self.phase in ("descend", "close") and not state.grasped:
            grasp[:2] = state.cube[:2]
        if self.phase == "descend":
            error = grasp - state.tcp
            near_grasp = np.linalg.norm(error) < 0.012
            if near_grasp and (not self.center_grasp or np.linalg.norm(error[:2]) <= 0.003):
                self._transition("close")
        if self.phase == "close" and state.grasped:
            self.grip_offset = state.cube - state.tcp
            if self.center_grasp:
                self.reference[:2] = state.cube[:2]
                lift[:2] = self.reference[:2]
            self._transition("lift")
        if self.phase == "lift" and np.linalg.norm(lift - state.tcp) < 0.017:
            self._transition("transport")

        destination, opening = {
            "approach": (hover, 1.0),
            "descend": (grasp, 1.0),
            "close": (grasp, -1.0),
            "lift": (lift, -1.0),
            "transport": (state.goal - self.grip_offset, -1.0),
        }[self.phase]
        self.phase_steps += 1
        max_increment = self.lift_increment_limit if self.phase == "lift" else 0.70
        return self._move(state, destination, opening, max_increment), replanned

    @staticmethod
    def _move(
        state: State, destination: np.ndarray, opening: float, max_increment: float = 0.70,
    ) -> np.ndarray:
        delta = np.asarray((destination - state.tcp) * 8.0, dtype=np.float32)
        norm = np.linalg.norm(delta)
        if norm > max_increment:
            delta *= max_increment / norm
        return np.append(delta, np.float32(opening))
