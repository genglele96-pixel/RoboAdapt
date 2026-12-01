"""Per-physics-step contact measurements for the Panda gripper."""

from collections import deque
from math import ceil, cos, radians

import numpy as np


# Match the finger-force and direction thresholds in Panda.is_grasping().
_MIN_FORCE_N = 0.5
_MIN_FORCE_COS = cos(radians(85))
_EARLY_LOSS_S = 0.05


def read_contact(env, tick: int) -> dict:
    """Measure each finger's opening-axis contact force and the cube in the TCP frame."""
    agent = env.agent
    forces = []
    contact_flags = []
    for finger, sign in ((agent.finger1_link, 1), (agent.finger2_link, -1)):
        force = env.scene.get_pairwise_contact_forces(finger, env.cube)[0].cpu().numpy()
        opening = sign * finger.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
        magnitude = float(np.linalg.norm(force))
        normal = float(force @ opening)
        forces.append(max(0.0, normal))
        contact_flags.append(magnitude >= _MIN_FORCE_N and normal >= magnitude * _MIN_FORCE_COS)
    tcp_pose = agent.tcp_pose.to_transformation_matrix()[0].cpu().numpy()
    cube_xyz = env.cube.pose.p[0].cpu().numpy()
    relative_position = tcp_pose[:3, :3].T @ (cube_xyz - tcp_pose[:3, 3])
    return {
        "tick": tick,
        "contact_normal_n": forces,
        "finger_contact": contact_flags,
        "grasped": all(contact_flags),
        "cube_tcp_m": relative_position.tolist(),
    }


class ContactTrace:
    """Keep a short impact trace and track contact peaks across the episode."""

    def __init__(self, *, physics_hz: int, window_s: float = 0.10):
        if physics_hz <= 0 or not np.isfinite(window_s) or window_s < _EARLY_LOSS_S:
            raise ValueError("Expected a positive physics rate and at least 50 ms of contact recording")
        self.physics_hz = physics_hz
        self.early_ticks = int(physics_hz * _EARLY_LOSS_S)
        self.post_ticks = ceil(physics_hz * window_s)
        # Include the tick just before injection and the preceding 50 ms.
        self.history = deque(maxlen=ceil(physics_hz * _EARLY_LOSS_S) + 1)
        self.event_tick: int | None = None
        self.last_sample: dict | None = None
        self.pre_event: dict | None = None
        self.first_loss_tick: int | None = None
        self.last_event_tick: int | None = None
        self.peak_normal = np.zeros(2)
        self.samples: list[dict] = []

    def _event_sample(self, sample: dict) -> dict:
        relative_tick = sample["tick"] - self.event_tick + 1
        return {
            **sample,
            "event_relative_tick": relative_tick,
            "event_time_ms": 1000 * relative_tick / self.physics_hz,
        }

    def start(self, tick: int) -> None:
        """Mark the first physics tick on which the intervention is active."""
        if self.event_tick is not None:
            raise RuntimeError("This contact trace already has an intervention")
        if self.last_sample is not None and tick != self.last_sample["tick"] + 1:
            raise ValueError("The intervention must start on the next physics tick")
        self.event_tick = tick
        self.pre_event = self.last_sample
        self.samples.extend(self._event_sample(sample) for sample in self.history)
        self.history.clear()

    def record(self, env, tick: int) -> None:
        """Measure the state after a physics tick and retain samples near the event."""
        sample = read_contact(env, tick)
        previous = self.last_sample
        velocity = None
        if previous is not None:
            interval = (tick - previous["tick"]) / self.physics_hz
            if interval <= 0:
                raise ValueError("Contact sample ticks must increase")
            displacement = np.subtract(sample["cube_tcp_m"], previous["cube_tcp_m"])
            velocity = (displacement / interval).tolist()
        sample["cube_tcp_velocity_mps"] = velocity
        self.last_sample = sample
        np.maximum(self.peak_normal, sample["contact_normal_n"], out=self.peak_normal)

        if self.event_tick is None:
            self.history.append(sample)
            return
        sample = self._event_sample(sample)
        relative_tick = sample["event_relative_tick"]
        if relative_tick > self.post_ticks:
            return
        self.samples.append(sample)
        self.last_event_tick = relative_tick
        if (
            self.first_loss_tick is None and self.pre_event is not None
            and self.pre_event["grasped"] and not sample["grasped"]
        ):
            self.first_loss_tick = relative_tick

    def summary(self) -> dict:
        """Return impact detection timing, coverage and bilateral contact peaks."""
        early_loss = None
        if self.early_ticks and self.pre_event is not None and self.pre_event["grasped"]:
            if self.first_loss_tick is not None and self.first_loss_tick <= self.early_ticks:
                early_loss = True
            elif self.last_event_tick is not None and self.last_event_tick >= self.early_ticks:
                early_loss = False
        return {
            "contact_sample_count": len(self.samples),
            "pre_event_contact_normal_n": (
                self.pre_event["contact_normal_n"] if self.pre_event is not None else None
            ),
            "pre_event_grasped": self.pre_event["grasped"] if self.pre_event is not None else None,
            "first_grasp_loss_substep": self.first_loss_tick,
            "first_grasp_loss_ms": (
                1000 * self.first_loss_tick / self.physics_hz if self.first_loss_tick is not None else None
            ),
            "early_grasp_loss_50ms": early_loss,
            "peak_contact_normal_n": float(self.peak_normal.max()),
            "peak_finger_normal_n": self.peak_normal.tolist(),
        }
