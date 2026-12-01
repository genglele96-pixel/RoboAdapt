"""Single-environment recovery experiment on real ManiSkill/SAPIEN CPU physics."""

import hashlib
from collections import deque

import numpy as np
import sapien

from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv

from .control import (
    COMMAND_GUARDS,
    LEARNED_POLICIES,
    PHASES,
    POLICIES,
    CommandReceiver,
    Observer,
    PickController,
    State,
)
from .contact import ContactTrace
from .scenarios import MAX_DELAY_STEPS, PULSE_SECONDS, Intervention, carry_eligible


class RecoveryPickCube(PickCubeEnv):
    """Reuse PickCube and attach a per-physics-substep force hook."""

    pulse_force: np.ndarray | None = None
    pulse_steps = 0
    physics_ticks = 0
    contact_trace: ContactTrace | None = None

    def __init__(self, *args, payload: str = "cube", **kwargs):
        self.payload = payload
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        if self.payload == "cube":
            super()._load_scene(options)
        else:
            from .payloads import configure_payload, load_rectangular_payload

            if self.payload == "rectangular":
                load_rectangular_payload(self)
            else:
                super()._load_scene(options)
            configure_payload(self, self.payload)

    def _before_simulation_step(self):
        super()._before_simulation_step()
        if self.pulse_steps and self.pulse_force is not None:
            self.cube.apply_force(self.pulse_force)
            self.pulse_steps -= 1

    def _after_simulation_step(self):
        super()._after_simulation_step()
        if self.contact_trace is not None:
            self.physics_ticks += 1
            self.contact_trace.record(self, self.physics_ticks)


class Episode:
    """A Gymnasium-style episode, without leaking intervention labels to policies."""

    action_size = 4
    observation_size = 29

    def __init__(
        self, *, policy: str, scenario: str, severity: float, horizon: int,
        render: str = "none", render_backend: str = "cpu", manual: bool = False,
        contact_telemetry: bool = False, payload: str = "cube",
    ):
        if policy not in POLICIES or horizon < 1:
            raise ValueError("Expected a known policy and positive horizon")
        if render not in ("none", "human", "rgb_array"):
            raise ValueError("Expected render to be none, human or rgb_array")
        Intervention.seeded(scenario, severity, 0, manual=manual)
        self.policy = policy
        self.scenario = scenario
        self.severity = severity
        self.horizon = horizon
        self.manual = manual
        self.contact_telemetry = contact_telemetry
        self.env = RecoveryPickCube(
            payload=payload,
            robot_uids="panda", num_envs=1, sim_backend="cpu",
            render_backend="none" if render == "none" else render_backend,
            render_mode=None if render == "none" else render,
            obs_mode="state_dict", control_mode="pd_ee_delta_pose",
            reward_mode="normalized_dense",
        )
        self.control_hz = int(self.env.control_freq)
        self.physics_hz = int(self.env.sim_freq)
        self.force_substeps = min(
            self.physics_hz // self.control_hz, max(1, round(PULSE_SECONDS * self.physics_hz))
        )
        self._ready = False
        self._done = False

    @staticmethod
    def _state(obs: dict) -> State:
        extra = obs["extra"]
        return State(
            cube=extra["obj_pose"][0, :3].cpu().numpy().copy(),
            tcp=extra["tcp_pose"][0, :3].cpu().numpy().copy(),
            goal=extra["goal_pos"][0].cpu().numpy().copy(),
            grasped=bool(extra["is_grasped"].item()),
            grasp_width=float(obs["agent"]["qpos"][0, -2:].sum().item()),
        )

    def reset(
        self, seed: int, *, scenario: str | None = None, severity: float | None = None,
        rebuild_scene: bool = False,
    ):
        self._ready = False
        self._done = False
        self.seed = int(seed)
        if not 0 <= self.seed < 2**32:
            raise ValueError("Expected a seed in [0, 2**32)")
        case = self.scenario if scenario is None else scenario
        level = self.severity if severity is None else severity
        self.intervention = Intervention.seeded(case, level, self.seed, manual=self.manual)
        self.env.pulse_force = None
        self.env.contact_trace = None
        self.env.physics_ticks = 0
        self.env.reset(seed=self.seed, options={"reconfigure": rebuild_scene})
        # Leave enough vertical separation for an actual pickup and a carrying trigger.
        goal = self.env.goal_site.pose.p[0].cpu().numpy().copy()
        goal[2] = 0.145 + 0.55 * (goal[2] - self.env.cube_half_size)
        self.env.goal_site.set_pose(sapien.Pose(p=goal))
        self.state = self._state(self.env.get_obs())
        self.previous = self.state
        self.initial_cube = self.state.cube.copy()
        self.initial_goal = self.state.goal.copy()
        self.observer = Observer(self.state)
        use_gated = self.policy in COMMAND_GUARDS or self.policy.startswith("residual")
        self.controller = PickController(
            self.state, "gated" if use_gated else self.policy, variant=self.policy,
        )
        guard_arm, guard_gripper = COMMAND_GUARDS.get(self.policy, (False, False))
        self.receiver = CommandReceiver(guard_arm=guard_arm, guard_gripper=guard_gripper)
        self.command = np.array([0, 0, 0, 1], dtype=np.float32)
        self.history = deque(
            (self.command.copy() for _ in range(MAX_DELAY_STEPS)), maxlen=MAX_DELAY_STEPS + 1
        )
        self.phase = "approach"
        self.steps = 0
        self.prefix_hash = hashlib.sha256()
        self.carry_anchor_step: int | None = None
        self.carry_anchor_signature: str | None = None
        self.alarm_steps: list[int] = []
        self.regrasp_step: int | None = None
        self.first_grip_loss_step: int | None = None
        self.stale_open_steps = 0
        self.stale_open_on_event = False
        self.arm_guard_steps = 0
        self.grip_guard_steps = 0
        self.no_packet_steps = 0
        self.grasped_once = False
        self.applied_force: np.ndarray | None = None
        self.requested_force: np.ndarray | None = None
        self.requested = False
        self.success = False
        self.workspace_exit = False
        self.effort = 0.0
        self.samples: list[dict] = []
        if self.contact_telemetry:
            self.env.contact_trace = ContactTrace(physics_hz=self.physics_hz)
            self.env.contact_trace.record(self.env, 0)
        self._ready = True
        return self._observation()

    def _observation(self) -> np.ndarray:
        state = self.state
        features = np.concatenate([
            state.tcp,
            state.cube - state.tcp,
            state.goal - state.cube,
            (state.tcp - self.previous.tcp) * 10,
            (state.cube - self.previous.cube) * 10,
            self.command,
            [float(self.phase == phase) for phase in PHASES],
            [
                state.grasped, state.grasp_width * 10, self.observer.innovation * 10,
                self.observer.lag_evidence * 10, self.observer.cause is not None,
            ],
        ])
        return np.clip(features, -3, 3).astype(np.float32)

    def _direct_phase(self) -> str:
        if self.grasped_once:
            return "transport" if self.state.cube[2] > 0.09 or self.phase == "transport" else "lift"
        if self.command[3] < 0 and np.linalg.norm(self.state.tcp - self.state.cube) < 0.035:
            return "close"
        if np.linalg.norm((self.state.tcp - self.state.cube)[:2]) < 0.025:
            return "descend"
        return "approach"

    def _action(self, action: np.ndarray | None, step: int) -> tuple[np.ndarray, bool]:
        learned = self.policy in LEARNED_POLICIES
        if learned != (action is not None):
            raise ValueError("Learned policies require an action and scripted policies compute their own")
        if learned:
            action = np.asarray(action, dtype=np.float32)
            if action.shape != (self.action_size,) or not np.isfinite(action).all():
                raise ValueError(f"Expected {self.action_size} finite action components")
            action = np.clip(action, -1, 1)
        if self.policy == "ppo":
            self.phase = self._direct_phase()
            return action, False
        command, replanned = self.controller.action(self.state, self.previous, self.observer.cause, step)
        self.phase = self.controller.phase
        if replanned:
            self.observer.reanchor(self.state)
        active = self.policy == "residual-always" or (
            self.policy == "residual" and step < self.controller.residual_until
        )
        if active:
            residual = action[:3]
            magnitude = np.linalg.norm(residual)
            command[:3] += 0.22 * residual / max(1.0, magnitude)
        return np.clip(command, -1, 1), active

    def step(self, action: np.ndarray | None = None):
        if not self._ready or self._done:
            raise RuntimeError("Reset the episode before stepping")
        step = self.steps + 1
        self.command, residual_active = self._action(action, step)
        if self.carry_anchor_step is None and carry_eligible(self.previous, self.state):
            anchor_hash = self.prefix_hash.copy()
            anchor_hash.update(self.env.get_state().cpu().numpy().astype("<f4", copy=False).tobytes())
            anchor_hash.update(np.asarray(self.history, dtype="<f4").tobytes())
            anchor_hash.update(self.command.astype("<f4", copy=False).tobytes())
            anchor_hash.update(self.phase.encode("ascii"))
            self.carry_anchor_step = step
            self.carry_anchor_signature = anchor_hash.hexdigest()
        fires = self.intervention.maybe_start(
            self.previous, self.state, step, requested=self.requested
        )
        force = self.requested_force
        self.requested_force = None
        self.requested = False
        if fires and self.intervention.shift_m:
            pose = self.env.cube.pose
            displacement = self.intervention.shift_m * self.intervention.direction
            self.env.cube.set_pose(sapien.Pose(
                p=self.state.cube + displacement, q=pose.q[0].cpu().numpy()
            ))
            self.env.cube.set_linear_velocity(np.zeros(3))
            self.env.cube.set_angular_velocity(np.zeros(3))
        self.history.append(self.command)
        delay = self.intervention.active_delay(step)
        sequence = None
        received = None
        stale = arm_guarded = grip_guarded = stale_open = False
        if self.intervention.packet_arrives(step):
            sequence = step - delay
            received = self.history[-delay - 1]
            applied, stale, arm_guarded, grip_guarded = self.receiver.apply(sequence, received)
            stale_open = bool(stale and received[3] > 0 and self.command[3] < 0)
        else:
            self.no_packet_steps += 1
            applied = self.receiver.hold()
        self.stale_open_steps += int(stale_open)
        self.stale_open_on_event |= fires and self.state.grasped and stale_open
        self.arm_guard_steps += int(arm_guarded)
        self.grip_guard_steps += int(grip_guarded)
        if self.carry_anchor_step is None:
            self.prefix_hash.update(applied.astype("<f4", copy=False).tobytes())
        # Only the Panda arm uses the three orientation entries. Zero keeps its pose.
        panda_action = np.zeros(7, dtype=np.float32)
        panda_action[:3], panda_action[-1] = applied[:3], applied[-1]
        if fires and force is not None:
            self.applied_force = force.copy()
            self.intervention.direction_angle_rad = float(np.arctan2(force[1], force[0]))
        elif fires and self.intervention.force_n:
            self.applied_force = self.intervention.force_n * self.intervention.direction
        self.env.pulse_force = self.applied_force if fires else None
        self.env.pulse_steps = self.force_substeps if self.env.pulse_force is not None else 0
        if fires and self.env.contact_trace is not None:
            self.env.contact_trace.start(self.env.physics_ticks + 1)
        try:
            obs, reward, _, _, info = self.env.step(panda_action)
        finally:
            self.env.pulse_force = None
            self.env.pulse_steps = 0

        self.previous, self.state = self.state, self._state(obs)
        cause = self.observer.update(self.state, self.phase, self.command, step)
        if cause:
            self.alarm_steps.append(step)
        if self.intervention.start_step is not None:
            if self.first_grip_loss_step is None and self.previous.grasped and not self.state.grasped:
                self.first_grip_loss_step = step
            if self.first_grip_loss_step is not None and self.state.grasped and self.regrasp_step is None:
                self.regrasp_step = step
        self.grasped_once |= self.state.grasped
        self.success = bool(info["success"].item()) and self.grasped_once
        self.workspace_exit = bool(
            abs(self.state.cube[0]) > 0.42 or abs(self.state.cube[1]) > 0.42
            or self.state.cube[2] < -0.025 or self.state.cube[2] > 0.55
        )
        self.steps = step
        effort = float(np.linalg.norm(applied[:3]))
        self.effort += effort
        goal_error = float(np.linalg.norm(self.state.goal - self.state.cube))
        sample = {
            "step": step, "phase": self.phase, "goal_error_m": goal_error,
            "innovation_m": self.observer.innovation, "grasped": self.state.grasped,
            "alarm": cause, "event": fires, "cube_xyz": self.state.cube.tolist(),
            "tcp_xyz": self.state.tcp.tolist(), "goal_xyz": self.state.goal.tolist(),
            "command": self.command.tolist(),
            "received_action": received.tolist() if received is not None else None,
            "applied_action": applied.tolist(),
            "command_sequence": sequence, "stale_received": stale,
            "arm_guarded": arm_guarded, "grip_guarded": grip_guarded,
            "delay_steps": delay, "residual_active": residual_active,
            "retries": self.controller.retries,
            "waiting_for_settle": self.controller.settle_at is not None,
        }
        self.samples.append(sample)
        terminated = self.success or self.workspace_exit
        truncated = step >= self.horizon and not terminated
        self._done = terminated or truncated
        score = float(reward.item()) + 2.0 * self.success - self.workspace_exit - 0.004 - 0.002 * effort
        return self._observation(), score, terminated, truncated, {"success": self.success, **sample}

    def request_intervention(self, *, force: np.ndarray | None = None):
        if self._ready and not self._done:
            if force is not None:
                force = np.asarray(force, dtype=np.float32)
                if self.intervention.scenario != "impulse" or not self.manual:
                    raise ValueError("An explicit force requires a manual impulse episode")
                if force.shape != (3,) or not np.isfinite(force).all() or not np.any(force):
                    raise ValueError("An explicit force must be a finite nonzero XYZ vector")
                self.requested_force = force.copy()
            self.requested = True

    def result(self) -> dict:
        if not self._ready:
            raise RuntimeError("Reset the episode before reading results")
        event = self.intervention.start_step
        first_after_event = (
            next((step for step in self.alarm_steps if step >= event), None)
            if event is not None else None
        )
        return {
            "policy": self.policy, "scenario": self.intervention.scenario,
            "severity": self.intervention.severity, "seed": self.seed,
            "success": self.success, "steps": self.steps, "event_step": event,
            "workspace_exit": self.workspace_exit,
            "event_phase": self.intervention.phase,
            "alarm_step": self.alarm_steps[0] if self.alarm_steps else None,
            "post_event_alarm_step": first_after_event, "regrasp_step": self.regrasp_step,
            "false_alarm": any(event is None or t < event for t in self.alarm_steps),
            "grip_lost_after_event": self.first_grip_loss_step is not None,
            "first_grip_loss_step": self.first_grip_loss_step,
            "carry_anchor_step": self.carry_anchor_step,
            "carry_anchor_signature": self.carry_anchor_signature,
            "stale_open_steps": self.stale_open_steps,
            "stale_open_on_event": self.stale_open_on_event,
            "arm_guard_steps": self.arm_guard_steps,
            "grip_guard_steps": self.grip_guard_steps,
            "no_packet_steps": self.no_packet_steps,
            "action_effort": self.effort,
            "final_goal_error_m": float(np.linalg.norm(self.state.goal - self.state.cube)),
            "initial_cube_xyz": self.initial_cube.tolist(),
            "initial_goal_xyz": self.initial_goal.tolist(),
            "replans": self.controller.retries, "intervention": {
                **self.intervention.parameters(),
                "force_n": (
                    float(np.linalg.norm(self.applied_force))
                    if self.applied_force is not None and self.manual
                    else self.intervention.force_n
                ),
                "force_duration_s": (
                    self.force_substeps / self.physics_hz if self.intervention.force_n else 0.0
                ),
            },
        }

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
