"""PPO for direct control and detector-gated residual control."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .scenarios import TRAIN_SCENARIOS

_CHECKPOINT_VERSION = 1
_ACTION_SIZES = {"ppo": 4, "residual": 3}


@dataclass(frozen=True)
class TrainConfig:
    policy: str = "residual"
    seed: int = 42
    steps: int = 16_384
    rollout_steps: int = 256
    horizon: int = 100
    device: str = "cpu"
    hidden_size: int = 64
    learning_rate: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    train_severity_min: float = 0.25
    train_severity_max: float = 0.75

    def __post_init__(self) -> None:
        if self.policy not in _ACTION_SIZES:
            raise ValueError("training policy must be ppo or residual")
        if not 0 <= self.seed < 2**32:
            raise ValueError("training seed must be in [0, 2**32)")
        for name in ("steps", "rollout_steps", "horizon", "hidden_size", "epochs", "minibatch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("gamma", "gae_lambda", "clip_ratio"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        for name in ("learning_rate", "value_coef", "max_grad_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be nonnegative and finite")
        if not 0 <= self.train_severity_min <= self.train_severity_max <= 1:
            raise ValueError("training severity range must be within [0, 1]")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("training device must be cpu or cuda")


class _ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_size: int, hidden_size: int):
        super().__init__()
        self.actor = self._mlp(observation_size, hidden_size, action_size, 0.01)
        self.critic = self._mlp(observation_size, hidden_size, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((action_size,), -0.5))

    @staticmethod
    def _mlp(input_size: int, hidden_size: int, output_size: int, output_gain: float) -> nn.Sequential:
        layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size),
        )
        for layer, gain in zip((layers[0], layers[2], layers[4]), (math.sqrt(2), math.sqrt(2), output_gain)):
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
        return layers

    def distribution(self, observation: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(observation), self.log_std.clamp(-5, 2).exp())

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation).squeeze(-1)


def _log_prob(distribution: torch.distributions.Normal, latent: torch.Tensor) -> torch.Tensor:
    # Stable log derivative of tanh, including when float32 tanh rounds to ±1.
    log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (distribution.log_prob(latent) - log_jacobian).sum(dim=-1)


def _gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Bootstrap time limits from the final observation and stop trace propagation at reset."""
    errors = rewards + gamma * torch.where(terminated, 0.0, next_values) - values
    continues = (~(terminated | truncated)) * (gamma * gae_lambda)
    advantages = torch.empty_like(values)
    trace = values.new_zeros(())
    for index in range(len(rewards) - 1, -1, -1):
        trace = errors[index] + continues[index] * trace
        advantages[index] = trace
    return advantages


def _episode_action(action: np.ndarray, policy: str) -> np.ndarray:
    if policy == "residual":
        return np.pad(action, (0, 1))
    return action


@dataclass
class _Rollout:
    observations: torch.Tensor
    next_observations: torch.Tensor
    latents: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    active: torch.Tensor


def _update(
    model: _ActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: _Rollout,
    config: TrainConfig,
    generator: torch.Generator,
) -> dict[str, float]:
    with torch.no_grad():
        next_values = model.value(rollout.next_observations)
        advantages = _gae(
            rollout.rewards,
            rollout.values,
            next_values,
            rollout.terminated,
            rollout.truncated,
            config.gamma,
            config.gae_lambda,
        )
        returns = advantages + rollout.values
        active_advantages = advantages[rollout.active]
        if active_advantages.numel() > 1:
            advantages[rollout.active] = (active_advantages - active_advantages.mean()) / (
                active_advantages.std(unbiased=False) + 1e-8
            )

    metrics = {"actor_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    active_count = 0
    sample_count = 0
    device = rollout.observations.device
    for _ in range(config.epochs):
        indices = torch.randperm(len(advantages), device=device, generator=generator)
        for batch in indices.split(config.minibatch_size):
            observations = rollout.observations[batch]
            value_loss = 0.5 * F.mse_loss(model.value(observations), returns[batch])
            loss = config.value_coef * value_loss
            active_batch = batch[rollout.active[batch]]
            if active_batch.numel():
                distribution = model.distribution(rollout.observations[active_batch])
                ratio = (_log_prob(distribution, rollout.latents[active_batch]) - rollout.log_probs[active_batch]).exp()
                advantage = advantages[active_batch]
                clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
                actor_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                # Use the base Gaussian entropy as the exploration regularizer.
                entropy = distribution.entropy().sum(dim=-1).mean()
                loss = loss + actor_loss - config.entropy_coef * entropy
                active_count += len(active_batch)
                metrics["actor_loss"] += float(actor_loss.detach()) * len(active_batch)
                metrics["entropy"] += float(entropy.detach()) * len(active_batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("PPO produced a non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            sample_count += len(batch)
            metrics["value_loss"] += float(value_loss.detach()) * len(batch)

    metrics["actor_loss"] /= max(1, active_count)
    metrics["entropy"] /= max(1, active_count)
    metrics["value_loss"] /= sample_count
    metrics["actor_sample_fraction"] = active_count / sample_count
    return metrics


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train(config: TrainConfig, output: Path) -> dict:
    """Train on sampled single-disturbance episodes and atomically save inference weights."""
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA training requested but PyTorch cannot access a CUDA device")
    original_threads = torch.get_num_threads()
    try:
        if config.device == "cpu":
            torch.set_num_threads(1)
        return _train(config, Path(output))
    finally:
        if config.device == "cpu":
            torch.set_num_threads(original_threads)


def _train(config: TrainConfig, output: Path) -> dict:
    from roboadapt.experiment import Episode

    sampler = np.random.default_rng(config.seed)
    device = torch.device(config.device)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    action_size = _ACTION_SIZES[config.policy]
    episode = Episode(policy=config.policy, scenario="clean", severity=0, horizon=config.horizon)
    scenario_counts = {name: {"episodes": 0, "successes": 0} for name in TRAIN_SCENARIOS}
    pending_scenarios: list[str] = []

    def reset() -> tuple[np.ndarray, str]:
        if not pending_scenarios:
            pending_scenarios.extend(sampler.permutation(TRAIN_SCENARIOS).tolist())
        scenario = pending_scenarios.pop()
        severity = float(sampler.uniform(config.train_severity_min, config.train_severity_max)) if scenario != "clean" else 0.0
        # Use a dedicated high range, leaving the usual small evaluation seeds disjoint.
        seed = int(sampler.integers(2**30, 2**31))
        return episode.reset(seed, scenario=scenario, severity=severity), scenario

    try:
        observation, scenario = reset()
        observation_size = observation.size
        if observation_size != episode.observation_size or episode.action_size != 4:
            raise ValueError("Episode observation or action size is incompatible with PPO")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            model = _ActorCritic(observation_size, action_size, config.hidden_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)
        episode_return = 0.0
        completed = 0
        sum_return = 0.0
        count_active = 0
        metrics: dict[str, float] = {}
        for updated in range(0, config.steps, config.rollout_steps):
            rows = []
            for _ in range(min(config.rollout_steps, config.steps - updated)):
                state = torch.as_tensor(observation, dtype=torch.float32, device=device).clone()
                with torch.no_grad():
                    distribution = model.distribution(state)
                    noise = torch.randn(action_size, device=device, generator=generator)
                    latent = distribution.loc + distribution.scale * noise
                    log_prob = _log_prob(distribution, latent)
                    value = model.value(state)
                action = _episode_action(latent.tanh().cpu().numpy(), config.policy)
                next_observation, reward, terminated, truncated, info = episode.step(action)
                # The pre-action gate makes a masked policy term independent of sampled noise.
                active = config.policy == "ppo" or bool(info["residual_active"])
                rows.append((
                    state,
                    torch.as_tensor(next_observation, dtype=torch.float32, device=device).clone(),
                    latent,
                    log_prob,
                    value,
                    torch.tensor(float(reward), device=device),
                    torch.tensor(bool(terminated), device=device),
                    torch.tensor(bool(truncated), device=device),
                    torch.tensor(active, device=device),
                ))
                count_active += active
                episode_return += float(reward)
                observation = next_observation
                if terminated or truncated:
                    scenario_counts[scenario]["episodes"] += 1
                    scenario_counts[scenario]["successes"] += bool(info["success"])
                    completed += 1
                    sum_return += episode_return
                    episode_return = 0.0
                    observation, scenario = reset()
            rollout = _Rollout(*(torch.stack(column) for column in zip(*rows)))
            metrics = _update(model, optimizer, rollout, config, generator)

        summary = {
            "policy": config.policy,
            "seed": config.seed,
            "steps": config.steps,
            "updates": math.ceil(config.steps / config.rollout_steps),
            "episodes_completed": completed,
            "mean_episode_return": sum_return / completed if completed else None,
            "active_steps": count_active,
            "scenarios": scenario_counts,
            "last_update": metrics,
        }
        _save_checkpoint(output, {
            "version": _CHECKPOINT_VERSION,
            "policy": config.policy,
            "observation_size": observation_size,
            "action_size": action_size,
            "hidden_size": config.hidden_size,
            "config": asdict(config),
            "state_dict": model.state_dict(),
            "summary": summary,
        })
        return summary
    finally:
        episode.close()


def load_policy(path: Path, *, policy: str, observation_size: int) -> Callable[[np.ndarray], np.ndarray]:
    """Load a compatible checkpoint for deterministic tanh-of-mean inference on CPU."""
    if policy not in _ACTION_SIZES:
        raise ValueError("checkpoint policy must be ppo or residual")
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    expected = {
        "version": _CHECKPOINT_VERSION,
        "policy": policy,
        "observation_size": observation_size,
        "action_size": _ACTION_SIZES[policy],
    }
    if not isinstance(checkpoint, dict):
        raise ValueError("invalid RoboAdapt PPO checkpoint")
    for name, value in expected.items():
        if checkpoint.get(name) != value:
            raise ValueError(f"incompatible checkpoint {name}: expected {value!r}, got {checkpoint.get(name)!r}")
    with torch.random.fork_rng(devices=[]):
        model = _ActorCritic(observation_size, _ACTION_SIZES[policy], checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    def predict(observation: np.ndarray) -> np.ndarray:
        if observation.shape != (observation_size,):
            raise ValueError(f"expected a flat observation of size {observation_size}")
        with torch.inference_mode():
            action = model.actor(torch.as_tensor(observation, dtype=torch.float32)).tanh().numpy()
        return _episode_action(action, policy)

    return predict
