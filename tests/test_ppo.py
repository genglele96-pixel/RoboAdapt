import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from roboadapt.ppo import TrainConfig, _gae, load_policy, train


class _Episode:
    action_size = 4
    observation_size = 3

    def __init__(self, **kwargs):
        self.policy = kwargs["policy"]

    def reset(self, seed, *, scenario, severity):
        self.steps = 0
        return np.zeros(self.observation_size, dtype=np.float32)

    def step(self, action):
        assert action.shape == (self.action_size,)
        if self.policy == "residual":
            assert action[-1] == 0
        self.steps += 1
        observation = np.ones(self.observation_size, dtype=np.float32) * self.steps
        return observation, 1.0, False, self.steps == 4, {"success": False, "residual_active": False}

    def close(self):
        pass


class PPOTests(unittest.TestCase):
    def test_gae_bootstraps_truncation_and_stops_at_episode_boundary(self):
        advantages = _gae(
            rewards=torch.tensor([1.0, 1.0, 10.0, 7.0]),
            values=torch.tensor([0.0, 2.0, 3.0, 1.0]),
            next_values=torch.tensor([2.0, 4.0, 99.0, 3.0]),
            terminated=torch.tensor([False, False, True, False]),
            truncated=torch.tensor([False, True, False, False]),
            gamma=0.5,
            gae_lambda=1.0,
        )
        torch.testing.assert_close(advantages, torch.tensor([2.5, 1.0, 7.0, 7.5]))

    def test_training_round_trip_and_inactive_residual_mask(self):
        with tempfile.TemporaryDirectory() as tmp, patch("roboadapt.experiment.Episode", _Episode):
            directory = Path(tmp)
            before = directory / "before.pt"
            after = directory / "after.pt"
            kwargs = dict(rollout_steps=4, horizon=4, epochs=1, hidden_size=8, minibatch_size=2)
            train(TrainConfig(steps=1, **kwargs), before)
            summary = train(TrainConfig(steps=9, **kwargs), after)
            self.assertEqual(summary["episodes_completed"], 2)
            self.assertEqual(summary["active_steps"], 0)
            self.assertEqual(summary["last_update"]["actor_sample_fraction"], 0.0)
            first = load_policy(before, policy="residual", observation_size=3)
            final = load_policy(after, policy="residual", observation_size=3)
            observation = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            np.testing.assert_array_equal(first(observation), final(observation))
            self.assertEqual(final(observation).shape, (4,))
            self.assertEqual(final(observation)[-1], 0)
            with self.assertRaisesRegex(ValueError, "checkpoint policy"):
                load_policy(after, policy="ppo", observation_size=3)


if __name__ == "__main__":
    unittest.main()
