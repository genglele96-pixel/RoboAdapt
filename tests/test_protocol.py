import unittest

import numpy as np

from roboadapt.benchmark import paired_difference
from roboadapt.experiment import Episode
from roboadapt.scenarios import Intervention


def run(ep, seed, scenario, severity):
    ep.reset(seed, scenario=scenario, severity=severity)
    for _ in range(ep.horizon):
        obs, _, terminated, truncated, _ = ep.step()
        if terminated or truncated:
            break
    return obs, ep.result(), ep.samples


class ProtocolTests(unittest.TestCase):
    def test_interventions_have_independent_repeatable_geometry(self):
        clean = Intervention.seeded("clean", 0, 101)
        shift = Intervention.seeded("shift", .7, 101)
        np.testing.assert_array_equal(clean.direction, shift.direction)
        self.assertAlmostEqual(shift.shift_m, .099)
        combined = Intervention.seeded("combined", .85, 101)
        self.assertAlmostEqual(combined.force_n, 15.6)
        self.assertEqual(combined.delay_steps, 7)

    def test_paired_difference_keeps_no_event_seeds_and_uses_seed_identity(self):
        rows = [
            {"seed": 8, "success": True, "event_step": None},
            {"seed": 3, "success": True, "event_step": 4},
        ]
        ref = [{"seed": 3, "success": False}, {"seed": 8, "success": True}]
        paired = paired_difference(rows, ref)
        self.assertEqual(paired["n"], 2)
        self.assertEqual(paired["delta"], .5)
        self.assertIsNone(paired_difference(rows, [])["delta"])

    def test_real_pickcube_matched_reset_and_gated_displacement_recovery(self):
        ep = Episode(policy="gated", scenario="clean", severity=0, horizon=75)
        self.addCleanup(ep.close)
        observation, clean, _ = run(ep, 0, "clean", 0)
        self.assertEqual(observation.shape, (ep.observation_size,))
        self.assertTrue(clean["success"])
        self.assertIsNone(clean["event_step"])
        self.assertFalse(clean["false_alarm"])

        _, shifted, trace = run(ep, 0, "shift", .7)
        self.assertEqual(clean["initial_cube_xyz"], shifted["initial_cube_xyz"])
        self.assertEqual(clean["initial_goal_xyz"], shifted["initial_goal_xyz"])
        self.assertTrue(shifted["success"])
        self.assertEqual(shifted["event_step"], shifted["post_event_alarm_step"])
        self.assertEqual(shifted["replans"], 1)
        self.assertEqual(sum(sample["event"] for sample in trace), 1)
        _, repeated, repeated_trace = run(ep, 0, "shift", .7)
        self.assertEqual(shifted, repeated)
        self.assertEqual(trace, repeated_trace)

    def test_real_delayed_actions_use_previously_requested_commands(self):
        ep = Episode(policy="gated", scenario="delay", severity=.7, horizon=75)
        self.addCleanup(ep.close)
        _, row, trace = run(ep, 0, "delay", .7)
        self.assertIsNotNone(row["event_step"])
        delayed = [sample for sample in trace if sample["delay_steps"]]
        self.assertGreater(len(delayed), 0)
        for sample in delayed:
            command_step = sample["step"] - sample["delay_steps"]
            self.assertEqual(sample["applied_action"], trace[command_step - 1]["command"])
        self.assertEqual(row["false_alarm"], False)


if __name__ == "__main__":
    unittest.main()
