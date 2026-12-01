import unittest

import numpy as np

from roboadapt.experiment import Episode
from roboadapt.grasp_stress import GraspCase, _evaluate, build_cases


class GraspStressTests(unittest.TestCase):
    def test_opposite_signed_directions_are_distinct(self):
        cases = build_cases(["cube"], [90, 270], [18], ["early"])
        self.assertEqual([case.angle_deg for case in cases], [None, 90, -90])
        self.assertEqual(len({case.label for case in cases}), 3)
        with self.assertRaisesRegex(ValueError, "Angles must be distinct"):
            build_cases(["cube"], [90, 450], [18], ["early"])

    def test_late_pulse_records_physics_ticks_and_exact_direction(self):
        episode = Episode(
            policy="guard-gripper", scenario="clean", severity=0, horizon=100,
            manual=True, contact_telemetry=True,
        )
        self.addCleanup(episode.close)
        row = _evaluate(episode, GraspCase("cube", "late", 90, 12), 400)
        self.assertEqual(row["event_step"], row["carry_anchor_step"] + 3)
        self.assertEqual(row["event_tick"], 1 + (row["event_step"] - 1) * 5)
        fx, fy, fz = row["force_world_xyz_n"]
        jx, jy = row["jaw_world_xy"]
        np.testing.assert_allclose([fx, fy, fz], [-12 * jy, 12 * jx, 0], atol=1e-6)
        self.assertAlmostEqual(row["intervention"]["force_n"], 12, places=5)
        self.assertAlmostEqual(row["intervention"]["force_duration_s"], 0.02)
        samples = episode.env.contact_trace.samples
        self.assertEqual([sample["event_time_ms"] for sample in samples], list(range(-50, 101, 10)))
        self.assertTrue(row["pre_event_grasped"])
        self.assertIsInstance(row["early_loss"], bool)

        clean = _evaluate(episode, GraspCase("cube"), 400)
        self.assertIsNone(clean["event_step"])
        self.assertIsNone(clean["early_loss"])
        self.assertEqual(episode.env.contact_trace.samples, [])
        self.assertGreater(clean["episode_peak_normal_force_n"], 0)


if __name__ == "__main__":
    unittest.main()
