import unittest

import numpy as np

from roboadapt.control import CommandReceiver
from roboadapt.experiment import Episode


class CommandReceiverTests(unittest.TestCase):
    def test_channel_guards_keep_fresh_commands_and_filter_stale_commands(self):
        close = np.array([0.25, 0.5, -0.5, -1.0], dtype=np.float32)
        open_gripper = np.array([0.5, -0.25, 0.75, 1.0], dtype=np.float32)

        for guard_arm, guard_gripper in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(guard_arm=guard_arm, guard_gripper=guard_gripper):
                receiver = CommandReceiver(guard_arm=guard_arm, guard_gripper=guard_gripper)
                applied, *flags = receiver.apply(4, close)
                self.assertEqual(flags, [False, False, False])
                np.testing.assert_array_equal(applied, close)

                expected = open_gripper.copy()
                if guard_arm:
                    expected[:3] = 0
                if guard_gripper:
                    expected[-1] = close[-1]
                original = open_gripper.copy()
                for sequence in (2, 4):
                    applied, *flags = receiver.apply(sequence, open_gripper)
                    self.assertEqual(flags, [True, guard_arm, guard_gripper])
                    np.testing.assert_array_equal(applied, expected)
                    np.testing.assert_array_equal(open_gripper, original)

                applied, *flags = receiver.apply(5, open_gripper)
                self.assertEqual(flags, [False, False, False])
                np.testing.assert_array_equal(applied, open_gripper)


class CarryReplayTests(unittest.TestCase):
    def test_ordered_delay_has_no_stale_arrival(self):
        traces = []
        for policy in ("gated", "guard-gripper"):
            episode = Episode(policy=policy, scenario="ordered-combined", severity=0.85, horizon=100)
            try:
                episode.reset(100)
                while True:
                    _, _, terminated, truncated, _ = episode.step()
                    if terminated or truncated:
                        break
                row = episode.result()
                self.assertEqual(row["no_packet_steps"], 7)
                self.assertEqual(row["grip_guard_steps"], 0)
                self.assertEqual(row["event_step"], row["carry_anchor_step"])
                sequences = [
                    sample["command_sequence"] for sample in episode.samples
                    if sample["command_sequence"] is not None
                ]
                self.assertIsNotNone(row["event_step"])
                self.assertEqual(sequences, sorted(set(sequences)))
                traces.append(episode.samples)
            finally:
                episode.close()
        self.assertEqual(*traces)

    def test_guards_share_pre_fault_state_and_preserve_the_gripper_target(self):
        policies = ("gated", "guard-arm", "guard-gripper", "guard-both")
        cases = ("clean", "impulse", "delay", "combined")
        rows = {}
        event_samples = {}
        for policy in policies:
            episode = Episode(policy=policy, scenario="clean", severity=0, horizon=30)
            try:
                for scenario in cases:
                    with self.subTest(policy=policy, scenario=scenario):
                        episode.reset(
                            100, scenario=scenario, severity=0 if scenario == "clean" else 0.85,
                            rebuild_scene=True,
                        )
                        while True:
                            _, _, terminated, truncated, sample = episode.step()
                            if sample["event"]:
                                event_samples[policy, scenario] = sample
                            if terminated or truncated:
                                break
                        rows[policy, scenario] = episode.result()
            finally:
                episode.close()

        reference = rows["gated", "clean"]
        anchor = reference["carry_anchor_step"]
        signature = reference["carry_anchor_signature"]
        self.assertIsInstance(anchor, int)
        self.assertIsInstance(signature, str)

        for (policy, scenario), row in rows.items():
            with self.subTest(policy=policy, scenario=scenario):
                self.assertEqual(row["carry_anchor_step"], anchor)
                self.assertEqual(row["carry_anchor_signature"], signature)
                self.assertEqual(row["event_step"], None if scenario == "clean" else anchor)
                expects_replay = scenario in ("delay", "combined")
                self.assertEqual(row["stale_open_on_event"], expects_replay)
                self.assertEqual(row["arm_guard_steps"] > 0, expects_replay and policy in ("guard-arm", "guard-both"))
                self.assertEqual(
                    row["grip_guard_steps"] > 0, expects_replay and policy in ("guard-gripper", "guard-both")
                )

        unprotected = event_samples["gated", "combined"]
        protected = event_samples["guard-gripper", "combined"]
        self.assertTrue(unprotected["stale_received"] and protected["stale_received"])
        self.assertEqual(unprotected["command_sequence"], protected["command_sequence"])
        self.assertEqual(unprotected["received_action"], protected["received_action"])
        self.assertGreater(unprotected["applied_action"][-1], 0)
        self.assertLess(protected["applied_action"][-1], 0)
        self.assertFalse(unprotected["grasped"])
        self.assertTrue(protected["grasped"])


if __name__ == "__main__":
    unittest.main()
