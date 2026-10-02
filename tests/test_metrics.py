import unittest

import numpy as np

from analysis.metrics import (
    HoverCriteria,
    aggregate_episode_metrics,
    classify_failure,
    degradation,
    hover_mask,
    mse,
    position_error,
    rmse,
    rms_action,
    rms_action_delta,
    rms_action_jerk,
    settling_index,
)


class MetricTests(unittest.TestCase):
    def test_mse_and_rmse(self):
        prediction = np.array([0.0, 2.0])
        target = np.array([0.0, 0.0])
        self.assertAlmostEqual(float(mse(prediction, target)), 2.0)
        self.assertAlmostEqual(float(rmse(prediction, target)), np.sqrt(2.0))

    def test_control_metrics(self):
        actions = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
        self.assertAlmostEqual(rms_action(actions), np.sqrt(10.0 / 3.0))
        self.assertAlmostEqual(rms_action_delta(actions), np.sqrt(2.5))
        self.assertAlmostEqual(rms_action_jerk(actions), 1.0)

    def test_position_and_hover_ignore_yaw(self):
        states = np.zeros((2, 19))
        states[0, :3] = [3.0, 4.0, 0.0]
        states[1, 8] = 100.0
        self.assertEqual(position_error(states).tolist(), [5.0, 0.0])
        self.assertTrue(hover_mask(states[1:], HoverCriteria(dwell_time=0.0))[0])

    def test_dwell_settling(self):
        mask = np.array([False, True, True, True, False])
        self.assertEqual(settling_index(mask, dt=0.1, dwell_time=0.2), 1)
        self.assertIsNone(settling_index(mask, dt=0.1, dwell_time=0.3))

    def test_failure_accounting(self):
        states = np.zeros((3, 19))
        self.assertEqual(classify_failure(states, np.array([False, True, False]), None, False), "reached_neighborhood_not_stabilized")
        rows = [
            {"success": True, "failure_reason": "success", "settling_time": 1.0},
            {"success": False, "failure_reason": "never_reached_neighborhood", "settling_time": None},
        ]
        summary = aggregate_episode_metrics(rows)
        self.assertEqual(summary["success_count"], 1)
        self.assertAlmostEqual(summary["hover_success_rate"], 0.5)
        self.assertEqual(summary["failure_counts"]["never_reached_neighborhood"], 1)

    def test_degradation_direction(self):
        self.assertAlmostEqual(degradation(0.8, 1.0, higher_is_better=True)["absolute_degradation"], 0.2)
        self.assertAlmostEqual(degradation(1.2, 1.0, higher_is_better=False)["absolute_degradation"], 0.2)


if __name__ == "__main__":
    unittest.main()
