import unittest

import numpy as np

from analysis.sample_efficiency import select_complete_trajectories, trajectory_subset_indices


class SampleEfficiencyTests(unittest.TestCase):
    def test_deterministic_complete_trajectory_selection(self):
        first = trajectory_subset_indices(20, 0.25, 7)
        second = trajectory_subset_indices(20, 0.25, 7)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 5)

    def test_full_fraction_preserves_arrays(self):
        x = np.zeros((4, 3, 2))
        y = np.ones((4, 1, 2))
        selected_x, selected_y, indices = select_complete_trajectories(x, y, 1.0, 42)
        self.assertIs(selected_x, x)
        self.assertIs(selected_y, y)
        np.testing.assert_array_equal(indices, np.arange(4))


if __name__ == "__main__":
    unittest.main()
