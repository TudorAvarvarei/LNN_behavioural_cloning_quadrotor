import unittest

from analysis.statistics import aggregate_training_seeds, student_t_interval, wilson_interval


class StatisticsTests(unittest.TestCase):
    def test_wilson(self):
        low, high = wilson_interval(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_t_interval(self):
        low, high = student_t_interval([1.0, 2.0, 3.0])
        self.assertLess(low, 2.0)
        self.assertGreater(high, 2.0)

    def test_seed_means_are_aggregation_unit(self):
        rows = [
            {"architecture": "cfc", "training_seed": 1, "metric": 1.0},
            {"architecture": "cfc", "training_seed": 1, "metric": 3.0},
            {"architecture": "cfc", "training_seed": 2, "metric": 6.0},
        ]
        result = aggregate_training_seeds(rows, "metric")[0]
        self.assertEqual(result["training_seeds"], 2)
        self.assertAlmostEqual(result["mean_across_seed_means"], 4.0)


if __name__ == "__main__":
    unittest.main()
