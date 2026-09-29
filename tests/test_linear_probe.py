import unittest

import numpy as np

from analysis.linear_probe import evaluate_linear_probe, r2_score, split_probe_episodes


class LinearProbeTests(unittest.TestCase):
    def test_episode_split_is_disjoint(self):
        train, test = split_probe_episodes(np.repeat(np.arange(8), 4), seed=9)
        self.assertFalse(set(train).intersection(test))
        self.assertEqual(set(train).union(test), set(range(8)))

    def test_r2(self):
        target = np.arange(10, dtype=float)[:, None]
        self.assertAlmostEqual(float(r2_score(target, target)[0]), 1.0)

    def test_probe_decodes_linear_state_with_trajectory_split(self):
        rng = np.random.default_rng(3)
        episode_ids = np.repeat(np.arange(8), 20)
        hidden = rng.normal(size=(len(episode_ids), 16))
        weights = rng.normal(size=(16, 12))
        states = hidden @ weights
        result = evaluate_linear_probe(hidden, states, episode_ids, seed=5, alpha=1e-8)
        self.assertGreater(result["overall"]["grouped_mean_r2"]["position"], 0.999)


if __name__ == "__main__":
    unittest.main()
