"""Numerical probe stability and recovery of already trained checkpoints."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cartpole_lnn.interpret import collect_probe_data, linear_probe_r2
from cartpole_lnn.models import make_policy


class LinearProbeTests(unittest.TestCase):
    def test_large_duplicate_features_decode_states_without_a_singular_solve(self):
        rng = np.random.default_rng(7)
        base = rng.normal(size=(300, 4)).astype(np.float32)
        features = np.column_stack([base, 1e4 * base[:, 0], 1e4 * base[:, 0], np.ones(300)]).astype(np.float32)
        scores = linear_probe_r2(features, base)
        self.assertEqual(list(scores), ['x', 'x_dot', 'theta', 'theta_dot'])
        self.assertTrue(all(np.isfinite(value) and value > .999 for value in scores.values()))

    def test_ridge_objective_and_split_match_well_conditioned_reference(self):
        rng = np.random.default_rng(14)
        features = rng.normal(size=(80, 3))
        states = rng.normal(size=(80, 4)) + 2.
        indices = np.random.default_rng(6).permutation(80)
        train, test = indices[:56], indices[56:]
        design = np.column_stack([features, np.ones(80)])
        coefficients = np.linalg.solve(design[train].T @ design[train] + .2 * np.eye(4),
                                       design[train].T @ states[train])
        expected = 1. - np.sum((states[test] - design[test] @ coefficients) ** 2, axis=0) / (
            np.sum((states[test] - states[test].mean(axis=0)) ** 2, axis=0) + 1e-12)
        scores = linear_probe_r2(features, states, ridge=.2, seed=6)
        np.testing.assert_allclose(list(scores.values()), expected, atol=1e-12)
        self.assertEqual(scores, linear_probe_r2(features, states, ridge=.2, seed=6))

    def test_unregularized_rank_deficient_and_underdetermined_probes(self):
        rng = np.random.default_rng(9)
        base = rng.normal(size=(30, 4))
        features = np.tile(base, (1, 12))
        scores = linear_probe_r2(features, base, ridge=0.)
        np.testing.assert_allclose(list(scores.values()), np.ones(4), atol=1e-12)

    def test_constant_features_and_targets_still_return_finite_scores(self):
        scores = linear_probe_r2(np.ones((30, 5)), np.ones((30, 4)))
        self.assertTrue(np.isfinite(list(scores.values())).all())

    def test_invalid_input_reports_the_data_problem(self):
        good_features = np.ones((10, 2))
        good_states = np.ones((10, 4))
        cases = [
            (np.ones(10), good_states, {}, 'shape'),
            (good_features, np.ones((9, 4)), {}, 'shape'),
            (np.full((10, 2), np.nan), good_states, {}, 'finite'),
            (good_features, np.full((10, 4), np.inf), {}, 'finite'),
            (good_features, good_states, {'ridge': -1.}, 'non-negative'),
            (good_features, good_states, {'ridge': np.inf}, 'finite'),
            (good_features[:1], good_states[:1], {}, 'split'),
            (good_features, good_states, {'train_frac': 1.}, 'split'),
        ]
        for features, states, kwargs, message in cases:
            with self.subTest(message=message, kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    linear_probe_r2(features, states, **kwargs)


class AnalysisRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        path = Path(__file__).resolve().parents[1] / 'scripts/run_cell.py'
        spec = importlib.util.spec_from_file_location('run_cell_probe_test', path)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def saved_run(self, directory, obs_type='full'):
        cfg = {'name': 'recovery_lstm', 'paradigm': 'rl', 'obs_type': obs_type,
               'cell_type': 'lstm', 'frontend': 'none', 'env': {'max_steps': 2}}
        shape = (2, 84, 84) if obs_type == 'pixel' else (4,)
        policy = make_policy(shape, cfg)
        run = Path(directory) / 'seed3'
        run.mkdir()
        (run / 'meta.json').write_text(json.dumps({'cfg': cfg, 'seed': 3}))
        torch.save(policy.state_dict(), run / 'policy.pt')
        (run / 'history.json').write_text('{"steps": [1499136]}')
        (run / 'performance.json').write_text('{"return": [492.5, 1.0]}')
        (run / 'performance.csv').write_text('return,length\n492.5,500\n')
        (run / 'robustness.csv').write_text('sweep,return\nnoise,490\n')
        return run, policy

    def test_streamed_pixel_pooling_preserves_probe_data_and_policy_trajectory(self):
        policy = make_policy((2, 84, 84), {'cell_type': 'lstm', 'frontend': 'none'})
        plain = collect_probe_data(policy, 'cpu', 'pixel', n_episodes=1, env_kwargs={'max_steps': 3})
        pooled = collect_probe_data(policy, 'cpu', 'pixel', n_episodes=1, env_kwargs={'max_steps': 3},
                                    pool_raw_pixels=True)
        expected = plain[0].reshape(3, 2, 28, 3, 28, 3).mean(axis=(3, 5)).reshape(3, -1)
        np.testing.assert_array_equal(pooled[0], expected)
        for first, second in zip(plain[1:], pooled[1:]):
            np.testing.assert_array_equal(first, second)
        self.assertEqual(pooled[0].nbytes * 9, plain[0].nbytes)

    def fingerprints(self, run):
        names = ['meta.json', 'policy.pt', 'history.json', 'performance.json', 'performance.csv', 'robustness.csv']
        return {name: (hashlib.sha256((run / name).read_bytes()).hexdigest(),
                       (run / name).stat().st_mtime_ns) for name in names}

    def invoke_recovery(self, run):
        argv = ['run_cell.py', '--analyze-only', str(run), '--device', 'cpu']
        with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()), \
                patch.object(self.runner, 'load_config', side_effect=AssertionError('must use saved metadata')), \
                patch.object(self.runner, 'train_bc', side_effect=AssertionError('must not retrain')), \
                patch.object(self.runner, 'train_ppo', side_effect=AssertionError('must not retrain')), \
                patch.object(self.runner, 'run_all_sweeps', side_effect=AssertionError('must not reevaluate')):
            self.runner.main()

    def test_checkpoint_recovery_preserves_training_and_evaluation_for_vector_and_pixel(self):
        for obs_type in ('full', 'pixel'):
            with self.subTest(obs_type=obs_type), tempfile.TemporaryDirectory() as directory:
                run, original = self.saved_run(directory, obs_type)
                before = self.fingerprints(run)
                with patch.object(self.runner, 'analyze_policy', wraps=self.runner.analyze_policy) as analyze:
                    self.invoke_recovery(run)
                loaded = analyze.call_args.args[0]
                for name, tensor in original.state_dict().items():
                    torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
                self.assertEqual(self.fingerprints(run), before)
                self.assertEqual(json.loads((run / 'run_complete.json').read_text()), {'interpretability': 'complete'})
                probes = json.loads((run / 'probes.json').read_text())
                self.assertTrue(np.isfinite(list(probes['hidden_r2'].values())).all())
                if obs_type == 'pixel':
                    self.assertTrue((run / 'saliency.npz').is_file())
                else:
                    self.assertTrue((run / 'lqr_compare.json').is_file())

    def test_failed_analysis_does_not_mark_run_complete_or_change_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.saved_run(directory)
            before = self.fingerprints(run)
            with patch.object(self.runner, 'collect_probe_data', side_effect=ValueError('invalid probe data')):
                with self.assertRaisesRegex(ValueError, 'invalid probe data'):
                    self.invoke_recovery(run)
            self.assertFalse((run / 'run_complete.json').exists())
            self.assertEqual(self.fingerprints(run), before)

    def test_missing_evaluation_files_do_not_produce_a_completion_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.saved_run(directory)
            (run / 'robustness.csv').unlink()
            with redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as failure:
                    self.invoke_recovery(run)
            self.assertEqual(failure.exception.code, 2)
            self.assertIn('robustness.csv', errors.getvalue())
            self.assertFalse((run / 'run_complete.json').exists())


if __name__ == '__main__':
    unittest.main()
