"""Regression coverage for memory kills and the common LSTM state interface."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np
import torch

from cartpole_lnn.envs import make_env
from cartpole_lnn.models import make_policy
from cartpole_lnn.training import EpisodeDataset, PPOConfig, train_bc, train_ppo


class TrainingFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def write_data(self, path, shift=0.):
        obs = np.arange(24 * 4, dtype=np.float32).reshape(24, 4) / 100 + shift
        act = np.arange(24, dtype=np.float32).reshape(-1, 1) / 100
        ep_idx = np.repeat(np.arange(3), 8)
        np.savez_compressed(path, obs=obs, act=act, ep_idx=ep_idx)
        return obs, act, ep_idx

    def test_streamed_mapping_preserves_arrays_and_window_sampling(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.npz'
            obs, act, _ = self.write_data(path)
            mapped = EpisodeDataset(path, mmap=True)
            eager = EpisodeDataset(path, mmap=False)
            self.assertIsInstance(mapped.obs, np.memmap)
            self.assertFalse(mapped.obs.flags.writeable)
            np.testing.assert_array_equal(mapped.obs, obs)
            for seed in range(4):
                a = mapped.sample_windows(3, 4, np.random.default_rng(seed))
                b = eager.sample_windows(3, 4, np.random.default_rng(seed))
                for first, second in zip(a, b):
                    np.testing.assert_array_equal(first, second)
                    self.assertTrue(first.flags.c_contiguous)
                # Independent reconstruction of the original B,L gather + transpose.
                rng = np.random.default_rng(seed)
                eps = rng.choice(np.arange(3), size=3)
                offs = np.array([rng.integers(0, 5) for _ in eps])
                indices = eps[:, None] * 8 + offs[:, None] + np.arange(4)[None, :]
                np.testing.assert_array_equal(a[0], np.swapaxes(obs[indices], 0, 1))
                np.testing.assert_array_equal(a[1], np.swapaxes(act[indices], 0, 1))

    def test_subset_keeps_whole_episodes_without_materializing_observations(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.npz'
            obs, _, ep_idx = self.write_data(path)
            dataset = EpisodeDataset(path, max_transitions=7, rng=np.random.default_rng(4), mmap=True)
            chosen = np.random.default_rng(4).permutation(np.unique(ep_idx))[0]
            self.assertEqual(len(dataset.obs), 8)
            self.assertIsInstance(dataset.obs.source, np.memmap)
            np.testing.assert_array_equal(dataset.obs[:], obs[ep_idx == chosen])
            sampled, _ = dataset.sample_windows(2, 4, np.random.default_rng(1))
            self.assertEqual(sampled.shape, (4, 2, 4))

    def test_changed_source_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.npz'
            self.write_data(path)
            first = EpisodeDataset(path, mmap=True)
            expected, _, _ = self.write_data(path, shift=5.)
            second = EpisodeDataset(path, mmap=True)
            self.assertNotEqual(first.obs.filename, second.obs.filename)
            np.testing.assert_array_equal(second.obs, expected)

    def test_concurrent_cache_open_is_complete_and_lossless(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.npz'
            expected, _, _ = self.write_data(path)
            with ThreadPoolExecutor(max_workers=2) as pool:
                datasets = list(pool.map(lambda _: EpisodeDataset(path, mmap=True), range(2)))
            for dataset in datasets:
                np.testing.assert_array_equal(dataset.obs, expected)
            self.assertEqual(datasets[0].obs.filename, datasets[1].obs.filename)
            self.assertFalse(list(Path(temp).rglob('.extract-*.npy')))

    def test_too_short_episodes_have_an_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.npz'
            self.write_data(path)
            dataset = EpisodeDataset(path, mmap=False)
            with self.assertRaisesRegex(ValueError, 'no dataset episode is long enough'):
                dataset.sample_windows(2, 9, np.random.default_rng(1))

    def test_lstm_carries_both_states_and_matches_torch_cell(self):
        policy = make_policy((4,), {'cell_type': 'lstm'})
        core = policy.core
        state = core.initial_state(3, 'cpu')
        self.assertEqual(state.shape, (3, 48))
        for _ in range(3):
            inputs = torch.randn(3, 4)
            h, c = state.split(24, dim=-1)
            expected_h, expected_c = core.cell(inputs, (h, c))
            out, state, _ = core.step(inputs, state)
            torch.testing.assert_close(state, torch.cat((expected_h, expected_c), dim=-1))
            torch.testing.assert_close(out, core.readout(expected_h))
        self.assertEqual(policy.critic[0].in_features, 24)
        (out.square().sum()).backward()
        self.assertIsNotNone(core.cell.weight_hh.grad)

    def test_lstm_policy_cnn_sequence_backward_and_critic_detachment(self):
        policy = make_policy((2, 84, 84), {'cell_type': 'lstm', 'frontend': 'cnn4'})
        seq = torch.rand(3, 2, 2, 84, 84)
        means, values, final_state, _ = policy.forward_sequence(seq, policy.initial_state(2, 'cpu'))
        self.assertEqual(final_state.shape, (2, 48))
        values.sum().backward(retain_graph=True)
        self.assertTrue(all(p.grad is None for p in policy.core.parameters()))
        means.square().mean().backward()
        self.assertTrue(torch.isfinite(policy.core.cell.weight_ih.grad).all())

    def test_lstm_bc_training_and_live_progress(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            path = Path(temp) / 'data.npz'
            self.write_data(path)
            policy = make_policy((4,), {'cell_type': 'lstm'})
            dataset = EpisodeDataset(path, mmap=False)
            history = train_bc(policy, dataset, 'cpu', steps=2, batch=2, window=4, burn_in=1, log_every=2)
            self.assertEqual(history['step'], [2])
            self.assertTrue(np.isfinite(history['loss']).all())
            self.assertIn('[BC] step 1/2', output.getvalue())
            self.assertIn('[BC] step 2/2', output.getvalue())

    def test_lstm_ppo_handles_terminal_resets_timeouts_and_live_progress(self):
        policy = make_policy((4,), {'cell_type': 'lstm'})
        cfg = PPOConfig(total_steps=16, n_envs=2, rollout_len=4, chunk_len=2, epochs=1, minibatch_seqs=4)
        with redirect_stdout(io.StringIO()) as output:
            history = train_ppo(policy, [lambda: make_env('full', max_steps=3)] * 2, 'cpu', cfg)
        self.assertEqual(history['steps'], [8, 16])
        self.assertTrue(np.isfinite(history['mean_return']).all())
        self.assertIn('update 2/2', output.getvalue())

    def test_mechanism_evaluator_resets_packed_lstm_memory(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from liquid_interventions import MechanismController
        policy = make_policy((4,), {'cell_type': 'lstm'})
        controller = MechanismController(policy, 2, 1., reset_steps=2)
        controller.act(np.zeros((2, 4), dtype=np.float32))
        first = controller.hidden.clone()
        controller.act(np.zeros((2, 4), dtype=np.float32))
        controller.act(np.zeros((2, 4), dtype=np.float32))
        self.assertEqual(controller.hidden.shape, (2, 48))
        torch.testing.assert_close(controller.hidden, first)

    def test_grid_empty_selection_never_runs_all_models_and_signals_are_explained(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/run_grid.py'
        spec = importlib.util.spec_from_file_location('grid_under_test', path)
        grid = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(grid)
        self.assertEqual(grid.build_jobs([0], only=[]), [])
        self.assertIn('SIGKILL', grid.describe_failure(-9))
        self.assertIn('RAM', grid.describe_failure(-9))
        self.assertIn('code 1', grid.describe_failure(1))


if __name__ == '__main__':
    unittest.main()
