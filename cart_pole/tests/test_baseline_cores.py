"""Fast interface and temporal-property checks for the baseline cores."""

import unittest

import torch

from cartpole_lnn.models import CTRNNCore, MLPCore, RNNCore, make_policy


class BaselineCoreTests(unittest.TestCase):
    def test_common_interface_and_parameter_matching(self):
        x = torch.randn(3, 4)
        counts = {}
        for name, cls in (("ctrnn", CTRNNCore), ("rnn", RNNCore), ("mlp", MLPCore)):
            core = cls(4, units=24, motor_units=4)
            out, hidden, tau = core.step(x, core.initial_state(3, "cpu"), record_tau=True)
            self.assertEqual(out.shape, (3, 4))
            self.assertEqual(hidden.shape, (3, 24))
            self.assertEqual(tau is not None, name == "ctrnn")
            counts[name] = sum(p.numel() for p in core.parameters())
        self.assertEqual(len(set(counts.values())), 1, counts)

    def test_mlp_is_memoryless(self):
        core = MLPCore(4)
        x = torch.randn(3, 4)
        _, first, _ = core.step(x, torch.zeros(3, 24))
        _, second, _ = core.step(x, torch.randn(3, 24))
        torch.testing.assert_close(first, second)

    def test_ctrnn_timescale_is_fixed_across_batch_and_time(self):
        core = CTRNNCore(4)
        x = torch.randn(3, 4)
        h = torch.randn(3, 24)
        _, h2, tau1 = core.step(x, h, record_tau=True)
        _, _, tau2 = core.step(x * 10, h2, record_tau=True)
        torch.testing.assert_close(tau1, tau2)
        torch.testing.assert_close(tau1[0], tau1[1])

    def test_policy_sequence_records_only_real_timescales(self):
        obs = torch.randn(5, 3, 4)
        for name in ("ctrnn", "rnn", "mlp"):
            policy = make_policy((4,), {"cell_type": name, "frontend": "none"})
            means, values, hidden, taus = policy.forward_sequence(
                obs, policy.initial_state(3, "cpu"), record=True
            )
            self.assertEqual(means.shape, (5, 3, 1))
            self.assertEqual(values.shape, (5, 3))
            self.assertEqual(hidden.shape, (3, 24))
            self.assertEqual(taus is not None, name == "ctrnn")


if __name__ == "__main__":
    unittest.main()
