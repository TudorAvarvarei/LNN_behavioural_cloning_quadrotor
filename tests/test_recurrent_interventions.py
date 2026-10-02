from __future__ import annotations

import unittest

import numpy as np
import torch
from ncps.torch.cfc_cell import CfCCell

from analysis.interventions import freeze_liquid_dynamics, paired_hidden_drift


class _CellHolder(torch.nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.rnn_cell = cell


class LiquidFreezeTests(unittest.TestCase):
    def test_cfc_frozen_gate_matches_explicit_interpolation(self):
        torch.manual_seed(4)
        cell = CfCCell(3, 2, mode="default", backbone_layers=0)
        model = _CellHolder(cell)
        inputs = torch.tensor([[0.2, -0.3, 0.4]])
        hidden = torch.tensor([[0.1, -0.2]])
        gate = np.asarray([0.25, 0.75], dtype=np.float32)
        combined = torch.cat([inputs, hidden], dim=1)
        ff1 = torch.tanh(cell.ff1(combined))
        ff2 = torch.tanh(cell.ff2(combined))
        expected = ff1 * (1.0 - torch.as_tensor(gate)) + torch.as_tensor(gate) * ff2

        with freeze_liquid_dynamics(model, gate):
            actual, next_hidden = cell(inputs, hidden, torch.ones((1, 2)))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(next_hidden, expected)

    def test_freeze_context_restores_dynamic_forward(self):
        cell = CfCCell(2, 2, mode="default", backbone_layers=0)
        model = _CellHolder(cell)
        inputs = torch.ones((1, 2))
        hidden = torch.zeros((1, 2))
        before = cell(inputs, hidden, torch.ones((1, 2)))[0]
        with freeze_liquid_dynamics(model, np.asarray([0.0, 0.0], dtype=np.float32)):
            frozen = cell(inputs, hidden, torch.ones((1, 2)))[0]
        after = cell(inputs, hidden, torch.ones((1, 2)))[0]
        self.assertFalse(torch.allclose(before, frozen))
        torch.testing.assert_close(after, before)


class PairedDriftTests(unittest.TestCase):
    def test_alignment_uses_only_shared_episode_steps(self):
        nominal = {
            "episode_id": np.asarray([0, 0, 0, 1, 1]),
            "step": np.asarray([0, 1, 2, 0, 1]),
            "time": np.asarray([0.0, 0.1, 0.2, 0.0, 0.1]),
            "hidden": np.zeros((5, 2)),
        }
        perturbed = {
            "episode_id": np.asarray([0, 0, 1, 1]),
            "step": np.asarray([0, 1, 0, 1]),
            "time": np.asarray([0.0, 0.1, 0.0, 0.1]),
            "hidden": np.asarray([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0], [0.0, 0.0]]),
        }
        result = paired_hidden_drift(nominal, perturbed)
        np.testing.assert_array_equal(result["step"], [0, 1, 0, 1])
        np.testing.assert_allclose(result["hidden_drift"], [5.0, 2.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
