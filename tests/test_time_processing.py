"""Check shared time processing against independent, original NCPS calls."""

import numpy as np
import pytest
import torch
from ncps.torch import CfC, LTC
from ncps.wirings import NCP, FullyConnected

from utils.lightning import Lightning_Model
from utils.model_builder import build_controller_network
from utils.networks_LNN import CFC, LTC as ProjectLTC
from utils.time_processing import call_with_timespans, prepare_timespans, split_time_channel


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


def ncps_model(kind):
    if kind == "ncp":
        return CfC(5, NCP(8, 6, 4, 4, 3, 3, 4))
    if kind.startswith("ltc"):
        return LTC(5, FullyConnected(16, 4), mixed_memory=kind.endswith("mixed"))
    return CfC(
        5, 64, proj_size=4, backbone_units=16,
        mode=kind if kind in ("pure", "no_gate") else "default",
        mixed_memory=kind.endswith("mixed"),
    )


def assert_state_close(actual, expected):
    if isinstance(actual, tuple):
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right)
    else:
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kind", ["default", "pure", "no_gate", "cfc_mixed", "ncp", "ltc", "ltc_mixed"])
@pytest.mark.parametrize("batch_size", [1, 8, 64])
def test_original_ncps_batch_matches_independent_trajectories(kind, batch_size):
    assert CFC is CfC
    assert ProjectLTC is LTC
    model = ncps_model(kind).eval()
    x = torch.randn(batch_size, 3, 5, requires_grad=True)
    # Different times across BOTH samples and steps expose silent axis mixing,
    # including when the batch size happens to equal the CfC hidden width.
    dt = (torch.rand(batch_size, 3) * 0.08 + 0.01).requires_grad_()
    actual, actual_state = call_with_timespans(model, x, timespans=dt)
    separate = [model(sample, timespans=time) for sample, time in zip(x, dt)]
    expected = torch.stack([result[0] for result in separate])
    if isinstance(actual_state, tuple):
        expected_state = tuple(torch.stack([result[1][i] for result in separate]) for i in (0, 1))
    else:
        expected_state = torch.stack([result[1] for result in separate])
    torch.testing.assert_close(actual, expected)
    assert_state_close(actual_state, expected_state)

    if batch_size == 8:
        variables = (x, dt, *(p for p in model.parameters() if p.requires_grad))
        actual_grads = torch.autograd.grad(actual.square().mean(), variables, retain_graph=True)
        expected_grads = torch.autograd.grad(expected.square().mean(), variables)
        for left, right in zip(actual_grads, expected_grads):
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-4)

    # The state-carrying path used by testing/simulation must match a full call.
    first, state = call_with_timespans(model, x[:, :1], timespans=dt[:, :1])
    rest, final_state = call_with_timespans(model, x[:, 1:], hx=state, timespans=dt[:, 1:])
    torch.testing.assert_close(torch.cat((first, rest), dim=1), actual)
    assert_state_close(final_state, actual_state)


def test_time_extraction_and_legacy_layouts():
    window = torch.randn(8, 4, 3, 6)
    features, dt = split_time_channel(window, True)
    torch.testing.assert_close(features, window[..., :-1])
    torch.testing.assert_close(dt, window[:, :, -1, -1])
    assert dt.shape == (8, 4)
    for legacy in (dt, dt[..., None], window[..., -1:]):
        torch.testing.assert_close(prepare_timespans(features, legacy), dt)
    for x in (torch.randn(8, 6), torch.randn(8, 4, 6)):
        features, dt = split_time_channel(x, True)
        torch.testing.assert_close(features, x[..., :-1])
        torch.testing.assert_close(dt, x[..., -1])
    assert split_time_channel(window, False) == (window, None)
    with pytest.raises(ValueError, match="one timespan"):
        prepare_timespans(window, torch.ones(8, 4, 64))


@pytest.mark.parametrize("kind", ["cfc", "ltc", "ncp", "simplernn", "ctrnn", "gru", "lstm", "mlp"])
@pytest.mark.parametrize("frontend", ["none", "conv", "mlp"])
def test_shared_lightning_processing_across_architectures(kind, frontend, monkeypatch):
    if kind == "mlp" and frontend != "none":
        pytest.skip("The builder does not support frontends for the MLP baseline.")
    config = {
        "training": {"lr": 0.001},
        "dataset": {"input_labels": ["dx", "dy", "dz", "vx", "vy", "dt"], "bebop_model": "bebop1"},
        "model": {"type": kind, "no_neurons_layer": 64, "activation": "relu"},
        "conv_block": {"value": frontend == "conv", "output_dim": 16},
        "mlp_block": {"value": frontend == "mlp", "no_layers": [16]},
        "sequencing": {"value": frontend == "conv", "seq_len": 3},
    }
    # Inputs below are already prepared; isolate these checks from dataset I/O.
    monkeypatch.setattr(
        "utils.lightning.get_norm_vectors",
        lambda *args, **kwargs: (np.zeros((1, 6, 1)), np.ones((1, 6, 1))),
    )
    network = build_controller_network(config, 5, 4)
    model = Lightning_Model(network, config).eval()
    x = torch.randn((8, 4, 3, 6) if frontend == "conv" else (8, 4, 6))
    x[..., -1] = torch.rand_like(x[..., -1]) * 0.08 + 0.01
    features, times = model._split_time_channel(x)
    expected_times = x[:, :, -1, -1] if x.ndim == 4 else x[..., -1]
    # Elapsed time is a shared physical quantity. In particular, CT-RNN must
    # not rescale a value that the dataset loader has already converted to the
    # interval between consecutive recurrent samples.
    torch.testing.assert_close(times, expected_times)
    packed, _ = model(x)
    explicit, _ = model(features, timespans=times[..., None])
    train_output = model._forward_open_loop(features, timespans=times)
    assert packed.shape == (8, 4, 4)
    torch.testing.assert_close(packed, explicit)
    torch.testing.assert_close(packed, train_output)
    train_output.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if kind in ("cfc", "ltc", "ncp"):
        stepwise = model._forward_open_loop(features, timespans=times, stepwise=True)
        torch.testing.assert_close(packed, stepwise)
    if kind == "mlp":
        flat, _ = model(x.flatten(0, 1))
        torch.testing.assert_close(flat, packed.flatten(0, 1))
    model.with_time = False
    without_time, _ = model(features)
    original_default, _ = network(features)
    torch.testing.assert_close(without_time, original_default)
