from .tau import perturbation_triggered_average, record_tau_traces, tau_summary
from .saliency import action_saliency, signed_saliency, collect_probe_data, linear_probe_r2
from .wiring import hidden_probe_sensitivity, neuron_state_sensitivity, plot_wiring
from .lqr_compare import effective_gains_along_rollout, gain_comparison

__all__ = [
    "record_tau_traces",
    "perturbation_triggered_average",
    "tau_summary",
    "action_saliency",
    "signed_saliency",
    "collect_probe_data",
    "linear_probe_r2",
    "neuron_state_sensitivity",
    "hidden_probe_sensitivity",
    "plot_wiring",
    "effective_gains_along_rollout",
    "gain_comparison",
]
