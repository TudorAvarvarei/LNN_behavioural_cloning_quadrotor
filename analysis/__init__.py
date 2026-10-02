"""Evaluation tools for fixed-target behavioural-cloning hover controllers.

The package deliberately builds on :mod:`utils.quadrotor_sim`; it does not
carry an independent dynamics implementation.  The public surface is kept
small so scripts and notebooks can share exactly the same rollout and metric
definitions.
"""

from .metrics import HoverCriteria, episode_metrics, hover_mask, settling_time
from .statistics import student_t_interval, wilson_interval

__all__ = [
    "HoverCriteria",
    "episode_metrics",
    "hover_mask",
    "settling_time",
    "student_t_interval",
    "wilson_interval",
]
