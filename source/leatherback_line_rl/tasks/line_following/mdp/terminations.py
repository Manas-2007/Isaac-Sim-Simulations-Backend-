"""Episode termination conditions."""

from __future__ import annotations

import torch

from .observations import compute_line_state


def off_track(env, max_distance_m: float = 0.80) -> torch.Tensor:
    """Terminate when the robot moves too far from the line; white is not a per-step penalty."""
    projection, _, _ = compute_line_state(env)
    return projection.distance > max_distance_m


def reached_finish(env, finish_tolerance_m: float = 0.25) -> torch.Tensor:
    projection, _, _ = compute_line_state(env)
    return projection.progress_m >= (projection.total_length_m - finish_tolerance_m)
