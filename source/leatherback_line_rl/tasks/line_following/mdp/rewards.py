"""Reward functions for black-line following."""

from __future__ import annotations

import torch

from .observations import compute_line_state


def on_black_line_reward(env, line_half_width_m: float = 0.08) -> torch.Tensor:
    """Return +1 on the black-line corridor and exactly 0 on white.

    The default corridor is wider than half the authored 0.04 m line because
    this uses the robot root reference point, not the IR sensor's exact height/
    lateral offset. Calibrate it after visualising projections.
    """
    projection, _, _ = compute_line_state(env)
    return (projection.distance <= line_half_width_m).to(dtype=torch.float32)


def forward_progress_reward(env, scale: float = 2.0, max_delta_m: float = 0.05) -> torch.Tensor:
    """Small progress shaping term; it is not a white-surface penalty."""
    projection, _, _ = compute_line_state(env)
    previous = getattr(env, "_leatherback_previous_progress", None)
    if previous is None or previous.shape[0] != env.num_envs:
        previous = projection.progress_m.detach().clone()
        env._leatherback_previous_progress = previous
        return torch.zeros(env.num_envs, device=env.device)
    delta = projection.progress_m - previous
    env._leatherback_previous_progress = projection.progress_m.detach().clone()
    # Backward movement receives no progress bonus; white remains zero for
    # the line-presence term and does not receive a dedicated negative reward.
    return torch.clamp(delta, min=0.0, max=max_delta_m) * scale


def finish_reward(env, finish_tolerance_m: float = 0.25) -> torch.Tensor:
    projection, _, _ = compute_line_state(env)
    done = projection.progress_m >= (projection.total_length_m - finish_tolerance_m)
    return done.to(dtype=torch.float32) * 100.0
