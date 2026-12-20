"""Policy observations derived from simulator ground truth, not sensors."""

from __future__ import annotations

import torch

from .track_geometry import get_track_data, project_poses_to_polyline


def _yaw_from_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Extract yaw from Isaac Lab quaternion convention [w, x, y, z]."""
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def compute_line_state(env):
    robot = env.scene["robot"]
    root_pos = robot.data.root_pos_w
    env_origins = getattr(env.scene, "env_origins", torch.zeros_like(root_pos))
    local_xy_world = root_pos[:, :2] - env_origins[:, :2]

    points, track_origin = get_track_data(env.device)
    local_xy = local_xy_world - track_origin[None, :]
    yaw = _yaw_from_wxyz(robot.data.root_quat_w)
    projection = project_poses_to_polyline(local_xy, yaw, points)

    quat_yaw = yaw
    forward_speed = (
        robot.data.root_lin_vel_w[:, 0] * torch.cos(quat_yaw)
        + robot.data.root_lin_vel_w[:, 1] * torch.sin(quat_yaw)
    )
    yaw_rate = robot.data.root_ang_vel_w[:, 2]
    return projection, forward_speed, yaw_rate


def line_following_observation(env) -> torch.Tensor:
    """Return [lateral error, sin heading error, cos heading error, speed, yaw rate]."""
    projection, forward_speed, yaw_rate = compute_line_state(env)
    lateral = torch.clamp(projection.signed_lateral_error, -2.0, 2.0)
    obs = torch.stack(
        (
            lateral,
            torch.sin(projection.heading_error),
            torch.cos(projection.heading_error),
            torch.clamp(forward_speed, -5.0, 5.0),
            torch.clamp(yaw_rate, -8.0, 8.0),
        ),
        dim=-1,
    )
    return obs
