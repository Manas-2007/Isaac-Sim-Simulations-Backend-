"""Episode reset events."""

from __future__ import annotations

import torch

from .track_geometry import get_track_data


def _sample_track_pose(points: torch.Tensor, count: int, device: str):
    segment = torch.randint(0, points.shape[0] - 1, (count,), device=device)
    t = torch.rand((count, 1), device=device)
    start = points[segment]
    vector = points[segment + 1] - start
    xy = start + t * vector
    yaw = torch.atan2(vector[:, 1], vector[:, 0])
    return xy, yaw


def reset_robot_on_track(
    env,
    env_ids: torch.Tensor,
    position_jitter_m: float = 0.03,
    yaw_jitter_rad: float = 0.15,
    z_height_m: float = 0.12,
):
    """Randomise reset pose along the existing track centreline.

    Starts on/near the line for the first learning curriculum. Broader random
    drops should be introduced only after this baseline learns reliably.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    points, track_origin = get_track_data(env.device)
    xy, yaw = _sample_track_pose(points, len(env_ids), env.device)
    xy = xy + track_origin[None, :]
    normal = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)
    lateral_jitter = (torch.rand((len(env_ids), 1), device=env.device) * 2.0 - 1.0) * position_jitter_m
    xy = xy + normal * lateral_jitter
    yaw = yaw + (torch.rand_like(yaw) * 2.0 - 1.0) * yaw_jitter_rad

    robot = env.scene["robot"]
    origins = env.scene.env_origins[env_ids]
    root_pose = torch.zeros((len(env_ids), 7), device=env.device)
    root_pose[:, :2] = xy + origins[:, :2]
    root_pose[:, 2] = z_height_m + origins[:, 2]
    root_pose[:, 3] = torch.cos(yaw / 2.0)
    root_pose[:, 6] = torch.sin(yaw / 2.0)
    robot.write_root_pose_to_sim(root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)

    if hasattr(env, "_leatherback_previous_progress"):
        env._leatherback_previous_progress[env_ids] = 0.0
