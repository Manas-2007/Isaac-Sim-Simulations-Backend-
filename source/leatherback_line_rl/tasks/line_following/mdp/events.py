
"""Episode reset events for Leatherback line-following task."""

from __future__ import annotations

import torch

from .track_geometry import get_track_data


def _normalize_env_ids(env_ids, num_envs: int, device: str) -> torch.Tensor:
    """Convert Isaac Lab environment selectors into integer indices."""

    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)

    if isinstance(env_ids, slice):
        all_ids = torch.arange(num_envs, device=device, dtype=torch.long)
        return all_ids[env_ids]

    if isinstance(env_ids, int):
        return torch.tensor([env_ids], device=device, dtype=torch.long)

    return torch.as_tensor(
        env_ids,
        device=device,
        dtype=torch.long,
    ).reshape(-1)


def _sample_track_pose(
    points: torch.Tensor,
    count: int,
    device: str,
):
    """Sample positions and tangent headings along the track."""

    segment = torch.randint(
        0,
        points.shape[0] - 1,
        (count,),
        device=device,
    )

    t = torch.rand((count, 1), device=device)

    start = points[segment]
    vector = points[segment + 1] - start

    xy = start + t * vector
    yaw = torch.atan2(vector[:, 1], vector[:, 0])

    return xy, yaw


def reset_robot_on_track(
    env,
    env_ids: torch.Tensor | slice | None,
    position_jitter_m: float = 0.03,
    yaw_jitter_rad: float = 0.15,
    z_height_m: float = 0.12,
):
    """Reset the Leatherback at a random position on the track centreline."""

    # 1. Normalize environment IDs
    env_ids = _normalize_env_ids(
        env_ids,
        env.num_envs,
        env.device,
    )

    if env_ids.numel() == 0:
        return

    # 2. Sample centreline position and heading
    points, track_origin = get_track_data(env.device)

    xy, yaw = _sample_track_pose(
        points,
        len(env_ids),
        env.device,
    )

    xy = xy + track_origin[None, :]

    # 3. Add lateral position jitter
    normal = torch.stack(
        (-torch.sin(yaw), torch.cos(yaw)),
        dim=-1,
    )

    lateral_jitter = (
        torch.rand((len(env_ids), 1), device=env.device) * 2.0 - 1.0
    ) * position_jitter_m

    xy = xy + normal * lateral_jitter

    # 4. Add heading jitter
    yaw = yaw + (
        torch.rand_like(yaw) * 2.0 - 1.0
    ) * yaw_jitter_rad

    # 5. Construct root pose
    robot = env.scene["robot"]
    origins = env.scene.env_origins[env_ids]

    root_pose = torch.zeros(
        (len(env_ids), 7),
        device=env.device,
    )

    root_pose[:, :2] = xy + origins[:, :2]
    root_pose[:, 2] = z_height_m + origins[:, 2]

    # Isaac Lab 3.0 quaternion order: XYZW
    # qx = 0, qy = 0, qz = sin(yaw/2), qw = cos(yaw/2)
    root_pose[:, 3] = 0.0
    root_pose[:, 4] = 0.0
    root_pose[:, 5] = torch.sin(yaw / 2.0)
    root_pose[:, 6] = torch.cos(yaw / 2.0)

    # 6. Apply root pose using Isaac Lab 3.0 API
    robot.write_root_pose_to_sim_index(
        root_pose=root_pose,
        env_ids=env_ids,
    )

    # 7. Reset root velocity
    root_velocity = torch.zeros(
        (len(env_ids), 6),
        device=env.device,
    )

    robot.write_root_velocity_to_sim_index(
        root_velocity=root_velocity,
        env_ids=env_ids,
    )

    # 8. Reset progress tracking
    if hasattr(env, "_leatherback_previous_progress"):
        env._leatherback_previous_progress[env_ids] = 0.0

