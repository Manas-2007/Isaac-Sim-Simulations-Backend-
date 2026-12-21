
"""Episode reset events for Leatherback line-following task."""

from __future__ import annotations

import torch

from .config_values import STEERING_JOINTS
from .track_geometry import get_track_data


def _normalize_env_ids(
    env_ids,
    num_envs: int,
    device: str,
) -> torch.Tensor:
    """Convert Isaac Lab environment selectors into integer indices."""

    if env_ids is None:
        return torch.arange(
            num_envs,
            device=device,
            dtype=torch.long,
        )

    if isinstance(env_ids, slice):
        all_ids = torch.arange(
            num_envs,
            device=device,
            dtype=torch.long,
        )
        return all_ids[env_ids]

    if isinstance(env_ids, int):
        return torch.tensor(
            [env_ids],
            device=device,
            dtype=torch.long,
        )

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

    t = torch.rand(
        (count, 1),
        device=device,
    )

    start = points[segment]
    vector = points[segment + 1] - start

    xy = start + t * vector

    # Align the robot heading with the track tangent.
    yaw = torch.atan2(
        vector[:, 1],
        vector[:, 0],
    )

    return xy, yaw


def reset_robot_on_track(
    env,
    env_ids: torch.Tensor | slice | None,
    position_jitter_m: float = 0.03,
    yaw_jitter_rad: float = 0.15,
    z_height_m: float = 0.12,
):
    """Reset Leatherback pose, velocity and steering state."""

    # --------------------------------------------------
    # 1. Normalize environment IDs
    # --------------------------------------------------

    env_ids = _normalize_env_ids(
        env_ids,
        env.num_envs,
        env.device,
    )

    if env_ids.numel() == 0:
        return

    # --------------------------------------------------
    # 2. Sample a point and heading from track centreline
    # --------------------------------------------------

    points, track_origin = get_track_data(env.device)

    xy, yaw = _sample_track_pose(
        points,
        len(env_ids),
        env.device,
    )

    xy = xy + track_origin[None, :]

    # --------------------------------------------------
    # 3. Add lateral position jitter
    # --------------------------------------------------

    normal = torch.stack(
        (-torch.sin(yaw), torch.cos(yaw)),
        dim=-1,
    )

    lateral_jitter = (
        torch.rand(
            (len(env_ids), 1),
            device=env.device,
        ) * 2.0 - 1.0
    ) * position_jitter_m

    xy = xy + normal * lateral_jitter

    # --------------------------------------------------
    # 4. Add heading jitter
    # --------------------------------------------------

    yaw = yaw + (
        torch.rand_like(yaw) * 2.0 - 1.0
    ) * yaw_jitter_rad

    # --------------------------------------------------
    # 5. Get robot articulation
    # --------------------------------------------------

    robot = env.scene["robot"]

    # Find steering joint indices in the articulation.
    steering_joint_ids, steering_joint_names = robot.find_joints(
        STEERING_JOINTS,
        preserve_order=True,
    )

    if len(steering_joint_ids) != 2:
        raise RuntimeError(
            "Expected exactly two steering joints. "
            f"Found: {steering_joint_names}"
        )

    steering_joint_ids = torch.as_tensor(
        steering_joint_ids,
        device=env.device,
        dtype=torch.long,
    )

    # --------------------------------------------------
    # 6. Construct root pose (XYZ position + XYZW quaternion)
    # --------------------------------------------------

    origins = env.scene.env_origins[env_ids]

    root_pose = torch.zeros(
        (len(env_ids), 7),
        device=env.device,
        dtype=torch.float32,
    )

    root_pose[:, :2] = xy + origins[:, :2]
    root_pose[:, 2] = z_height_m + origins[:, 2]

    # Isaac Lab 3.0 quaternion convention: XYZW
    root_pose[:, 3] = 0.0
    root_pose[:, 4] = 0.0
    root_pose[:, 5] = torch.sin(yaw / 2.0)
    root_pose[:, 6] = torch.cos(yaw / 2.0)

    # --------------------------------------------------
    # 7. Reset root position and linear/angular velocity
    # --------------------------------------------------

    robot.write_root_pose_to_sim_index(
        root_pose=root_pose,
        env_ids=env_ids,
    )

    root_velocity = torch.zeros(
        (len(env_ids), 6),
        device=env.device,
        dtype=torch.float32,
    )

    robot.write_root_velocity_to_sim_index(
        root_velocity=root_velocity,
        env_ids=env_ids,
    )

    # --------------------------------------------------
    # 8. Restore all joints to their USD default states
    # --------------------------------------------------

    default_joint_pos = (
        robot.data.default_joint_pos.torch[env_ids].clone()
    )

    default_joint_vel = (
        robot.data.default_joint_vel.torch[env_ids].clone()
    )

    # This resets steering, wheels and suspension joint states.
    robot.write_joint_position_to_sim_index(
        position=default_joint_pos,
        env_ids=env_ids,
    )

    robot.write_joint_velocity_to_sim_index(
        velocity=default_joint_vel,
        env_ids=env_ids,
    )

    # --------------------------------------------------
    # 9. Clear articulation internal buffers
    # --------------------------------------------------

    robot.reset(env_ids=env_ids)

    # --------------------------------------------------
    # 10. Explicitly restore steering position targets
    # --------------------------------------------------

    steering_targets = default_joint_pos[:, steering_joint_ids].clone()

    robot.actuators.target_command.set_position_index(
        value=steering_targets,
        joint_ids=steering_joint_ids,
        env_ids=env_ids,
    )

    # --------------------------------------------------
    # 11. Reset previous progress tracking
    # --------------------------------------------------

    if hasattr(env, "_leatherback_previous_progress"):
        env._leatherback_previous_progress[env_ids] = 0.0

    # --------------------------------------------------
    # 12. Debug information
    # --------------------------------------------------

    print(
        f"[RESET] Environments: {env_ids.tolist()} | "
        f"Steering targets: {steering_targets.detach().cpu().tolist()}",
        flush=True,
    )
