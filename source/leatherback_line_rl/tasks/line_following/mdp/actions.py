
"""Fixed-speed Ackermann steering action term controlled by DQN discrete bins."""

from __future__ import annotations

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .config_values import (
    MAX_STEERING_RAD,
    TRACK_WIDTH_M,
    WHEEL_BASE_M,
    WHEEL_JOINTS,
    WHEEL_RADIUS_M,
    STEERING_JOINTS,
    FORWARD_SPEED_MPS,
)


class LeatherbackSteeringAction(ActionTerm):
    """One continuous steering command; speed stays fixed for the first DQN task."""

    cfg: LeatherbackSteeringActionCfg

    def __init__(self, cfg: LeatherbackSteeringActionCfg, env):
        super().__init__(cfg, env)

        self._asset = env.scene[cfg.asset_name]

        self._wheel_ids, self._wheel_names = self._asset.find_joints(
            cfg.wheel_joint_names,
            preserve_order=True,
        )

        self._steer_ids, self._steer_names = self._asset.find_joints(
            cfg.steering_joint_names,
            preserve_order=True,
        )

        if len(self._wheel_ids) != 4 or len(self._steer_ids) != 2:
            raise RuntimeError(
                "Leatherback action term expected 4 wheel DOFs and "
                "2 steering DOFs. "
                f"Found wheels={self._wheel_names}, "
                f"steering={self._steer_names}."
            )

        self._raw_actions = torch.zeros(
            (self.num_envs, 1),
            device=self.device,
        )

        self._processed_actions = torch.zeros_like(self._raw_actions)

        self._wheel_targets = torch.full(
            (self.num_envs, 4),
            cfg.forward_speed_mps / cfg.wheel_radius_m,
            device=self.device,
        )

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions

        normalized = torch.clamp(
            actions[:, 0],
            -1.0,
            1.0,
        )

        self._processed_actions[:, 0] = (
            normalized * self.cfg.max_steering_rad
        )

    def apply_actions(self):
        delta = self._processed_actions[:, 0]

        tan_delta = torch.tan(delta)
        half_track = 0.5 * self.cfg.track_width_m

        left_den = self.cfg.wheel_base_m - half_track * tan_delta
        right_den = self.cfg.wheel_base_m + half_track * tan_delta

        left_angle = torch.atan2(
            self.cfg.wheel_base_m * tan_delta,
            left_den,
        )

        right_angle = torch.atan2(
            self.cfg.wheel_base_m * tan_delta,
            right_den,
        )

        steering_targets = torch.stack(
            (left_angle, right_angle),
            dim=-1,
        )

        self._asset.set_joint_velocity_target(
            self._wheel_targets,
            joint_ids=self._wheel_ids,
        )

        self._asset.set_joint_position_target(
            steering_targets,
            joint_ids=self._steer_ids,
        )


# Configuration is defined AFTER the action class.
# This ensures class_type is correctly stored as its default value.

@configclass
class LeatherbackSteeringActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = LeatherbackSteeringAction

    asset_name: str = "robot"

    max_steering_rad: float = MAX_STEERING_RAD
    forward_speed_mps: float = FORWARD_SPEED_MPS

    wheel_radius_m: float = WHEEL_RADIUS_M
    wheel_base_m: float = WHEEL_BASE_M
    track_width_m: float = TRACK_WIDTH_M

    wheel_joint_names: list[str] = WHEEL_JOINTS
    steering_joint_names: list[str] = STEERING_JOINTS
