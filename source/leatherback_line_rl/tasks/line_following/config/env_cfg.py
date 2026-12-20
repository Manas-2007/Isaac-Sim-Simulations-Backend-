"""Manager-based RL task configuration."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.utils import configclass
from isaaclab.envs import mdp as isaaclab_mdp

from .scene_cfg import LeatherbackSceneCfg
from ..mdp.actions import LeatherbackSteeringActionCfg
from ..mdp.events import reset_robot_on_track
from ..mdp.observations import line_following_observation
from ..mdp.rewards import finish_reward, forward_progress_reward, on_black_line_reward
from ..mdp.terminations import off_track, reached_finish


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        line_state = ObsTerm(func=line_following_observation)
        enable_corruption = False
        concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ActionsCfg:
    steering = LeatherbackSteeringActionCfg()


@configclass
class RewardsCfg:
    on_black_line = RewTerm(func=on_black_line_reward, weight=1.0, params={"line_half_width_m": 0.08})
    forward_progress = RewTerm(func=forward_progress_reward, weight=1.0, params={"scale": 2.0})
    finish = RewTerm(func=finish_reward, weight=1.0, params={"finish_tolerance_m": 0.25})


@configclass
class TerminationsCfg:
    off_track = DoneTerm(func=off_track, params={"max_distance_m": 0.80})
    finish = DoneTerm(func=reached_finish, params={"finish_tolerance_m": 0.25})
    time_out = DoneTerm(func=isaaclab_mdp.time_out, time_out=True)


@configclass
class EventsCfg:
    reset_robot = EventTerm(
        func=reset_robot_on_track,
        mode="reset",
        params={"position_jitter_m": 0.03, "yaw_jitter_rad": 0.15, "z_height_m": 0.12},
    )


@configclass
class LeatherbackLineFollowingEnvCfg(ManagerBasedRLEnvCfg):
    scene: LeatherbackSceneCfg = LeatherbackSceneCfg(num_envs=1, env_spacing=8.0, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 90.0
        self.is_finite_horizon = False
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
