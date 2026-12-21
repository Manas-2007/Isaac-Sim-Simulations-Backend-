
"""Manager-based RL task configuration for Leatherback line following."""

from __future__ import annotations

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
from ..mdp.rewards import (
    finish_reward,
    forward_progress_reward,
    on_black_line_reward,
)
from ..mdp.terminations import off_track, reached_finish


# ============================================================
# OBSERVATIONS
# ============================================================

@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):

        line_state = ObsTerm(
            func=line_following_observation,
        )

        enable_corruption = False
        concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ============================================================
# ACTIONS
# ============================================================

@configclass
class ActionsCfg:

    steering = LeatherbackSteeringActionCfg()


# ============================================================
# REWARDS
# ============================================================

@configclass
class RewardsCfg:

    # Reward for staying within the black-line corridor.
    on_black_line = RewTerm(
        func=on_black_line_reward,
        weight=1.0,
        params={
            "line_half_width_m": 0.08,
        },
    )

    # Reward for forward movement along the track.
    forward_progress = RewTerm(
        func=forward_progress_reward,
        weight=1.0,
        params={
            "scale": 2.0,
        },
    )

    # Reward for successfully reaching the finish.
    finish = RewTerm(
        func=finish_reward,
        weight=1.0,
        params={
            "finish_tolerance_m": 0.25,
        },
    )


# ============================================================
# TERMINATIONS
# ============================================================

@configclass
class TerminationsCfg:

    # End episode when robot moves too far away from the line.
    off_track = DoneTerm(
        func=off_track,
        params={
            "max_distance_m": 0.80,
        },
    )

    # End episode after reaching the finish.
    finish = DoneTerm(
        func=reached_finish,
        params={
            "finish_tolerance_m": 0.25,
        },
    )

    # End episode when maximum simulation time is reached.
    time_out = DoneTerm(
        func=isaaclab_mdp.time_out,
        time_out=True,
    )


# ============================================================
# RESET EVENTS
# ============================================================

@configclass
class EventsCfg:

    reset_robot = EventTerm(
        func=reset_robot_on_track,
        mode="reset",
        params={
            "position_jitter_m": 0.03,

            # Start without random heading deviation.
            "yaw_jitter_rad": 0.0,

            "z_height_m": 0.12,
        },
    )


# ============================================================
# MAIN ENVIRONMENT CONFIGURATION
# ============================================================

@configclass
class LeatherbackLineFollowingEnvCfg(ManagerBasedRLEnvCfg):

    # Start with one environment for initial validation.
    scene: LeatherbackSceneCfg = LeatherbackSceneCfg(
        num_envs=1,
        env_spacing=8.0,
        replicate_physics=False,
    )

    observations: ObservationsCfg = ObservationsCfg()

    actions: ActionsCfg = ActionsCfg()

    rewards: RewardsCfg = RewardsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    events: EventsCfg = EventsCfg()

    # ========================================================
    # SIMULATION SETTINGS
    # ========================================================

    def __post_init__(self):

        # Four physics updates per agent action.
        self.decimation = 4

        # Maximum duration of one episode.
        self.episode_length_s = 90.0

        # Continuing task with explicit termination conditions.
        self.is_finite_horizon = False

        # Physics simulation frequency: 120 Hz.
        self.sim.dt = 1.0 / 120.0

        # Render after every agent action.
        self.sim.render_interval = self.decimation
