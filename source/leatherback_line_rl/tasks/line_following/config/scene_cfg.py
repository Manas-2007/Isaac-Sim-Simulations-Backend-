"""Scene configuration for the Leatherback and the existing line track.

Set LEATHERBACK_ROBOT_USD and LEATHERBACK_TRACK_USD before importing this
module. The robot USD must contain the Leatherback articulation only.
"""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

ROBOT_USD_PATH = os.environ.get("LEATHERBACK_ROBOT_USD", "").strip()
TRACK_USD_PATH = os.environ.get("LEATHERBACK_TRACK_USD", "").strip()

WHEEL_JOINTS = [
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
]
STEERING_JOINTS = [
    "Knuckle__Upright__Front_Left",
    "Knuckle__Upright__Front_Right",
]

# These values are copied from the current PD baseline as initial estimates.
# They must be validated against the actual USD articulation before training.
WHEEL_RADIUS_M = 0.052
WHEEL_BASE_M = 0.320
TRACK_WIDTH_M = 0.242


def _usd_spawn(path: str):
    if not path:
        return None
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"USD asset not found: {path}. Set LEATHERBACK_ROBOT_USD / LEATHERBACK_TRACK_USD "
            "to the exported asset paths before launching Isaac Lab."
        )
    return sim_utils.UsdFileCfg(usd_path=path, activate_contact_sensors=False)


LEATHERBACK_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Leatherback",
    spawn=_usd_spawn(ROBOT_USD_PATH),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.12),
        rot=(1.0, 0.0, 0.0, 0.0),
    ),
    actuators={
        "wheel_drive": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            effort_limit_sim=120.0,
            velocity_limit_sim=45.0,
            stiffness=0.0,
            damping=1.0,
        ),
        "steering": ImplicitActuatorCfg(
            joint_names_expr=STEERING_JOINTS,
            effort_limit_sim=80.0,
            velocity_limit_sim=8.0,
            stiffness=100.0,
            damping=10.0,
        ),
    },
)


@configclass
class LeatherbackSceneCfg(InteractiveSceneCfg):
    """Single or replicated Leatherback scene."""

    ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    robot: ArticulationCfg = LEATHERBACK_CFG

    # Optional track USD. If no path is supplied this is intentionally omitted;
    # the task must still have the corresponding centreline JSON for rewards.
    if TRACK_USD_PATH:
        track = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/LineTrack",
            spawn=_usd_spawn(TRACK_USD_PATH),
        )
