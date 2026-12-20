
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


# Robot geometry parameters (initial estimates from the PD baseline).
# These must be validated against the actual USD articulation.
WHEEL_RADIUS_M = 0.052
WHEEL_BASE_M = 0.320
TRACK_WIDTH_M = 0.242


def _usd_spawn(path: str):
    """Create a USD spawn configuration after validating the asset path."""

    if not path:
        return None

    if not Path(path).is_file():
        raise FileNotFoundError(
            f"USD asset not found: {path}. "
            "Set LEATHERBACK_ROBOT_USD / LEATHERBACK_TRACK_USD "
            "to the exported asset paths before launching Isaac Lab."
        )

    return sim_utils.UsdFileCfg(
        usd_path=path,
        activate_contact_sensors=False,
    )


# ---------------------------------------------------------------------
# Leatherback robot configuration
# ---------------------------------------------------------------------

LEATHERBACK_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Leatherback",

    spawn=_usd_spawn(ROBOT_USD_PATH),

    init_state=ArticulationCfg.InitialStateCfg(
        # Initial chassis position
        pos=(0.0, 0.0, 0.12),

        # Identity quaternion in Isaac Lab 3.0.0 (x, y, z, w)
        rot=(0.0, 0.0, 0.0, 1.0),

        # Initial suspension positions.
        # Values are inside the actual USD joint limits.
        joint_pos={
            "Shock__Rear_Right": -0.030,
            "Shock__Rear_Left": -0.030,
            "Shock__Front_Right": 0.030,
            "Shock__Front_Left": 0.030,
        },
    ),

    actuators={
        # Four drive wheels
        "wheel_drive": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            joint_effort_limit=120.0,
            joint_velocity_limit=45.0,
            stiffness=0.0,
            damping=1.0,
        ),

        # Front steering joints
        "steering": ImplicitActuatorCfg(
            joint_names_expr=STEERING_JOINTS,
            joint_effort_limit=80.0,
            joint_velocity_limit=8.0,
            stiffness=100.0,
            damping=10.0,
        ),
    },
)


# ---------------------------------------------------------------------
# Interactive scene configuration
# ---------------------------------------------------------------------

@configclass
class LeatherbackSceneCfg(InteractiveSceneCfg):
    """Single or replicated Leatherback scene."""

    # Ground plane
    ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # Robot articulation
    robot: ArticulationCfg = LEATHERBACK_CFG

    # Existing line track USD
    # This is intentionally optional.
    if TRACK_USD_PATH:
        track = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/LineTrack",
            spawn=_usd_spawn(TRACK_USD_PATH),
        )
