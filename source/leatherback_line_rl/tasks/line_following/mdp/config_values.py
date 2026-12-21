"""Shared initial dimensions and actuator values from the existing baseline."""

# Initial estimates copied from leatherback_autonomous_line_follower.py.
# Validate all values and wheel direction signs against the USD before training.
WHEEL_RADIUS_M = 0.052
WHEEL_BASE_M = 0.320
TRACK_WIDTH_M = 0.242
MAX_STEERING_RAD = 0.50
FORWARD_SPEED_MPS = 0.40  # conservative initial speed; tune after low-speed actuation test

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
