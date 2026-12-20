"""Leatherback black-line following task."""

# The training script constructs the ManagerBasedRLEnv directly from the
# configuration class. This avoids a hidden Gym registration side effect and
# keeps the first integration path explicit.
