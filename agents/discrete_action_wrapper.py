
"""Map SB3 DQN's Discrete actions to the task's one-dimensional Box action."""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from stable_baselines3.common.vec_env import VecEnvWrapper


class DiscreteSteeringVecWrapper(VecEnvWrapper):
    """Convert DQN action IDs 0..4 into normalized steering values -1..1."""

    def __init__(
        self,
        venv,
        steering_bins=(-1.0, -0.5, 0.0, 0.5, 1.0),
    ):
        self.steering_bins = np.asarray(
            steering_bins,
            dtype=np.float32,
        )

        if self.steering_bins.ndim != 1 or len(self.steering_bins) < 2:
            raise ValueError(
                "steering_bins must be a one-dimensional array "
                "with at least two values."
            )

        if not np.all(np.isfinite(self.steering_bins)):
            raise ValueError("steering_bins must contain finite values.")

        if np.any(np.abs(self.steering_bins) > 1.0):
            raise ValueError("Steering bins must be within [-1, 1].")

        action_space = gym.spaces.Discrete(len(self.steering_bins))

        super().__init__(
            venv,
            observation_space=venv.observation_space,
            action_space=action_space,
        )

    def reset(self):
        """Delegate environment reset to the underlying SB3 vector environment."""
        return self.venv.reset()

    def step_async(self, actions):
        """Convert discrete DQN actions into continuous steering commands."""

        action_ids = np.asarray(
            actions,
            dtype=np.int64,
        ).reshape(self.num_envs)

        if np.any(action_ids < 0) or np.any(
            action_ids >= len(self.steering_bins)
        ):
            raise ValueError(
                "DQN emitted an action outside the configured "
                "discrete action space."
            )

        continuous_actions = self.steering_bins[
            action_ids
        ].reshape(self.num_envs, 1)

        self.venv.step_async(continuous_actions)

    def step_wait(self):
        """Return the result of the underlying environment step."""
        return self.venv.step_wait()
