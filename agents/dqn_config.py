"""Initial Stable-Baselines3 DQN hyperparameters."""

DQN_CONFIG = {
    "policy": "MlpPolicy",
    "learning_rate": 1.0e-4,
    "buffer_size": 200_000,
    "learning_starts": 5_000,
    "batch_size": 256,
    "tau": 1.0,
    "gamma": 0.99,
    "train_freq": 4,
    "gradient_steps": 1,
    "target_update_interval": 2_000,
    "exploration_fraction": 0.25,
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.05,
    "verbose": 1,
    "tensorboard_log": "logs/dqn/tensorboard",
}

# Discrete actions are mapped to these normalized steering commands.
STEERING_BINS = [-1.0, -0.5, 0.0, 0.5, 1.0]
