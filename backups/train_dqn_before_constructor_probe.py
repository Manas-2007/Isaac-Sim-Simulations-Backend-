"""Train DQN on the Leatherback line-following ManagerBasedRLEnv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN for Leatherback line following")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--total_timesteps", type=int, default=500_000)
    parser.add_argument("--run_name", type=str, default="leatherback_line_dqn")
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.num_envs < 1:
        parser.error("--num_envs must be >= 1")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    print("[DEBUG 1] Isaac Lab launched", flush=True)

    try:
        import gymnasium as gym
        from stable_baselines3 import DQN
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper

        from agents.dqn_config import DQN_CONFIG, STEERING_BINS
        from agents.discrete_action_wrapper import DiscreteSteeringVecWrapper
        from leatherback_line_rl.tasks.line_following.config.env_cfg import LeatherbackLineFollowingEnvCfg
        from leatherback_line_rl.tasks.line_following.config.scene_cfg import ROBOT_USD_PATH, TRACK_USD_PATH
        from leatherback_line_rl.tasks.line_following.mdp.track_geometry import load_centerline

        if not ROBOT_USD_PATH or not TRACK_USD_PATH:
            raise RuntimeError("Set LEATHERBACK_ROBOT_USD and LEATHERBACK_TRACK_USD before launching training.")
        load_centerline()

        env_cfg = LeatherbackLineFollowingEnvCfg()
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.scene.replicate_physics = args.num_envs > 1
        env_cfg.sim.device = args.device

        env = ManagerBasedRLEnv(cfg=env_cfg)
        print("[DEBUG 2] Environment created", flush=True)
        sb3_env = Sb3VecEnvWrapper(env)
        print("[DEBUG 3] SB3 wrapper created", flush=True)
        sb3_env = DiscreteSteeringVecWrapper(sb3_env, steering_bins=STEERING_BINS)

        config = dict(DQN_CONFIG)
        config.pop("policy", None)
        config["seed"] = args.seed
        config["device"] = args.device
        config["tensorboard_log"] = str(Path("logs") / "dqn" / "tensorboard")

        model = DQN("MlpPolicy", sb3_env, **config)
        print("[DEBUG 4] DQN model initialized", flush=True)
        save_dir = Path("logs") / "dqn" / args.run_name
        save_dir.mkdir(parents=True, exist_ok=True)
        model.learn(total_timesteps=args.total_timesteps, tb_log_name=args.run_name)
        print("[DEBUG 5] DQN learning started", flush=True)
        print("[DEBUG 6] DQN learning finished", flush=True)
        model.save(str(save_dir / "final_model"))
        print("[DEBUG 7] Checkpoint saved", flush=True)
        print(f"[DQN] Training finished. Model saved to {save_dir / 'final_model.zip'}")

        sb3_env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
