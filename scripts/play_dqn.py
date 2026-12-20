"""Evaluate a trained DQN policy in the Leatherback line-following scene."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a trained Leatherback DQN model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--stochastic", action="store_true", help="Allow exploratory actions during play")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        from stable_baselines3 import DQN
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper

        from agents.dqn_config import STEERING_BINS
        from agents.discrete_action_wrapper import DiscreteSteeringVecWrapper
        from leatherback_line_rl.tasks.line_following.config.env_cfg import LeatherbackLineFollowingEnvCfg
        from leatherback_line_rl.tasks.line_following.config.scene_cfg import ROBOT_USD_PATH, TRACK_USD_PATH
        from leatherback_line_rl.tasks.line_following.mdp.track_geometry import load_centerline

        if not ROBOT_USD_PATH or not TRACK_USD_PATH:
            raise RuntimeError("Set LEATHERBACK_ROBOT_USD and LEATHERBACK_TRACK_USD before launching play.")
        load_centerline()

        env_cfg = LeatherbackLineFollowingEnvCfg()
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.scene.replicate_physics = args.num_envs > 1
        env_cfg.sim.device = args.device
        env = ManagerBasedRLEnv(cfg=env_cfg)
        sb3_env = DiscreteSteeringVecWrapper(Sb3VecEnvWrapper(env), steering_bins=STEERING_BINS)
        model = DQN.load(str(checkpoint), env=sb3_env, device=args.device)

        obs = sb3_env.reset()
        print("DQN play started. Close Isaac Sim or press Ctrl+C to stop.")
        while simulation_app.is_running():
            actions, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, rewards, dones, infos = sb3_env.step(actions)
        sb3_env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
