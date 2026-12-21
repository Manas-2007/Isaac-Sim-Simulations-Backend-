
from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(
        description="Train DQN for Leatherback autonomous line following"
    )
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--max_timesteps", type=int, default=10_000_000)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--run_name", type=str, default="leatherback_dqn_3000")
    parser.add_argument("--seed", type=int, default=42)

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.num_envs < 1 or args.episodes < 1:
        parser.error("--num_envs and --episodes must be positive")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        from stable_baselines3 import DQN
        from stable_baselines3.common.callbacks import BaseCallback

        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper

        from agents.dqn_config import DQN_CONFIG, STEERING_BINS
        from agents.discrete_action_wrapper import DiscreteSteeringVecWrapper

        from leatherback_line_rl.tasks.line_following.config.env_cfg import (
            LeatherbackLineFollowingEnvCfg,
        )
        from leatherback_line_rl.tasks.line_following.config.scene_cfg import (
            ROBOT_USD_PATH,
            TRACK_USD_PATH,
        )
        from leatherback_line_rl.tasks.line_following.mdp.track_geometry import (
            load_centerline,
        )

        class EpisodeLogger(BaseCallback):
            def __init__(
                self,
                target_episodes,
                save_dir,
                checkpoint_interval=100,
                verbose=1,
            ):
                super().__init__(verbose)
                self.target_episodes = target_episodes
                self.save_dir = Path(save_dir)
                self.checkpoint_interval = checkpoint_interval

                self.episode_count = 0
                self.finish_count = 0
                self.recent_rewards = deque(maxlen=100)
                self.recent_finishes = deque(maxlen=100)

                self.running_rewards = None
                self.running_lengths = None
                self.last_loss = None
                self.last_status_step = 0

            def _on_training_start(self):
                n = self.training_env.num_envs
                self.running_rewards = np.zeros(n, dtype=np.float64)
                self.running_lengths = np.zeros(n, dtype=np.int64)

                print("\n" + "=" * 72, flush=True)
                print("LEATHERBACK DQN TRAINING STARTED", flush=True)
                print(f"Target episodes : {self.target_episodes}", flush=True)
                print(f"Environments    : {n}", flush=True)
                print("=" * 72 + "\n", flush=True)

            def _on_step(self):
                rewards = np.asarray(
                    self.locals.get("rewards", []), dtype=np.float64
                ).reshape(-1)

                dones = np.asarray(
                    self.locals.get("dones", []), dtype=bool
                ).reshape(-1)

                infos = self.locals.get("infos", [])

                for i in range(min(len(dones), len(rewards))):
                    self.running_rewards[i] += rewards[i]
                    self.running_lengths[i] += 1

                    if not dones[i]:
                        continue

                    episode_reward = float(self.running_rewards[i])
                    episode_length = int(self.running_lengths[i])

                    info = infos[i] if i < len(infos) else {}

                    # The environment's finish reward is +100.
                    # Prefer an explicit success flag if one is provided.
                    explicit_success = info.get(
                        "is_success", info.get("success", None)
                    )

                    if explicit_success is None:
                        finished = float(rewards[i]) >= 50.0
                    else:
                        finished = bool(explicit_success)

                    self.episode_count += 1
                    self.finish_count += int(finished)

                    self.recent_rewards.append(episode_reward)
                    self.recent_finishes.append(int(finished))

                    avg_reward = float(np.mean(self.recent_rewards))
                    finish_rate = 100.0 * float(
                        np.mean(self.recent_finishes)
                    )

                    epsilon = getattr(
                        self.model, "exploration_rate", float("nan")
                    )

                    loss_value = self.model.logger.name_to_value.get(
                        "train/loss"
                    )
                    if loss_value is not None:
                        self.last_loss = float(loss_value)

                    loss_text = (
                        f"{self.last_loss:.6f}"
                        if self.last_loss is not None
                        else "N/A"
                    )

                    print(
                        f"[EPISODE {self.episode_count:04d}/"
                        f"{self.target_episodes}] "
                        f"Reward: {episode_reward:9.3f} | "
                        f"Avg100: {avg_reward:9.3f} | "
                        f"Length: {episode_length:5d} | "
                        f"Finish100: {finish_rate:6.2f}% | "
                        f"Finished: {self.finish_count:4d} | "
                        f"Epsilon: {epsilon:.4f} | "
                        f"Loss: {loss_text} | "
                        f"Steps: {self.num_timesteps}",
                        flush=True,
                    )

                    if (
                        self.episode_count % self.checkpoint_interval == 0
                    ):
                        checkpoint_dir = (
                            self.save_dir
                            / "checkpoints"
                            / f"episode_{self.episode_count:04d}"
                        )
                        checkpoint_dir.parent.mkdir(
                            parents=True, exist_ok=True
                        )
                        self.model.save(str(checkpoint_dir))
                        print(
                            f"[CHECKPOINT] Saved: {checkpoint_dir}.zip",
                            flush=True,
                        )

                    self.running_rewards[i] = 0.0
                    self.running_lengths[i] = 0

                    if self.episode_count >= self.target_episodes:
                        return False

                # Periodic heartbeat, even when an episode is still running.
                if self.num_timesteps - self.last_status_step >= 10_000:
                    self.last_status_step = self.num_timesteps
                    print(
                        f"[TRAINING] Steps: {self.num_timesteps:,} | "
                        f"Episodes: {self.episode_count}/{self.target_episodes} | "
                        f"Epsilon: "
                        f"{getattr(self.model, 'exploration_rate', float('nan')):.4f}",
                        flush=True,
                    )

                return True

        if not ROBOT_USD_PATH or not TRACK_USD_PATH:
            raise RuntimeError(
                "Set LEATHERBACK_ROBOT_USD and LEATHERBACK_TRACK_USD "
                "before launching training."
            )

        print("[SETUP] Checking track centreline...", flush=True)
        load_centerline()

        print("[SETUP] Creating Leatherback RL environment...", flush=True)

        env_cfg = LeatherbackLineFollowingEnvCfg()
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.scene.replicate_physics = args.num_envs > 1
        env_cfg.sim.device = args.device

        env = ManagerBasedRLEnv(cfg=env_cfg)

        sb3_env = Sb3VecEnvWrapper(env)
        sb3_env = DiscreteSteeringVecWrapper(
            sb3_env,
            steering_bins=STEERING_BINS,
        )

        config = dict(DQN_CONFIG)
        config.pop("policy", None)
        config["seed"] = args.seed
        config["device"] = args.device
        config["tensorboard_log"] = str(
            Path("logs") / "dqn" / "tensorboard"
        )

        save_dir = Path("logs") / "dqn" / args.run_name
        save_dir.mkdir(parents=True, exist_ok=True)

        print("[SETUP] Building DQN model...", flush=True)

        model = DQN(
            "MlpPolicy",
            sb3_env,
            **config,
        )

        callback = EpisodeLogger(
            target_episodes=args.episodes,
            save_dir=save_dir,
            checkpoint_interval=args.checkpoint_interval,
        )

        print("[TRAINING] Starting learning loop...", flush=True)

        model.learn(
            total_timesteps=args.max_timesteps,
            callback=callback,
            tb_log_name=args.run_name,
        )

        final_path = save_dir / "final_model"
        model.save(str(final_path))

        print("\n" + "=" * 72, flush=True)
        print("LEATHERBACK DQN TRAINING FINISHED", flush=True)
        print(f"Episodes completed : {callback.episode_count}", flush=True)
        print(f"Finish count       : {callback.finish_count}", flush=True)
        print(f"Total timesteps    : {model.num_timesteps:,}", flush=True)
        print(f"Final model        : {final_path}.zip", flush=True)

        if callback.episode_count < args.episodes:
            print(
                "[WARNING] Timestep limit reached before the episode target.",
                flush=True,
            )

        print("=" * 72, flush=True)

        sb3_env.close()

    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
