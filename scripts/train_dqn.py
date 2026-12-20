
"""Train DQN on the Leatherback line-following environment with live Kit visualization."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DQN for Leatherback line following"
    )

    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--total_timesteps", type=int, default=500_000)
    parser.add_argument("--run_name", type=str, default="leatherback_line_dqn")
    parser.add_argument("--seed", type=int, default=42)

    # Keep the Isaac Sim GUI open after training or an error.
    parser.add_argument("--keep_open", action="store_true")

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if args.num_envs < 1:
        parser.error("--num_envs must be >= 1")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    print("[DEBUG 1] Isaac Lab launched", flush=True)

    env = None
    sb3_env = None

    try:
        from stable_baselines3 import DQN
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper
        from isaaclab_visualizers.kit import KitVisualizerCfg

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

        print("[DEBUG 1.1] Imports successful", flush=True)

        if not ROBOT_USD_PATH or not TRACK_USD_PATH:
            raise RuntimeError(
                "Set LEATHERBACK_ROBOT_USD and LEATHERBACK_TRACK_USD."
            )

        load_centerline()
        print("[DEBUG 1.2] Track centreline loaded", flush=True)

        # ---------------------------------------------------------
        # Environment configuration
        # ---------------------------------------------------------

        env_cfg = LeatherbackLineFollowingEnvCfg()

        env_cfg.scene.num_envs = args.num_envs
        env_cfg.scene.replicate_physics = args.num_envs > 1
        env_cfg.sim.device = args.device

        # Kit camera follows the Leatherback robot.
        env_cfg.sim.visualizer_cfgs = [
            KitVisualizerCfg(
                origin_type="asset",
                origin_track_path="robot",

                # Restore the previously working camera angle
                eye=(4.0, -4.0, 2.5),
                lookat=(0.0, 0.0, 0.0),

                # Dark neutral viewport background
                background_color=(0.12, 0.14, 0.18),

                window_width=1600,
                window_height=900,

                enable_markers=True,
                enable_live_plots=True,
            )
        ]

        print("[DEBUG 1.3] Robot-follow camera configured", flush=True)

        # ---------------------------------------------------------
        # Create Isaac Lab environment
        # ---------------------------------------------------------

        print("[DEBUG 1.4] Creating environment", flush=True)

        env = ManagerBasedRLEnv(cfg=env_cfg)

        print("[DEBUG 2] Environment created", flush=True)

        # ---------------------------------------------------------
        # SB3 wrapper
        # ---------------------------------------------------------

        sb3_env = Sb3VecEnvWrapper(env)

        print("[DEBUG 3] SB3 wrapper created", flush=True)

        # ---------------------------------------------------------
        # Discrete steering wrapper
        # ---------------------------------------------------------

        sb3_env = DiscreteSteeringVecWrapper(
            sb3_env,
            steering_bins=STEERING_BINS,
        )

        print("[DEBUG 3.5] Discrete action wrapper created", flush=True)

        # ---------------------------------------------------------
        # DQN initialization
        # ---------------------------------------------------------

        config = dict(DQN_CONFIG)

        config.pop("policy", None)
        config["seed"] = args.seed
        config["device"] = args.device
        config["tensorboard_log"] = str(
            Path("logs") / "dqn" / "tensorboard"
        )

        print("[DEBUG 4] Initializing DQN", flush=True)

        model = DQN(
            "MlpPolicy",
            sb3_env,
            **config,
        )

        print("[DEBUG 5] DQN model initialized", flush=True)

        # ---------------------------------------------------------
        # Training
        # ---------------------------------------------------------

        save_dir = Path("logs") / "dqn" / args.run_name
        save_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"[TRAINING] Starting {args.total_timesteps} timesteps",
            flush=True,
        )

        try:
            model.learn(
                total_timesteps=args.total_timesteps,
                tb_log_name=args.run_name,
            )

        except Exception as exc:
            print(
                f"[DQN LEARNING EXIT] {type(exc).__name__}: {exc}",
                flush=True,
            )
            traceback.print_exc()
            raise

        print("[DEBUG 6] DQN learning finished", flush=True)

        # ---------------------------------------------------------
        # Save checkpoint
        # ---------------------------------------------------------

        model.save(str(save_dir / "final_model"))

        checkpoint_path = save_dir / "final_model.zip"

        if not checkpoint_path.is_file():
            raise RuntimeError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        print("[DEBUG 7] Checkpoint saved", flush=True)
        print(f"[DQN] Model saved: {checkpoint_path}", flush=True)

    except Exception:
        traceback.print_exc()
        raise

    finally:
        # ---------------------------------------------------------
        # Keep GUI alive until the user closes its window.
        # This happens before environment cleanup.
        # ---------------------------------------------------------

        if args.keep_open and simulation_app.is_running():
            print(
                "\n[VIEWER] Isaac Sim is still open."
                "\n[VIEWER] Close the Isaac Sim window to exit.",
                flush=True,
            )

            try:
                while simulation_app.is_running():
                    simulation_app.update()
            except KeyboardInterrupt:
                print("[VIEWER] Keyboard interrupt received.", flush=True)

        # ---------------------------------------------------------
        # Cleanup
        # ---------------------------------------------------------

        if sb3_env is not None:
            sb3_env.close()
        elif env is not None:
            env.close()

        simulation_app.close()

        print("[DEBUG 8] Isaac Lab closed", flush=True)


if __name__ == "__main__":
    main()
