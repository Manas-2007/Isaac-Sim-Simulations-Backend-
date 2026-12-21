import asyncio, copy, json, os, sys, traceback
from pathlib import Path

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
LAB = Path(r"D:\NVIDIA\IsaacLab")
LOGDIR = ROOT / "logs" / "dqn" / "leatherback_existing_stage_dqn"
LOGFILE = LOGDIR / "training.log"
STATUS = LOGDIR / "training_status.json"

ROBOT_PATH = "/World/RobotPlacement/Leatherback"
TRACK_PATH = "/World/TrackPlacement/LineTrack/BlackLine"

NUM_ENVS = 1
TOTAL_STEPS = 10000
SEED = 42

def log(msg):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with LOGFILE.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")
        f.flush()
    print(msg)

def status(value, **kwargs):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(
        json.dumps({"status": value, **kwargs}, indent=2),
        encoding="utf-8"
    )

async def train():
    env = None
    sb3env = None

    try:
        # Fix Isaac Lab extension package import paths
        lab_source = LAB / "source"

        bad_source = str(lab_source)
        while bad_source in sys.path:
            sys.path.remove(bad_source)

        for p in (ROOT, ROOT / "source"):
            if p.is_dir() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

        extension_roots = [
            folder for folder in lab_source.iterdir()
            if folder.is_dir()
            and (folder / folder.name / "__init__.py").is_file()
        ]

        for folder in reversed(extension_roots):
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))

        import importlib

        old_module = sys.modules.get("isaaclab_physx")

        if old_module is not None and getattr(old_module, "__file__", None) is None:
            for name in list(sys.modules):
                if name == "isaaclab_physx" or name.startswith("isaaclab_physx."):
                    del sys.modules[name]

        importlib.invalidate_caches()

        import isaaclab_physx
        from isaaclab_physx import (
            _patch_isaacsim_simulation_manager,
            _subscribe_to_simulation_manager_enable
        )

        if not callable(_patch_isaacsim_simulation_manager):
            raise RuntimeError("PhysX patch function not available")

        log("[PHYSX] Package: " + str(isaaclab_physx.__file__))
        log("[PHYSX] Import functions verified successfully.")

        import torch
        import omni.usd
        import omni.timeline

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("No existing USD stage found.")

        for path in [ROBOT_PATH, TRACK_PATH]:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError("Missing existing prim: " + path)

        # Confirm centreline
        from leatherback_line_rl.tasks.line_following.mdp.track_geometry import load_centerline
        centerline = load_centerline()
        points = len(centerline["points_xy"])
        if points < 3:
            raise RuntimeError("Invalid track centreline.")

        # Stop any previous PD controller/timeline operation.
        timeline = omni.timeline.get_timeline_interface()
        if timeline.is_playing():
            timeline.stop()

        from isaaclab.assets import ArticulationCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper

        from stable_baselines3 import DQN
        from stable_baselines3.common.callbacks import (
            BaseCallback, CallbackList, CheckpointCallback
        )

        from agents.dqn_config import DQN_CONFIG, STEERING_BINS
        from agents.discrete_action_wrapper import DiscreteSteeringVecWrapper

        # Import existing task configuration without spawning another USD.
        old_robot = os.environ.pop("LEATHERBACK_ROBOT_USD", None)
        old_track = os.environ.pop("LEATHERBACK_TRACK_USD", None)

        try:
            from leatherback_line_rl.tasks.line_following.config.scene_cfg import LEATHERBACK_CFG
            from leatherback_line_rl.tasks.line_following.config.env_cfg import LeatherbackLineFollowingEnvCfg
        finally:
            if old_robot is not None:
                os.environ["LEATHERBACK_ROBOT_USD"] = old_robot
            if old_track is not None:
                os.environ["LEATHERBACK_TRACK_USD"] = old_track

        # Attach to the robot already loaded in the existing stage.
        robot_cfg = copy.deepcopy(LEATHERBACK_CFG)
        robot_cfg.prim_path = ROBOT_PATH
        robot_cfg.spawn = None

        @configclass
        class ExistingSceneCfg(InteractiveSceneCfg):
            robot: ArticulationCfg = robot_cfg

        cfg = LeatherbackLineFollowingEnvCfg()
        cfg.scene = ExistingSceneCfg(
            num_envs=NUM_ENVS,
            env_spacing=8.0,
            replicate_physics=False
        )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        cfg.sim.device = device

        status("initializing", device=device, centreline_points=points)
        log("[INIT] Existing stage verified.")
        log("[INIT] Robot: " + ROBOT_PATH)
        log("[INIT] Track: " + TRACK_PATH)

        env = ManagerBasedRLEnv(cfg=cfg)

        # Automatically press Isaac Sim PLAY after environment initialization
        timeline = omni.timeline.get_timeline_interface()
        if not timeline.is_playing():
            timeline.play()

        log("[TIMELINE] Automatic Play enabled. Playing: " + str(timeline.is_playing()))
        sb3env = Sb3VecEnvWrapper(env)
        sb3env = DiscreteSteeringVecWrapper(
            sb3env, steering_bins=STEERING_BINS
        )

        params = dict(DQN_CONFIG)
        params.pop("policy", None)
        params["seed"] = SEED
        params["device"] = device
        params["tensorboard_log"] = str(ROOT / "logs" / "dqn" / "tensorboard")

        model = DQN("MlpPolicy", sb3env, **params)

        checkpoint_dir = LOGDIR / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        class ProgressCallback(BaseCallback):
            def _on_step(self):
                if self.num_timesteps % 250 == 0:
                    status(
                        "training",
                        timesteps=int(self.num_timesteps),
                        total_timesteps=TOTAL_STEPS,
                        device=device
                    )
                    log(f"[DQN] {self.num_timesteps}/{TOTAL_STEPS}")
                return True

        callbacks = CallbackList([
            CheckpointCallback(
                save_freq=2500,
                save_path=str(checkpoint_dir),
                name_prefix="leatherback_dqn"
            ),
            ProgressCallback()
        ])

        # Keep references inside the live Isaac Sim session.
        globals()["LEATHERBACK_DQN_ENV"] = env
        globals()["LEATHERBACK_DQN_VECENV"] = sb3env
        globals()["LEATHERBACK_DQN_MODEL"] = model

        status("training", timesteps=0, total_timesteps=TOTAL_STEPS)
        log("[START] DQN training started in existing Isaac Sim.")
        log("[DQN] Device: " + device)

        model.learn(
            total_timesteps=TOTAL_STEPS,
            callback=callbacks,
            tb_log_name="leatherback_existing_stage_dqn",
            progress_bar=False
        )

        model.save(str(LOGDIR / "final_model"))
        status(
            "finished",
            timesteps=int(model.num_timesteps),
            model=str(LOGDIR / "final_model.zip")
        )
        log("[DONE] Final model saved.")

    except Exception:
        error = traceback.format_exc()
        log("[ERROR]\n" + error)
        status("failed", error=error)

    finally:
        if sb3env is not None:
            try:
                sb3env.close()
            except Exception as exc:
                log("[CLOSE WARNING] " + str(exc))

# Do not start duplicate training jobs.
old_task = globals().get("LEATHERBACK_DQN_TASK")
if old_task is not None and not old_task.done():
    raise RuntimeError("DQN training is already running.")

LEATHERBACK_DQN_TASK = asyncio.get_running_loop().create_task(train())
print("[OK] DQN training task scheduled in existing Isaac Sim.")


