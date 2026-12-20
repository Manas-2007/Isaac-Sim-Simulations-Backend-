# Leatherback RL — DQN Line-Following Backend Scaffold

A standalone Isaac Lab 3.0 project scaffold for training the Leatherback car to follow the existing black line with **DQN**.

## What this project is designed to do

- Keep the existing Leatherback robot and its wheel/steering hardware configuration.
- Do **not** use the virtual IR raycast sensor or PD controller as the DQN policy input/controller.
- Use simulator ground-truth state for the first training experiment: robot pose/velocity relative to the black-line centreline.
- Use a small discrete steering action set (five steering levels) with fixed forward speed.
- Give positive reward while the robot is over the black-line corridor, zero line-presence reward on the white surface, an optional forward-progress shaping reward, and a finish reward.
- Use Stable-Baselines3 DQN through Isaac Lab's `Sb3VecEnvWrapper`.

> **Important:** This is a complete project directory scaffold with task modules, configs, scripts, tests, and setup notes. It is **not yet a verified drop-in training project** because the actual Leatherback-only USD asset, wheel/steering actuator validation, and the exact centreline export from your existing 428-segment stage have not been supplied to this runtime. Those project-specific items are deliberately configurable instead of guessed.

## 1. Folder location

Extract this ZIP to:

```text
D:\NVIDIA\LeatherbackRL
```

Do not overwrite or move your existing files in `D:\NVIDIA\IsaacSim` or `D:\NVIDIA\IsaacLab`.

## 2. Required assets

This scaffold expects two assets, provided by you from the existing Isaac Sim stage:

1. `assets/Leatherback.usd` — an **articulation-only USD** containing the Leatherback robot, not the full stage. Preserve the joint names listed below.
2. `assets/LineTrack.usd` — a USD containing the white track board and black line course.

Expected robot DOF names, based on the current inspected setup:

```text
Wheel__Knuckle__Front_Left
Wheel__Knuckle__Front_Right
Wheel__Upright__Rear_Left
Wheel__Upright__Rear_Right
Knuckle__Upright__Front_Left
Knuckle__Upright__Front_Right
```

The old stage path `D:/gayatri/Issac Models/myFirstX.usd` was previously reported as the opened scene. Do **not** assume it is a robot-only USD. Export the robot subtree to its own USD before assigning it to `LEATHERBACK_ROBOT_USD`.

Set these PowerShell environment variables before launching training:

```powershell
$env:LEATHERBACK_ROBOT_USD = "D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"
$env:LEATHERBACK_TRACK_USD = "D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"
```

Copy your exported USD files to those paths. They are intentionally not included in this ZIP.

## 3. Export the track centreline

The reward and observation code needs an ordered polyline describing the centre of the black line. The existing course is made from many line segments; the centreline must be extracted from the exact current USD, not approximated with invented coordinates.

1. Open your existing stage in Isaac Sim 6.2.
2. Open `D:\NVIDIA\LeatherbackRL\tools\export_track_centerline.py` in the Isaac Sim VS Code Edition.
3. Confirm `BLACK_LINE_ROOT` is `/World/LineTrack/BlackLine`.
4. Use **Run remotely** while the Python Server on port `8226` is listening.
5. Inspect the generated `assets/track_centerline.json`. The exporter uses segment world-bounds centres and a nearest-neighbour ordering heuristic. Check for jumps or scrambled order before training, especially around tight turns/intersections.

The JSON must contain at least 3 ordered XY points. The exporter preserves source-stage XY coordinates with `origin_xy` set to zero. Preserve the same track root/local transform when exporting `LineTrack.usd`, so the USD geometry and JSON points stay aligned.

## 4. Install / environment

Use the Python environment belonging to your existing Isaac Lab 3.0 installation. Do not install another Isaac Sim or use a separate Conda Python for this project.

From PowerShell:

```powershell
cd D:\NVIDIA\LeatherbackRL
$env:LEATHERBACK_ROBOT_USD = "D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"
$env:LEATHERBACK_TRACK_USD = "D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"
```

Install this package into the Isaac Lab Python environment using the same environment/launcher you already use for Isaac Lab:

```powershell
D:\NVIDIA\IsaacLab\isaaclab.bat -p -m pip install -e .
D:\NVIDIA\IsaacLab\isaaclab.bat -p -m pip install "stable-baselines3>=2.5,<3" tensorboard
```

If your Isaac Lab installation is managed by `uv` rather than the `isaaclab.bat` launcher, install the project and `sb3` extra in that same Isaac Lab environment instead. Do not install into system Python.

## 5. First preflight

From `D:\NVIDIA\LeatherbackRL`:

```powershell
D:\NVIDIA\IsaacLab\isaaclab.bat -p scripts\preflight.py
```

The preflight checks the two asset paths, centreline JSON, Python package imports, and expected joint-name configuration. It does not launch physics or prove the articulation has been actuated successfully.

## 6. Training and play

Only after the asset and actuator configuration are verified:

```powershell
D:\NVIDIA\IsaacLab\isaaclab.bat -p scripts\train_dqn.py --num_envs 1 --total_timesteps 500000
```

For a first test, keep `--num_envs 1`. Do not start with 4096 parallel environments. Increase only after the single-environment task is stable and scene cloning/track geometry are validated.

Play a saved model:

```powershell
D:\NVIDIA\IsaacLab\isaaclab.bat -p scripts\play_dqn.py --checkpoint logs\dqn\leatherback_line_dqn\best_model.zip --num_envs 1
```

Training/play scripts launch their own Isaac Lab application; run them from PowerShell with `isaaclab.bat -p`, **not** via the existing Isaac Sim VS Code Edition `Run remotely` controller workflow. They are integration scaffolds: the first real run must be checked against the installed Isaac Lab 3.0 build and exported robot USD. If a version-specific API differs, fix that integration point rather than changing the existing robot USD or PD baseline.

## 7. What is and is not sensorless

The first experiment does not use IR or camera inputs. It uses simulator ground-truth position/orientation to compute line-relative observations. This is valid for a controlled simulation experiment, but it is **privileged state**, not a physical sensor. A policy trained this way cannot be deployed on the real Leatherback unchanged. For sim-to-real later, replace these observations with camera/IR/odometry measurements.

## 8. Reward definition

Default initial reward terms:

- `on_black_line`: +1 while the robot reference point is within the configured black-line corridor; 0 on white.
- `forward_progress`: small positive shaping reward when centreline progress increases; set its weight to `0.0` to disable it. It helps avoid a policy that simply stops on the line.
- `finish`: +100 on reaching the end of the centreline.
- `off_track`: episode termination when the robot is farther than the configured safety distance from the line. White itself is not assigned a negative per-step reward.

Initial values are experimental and must be tuned using episode reward, completion rate, and trajectory inspection.

## 9. Existing files remain separate

Keep these current baseline files untouched:

- `setup_line_following.py`
- `read_ir_array.py`
- `leatherback_autonomous_line_follower.py`
- `leatherback_drive.py`
- `inspect_leatherback.py`

The PD controller remains a comparison baseline. Do not run it simultaneously with the DQN action controller.

## 10. Suggested bring-up order

1. Export the robot-only USD and track USD.
2. Export and visually inspect `track_centerline.json`.
3. Run preflight.
4. Verify the six DOF names and wheel/steering directions with the action term at very low speed.
5. Run one episode with DQN actions before training.
6. Train with one environment and inspect the robot visually.
7. Measure completion rate before increasing parallel environments.

## Documentation references

- Isaac Lab 3.0 standalone project/task structure: https://docs.nvidia.com/isaaclab/3.0/developer-tools/build-your-own-project-or-task
- Manager-based RL environment: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/create_manager_rl_env.html
- Isaac Lab Stable-Baselines3 wrapper: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/run_rl_training.html
#   I s a a c - S i m - S i m u l a t i o n s - B a c k e n d -  
 