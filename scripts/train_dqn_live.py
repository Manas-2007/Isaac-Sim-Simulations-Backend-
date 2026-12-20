import os, sys, json, math, time, random, csv, traceback, asyncio
from pathlib import Path
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
ASSET = ROOT / "assets" / "track_centerline.json"
RUN = ROOT / "logs" / "dqn" / "live_run"
RUN.mkdir(parents=True, exist_ok=True)

LOG = RUN / "training.log"
CSV = RUN / "episodes.csv"
STATUS = RUN / "status.json"
STOP = RUN / "STOP"

EPISODES = 300
MAX_STEPS = 6000
ACTION_REPEAT = 2
SIM_DT = 1.0 / 60.0

SPEED_MPS = 1.0
WHEEL_RADIUS = 0.052
WHEEL_BASE = 0.320
TRACK_WIDTH = 0.242
MAX_STEER = 0.50

ACTIONS = [-1.0, -0.5, 0.0, 0.5, 1.0]

GAMMA = 0.99
LR = 1e-4
BATCH = 128
BUFFER_SIZE = 100000
LEARNING_STARTS = 1500
TRAIN_EVERY = 4
TARGET_UPDATE = 2000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_STEPS = 100000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(message):
    message = str(message)
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def status(state, **fields):
    payload = {"state": state, "updated": time.time(), **fields}
    STATUS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def arr(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float32)


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, len(ACTIONS))
        )

    def forward(self, x):
        return self.layers(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.data = deque(maxlen=capacity)

    def add(self, *transition):
        self.data.append(transition)

    def sample(self, size):
        batch = random.sample(self.data, size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.asarray(s, dtype=np.float32),
            np.asarray(a, dtype=np.int64),
            np.asarray(r, dtype=np.float32),
            np.asarray(ns, dtype=np.float32),
            np.asarray(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.data)


def project_to_track(xy, yaw, points):
    starts = points[:-1]
    vectors = points[1:] - starts
    lengths_sq = np.maximum(np.sum(vectors * vectors, axis=1), 1e-9)

    rel = xy[None, :] - starts
    t = np.clip(np.sum(rel * vectors, axis=1) / lengths_sq, 0.0, 1.0)

    projections = starts + t[:, None] * vectors
    delta = xy[None, :] - projections
    distances = np.linalg.norm(delta, axis=1)

    i = int(np.argmin(distances))
    tangent = vectors[i] / max(np.linalg.norm(vectors[i]), 1e-9)

    normal = np.array([-tangent[1], tangent[0]])
    lateral = float(np.dot(xy - projections[i], normal))

    tangent_yaw = math.atan2(tangent[1], tangent[0])
    heading_error = wrap_angle(yaw - tangent_yaw)

    seg_lengths = np.sqrt(lengths_sq)
    prefix = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    progress = float(prefix[i] + t[i] * seg_lengths[i])

    return {
        "distance": float(distances[i]),
        "lateral": lateral,
        "heading": heading_error,
        "progress": progress,
        "total": float(prefix[-1]),
    }


async def train():
    from isaacsim.core.experimental.prims import Articulation
    import omni.timeline
    import omni.kit.app
    import omni.usd
    from pxr import UsdGeom

    try:
        STOP.unlink(missing_ok=True)
        LOG.write_text("", encoding="utf-8")

        log("========== LEATHERBACK LIVE DQN ==========")
        log(f"Device: {DEVICE}")
        if torch.cuda.is_available():
            log(f"GPU: {torch.cuda.get_device_name(0)}")
        log(f"Target episodes: {EPISODES}")

        # Load the actual exported centerline.
        payload = json.loads(ASSET.read_text(encoding="utf-8"))
        points = np.asarray(payload["points_xy"], dtype=np.float32)
        origin = np.asarray(payload.get("origin_xy", [0, 0]), dtype=np.float32)

        if len(points) < 3 or not payload.get("ordered", False):
            raise RuntimeError("Centerline is missing, too short, or not marked ordered.")

        gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if float(np.max(gaps)) > 1.0:
            raise RuntimeError(
                f"Centerline has a large discontinuity ({np.max(gaps):.3f} m). "
                "Review its ordering before training."
            )

        total_length = float(np.sum(gaps))
        log(f"Centerline points: {len(points)}")
        log(f"Centerline length: {total_length:.2f} m")
        log(f"Centerline maximum gap: {np.max(gaps):.3f} m")
        log(f"Centerline ordering: {payload.get('ordering_method', 'unknown')}")

        stage = omni.usd.get_context().get_stage()
        meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        if meters_per_unit <= 0:
            meters_per_unit = 1.0

        robot = Articulation("/World/RobotPlacement/Leatherback")

        wheel_names = [
            "Wheel__Knuckle__Front_Left",
            "Wheel__Knuckle__Front_Right",
            "Wheel__Upright__Rear_Left",
            "Wheel__Upright__Rear_Right",
        ]
        steer_names = [
            "Knuckle__Upright__Front_Left",
            "Knuckle__Upright__Front_Right",
        ]

        dof_names = list(robot.dof_names)
        wheel_ids = [dof_names.index(n) for n in wheel_names]
        steer_ids = [dof_names.index(n) for n in steer_names]

        app = omni.kit.app.get_app()
        timeline = omni.timeline.get_timeline_interface()

        if not timeline.is_playing():
            timeline.play()

        for _ in range(120):
            await app.next_update_async()
            if robot.is_physics_tensor_entity_initialized():
                break

        if not robot.is_physics_tensor_entity_initialized():
            raise RuntimeError("Robot physics did not initialize.")

        p0, q0 = robot.get_world_poses()
        initial_z = float(arr(p0).reshape(-1, 3)[0, 2])

        def get_pose():
            p, q = robot.get_world_poses()
            p = arr(p).reshape(-1, 3)[0] * meters_per_unit
            q = arr(q).reshape(-1, 4)[0]  # Isaac Sim quaternion order: wxyz
            w, x, y, z = [float(v) for v in q]
            yaw = math.atan2(
                2.0 * (w * z + x * y),
                1.0 - 2.0 * (y * y + z * z)
            )
            return p, yaw

        # Check coordinate alignment against the live robot position.
        current_p, current_yaw = get_pose()
        current_projection = project_to_track(
            current_p[:2] - origin, current_yaw, points
        )
        log(f"Initial robot-to-centerline distance: {current_projection['distance']:.3f} m")

        # Episode starts at the first ordered centerline point.
        first_vector = points[1] - points[0]
        start_yaw = math.atan2(first_vector[1], first_vector[0])

        def set_drive(steer):
            delta = float(steer) * MAX_STEER
            tan_delta = math.tan(delta)
            half_track = TRACK_WIDTH * 0.5

            left_den = WHEEL_BASE - half_track * tan_delta
            right_den = WHEEL_BASE + half_track * tan_delta

            left_angle = math.atan2(WHEEL_BASE * tan_delta, left_den)
            right_angle = math.atan2(WHEEL_BASE * tan_delta, right_den)

            robot.set_dof_velocity_targets(
                SPEED_MPS / WHEEL_RADIUS, dof_indices=wheel_ids
            )
            robot.set_dof_position_targets(
                np.asarray([left_angle, right_angle], dtype=np.float32),
                dof_indices=steer_ids
            )

        def stop_drive():
            robot.set_dof_velocity_targets(0.0, dof_indices=wheel_ids)
            robot.set_dof_position_targets(
                np.asarray([0.0, 0.0], dtype=np.float32),
                dof_indices=steer_ids
            )

        async def reset_episode():
            stop_drive()

            jitter = random.uniform(-0.015, 0.015)
            normal = np.array([-math.sin(start_yaw), math.cos(start_yaw)])
            start_xy_m = points[0] + origin + normal * jitter

            position_stage = np.asarray([[
                start_xy_m[0] / meters_per_unit,
                start_xy_m[1] / meters_per_unit,
                initial_z
            ]], dtype=np.float32)

            yaw = start_yaw + random.uniform(-0.05, 0.05)
            orientation = np.asarray([[
                math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)
            ]], dtype=np.float32)

            robot.set_world_poses(
                positions=position_stage,
                orientations=orientation
            )

            # Clear residual root velocity when supported by this API build.
            try:
                if callable(getattr(robot, "set_world_velocities", None)):
                    robot.set_world_velocities(
                        np.zeros((1, 6), dtype=np.float32)
                    )
            except Exception:
                pass

            for _ in range(8):
                await app.next_update_async()

            p, y = get_pose()
            return p, y

        def observation(p, yaw, forward_speed, yaw_rate):
            projection = project_to_track(p[:2] - origin, yaw, points)
            obs = np.asarray([
                np.clip(projection["lateral"], -2.0, 2.0),
                math.sin(projection["heading"]),
                math.cos(projection["heading"]),
                np.clip(forward_speed, -5.0, 5.0),
                np.clip(yaw_rate, -8.0, 8.0),
            ], dtype=np.float32)
            return obs, projection

        policy = QNetwork().to(DEVICE)
        target = QNetwork().to(DEVICE)
        target.load_state_dict(policy.state_dict())
        optimizer = optim.Adam(policy.parameters(), lr=LR)
        replay = ReplayBuffer(BUFFER_SIZE)

        global_step = 0
        best_average = -float("inf")
        recent_rewards = deque(maxlen=20)
        recent_success = deque(maxlen=20)

        if not CSV.exists():
            with CSV.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "episode", "global_steps", "episode_steps",
                    "reward", "success", "termination", "progress_m",
                    "progress_percent", "mean_lateral_error_m",
                    "mean_heading_error_deg", "success_rate_20",
                    "epsilon", "mean_loss", "duration_seconds"
                ])

        log("Physics ready. Starting live DQN episodes...")
        log(f"Speed: {SPEED_MPS:.2f} m/s | Action repeat: {ACTION_REPEAT}")
        log("Reward = line bonus + forward progress - time cost; terminal off-track penalty.")
        log("")

        status("running", episode=0, total_episodes=EPISODES, global_steps=0)

        for episode in range(1, EPISODES + 1):
            if STOP.exists():
                log("STOP requested before next episode.")
                break

            p, yaw = await reset_episode()
            prev_p = p.copy()
            prev_yaw = yaw

            state, projection = observation(p, yaw, 0.0, 0.0)
            prev_progress = projection["progress"]

            episode_reward = 0.0
            lateral_sum = 0.0
            heading_sum = 0.0
            loss_values = []
            success = False
            reason = "timeout"
            episode_start = time.time()
            episode_steps = 0

            for step in range(1, MAX_STEPS + 1):
                if STOP.exists():
                    reason = "stop_requested"
                    break

                epsilon = max(
                    EPS_END,
                    EPS_START - (EPS_START - EPS_END) *
                    min(global_step / EPS_DECAY_STEPS, 1.0)
                )

                if random.random() < epsilon:
                    action = random.randrange(len(ACTIONS))
                else:
                    with torch.no_grad():
                        x = torch.as_tensor(state, device=DEVICE).unsqueeze(0)
                        action = int(policy(x).argmax(dim=1).item())

                set_drive(ACTIONS[action])

                for _ in range(ACTION_REPEAT):
                    await app.next_update_async()

                p, yaw = get_pose()
                dt = ACTION_REPEAT * SIM_DT

                velocity_xy = (p[:2] - prev_p[:2]) / dt
                forward_speed = (
                    velocity_xy[0] * math.cos(yaw)
                    + velocity_xy[1] * math.sin(yaw)
                )
                yaw_rate = wrap_angle(yaw - prev_yaw) / dt

                next_state, proj = observation(
                    p, yaw, forward_speed, yaw_rate
                )

                progress_delta = proj["progress"] - prev_progress
                progress_reward = 2.0 * float(
                    np.clip(progress_delta, 0.0, 0.05)
                )
                line_reward = 1.0 if proj["distance"] <= 0.08 else 0.0
                reward = line_reward + progress_reward - 0.01

                done = False
                if proj["distance"] > 0.80:
                    reward -= 25.0
                    done = True
                    reason = "off_track"

                elif proj["progress"] >= total_length - 0.25:
                    reward += 100.0
                    done = True
                    success = True
                    reason = "finish"

                replay.add(state, action, reward, next_state, float(done))

                episode_reward += reward
                lateral_sum += abs(proj["lateral"])
                heading_sum += abs(proj["heading"])
                episode_steps = step
                global_step += 1

                if len(replay) >= max(BATCH, LEARNING_STARTS):
                    if global_step % TRAIN_EVERY == 0:
                        s, a, r, ns, d = replay.sample(BATCH)

                        s = torch.as_tensor(s, device=DEVICE)
                        a = torch.as_tensor(a, device=DEVICE).unsqueeze(1)
                        r = torch.as_tensor(r, device=DEVICE)
                        ns = torch.as_tensor(ns, device=DEVICE)
                        d = torch.as_tensor(d, device=DEVICE)

                        q_values = policy(s).gather(1, a).squeeze(1)

                        with torch.no_grad():
                            next_q = target(ns).max(dim=1).values
                            expected = r + GAMMA * (1.0 - d) * next_q

                        loss = nn.functional.smooth_l1_loss(q_values, expected)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
                        optimizer.step()
                        loss_values.append(float(loss.item()))

                    if global_step % TARGET_UPDATE == 0:
                        target.load_state_dict(policy.state_dict())

                state = next_state
                prev_p = p.copy()
                prev_yaw = yaw
                prev_progress = proj["progress"]

                if done:
                    break

            stop_drive()
            for _ in range(3):
                await app.next_update_async()

            recent_rewards.append(episode_reward)
            recent_success.append(1 if success else 0)

            avg_reward = float(np.mean(recent_rewards))
            success_rate = float(np.mean(recent_success)) * 100.0
            mean_lateral = lateral_sum / max(episode_steps, 1)
            mean_heading = math.degrees(heading_sum / max(episode_steps, 1))
            mean_loss = float(np.mean(loss_values)) if loss_values else 0.0
            elapsed = time.time() - episode_start

            row = [
                episode, global_step, episode_steps,
                round(episode_reward, 4), int(success), reason,
                round(proj["progress"], 3),
                round(100.0 * proj["progress"] / total_length, 2),
                round(mean_lateral, 4), round(mean_heading, 3),
                round(success_rate, 2), round(epsilon, 4),
                round(mean_loss, 6), round(elapsed, 2)
            ]

            with CSV.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)

            log(
                f"[EP {episode:03d}/{EPISODES}] "
                f"Steps={episode_steps:4d} | "
                f"Reward={episode_reward:9.2f} | "
                f"Avg20={avg_reward:8.2f} | "
                f"Success20={success_rate:5.1f}% | "
                f"Progress={100.0*proj['progress']/total_length:5.1f}% | "
                f"MeanError={mean_lateral:.3f}m | "
                f"Heading={mean_heading:.1f}deg | "
                f"Epsilon={epsilon:.3f} | "
                f"Loss={mean_loss:.5f} | "
                f"End={reason}"
            )

            status(
                "running",
                episode=episode,
                total_episodes=EPISODES,
                global_steps=global_step,
                latest_reward=episode_reward,
                average_reward_20=avg_reward,
                success_rate_20=success_rate,
                epsilon=epsilon,
                latest_loss=mean_loss
            )

            checkpoint = {
                "episode": episode,
                "global_step": global_step,
                "policy": policy.state_dict(),
                "target": target.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": {
                    "speed_mps": SPEED_MPS,
                    "actions": ACTIONS,
                    "gamma": GAMMA,
                    "learning_rate": LR
                }
            }

            if episode % 10 == 0:
                torch.save(checkpoint, RUN / "latest_checkpoint.pt")
                log(f"  [CHECKPOINT] Saved episode {episode}")

            if avg_reward > best_average:
                best_average = avg_reward
                torch.save(checkpoint, RUN / "best_checkpoint.pt")

        torch.save({
            "policy": policy.state_dict(),
            "target": target.state_dict(),
            "global_step": global_step,
            "episodes_completed": episode if "episode" in locals() else 0
        }, RUN / "final_model.pt")

        stop_drive()
        final_state = "stopped" if STOP.exists() else "completed"
        status(final_state, global_steps=global_step)
        log(f"TRAINING {final_state.upper()}. Model and CSV saved in {RUN}")

    except Exception as exc:
        try:
            stop_drive()
        except Exception:
            pass
        status("error", error=str(exc))
        log("[TRAINING ERROR] " + repr(exc))
        log(traceback.format_exc())


