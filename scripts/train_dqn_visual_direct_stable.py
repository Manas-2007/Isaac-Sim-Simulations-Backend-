import os, sys, site, json, math, time, random, traceback
from pathlib import Path

os.environ["PYTHONNOUSERSITE"] = "1"

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
SCENE = ROOT / "assets" / "Leatherback_LineTrack_Scene.usd"
CENTERLINE_FILE = ROOT / "assets" / "track_centerline.json"

LOG_DIR = ROOT / "logs" / "dqn" / "leatherback_direct_dqn_stable"
LOG_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_LOG = LOG_DIR / "training.log"
STATUS_FILE = LOG_DIR / "training_status.json"
FINAL_MODEL = LOG_DIR / "final_dqn.pt"

TOTAL_EPISODES = 3000
TOTAL_STEPS = 5000000
SAVE_EVERY = 5000
LOG_EVERY = 250

# Slower action updates reduce steering chatter.
FRAMES_PER_ACTION = 8
SIM_DT = 1.0 / 120.0
MAX_EPISODE_STEPS = 2700

WHEEL_RADIUS = 0.052
WHEEL_BASE = 0.320
TRACK_WIDTH = 0.242
MAX_STEERING = 0.30
MAX_STEER_RATE = 0.45
FORWARD_SPEED = 0.35

LINE_HALF_WIDTH = 0.08
OFF_TRACK_DISTANCE = 0.80
FINISH_TOLERANCE = 0.25

STEERING_BINS = [-1.0, -0.5, 0.0, 0.5, 1.0]

LEARNING_RATE = 1.0e-4
GAMMA = 0.99
BUFFER_SIZE = 200000
LEARNING_STARTS = 5000
BATCH_SIZE = 256
TRAIN_FREQ = 4
TARGET_UPDATE = 2000
EXPLORATION_FRACTION = 0.03
EXPLORATION_FINAL = 0.05

def log(message):
    message = str(message)
    print(message, flush=True)
    with TRAIN_LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")
        f.flush()

def write_status(status, **extra):
    data = {
        "status": status,
        "timestamp": time.time(),
        **extra
    }
    STATUS_FILE.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

def quaternion_yaw(q):
    w, x, y, z = [float(v) for v in q]
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z)
    )

def rotate_xy(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [
        float(v[0] * c - v[1] * s),
        float(v[0] * s + v[1] * c)
    ]

def make_yaw_quaternion(yaw):
    return [
        math.cos(yaw / 2.0),
        0.0,
        0.0,
        math.sin(yaw / 2.0)
    ]

class TrackGeometry:
    def __init__(self, payload):
        points = payload.get("points_xy", [])

        if len(points) < 3 or not payload.get("ordered", False):
            raise RuntimeError(
                "Track centreline must contain at least 3 ordered points."
            )

        self.points = np.asarray(points, dtype=np.float64)
        self.origin = np.asarray(
            payload.get("origin_xy", [0.0, 0.0]),
            dtype=np.float64
        )

        self.starts = self.points[:-1]
        self.vectors = self.points[1:] - self.points[:-1]

        self.length_sq = np.sum(
            self.vectors * self.vectors, axis=1
        ).clip(1.0e-10)

        self.lengths = np.sqrt(self.length_sq)

        self.tangent = self.vectors / self.lengths[:, None]

        self.prefix = np.concatenate((
            [0.0],
            np.cumsum(self.lengths)
        ))

        self.total_length = float(self.prefix[-1])

    def project(self, world_xy, near_index=None):
        # JSON points are relative to origin_xy.
        p = np.asarray(world_xy, dtype=np.float64) - self.origin

        count = len(self.vectors)

        if near_index is None:
            indices = np.arange(count)
        else:
            lo = max(0, int(near_index) - 100)
            hi = min(count, int(near_index) + 101)
            indices = np.arange(lo, hi)

        starts = self.starts[indices]
        vectors = self.vectors[indices]
        lengths_sq = self.length_sq[indices]

        rel = p[None, :] - starts

        t = np.sum(rel * vectors, axis=1) / lengths_sq
        t = np.clip(t, 0.0, 1.0)

        projections = starts + t[:, None] * vectors
        deltas = p[None, :] - projections

        distances = np.linalg.norm(deltas, axis=1)
        j = int(np.argmin(distances))

        segment = int(indices[j])
        closest = projections[j]
        tangent = self.tangent[segment]

        normal = np.array([-tangent[1], tangent[0]])
        signed_error = float(np.dot(p - closest, normal))

        yaw = math.atan2(float(tangent[1]), float(tangent[0]))

        progress = float(
            self.prefix[segment] + t[j] * self.lengths[segment]
        )

        return {
            "distance": float(distances[j]),
            "signed_error": signed_error,
            "progress": progress,
            "segment": segment,
            "closest": closest,
            "yaw": yaw,
            "total_length": self.total_length
        }

class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.pointer = 0
        self.size = 0

        self.states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        i = self.pointer

        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)

        self.pointer = (self.pointer + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)

        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx]
        )

def main():
    app = None
    robot = None
    wheel_ids = None
    timeline = None

    training_started = False

    try:
        log("========== LEATHERBACK DIRECT DQN ==========")
        log("[PYTHON] " + sys.executable)
        log("[USER SITE] " + str(site.ENABLE_USER_SITE))

        if site.ENABLE_USER_SITE:
            raise RuntimeError("Python user site must be disabled.")

        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.set_num_threads(8)
        np.random.seed(42)
        random.seed(42)
        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")

        log("[NUMPY] " + np.__version__)
        log("[TORCH] " + torch.__version__)
        log("[DEVICE] " + str(device))

        from isaacsim import SimulationApp

        app = SimulationApp({"headless": False})

        import omni.usd
        import omni.timeline

        from isaacsim.core.experimental.prims import (
            Articulation,
            RigidPrim
        )

        context = omni.usd.get_context()
        log("[SCENE] Opening saved Leatherback scene.")

        context.open_stage(str(SCENE))

        stage = None

        for _ in range(400):
            app.update()
            stage = context.get_stage()

            if stage is not None:
                if (
                    stage.GetPrimAtPath(
                        "/World/RobotPlacement/Leatherback"
                    ).IsValid()
                    and
                    stage.GetPrimAtPath(
                        "/World/TrackPlacement/LineTrack/BlackLine"
                    ).IsValid()
                ):
                    break

        if stage is None:
            raise RuntimeError("USD stage failed to load.")

        robot_path = "/World/RobotPlacement/Leatherback"
        chassis_path = robot_path + "/Rigid_Bodies/Chassis"

        if not stage.GetPrimAtPath(robot_path).IsValid():
            raise RuntimeError("Leatherback articulation not found.")

        if not stage.GetPrimAtPath(chassis_path).IsValid():
            raise RuntimeError("Leatherback chassis rigid body not found.")

        log("[SCENE] Robot and correct track paths verified.")

        # Load the exact exported centreline.
        payload = json.loads(
            CENTERLINE_FILE.read_text(encoding="utf-8")
        )

        track = TrackGeometry(payload)

        log("[TRACK] Points: " + str(len(track.points)))
        log("[TRACK] Length: %.3f m" % track.total_length)
        log("[TRACK] Origin: " + str(track.origin.tolist()))

        # Create wrappers before starting physics.
        robot = Articulation(robot_path)
        chassis = RigidPrim(chassis_path)

        dof_names = list(robot.dof_names)

        wheel_names = [
            "Wheel__Knuckle__Front_Left",
            "Wheel__Knuckle__Front_Right",
            "Wheel__Upright__Rear_Left",
            "Wheel__Upright__Rear_Right"
        ]

        steering_names = [
            "Knuckle__Upright__Front_Left",
            "Knuckle__Upright__Front_Right"
        ]

        missing = [
            name for name in wheel_names + steering_names
            if name not in dof_names
        ]

        if missing:
            raise RuntimeError("Missing DOFs: " + str(missing))

        wheel_ids = [dof_names.index(n) for n in wheel_names]
        steer_ids = [dof_names.index(n) for n in steering_names]

        log("[DOFS] Wheels: " + str(wheel_ids))
        log("[DOFS] Steering: " + str(steer_ids))

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()

        for _ in range(30):
            app.update()

        if not timeline.is_playing():
            raise RuntimeError("Simulation timeline did not start.")

        log("[PHYSICS] Timeline playing.")

        # Wheel velocity control and steering position control.
        robot.switch_dof_control_mode(
            "velocity", dof_indices=wheel_ids
        )
        robot.switch_dof_control_mode(
            "position", dof_indices=steer_ids
        )

        robot.set_dof_velocity_targets(
            [0.0] * 4, dof_indices=wheel_ids
        )

        # Validate that the front steering joints actually respond.
        steering_before = np.asarray(
            robot.get_dof_positions(dof_indices=steer_ids)
        ).reshape(-1)

        robot.set_dof_position_targets(
            [0.04, 0.04], dof_indices=steer_ids
        )

        for _ in range(60):
            app.update()

        steering_after = np.asarray(
            robot.get_dof_positions(dof_indices=steer_ids)
        ).reshape(-1)

        steering_change = np.abs(
            steering_after - steering_before
        )

        log("[STEERING TEST] Before: " + str(steering_before.tolist()))
        log("[STEERING TEST] After: " + str(steering_after.tolist()))
        log("[STEERING TEST] Change: " + str(steering_change.tolist()))

        robot.set_dof_position_targets(
            [0.0, 0.0], dof_indices=steer_ids
        )

        for _ in range(30):
            app.update()

        if float(np.max(steering_change)) < 0.01:
            raise RuntimeError(
                "Steering joints did not respond to position targets. "
                "Training stopped to avoid wasting timesteps."
            )

        log("[STEERING] Both steering channels responding.")

        # Read actual root and chassis world transforms.
        root_pos, root_quat = robot.get_world_poses()
        body_pos, body_quat = chassis.get_world_poses()

        root_pos = np.asarray(root_pos).reshape(-1, 3)[0]
        root_quat = np.asarray(root_quat).reshape(-1, 4)[0]

        body_pos = np.asarray(body_pos).reshape(-1, 3)[0]
        body_quat = np.asarray(body_quat).reshape(-1, 4)[0]

        root_yaw = quaternion_yaw(root_quat)

        # Find the closest centreline point to the current chassis.
        initial_projection = track.project(body_pos[:2])

        # Preserve the chassis offset relative to the articulation root.
        body_offset_world = body_pos[:2] - root_pos[:2]
        body_offset_local = rotate_xy(
            body_offset_world, -root_yaw
        )

        start_yaw = initial_projection["yaw"]

        target_chassis_xy = (
            initial_projection["closest"] + track.origin
        )

        new_root_xy = (
            target_chassis_xy
            - np.asarray(
                rotate_xy(body_offset_local, start_yaw)
            )
        )

        START_ROOT_POS = [
            float(new_root_xy[0]),
            float(new_root_xy[1]),
            float(root_pos[2])
        ]

        START_ROOT_QUAT = make_yaw_quaternion(start_yaw)

        log(
            "[START ALIGNMENT] Initial line distance: %.3f m"
            % initial_projection["distance"]
        )
        log(
            "[START ALIGNMENT] Initial progress: %.3f m"
            % initial_projection["progress"]
        )

        # Initialize the car on its closest point on the actual centreline.
        robot.set_world_poses(
            positions=[START_ROOT_POS],
            orientations=[START_ROOT_QUAT]
        )

        robot.set_dof_positions(
            [0.0, 0.0], dof_indices=steer_ids
        )
        robot.set_dof_velocities(
            [0.0] * 4, dof_indices=wheel_ids
        )

        try:
            chassis.set_velocities(
                linear_velocities=[[0.0, 0.0, 0.0]],
                angular_velocities=[[0.0, 0.0, 0.0]]
            )
        except Exception as exc:
            log("[RESET VELOCITY WARNING] " + str(exc))

        for _ in range(15):
            app.update()

        # Verify the aligned starting position.
        p, q = chassis.get_world_poses()
        p = np.asarray(p).reshape(-1, 3)[0]

        start_projection = track.project(p[:2])

        log(
            "[START] Actual chassis line distance: %.3f m"
            % start_projection["distance"]
        )

        if start_projection["distance"] > 0.40:
            raise RuntimeError(
                "Chassis could not be aligned with the track centreline. "
                "Check that track_centerline.json belongs to this USD scene."
            )

        # Set fixed forward speed.
        wheel_speed = FORWARD_SPEED / WHEEL_RADIUS

        applied_steering_norm = 0.0

        def apply_action(action_id):
            nonlocal applied_steering_norm

            desired_norm = STEERING_BINS[int(action_id)]

            control_dt = FRAMES_PER_ACTION * SIM_DT
            max_norm_delta = (
                MAX_STEER_RATE * control_dt / MAX_STEERING
            )

            # Limit steering target movement instead of jumping
            # between full-left and full-right commands.
            applied_steering_norm += float(np.clip(
                desired_norm - applied_steering_norm,
                -max_norm_delta,
                max_norm_delta
            ))

            normalized = applied_steering_norm
            delta = normalized * MAX_STEERING

            tan_delta = math.tan(delta)
            half_track = TRACK_WIDTH / 2.0

            left_den = WHEEL_BASE - half_track * tan_delta
            right_den = WHEEL_BASE + half_track * tan_delta

            left_angle = math.atan2(
                WHEEL_BASE * tan_delta, left_den
            )
            right_angle = math.atan2(
                WHEEL_BASE * tan_delta, right_den
            )

            robot.set_dof_velocity_targets(
                [wheel_speed] * 4,
                dof_indices=wheel_ids
            )

            robot.set_dof_position_targets(
                [left_angle, right_angle],
                dof_indices=steer_ids
            )

        def read_state(previous_segment=None):
            positions, orientations = chassis.get_world_poses()

            positions = np.asarray(positions).reshape(-1, 3)
            orientations = np.asarray(orientations).reshape(-1, 4)

            linear, angular = chassis.get_velocities()

            linear = np.asarray(linear).reshape(-1, 3)[0]
            angular = np.asarray(angular).reshape(-1, 3)[0]

            position = positions[0]
            yaw = quaternion_yaw(orientations[0])

            projection = track.project(
                position[:2],
                near_index=previous_segment
            )

            forward_speed = (
                linear[0] * math.cos(yaw)
                + linear[1] * math.sin(yaw)
            )

            yaw_rate = float(angular[2])
            heading_error = (
                yaw - projection["yaw"] + math.pi
            ) % (2.0 * math.pi) - math.pi

            obs = np.array([
                np.clip(projection["signed_error"], -2.0, 2.0),
                math.sin(heading_error),
                math.cos(heading_error),
                np.clip(forward_speed, -5.0, 5.0),
                np.clip(yaw_rate, -8.0, 8.0)
            ], dtype=np.float32)

            return obs, projection, position

        # DQN network.
        class QNetwork(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(5, 128),
                    nn.ReLU(),
                    nn.Linear(128, 128),
                    nn.ReLU(),
                    nn.Linear(128, 5)
                )

            def forward(self, x):
                return self.layers(x)

        online = QNetwork().to(device)
        target = QNetwork().to(device)
        target.load_state_dict(online.state_dict())
        target.eval()

        optimizer = torch.optim.Adam(
            online.parameters(), lr=LEARNING_RATE
        )

        replay = ReplayBuffer(BUFFER_SIZE, 5)
        rng = np.random.default_rng(42)

        def select_action(state, epsilon):
            if rng.random() < epsilon:
                return int(rng.integers(0, 5))

            with torch.no_grad():
                tensor = torch.as_tensor(
                    state, dtype=torch.float32, device=device
                ).unsqueeze(0)

                return int(online(tensor).argmax(dim=1).item())

        # Reset the physical car to the same aligned start position.
        def reset_car():
            nonlocal applied_steering_norm
            applied_steering_norm = 0.0

            robot.set_world_poses(
                positions=[START_ROOT_POS],
                orientations=[START_ROOT_QUAT]
            )

            robot.set_dof_positions(
                [0.0, 0.0], dof_indices=steer_ids
            )
            robot.set_dof_velocities(
                [0.0] * 4, dof_indices=wheel_ids
            )

            try:
                chassis.set_velocities(
                    linear_velocities=[[0.0, 0.0, 0.0]],
                    angular_velocities=[[0.0, 0.0, 0.0]]
                )
            except Exception:
                pass

            robot.set_dof_velocity_targets(
                [wheel_speed] * 4,
                dof_indices=wheel_ids
            )

            robot.set_dof_position_targets(
                [0.0, 0.0], dof_indices=steer_ids
            )

            for _ in range(6):
                app.update()

            obs, projection, _ = read_state(None)

            return obs, projection

        state, projection = reset_car()

        previous_progress = projection["progress"]
        previous_segment = projection["segment"]

        episode_return = 0.0
        episode_steps = 0
        episode_count = 0
        best_episode_return = -float("inf")

        recent_returns = []

        training_started = True

        log("==============================================")
        log("[DQN] ACTUAL TRAINING STARTED")
        log("[DQN] Algorithm: Deep Q-Network")
        log("[DQN] Actions: " + str(STEERING_BINS))
        log("[DQN] Observation dimension: 5")
        log("[DQN] Forward speed: %.2f m/s" % FORWARD_SPEED)
        log("[DQN] Target episodes: " + str(TOTAL_EPISODES))
        log("[DQN] Safety timestep cap: " + str(TOTAL_STEPS))
        log("[DQN] Steering rate limit: %.2f rad/s" % MAX_STEER_RATE)
        log("[DQN] Maximum steering: %.2f rad" % MAX_STEERING)
        log("[DQN] Device: " + str(device))
        log("==============================================")

        write_status(
            "training",
            timesteps=0,
            total_timesteps=TOTAL_STEPS,
            episodes=0,
            total_episodes=TOTAL_EPISODES,
            device=str(device),
            actions=STEERING_BINS,
            track_length=track.total_length
        )

        for step in range(1, TOTAL_STEPS + 1):

            if not app.is_running():
                log("[STOP] Isaac Sim window was closed.")
                break

            # Linear epsilon decay, first 25% of training.
            decay_steps = int(TOTAL_STEPS * EXPLORATION_FRACTION)

            fraction = min(step / max(decay_steps, 1), 1.0)

            epsilon = (
                1.0 - fraction
            ) * (1.0 - EXPLORATION_FINAL) + EXPLORATION_FINAL

            action = select_action(state, epsilon)

            previous_steering_norm = applied_steering_norm

            # Apply smoothed DQN steering.
            apply_action(action)

            steering_change = abs(
                applied_steering_norm - previous_steering_norm
            )

            for _ in range(FRAMES_PER_ACTION):
                app.update()

                if not app.is_running():
                    break

            if not app.is_running():
                break

            next_state, next_projection, position = read_state(
                previous_segment
            )

            delta_progress = (
                next_projection["progress"] - previous_progress
            )

            # Reward design follows the existing project scaffold.
            on_line_reward = (
                1.0
                if next_projection["distance"] <= LINE_HALF_WIDTH
                else 0.0
            )

            progress_reward = (
                max(0.0, min(delta_progress, 0.05)) * 2.0
            )

            reward = (
                on_line_reward
                + progress_reward
                - 0.01 * abs(applied_steering_norm)
                - 0.05 * steering_change
            )

            reached_finish = (
                next_projection["progress"]
                >= track.total_length - FINISH_TOLERANCE
            )

            off_track = (
                next_projection["distance"] > OFF_TRACK_DISTANCE
            )

            fallen = (
                float(position[2]) < -0.10
                or float(position[2]) > 1.0
            )

            episode_steps += 1

            timeout = episode_steps >= MAX_EPISODE_STEPS
            done = reached_finish or off_track or fallen or timeout

            if reached_finish:
                reward += 100.0

            replay.add(
                state,
                action,
                reward,
                next_state,
                done
            )

            episode_return += reward

            state = next_state
            previous_progress = next_projection["progress"]
            previous_segment = next_projection["segment"]

            # DQN optimization.
            if replay.size >= LEARNING_STARTS and step % TRAIN_FREQ == 0:

                batch = replay.sample(BATCH_SIZE)

                states = torch.as_tensor(
                    batch[0], dtype=torch.float32, device=device
                )
                actions = torch.as_tensor(
                    batch[1], dtype=torch.long, device=device
                )
                rewards = torch.as_tensor(
                    batch[2], dtype=torch.float32, device=device
                )
                next_states = torch.as_tensor(
                    batch[3], dtype=torch.float32, device=device
                )
                dones = torch.as_tensor(
                    batch[4], dtype=torch.float32, device=device
                )

                current_q = online(states).gather(
                    1, actions.unsqueeze(1)
                ).squeeze(1)

                with torch.no_grad():
                    next_q = target(next_states).max(dim=1).values

                    target_q = (
                        rewards
                        + GAMMA * (1.0 - dones) * next_q
                    )

                loss = F.smooth_l1_loss(current_q, target_q)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    online.parameters(), 10.0
                )

                optimizer.step()

            if step % TARGET_UPDATE == 0:
                target.load_state_dict(online.state_dict())

            # Episode end.
            if done:
                episode_count += 1

                recent_returns.append(episode_return)
                recent_returns = recent_returns[-20:]

                avg_return = float(np.mean(recent_returns))

                if episode_return > best_episode_return:
                    best_episode_return = episode_return

                log(
                    "[EPISODE %d] Steps=%d Reward=%.3f "
                    "Avg20=%.3f Progress=%.2f/%.2f "
                    "Distance=%.3f Finish=%s"
                    % (
                        episode_count,
                        episode_steps,
                        episode_return,
                        avg_return,
                        next_projection["progress"],
                        track.total_length,
                        next_projection["distance"],
                        reached_finish
                    )
                )

                state, projection = reset_car()

                previous_progress = projection["progress"]
                previous_segment = projection["segment"]

                episode_return = 0.0
                episode_steps = 0

                if episode_count >= TOTAL_EPISODES:
                    log("[DQN] All 3000 episodes completed.")
                    break

            if step % LOG_EVERY == 0:
                log(
                    "[DQN] step=%d | episodes=%d/%d | epsilon=%.3f | "
                    "line_dist=%.3f m | progress=%.2f m | "
                    "reward=%.3f | replay=%d"
                    % (
                        step,
                        episode_count,
                        TOTAL_EPISODES,
                        epsilon,
                        next_projection["distance"],
                        next_projection["progress"],
                        reward,
                        replay.size
                    )
                )

            if step % 1000 == 0:
                write_status(
                    "training",
                    timesteps=step,
                    total_timesteps=TOTAL_STEPS,
                    episodes=episode_count,
                    total_episodes=TOTAL_EPISODES,
                    epsilon=epsilon,
                    average_return=float(np.mean(recent_returns))
                    if recent_returns else 0.0,
                    best_episode_return=best_episode_return,
                    device=str(device)
                )

            if step % SAVE_EVERY == 0:
                save_data = {
                    "policy": online.state_dict(),
                    "target": target.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "timesteps": step,
                    "episodes": episode_count,
                    "steering_bins": STEERING_BINS,
                    "observation_dim": 5
                }

                checkpoint = LOG_DIR / (
                    "checkpoint_%06d.pt" % step
                )

                torch.save(save_data, checkpoint)
                torch.save(save_data, FINAL_MODEL)

                log("[CHECKPOINT] Saved: " + str(checkpoint))

        # Save the latest model even when training is interrupted.
        torch.save({
            "policy": online.state_dict(),
            "target": target.state_dict(),
            "optimizer": optimizer.state_dict(),
            "timesteps": min(step, TOTAL_STEPS),
            "episodes": episode_count,
            "steering_bins": STEERING_BINS,
            "observation_dim": 5
        }, FINAL_MODEL)

        final_status = (
            "finished"
            if episode_count >= TOTAL_EPISODES
            else "stopped_before_target"
        )

        write_status(
            final_status,
            timesteps=min(step, TOTAL_STEPS),
            total_timesteps=TOTAL_STEPS,
            episodes=episode_count,
            total_episodes=TOTAL_EPISODES,
            model=str(FINAL_MODEL),
            device=str(device)
        )

        log("[FINISHED] DQN model saved: " + str(FINAL_MODEL))

        try:
            robot.set_dof_velocity_targets(
                [0.0] * 4, dof_indices=wheel_ids
            )
            robot.set_dof_position_targets(
                [0.0, 0.0], dof_indices=steer_ids
            )
        except Exception:
            pass

    except KeyboardInterrupt:
        log("[INTERRUPTED] Keyboard interrupt received.")
        write_status("interrupted")

    except Exception:
        error = traceback.format_exc()
        log("[FATAL ERROR]\n" + error)
        write_status("failed", error=error)

        if robot is not None and wheel_ids is not None:
            try:
                robot.set_dof_velocity_targets(
                    [0.0] * 4, dof_indices=wheel_ids
                )
            except Exception:
                pass

    finally:
        log("[APP] Closing training application.")
        if app is not None:
            try:
                app.close()
            except Exception:
                pass

if __name__ == "__main__":
    # Import numerical packages only after Kit starts inside main().
    import numpy as np
    main()