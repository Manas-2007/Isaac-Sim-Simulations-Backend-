import os, sys, site, json, math, time, random, csv
import traceback, signal, zipfile, html
from pathlib import Path

os.environ["PYTHONNOUSERSITE"] = "1"

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
SCENE = ROOT / "assets" / "Leatherback_LineTrack_Scene.usd"
CENTERLINE_FILE = ROOT / "assets" / "track_centerline.json"

OUT = Path(os.environ["LEATHERBACK_RUN_DIR"])
ARCHIVE = Path(os.environ["LEATHERBACK_ARCHIVE"])

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "graphs").mkdir(exist_ok=True)
(OUT / "models").mkdir(exist_ok=True)

LOG = OUT / "training.log"
STATUS = OUT / "training_status.json"
EPISODE_CSV = OUT / "episode_metrics.csv"
STEP_CSV = OUT / "step_metrics_sampled.csv"
CONFIG_FILE = OUT / "training_config.json"
SUMMARY_FILE = OUT / "summary.json"
README_FILE = OUT / "README_RESULTS.txt"

# ---------------------------------------------------------
# TRAINING CONFIGURATION
# ---------------------------------------------------------

TOTAL_EPISODES = 5000
MAX_EPISODE_STEPS = 2700
TOTAL_STEPS = TOTAL_EPISODES * MAX_EPISODE_STEPS

FRAMES_PER_ACTION = 8
SIM_DT = 1.0 / 120.0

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
BUFFER_SIZE = 200_000
LEARNING_STARTS = 5000
BATCH_SIZE = 256
TRAIN_FREQ = 4
TARGET_UPDATE = 2000

EXPLORATION_FRACTION = 0.03
EXPLORATION_FINAL = 0.05

SAVE_EVERY_STEPS = 25000
BUNDLE_EVERY_EPISODES = 100
LOG_EVERY_STEPS = 250
STEP_SAMPLE_EVERY = 10

STOP_REQUESTED = False
STOP_REASON = "unknown"

def request_stop(signum, frame):
    global STOP_REQUESTED, STOP_REASON
    STOP_REQUESTED = True
    STOP_REASON = "user_cancelled"
    print(
        "\n[STOP REQUESTED] Gracefully stopping and saving "
        "CSV, graphs, checkpoint and ZIP...",
        flush=True
    )

signal.signal(signal.SIGINT, request_stop)

if hasattr(signal, "SIGBREAK"):
    signal.signal(signal.SIGBREAK, request_stop)

def log(message):
    message = str(message)
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")
        f.flush()

def write_status(value, **extra):
    data = {
        "status": value,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra
    }
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, STATUS)

# ---------------------------------------------------------
# TRACK GEOMETRY
# ---------------------------------------------------------

class TrackGeometry:
    def __init__(self, payload, np):
        self.np = np
        self.points = np.asarray(payload["points_xy"], dtype=np.float64)
        self.origin = np.asarray(
            payload.get("origin_xy", [0.0, 0.0]), dtype=np.float64
        )

        if len(self.points) < 3 or not payload.get("ordered", False):
            raise RuntimeError("Centreline requires at least 3 ordered points.")

        self.starts = self.points[:-1]
        self.vectors = self.points[1:] - self.points[:-1]
        self.length_sq = np.sum(self.vectors ** 2, axis=1).clip(1e-10)
        self.lengths = np.sqrt(self.length_sq)
        self.tangent = self.vectors / self.lengths[:, None]
        self.prefix = np.concatenate(([0.0], np.cumsum(self.lengths)))
        self.total_length = float(self.prefix[-1])

    def project(self, world_xy, near_index=None):
        np = self.np
        p = np.asarray(world_xy, dtype=np.float64) - self.origin

        if near_index is None:
            indices = np.arange(len(self.vectors))
        else:
            lo = max(0, int(near_index) - 100)
            hi = min(len(self.vectors), int(near_index) + 101)
            indices = np.arange(lo, hi)

        starts = self.starts[indices]
        vectors = self.vectors[indices]
        lengths_sq = self.length_sq[indices]

        rel = p[None, :] - starts
        t = np.sum(rel * vectors, axis=1) / lengths_sq
        t = np.clip(t, 0.0, 1.0)

        projections = starts + t[:, None] * vectors
        distances = np.linalg.norm(p[None, :] - projections, axis=1)

        j = int(np.argmin(distances))
        segment = int(indices[j])
        closest = projections[j]
        tangent = self.tangent[segment]

        normal = np.array([-tangent[1], tangent[0]])
        signed_error = float(np.dot(p - closest, normal))

        tangent_yaw = math.atan2(float(tangent[1]), float(tangent[0]))
        progress = float(
            self.prefix[segment] + t[j] * self.lengths[segment]
        )

        return {
            "distance": float(distances[j]),
            "signed_error": signed_error,
            "progress": progress,
            "segment": segment,
            "closest": closest,
            "yaw": tangent_yaw,
            "total_length": self.total_length
        }

def quaternion_yaw(q):
    w, x, y, z = [float(v) for v in q]
    return math.atan2(
        2 * (w * z + x * y),
        1 - 2 * (y * y + z * z)
    )

def rotate_xy(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [v[0] * c - v[1] * s, v[0] * s + v[1] * c]

def make_yaw_quaternion(yaw):
    return [
        math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
    ]

# ---------------------------------------------------------
# REPLAY BUFFER
# ---------------------------------------------------------

class ReplayBuffer:
    def __init__(self, capacity, state_dim, np):
        self.capacity = capacity
        self.np = np
        self.pointer = 0
        self.size = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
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
        idx = self.np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idx], self.actions[idx], self.rewards[idx],
            self.next_states[idx], self.dones[idx]
        )

# ---------------------------------------------------------
# SVG GRAPH GENERATOR (NO EXTRA PIP INSTALLATION NEEDED)
# ---------------------------------------------------------

def make_graph(filename, title, ylabel, datasets, xlabel="Episode"):
    W, H = 1200, 650
    left, right, top, bottom = 100, 45, 85, 90
    pw = W - left - right
    ph = H - top - bottom

    all_values = [
        float(v)
        for _, values, _ in datasets
        for v in values
        if math.isfinite(float(v))
    ]

    if not all_values:
        ymin, ymax = 0.0, 1.0
    else:
        ymin = min(all_values)
        ymax = max(all_values)
        if abs(ymax - ymin) < 1e-9:
            ymin -= 1.0
            ymax += 1.0
        pad = (ymax - ymin) * 0.08
        ymin -= pad
        ymax += pad

    def sx(i, n):
        return left + (i / max(n - 1, 1)) * pw

    def sy(v):
        return top + (ymax - v) / (ymax - ymin) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{W/2}" y="42" text-anchor="middle" font-size="27" font-family="Arial" font-weight="bold">{html.escape(title)}</text>'
    ]

    for k in range(6):
        val = ymin + (ymax - ymin) * k / 5
        y = sy(val)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="#dddddd"/>'
        )
        parts.append(
            f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-size="14" font-family="Arial">{val:.3g}</text>'
        )

    parts += [
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{H-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{H-bottom}" x2="{W-right}" y2="{H-bottom}" stroke="#333"/>',
        f'<text x="{W/2}" y="{H-25}" text-anchor="middle" font-size="18" font-family="Arial">{html.escape(xlabel)}</text>',
        f'<text x="25" y="{H/2}" transform="rotate(-90 25 {H/2})" text-anchor="middle" font-size="18" font-family="Arial">{html.escape(ylabel)}</text>'
    ]

    legend_x = left + 15
    for label, values, color in datasets:
        n = len(values)
        if n:
            stride = max(1, math.ceil(n / 2500))
            pts = []
            for i in range(0, n, stride):
                pts.append(f"{sx(i,n):.1f},{sy(float(values[i])):.1f}")
            if (n - 1) % stride:
                pts.append(f"{sx(n-1,n):.1f},{sy(float(values[-1])):.1f}")

            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{" ".join(pts)}"/>'
            )

        parts.append(
            f'<line x1="{legend_x}" y1="66" x2="{legend_x+35}" y2="66" stroke="{color}" stroke-width="4"/>'
        )
        parts.append(
            f'<text x="{legend_x+42}" y="71" font-size="15" font-family="Arial">{html.escape(label)}</text>'
        )
        legend_x += 240

    parts.append("</svg>")

    (OUT / "graphs" / filename).write_text(
        "\n".join(parts), encoding="utf-8"
    )

def create_graphs():
    if not EPISODE_CSV.exists():
        return

    rows = []
    with EPISODE_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return

    def values(key):
        out = []
        for r in rows:
            try:
                out.append(float(r[key]))
            except Exception:
                out.append(0.0)
        return out

    make_graph(
        "reward_curve.svg",
        "DQN Episode Reward",
        "Reward",
        [
            ("Episode reward", values("reward"), "#2563eb"),
            ("Rolling average 20", values("avg_reward_20"), "#dc2626")
        ]
    )

    make_graph(
        "track_progress.svg",
        "Track Progress per Episode",
        "Progress (metres)",
        [("Progress", values("progress_m"), "#16a34a")]
    )

    make_graph(
        "line_distance.svg",
        "Final Line Distance per Episode",
        "Distance (metres)",
        [("Line distance", values("line_distance_m"), "#9333ea")]
    )

    make_graph(
        "completion_rate.svg",
        "Rolling Completion Rate (100 Episodes)",
        "Success (%)",
        [("Completion rate", values("completion_rate_100"), "#ea580c")]
    )

    make_graph(
        "epsilon_decay.svg",
        "DQN Exploration Decay",
        "Epsilon",
        [("Epsilon", values("epsilon"), "#0891b2")]
    )

# ---------------------------------------------------------
# EXPORT CSV, GRAPHS, MODEL AND ZIP
# ---------------------------------------------------------

def export_bundle(
    reason, status_text, global_step, episode_count,
    online, target, optimizer, torch, device,
    step_file, episode_file, best_reward, success_count,
    episode_return, episode_steps, last_projection, epsilon
):
    log("[EXPORT] Preparing training report...")

    for f in (step_file, episode_file):
        if f is not None:
            f.flush()

    # Save model checkpoint.
    if online is not None:
        checkpoint = {
            "policy": online.state_dict(),
            "target": target.state_dict() if target is not None else None,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "global_step": global_step,
            "completed_episodes": episode_count,
            "target_episodes": TOTAL_EPISODES,
            "steering_bins": STEERING_BINS,
            "observation_dim": 5,
            "stop_reason": reason
        }

        torch.save(checkpoint, OUT / "models" / "latest_checkpoint.pt")

        if status_text in ("completed", "stopped_before_target"):
            torch.save(checkpoint, OUT / "models" / "final_dqn.pt")

    create_graphs()

    rows = []
    if EPISODE_CSV.exists():
        with EPISODE_CSV.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    finishes = sum(
        1 for r in rows
        if r.get("finish", "").lower() == "true"
    )

    complete_rows = [
        r for r in rows
        if r.get("episode_status") == "complete"
    ]

    returns = []
    for r in complete_rows:
        try:
            returns.append(float(r["reward"]))
        except Exception:
            pass

    summary = {
        "algorithm": "Deep Q-Network",
        "status": status_text,
        "stop_reason": reason,
        "completed_episodes": episode_count,
        "target_episodes": TOTAL_EPISODES,
        "global_timesteps": global_step,
        "maximum_timestep_cap": TOTAL_STEPS,
        "finished_track_episodes": finishes,
        "success_rate_percent": (
            100.0 * finishes / max(episode_count, 1)
        ),
        "best_episode_reward": best_reward,
        "mean_episode_reward": (
            sum(returns) / len(returns) if returns else 0.0
        ),
        "last_episode_partial_steps": episode_steps,
        "epsilon_at_stop": epsilon,
        "device": str(device),
        "archive_created_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    write_status(
        status_text,
        timesteps=global_step,
        completed_episodes=episode_count,
        target_episodes=TOTAL_EPISODES,
        archive=str(ARCHIVE),
        stop_reason=reason,
        success_rate_percent=summary["success_rate_percent"]
    )

    # Atomic ZIP creation: the previous partial ZIP remains valid
    # if packaging is interrupted.
    tmp_archive = ARCHIVE.with_name(ARCHIVE.name + ".tmp")

    with zipfile.ZipFile(
        tmp_archive, "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as z:
        for path in OUT.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(OUT))

        if CENTERLINE_FILE.is_file():
            z.write(
                CENTERLINE_FILE,
                "source/track_centerline.json"
            )

    os.replace(tmp_archive, ARCHIVE)

    log("[EXPORT] ZIP updated: " + str(ARCHIVE))
    log(
        "[EXPORT] Episodes: %d/%d | Steps: %d | "
        "Finishes: %d | Success rate: %.2f%%"
        % (
            episode_count, TOTAL_EPISODES, global_step,
            finishes, summary["success_rate_percent"]
        )
    )

# ---------------------------------------------------------
# MAIN TRAINING PROCESS
# ---------------------------------------------------------

def main():
    global STOP_REQUESTED, STOP_REASON

    app = None
    robot = None
    wheel_ids = None
    steer_ids = None

    online = None
    target = None
    optimizer = None
    torch = None
    np = None
    device = "not initialized"

    step_file = None
    episode_file = None
    step_writer = None
    episode_writer = None

    global_step = 0
    episode_count = 0
    episode_steps = 0
    episode_return = 0.0
    epsilon = 1.0
    best_reward = -float("inf")
    success_count = 0
    recent_returns = []
    recent_finishes = []
    last_projection = None
    previous_progress = 0.0
    previous_segment = None
    applied_steering_norm = 0.0
    episode_start_time = time.time()
    partial_row_written = False

    episode_fields = [
        "episode", "global_step", "episode_steps", "reward",
        "avg_reward_20", "progress_m", "line_distance_m",
        "finish", "off_track", "epsilon", "duration_sec",
        "episode_status", "completion_rate_100"
    ]

    step_fields = [
        "global_step", "episode", "episode_step", "epsilon",
        "action_id", "steering_action", "reward",
        "on_line_reward", "progress_reward",
        "line_distance_m", "progress_m",
        "forward_speed_mps", "yaw_rate_rad_s", "done"
    ]

    try:
        LOG.write_text("", encoding="utf-8")

        CONFIG_FILE.write_text(
            json.dumps({
                "algorithm": "DQN",
                "target_episodes": TOTAL_EPISODES,
                "maximum_timesteps": TOTAL_STEPS,
                "max_episode_steps": MAX_EPISODE_STEPS,
                "frames_per_action": FRAMES_PER_ACTION,
                "forward_speed_mps": FORWARD_SPEED,
                "max_steering_rad": MAX_STEERING,
                "steering_rate_rad_s": MAX_STEER_RATE,
                "steering_actions": STEERING_BINS,
                "learning_rate": LEARNING_RATE,
                "gamma": GAMMA,
                "batch_size": BATCH_SIZE,
                "learning_starts": LEARNING_STARTS,
                "target_update": TARGET_UPDATE,
                "exploration_final_epsilon": EXPLORATION_FINAL,
                "seed": 42,
                "observations": [
                    "lateral_error",
                    "sin_heading_error",
                    "cos_heading_error",
                    "forward_speed",
                    "yaw_rate"
                ],
                "step_csv_sampling_interval": STEP_SAMPLE_EVERY
            }, indent=2),
            encoding="utf-8"
        )

        README_FILE.write_text(
            "LEATHERBACK DQN TRAINING REPORT\n"
            "================================\n\n"
            "episode_metrics.csv: one row per completed episode; a partial row "
            "is included when stopped mid-episode.\n\n"
            "step_metrics_sampled.csv: state/action/reward records sampled "
            "every 10 action steps and at episode endings.\n\n"
            "graphs/: vector SVG learning curves.\n\n"
            "models/latest_checkpoint.pt: latest saved DQN checkpoint.\n"
            "models/final_dqn.pt: final or interrupted model snapshot.\n\n"
            "To stop safely, press Ctrl+C once in the training terminal. "
            "Wait for the final ZIP export message.\n",
            encoding="utf-8"
        )

        episode_file = EPISODE_CSV.open(
            "w", newline="", encoding="utf-8"
        )
        step_file = STEP_CSV.open(
            "w", newline="", encoding="utf-8"
        )

        episode_writer = csv.DictWriter(
            episode_file, fieldnames=episode_fields
        )
        step_writer = csv.DictWriter(
            step_file, fieldnames=step_fields
        )

        episode_writer.writeheader()
        step_writer.writeheader()

        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.set_num_threads(8)
        np.random.seed(42)
        random.seed(42)
        torch.manual_seed(42)

        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        from isaacsim import SimulationApp

        log("========== LEATHERBACK DQN 5000 EPISODES ==========")
        log("[PYTHON] " + sys.executable)
        log("[NUMPY] " + np.__version__)
        log("[TORCH] " + torch.__version__)
        log("[DEVICE] " + str(device))
        log("[USER SITE] " + str(site.ENABLE_USER_SITE))

        app = SimulationApp({"headless": False})

        import omni.usd
        import omni.timeline

        from isaacsim.core.experimental.prims import (
            Articulation, RigidPrim
        )

        context = omni.usd.get_context()
        log("[SCENE] Loading the saved Leatherback USD...")
        context.open_stage(str(SCENE))

        robot_path = "/World/RobotPlacement/Leatherback"
        chassis_path = robot_path + "/Rigid_Bodies/Chassis"
        track_path = "/World/TrackPlacement/LineTrack/BlackLine"

        stage = None

        for _ in range(400):
            app.update()
            stage = context.get_stage()

            if (
                stage is not None
                and stage.GetPrimAtPath(robot_path).IsValid()
                and stage.GetPrimAtPath(track_path).IsValid()
            ):
                break

        if stage is None:
            raise RuntimeError("USD scene could not be loaded.")

        if not stage.GetPrimAtPath(chassis_path).IsValid():
            raise RuntimeError("Chassis rigid-body prim missing.")

        payload = json.loads(
            CENTERLINE_FILE.read_text(encoding="utf-8")
        )
        track = TrackGeometry(payload, np)

        log("[SCENE] Robot and track verified.")
        log("[TRACK] Points: %d | Length: %.3f m" %
            (len(track.points), track.total_length))

        robot = Articulation(robot_path)
        chassis = RigidPrim(chassis_path)
        names = list(robot.dof_names)

        wheel_names = [
            "Wheel__Knuckle__Front_Left",
            "Wheel__Knuckle__Front_Right",
            "Wheel__Upright__Rear_Left",
            "Wheel__Upright__Rear_Right"
        ]

        steer_names = [
            "Knuckle__Upright__Front_Left",
            "Knuckle__Upright__Front_Right"
        ]

        missing = [
            x for x in wheel_names + steer_names if x not in names
        ]
        if missing:
            raise RuntimeError("Missing articulation DOFs: " + str(missing))

        wheel_ids = [names.index(x) for x in wheel_names]
        steer_ids = [names.index(x) for x in steer_names]

        log("[DOFS] Wheel IDs: " + str(wheel_ids))
        log("[DOFS] Steering IDs: " + str(steer_ids))

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()

        for _ in range(30):
            app.update()

        if not timeline.is_playing():
            raise RuntimeError("Physics timeline did not start.")

        robot.switch_dof_control_mode(
            "velocity", dof_indices=wheel_ids
        )
        robot.switch_dof_control_mode(
            "position", dof_indices=steer_ids
        )

        # Steering response check.
        before = np.asarray(
            robot.get_dof_positions(dof_indices=steer_ids)
        ).reshape(-1)

        robot.set_dof_position_targets(
            [0.04, 0.04], dof_indices=steer_ids
        )

        for _ in range(60):
            app.update()

        after = np.asarray(
            robot.get_dof_positions(dof_indices=steer_ids)
        ).reshape(-1)

        if float(np.max(np.abs(after - before))) < 0.01:
            raise RuntimeError("Steering validation failed.")

        robot.set_dof_position_targets(
            [0.0, 0.0], dof_indices=steer_ids
        )

        for _ in range(30):
            app.update()

        log("[STEERING] Both steering channels responding.")

        # Align actual chassis with the first nearest centreline point.
        root_pos, root_quat = robot.get_world_poses()
        body_pos, body_quat = chassis.get_world_poses()

        root_pos = np.asarray(root_pos).reshape(-1, 3)[0]
        root_quat = np.asarray(root_quat).reshape(-1, 4)[0]
        body_pos = np.asarray(body_pos).reshape(-1, 3)[0]

        root_yaw = quaternion_yaw(root_quat)
        initial = track.project(body_pos[:2])

        body_offset = rotate_xy(
            body_pos[:2] - root_pos[:2], -root_yaw
        )

        start_yaw = initial["yaw"]
        target_xy = initial["closest"] + track.origin
        root_xy = target_xy - np.asarray(
            rotate_xy(body_offset, start_yaw)
        )

        START_POS = [
            float(root_xy[0]),
            float(root_xy[1]),
            float(root_pos[2])
        ]
        START_QUAT = make_yaw_quaternion(start_yaw)

        robot.set_world_poses(
            positions=[START_POS],
            orientations=[START_QUAT]
        )

        robot.set_dof_positions(
            [0.0, 0.0], dof_indices=steer_ids
        )
        robot.set_dof_velocities(
            [0.0] * 4, dof_indices=wheel_ids
        )

        for _ in range(15):
            app.update()

        pos, _ = chassis.get_world_poses()
        pos = np.asarray(pos).reshape(-1, 3)[0]
        initial_projection = track.project(pos[:2])

        log("[START] Centreline distance: %.4f m" %
            initial_projection["distance"])

        if initial_projection["distance"] > 0.40:
            raise RuntimeError("Track and robot scene origins do not align.")

        wheel_speed = FORWARD_SPEED / WHEEL_RADIUS

        def apply_action(action_id):
            nonlocal applied_steering_norm

            desired = STEERING_BINS[int(action_id)]
            control_dt = FRAMES_PER_ACTION * SIM_DT

            max_delta = (
                MAX_STEER_RATE * control_dt / MAX_STEERING
            )

            applied_steering_norm += float(np.clip(
                desired - applied_steering_norm,
                -max_delta,
                max_delta
            ))

            delta = applied_steering_norm * MAX_STEERING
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
                [wheel_speed] * 4, dof_indices=wheel_ids
            )
            robot.set_dof_position_targets(
                [left_angle, right_angle],
                dof_indices=steer_ids
            )

        def read_state(near_segment):
            positions, orientations = chassis.get_world_poses()
            linear, angular = chassis.get_velocities()

            positions = np.asarray(positions).reshape(-1, 3)
            orientations = np.asarray(orientations).reshape(-1, 4)
            linear = np.asarray(linear).reshape(-1, 3)[0]
            angular = np.asarray(angular).reshape(-1, 3)[0]

            position = positions[0]
            yaw = quaternion_yaw(orientations[0])

            projection = track.project(
                position[:2], near_segment
            )

            forward_speed = (
                linear[0] * math.cos(yaw)
                + linear[1] * math.sin(yaw)
            )

            heading_error = (
                yaw - projection["yaw"] + math.pi
            ) % (2.0 * math.pi) - math.pi

            observation = np.array([
                np.clip(projection["signed_error"], -2.0, 2.0),
                math.sin(heading_error),
                math.cos(heading_error),
                np.clip(forward_speed, -5.0, 5.0),
                np.clip(angular[2], -8.0, 8.0)
            ], dtype=np.float32)

            return observation, projection, position

        # -------------------------------------------------
        # DQN NETWORK
        # -------------------------------------------------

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

        replay = ReplayBuffer(BUFFER_SIZE, 5, np)
        rng = np.random.default_rng(42)

        def select_action(state, eps):
            if rng.random() < eps:
                return int(rng.integers(0, 5))

            with torch.no_grad():
                x = torch.as_tensor(
                    state, dtype=torch.float32, device=device
                ).unsqueeze(0)

                return int(online(x).argmax(dim=1).item())

        def reset_car():
            nonlocal applied_steering_norm

            applied_steering_norm = 0.0

            robot.set_dof_velocity_targets(
                [0.0] * 4, dof_indices=wheel_ids
            )
            robot.set_world_poses(
                positions=[START_POS],
                orientations=[START_QUAT]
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

            for _ in range(10):
                app.update()

                if STOP_REQUESTED:
                    break

            robot.set_dof_velocity_targets(
                [wheel_speed] * 4, dof_indices=wheel_ids
            )

            obs, proj, _ = read_state(None)
            return obs, proj

        state, projection = reset_car()
        last_projection = projection

        previous_progress = projection["progress"]
        previous_segment = projection["segment"]

        log("====================================================")
        log("[DQN] TRAINING STARTED")
        log("[DQN] Target completed episodes: %d" % TOTAL_EPISODES)
        log("[DQN] Max timesteps safety limit: %d" % TOTAL_STEPS)
        log("[DQN] Actions: " + str(STEERING_BINS))
        log("[DQN] Speed: %.2f m/s" % FORWARD_SPEED)
        log("[DQN] Steering limit: %.2f rad" % MAX_STEERING)
        log("[DQN] Steering rate: %.2f rad/s" % MAX_STEER_RATE)
        log("[DQN] Device: " + str(device))
        log("[DQN] CSV sampling interval: every %d action steps" % STEP_SAMPLE_EVERY)
        log("====================================================")

        write_status(
            "training",
            timesteps=0,
            completed_episodes=0,
            target_episodes=TOTAL_EPISODES,
            device=str(device)
        )

        training_start = time.time()
        step_rows_since_flush = 0

        STOP_REASON = "timestep_safety_cap"

        while (
            global_step < TOTAL_STEPS
            and episode_count < TOTAL_EPISODES
        ):
            if STOP_REQUESTED:
                STOP_REASON = "user_cancelled"
                break

            if not app.is_running():
                STOP_REASON = "simulation_closed"
                break

            global_step += 1

            decay_steps = max(
                int(TOTAL_STEPS * EXPLORATION_FRACTION), 1
            )
            fraction = min(global_step / decay_steps, 1.0)

            epsilon = (
                (1.0 - fraction) * (1.0 - EXPLORATION_FINAL)
                + EXPLORATION_FINAL
            )

            action = select_action(state, epsilon)
            old_steer = applied_steering_norm

            apply_action(action)

            steering_change = abs(
                applied_steering_norm - old_steer
            )

            for _ in range(FRAMES_PER_ACTION):
                app.update()
                if STOP_REQUESTED or not app.is_running():
                    break

            if STOP_REQUESTED or not app.is_running():
                STOP_REASON = (
                    "user_cancelled" if STOP_REQUESTED
                    else "simulation_closed"
                )
                break

            next_state, next_projection, position = read_state(
                previous_segment
            )
            last_projection = next_projection

            delta_progress = (
                next_projection["progress"] - previous_progress
            )

            on_line = float(
                next_projection["distance"] <= LINE_HALF_WIDTH
            )

            progress_reward = max(
                0.0, min(delta_progress, 0.05)
            ) * 2.0

            smoothness_penalty = (
                0.01 * abs(applied_steering_norm)
                + 0.05 * steering_change
            )

            reward = (
                on_line
                + progress_reward
                - smoothness_penalty
            )

            reached_finish = (
                next_projection["progress"]
                >= track.total_length - FINISH_TOLERANCE
            )

            off_track = (
                next_projection["distance"] > OFF_TRACK_DISTANCE
            )

            fallen = float(position[2]) < -0.10 or float(position[2]) > 1.0

            episode_steps += 1
            timeout = episode_steps >= MAX_EPISODE_STEPS
            done = reached_finish or off_track or fallen or timeout

            if reached_finish:
                reward += 100.0

            replay.add(
                state, action, reward, next_state, done
            )

            episode_return += reward
            state = next_state

            previous_progress = next_projection["progress"]
            previous_segment = next_projection["segment"]

            # Sample every ten steps, plus every episode termination.
            if (
                global_step % STEP_SAMPLE_EVERY == 0
                or done
            ):
                step_writer.writerow({
                    "global_step": global_step,
                    "episode": episode_count + 1,
                    "episode_step": episode_steps,
                    "epsilon": round(epsilon, 6),
                    "action_id": action,
                    "steering_action": STEERING_BINS[action],
                    "reward": round(reward, 6),
                    "on_line_reward": round(on_line, 6),
                    "progress_reward": round(progress_reward, 6),
                    "line_distance_m": round(next_projection["distance"], 6),
                    "progress_m": round(next_projection["progress"], 6),
                    "forward_speed_mps": round(float(next_state[3]), 6),
                    "yaw_rate_rad_s": round(float(next_state[4]), 6),
                    "done": done
                })

                step_rows_since_flush += 1

            if step_rows_since_flush >= 1000:
                step_file.flush()
                step_rows_since_flush = 0

            # -------------------------------------------------
            # NEURAL NETWORK UPDATE
            # -------------------------------------------------

            if (
                replay.size >= LEARNING_STARTS
                and global_step % TRAIN_FREQ == 0
            ):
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
                        rewards + GAMMA * (1.0 - dones) * next_q
                    )

                loss = F.smooth_l1_loss(current_q, target_q)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    online.parameters(), 10.0
                )
                optimizer.step()

            if global_step % TARGET_UPDATE == 0:
                target.load_state_dict(online.state_dict())

            # -------------------------------------------------
            # EPISODE RECORD
            # -------------------------------------------------

            if done:
                episode_count += 1

                if reached_finish:
                    success_count += 1

                recent_returns.append(episode_return)
                recent_returns = recent_returns[-20:]

                recent_finishes.append(int(reached_finish))
                recent_finishes = recent_finishes[-100:]

                avg_reward = float(np.mean(recent_returns))
                completion_rate = (
                    100.0 * float(np.mean(recent_finishes))
                )

                best_reward = max(best_reward, episode_return)

                duration = time.time() - episode_start_time

                episode_writer.writerow({
                    "episode": episode_count,
                    "global_step": global_step,
                    "episode_steps": episode_steps,
                    "reward": round(episode_return, 6),
                    "avg_reward_20": round(avg_reward, 6),
                    "progress_m": round(next_projection["progress"], 6),
                    "line_distance_m": round(next_projection["distance"], 6),
                    "finish": reached_finish,
                    "off_track": off_track,
                    "epsilon": round(epsilon, 6),
                    "duration_sec": round(duration, 3),
                    "episode_status": "complete",
                    "completion_rate_100": round(completion_rate, 3)
                })
                episode_file.flush()
                partial_row_written = True

                log(
                    "[EPISODE %d/%d] Steps=%d | Reward=%.3f | "
                    "Avg20=%.3f | Progress=%.2f/%.2f m | "
                    "Distance=%.3f m | Finish=%s | "
                    "Success100=%.1f%% | Epsilon=%.3f"
                    % (
                        episode_count, TOTAL_EPISODES,
                        episode_steps, episode_return, avg_reward,
                        next_projection["progress"], track.total_length,
                        next_projection["distance"], reached_finish,
                        completion_rate, epsilon
                    )
                )

                episode_return = 0.0
                episode_steps = 0
                episode_start_time = time.time()
                partial_row_written = False

                if episode_count % BUNDLE_EVERY_EPISODES == 0:
                    export_bundle(
                        "periodic_checkpoint", "training",
                        global_step, episode_count,
                        online, target, optimizer, torch, device,
                        step_file, episode_file,
                        best_reward, success_count,
                        episode_return, episode_steps,
                        last_projection, epsilon
                    )

                state, projection = reset_car()
                last_projection = projection
                previous_progress = projection["progress"]
                previous_segment = projection["segment"]

                if episode_count >= TOTAL_EPISODES:
                    STOP_REASON = "5000_episodes_completed"
                    break

            # -------------------------------------------------
            # TERMINAL PROGRESS
            # -------------------------------------------------

            if global_step % LOG_EVERY_STEPS == 0:
                avg20 = (
                    float(np.mean(recent_returns))
                    if recent_returns else 0.0
                )

                elapsed = max(time.time() - training_start, 1e-6)
                rate = global_step / elapsed

                print(
                    "\n[TRAINING PROGRESS] "
                    "Episode %d/%d | Steps %s/%s | "
                    "Epsilon %.3f | AvgReward20 %.3f | "
                    "LineDist %.3f m | TrackProgress %.2f m | "
                    "Replay %s | %.1f steps/sec"
                    % (
                        episode_count, TOTAL_EPISODES,
                        f"{global_step:,}", f"{TOTAL_STEPS:,}",
                        epsilon, avg20,
                        next_projection["distance"],
                        next_projection["progress"],
                        f"{replay.size:,}", rate
                    ),
                    flush=True
                )

            if global_step % 1000 == 0:
                write_status(
                    "training",
                    timesteps=global_step,
                    completed_episodes=episode_count,
                    target_episodes=TOTAL_EPISODES,
                    epsilon=epsilon,
                    average_reward_20=(
                        float(np.mean(recent_returns))
                        if recent_returns else 0.0
                    ),
                    success_count=success_count,
                    replay_size=replay.size,
                    device=str(device)
                )

            if global_step % SAVE_EVERY_STEPS == 0:
                checkpoint = {
                    "policy": online.state_dict(),
                    "target": target.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "global_step": global_step,
                    "completed_episodes": episode_count,
                    "steering_bins": STEERING_BINS
                }

                torch.save(
                    checkpoint,
                    OUT / "models" / "latest_checkpoint.pt"
                )
                log("[CHECKPOINT] Model saved at step %d." % global_step)

        if STOP_REASON == "unknown":
            STOP_REASON = (
                "5000_episodes_completed"
                if episode_count >= TOTAL_EPISODES
                else "timestep_safety_cap"
            )

    except KeyboardInterrupt:
        STOP_REQUESTED = True
        STOP_REASON = "user_cancelled"
        log("[STOP] Keyboard interrupt; exporting partial run.")

    except Exception:
        STOP_REASON = "training_error"
        log("[ERROR]\n" + traceback.format_exc())

    finally:
        # Include the current unfinished episode in the episode CSV.
        if (
            episode_writer is not None
            and episode_steps > 0
            and not partial_row_written
        ):
            try:
                episode_writer.writerow({
                    "episode": episode_count + 1,
                    "global_step": global_step,
                    "episode_steps": episode_steps,
                    "reward": round(episode_return, 6),
                    "avg_reward_20": (
                        round(float(np.mean(recent_returns)), 6)
                        if recent_returns else 0.0
                    ),
                    "progress_m": (
                        round(last_projection["progress"], 6)
                        if last_projection else 0.0
                    ),
                    "line_distance_m": (
                        round(last_projection["distance"], 6)
                        if last_projection else 0.0
                    ),
                    "finish": False,
                    "off_track": False,
                    "epsilon": round(epsilon, 6),
                    "duration_sec": round(
                        time.time() - episode_start_time, 3
                    ),
                    "episode_status": "partial",
                    "completion_rate_100": (
                        100.0 * float(np.mean(recent_finishes))
                        if recent_finishes else 0.0
                    )
                })
            except Exception as exc:
                log("[WARN] Partial episode row could not be written: " + str(exc))

        for f in (step_file, episode_file):
            if f is not None:
                try:
                    f.flush()
                    f.close()
                except Exception:
                    pass

        if STOP_REASON == "5000_episodes_completed":
            final_status = "completed"
        elif STOP_REASON == "timestep_safety_cap":
            final_status = "stopped_before_target"
        else:
            final_status = "partial"

        try:
            export_bundle(
                STOP_REASON, final_status,
                global_step, episode_count,
                online, target, optimizer, torch, device,
                None, None,
                best_reward, success_count,
                episode_return, episode_steps,
                last_projection, epsilon
            )
        except Exception:
            log("[EXPORT ERROR]\n" + traceback.format_exc())

        log("====================================================")
        log("[FINAL STATUS] " + final_status)
        log("[EPISODES] %d/%d" % (episode_count, TOTAL_EPISODES))
        log("[TIMESTEPS] %d/%d" % (global_step, TOTAL_STEPS))
        log("[ZIP] " + str(ARCHIVE))
        log("[TRAINING END]")
        log("====================================================")

        if robot is not None and wheel_ids is not None:
            try:
                robot.set_dof_velocity_targets(
                    [0.0] * 4, dof_indices=wheel_ids
                )
                robot.set_dof_position_targets(
                    [0.0, 0.0], dof_indices=steer_ids
                )
            except Exception:
                pass

        if app is not None:
            try:
                app.close()
            except Exception:
                pass

if __name__ == "__main__":
    main()