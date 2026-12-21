import sys, os, json, traceback, site
from pathlib import Path

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
SCENE = ROOT / "assets" / "Leatherback_LineTrack_Scene.usd"
DIR = ROOT / "logs" / "motion_diagnostics"
LOG = DIR / "diagnostic.log"
RESULT = DIR / "diagnostic.json"
DIR.mkdir(parents=True, exist_ok=True)

def log(x):
    print(str(x), flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(x) + "\n")

def save(x):
    RESULT.write_text(json.dumps(x, indent=2, default=str), encoding="utf-8")

app = None
robot = None
indices = None
sent = False

try:
    log("========== MOTION DIAGNOSTIC ==========")
    log("Python: " + sys.executable)
    log("User site: " + str(site.ENABLE_USER_SITE))

    import numpy as np
    import scipy
    from scipy.spatial.transform import Rotation

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": False})

    import omni.usd
    import omni.timeline
    from pxr import Usd, UsdGeom, UsdPhysics

    context = omni.usd.get_context()
    context.open_stage(str(SCENE))

    robot_path = "/World/RobotPlacement/Leatherback"
    white_path = "/World/TrackPlacement/LineTrack/WhiteTrack"
    black_path = "/World/TrackPlacement/LineTrack/BlackLine"

    stage = None
    for _ in range(300):
        app.update()
        stage = context.get_stage()
        if stage and stage.GetPrimAtPath(robot_path).IsValid():
            break

    if not stage or not stage.GetPrimAtPath(robot_path).IsValid():
        raise RuntimeError("Robot prim not found.")

    robot_prim = stage.GetPrimAtPath(robot_path)

    import isaacsim.core.experimental.utils.app as app_utils
    ext = "isaacsim.core.experimental.prims"
    app_utils.enable_extension(ext)

    for _ in range(60):
        app.update()

    from isaacsim.core.experimental.prims import Articulation
    robot = Articulation(robot_path)

    wheels = [
        "Wheel__Upright__Rear_Right",
        "Wheel__Upright__Rear_Left",
        "Wheel__Knuckle__Front_Right",
        "Wheel__Knuckle__Front_Left"
    ]

    names = list(robot.dof_names)
    indices = [names.index(w) for w in wheels]

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(30):
        app.update()

    def world_pos(prim):
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        p = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
        return [float(p[0]), float(p[1]), float(p[2])]

    def rigid_bodies():
        out = {}
        for p in Usd.PrimRange(robot_prim):
            try:
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    kin = p.GetAttribute("physics:kinematicEnabled")
                    out[str(p.GetPath())] = {
                        "position": world_pos(p),
                        "kinematic": kin.Get() if kin and kin.HasValue() else None
                    }
            except Exception:
                pass
        return out

    def colliders(path):
        result = []
        root = stage.GetPrimAtPath(path)
        if not root or not root.IsValid():
            return result

        for p in Usd.PrimRange(root):
            try:
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    enabled = p.GetAttribute("physics:collisionEnabled")
                    result.append({
                        "prim": str(p.GetPath()),
                        "collision_enabled": (
                            enabled.Get() if enabled and enabled.HasValue() else None
                        )
                    })
            except Exception:
                pass
        return result

    before_bodies = rigid_bodies()
    before_angles = np.asarray(
        robot.get_dof_positions(dof_indices=indices)
    ).reshape(-1).tolist()

    before_velocities = np.asarray(
        robot.get_dof_velocities(dof_indices=indices)
    ).reshape(-1).tolist()

    log("[BEFORE] Wheel positions: " + str(before_angles))
    log("[BEFORE] Wheel velocities: " + str(before_velocities))
    log("[BEFORE] Rigid-body count: " + str(len(before_bodies)))

    robot.switch_dof_control_mode("velocity", dof_indices=indices)
    robot.set_dof_velocity_targets(
        [1.0, 1.0, 1.0, 1.0],
        dof_indices=indices
    )
    sent = True

    for _ in range(120):
        app.update()

    after_angles = np.asarray(
        robot.get_dof_positions(dof_indices=indices)
    ).reshape(-1).tolist()

    after_velocities = np.asarray(
        robot.get_dof_velocities(dof_indices=indices)
    ).reshape(-1).tolist()

    after_bodies = rigid_bodies()

    robot.set_dof_velocity_targets(
        [0.0, 0.0, 0.0, 0.0],
        dof_indices=indices
    )
    sent = False

    body_changes = {}
    for path, old in before_bodies.items():
        if path in after_bodies:
            new = after_bodies[path]
            delta = [
                new["position"][i] - old["position"][i]
                for i in range(3)
            ]
            body_changes[path] = {
                "before": old,
                "after": new,
                "delta_xyz": delta
            }

    result = {
        "status": "completed",
        "wheel_names": wheels,
        "wheel_positions_before": before_angles,
        "wheel_positions_after": after_angles,
        "wheel_position_delta": [
            after_angles[i] - before_angles[i] for i in range(4)
        ],
        "wheel_velocities_after": after_velocities,
        "rigid_body_changes": body_changes,
        "white_track_colliders": colliders(white_path),
        "black_line_colliders": colliders(black_path),
        "timeline_playing": timeline.is_playing()
    }

    save(result)

    log("[AFTER] Wheel positions: " + str(after_angles))
    log("[AFTER] Wheel velocities: " + str(after_velocities))
    log("[RIGID BODIES] " + str(body_changes))
    log("[WHITE TRACK COLLIDERS] " + str(result["white_track_colliders"]))
    log("[BLACK LINE COLLIDERS] " + str(result["black_line_colliders"]))
    log("[SUCCESS] Diagnostic completed.")

except Exception:
    error = traceback.format_exc()
    log("[FAILED]\n" + error)
    save({"status": "failed", "error": error})

    if sent and robot is not None and indices is not None:
        try:
            robot.set_dof_velocity_targets(
                [0.0] * len(indices), dof_indices=indices
            )
        except Exception:
            pass

log("[APP] GUI remains open.")
if app is not None:
    while app.is_running():
        app.update()