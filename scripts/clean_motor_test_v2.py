import os, sys, json, time, traceback, site
from pathlib import Path

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
SCENE = ROOT / "assets" / "Leatherback_LineTrack_Scene.usd"
DIR = ROOT / "logs" / "clean_motor_test_v2"
LOG = DIR / "launch.log"
RESULT = DIR / "result.json"

DIR.mkdir(parents=True, exist_ok=True)

def log(message):
    message = str(message)
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")

def save_result(data):
    RESULT.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

app = None
robot = None
indices = None
command_sent = False

try:
    log("========== CLEAN MOTOR TEST V2 ==========")
    log("Python: " + sys.executable)
    log("User site enabled: " + str(site.ENABLE_USER_SITE))

    if site.ENABLE_USER_SITE:
        raise RuntimeError("Python user-site packages are enabled.")

    # Verify the same package environment as the successful probe.
    import numpy as np
    import scipy
    from scipy.spatial.transform import Rotation

    log("NumPy: " + np.__version__ + " | " + np.__file__)
    log("SciPy: " + scipy.__version__ + " | " + scipy.__file__)
    log("SciPy Rotation: OK")

    # Start a fresh GUI process.
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})

    import omni.usd
    import omni.timeline
    import omni.kit.app
    from pxr import Usd, UsdGeom

    log("[APP] Fresh GUI application initialized.")

    # Load the existing saved scene.
    context = omni.usd.get_context()
    context.open_stage(str(SCENE))

    robot_path = "/World/RobotPlacement/Leatherback"
    track_path = "/World/TrackPlacement/LineTrack/BlackLine"

    stage = None
    for _ in range(300):
        app.update()
        stage = context.get_stage()

        if (stage and
            stage.GetPrimAtPath(robot_path).IsValid() and
            stage.GetPrimAtPath(track_path).IsValid()):
            break

    if not stage or not stage.GetPrimAtPath(robot_path).IsValid():
        raise RuntimeError("Leatherback robot was not found after loading scene.")

    if not stage.GetPrimAtPath(track_path).IsValid():
        raise RuntimeError("Black line track was not found.")

    log("[SCENE] Correct saved USD loaded.")
    log("[SCENE] Leatherback articulation prim found.")
    log("[SCENE] Black line track found.")

    # Enable the experimental articulation extension.
    import isaacsim.core.experimental.utils.app as app_utils

    extension_name = "isaacsim.core.experimental.prims"
    app_utils.enable_extension(extension_name)

    for _ in range(90):
        app.update()

    if not app_utils.is_extension_enabled(extension_name):
        raise RuntimeError("Experimental prims extension is not enabled.")

    from isaacsim.core.experimental.prims import Articulation

    log("[ARTICULATION] Import successful.")

    # Enable Python Server in this fresh GUI process.
    try:
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate(
            "isaacsim.code_editor.python_server", True
        )
        log("[PYTHON SERVER] Enabled.")
    except Exception as exc:
        log("[PYTHON SERVER] Enable warning: " + str(exc))

    # Start simulation.
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(30):
        app.update()

    if not timeline.is_playing():
        raise RuntimeError("Timeline failed to start.")

    log("[SIMULATION] Timeline is PLAYING.")

    # Create articulation wrapper using the existing scene prim.
    robot = Articulation(robot_path)

    names = list(robot.dof_names)
    log("[DOFS] " + str(names))

    wheels = [
        "Wheel__Upright__Rear_Right",
        "Wheel__Upright__Rear_Left",
        "Wheel__Knuckle__Front_Right",
        "Wheel__Knuckle__Front_Left"
    ]

    missing = [name for name in wheels if name not in names]
    if missing:
        raise RuntimeError("Required wheel DOFs missing: " + str(missing))

    indices = [names.index(name) for name in wheels]
    log("[WHEELS] Indices: " + str(indices))

    robot_prim = stage.GetPrimAtPath(robot_path)

    def get_position():
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        pos = cache.GetLocalToWorldTransform(
            robot_prim
        ).ExtractTranslation()
        return [float(pos[0]), float(pos[1]), float(pos[2])]

    before = get_position()
    log("[POSITION BEFORE] " + str(before))

    # Low-speed test pulse.
    robot.switch_dof_control_mode(
        "velocity", dof_indices=indices
    )

    robot.set_dof_velocity_targets(
        [1.0, 1.0, 1.0, 1.0],
        dof_indices=indices
    )
    command_sent = True

    log("[MOTOR] Applied 1.0 rad/s to four wheels.")

    for _ in range(120):
        app.update()

    measured = robot.get_dof_velocities(dof_indices=indices)
    after = get_position()

    # Stop the wheels after the test pulse.
    robot.set_dof_velocity_targets(
        [0.0, 0.0, 0.0, 0.0],
        dof_indices=indices
    )
    command_sent = False

    delta = [after[i] - before[i] for i in range(3)]
    distance = sum(v * v for v in delta) ** 0.5

    data = {
        "status": "completed",
        "numpy_version": np.__version__,
        "numpy_path": np.__file__,
        "scipy_version": scipy.__version__,
        "scipy_path": scipy.__file__,
        "articulation_import": "success",
        "robot_path": robot_path,
        "wheel_names": wheels,
        "wheel_indices": indices,
        "measured_wheel_velocities": str(measured),
        "position_before": before,
        "position_after": after,
        "position_delta": delta,
        "distance_m": distance,
        "wheel_targets_stopped": True
    }

    save_result(data)
    log("[MOTOR] Wheel targets set to zero.")
    log("[SUCCESS] Motor test completed.")
    log("[DISTANCE] " + str(distance) + " m")

except Exception:
    error = traceback.format_exc()
    log("[FAILED]\n" + error)
    save_result({"status": "failed", "error": error})

    if command_sent and robot is not None and indices is not None:
        try:
            robot.set_dof_velocity_targets(
                [0.0] * len(indices),
                dof_indices=indices
            )
            log("[SAFETY] Wheel targets stopped after error.")
        except Exception as stop_error:
            log("[STOP WARNING] " + str(stop_error))

log("[APP] Test finished. GUI remains open for inspection.")

# Keep GUI available after the test result is written.
if app is not None:
    while app.is_running():
        app.update()