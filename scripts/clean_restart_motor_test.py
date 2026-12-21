import os, sys, site, json, traceback
from pathlib import Path

# Disable Windows user-site NumPy before importing Isaac Sim.
os.environ["PYTHONNOUSERSITE"] = "1"
site.ENABLE_USER_SITE = False

USER_SITE = os.path.normcase(os.path.realpath(
    os.path.join(
        os.environ.get("APPDATA", ""),
        "Python", "Python312", "site-packages"
    )
))

def clean_user_site():
    sys.path[:] = [
        p for p in sys.path
        if os.path.normcase(os.path.realpath(p or os.getcwd())) != USER_SITE
    ]

    if os.environ.get("PYTHONPATH"):
        os.environ["PYTHONPATH"] = os.pathsep.join(
            p for p in os.environ["PYTHONPATH"].split(os.pathsep)
            if os.path.normcase(os.path.realpath(p or os.getcwd())) != USER_SITE
        )

clean_user_site()

ROOT = Path(r"D:\NVIDIA\LeatherbackRL")
SCENE = ROOT / "assets" / "Leatherback_LineTrack_Scene.usd"
LOGDIR = ROOT / "logs" / "clean_sim_test"
LOG = LOGDIR / "launch.log"
STATUS = LOGDIR / "status.json"
RESULT = LOGDIR / "motor_test.json"

LOGDIR.mkdir(parents=True, exist_ok=True)

def log(message):
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(message) + "\n")
        f.flush()

def update_status(value, **kwargs):
    STATUS.write_text(
        json.dumps({"status": value, **kwargs}, indent=2),
        encoding="utf-8"
    )

app = None
robot = None
indices = None
commanded = False

try:
    update_status("starting")
    log("[START] Clean Isaac Sim startup.")
    log("[PYTHON] " + sys.executable)
    log("[USER SITE] Disabled: " + str(site.ENABLE_USER_SITE))
    log("[USER NUMPY PATH] Removed: " + USER_SITE)

    clean_user_site()

    # Launch saved scene in GUI.
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": False,
        "open_usd": str(SCENE),
        "fast_shutdown": True
    })

    clean_user_site()

    import omni.usd
    import omni.timeline
    import omni.kit.app

    # Verify numerical packages before importing articulation.
    import numpy as np
    import scipy
    from scipy.spatial.transform import Rotation

    log("[NUMPY] Version: " + np.__version__)
    log("[NUMPY] Loaded from: " + np.__file__)
    log("[SCIPY] Version: " + scipy.__version__)
    log("[SCIPY] Loaded from: " + scipy.__file__)
    log("[SCIPY] Rotation import successful.")

    if USER_SITE.lower() in np.__file__.lower():
        raise RuntimeError("Wrong NumPy loaded from Windows user site!")

    if "pocketfft" in "":
        pass

    # Enable the real installed articulation extension.
    import isaacsim.core.experimental.utils.app as app_utils

    ext_name = "isaacsim.core.experimental.prims"

    log("[EXTENSION] Enabling " + ext_name)
    app_utils.enable_extension(ext_name)

    for _ in range(30):
        app.update()

    clean_user_site()

    if not app_utils.is_extension_enabled(ext_name):
        raise RuntimeError("Experimental prims extension did not enable.")

    # Fresh process: no stale partial NumPy / Articulation imports.
    from isaacsim.core.experimental.prims import Articulation

    log("[ARTICULATION] Import successful: " + str(Articulation))

    stage = omni.usd.get_context().get_stage()

    robot_path = "/World/RobotPlacement/Leatherback"
    track_path = "/World/TrackPlacement/LineTrack/BlackLine"

    prim = stage.GetPrimAtPath(robot_path)

    if not prim.IsValid():
        raise RuntimeError("Existing Leatherback prim not found.")

    if not stage.GetPrimAtPath(track_path).IsValid():
        raise RuntimeError("Existing BlackLine prim not found.")

    log("[SCENE] Existing Leatherback and track verified.")

    # Enable remote Python Server.
    try:
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate(
            "isaacsim.code_editor.python_server", True
        )
        log("[OK] Python Server extension enabled.")
    except Exception as exc:
        log("[WARN] Python Server: " + str(exc))

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(10):
        app.update()

    if not timeline.is_playing():
        raise RuntimeError("Timeline did not start.")

    update_status("scene_ready", playing=True)
    log("[OK] Scene loaded and timeline playing.")

    # ================================================
    # LOW SPEED MOTOR TEST
    # ================================================

    log("[MOTOR] Initializing existing articulation.")

    robot = Articulation(paths=robot_path)

    wheels = [
        "Wheel__Upright__Rear_Right",
        "Wheel__Upright__Rear_Left",
        "Wheel__Knuckle__Front_Right",
        "Wheel__Knuckle__Front_Left"
    ]

    names = list(robot.dof_names)
    missing = [w for w in wheels if w not in names]

    if missing:
        raise RuntimeError("Wheel DOFs missing: " + str(missing))

    indices = [names.index(w) for w in wheels]

    from pxr import Usd, UsdGeom

    def get_position():
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        p = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
        return [float(p[0]), float(p[1]), float(p[2])]

    before = get_position()

    robot.switch_dof_control_mode(
        "velocity", dof_indices=indices
    )

    robot.set_dof_velocity_targets(
        [1.0, 1.0, 1.0, 1.0],
        dof_indices=indices
    )
    commanded = True

    log("[MOTOR] 1.0 rad/s command applied.")

    for _ in range(120):
        app.update()

    after = get_position()
    measured = robot.get_dof_velocities(dof_indices=indices)

    # Always stop immediately after pulse.
    robot.set_dof_velocity_targets(
        [0.0, 0.0, 0.0, 0.0],
        dof_indices=indices
    )
    commanded = False

    delta = [after[i] - before[i] for i in range(3)]
    distance = sum(v*v for v in delta) ** 0.5

    result = {
        "status": "completed",
        "numpy_version": np.__version__,
        "numpy_file": np.__file__,
        "scipy_version": scipy.__version__,
        "articulation_import": "success",
        "robot": robot_path,
        "wheel_indices": indices,
        "measured_velocities": str(measured),
        "position_before": before,
        "position_after": after,
        "position_delta_xyz": delta,
        "distance_m": distance,
        "wheel_targets_stopped": True
    }

    RESULT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    update_status("motor_test_completed", distance_m=distance)
    log("[SUCCESS] Motor test completed.")
    log("[DISTANCE] " + str(distance) + " m")

except Exception:
    error = traceback.format_exc()
    log("[FATAL ERROR]\n" + error)

    update_status("failed", error=error)
    RESULT.write_text(
        json.dumps({"status": "failed", "error": error}, indent=2),
        encoding="utf-8"
    )

    if commanded and robot is not None and indices is not None:
        try:
            robot.set_dof_velocity_targets(
                [0.0] * 4, dof_indices=indices
            )
        except Exception:
            pass

finally:
    log("[SIM] Keeping application alive for inspection.")

# Keep GUI open after the test.
if app is not None:
    while app.is_running():
        app.update()