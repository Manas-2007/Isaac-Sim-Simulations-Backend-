import json
import traceback
from pathlib import Path

SCENE = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_Scene.usd"
LOG = Path(r"D:\NVIDIA\LeatherbackRL\logs\sim_restart\launch.log")
STATUS = Path(r"D:\NVIDIA\LeatherbackRL\logs\sim_restart\status.json")

def report(message):
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")
        f.flush()

def set_status(value, **kwargs):
    STATUS.write_text(
        json.dumps({"status": value, **kwargs}, indent=2),
        encoding="utf-8"
    )

app = None

try:
    set_status("starting")
    report("[START] Initializing fresh Isaac Sim application.")

    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": False,
        "open_usd": SCENE,
        "create_new_stage": False,
        "fast_shutdown": True,
    })

    report("[OK] Isaac Sim application initialized.")

    import omni.usd
    import omni.timeline
    import omni.kit.app

    stage = omni.usd.get_context().get_stage()

    if stage is None:
        raise RuntimeError("USD stage did not load.")

    robot_path = "/World/RobotPlacement/Leatherback"
    track_path = "/World/TrackPlacement/LineTrack/BlackLine"

    if not stage.GetPrimAtPath(robot_path).IsValid():
        raise RuntimeError("Leatherback articulation missing: " + robot_path)

    if not stage.GetPrimAtPath(track_path).IsValid():
        raise RuntimeError("Black line track missing: " + track_path)

    report("[OK] Correct saved USD scene loaded.")
    report("[OK] Leatherback articulation found.")
    report("[OK] Black line track found.")
    report("[SCENE] " + stage.GetRootLayer().identifier)

    # Enable remote Python Server for later use.
    try:
        ext = omni.kit.app.get_app().get_extension_manager()
        ext.set_extension_enabled_immediate(
            "isaacsim.code_editor.python_server", True
        )
        report("[OK] Python Server extension enabled.")
    except Exception as exc:
        report("[WARN] Python Server: " + str(exc))

    # Start the existing stage's timeline.
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(10):
        app.update()

    if not timeline.is_playing():
        raise RuntimeError("Timeline failed to enter Play state.")

    report("[SUCCESS] Scene loaded and timeline is PLAYING.")
    set_status(
        "running",
        scene=SCENE,
        robot=robot_path,
        track=track_path,
        playing=True
    )

    # Keep the GUI application alive.
    while app.is_running():
        app.update()

    report("[CLOSED] Isaac Sim application closed.")
    set_status("closed")

except Exception:
    error = traceback.format_exc()
    report("[FATAL ERROR]\n" + error)
    set_status("failed", error=error)

finally:
    if app is not None:
        try:
            app.close()
        except Exception:
            pass