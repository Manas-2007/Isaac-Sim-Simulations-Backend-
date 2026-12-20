from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.usd
import omni.timeline
from isaacsim.core.simulation_manager import SimulationManager, SimulationEvent

ROBOT_PATH = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

try:
    context = omni.usd.get_context()
    context.open_stage(ROBOT_PATH)

    for _ in range(60):
        simulation_app.update()

    stage = context.get_stage()
    robot = stage.GetPrimAtPath("/Leatherback")

    print("ROBOT LOADED:", robot.IsValid())

    physics_steps = {"count": 0, "last_dt": None}

    def on_physics_step(dt, step_context):
        physics_steps["count"] += 1
        physics_steps["last_dt"] = dt

    callback_id = SimulationManager.register_callback(
        on_physics_step,
        event=SimulationEvent.PHYSICS_POST_STEP
    )

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(120):
        simulation_app.update()

    timeline.stop()

    SimulationManager.deregister_callback(callback_id)

    print("PHYSICS POST-STEP EVENTS:", physics_steps["count"])
    print("LAST PHYSICS DT:", physics_steps["last_dt"])

    if physics_steps["count"] > 0:
        print("RESULT: PHYSICS STEPPING CONFIRMED")
    else:
        print("RESULT: PHYSICS STEPPING NOT CONFIRMED")

finally:
    simulation_app.close()
