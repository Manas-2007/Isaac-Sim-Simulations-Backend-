from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.usd
import omni.timeline
from isaacsim.core.simulation_manager import SimulationManager
from pxr import UsdPhysics

ROBOT_PATH = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

try:
    context = omni.usd.get_context()
    context.open_stage(ROBOT_PATH)

    for _ in range(60):
        simulation_app.update()

    stage = context.get_stage()
    robot = stage.GetPrimAtPath("/Leatherback")

    scenes = [
        p.GetPath().pathString
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.Scene)
    ]

    print("ROBOT LOADED:", robot.IsValid())
    print("PHYSICS SCENES:", scenes)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    active_frames = 0

    for _ in range(120):
        simulation_app.update()
        if SimulationManager.is_simulating():
            active_frames += 1

    timeline.stop()

    print("PHYSICS ACTIVE FRAMES:", active_frames, "/ 120")

    if active_frames > 0:
        print("PHYSICS RUNTIME: ACTIVE")
    else:
        print("PHYSICS RUNTIME: NOT CONFIRMED")

finally:
    simulation_app.close()
