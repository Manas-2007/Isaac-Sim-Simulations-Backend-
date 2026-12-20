
from isaacsim import SimulationApp

# Launch Isaac Sim without GUI
simulation_app = SimulationApp({"headless": True})

import omni.usd
from pxr import Usd, UsdPhysics, UsdGeom

ROBOT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

try:
    print("\n========== HEADLESS SIMULATION TEST ==========")

    context = omni.usd.get_context()

    print("Opening Leatherback USD...")
    context.open_stage(ROBOT)

    # Allow Kit to process stage loading
    for _ in range(120):
        simulation_app.update()

    stage = context.get_stage()

    if stage is None:
        raise RuntimeError("Stage failed to load")

    robot = stage.GetPrimAtPath("/Leatherback")

    if not robot.IsValid():
        raise RuntimeError("Leatherback articulation not found")

    joints = []
    for prim in Usd.PrimRange(robot):
        if prim.IsA(UsdPhysics.Joint):
            joints.append(prim.GetName())

    print("Stage:", stage.GetRootLayer().identifier)
    print("Robot:", robot.GetPath())
    print("Up axis:", UsdGeom.GetStageUpAxis(stage))
    print("Joints loaded:", len(joints))

    for joint in joints:
        print("[JOINT]", joint)

    print("\nROBOT STAGE LOAD SUCCESSFUL")

except Exception as error:
    print("\nSIMULATION TEST FAILED:", error)
    raise

finally:
    simulation_app.close()
    print("Isaac Sim closed.")
