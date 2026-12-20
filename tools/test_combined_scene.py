from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import omni.usd
    import omni.timeline

    from pxr import UsdPhysics
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import (
        SimulationManager, SimulationEvent
    )

    SCENE = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_Scene.usd"

    ROBOT_PATH = "/World/RobotPlacement/Leatherback"

    WHEEL_PATHS = [
        ROBOT_PATH + "/Rigid_Bodies/Wheel_Front_Left",
        ROBOT_PATH + "/Rigid_Bodies/Wheel_Front_Right",
        ROBOT_PATH + "/Rigid_Bodies/Wheel_Rear_Left",
        ROBOT_PATH + "/Rigid_Bodies/Wheel_Rear_Right",
    ]

    print("OPENING COMBINED SCENE...")

    context = omni.usd.get_context()
    context.open_stage(SCENE)

    for _ in range(120):
        simulation_app.update()

    stage = context.get_stage()

    print("ROBOT:", stage.GetPrimAtPath(ROBOT_PATH).IsValid())
    print("TRACK:", stage.GetPrimAtPath(
        "/World/TrackPlacement/LineTrack"
    ).IsValid())

    physics = stage.GetPrimAtPath("/World/PhysicsScene")

    print("PHYSICS SCENE:", physics.IsValid())

    if not physics.IsValid():
        raise RuntimeError("PhysicsScene missing")

    print(
        "GRAVITY:",
        physics.GetAttribute("physics:gravityMagnitude").Get()
    )

    articulation_roots = (
        Articulation.fetch_articulation_root_api_prim_paths(ROBOT_PATH)
    )

    print("ARTICULATION ROOTS:", articulation_roots)

    robot = Articulation(ROBOT_PATH)
    wheels = RigidPrim(WHEEL_PATHS)

    print("ROBOT DOFs:", len(robot.dof_names))

    initial_root, _ = robot.get_world_poses()
    initial_wheels, _ = wheels.get_world_poses()

    initial_root = np.asarray(initial_root).reshape(-1, 3)[0]
    initial_wheels = np.asarray(initial_wheels).reshape(-1, 3)

    print("\nINITIAL ROBOT ROOT:", initial_root)
    print("INITIAL WHEEL POSITIONS:\n", initial_wheels)

    physics_data = {"steps": 0, "dt": None}

    def physics_callback(dt, context):
        physics_data["steps"] += 1
        physics_data["dt"] = dt

    callback_id = SimulationManager.register_callback(
        physics_callback,
        event=SimulationEvent.PHYSICS_POST_STEP
    )

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(240):
        simulation_app.update()

    final_root, _ = robot.get_world_poses()
    final_wheels, _ = wheels.get_world_poses()

    final_root = np.asarray(final_root).reshape(-1, 3)[0]
    final_wheels = np.asarray(final_wheels).reshape(-1, 3)

    timeline.stop()

    SimulationManager.deregister_callback(callback_id)

    wheel_z_change = final_wheels[:, 2] - initial_wheels[:, 2]

    print("\n========== COMBINED SCENE RESULTS ==========")
    print("PHYSICS STEPS:", physics_data["steps"])
    print("LAST PHYSICS DT:", physics_data["dt"])

    print("\nFINAL ROBOT ROOT:", final_root)
    print("ROOT POSITION CHANGE:", final_root - initial_root)

    print("\nFINAL WHEEL POSITIONS:\n", final_wheels)
    print("WHEEL Z CHANGES:", wheel_z_change)

    print(
        "EXPECTED BOARD TOP Z:",
        0.0005
    )

    print(
        "APPROX EXPECTED WHEEL CENTER Z:",
        0.0005 + 0.052
    )

    print("\nARTICULATION TENSOR VALID:",
          robot.is_physics_tensor_entity_valid())

    if physics_data["steps"] > 0:
        print("\nRESULT: COMBINED SCENE PHYSICS ACTIVE")
    else:
        print("\nRESULT: PHYSICS NOT CONFIRMED")

finally:
    simulation_app.close()
