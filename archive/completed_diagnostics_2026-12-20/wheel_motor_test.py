from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import omni.usd
    import omni.timeline

    from isaacsim.core.experimental.prims import Articulation

    ROBOT_PATH = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

    context = omni.usd.get_context()
    context.open_stage(ROBOT_PATH)

    for _ in range(60):
        simulation_app.update()

    robot = Articulation("/Leatherback")

    wheel_names = [
        "Wheel__Knuckle__Front_Left",
        "Wheel__Knuckle__Front_Right",
        "Wheel__Upright__Rear_Left",
        "Wheel__Upright__Rear_Right",
    ]

    names = robot.dof_names

    print("\n========== WHEEL MOTOR TEST ==========")

    print("ARTICULATION:", robot.paths)
    print("TOTAL DOFs:", len(names))

    missing = [n for n in wheel_names if n not in names]

    if missing:
        raise RuntimeError(f"Missing wheel joints: {missing}")

    wheel_indices = [names.index(n) for n in wheel_names]

    for name, index in zip(wheel_names, wheel_indices):
        print(f"FOUND: {name} -> DOF {index}")

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(5):
        simulation_app.update()

    positions_before = np.asarray(
        robot.get_dof_positions(dof_indices=wheel_indices)
    ).reshape(-1)

    velocities_before = np.asarray(
        robot.get_dof_velocities(dof_indices=wheel_indices)
    ).reshape(-1)

    print("\nINITIAL POSITIONS:", positions_before)
    print("INITIAL VELOCITIES:", velocities_before)

    print("\nCOMMANDING WHEELS: 0.5 rad/s")

    robot.set_dof_velocity_targets(
        [0.5],
        dof_indices=wheel_indices
    )

    for _ in range(60):
        simulation_app.update()

    velocities_during = np.asarray(
        robot.get_dof_velocities(dof_indices=wheel_indices)
    ).reshape(-1)

    positions_during = np.asarray(
        robot.get_dof_positions(dof_indices=wheel_indices)
    ).reshape(-1)

    print("VELOCITIES DURING COMMAND:", velocities_during)
    print("POSITIONS AFTER COMMAND:", positions_during)

    robot.set_dof_velocity_targets(
        [0.0],
        dof_indices=wheel_indices
    )

    for _ in range(30):
        simulation_app.update()

    velocities_after = np.asarray(
        robot.get_dof_velocities(dof_indices=wheel_indices)
    ).reshape(-1)

    print("\nVELOCITIES AFTER STOP:", velocities_after)

    print("\nPOSITION CHANGES:", positions_during - positions_before)

    if np.any(np.abs(velocities_during) > 0.01):
        print("\nRESULT: WHEEL RESPONSE DETECTED")
    else:
        print("\nRESULT: WHEEL RESPONSE NOT DETECTED")

    timeline.stop()

except Exception as e:
    print("\nTEST ERROR:", repr(e))

finally:
    simulation_app.close()
