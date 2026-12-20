from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import omni.usd
    import omni.timeline

    from isaacsim.core.experimental.prims import Articulation

    ROBOT_PATH = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

    steering_names = [
        "Knuckle__Upright__Front_Left",
        "Knuckle__Upright__Front_Right",
    ]

    context = omni.usd.get_context()
    context.open_stage(ROBOT_PATH)

    for _ in range(60):
        simulation_app.update()

    robot = Articulation("/Leatherback")
    names = robot.dof_names

    indices = [names.index(n) for n in steering_names]

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(10):
        simulation_app.update()

    initial = np.asarray(
        robot.get_dof_positions(dof_indices=indices)
    ).reshape(-1)

    lower, upper = robot.get_dof_limits(dof_indices=indices)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)

    targets = []

    for i, position in enumerate(initial):
        step = 0.03
        target = position + step

        if np.isfinite(upper[i]) and target > upper[i] - 0.005:
            target = position - step

        if np.isfinite(lower[i]) and target < lower[i] + 0.005:
            raise RuntimeError(
                f"No safe test movement available for {steering_names[i]}"
            )

        targets.append(target)

    print("\n========== STEERING TEST ==========")

    for i, name in enumerate(steering_names):
        print(f"{name}")
        print(f"  Initial: {initial[i]:.5f} rad")
        print(f"  Target:  {targets[i]:.5f} rad")
        print(f"  Limits:  [{lower[i]:.5f}, {upper[i]:.5f}]")

    robot.set_dof_position_targets(
        targets,
        dof_indices=indices
    )

    for _ in range(60):
        simulation_app.update()

    moved = np.asarray(
        robot.get_dof_positions(dof_indices=indices)
    ).reshape(-1)

    print("\nPOSITIONS AFTER COMMAND:", moved)
    print("POSITION CHANGES:", moved - initial)

    robot.set_dof_position_targets(
        initial.tolist(),
        dof_indices=indices
    )

    for _ in range(60):
        simulation_app.update()

    restored = np.asarray(
        robot.get_dof_positions(dof_indices=indices)
    ).reshape(-1)

    print("\nPOSITIONS AFTER RESTORE:", restored)

    for i, name in enumerate(steering_names):
        response = abs(moved[i] - initial[i])
        print(f"{name}: movement = {response:.5f} rad")

    if np.any(np.abs(moved - initial) > 0.005):
        print("\nRESULT: STEERING RESPONSE DETECTED")
    else:
        print("\nRESULT: STEERING RESPONSE NOT DETECTED")

    print("RESTORE ERROR:", restored - initial)

    timeline.stop()

except Exception as e:
    print("\nTEST ERROR:", repr(e))

finally:
    simulation_app.close()
