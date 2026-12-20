from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import omni.usd
    import omni.timeline

    from pxr import Usd, UsdGeom, Gf
    from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

    SCENE = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_Scene.usd"
    ROBOT = "/World/RobotPlacement/Leatherback"
    CHASSIS = ROBOT + "/Rigid_Bodies/Chassis"

    context = omni.usd.get_context()
    context.open_stage(SCENE)

    for _ in range(60):
        simulation_app.update()

    stage = context.get_stage()
    chassis = stage.GetPrimAtPath(CHASSIS)
    root = stage.GetPrimAtPath(ROBOT)

    if not chassis.IsValid() or not root.IsValid():
        raise RuntimeError("Robot or chassis missing")

    cache = UsdGeom.XformCache()
    robot_world = cache.GetLocalToWorldTransform(root)
    robot_origin = robot_world.Transform(Gf.Vec3d(0, 0, 0))

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_]
    ).ComputeWorldBound(chassis).ComputeAlignedRange()

    # Sensor position in WORLD coordinates
    target_x = float(robot_origin[0] + 0.17)
    target_y = float(robot_origin[1])
    target_z = float(bounds.GetMin()[2] - 0.005)

    ray_offsets = [-0.030, -0.015, 0.0, 0.015, 0.030]
    shifts = [-0.020, 0.0, 0.020]

    sensors = []

    print("========== WORLD-SPACE LATERAL TEST ==========")

    for i, shift in enumerate(shifts):
        world_position = [
            target_x,
            target_y + shift,
            target_z
        ]

        authoring = Raycast.create(
            f"{CHASSIS}/IR_World_Test_{i}",
            positions=[world_position],
            ray_origins=[[0.0, y, 0.0] for y in ray_offsets],
            ray_directions=[[0.0, 0.0, -1.0] for _ in ray_offsets],
            min_range=0.001,
            max_range=0.20,
            output_frame="WORLD",
            report_hit_prim_paths=True
        )

        sensors.append((shift, RaycastSensor(authoring)))

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(60):
        simulation_app.update()

    for shift, sensor in sensors:
        reading = sensor.get_sensor_reading()

        print(f"\nSHIFT: {shift:+.3f} m")

        if not reading.is_valid:
            print("INVALID READING")
            continue

        actual_origins = np.asarray(
            reading.ray_origins_world
        ).reshape(-1, 3)

        print(
            "ACTUAL WORLD Y:",
            np.round(actual_origins[:, 1], 5)
        )

        pattern = []

        for hit_path in reading.hit_prim_paths:
            path = str(hit_path)

            if "/BlackLine/" in path:
                pattern.append("B")
            elif "/WhiteTrack" in path:
                pattern.append("W")
            else:
                pattern.append("?")

        print("DETECTION:", pattern)

    timeline.stop()

    print("\nRESULT: WORLD-SPACE TEST COMPLETE")

except Exception as e:
    print("\nTEST ERROR:", repr(e))

finally:
    simulation_app.close()