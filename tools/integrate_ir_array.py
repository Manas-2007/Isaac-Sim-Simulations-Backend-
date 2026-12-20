from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import os
    import numpy as np
    import omni.usd
    import omni.timeline

    from pxr import Usd, UsdGeom, Gf
    from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

    INPUT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_Scene.usd"
    OUTPUT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_IR_Scene.usd"

    ROBOT = "/World/RobotPlacement/Leatherback"
    CHASSIS = ROBOT + "/Rigid_Bodies/Chassis"
    SENSOR_PATH = CHASSIS + "/IR_Line_Array"

    context = omni.usd.get_context()
    context.open_stage(INPUT)

    for _ in range(60):
        simulation_app.update()

    stage = context.get_stage()

    chassis = stage.GetPrimAtPath(CHASSIS)
    robot = stage.GetPrimAtPath(ROBOT)

    if not chassis.IsValid() or not robot.IsValid():
        raise RuntimeError("Robot or chassis missing")

    # Calculate sensor position in world coordinates.
    cache = UsdGeom.XformCache()

    robot_world = cache.GetLocalToWorldTransform(robot)
    robot_origin = robot_world.Transform(Gf.Vec3d(0, 0, 0))

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_]
    ).ComputeWorldBound(chassis).ComputeAlignedRange()

    world_position = [
        float(robot_origin[0] + 0.17),
        float(robot_origin[1]),
        float(bounds.GetMin()[2] - 0.005)
    ]

    # Five rays across the robot's Y-axis.
    offsets = [-0.030, -0.015, 0.0, 0.015, 0.030]

    origins = [[0.0, y, 0.0] for y in offsets]
    directions = [[0.0, 0.0, -1.0] for _ in offsets]

    print("========== PERMANENT IR ARRAY ==========")
    print("SENSOR PATH:", SENSOR_PATH)
    print("WORLD POSITION:", world_position)

    authoring = Raycast.create(
        SENSOR_PATH,
        positions=[world_position],
        ray_origins=origins,
        ray_directions=directions,
        min_range=0.001,
        max_range=0.20,
        output_frame="WORLD",
        report_hit_prim_paths=True
    )

    sensor = RaycastSensor(authoring)

    # Save as a separate USD scene.
    if not stage.GetRootLayer().Export(OUTPUT):
        raise RuntimeError("Could not export new IR scene")

    # Verify sensor prim persisted.
    saved_stage = Usd.Stage.Open(OUTPUT)
    saved_sensor = saved_stage.GetPrimAtPath(SENSOR_PATH)

    print("SENSOR AUTHORING:", saved_sensor.IsValid())
    print("SENSOR PRIM TYPE:", saved_sensor.GetTypeName())

    if not saved_sensor.IsValid():
        raise RuntimeError("IR sensor was not saved")

    # Runtime test.
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(120):
        simulation_app.update()

    reading = sensor.get_sensor_reading()

    print("\n========== IR ARRAY READINGS ==========")
    print("READING VALID:", reading.is_valid)

    if reading.is_valid:
        paths = reading.hit_prim_paths
        depths = np.asarray(reading.depths).reshape(-1)

        pattern = []

        for i, path in enumerate(paths):
            path = str(path)

            if "/BlackLine/" in path:
                result = "BLACK"
                pattern.append("B")
            elif "/WhiteTrack" in path:
                result = "WHITE"
                pattern.append("W")
            else:
                result = "OTHER"
                pattern.append("?")

            print(
                f"IR {i+1}: {result} | "
                f"Depth: {depths[i]:.5f} m | {path}"
            )

        print("FINAL PATTERN:", pattern)
        print("RESULT: PERMANENT SENSOR TEST PASSED")
    else:
        print("RESULT: SENSOR READING INVALID")

    timeline.stop()

    print("\nOUTPUT FILE:", OUTPUT)
    print("FILE EXISTS:", os.path.isfile(OUTPUT))

finally:
    simulation_app.close()
