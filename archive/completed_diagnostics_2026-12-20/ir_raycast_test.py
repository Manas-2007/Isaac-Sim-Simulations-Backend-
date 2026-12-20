from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import omni.usd
    import omni.timeline

    from pxr import Usd, UsdGeom, Gf

    from isaacsim.sensors.experimental.physics import (
        Raycast, RaycastSensor
    )

    SCENE = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_Scene.usd"

    ROBOT = "/World/RobotPlacement/Leatherback"
    CHASSIS = ROBOT + "/Rigid_Bodies/Chassis"
    SENSOR_PATH = CHASSIS + "/IR_Test_Array"

    context = omni.usd.get_context()
    context.open_stage(SCENE)

    for _ in range(60):
        simulation_app.update()

    stage = context.get_stage()

    chassis = stage.GetPrimAtPath(CHASSIS)
    robot_root = stage.GetPrimAtPath(ROBOT)

    if not chassis.IsValid():
        raise RuntimeError("Chassis prim not found")

    # Calculate sensor position relative to chassis.
    cache = UsdGeom.XformCache()

    chassis_world = cache.GetLocalToWorldTransform(chassis)
    robot_world = cache.GetLocalToWorldTransform(robot_root)

    robot_origin = robot_world.Transform(Gf.Vec3d(0, 0, 0))

    chassis_bounds = (
        UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_]
        ).ComputeWorldBound(chassis).ComputeAlignedRange()
    )

    # Locate sensor near the front, below the chassis.
    target_world = Gf.Vec3d(
        robot_origin[0] + 0.17,
        robot_origin[1],
        chassis_bounds.GetMin()[2] - 0.005
    )

    local_position = (
        chassis_world.GetInverse().Transform(target_world)
    )

    print("========== IR RAYCAST TEST ==========")
    print("CHASSIS:", chassis.GetPath())
    print("SENSOR WORLD START:", target_world)
    print("SENSOR LOCAL POSITION:", local_position)

    # Five rays spread across Y.
    offsets = [-0.030, -0.015, 0.0, 0.015, 0.030]

    origins = [
        [0.0, y, 0.0] for y in offsets
    ]

    directions = [
        [0.0, 0.0, -1.0] for _ in offsets
    ]

    authoring = Raycast.create(
        SENSOR_PATH,
        translations=[list(local_position)],
        ray_origins=origins,
        ray_directions=directions,
        min_range=0.001,
        max_range=0.20,
        output_frame="WORLD",
        report_hit_prim_paths=True
    )

    sensor = RaycastSensor(authoring)

    print("SENSOR CREATED:", bool(sensor))
    print("RAY COUNT:", len(origins))

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(240):
        simulation_app.update()

    reading = sensor.get_sensor_reading()

    print("\n========== SENSOR READINGS ==========")
    print("VALID:", reading.is_valid)

    if reading.is_valid:
        depths = np.asarray(reading.depths).reshape(-1)
        paths = reading.hit_prim_paths

        for i in range(len(depths)):
            path = str(paths[i]) if paths is not None else "UNAVAILABLE"

            if "/BlackLine/" in path:
                detected = "BLACK LINE"
            elif "/WhiteTrack" in path:
                detected = "WHITE BOARD"
            else:
                detected = "OTHER / NO HIT"

            print(
                f"IR {i+1}: offset={offsets[i]:+.3f} m | "
                f"depth={depths[i]:.5f} m | "
                f"{detected} | {path}"
            )

        print("\nHIT POSITIONS:")
        print(np.asarray(reading.hit_positions))

        print("\nRESULT: SENSOR DATA RECEIVED")

    else:
        print("RESULT: SENSOR READING INVALID")

    timeline.stop()

except Exception as e:
    print("\nIR TEST ERROR:", repr(e))

finally:
    simulation_app.close()

