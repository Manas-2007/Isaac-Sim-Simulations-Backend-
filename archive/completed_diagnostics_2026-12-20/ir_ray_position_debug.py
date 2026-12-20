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
    chassis_world = cache.GetLocalToWorldTransform(chassis)
    robot_world = cache.GetLocalToWorldTransform(root)

    robot_origin = robot_world.Transform(Gf.Vec3d(0, 0, 0))

    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_]
    ).ComputeWorldBound(chassis).ComputeAlignedRange()

    target_world = Gf.Vec3d(
        robot_origin[0] + 0.17,
        robot_origin[1],
        bounds.GetMin()[2] - 0.005
    )

    local = chassis_world.GetInverse().Transform(target_world)

    offsets = [-0.030, -0.015, 0.0, 0.015, 0.030]
    shifts = [-0.020, 0.0, 0.020]

    sensors = []

    for i, shift in enumerate(shifts):
        path = f"{CHASSIS}/IR_Debug_{i}"

        translation = [
            float(local[0]),
            float(local[1] + shift),
            float(local[2])
        ]

        authoring = Raycast.create(
            path,
            translations=[translation],
            ray_origins=[[0.0, y, 0.0] for y in offsets],
            ray_directions=[[0.0, 0.0, -1.0] for _ in offsets],
            min_range=0.001,
            max_range=0.20,
            output_frame="WORLD",
            report_hit_prim_paths=True
        )

        sensors.append((shift, path, RaycastSensor(authoring)))

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(60):
        simulation_app.update()

    print("\n========== ACTUAL RAY POSITIONS ==========")

    for shift, path, sensor in sensors:
        prim = stage.GetPrimAtPath(path)

        prim_cache = UsdGeom.XformCache()
        transform = prim_cache.GetLocalToWorldTransform(prim)
        sensor_world = transform.ExtractTranslation()

        reading = sensor.get_sensor_reading()

        print(f"\nSENSOR SHIFT: {shift:+.3f} m")
        print("SENSOR WORLD POSITION:", sensor_world)

        if not reading.is_valid:
            print("READING INVALID")
            continue

        origins = np.asarray(
            reading.ray_origins_world
        ).reshape(-1, 3)

        print("ACTUAL RAY WORLD Y:", np.round(origins[:, 1], 5))

        pattern = []

        for hit_path in reading.hit_prim_paths:
            hit_path = str(hit_path)

            if "/BlackLine/" in hit_path:
                pattern.append("B")
            elif "/WhiteTrack" in hit_path:
                pattern.append("W")
            else:
                pattern.append("?")

        print("DETECTION:", pattern)

    timeline.stop()
    print("\nRESULT: RAY POSITION INSPECTION COMPLETE")

except Exception as e:
    print("\nTEST ERROR:", repr(e))

finally:
    simulation_app.close()
