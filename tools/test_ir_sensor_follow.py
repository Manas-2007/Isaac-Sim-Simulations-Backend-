from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

try:
    import numpy as np
    import omni.usd
    import omni.timeline

    from pxr import UsdGeom, Gf
    from isaacsim.sensors.experimental.physics import RaycastSensor

    SCENE = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_IR_Scene.usd"

    ROBOT_PLACEMENT = "/World/RobotPlacement"
    CHASSIS = "/World/RobotPlacement/Leatherback/Rigid_Bodies/Chassis"
    SENSOR_PATH = CHASSIS + "/IR_Line_Array"

    context = omni.usd.get_context()
    context.open_stage(SCENE)

    for _ in range(60):
        simulation_app.update()

    stage = context.get_stage()

    sensor_prim = stage.GetPrimAtPath(SENSOR_PATH)
    placement = stage.GetPrimAtPath(ROBOT_PLACEMENT)

    if not sensor_prim.IsValid():
        raise RuntimeError("Saved IR sensor not found")

    if not placement.IsValid():
        raise RuntimeError("Robot placement not found")

    print("========== SENSOR FOLLOW TEST ==========")
    print("SENSOR EXISTS:", sensor_prim.IsValid())
    print("SENSOR PARENT:", sensor_prim.GetParent().GetPath())

    if sensor_prim.GetParent().GetPath().pathString != CHASSIS:
        raise RuntimeError("Sensor is not a direct child of the chassis")

    # Read the saved sensor world position.
    before_cache = UsdGeom.XformCache()
    before = before_cache.GetLocalToWorldTransform(
        sensor_prim
    ).ExtractTranslation()

    # Shift the complete robot parent by +20 mm in Y.
    ops = UsdGeom.Xformable(placement).GetOrderedXformOps()

    if not ops:
        raise RuntimeError("Robot placement has no transform operation")

    old = ops[0].Get()

    ops[0].Set(
        Gf.Vec3d(
            float(old[0]),
            float(old[1]) + 0.020,
            float(old[2])
        )
    )

    after_cache = UsdGeom.XformCache()
    after = after_cache.GetLocalToWorldTransform(
        sensor_prim
    ).ExtractTranslation()

    transform_change = np.array(after) - np.array(before)

    print("SENSOR POSITION BEFORE:", before)
    print("SENSOR POSITION AFTER:", after)
    print("SENSOR WORLD MOVEMENT:", transform_change)

    # Reuse the sensor already stored in the USD.
    sensor = RaycastSensor(SENSOR_PATH)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(120):
        simulation_app.update()

    reading = sensor.get_sensor_reading()

    print("\n========== RUNTIME SENSOR DATA ==========")
    print("READING VALID:", reading.is_valid)

    if not reading.is_valid:
        raise RuntimeError("Sensor reading invalid")

    ray_positions = np.asarray(
        reading.ray_origins_world
    ).reshape(-1, 3)

    print("RAY WORLD Y:", np.round(ray_positions[:, 1], 5))

    pattern = []

    for path in reading.hit_prim_paths:
        path = str(path)

        if "/BlackLine/" in path:
            pattern.append("B")
        elif "/WhiteTrack" in path:
            pattern.append("W")
        else:
            pattern.append("?")

    print("DETECTION:", pattern)

    moved_correctly = abs(transform_change[1] - 0.020) < 0.001

    print("\nPARENT FOLLOW:", moved_correctly)

    if moved_correctly and pattern == ["B", "B", "B", "W", "W"]:
        print("RESULT: SENSOR FOLLOW TEST PASSED")
    else:
        print("RESULT: SENSOR FOLLOW TEST NEEDS INVESTIGATION")

    timeline.stop()

finally:
    simulation_app.close()
