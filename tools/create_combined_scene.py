import os
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

ROBOT_FILE = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"
TRACK_FILE = r"D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"
OUTPUT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback_LineTrack_Scene.usd"

for path in [ROBOT_FILE, TRACK_FILE]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

print("CREATING COMBINED SCENE...")

# Create a new stage
stage = Usd.Stage.CreateNew(OUTPUT)

UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# Time-code metadata. Actual physics rate will be configured
# separately through Isaac Sim's PhysxScene runtime API.
stage.SetTimeCodesPerSecond(60)
stage.SetStartTimeCode(0)
stage.SetEndTimeCode(10000)

# World
world = UsdGeom.Xform.Define(stage, "/World")
stage.SetDefaultPrim(world.GetPrim())

# Robot placement
robot_parent = UsdGeom.Xform.Define(
    stage, "/World/RobotPlacement"
)

robot_parent.AddTranslateOp().Set(
    Gf.Vec3d(0.2283, 0.0, 0.00384)
)

robot_prim = stage.OverridePrim(
    "/World/RobotPlacement/Leatherback"
)

robot_prim.GetReferences().AddReference(
    ROBOT_FILE,
    Sdf.Path("/Leatherback")
)

# Track reference
track_parent = UsdGeom.Xform.Define(
    stage, "/World/TrackPlacement"
)

track_prim = stage.OverridePrim(
    "/World/TrackPlacement/LineTrack"
)

track_prim.GetReferences().AddReference(
    TRACK_FILE,
    Sdf.Path("/World/LineTrack")
)

# Standard USD physics scene
physics_scene = UsdPhysics.Scene.Define(
    stage, Sdf.Path("/World/PhysicsScene")
)

physics_scene.CreateGravityDirectionAttr().Set(
    Gf.Vec3f(0.0, 0.0, -1.0)
)

physics_scene.CreateGravityMagnitudeAttr().Set(9.81)

# Save stage
stage.GetRootLayer().Save()

print("SCENE SAVED.")

# Reopen and validate
check = Usd.Stage.Open(OUTPUT)

if not check:
    raise RuntimeError("Could not reopen combined scene")

robot_root = check.GetPrimAtPath(
    "/World/RobotPlacement/Leatherback"
)

track_root = check.GetPrimAtPath(
    "/World/TrackPlacement/LineTrack"
)

physics_root = check.GetPrimAtPath(
    "/World/PhysicsScene"
)

robot_path = "/World/RobotPlacement/Leatherback"
track_path = "/World/TrackPlacement/LineTrack"

robot_joints = [
    p for p in check.Traverse()
    if str(p.GetPath()).startswith(robot_path + "/")
    and "Joint" in p.GetTypeName()
]

track_segments = [
    p for p in check.Traverse()
    if str(p.GetPath()).startswith(track_path + "/")
    and p.GetName().startswith("Segment_")
]

collision_count = sum(
    1 for p in check.Traverse()
    if p.HasAPI(UsdPhysics.CollisionAPI)
)

print("\n========== VALIDATION ==========")
print("ROBOT PRIM:", robot_root.IsValid())
print("TRACK PRIM:", track_root.IsValid())
print("PHYSICS SCENE:", physics_root.IsValid())
print("ROBOT JOINTS:", len(robot_joints))
print("TRACK SEGMENTS:", len(track_segments))
print("COLLISION PRIMS:", collision_count)

if not robot_root.IsValid():
    raise RuntimeError("Robot reference missing")

if not track_root.IsValid():
    raise RuntimeError("Track reference missing")

if not physics_root.IsValid():
    raise RuntimeError("Physics scene missing")

if len(robot_joints) != 34:
    raise RuntimeError("Expected 34 robot joints")

if len(track_segments) != 428:
    raise RuntimeError("Expected 428 track segments")

print("\nOUTPUT:", OUTPUT)
print("FILE SIZE:", os.path.getsize(OUTPUT))
print("RESULT: COMBINED SCENE VALIDATED")
