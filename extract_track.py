import os
from pxr import Usd, UsdGeom, Sdf

source = r"D:\gayatri\Issac Models\line follower.usd"
output = r"D:\NVIDIA\LeatherbackRL\assets\LineTrack_extracted.usd"

print("\n========== TRACK EXTRACTION ==========")

# Open original scene
src_stage = Usd.Stage.Open(source)

if not src_stage:
    raise RuntimeError("Could not open source scene")

track_path = Sdf.Path("/World/LineTrack")
track = src_stage.GetPrimAtPath(track_path)

if not track:
    raise RuntimeError("LineTrack prim not found!")

print("Source scene opened successfully")
print("Track found:", track.GetPath())

# Count cubes using Python-supported USD traversal
source_cubes = sum(
    1 for prim in Usd.PrimRange(track)
    if prim.GetTypeName() == "Cube"
)

print("Original track cubes:", source_cubes)

# Confirm track is authored in the source root layer
src_layer = src_stage.GetRootLayer()

if not src_layer.GetPrimAtPath(track_path):
    raise RuntimeError(
        "Track is not authored in the source root layer. "
        "Need to inspect its composition before extraction."
    )

# Prepare output directory
os.makedirs(os.path.dirname(output), exist_ok=True)

if os.path.exists(output):
    os.remove(output)

# Create standalone destination stage
dst_stage = Usd.Stage.CreateNew(output)

if not dst_stage:
    raise RuntimeError("Could not create destination USD")

# Preserve coordinate system and units
UsdGeom.SetStageUpAxis(
    dst_stage,
    UsdGeom.GetStageUpAxis(src_stage)
)

meters = src_stage.GetMetadata("metersPerUnit")

if meters is not None:
    UsdGeom.SetStageMetersPerUnit(dst_stage, meters)

# Create parent prim
world = UsdGeom.Xform.Define(dst_stage, "/World")
dst_stage.SetDefaultPrim(world.GetPrim())

# Copy complete track subtree, including its child specs
success = Sdf.CopySpec(
    src_layer,
    track_path,
    dst_stage.GetRootLayer(),
    track_path
)

if not success:
    raise RuntimeError("Sdf.CopySpec failed")

dst_stage.GetRootLayer().Save()
del dst_stage

# Reopen and validate exported USD
check = Usd.Stage.Open(output)

if not check:
    raise RuntimeError("Exported USD could not be reopened")

new_track = check.GetPrimAtPath(track_path)

if not new_track:
    raise RuntimeError("Extracted track missing!")

exported_cubes = sum(
    1 for prim in Usd.PrimRange(new_track)
    if prim.GetTypeName() == "Cube"
)

print("\n========== EXTRACTION RESULT ==========")
print("Exported file:", output)
print("Original cubes:", source_cubes)
print("Exported cubes:", exported_cubes)
print("Export size:", os.path.getsize(output), "bytes")

if exported_cubes != source_cubes:
    raise RuntimeError("Cube count mismatch!")

print("\nSUCCESS: Track extracted and verified!")
