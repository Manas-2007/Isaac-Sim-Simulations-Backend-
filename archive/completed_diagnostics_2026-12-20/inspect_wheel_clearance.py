from pxr import Usd, UsdGeom

ROBOT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"
TRACK = r"D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"

def bounds(stage, path):
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        print("NOT FOUND:", path)
        return

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_]
    )

    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo = box.GetMin()
    hi = box.GetMax()

    print("\n", path)
    print("MIN:", tuple(round(float(v), 5) for v in lo))
    print("MAX:", tuple(round(float(v), 5) for v in hi))
    print("SIZE:", tuple(round(float(hi[i]-lo[i]), 5) for i in range(3)))

print("========== TRACK SURFACE ==========")

track = Usd.Stage.Open(TRACK)

for path in [
    "/World/LineTrack/WhiteTrack",
    "/World/LineTrack/BlackLine/Segment_0000",
    "/World/LineTrack/BlackLine/Segment_0001",
    "/World/LineTrack/BlackLine/Segment_0002",
]:
    bounds(track, path)

print("\n========== ROBOT WHEELS ==========")

robot = Usd.Stage.Open(ROBOT)

for path in [
    "/Leatherback/Rigid_Bodies/Wheel_Front_Left",
    "/Leatherback/Rigid_Bodies/Wheel_Front_Right",
    "/Leatherback/Rigid_Bodies/Wheel_Rear_Left",
    "/Leatherback/Rigid_Bodies/Wheel_Rear_Right",
]:
    bounds(robot, path)

print("\nCLEARANCE INSPECTION COMPLETE")
