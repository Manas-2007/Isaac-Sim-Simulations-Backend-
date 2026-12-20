from pxr import Usd, UsdGeom

TRACK = r"D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"
ROBOT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

def get_bounds(cache, prim):
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo = box.GetMin()
    hi = box.GetMax()

    size = tuple(round(float(hi[i] - lo[i]), 5) for i in range(3))
    minimum = tuple(round(float(lo[i]), 5) for i in range(3))
    maximum = tuple(round(float(hi[i]), 5) for i in range(3))

    return minimum, maximum, size

# TRACK HEIGHT INSPECTION
stage = Usd.Stage.Open(TRACK)
cache = UsdGeom.BBoxCache(
    Usd.TimeCode.Default(),
    [UsdGeom.Tokens.default_]
)

print("\n========== TRACK COLLISION HEIGHTS ==========")

paths = [
    "/World/LineTrack/WhiteTrack",
    "/World/LineTrack/BlackLine/Segment_0000",
    "/World/LineTrack/BlackLine/Segment_0001",
    "/World/LineTrack/BlackLine/Segment_0002",
    "/World/LineTrack/BlackLine/Segment_0003",
    "/World/LineTrack/BlackLine/Segment_0427",
]

for path in paths:
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        lo, hi, size = get_bounds(cache, prim)
        print("\n", path)
        print("  MIN:", lo)
        print("  MAX:", hi)
        print("  SIZE:", size)

# ROBOT WHEEL POSITION INSPECTION
stage = Usd.Stage.Open(ROBOT)
xform_cache = UsdGeom.XformCache()

print("\n========== ROBOT WHEEL POSITIONS ==========")

wheel_names = [
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
]

for name in wheel_names:
    matches = [
        p for p in stage.Traverse()
        if p.GetName() == name
    ]

    if not matches:
        print("\nNOT FOUND:", name)
        continue

    joint = matches[0]

    print("\nJOINT:", joint.GetPath())

    for rel_name in ["physics:body0", "physics:body1"]:
        rel = joint.GetRelationship(rel_name)

        targets = rel.GetTargets() if rel else []

        for target in targets:
            body = stage.GetPrimAtPath(target)

            if body.IsValid():
                position = (
                    xform_cache
                    .GetLocalToWorldTransform(body)
                    .ExtractTranslation()
                )

                print(
                    rel_name,
                    target,
                    "WORLD POSITION:",
                    tuple(round(float(v), 5) for v in position)
                )

print("\nINSPECTION COMPLETE")
