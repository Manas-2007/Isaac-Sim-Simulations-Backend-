from pxr import Usd, UsdGeom

ROBOT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"
TRACK = r"D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"

def vec(v):
    return tuple(round(float(x), 4) for x in v)

def inspect_asset(path, root_path, label):
    print("\n==========", label, "==========")

    stage = Usd.Stage.Open(path)

    if not stage:
        raise RuntimeError(f"Cannot open: {path}")

    root = stage.GetPrimAtPath(root_path)

    if not root.IsValid():
        raise RuntimeError(f"Root not found: {root_path}")

    print("ROOT:", root.GetPath())
    print("UP AXIS:", UsdGeom.GetStageUpAxis(stage))
    print("METERS PER UNIT:", UsdGeom.GetStageMetersPerUnit(stage))

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_]
    )

    bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()

    minimum = bounds.GetMin()
    maximum = bounds.GetMax()

    dimensions = [
        maximum[i] - minimum[i] for i in range(3)
    ]

    center = [
        (maximum[i] + minimum[i]) / 2 for i in range(3)
    ]

    print("BOUNDS MIN:", vec(minimum))
    print("BOUNDS MAX:", vec(maximum))
    print("DIMENSIONS:", vec(dimensions))
    print("CENTER:", vec(center))

    cubes = 0
    segments = []

    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Cube):
            cubes += 1

        if prim.GetName().startswith("Segment_"):
            number = int(prim.GetName().split("_")[-1])

            segment_bounds = (
                cache.ComputeWorldBound(prim).ComputeAlignedRange()
            )

            seg_min = segment_bounds.GetMin()
            seg_max = segment_bounds.GetMax()

            seg_center = [
                (seg_min[i] + seg_max[i]) / 2 for i in range(3)
            ]

            segments.append((number, vec(seg_center)))

    print("CUBE COUNT:", cubes)
    print("LINE SEGMENT COUNT:", len(segments))

    segments.sort(key=lambda item: item[0])

    print("\nFIRST 5 LINE SEGMENTS:")
    for item in segments[:5]:
        print(item)

    print("\nLAST 5 LINE SEGMENTS:")
    for item in segments[-5:]:
        print(item)

    print("\nDIRECT CHILDREN:")
    for child in root.GetChildren():
        print(child.GetName(), "|", child.GetTypeName())

inspect_asset(ROBOT, "/Leatherback", "LEATHERBACK ROBOT")
inspect_asset(TRACK, "/World/LineTrack", "LINE TRACK")

print("\nGEOMETRY INSPECTION COMPLETE")
