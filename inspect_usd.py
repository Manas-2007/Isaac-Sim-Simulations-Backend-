from pxr import Usd, UsdGeom
from collections import Counter

path = r"D:\gayatri\Issac Models\line follower.usd"

print("\n========== USD SCENE INSPECTION ==========")

stage = Usd.Stage.Open(path)

if stage is None:
    print("ERROR: Could not open USD stage")
else:
    print("USD opened successfully!")

    print("\nRoot Layer:", stage.GetRootLayer().identifier)
    print("Up Axis:", UsdGeom.GetStageUpAxis(stage))

    counts = Counter()

    print("\n========== PRIM HIERARCHY ==========")

    for prim in stage.Traverse():
        prim_type = prim.GetTypeName()
        counts[prim_type] += 1
        print(f"{prim.GetPath()} | Type: {prim_type}")

    print("\n========== TYPE SUMMARY ==========")

    for name, count in counts.items():
        print(f"{name}: {count}")

    print("\n========== INSPECTION COMPLETE ==========")
