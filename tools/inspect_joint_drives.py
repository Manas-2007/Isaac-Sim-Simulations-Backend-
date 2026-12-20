
from pxr import Usd
import os

ROBOT_USD = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

JOINTS = [
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
    "Knuckle__Upright__Front_Left",
    "Knuckle__Upright__Front_Right",
]

print("\n========== JOINT DRIVE INSPECTION ==========")

stage = Usd.Stage.Open(ROBOT_USD)

if stage is None:
    raise RuntimeError("Could not open robot USD")

# Check missing sublayers
print("\n========== SUBLAYER DEPENDENCIES ==========")

layer = stage.GetRootLayer()

for sublayer in layer.subLayerPaths:
    resolved = os.path.normpath(
        os.path.join(os.path.dirname(ROBOT_USD), sublayer)
    )
    print(sublayer, "|", "FOUND" if os.path.isfile(resolved) else "MISSING")
    
# Inspect expected wheel and steering joints
print("\n========== JOINT PROPERTIES ==========")

for name in JOINTS:

    path = f"/Leatherback/Joints/{name}"
    prim = stage.GetPrimAtPath(path)

    print(f"\n--- {name} ---")

    if not prim.IsValid():
        print("[MISSING JOINT]")
        continue

    print("Type:", prim.GetTypeName())

    print("Applied schemas:")
    for schema in prim.GetAppliedSchemas():
        print(" ", schema)

    print("Connected bodies:")
    for rel_name in ("physics:body0", "physics:body1"):
        rel = prim.GetRelationship(rel_name)
        if rel and rel.IsValid():
            print(" ", rel_name, "=", rel.GetTargets())

    print("Joint and drive attributes:")

    for attr in prim.GetAttributes():
        attr_name = attr.GetName()

        if (
            attr_name.startswith("drive:")
            or attr_name in (
                "physics:axis",
                "physics:lowerLimit",
                "physics:upperLimit",
                "physics:localPos0",
                "physics:localPos1",
                "physics:localRot0",
                "physics:localRot1",
            )
        ):
            print(" ", attr_name, "=", attr.Get())

print("\n========== INSPECTION COMPLETE ==========")
