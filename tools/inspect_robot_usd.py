
"""
Inspect Leatherback articulation in the currently open Isaac Sim stage.

Run:
Isaac Sim VS Code Edition -> Commands -> Run remotely

This script does not modify or move the robot.
"""

import omni.usd
from pxr import Usd, UsdPhysics, UsdGeom


ROBOT_ROOT = "/World/Leatherback"

REQUIRED_DOFS = {
    "Knuckle__Upright__Front_Left",
    "Knuckle__Upright__Front_Right",
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
}


def inspect_robot():

    print("\n========== LEATHERBACK LIVE STAGE INSPECTION ==========")

    # Use the currently open Isaac Sim stage.
    stage = omni.usd.get_context().get_stage()

    if stage is None:
        raise RuntimeError("No USD stage is currently open.")

    print("Stage:", stage.GetRootLayer().identifier)
    print("Meters per unit:", UsdGeom.GetStageMetersPerUnit(stage))

    robot_root = stage.GetPrimAtPath(ROBOT_ROOT)

    if not robot_root.IsValid():
        raise RuntimeError(
            f"Robot root not found: {ROBOT_ROOT}"
        )

    print("Robot root:", robot_root.GetPath())

    articulation_roots = []
    joint_records = []
    dof_names = set()

    for prim in Usd.PrimRange(robot_root):

        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(str(prim.GetPath()))

        if not prim.IsA(UsdPhysics.Joint):
            continue

        joint_name = prim.GetName()
        joint_type = prim.GetTypeName()

        joint_records.append(
            (joint_name, joint_type, str(prim.GetPath()))
        )

        if (
            prim.IsA(UsdPhysics.RevoluteJoint)
            or prim.IsA(UsdPhysics.PrismaticJoint)
        ):
            dof_names.add(joint_name)

    print("\n========== ARTICULATION ROOTS ==========")

    if articulation_roots:
        for path in articulation_roots:
            print("[FOUND]", path)
    else:
        print("[WARN] No ArticulationRootAPI found.")

    print("\n========== ALL PHYSICS JOINTS ==========")

    for name, joint_type, path in joint_records:
        print(f"{name} | {joint_type} | {path}")

    print("\n========== REQUIRED DOF VALIDATION ==========")

    found = REQUIRED_DOFS & dof_names
    missing = REQUIRED_DOFS - dof_names

    for name in sorted(found):
        print("[OK]", name)

    for name in sorted(missing):
        print("[MISSING]", name)

    print("\nExpected DOFs:", len(REQUIRED_DOFS))
    print("Found DOFs:", len(found))

    if missing:
        print("\n[RESULT] DOF VALIDATION INCOMPLETE")

    elif not articulation_roots:
        print("\n[RESULT] JOINTS FOUND, ARTICULATION ROOT NEEDS CHECK")

    else:
        print("\n[RESULT] REQUIRED JOINTS AND ARTICULATION ROOT FOUND")

    print("=====================================================\n")


inspect_robot()
