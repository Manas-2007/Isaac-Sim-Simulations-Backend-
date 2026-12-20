from pxr import Usd, UsdPhysics, UsdGeom
from collections import Counter
import os

ROBOT_USD = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"

REQUIRED_DOFS = {
    "Knuckle__Upright__Front_Left",
    "Knuckle__Upright__Front_Right",
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
}

print("\n========== LEATHERBACK USD INSPECTION ==========")

if not os.path.isfile(ROBOT_USD):
    raise FileNotFoundError(ROBOT_USD)

stage = Usd.Stage.Open(ROBOT_USD)

if stage is None:
    raise RuntimeError("Could not open Leatherback USD")

print("USD opened successfully!")
print("File size:", os.path.getsize(ROBOT_USD), "bytes")
print("Stage:", stage.GetRootLayer().identifier)
print("Up axis:", UsdGeom.GetStageUpAxis(stage))
print("Meters per unit:", UsdGeom.GetStageMetersPerUnit(stage))

root = stage.GetPrimAtPath("/World/Leatherback")

if root.IsValid():
    print("Robot root:", root.GetPath())
    scan_root = root
else:
    print("[INFO] /World/Leatherback not found.")
    print("[INFO] Scanning complete USD stage instead.")
    scan_root = stage.GetPseudoRoot()

types = Counter()
joints = []
dof_names = set()
rigid_bodies = []
collisions = []
meshes = []
articulation_roots = []

for prim in Usd.PrimRange(scan_root):

    types[prim.GetTypeName()] += 1

    if prim.IsA(UsdPhysics.Joint):
        name = prim.GetName()
        joint_type = prim.GetTypeName()

        joints.append((name, joint_type, str(prim.GetPath())))

        if (prim.IsA(UsdPhysics.RevoluteJoint)
                or prim.IsA(UsdPhysics.PrismaticJoint)):
            dof_names.add(name)

    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        articulation_roots.append(str(prim.GetPath()))

    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid_bodies.append(str(prim.GetPath()))

    if prim.HasAPI(UsdPhysics.CollisionAPI):
        collisions.append(str(prim.GetPath()))

    if prim.IsA(UsdGeom.Mesh):
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        meshes.append((str(prim.GetPath()), len(points) if points else 0))

print("\n========== PRIM TYPE SUMMARY ==========")

for name, count in types.items():
    print(name, ":", count)

print("\n========== PHYSICS JOINTS ==========")
print("Total joints:", len(joints))

for name, joint_type, path in joints:
    print(f"{name} | {joint_type} | {path}")

print("\n========== REQUIRED DOF VALIDATION ==========")

found = REQUIRED_DOFS & dof_names
missing = REQUIRED_DOFS - dof_names

for name in sorted(found):
    print("[FOUND]", name)

for name in sorted(missing):
    print("[MISSING]", name)

print("\nExpected DOFs:", len(REQUIRED_DOFS))
print("Found DOFs:", len(found))

print("\n========== ARTICULATION ROOTS ==========")

for path in articulation_roots:
    print("[FOUND]", path)

print("\n========== PHYSICS STRUCTURE ==========")
print("Rigid bodies:", len(rigid_bodies))
print("Collision objects:", len(collisions))

print("\n========== MESH STRUCTURE ==========")
print("Total meshes:", len(meshes))

for path, vertices in meshes:
    print(path, "| Vertices:", vertices)

print("\n========== FINAL RESULT ==========")

if missing:
    print("DOF VALIDATION INCOMPLETE")

elif not articulation_roots:
    print("Required DOFs found, but articulation root needs checking")

else:
    print("REQUIRED JOINTS AND ARTICULATION ROOT FOUND")

print("================================================")
