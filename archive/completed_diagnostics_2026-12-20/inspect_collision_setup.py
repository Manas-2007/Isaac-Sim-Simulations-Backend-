from pxr import Usd, UsdPhysics

ROBOT = r"D:\NVIDIA\LeatherbackRL\assets\Leatherback.usd"
TRACK = r"D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"

def inspect(path, root_path, label):
    stage = Usd.Stage.Open(path)
    root = stage.GetPrimAtPath(root_path)

    print("\n==========", label, "==========")

    colliders = []
    rigid_bodies = []

    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(prim.GetPath().pathString)

        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_bodies.append(prim.GetPath().pathString)

    print("COLLISION PRIMS:", len(colliders))
    print("RIGID BODY PRIMS:", len(rigid_bodies))

    print("\nFIRST COLLISION PRIMS:")
    for path in colliders[:10]:
        print(path)

    print("\nFIRST RIGID BODY PRIMS:")
    for path in rigid_bodies[:10]:
        print(path)

    if label == "TRACK":
        for name in ["WhiteTrack", "BlackLine"]:
            prim = stage.GetPrimAtPath(root_path + "/" + name)
            print("\n", name)
            print("  Valid:", prim.IsValid())
            if prim.IsValid():
                print("  Type:", prim.GetTypeName())
                print("  Collision:", prim.HasAPI(UsdPhysics.CollisionAPI))
                print("  Rigid body:", prim.HasAPI(UsdPhysics.RigidBodyAPI))

inspect(ROBOT, "/Leatherback", "ROBOT")
inspect(TRACK, "/World/LineTrack", "TRACK")

print("\nCOLLISION INSPECTION COMPLETE")
