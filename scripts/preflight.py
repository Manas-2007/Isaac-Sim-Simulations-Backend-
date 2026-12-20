"""Check project-specific files and Python dependencies before starting Isaac Lab."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
REQUIRED_JOINTS = {
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
    "Knuckle__Upright__Front_Left",
    "Knuckle__Upright__Front_Right",
}


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    robot_usd = os.environ.get("LEATHERBACK_ROBOT_USD", "").strip()
    track_usd = os.environ.get("LEATHERBACK_TRACK_USD", "").strip()
    centerline_path = ASSETS / "track_centerline.json"

    print("=== Leatherback RL preflight ===")
    print("Python:", sys.executable)
    print("Python version:", sys.version.split()[0])

    for label, value in (("LEATHERBACK_ROBOT_USD", robot_usd), ("LEATHERBACK_TRACK_USD", track_usd)):
        if not value:
            errors.append(f"{label} is not set")
        elif not Path(value).is_file():
            errors.append(f"{label} file does not exist: {value}")
        else:
            print(f"[OK] {label}: {value}")

    if not centerline_path.is_file():
        errors.append(f"Missing centreline JSON: {centerline_path}")
    else:
        data = json.loads(centerline_path.read_text(encoding="utf-8"))
        points = data.get("points_xy", [])
        if len(points) < 3:
            errors.append(f"Centreline needs >= 3 points, currently {len(points)}")
        else:
            print(f"[OK] centreline points: {len(points)}")
        if not data.get("ordered", False):
            warnings.append("Centreline JSON is not marked ordered; visually inspect its order before training")

    try:
        import torch
        print("[OK] torch:", torch.__version__)
    except Exception as exc:
        errors.append(f"torch import failed: {exc}")

    try:
        import isaaclab
        print("[OK] isaaclab import:", getattr(isaaclab, "__file__", "unknown"))
    except Exception as exc:
        errors.append(f"isaaclab import failed: {exc}")

    try:
        import stable_baselines3
        print("[OK] stable-baselines3:", stable_baselines3.__version__)
    except Exception as exc:
        errors.append(f"stable_baselines3 import failed: {exc}")

    print("\nExpected DOFs:")
    for joint in sorted(REQUIRED_JOINTS):
        print(" -", joint)
    warnings.append("Preflight cannot confirm that these DOFs exist in the referenced USD; inspect the articulation in Isaac Sim.")

    for warning in warnings:
        print("[WARN]", warning)
    for error in errors:
        print("[ERROR]", error)

    if errors:
        print("\nPreflight FAILED. Fix the items above before training.")
        return 1
    print("\nPreflight passed. This does not replace a low-speed articulation test in Isaac Sim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
