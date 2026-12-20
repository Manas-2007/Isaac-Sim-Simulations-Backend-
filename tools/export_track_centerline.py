import json
import math
import re
import traceback
from pathlib import Path

from pxr import Usd, UsdGeom


# ============================================================
# CONFIGURATION
# ============================================================

BLACK_LINE_ROOT = "/World/LineTrack/BlackLine"

TRACK_PATH = Path(
    r"D:\NVIDIA\LeatherbackRL\assets\LineTrack.usd"
)

OUTPUT_PATH = Path(
    r"D:\NVIDIA\LeatherbackRL\assets\track_centerline.json"
)

LINE_WIDTH_M = 0.04


# ============================================================
# GEOMETRY HELPER
# ============================================================

def get_world_bbox_center(prim, bbox_cache):
    """
    Get the world-space bounding-box centre of a segment prim.

    Returns:
        (x, y, z) tuple, or None if geometry cannot be evaluated.
    """

    try:
        bound = bbox_cache.ComputeWorldBound(prim)
        center = bound.ComputeCentroid()

        point = (
            float(center[0]),
            float(center[1]),
            float(center[2]),
        )

        if not all(math.isfinite(value) for value in point):
            return None

        return point

    except Exception as exc:
        print(
            f"[TRACK EXPORT] Could not read "
            f"{prim.GetPath()}: {exc}"
        )
        return None


# ============================================================
# MAIN EXPORT FUNCTION
# ============================================================

def export_track_centerline():

    print("\n========== TRACK CENTRELINE EXPORT ==========")

    # --------------------------------------------------------
    # 1. Get current USD stage
    # --------------------------------------------------------

    if not TRACK_PATH.is_file():
        raise FileNotFoundError(f"Track not found: {TRACK_PATH}")

    stage = Usd.Stage.Open(str(TRACK_PATH))

    if stage is None:
        raise RuntimeError(f"Could not open track: {TRACK_PATH}")
    root = stage.GetPrimAtPath(BLACK_LINE_ROOT)

    if not root.IsValid():
        raise RuntimeError(
            f"BlackLine prim not found: {BLACK_LINE_ROOT}\n"
            "Check /World/LineTrack/BlackLine in the Stage panel."
        )

    print("[TRACK EXPORT] Stage loaded successfully.")
    print("[TRACK EXPORT] BlackLine root:", BLACK_LINE_ROOT)

    # --------------------------------------------------------
    # 2. Read USD stage unit scale
    # --------------------------------------------------------

    meters_per_unit = float(
        UsdGeom.GetStageMetersPerUnit(stage)
    )

    if (
        not math.isfinite(meters_per_unit)
        or meters_per_unit <= 0
    ):
        raise RuntimeError(
            f"Invalid USD meters-per-unit value: {meters_per_unit}"
        )

    print(
        "[TRACK EXPORT] Stage scale:",
        meters_per_unit,
        "USD units per metre"
    )

    # --------------------------------------------------------
    # 3. Create bounding-box cache
    # --------------------------------------------------------

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
        ],
    )

    # --------------------------------------------------------
    # 4. Collect only Segment_NNNN geometry
    # --------------------------------------------------------

    segment_records = []

    segment_pattern = re.compile(
        r"Segment_(\d+)"
    )

    for prim in Usd.PrimRange(root):

        if not prim.IsA(UsdGeom.Gprim):
            continue

        match = segment_pattern.fullmatch(
            prim.GetName()
        )

        if match is None:
            continue

        segment_index = int(match.group(1))

        center = get_world_bbox_center(
            prim,
            bbox_cache,
        )

        if center is None:
            raise RuntimeError(
                f"Could not calculate centre of "
                f"{prim.GetPath()}"
            )

        segment_records.append(
            (segment_index, center)
        )

    if len(segment_records) < 3:
        raise RuntimeError(
            "Insufficient black-line segments found. "
            f"Found: {len(segment_records)}"
        )

    print(
        "[TRACK EXPORT] Segment prims discovered:",
        len(segment_records)
    )

    # --------------------------------------------------------
    # 5. Sort using original segment indices
    # --------------------------------------------------------

    # IMPORTANT:
    # We use authored numeric segment names.
    # We do NOT use nearest-neighbour ordering.

    segment_records.sort(
        key=lambda item: item[0]
    )

    segment_ids = [
        item[0]
        for item in segment_records
    ]

    if len(segment_ids) != len(set(segment_ids)):
        raise RuntimeError(
            "Duplicate segment indices detected."
        )

    # Check that the sequence has no missing indices.

    expected_ids = set(
        range(
            segment_ids[0],
            segment_ids[-1] + 1,
        )
    )

    actual_ids = set(segment_ids)

    missing_ids = sorted(
        expected_ids - actual_ids
    )

    if missing_ids:
        raise RuntimeError(
            "Missing segment indices detected: "
            f"{missing_ids[:20]}"
        )

    print(
        "[TRACK EXPORT] First segment ID:",
        segment_ids[0]
    )

    print(
        "[TRACK EXPORT] Last segment ID:",
        segment_ids[-1]
    )

    print(
        "[TRACK EXPORT] Numeric ordering verified: YES"
    )

    # --------------------------------------------------------
    # 6. Convert world coordinates into metres
    # --------------------------------------------------------

    world_points = []

    for segment_index, center in segment_records:

        x = center[0] * meters_per_unit
        y = center[1] * meters_per_unit

        world_points.append(
            [x, y]
        )

    # --------------------------------------------------------
    # 7. Set first segment as local coordinate origin
    # --------------------------------------------------------

    origin_xy = world_points[0]

    points_xy = []

    for point in world_points:

        local_x = point[0] - origin_xy[0]
        local_y = point[1] - origin_xy[1]

        points_xy.append(
            [
                round(local_x, 6),
                round(local_y, 6),
            ]
        )

    # --------------------------------------------------------
    # 8. Calculate path length and spacing
    # --------------------------------------------------------

    step_lengths = []

    for index in range(
        len(points_xy) - 1
    ):

        distance = math.dist(
            points_xy[index],
            points_xy[index + 1],
        )

        if distance < 1e-6:
            raise RuntimeError(
                "Duplicate consecutive segment centres "
                f"detected near index {index}."
            )

        step_lengths.append(distance)

    total_length = sum(step_lengths)

    maximum_step = max(step_lengths)

    average_step = (
        total_length / len(step_lengths)
        if step_lengths else 0.0
    )

    # --------------------------------------------------------
    # 9. Build JSON payload
    # --------------------------------------------------------

    payload = {

        "schema_version": 1,

        "units": "meters",

        "coordinate_frame": (
            "source_stage_xy_relative_to_first_segment_m"
        ),

        "origin_xy": [
            round(origin_xy[0], 6),
            round(origin_xy[1], 6),
        ],

        "points_xy": points_xy,

        "ordered": True,

        "ordering_method": (
            "numeric_segment_prim_name"
        ),

        "black_line_root": BLACK_LINE_ROOT,

        "source_segment_centres": len(points_xy),

        "segment_index_start": segment_ids[0],

        "segment_index_end": segment_ids[-1],

        "line_width_m": LINE_WIDTH_M,

        "approximate_length_m": round(
            total_length, 6
        ),

        "average_segment_spacing_m": round(
            average_step, 6
        ),

        "maximum_segment_spacing_m": round(
            maximum_step, 6
        ),

        "review_required": True,

        "coordinate_note": (
            "points_xy are relative to the first segment "
            "centre in metres. origin_xy stores that centre "
            "in source-stage world XY coordinates in metres. "
            "Preserve the source track transform when "
            "importing this geometry into the RL environment."
        ),
    }

    # --------------------------------------------------------
    # 10. Write JSON file
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 11. Print export summary
    # --------------------------------------------------------

    print("\n========== EXPORT SUCCESS ==========")

    print("Output file:")
    print(OUTPUT_PATH)

    print(
        "Total segment centres:",
        len(points_xy)
    )

    print(
        "Segment index range:",
        segment_ids[0],
        "to",
        segment_ids[-1]
    )

    print(
        "Origin XY (metres):",
        payload["origin_xy"]
    )

    print(
        "Approximate path length (m):",
        round(total_length, 3)
    )

    print(
        "Average segment spacing (m):",
        round(average_step, 4)
    )

    print(
        "Maximum segment spacing (m):",
        round(maximum_step, 4)
    )

    print(
        "First five points:",
        points_xy[:5]
    )

    print(
        "Last five points:",
        points_xy[-5:]
    )

    print(
        "Ordering method:",
        payload["ordering_method"]
    )

    print(
        "Visual review required:",
        payload["review_required"]
    )

    print("====================================\n")

    return payload


# ============================================================
# EXECUTION
# ============================================================

try:

    exported_data = export_track_centerline()

except Exception as exc:

    print(
        "\n[TRACK EXPORT FAILED]",
        type(exc).__name__,
        str(exc)
    )

    print(traceback.format_exc())

    raise

