
"""
Visualize the exported Leatherback track centreline.

Input:
    assets/track_centerline.json

Output:
    assets/track_centerline_visualization.svg

Run using normal Windows Python / PowerShell.
Isaac Sim does not need to be running.
"""

import json
import math
from pathlib import Path


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(r"D:\NVIDIA\LeatherbackRL")

INPUT_JSON = PROJECT_ROOT / "assets" / "track_centerline.json"

OUTPUT_SVG = (
    PROJECT_ROOT
    / "assets"
    / "track_centerline_visualization.svg"
)


# ---------------------------------------------------------
# SVG SETTINGS
# ---------------------------------------------------------

SVG_WIDTH = 1100
SVG_HEIGHT = 800

MARGIN = 90

BACKGROUND = "#ffffff"
GRID_COLOR = "#e5e7eb"
TRACK_COLOR = "#111827"
POINT_COLOR = "#2563eb"
START_COLOR = "#16a34a"
END_COLOR = "#dc2626"


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def load_track_data():

    if not INPUT_JSON.exists():
        raise FileNotFoundError(
            f"Track JSON not found: {INPUT_JSON}"
        )

    with INPUT_JSON.open("r", encoding="utf-8") as file:
        data = json.load(file)

    points = data.get("points_xy", [])

    if len(points) < 3:
        raise ValueError(
            f"Insufficient track points: {len(points)}"
        )

    validated = []

    for index, point in enumerate(points):

        if not isinstance(point, list) or len(point) < 2:
            raise ValueError(
                f"Invalid point at index {index}: {point}"
            )

        x = float(point[0])
        y = float(point[1])

        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(
                f"Non-finite coordinate at index {index}"
            )

        validated.append((x, y))

    return data, validated


def calculate_distances(points):

    distances = []

    for i in range(len(points) - 1):

        distance = math.dist(
            points[i],
            points[i + 1]
        )

        distances.append(distance)

    return distances


def create_svg(data, points):

    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)

    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)

    range_x = max(max_x - min_x, 1e-6)
    range_y = max(max_y - min_y, 1e-6)

    plot_width = SVG_WIDTH - 2 * MARGIN
    plot_height = SVG_HEIGHT - 2 * MARGIN

    # Equal scale on both axes.
    scale = min(
        plot_width / range_x,
        plot_height / range_y
    )

    used_width = range_x * scale
    used_height = range_y * scale

    offset_x = (
        MARGIN + (plot_width - used_width) / 2
    )

    offset_y = (
        MARGIN + (plot_height - used_height) / 2
    )

    def convert(point):

        x = offset_x + (point[0] - min_x) * scale
        y = offset_y + (max_y - point[1]) * scale

        return x, y

    svg = []

    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{SVG_WIDTH}" height="{SVG_HEIGHT}" '
        f'viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}">'
    )

    svg.append(
        f'<rect width="100%" height="100%" '
        f'fill="{BACKGROUND}"/>'
    )

    # -----------------------------------------------------
    # Title
    # -----------------------------------------------------

    svg.append(
        '<text x="550" y="35" text-anchor="middle" '
        'font-size="23" font-weight="bold" '
        'font-family="Arial" fill="#111827">'
        'Leatherback - Track Centreline'
        '</text>'
    )

    svg.append(
        '<text x="550" y="60" text-anchor="middle" '
        'font-size="13" font-family="Arial" '
        'fill="#6b7280">'
        f'{len(points)} segment centres | '
        f'{data.get("units", "unknown")} | '
        f'{data.get("ordering_method", "unknown")}'
        '</text>'
    )

    # -----------------------------------------------------
    # Grid
    # -----------------------------------------------------

    grid_step = 5.0

    start_x = math.floor(min_x / grid_step) * grid_step
    end_x = math.ceil(max_x / grid_step) * grid_step

    start_y = math.floor(min_y / grid_step) * grid_step
    end_y = math.ceil(max_y / grid_step) * grid_step

    value = start_x

    while value <= end_x + 1e-9:

        sx, sy = convert((value, min_y))
        _, ey = convert((value, max_y))

        svg.append(
            f'<line x1="{sx:.2f}" y1="{sy:.2f}" '
            f'x2="{sx:.2f}" y2="{ey:.2f}" '
            f'stroke="{GRID_COLOR}" stroke-width="1"/>'
        )

        svg.append(
            f'<text x="{sx:.2f}" y="{SVG_HEIGHT - 35}" '
            'text-anchor="middle" font-size="11" '
            'font-family="Arial" fill="#6b7280">'
            f'{value:g}'
            '</text>'
        )

        value += grid_step

    value = start_y

    while value <= end_y + 1e-9:

        sx, sy = convert((min_x, value))
        ex, _ = convert((max_x, value))

        svg.append(
            f'<line x1="{sx:.2f}" y1="{sy:.2f}" '
            f'x2="{ex:.2f}" y2="{sy:.2f}" '
            f'stroke="{GRID_COLOR}" stroke-width="1"/>'
        )

        svg.append(
            f'<text x="{MARGIN - 12}" y="{sy + 4:.2f}" '
            'text-anchor="end" font-size="11" '
            'font-family="Arial" fill="#6b7280">'
            f'{value:g}'
            '</text>'
        )

        value += grid_step

    # -----------------------------------------------------
    # Convert all points to SVG coordinates
    # -----------------------------------------------------

    screen_points = [convert(p) for p in points]

    polyline_points = " ".join(
        f"{x:.2f},{y:.2f}"
        for x, y in screen_points
    )

    # -----------------------------------------------------
    # Centreline
    # -----------------------------------------------------

    svg.append(
        f'<polyline points="{polyline_points}" '
        f'fill="none" stroke="{TRACK_COLOR}" '
        'stroke-width="3.5" stroke-linejoin="round" '
        'stroke-linecap="round"/>'
    )

    # -----------------------------------------------------
    # Direction arrows every 25 points
    # -----------------------------------------------------

    for i in range(0, len(screen_points) - 1, 25):

        x1, y1 = screen_points[i]
        x2, y2 = screen_points[i + 1]

        dx = x2 - x1
        dy = y2 - y1

        length = math.hypot(dx, dy)

        if length < 1e-6:
            continue

        ux = dx / length
        uy = dy / length

        px = -uy
        py = ux

        tip_x = x1 + ux * 10
        tip_y = y1 + uy * 10

        left_x = x1 - ux * 6 + px * 5
        left_y = y1 - uy * 6 + py * 5

        right_x = x1 - ux * 6 - px * 5
        right_y = y1 - uy * 6 - py * 5

        svg.append(
            '<polygon points="'
            f'{tip_x:.2f},{tip_y:.2f} '
            f'{left_x:.2f},{left_y:.2f} '
            f'{right_x:.2f},{right_y:.2f}" '
            'fill="#2563eb"/>'
        )

    # -----------------------------------------------------
    # Sample markers
    # -----------------------------------------------------

    for i, (x, y) in enumerate(screen_points):

        if i % 25 == 0 and i not in (0, len(points) - 1):

            svg.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" '
                'r="3.5" fill="#2563eb"/>'
            )

            svg.append(
                f'<text x="{x + 7:.2f}" y="{y - 7:.2f}" '
                'font-size="10" font-family="Arial" '
                'fill="#2563eb">'
                f'{i}'
                '</text>'
            )

    # -----------------------------------------------------
    # Start and end markers
    # -----------------------------------------------------

    start_x, start_y = screen_points[0]
    end_x, end_y = screen_points[-1]

    svg.append(
        f'<circle cx="{start_x:.2f}" cy="{start_y:.2f}" '
        f'r="8" fill="{START_COLOR}" stroke="white" '
        'stroke-width="2"/>'
    )

    svg.append(
        f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" '
        f'r="8" fill="{END_COLOR}" stroke="white" '
        'stroke-width="2"/>'
    )

    svg.append(
        f'<text x="{start_x + 12:.2f}" '
        f'y="{start_y - 12:.2f}" '
        'font-size="13" font-weight="bold" '
        'font-family="Arial" fill="#16a34a">START</text>'
    )

    svg.append(
        f'<text x="{end_x + 12:.2f}" '
        f'y="{end_y - 12:.2f}" '
        'font-size="13" font-weight="bold" '
        'font-family="Arial" fill="#dc2626">END</text>'
    )

    # -----------------------------------------------------
    # Axis labels
    # -----------------------------------------------------

    svg.append(
        '<text x="550" y="785" text-anchor="middle" '
        'font-size="13" font-family="Arial" '
        'fill="#374151">X coordinate (metres)</text>'
    )

    svg.append(
        '<text x="20" y="400" text-anchor="middle" '
        'font-size="13" font-family="Arial" '
        'fill="#374151" transform="rotate(-90 20 400)">'
        'Y coordinate (metres)'
        '</text>'
    )

    # -----------------------------------------------------
    # Legend
    # -----------------------------------------------------

    svg.append(
        '<rect x="780" y="90" width="245" height="86" '
        'rx="8" fill="white" stroke="#d1d5db"/>'
    )

    svg.append(
        f'<circle cx="800" cy="115" r="6" fill="{START_COLOR}"/>'
        '<text x="815" y="120" font-size="12" '
        'font-family="Arial" fill="#111827">START</text>'
    )

    svg.append(
        f'<circle cx="800" cy="140" r="6" fill="{END_COLOR}"/>'
        '<text x="815" y="145" font-size="12" '
        'font-family="Arial" fill="#111827">END</text>'
    )

    svg.append(
        '<line x1="795" y1="160" x2="808" y2="160" '
        'stroke="#2563eb" stroke-width="3"/>'
        '<text x="815" y="165" font-size="12" '
        'font-family="Arial" fill="#111827">Direction</text>'
    )

    svg.append("</svg>")

    OUTPUT_SVG.write_text(
        "\n".join(svg),
        encoding="utf-8"
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    print("\n========== TRACK VISUALIZATION ==========")

    data, points = load_track_data()

    distances = calculate_distances(points)

    total_length = sum(distances)
    max_spacing = max(distances)
    min_spacing = min(distances)

    print("Input:", INPUT_JSON)
    print("Total points:", len(points))
    print("Ordered:", data.get("ordered"))
    print("Ordering method:", data.get("ordering_method"))
    print("Track length (m):", round(total_length, 3))
    print("Minimum spacing (m):", round(min_spacing, 4))
    print("Maximum spacing (m):", round(max_spacing, 4))

    create_svg(data, points)

    print("\n[VISUALIZATION CREATED]")
    print("Output:", OUTPUT_SVG)
    print("Open this SVG file in your browser to inspect the path.")
    print("==========================================\n")


if __name__ == "__main__":
    main()
