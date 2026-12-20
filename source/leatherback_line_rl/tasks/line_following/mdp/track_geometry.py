"""Ground-truth line geometry helpers (no IR or camera input is used here)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

DEFAULT_CENTERLINE_PATH = Path(__file__).resolve().parents[5] / "assets" / "track_centerline.json"


@dataclass
class TrackProjection:
    signed_lateral_error: torch.Tensor
    distance: torch.Tensor
    heading_error: torch.Tensor
    progress_m: torch.Tensor
    total_length_m: float
    closest_xy: torch.Tensor
    tangent_xy: torch.Tensor


def load_centerline(path: str | Path = DEFAULT_CENTERLINE_PATH) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Track centreline JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    points = payload.get("points_xy", [])
    if len(points) < 3:
        raise ValueError(
            f"Track centreline needs at least 3 ordered XY points; found {len(points)} in {path}. "
            "Run tools/export_track_centerline.py from the current Isaac Sim stage and inspect its order."
        )
    return payload


def polyline_length(points_xy: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(points_xy[1:] - points_xy[:-1], dim=-1).sum()


def project_poses_to_polyline(
    robot_xy: torch.Tensor,
    robot_yaw: torch.Tensor,
    points_xy: torch.Tensor,
) -> TrackProjection:
    """Project N robot poses to the closest segment of an ordered K-point polyline.

    Args:
        robot_xy: [N, 2] robot positions in the same local XY frame as points_xy.
        robot_yaw: [N] robot yaw angles in radians.
        points_xy: [K, 2] ordered centreline vertices.
    """
    if points_xy.ndim != 2 or points_xy.shape[0] < 2 or points_xy.shape[1] != 2:
        raise ValueError("points_xy must have shape [K, 2] with K >= 2")
    if robot_xy.ndim != 2 or robot_xy.shape[-1] != 2:
        raise ValueError("robot_xy must have shape [N, 2]")

    starts = points_xy[:-1]
    vectors = points_xy[1:] - points_xy[:-1]
    lengths_sq = torch.sum(vectors * vectors, dim=-1).clamp_min(1.0e-9)
    rel = robot_xy[:, None, :] - starts[None, :, :]
    t = torch.sum(rel * vectors[None, :, :], dim=-1) / lengths_sq[None, :]
    t = torch.clamp(t, 0.0, 1.0)
    projections = starts[None, :, :] + t[..., None] * vectors[None, :, :]
    deltas = robot_xy[:, None, :] - projections
    distances = torch.linalg.vector_norm(deltas, dim=-1)
    segment_idx = torch.argmin(distances, dim=1)
    batch_idx = torch.arange(robot_xy.shape[0], device=robot_xy.device)

    closest = projections[batch_idx, segment_idx]
    tangent = vectors[segment_idx]
    tangent_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True).clamp_min(1.0e-9)
    tangent_unit = tangent / tangent_norm
    left_normal = torch.stack((-tangent_unit[:, 1], tangent_unit[:, 0]), dim=-1)
    signed_error = torch.sum((robot_xy - closest) * left_normal, dim=-1)
    distance = distances[batch_idx, segment_idx]

    tangent_yaw = torch.atan2(tangent_unit[:, 1], tangent_unit[:, 0])
    heading_error = torch.atan2(torch.sin(robot_yaw - tangent_yaw), torch.cos(robot_yaw - tangent_yaw))

    segment_lengths = torch.sqrt(lengths_sq)
    prefix = torch.cat((torch.zeros(1, device=points_xy.device, dtype=points_xy.dtype), torch.cumsum(segment_lengths, 0)))
    progress = prefix[segment_idx] + t[batch_idx, segment_idx] * segment_lengths[segment_idx]
    total_length = float(prefix[-1].item())

    return TrackProjection(
        signed_lateral_error=signed_error,
        distance=distance,
        heading_error=heading_error,
        progress_m=progress,
        total_length_m=total_length,
        closest_xy=closest,
        tangent_xy=tangent_unit,
    )


@lru_cache(maxsize=8)
def _load_track_data_cached(path_text: str, device_text: str):
    payload = load_centerline(path_text)
    points = torch.tensor(payload["points_xy"], dtype=torch.float32, device=device_text)
    origin = torch.tensor(payload.get("origin_xy", [0.0, 0.0]), dtype=torch.float32, device=device_text)
    return points, origin


def get_track_data(device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the centreline once and return points plus origin_xy on device."""
    return _load_track_data_cached(str(DEFAULT_CENTERLINE_PATH), str(device))
