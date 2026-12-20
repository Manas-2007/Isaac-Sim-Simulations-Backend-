"""CPU tests for the pure polyline projection helper (requires PyTorch)."""

import torch

from leatherback_line_rl.tasks.line_following.mdp.track_geometry import project_poses_to_polyline


def test_straight_line_projection_on_centerline():
    points = torch.tensor([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    xy = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    yaw = torch.tensor([0.0, 0.0])
    result = project_poses_to_polyline(xy, yaw, points)
    assert torch.allclose(result.distance, torch.zeros(2), atol=1.0e-6)
    assert torch.allclose(result.progress_m, torch.tensor([1.0, 3.0]), atol=1.0e-6)


def test_signed_lateral_error():
    points = torch.tensor([[0.0, 0.0], [4.0, 0.0]])
    xy = torch.tensor([[1.0, 0.5], [1.0, -0.5]])
    yaw = torch.tensor([0.0, 0.0])
    result = project_poses_to_polyline(xy, yaw, points)
    assert torch.allclose(result.signed_lateral_error, torch.tensor([0.5, -0.5]), atol=1.0e-6)
