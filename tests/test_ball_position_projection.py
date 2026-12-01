"""Check the actual environment coordinate method without importing Isaac."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def coordinate_method():
    path = Path(__file__).resolve().parents[1] / "environments/aerial_balance_env.py"
    module = ast.parse(path.read_text())
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AerialBalanceEnv")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_compute_ball_position")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_compute_ball_position"]


@pytest.mark.parametrize("normal_height", [0.0, 0.028, 0.15])
def test_ball_coordinate_is_invariant_to_rigid_beam_rotation_and_normal_height(normal_height):
    angles, positions = torch.meshgrid(
        torch.deg2rad(torch.tensor([-50., -40., -30., -10., 0., 10., 30., 40., 50.])),
        torch.tensor([0., .023, .1, .35, .677, .7]), indexing="ij")
    theta, expected = angles.flatten(), positions.flatten()
    # The USD hinge uses +Y with plank as body0 and holder as body1.
    # Thus theta=-joint_position rotates the beam relative to the holder.
    # Construct world coordinates by rotating fixed local beam coordinates.
    s = .75 - expected
    relative = torch.stack((s*torch.cos(theta) + normal_height*torch.sin(theta),
                            torch.zeros_like(s),
                            -s*torch.sin(theta) + normal_height*torch.cos(theta)), dim=-1)
    origins = torch.arange(len(s), dtype=torch.float32).unsqueeze(-1)*torch.tensor([[3., -3., .25]])
    holder = origins + torch.tensor([[.13, .02, 2.1]])
    env = SimpleNamespace(
        cfg=SimpleNamespace(plank_length=1.06, r_holder=.02, plank_slide_length=.03, beam_block_offset=.3),
        ball=SimpleNamespace(data=SimpleNamespace(root_pos_w=holder+relative)),
        drone_rope_plank=SimpleNamespace(data=SimpleNamespace(body_pos_w=holder.unsqueeze(1))),
        holder_body_ids=[0], scene=SimpleNamespace(env_origins=origins))
    actual = coordinate_method()(env, theta)
    torch.testing.assert_close(actual, expected, atol=8e-6, rtol=0)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device


def test_in_bounds_ball_remains_in_bounds_when_beam_tilts():
    # Previously this 10 cm coordinate became about -23 cm at +30 degrees.
    theta = torch.deg2rad(torch.tensor([30.]))
    s, height = .65, .028
    ball = torch.stack((s*torch.cos(theta)+height*torch.sin(theta), torch.zeros_like(theta),
                        -s*torch.sin(theta)+height*torch.cos(theta)), dim=-1)
    env = SimpleNamespace(
        cfg=SimpleNamespace(plank_length=1.06, r_holder=.02, plank_slide_length=.03, beam_block_offset=.3),
        ball=SimpleNamespace(data=SimpleNamespace(root_pos_w=ball)),
        drone_rope_plank=SimpleNamespace(data=SimpleNamespace(body_pos_w=torch.zeros(1, 1, 3))),
        holder_body_ids=[0], scene=SimpleNamespace(env_origins=torch.zeros(1, 3)))
    position = coordinate_method()(env, theta)
    assert position.item() == pytest.approx(.1, abs=1e-6)
    assert not bool(((position < 0) | (position > .7)).any())
