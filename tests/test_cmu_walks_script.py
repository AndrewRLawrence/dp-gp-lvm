"""Tests of the script that makes the walks of different subjects from the CMU database."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

#: The offset of each joint of a small skeleton, and its children.
SKELETON = {
    "Hips": ((0, 0, 0), ("LeftUpLeg", "RightUpLeg", "Spine1")),
    "LeftUpLeg": ((1, 0, 0), ("LeftLeg",)),
    "LeftLeg": ((0, -4, 0), ("LeftFoot",)),
    "LeftFoot": ((0, -4, 1), ()),
    "RightUpLeg": ((-1, 0, 0), ("RightLeg",)),
    "RightLeg": ((0, -4, 0), ("RightFoot",)),
    "RightFoot": ((0, -4, 1), ()),
    "Spine1": ((0, 3, 0), ("Neck", "LeftShoulder", "RightShoulder")),
    "Neck": ((0, 0, 0), ("Neck1",)),
    "Neck1": ((0, 1, 0), ("Head",)),
    "Head": ((0, 1, 0), ()),
    "LeftShoulder": ((0, 0, 0), ("LeftArm",)),
    "LeftArm": ((2, 0, 0), ("LeftForeArm",)),
    "LeftForeArm": ((3, 0, 0), ("LeftHand",)),
    "LeftHand": ((2, 0, 0), ()),
    "RightShoulder": ((0, 0, 0), ("RightArm",)),
    "RightArm": ((-2, 0, 0), ("RightForeArm",)),
    "RightForeArm": ((-3, 0, 0), ("RightHand",)),
    "RightHand": ((-2, 0, 0), ()),
}


@pytest.fixture(scope="module")
def script() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "cmu_walks.py"
    spec = importlib.util.spec_from_file_location("cmu_walks_script", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bvh(hips: np.ndarray, turn: np.ndarray, knee: np.ndarray) -> str:
    """Return a BVH file with the position of the hips, their turn about the vertical axis, and the turns of a knee."""
    lines, columns = ["HIERARCHY"], []

    def add(name: str) -> None:
        offset, children = SKELETON[name]
        position = "Xposition Yposition Zposition " if name == "Hips" else ""
        channels = f"{position}Zrotation Yrotation Xrotation"
        lines.extend(
            [f"{'ROOT' if name == 'Hips' else 'JOINT'} {name}", "{", f"OFFSET {offset[0]} {offset[1]} {offset[2]}"]
        )
        lines.append(f"CHANNELS {len(channels.split())} {channels}")
        columns.extend(f"{name}.{channel}" for channel in channels.split())
        for child in children:
            add(child)
        if not children:
            lines.extend(["End Site", "{", "OFFSET 0 0 1", "}"])
        lines.append("}")

    add("Hips")
    values = np.zeros((len(hips) + 1, len(columns)))  # The first frame is not a part of the walk.
    values[1:, :3] = hips
    values[1:, columns.index("Hips.Yrotation")] = turn
    first = columns.index("LeftLeg.Zrotation")
    values[1:, first : first + 3] = knee  # The rotations about Z, Y, and X.
    motion = [" ".join(f"{value:.9f}" for value in row) for row in values]
    return "\n".join([*lines, "MOTION", f"Frames: {len(values)}", "Frame Time: .0083333", *motion, ""])


def test_positions_do_not_depend_on_the_place_and_the_direction(script: ModuleType) -> None:
    knee = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 90.0], [20.0, 30.0, 40.0]])
    still = script.body_positions(script.joint_positions(bvh(np.zeros((3, 3)), np.zeros(3), knee)))
    assert still.shape == (3, 12, 3)
    positions = dict(zip(script.JOINTS, still[0], strict=True))
    np.testing.assert_allclose(positions["LeftFoot"], [1, -8, 1], atol=1e-9)
    # The offset of Spine1 is also that of the neck and of the shoulders.
    np.testing.assert_allclose(positions["Head"], [0, 8, 0], atol=1e-9)
    np.testing.assert_allclose(positions["RightHand"], [-7, 6, 0], atol=1e-9)
    np.testing.assert_allclose(positions["LeftHand"], [7, 6, 0], atol=1e-9)
    # A bent knee moves the foot of this leg backwards: (0, -4, 1) becomes (0, -1, -4).
    foot = script.JOINTS.index("LeftFoot")
    np.testing.assert_allclose(still[1, foot], [1, -5, -4], atol=1e-9)
    np.testing.assert_allclose(np.delete(still[1], foot, axis=0), np.delete(still[0], foot, axis=0), atol=1e-9)

    # The knee turns about Z, then about the new Y, then about the new X.
    turned = Rotation.from_euler("ZYX", knee[2], degrees=True).apply([0, -4, 1])
    np.testing.assert_allclose(still[2, foot], np.array([1, -4, 0]) + turned, atol=1e-9)

    walk = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    moved = script.body_positions(script.joint_positions(bvh(walk, np.array([10.0, 130.0, -80.0]), knee)))
    np.testing.assert_allclose(moved, still, atol=1e-6)


def walk_in_parts(script: ModuleType, parts: list[tuple[int, float, float]]) -> np.ndarray:
    """Return the path of the hips. Each part has a number of frames, a speed (m/s), and a turn (degrees per second)."""
    speed = np.concatenate([np.full(frames, speed) for frames, speed, _ in parts])
    angle = np.cumsum(np.concatenate([np.full(frames, np.radians(turn) / 120) for frames, _, turn in parts]))
    velocity = speed[:, None] * np.stack([np.sin(angle), np.zeros(len(angle)), np.cos(angle)], axis=1)
    return np.cumsum(velocity / 120, axis=0) / script.UNIT


@pytest.mark.parametrize(
    ("parts", "start", "stop"),
    [
        ([(500, 1.4, 0.0)], 0, 500),
        ([(1000, 1.4, 0.0)], 200, 800),  # A long part gives its middle 600 frames.
        ([(350, 1.4, 0.0), (300, 0.0, 0.0), (400, 1.4, 0.0)], 650, 1050),  # A stop.
        ([(400, 1.4, 0.0), (240, 1.4, 90.0), (350, 1.4, 0.0)], 0, 400),  # A turn.
        ([(500, 0.2, 0.0)], 0, 0),
        ([(500, 0.45, 0.0)], 0, 0),  # Less than 0.5 m/s.
        ([(500, 1.4, 0.0), (400, 0.7, 0.0)], 0, 500),  # Less than 0.6 times the usual speed.
        ([(400, 1.4, 0.0), (500, 0.7, 0.0)], 400, 900),  # More than 1.5 times the usual speed.
        ([(700, 0.0, 0.0), (400, 1.4, 0.0)], 700, 1100),  # The usual speed is without the stop.
    ],
)
def test_steady_part(script: ModuleType, parts: list[tuple[int, float, float]], start: int, stop: int) -> None:
    hips = walk_in_parts(script, parts)
    part = script.steady_part(hips, np.zeros((len(hips), 12, 3)))
    assert part.start == pytest.approx(start, abs=60)
    assert part.stop == pytest.approx(stop, abs=60)
    assert part.stop - part.start <= script.LONGEST


def test_a_jump_of_a_joint_ends_the_steady_part(script: ModuleType) -> None:
    hips = walk_in_parts(script, [(500, 1.4, 0.0)])
    body = np.zeros((500, 12, 3))
    body[100:, 3, 1] = 3.0
    assert script.steady_part(hips, body) == slice(101, 500)


def test_the_file_has_the_long_plain_walks(script: ModuleType, tmp_path: Path) -> None:
    index = "Subject #5 (walks)\n\n05_01\tNormal Walk\n05_02\tdance\n05_03\tslow walk \n05_04\twalk, veer left\n"
    index += "37_01\tslow walk\n"
    (tmp_path / "cmu-mocap-index-text.txt").write_text(index)
    (tmp_path / "data" / "005").mkdir(parents=True)
    (tmp_path / "data" / "037").mkdir()
    for name in ("005/05_01", "005/05_02", "005/05_03", "005/05_04", "037/37_01"):
        frames = 200 if name == "005/05_03" else 420
        knee = np.linspace(0.0, 90.0, frames)[:, None] * [0, 0, 1]
        hips = walk_in_parts(script, [(frames, 1.4, 0.0)])
        (tmp_path / "data" / f"{name}.bvh").write_text(bvh(hips, np.zeros(frames), knee))
    output = tmp_path / "walks.npz"
    assert script.main([str(tmp_path), str(output)]) == 0
    with np.load(output) as walks:
        assert walks.files == ["05_01"]
        walk = walks["05_01"]
    assert walk.dtype == np.int16
    assert walk.shape == (70, 36)
    np.testing.assert_allclose(walk[0, 3:6], np.round(np.array([1, -8, 1]) * script.UNIT * 1e4), atol=1)
