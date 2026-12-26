"""Make ``data/cmu_mocap/walks.npz``: the walks of 24 subjects of the CMU Graphics Lab Motion Capture Database.

The input is the version of the database by B. Hahne with BVH files, a text format for motion capture. It is a directory
with the index ``cmu-mocap-index-text.txt`` and the files ``data/<subject>/<subject>_<trial>.bvh``. The script needs
only NumPy::

    python scripts/cmu_walks.py <directory of the database> data/cmu_mocap/walks.npz

Each array of the result is one walk with the name ``<subject>_<trial>``, 20 rows for each second, and 36 columns. The
columns are the positions of the 12 joints in :data:`JOINTS` relative to the hips, in units of 0.1 mm. Each joint has
three columns: left, up, and forward. These directions turn with the hips, so the place and the direction of the walk
have no effect.

The script uses the trials with a description such as ``walk`` or ``slow walk``. It does not use other descriptions of a
walk, for example ``NormalWalk`` or ``straight walk``. It keeps the steady part of each trial: the person walks at an
almost constant speed and does not turn quickly. See :func:`steady_part`.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

#: The joints of the result: the knees, the ankles, the neck, the head, the shoulders, the elbows, and the wrists. The
#: result does not have the toes, the fingers, the thumbs, and the joints that move little relative to the hips.
JOINTS = (
    "LeftLeg",
    "LeftFoot",
    "RightLeg",
    "RightFoot",
    "Neck1",
    "Head",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightArm",
    "RightForeArm",
    "RightHand",
)

#: The descriptions of the trials to use.
WALK = re.compile(r"(normal |slow )?walk(ing)?( forward)?", re.IGNORECASE)

#: A subject of the database that is the same person as subject 12.
REPEATED = "37"

#: The number of frames in one second of the database, and the number of frames between two rows of the result.
FRAME_RATE, STEP = 120, 6

#: The length of one unit of the BVH files, in metres.
UNIT = 0.0564

#: The smallest and the largest length of a steady part, in frames.
SHORTEST, LONGEST = 300, 600


def rotation(axis: str, degrees: np.ndarray) -> np.ndarray:
    """Return the matrices of the rotations about one axis, with the shape ``(frames, 3, 3)``."""
    angle = np.radians(degrees)
    first, second = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
    matrix = np.tile(np.eye(3), (len(angle), 1, 1))
    matrix[:, first, first] = matrix[:, second, second] = np.cos(angle)
    matrix[:, second, first] = np.sin(angle)
    matrix[:, first, second] = -np.sin(angle)
    return matrix


def joint_positions(text: str) -> dict[str, np.ndarray]:
    """Return the position of each joint in a BVH file, with the shape ``(frames, 3)``, without the first frame.

    The first frame of each file is not a part of the walk: the person stands with the arms to the sides. The files have
    no offset for the upper part of the spine: the neck and the two shoulders start at the same point as the joint below
    them. This function uses the offset of that joint for them, because the two bones have almost the same length and
    direction.
    """
    header, motion = text.split("MOTION", 1)
    frames = np.array([line.split() for line in motion.strip().splitlines()[2:] if line.strip()], dtype=np.float64)[1:]
    start = (np.tile(np.eye(3), (len(frames), 1, 1)), np.zeros((len(frames), 3)))
    pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # The rotation and the position of each joint.
    parents: list[str] = []
    name, column = "", 0
    offset = below = np.zeros(3)
    for words in (line.split() for line in header.splitlines() if line.strip()):
        match words[0]:
            case "ROOT" | "JOINT" | "End":
                name = words[1]
            case "{":
                parents.append(name)
            case "}":
                parents.pop()
            case "OFFSET":
                offset = np.array(words[1:], dtype=np.float64)
                if name == "Spine1":
                    below = offset
                elif name in ("Neck", "LeftShoulder", "RightShoulder"):
                    offset = below
            case "CHANNELS":
                turn, shift = np.tile(np.eye(3), (len(frames), 1, 1)), np.tile(offset, (len(frames), 1))
                for channel in words[2:]:
                    if channel.endswith("position"):
                        shift[:, "XYZ".index(channel[0])] += frames[:, column]
                    else:
                        turn = turn @ rotation(channel[0], frames[:, column])
                    column += 1
                parent_turn, parent_position = pose[parents[-2]] if len(parents) > 1 else start
                pose[name] = parent_turn @ turn, parent_position + np.einsum("nij,nj->ni", parent_turn, shift)
    return {name: position for name, (_, position) in pose.items()}


def body_positions(joints: dict[str, np.ndarray]) -> np.ndarray:
    """Return the positions of :data:`JOINTS` relative to the hips: left, up, and forward, ``(frames, joints, 3)``."""
    left = (joints["LeftUpLeg"] - joints["RightUpLeg"]) * [1.0, 0.0, 1.0]
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    up = np.tile([0.0, 1.0, 0.0], (len(left), 1))
    axes = np.stack([left, up, np.cross(left, up)], axis=1)
    relative = np.stack([joints[name] - joints["Hips"] for name in JOINTS], axis=1)
    return np.einsum("nij,nkj->nki", axes, relative)


def moving_mean(values: np.ndarray, width: int) -> np.ndarray:
    """Return the moving mean of each column. The first and the last value continue before and after the data."""
    padded = np.pad(values, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(column, np.full(width, 1.0 / width), "valid") for column in padded.T], axis=1)


def steady_part(hips: np.ndarray, body: np.ndarray) -> slice:
    """Return the longest part of a walk without a stop, a quick turn, or a jump of a joint.

    If the part has more than :data:`LONGEST` frames, the result is its middle.

    In the steady part, the speed of the hips is more than 0.5 m/s, and 0.6 to 1.5 times the usual speed. The usual
    speed is the median of all speeds above 0.3 m/s. The direction changes by less than 30 degrees in one second. No
    joint moves more than 11 cm between two frames.
    """
    velocity = np.gradient(hips[:, [0, 2]] * UNIT, axis=0) * FRAME_RATE
    speed = np.linalg.norm(moving_mean(velocity, FRAME_RATE // 4 + 1), axis=1)
    usual = np.median(speed[speed > 0.3]) if (speed > 0.3).any() else np.inf
    direction = np.unwrap(np.arctan2(*moving_mean(velocity, FRAME_RATE + 1).T))
    turn = np.abs(np.degrees(np.gradient(direction))) * FRAME_RATE
    jump = np.linalg.norm(np.diff(body, axis=0), axis=2).max(axis=1)
    jump = np.maximum(np.append(0.0, jump), np.append(jump, 0.0))
    steady = (speed > max(0.5, 0.6 * usual)) & (speed < 1.5 * usual) & (turn < 30.0) & (jump < 2.0)
    changes = np.flatnonzero(np.diff(np.concatenate([[False], steady, [False]]))).reshape(-1, 2)
    if not len(changes):
        return slice(0, 0)
    first, last = changes[np.argmax(changes[:, 1] - changes[:, 0])]
    first += max(0, (last - first - LONGEST) // 2)
    return slice(first, min(last, first + LONGEST))


def walks(directory: Path) -> dict[str, np.ndarray]:
    """Return the steady part of each walk in the database that is long enough, as 16-bit integers."""
    index = (directory / "cmu-mocap-index-text.txt").read_text(errors="replace")
    result = {}
    for subject, trial, description in re.findall(r"(?m)^\s*(\d+)_(\d+)[ \t]+(.*?)\s*$", index):
        path = directory / "data" / f"{int(subject):03d}" / f"{subject}_{trial}.bvh"
        if subject == REPEATED or not WALK.fullmatch(description):
            continue
        joints = joint_positions(path.read_text())
        body = body_positions(joints)
        part = body[steady_part(joints["Hips"], body)]
        if len(part) >= SHORTEST:
            rows = part[::STEP].reshape(-1, 3 * len(JOINTS)) * UNIT * 1e4
            result[f"{subject}_{trial}"] = np.round(rows).astype("<i2")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Write the file from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("database", type=Path, help="The directory of the BVH version of the database.")
    parser.add_argument("output", type=Path, help="The .npz file to write.")
    args = parser.parse_args(argv)
    result = walks(args.database)
    np.savez_compressed(args.output, **result)  # ty: ignore[invalid-argument-type] - numpy types **kwds loosely.
    subjects = {name.split("_")[0] for name in result}
    print(f"{len(result)} walks of {len(subjects)} subjects, {sum(map(len, result.values()))} rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
