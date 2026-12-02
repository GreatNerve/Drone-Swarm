"""Formation slot generators and smooth morph interpolation."""
import numpy as np


def formation_offsets(preset, count, scale):
    """Body-frame slot offsets (x forward, y left, z=0) for a formation preset."""
    index = np.arange(count, dtype=float)
    if preset == "COLUMN":
        offsets = np.stack((-index * scale, np.zeros(count)), axis=1)
    elif preset == "LINE":
        offsets = np.stack((np.zeros(count), (index - (count - 1) / 2) * scale), axis=1)
    elif preset == "V_SHAPE":
        rank = np.ceil(index / 2)
        side = np.where(index % 2 == 1, 1.0, -1.0)
        offsets = np.stack((-rank * scale, side * rank * scale), axis=1)
    elif preset == "DIAMOND":
        phase = 4 * index / count
        edge, fraction = np.floor(phase), phase - np.floor(phase)
        corners = np.asarray([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]], dtype=float)
        offsets = corners[edge.astype(int)] * (1 - fraction)[:, None] + \
            corners[edge.astype(int) + 1] * fraction[:, None]
        offsets *= scale * max(1.0, count / 4)
    else:
        raise ValueError(f"unknown formation {preset!r}")
    offsets -= offsets.mean(axis=0)
    return np.concatenate((offsets, np.zeros((count, 1))), axis=1)


def rotate_offsets(offsets, yaw):
    yaw = np.asarray(yaw, dtype=float)[..., None]
    cos, sin = np.cos(yaw), np.sin(yaw)
    x = cos * offsets[..., 0] - sin * offsets[..., 1]
    y = sin * offsets[..., 0] + cos * offsets[..., 1]
    return np.stack((x, y, offsets[..., 2]), axis=-1)


def smooth_morph(old_offsets, new_offsets, progress):
    """Linear morph in slot space; callers typically ramp progress over 1.5 s."""
    progress = np.clip(progress, 0.0, 1.0)
    return old_offsets * (1.0 - progress) + new_offsets * progress
