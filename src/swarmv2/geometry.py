"""Collision geometry shared by the CLI, the tests and (from Phase 1) the simulator.

Scene obstacles carry presentation hints for the GUI (a building style, a tree model), but anything
that computes uses only these primitives: yawed boxes, upright cylinders and spheres. The viewer scales
each 3D model to exactly the primitive's bounds, so what the GUI shows is what training sees.
"""
import numpy as np

SHAPES = ("box", "cylinder", "sphere")


def minimum_pair_distance(positions):
    """Minimum center-to-center distance over sampled segments, per world in (T, B, N, 3)."""
    if positions.shape[2] < 2:
        return np.full(positions.shape[1], np.inf)
    left, right = np.triu_indices(positions.shape[2], k=1)
    relative = positions[:, :, left] - positions[:, :, right]
    before, change = relative[:-1], np.diff(relative, axis=0)
    fraction = np.clip(-(before * change).sum(-1) / np.maximum((change * change).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(before + fraction[..., None] * change, axis=-1).min(axis=(0, 2))


def primitives(obstacles):
    """Collision primitives for scene obstacles (buildings, pillars, trees, rocks, gates, spheres)."""
    result = []
    for o in obstacles:
        kind = o["kind"]
        if kind == "box":
            result.append({"shape": "box", "center": [o["x"], o["y"], o["base"] + o["sz"] / 2],
                           "size": [o["sx"], o["sy"], o["sz"]], "yaw": o.get("yaw", 0.0), "source": kind})
        elif kind in ("pillar", "tree"):
            result.append({"shape": "cylinder", "center": [o["x"], o["y"], o["base"] + o["height"] / 2],
                           "radius": o["radius"], "height": o["height"], "source": kind})
        elif kind == "rock":
            result.append({"shape": "sphere", "center": [o["x"], o["y"], o["base"] + 0.5 * o["radius"]],
                           "radius": o["radius"], "source": kind})
        elif kind == "sphere":
            result.append({"shape": "sphere", "center": list(o["p"]), "radius": o["radius"], "source": kind})
        elif kind == "gate":
            c, s = np.cos(o.get("yaw", 0.0)), np.sin(o.get("yaw", 0.0))
            half, t, h = o["width"] / 2, o.get("thickness", o.get("post", 0.18)), o["height"]
            for offset in (-half, half):
                result.append({"shape": "box", "center": [o["x"] - s * offset, o["y"] + c * offset, o["base"] + h / 2],
                               "size": [t, t, h], "yaw": o.get("yaw", 0.0), "source": kind})
            result.append({"shape": "box", "center": [o["x"], o["y"], o["base"] + h + t / 2],
                           "size": [t, o["width"] + t, t], "yaw": o.get("yaw", 0.0), "source": kind})
        else:
            raise ValueError(f"unknown obstacle kind {kind!r}")
    return result


def signed_distance(prims, points):
    """Signed distance (m) from each point (N, 3) to the nearest primitive surface; negative inside."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    best = np.full(len(points), np.inf)
    for p in prims:
        center = np.asarray(p["center"], dtype=float)
        rel = points - center
        if p["shape"] == "box":
            c, s = np.cos(p.get("yaw", 0.0)), np.sin(p.get("yaw", 0.0))
            local = np.stack((c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1], rel[:, 2]), axis=1)
            q = np.abs(local) - np.asarray(p["size"], dtype=float) / 2
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            distance = outside + np.minimum(q.max(axis=1), 0.0)
        elif p["shape"] == "cylinder":
            radial = np.linalg.norm(rel[:, :2], axis=1) - p["radius"]
            axial = np.abs(rel[:, 2]) - p["height"] / 2
            q = np.stack((radial, axial), axis=1)
            distance = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        elif p["shape"] == "sphere":
            distance = np.linalg.norm(rel, axis=1) - p["radius"]
        else:
            raise ValueError(f"unknown shape {p['shape']!r}")
        best = np.minimum(best, distance)
    return best


def top_height(prims, x, y):
    """Highest primitive top directly above (x, y), or -inf where there is none (used to lift wind arrows)."""
    top = -np.inf
    for p in prims:
        cx, cy, cz = p["center"]
        if p["shape"] == "box":
            c, s = np.cos(p.get("yaw", 0.0)), np.sin(p.get("yaw", 0.0))
            lx, ly = c * (x - cx) + s * (y - cy), -s * (x - cx) + c * (y - cy)
            if abs(lx) <= p["size"][0] / 2 and abs(ly) <= p["size"][1] / 2:
                top = max(top, cz + p["size"][2] / 2)
        elif p["shape"] == "cylinder":
            if np.hypot(x - cx, y - cy) <= p["radius"]:
                top = max(top, cz + p["height"] / 2)
        elif np.hypot(x - cx, y - cy) <= p["radius"]:
            top = max(top, cz + p["radius"])
    return top


def _ray_sphere(origin, direction, center, radius):
    offset = origin - center
    a = np.einsum("ij,ij->i", direction, direction)
    b = 2.0 * np.einsum("ij,ij->i", offset, direction)
    c = np.einsum("ij,ij->i", offset, offset) - radius ** 2
    discriminant = b ** 2 - 4.0 * a * c
    root = np.sqrt(np.maximum(discriminant, 0.0))
    near = (-b - root) / (2.0 * a)
    far = (-b + root) / (2.0 * a)
    return np.where(discriminant >= 0.0, np.where(near >= 0.0, near, far), np.inf)


def _ray_cylinder(origin, direction, center, radius, height):
    """Upright finite cylinder ray intersection (side and caps)."""
    rel = origin - center
    half_height = height / 2.0
    a = direction[:, 0] ** 2 + direction[:, 1] ** 2
    b = 2.0 * (rel[:, 0] * direction[:, 0] + rel[:, 1] * direction[:, 1])
    c = rel[:, 0] ** 2 + rel[:, 1] ** 2 - radius ** 2
    discriminant = b ** 2 - 4.0 * a * c
    root = np.sqrt(np.maximum(discriminant, 0.0))
    safe_a = np.where(a > 1e-12, a, 1.0)
    candidates = [(-b - root) / (2.0 * safe_a), (-b + root) / (2.0 * safe_a)]
    side_t = np.full(len(origin), np.inf)
    for candidate in candidates:
        point_z = rel[:, 2] + candidate * direction[:, 2]
        valid = (discriminant >= 0.0) & (a > 1e-12) & (candidate >= 0.0) & (np.abs(point_z) <= half_height)
        side_t = np.where(valid & (candidate < side_t), candidate, side_t)
    cap_t = np.full(len(origin), np.inf)
    for sign in (-1.0, 1.0):
        plane = (center[2] + sign * half_height - origin[:, 2]) / np.where(
            np.abs(direction[:, 2]) > 1e-12, direction[:, 2], 1e-12)
        point = origin + plane[:, None] * direction
        radial = np.linalg.norm(point[:, :2] - center[:2], axis=1)
        valid = (np.abs(direction[:, 2]) > 1e-12) & (plane >= 0.0) & (radial <= radius)
        cap_t = np.where(valid & (plane < cap_t), plane, cap_t)
    return np.minimum(side_t, cap_t)


def _ray_box(origin, direction, center, size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    rel = origin - center
    local_origin = np.stack((c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1], rel[:, 2]), axis=1)
    local_direction = np.stack((c * direction[:, 0] + s * direction[:, 1],
                                -s * direction[:, 0] + c * direction[:, 1], direction[:, 2]), axis=1)
    half = np.asarray(size, dtype=float) / 2.0
    t_near = np.full(len(origin), -np.inf)
    t_far = np.full(len(origin), np.inf)
    for axis in range(3):
        moving = np.abs(local_direction[:, axis]) > 1e-12
        inv = np.where(moving, 1.0 / np.where(moving, local_direction[:, axis], 1.0), 0.0)
        first = (-half[axis] - local_origin[:, axis]) * inv
        second = (half[axis] - local_origin[:, axis]) * inv
        low, high = np.minimum(first, second), np.maximum(first, second)
        t_near = np.where(moving, np.maximum(t_near, low), t_near)
        t_far = np.where(moving, np.minimum(t_far, high), t_far)
        outside_slab = ~moving & (np.abs(local_origin[:, axis]) > half[axis])
        t_near = np.where(outside_slab, np.inf, t_near)
    hit = (t_far >= np.maximum(t_near, 0.0)) & (t_near != np.inf)
    distance = np.where(t_near >= 0.0, t_near, t_far)
    return np.where(hit, distance, np.inf)


def raycast_primitives(prims, origins, directions, max_distance=25.0):
    """First hit for each ray against collision primitives.

    Returns (distance, endpoints, primitive_indices). No hit is represented by max_distance and index -1.
    All rays are evaluated in one vectorized pass; origins/directions have shape (R, 3).
    """
    origins = np.atleast_2d(np.asarray(origins, dtype=float))
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    if origins.shape != directions.shape or origins.shape[-1] != 3:
        raise ValueError("origins and directions must both have shape (R, 3)")
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / np.maximum(norms, 1e-12)
    distances = np.full(len(origins), float(max_distance))
    indices = np.full(len(origins), -1, dtype=int)
    for index, primitive in enumerate(prims):
        center = np.asarray(primitive["center"], dtype=float)
        if primitive["shape"] == "sphere":
            candidate = _ray_sphere(origins, directions, center, float(primitive["radius"]))
        elif primitive["shape"] == "cylinder":
            candidate = _ray_cylinder(origins, directions, center, float(primitive["radius"]),
                                      float(primitive["height"]))
        elif primitive["shape"] == "box":
            candidate = _ray_box(origins, directions, center, primitive["size"],
                                 float(primitive.get("yaw", 0.0)))
        else:
            raise ValueError(f"unknown shape {primitive['shape']!r}")
        closer = (candidate >= 0.0) & (candidate < distances)
        distances = np.where(closer, candidate, distances)
        indices = np.where(closer, index, indices)
    endpoints = origins + distances[:, None] * directions
    return distances, endpoints, indices


def raycast_heightfield(height_fn, origins, directions, max_distance=20.0, step_m=0.4):
    """March rays until they meet the heightfield; returns (distance, endpoints)."""
    origins = np.atleast_2d(np.asarray(origins, dtype=float))
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    directions = directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    samples = np.linspace(0.0, float(max_distance), max(2, int(max_distance / step_m) + 1))
    points = origins[:, None, :] + samples[None, :, None] * directions[:, None, :]
    clearance = points[..., 2] - height_fn(points[..., 0], points[..., 1])
    hit = clearance <= 0.0
    any_hit = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    previous = np.maximum(first - 1, 0)
    lower, upper = samples[previous[any_hit]], samples[first[any_hit]]
    hit_origins, hit_directions = origins[any_hit], directions[any_hit]
    for _ in range(8):
        middle = (lower + upper) * 0.5
        probe = hit_origins + middle[:, None] * hit_directions
        above = probe[:, 2] > height_fn(probe[:, 0], probe[:, 1])
        lower, upper = np.where(above, middle, lower), np.where(above, upper, middle)
    distance = np.full(len(origins), float(max_distance))
    distance[any_hit] = (lower + upper) * 0.5
    endpoints = origins + distance[:, None] * directions
    return distance, endpoints
