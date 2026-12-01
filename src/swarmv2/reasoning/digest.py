"""Compact JSON world digest for Layer 3, built for one world of a batched swarm."""
import math

import torch

from swarmv2.config import VehicleConfig
from swarmv2.sim.terrain import Terrain

_LOOKAHEADS_M = (4.0, 8.0, 12.0)  # width_ahead_m[i]: narrowest free width within (previous, this] metres
PROBE_AHEAD_M = torch.arange(0.0, 12.01, 1.0)  # probe stations along the path ahead
_OFFSETS_M = torch.arange(-8.0, 8.01, 1.0)
_CENTER = len(_OFFSETS_M) // 2


def world_view(terrain, w):
    """A one-world Terrain sharing storage with `terrain`."""
    s = slice(w, w + 1)
    return Terrain(terrain.heights[s], terrain.size_m, (terrain.cyl[s], terrain.cyl_mask[s]),
                   (terrain.box[s], terrain.box_mask[s]), (terrain.sph[s], terrain.sph_mask[s]),
                   route=(terrain.route[s], terrain.route_n[s]))


def _terrain_ahead(view, centroid, heading, radius, path=None):
    """Narrowest free corridor width in each look-ahead band, ground slope, and blocked fraction of the sampled
    patch. Widths are probed across the path every metre up to 12 m; path (len(PROBE_AHEAD_M), 2) defaults to the
    straight line along heading."""
    dtype = centroid.dtype
    ahead = PROBE_AHEAD_M.to(dtype)
    if path is None:
        path = centroid[:2] + ahead[:, None] * heading
    path = path.to(dtype)
    tangent = torch.diff(path, dim=0, append=path[-1:] + (path[-1:] - path[-2:-1]))
    tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    side = torch.stack((-tangent[:, 1], tangent[:, 0]), -1)
    offsets = _OFFSETS_M.to(dtype)
    xy = path[:, None] + offsets[None, :, None] * side[:, None]  # (L, O, 2)
    ground = view.height(xy.reshape(1, -1, 2)).reshape(xy.shape[:2])
    z = torch.maximum(centroid[2].expand_as(ground), ground + 1.0)
    pts = torch.cat((xy, z.unsqueeze(-1)), -1).reshape(1, -1, 3)
    free = (view.clearance(pts)[0].reshape(xy.shape[:2]) - radius) > 0.3
    right = torch.cumprod(free[:, _CENTER:].to(torch.int64), 1).sum(1)
    left = torch.cumprod(free[:, :_CENTER + 1].flip(1).to(torch.int64), 1).sum(1)
    width = (left + right - 1).clamp_min(0).to(dtype) * float(offsets[1] - offsets[0])
    bands = [float(width[(ahead > lo) & (ahead <= hi) | ((ahead == 0) & (lo == 0))].min())
             for lo, hi in zip((0.0,) + _LOOKAHEADS_M[:-1], _LOOKAHEADS_M)]
    here = view.height(centroid[None, None, :2])[0, 0]
    far = view.height(xy[-1:, _CENTER][None])[0, 0]
    slope = math.degrees(math.atan2(float(far - here), _LOOKAHEADS_M[-1]))
    return bands, slope, 1.0 - float(free.float().mean())


def build_digest(state, terrain, world, target_p, target_v=None, wind=None, slot_rmse=0.0, t=0.0,
                 prev_target_heading=None, directive=None, memory=(), vehicle=VehicleConfig(), path=None):
    """state: QuadState (W, D, ...); target_p/target_v: (3,) tensors for this world; wind: (3,) mean estimate;
    path: optional route xy (len(PROBE_AHEAD_M), 2) the gap probe follows."""
    p, v = state.p[world].detach(), state.v[world].detach()
    view = world_view(terrain, world)
    centroid = p.mean(0)
    to_target = target_p.to(p) - centroid
    heading = to_target[:2] / to_target[:2].norm().clamp_min(1e-6)
    width, slope, density = _terrain_ahead(view, centroid, heading, vehicle.radius_m, path)
    clearance = view.clearance(p[None])[0].min()
    heading_deg = math.degrees(math.atan2(float(heading[1]), float(heading[0])))
    change = 0.0
    if prev_target_heading is not None:
        change = (heading_deg - prev_target_heading + 180.0) % 360.0 - 180.0
    wind = torch.zeros(3).to(p) if wind is None else wind.to(p)
    r = lambda x, n=2: round(float(x), n)
    return {
        "t": r(t),
        "swarm": {"n": int(p.shape[0]), "centroid": [r(x) for x in centroid],
                  "spread_m": r((p - centroid).norm(dim=-1).max()),
                  "mean_speed_mps": r(v.norm(dim=-1).mean()), "slot_rmse_m": r(slot_rmse),
                  "min_clearance_m": r(clearance - vehicle.radius_m)},
        "target": {"rel": [r(x) for x in to_target], "distance_m": r(to_target.norm()),
                   "heading_deg": r(heading_deg, 1), "heading_change_deg": r(change, 1),
                   "speed_mps": r(0.0 if target_v is None else target_v.norm())},
        "terrain": {"width_ahead_m": [r(x, 1) for x in width], "slope_ahead_deg": r(slope, 1),
                    "obstacle_density": r(density)},
        "wind": {"mean": [r(x) for x in wind], "speed_mps": r(wind.norm())},
        "current": directive, "memory": list(memory),
    }
