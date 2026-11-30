"""Layer 1 procedural 3D terrain, batched over worlds in torch (world frame: x east, y north, z up).

Per world: a bilinear heightfield heights[w, iy, ix] centred on the origin plus padded, masked analytic
primitives: upright capped cylinders, yawed boxes (canyon walls, gate posts, bars) and spheres, the latter
optionally moving on straight or circular-arc paths. Terrain is a pure function of (family, seed).
"""
import math
from functools import reduce

import numpy as np
import torch

from swarmv2 import seeds as seed_rules
from swarmv2.config import TerrainConfig

FAMILIES = ("rolling", "canyon", "pillars", "gates", "dynamic")
_SALT = 0x7E44
_BIG = 1e9
_TINY = 1e-12
_CLEAR_M = 5.0  # no primitive is generated this close to the origin, where drones spawn
_FLAT_AMPLITUDE_M = {"canyon": 0.3, "pillars": 1.0, "gates": 0.5, "dynamic": 0.5}
# Row layouts: cylinder (x, y, z0, z1, r); box (cx, cy, cz, hx, hy, hz, yaw); sphere (x, y, z, r, vx, vy, vz, turn rate).


def _pad(rows, width, device, dtype):
    n = max(1, max((len(r) for r in rows), default=1))
    data = torch.zeros(len(rows), n, width, dtype=dtype)
    mask = torch.zeros(len(rows), n, dtype=torch.bool)
    for w, r in enumerate(rows):
        if len(r):
            data[w, :len(r)] = torch.as_tensor(np.asarray(r, dtype=np.float64), dtype=dtype)
            mask[w, :len(r)] = True
    return data.to(device), mask.to(device)


def _hat(v, eps=1e-9):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def _sign(x):
    return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)


def _sdf_cylinders(p, c):
    """p (W,M,1,3), c (W,1,N,5): signed distance and unit direction from p toward the nearest surface point."""
    dx, dy = p[..., 0] - c[..., 0], p[..., 1] - c[..., 1]
    dz = p[..., 2] - (c[..., 2] + c[..., 3]) / 2
    rho = torch.hypot(dx, dy)
    qx, qy = rho - c[..., 4], dz.abs() - (c[..., 3] - c[..., 2]) / 2
    outside = (qx > 0) | (qy > 0)
    radial = qx > qy
    mr = torch.where(outside, -qx.clamp(min=0), torch.where(radial, -qx, torch.zeros_like(qx)))
    mz = torch.where(outside, -_sign(dz) * qy.clamp(min=0), torch.where(radial, torch.zeros_like(qy), -_sign(dz) * qy))
    sd = torch.where(outside, torch.hypot(qx.clamp(min=0), qy.clamp(min=0)), torch.maximum(qx, qy))
    ok = rho > 1e-9
    ux = torch.where(ok, dx / rho.clamp(min=1e-9), torch.ones_like(dx))
    uy = torch.where(ok, dy / rho.clamp(min=1e-9), torch.zeros_like(dy))
    return sd, _hat(torch.stack((mr * ux, mr * uy, mz), -1))


def _sdf_boxes(p, b):
    """p (W,M,1,3), b (W,1,N,7)."""
    cs, sn = torch.cos(b[..., 6]), torch.sin(b[..., 6])
    dx, dy = p[..., 0] - b[..., 0], p[..., 1] - b[..., 1]
    local = torch.stack((cs * dx + sn * dy, -sn * dx + cs * dy, p[..., 2] - b[..., 2]), -1)
    q = local.abs() - b[..., 3:6]
    outside = (q > 0).any(-1)
    sg = _sign(local)
    inside_vec = torch.nn.functional.one_hot(q.argmax(-1), 3).to(q.dtype) * (-sg * q)
    vec = torch.where(outside[..., None], -sg * q.clamp(min=0), inside_vec)
    sd = torch.where(outside, q.clamp(min=0).norm(dim=-1), q.max(-1).values)
    world = torch.stack((cs * vec[..., 0] - sn * vec[..., 1], sn * vec[..., 0] + cs * vec[..., 1], vec[..., 2]), -1)
    return sd, _hat(world)


def _sdf_spheres(p, s):
    """p (W,M,1,3), s (W,1,N,8)."""
    to_center = s[..., :3] - p
    sd = to_center.norm(dim=-1) - s[..., 3]
    return sd, _hat(to_center) * _sign(sd)[..., None]


class Terrain:
    def __init__(self, heights, size_m, cylinders, boxes, spheres, seeds=None, families=None):
        self.heights, self.size_m = heights, float(size_m)
        (self.cyl, self.cyl_mask), (self.box, self.box_mask), (self.sph, self.sph_mask) = cylinders, boxes, spheres
        self.half, self.res = self.size_m / 2, self.size_m / (heights.shape[-1] - 1)
        self.seeds, self.families = seeds, families

    @classmethod
    def from_lists(cls, size_m, heights=None, cylinders=None, boxes=None, spheres=None, n_worlds=None,
                   device="cpu", dtype=torch.float32, seeds=None, families=None):
        """Per-world lists of primitive rows (see module layouts); heights (W,G,G) or None for flat ground."""
        n_worlds = n_worlds or len(next(x for x in (heights, cylinders, boxes, spheres) if x is not None))
        empty = [[] for _ in range(n_worlds)]
        h = torch.zeros(n_worlds, 2, 2) if heights is None else torch.as_tensor(np.asarray(heights))
        return cls(h.to(device=device, dtype=dtype), size_m,
                   _pad(cylinders or empty, 5, device, dtype), _pad(boxes or empty, 7, device, dtype),
                   _pad(spheres or empty, 8, device, dtype), seeds, families)

    @property
    def n_worlds(self):
        return self.heights.shape[0]

    def height_and_grad(self, xy):
        """Bilinear ground height and (d/dx, d/dy) at xy (W,...,2); clamped (zero slope) outside the arena."""
        n_w, n_cells = self.n_worlds, self.heights.shape[-1]
        flat = xy.reshape(n_w, -1, 2)
        raw = (flat + self.half) / self.res
        inside = ((raw >= 0) & (raw <= n_cells - 1)).all(-1)
        u = raw.clamp(0, n_cells - 1)
        i0 = u.floor().clamp(max=n_cells - 2)
        f = u - i0
        base = i0[..., 1].long() * n_cells + i0[..., 0].long()
        table = self.heights.reshape(n_w, -1)
        h00, h10 = table.gather(1, base), table.gather(1, base + 1)
        h01, h11 = table.gather(1, base + n_cells), table.gather(1, base + n_cells + 1)
        fx, fy = f[..., 0], f[..., 1]
        height = (1 - fy) * ((1 - fx) * h00 + fx * h10) + fy * ((1 - fx) * h01 + fx * h11)
        gx = torch.where(inside, ((1 - fy) * (h10 - h00) + fy * (h11 - h01)) / self.res, torch.zeros_like(fx))
        gy = torch.where(inside, ((1 - fx) * (h01 - h00) + fx * (h11 - h10)) / self.res, torch.zeros_like(fx))
        shape = xy.shape[:-1]
        return height.reshape(shape), gx.reshape(shape), gy.reshape(shape)

    def height(self, xy):
        return self.height_and_grad(xy)[0]

    def step(self, dt):
        """Advance the moving spheres: they travel the chord of a circular arc, the velocity turns, and they
        reflect off the arena edge."""
        s, m = self.sph, self.sph_mask
        theta = s[..., 7] * dt
        cs, sn = torch.cos(theta / 2), torch.sin(theta / 2)
        vx, vy = s[..., 4], s[..., 5]
        chord = torch.sinc(theta / (2 * math.pi)) * dt * m
        s[..., 0] = s[..., 0] + (cs * vx - sn * vy) * chord
        s[..., 1] = s[..., 1] + (sn * vx + cs * vy) * chord
        s[..., 2] = s[..., 2] + s[..., 6] * dt * m
        cs, sn = torch.cos(theta), torch.sin(theta)
        s[..., 4], s[..., 5] = cs * vx - sn * vy, sn * vx + cs * vy
        for axis in (0, 1):
            over = s[..., axis].abs() > self.half
            s[..., axis] = torch.where(over, s[..., axis].sign() * 2 * self.half - s[..., axis], s[..., axis])
            s[..., 4 + axis] = torch.where(over, -s[..., 4 + axis], s[..., 4 + axis])

    def clearance(self, points):
        """Signed distance (W,...) from points (W,...,3) to the nearest surface (negative inside a solid) and
        the unit direction (W,...,3) from the point toward that surface. Ground uses the local-plane distance."""
        shape = points.shape[:-1]
        p = points.reshape(self.n_worlds, -1, 3)
        height, gx, gy = self.height_and_grad(p[..., :2])
        inv = torch.rsqrt(1 + gx * gx + gy * gy)
        d_ground = (p[..., 2] - height) * inv
        dir_ground = torch.stack((gx, gy, -torch.ones_like(gx)), -1) * (inv * _sign(d_ground))[..., None]
        dists, dirs = [d_ground[..., None]], [dir_ground[:, :, None]]
        for sdf, prims, mask in ((_sdf_cylinders, self.cyl, self.cyl_mask), (_sdf_boxes, self.box, self.box_mask),
                                 (_sdf_spheres, self.sph, self.sph_mask)):
            sd, direction = sdf(p[:, :, None, :], prims[:, None])
            dists.append(torch.where(mask[:, None], sd, torch.full_like(sd, math.inf)))
            dirs.append(direction)
        dist, direction = torch.cat(dists, -1), torch.cat(dirs, 2)
        best = dist.argmin(-1)
        nearest = direction.gather(2, best[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
        return dist.gather(-1, best[..., None])[..., 0].reshape(shape), nearest.reshape(*shape, 3)

    def raycast(self, origins, dirs, max_range, march_step_m=0.5, budget=4_000_000):
        """Distance (W,D,R) along unit rays dirs (W,D,R,3) from origins (W,D,3), capped at max_range.
        Exact for cylinders, boxes and spheres; ground is marched then bisected (exact on planes)."""
        n_w, n_d, n_r, _ = dirs.shape
        steps = math.ceil(max_range / march_step_m) + 1
        width = max(self.cyl.shape[1], self.box.shape[1], self.sph.shape[1], steps)
        chunk = max(1, budget // (n_w * n_r * width))
        out = []
        for s in range(0, n_d, chunk):
            o, d = origins[:, s:s + chunk], dirs[:, s:s + chunk]
            t = self._ray_ground(o, d, max_range, steps)
            for fn in (self._ray_cylinders, self._ray_boxes, self._ray_spheres):
                t = torch.minimum(t, fn(o, d, max_range))
            out.append(t)
        return torch.cat(out, 1)

    def _ray_ground(self, o, d, max_range, steps):
        ts = torch.arange(steps, device=o.device, dtype=o.dtype) * (max_range / (steps - 1))
        pts = o[:, :, None, None, :] + d[:, :, :, None, :] * ts[:, None]  # (W,dc,R,K,3)
        f = pts[..., 2] - self.height(pts[..., :2])
        below = f <= 0
        first = below.int().argmax(-1)
        lo_i = (first - 1).clamp(min=0)
        t_lo, t_hi = ts[lo_i], ts[first]
        f_lo, f_hi = f.gather(-1, lo_i[..., None])[..., 0], f.gather(-1, first[..., None])[..., 0]

        def at(t):
            q = o[:, :, None, :] + d * t[..., None]
            return q[..., 2] - self.height(q[..., :2])

        for _ in range(8):
            mid = (t_lo + t_hi) / 2
            f_mid = at(mid)
            go_hi = f_mid <= 0
            t_hi, f_hi = torch.where(go_hi, mid, t_hi), torch.where(go_hi, f_mid, f_hi)
            t_lo, f_lo = torch.where(go_hi, t_lo, mid), torch.where(go_hi, f_lo, f_mid)
        gap = f_lo - f_hi
        usable = gap.abs() > _TINY
        frac = torch.where(usable, f_lo / torch.where(usable, gap, torch.ones_like(gap)), torch.zeros_like(gap))
        t = t_lo + (t_hi - t_lo) * frac.clamp(0, 1)
        t = torch.where(first == 0, torch.zeros_like(t), t)
        return torch.where(below.any(-1), t, torch.full_like(t, max_range))

    def _ray_spheres(self, o, d, max_range):
        c, r = self.sph[:, None, :, :3], self.sph[:, None, :, 3]
        oc = o[:, :, None, :] - c  # (W,dc,N,3)
        b = torch.einsum("wdri,wdni->wdrn", d, oc)
        disc = b * b - ((oc * oc).sum(-1) - r * r)[:, :, None]
        root = disc.clamp(min=0).sqrt()
        hit = (disc >= 0) & (root - b >= 0) & self.sph_mask[:, None, None]
        return self._first_hit(hit, -b - root, max_range)

    def _ray_cylinders(self, o, d, max_range):
        cx, cy, z0, z1, r = (self.cyl[..., k][:, None, None, :] for k in range(5))
        ox, oy, oz = (o[..., k][:, :, None, None] for k in range(3))
        dx, dy, dz = (d[..., k][..., None] for k in range(3))
        px, py = ox - cx, oy - cy
        a, b, c = dx * dx + dy * dy, px * dx + py * dy, px * px + py * py - r * r
        disc = b * b - a * c
        vertical = a < _TINY
        a_s = torch.where(vertical, torch.ones_like(a), a)
        root = disc.clamp(min=0).sqrt()
        t0 = torch.where(vertical, torch.full_like(b, -_BIG), (-b - root) / a_s)
        t1 = torch.where(vertical, torch.full_like(b, _BIG), (-b + root) / a_s)
        ok = torch.where(vertical, c <= 0, disc >= 0)
        dz_s = torch.where(dz.abs() < _TINY, torch.full_like(dz, _TINY), dz)
        za, zb = (z0 - oz) / dz_s, (z1 - oz) / dz_s
        t_in = torch.maximum(t0, torch.minimum(za, zb))
        t_out = torch.minimum(t1, torch.maximum(za, zb))
        return self._first_hit(ok & (t_out >= t_in.clamp(min=0)) & self.cyl_mask[:, None, None], t_in, max_range)

    def _ray_boxes(self, o, d, max_range):
        cx, cy, cz, hx, hy, hz, yaw = (self.box[..., k][:, None, None, :] for k in range(7))
        ox, oy, oz = (o[..., k][:, :, None, None] for k in range(3))
        dx, dy, dz = (d[..., k][..., None] for k in range(3))
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        px, py = ox - cx, oy - cy
        axes = ((cs * px + sn * py, cs * dx + sn * dy, hx), (-sn * px + cs * py, -sn * dx + cs * dy, hy),
                (oz - cz, dz, hz))
        lows, highs = [], []
        for lo, ld, h in axes:
            ld = torch.where(ld.abs() < _TINY, torch.full_like(ld, _TINY), ld)
            ta, tb = (-h - lo) / ld, (h - lo) / ld
            lows.append(torch.minimum(ta, tb))
            highs.append(torch.maximum(ta, tb))
        t_in, t_out = reduce(torch.maximum, lows), reduce(torch.minimum, highs)
        return self._first_hit((t_out >= t_in.clamp(min=0)) & self.box_mask[:, None, None], t_in, max_range)

    @staticmethod
    def _first_hit(hit, t_in, max_range):
        t = torch.where(hit, t_in.clamp(min=0), torch.full_like(t_in, max_range))
        return t.min(-1).values.clamp(max=max_range)


def _value_noise(rng, cells, octaves=4, base=3, persistence=0.5):
    """Fractal value noise on a cells x cells grid, smoothstep-interpolated, in [0, 1]."""
    t = np.linspace(0.0, 1.0, cells)
    total, amp, norm = np.zeros((cells, cells)), 1.0, 0.0
    for octave in range(octaves):
        n = base * 2 ** octave
        lattice = rng.random((n + 1, n + 1))
        u = t * n
        i0 = np.minimum(u.astype(int), n - 1)
        f = u - i0
        f = f * f * (3 - 2 * f)
        along_x = lattice[:, i0] * (1 - f) + lattice[:, i0 + 1] * f
        total += amp * (along_x[i0, :] * (1 - f)[:, None] + along_x[i0 + 1, :] * f[:, None])
        norm += amp
        amp *= persistence
    return total / norm


def _scatter(rng, count, half, clear=_CLEAR_M):
    out = np.zeros((0, 2))
    while len(out) < count:
        xy = rng.uniform(-half, half, (4 * count, 2))
        out = np.concatenate((out, xy[np.hypot(xy[:, 0], xy[:, 1]) >= clear]))
    return out[:count]


def _ground_at(heights, size, xy):
    n = heights.shape[0]
    idx = np.clip(np.rint((xy + size / 2) / size * (n - 1)).astype(int), 0, n - 1)
    return heights[idx[:, 1], idx[:, 0]]


def _build_world(family, rng, cfg):
    half = cfg.size_m / 2
    amp = cfg.max_height_m * rng.uniform(0.4, 1.0) if family == "rolling" else _FLAT_AMPLITUDE_M[family]
    heights = amp * _value_noise(rng, cfg.cells)
    cyl, box, sph = [], [], []
    theta = rng.uniform(0, 2 * math.pi)
    along, across = np.array((math.cos(theta), math.sin(theta))), np.array((-math.sin(theta), math.cos(theta)))
    if family == "pillars":
        count = int(rng.integers(cfg.pillars, 2 * cfg.pillars + 1))
        xy = _scatter(rng, count, half - 1)
        top = _ground_at(heights, cfg.size_m, xy) + rng.uniform(3.0, 8.0, count)
        radius = rng.uniform(*cfg.pillar_radius_m, count)
        cyl = [(x, y, -1.0, z, r) for (x, y), z, r in zip(xy, top, radius)]
    elif family == "canyon":
        width, wall = cfg.canyon_width_m * rng.uniform(0.8, 1.25), 1.5
        swing, wavelength, phase = rng.uniform(2.0, 6.0), rng.uniform(30.0, 60.0), rng.uniform(0, 2 * math.pi)
        s = np.arange(-half, half + 8.0, 8.0)
        lateral = swing * (np.sin(2 * math.pi * s / wavelength + phase) - math.sin(phase))
        path = s[:, None] * along + lateral[:, None] * across
        depth = cfg.canyon_depth_m
        for a, b in zip(path[:-1], path[1:]):
            seg = b - a
            yaw, mid = math.atan2(seg[1], seg[0]), (a + b) / 2
            normal = np.array((-math.sin(yaw), math.cos(yaw)))
            for side in (-1, 1):
                c = mid + side * normal * (width / 2 + wall / 2)
                box.append((c[0], c[1], (depth - 1) / 2, np.linalg.norm(seg) * 0.6, wall / 2, (depth + 1) / 2, yaw))
    elif family == "gates":
        count = int(rng.integers(2, 5))
        spacing = (half - 10.0) / count
        for k in range(count):
            s, lat = 8.0 + spacing * k + rng.uniform(-2, 2), rng.uniform(-3, 3)
            gap, z_gap = rng.uniform(3.0, 6.0), rng.uniform(2.5, 5.0)
            for side in (-1, 1):
                c = s * along + (lat + side * (gap / 2 + 0.3)) * across
                box.append((c[0], c[1], (z_gap + 0.5 - 1) / 2, 0.3, 0.3, (z_gap + 0.5 + 1) / 2, theta))
            c = s * along + lat * across
            box.append((c[0], c[1], z_gap + 0.25, 0.3, gap / 2 + 0.6, 0.25, theta))
        for c in _scatter(rng, int(rng.integers(1, 4)), half - 4):
            box.append((c[0], c[1], rng.uniform(2.5, 5.0), 3.0, 0.3, 0.25, rng.uniform(0, math.pi)))
    elif family == "dynamic":
        count = int(rng.integers(6, 13))
        xy = _scatter(rng, count, half - 2, clear=6.0)
        for (x, y), z in zip(xy, _ground_at(heights, cfg.size_m, xy) + rng.uniform(1.5, 5.0, count)):
            speed, heading = rng.uniform(1.0, 4.0), rng.uniform(0, 2 * math.pi)
            turn = 0.0 if rng.random() < 0.5 else rng.choice((-1, 1)) * rng.uniform(0.1, 0.5)
            sph.append((x, y, z, rng.uniform(0.3, 0.8), speed * math.cos(heading), speed * math.sin(heading), 0.0, turn))
    return heights, cyl, box, sph


def make_terrain(family, seeds, device="cpu", cfg=None, dtype=torch.float32, split=None):
    """One world per seed. family is one of FAMILIES or 'mixed' (a family drawn from each seed). If split is
    given ('train', 'validation' or 'test'), every seed must belong to it (see swarmv2.seeds)."""
    if family != "mixed" and family not in FAMILIES:
        raise ValueError(f"family must be 'mixed' or one of {FAMILIES}")
    cfg = cfg or TerrainConfig()
    seeds = np.asarray(seeds.cpu() if torch.is_tensor(seeds) else seeds, dtype=np.int64).reshape(-1)
    if split is not None:
        for s in seeds:
            seed_rules.check(s, split)
    names = [family if family != "mixed" else FAMILIES[int(np.random.default_rng([int(s), _SALT]).integers(len(FAMILIES)))]
             for s in seeds]
    worlds = [_build_world(name, np.random.default_rng([int(s), _SALT, FAMILIES.index(name)]), cfg)
              for s, name in zip(seeds, names)]
    heights, cyl, box, sph = (list(x) for x in zip(*worlds))
    return Terrain.from_lists(cfg.size_m, np.stack(heights), cyl, box, sph, device=device, dtype=dtype,
                              seeds=torch.as_tensor(seeds), families=names)
