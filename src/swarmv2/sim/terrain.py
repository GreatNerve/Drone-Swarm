"""Layer 1 procedural 3D terrain, batched over worlds in torch (world frame: x east, y north, z up).

Per world: a bilinear heightfield heights[w, iy, ix] centred on the origin plus padded, masked analytic
primitives: upright capped cylinders, yawed boxes (canyon walls, gate posts, bars) and spheres, the latter
optionally moving on straight or circular-arc paths. Terrain is a pure function of (family, seed).
Each world also carries a collision-free reference route through the origin: a dense polyline (x, y, AGL ceiling,
static obstacle clearance) every ROUTE_STEP_M.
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
ROUTE_STEP_M, ROUTE_CAP_M = 0.5, 10.0  # dense route spacing; AGL ceiling where nothing overhangs the route
_ROUTE_HALF_M, _LANE_NEED_M = 25.0, 1.5  # straight route half-length; pillar lane clearance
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
    def __init__(self, heights, size_m, cylinders, boxes, spheres, seeds=None, families=None, route=None):
        """route: (points (W,K,3|4), counts (W,)) or None for a straight line along x."""
        self.heights, self.size_m = heights, float(size_m)
        (self.cyl, self.cyl_mask), (self.box, self.box_mask), (self.sph, self.sph_mask) = cylinders, boxes, spheres
        self.half, self.res = self.size_m / 2, self.size_m / (heights.shape[-1] - 1)
        self.seeds, self.families = seeds, families
        self._cache = {}
        if route is None:
            line = np.array(((-_ROUTE_HALF_M, 0.0), (_ROUTE_HALF_M, 0.0)))
            route = _pad_route([_with_cap(_densify(line))] * self.n_worlds, heights.device, heights.dtype)
        self.route, self.route_n = route
        if self.route.shape[-1] == 3:
            xy, cap = self.route[..., :2], self.route[..., 2]
            z = self.height(xy) + cap.clamp(1.0, 3.0)
            clear = self.clearance(torch.cat((xy, z[..., None]), -1), ground=False, moving=False)[0]
            self.route = torch.cat((self.route, clear[..., None]), -1)
        self.route_len = (self.route_n - 1).to(heights.dtype) * ROUTE_STEP_M
        far = torch.arange(self.route.shape[1], device=heights.device)[None] >= self.route_n[:, None]
        self.route_start = self.route[..., :2].norm(dim=-1).masked_fill(far, math.inf).argmin(-1).to(
            heights.dtype) * ROUTE_STEP_M

    @classmethod
    def from_lists(cls, size_m, heights=None, cylinders=None, boxes=None, spheres=None, n_worlds=None,
                   device="cpu", dtype=torch.float32, seeds=None, families=None, route=None):
        """Per-world lists of primitive rows (see module layouts); heights (W,G,G) or None for flat ground;
        route: per-world dense (K,3) arrays (x, y, AGL ceiling) or None."""
        n_worlds = n_worlds or len(next(x for x in (heights, cylinders, boxes, spheres) if x is not None))
        empty = [[] for _ in range(n_worlds)]
        h = torch.zeros(n_worlds, 2, 2) if heights is None else torch.as_tensor(np.asarray(heights))
        return cls(h.to(device=device, dtype=dtype), size_m,
                   _pad(cylinders or empty, 5, device, dtype), _pad(boxes or empty, 7, device, dtype),
                   _pad(spheres or empty, 8, device, dtype), seeds, families,
                   None if route is None else _pad_route(route, device, dtype))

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

    def route_at(self, s):
        """Route rows (W,...,4) at arc length s (W,...), clamped to the ends, linearly interpolated."""
        n = self.route_n.view(-1, *[1] * (s.dim() - 1)).to(s.dtype) - 1
        u = torch.minimum((s / ROUTE_STEP_M).clamp(min=0), n)
        i0 = torch.minimum(u.floor(), (n - 1).clamp(min=0))
        f = (u - i0).unsqueeze(-1)
        i0 = i0.long().reshape(self.n_worlds, -1)
        i1 = torch.minimum(i0 + 1, self.route_n[:, None] - 1)
        pick = lambda i: self.route.gather(1, i[..., None].expand(-1, -1, 4)).reshape(*s.shape, 4)
        return pick(i0) * (1 - f) + pick(i1) * f

    def route_tangent(self, s, half_m=1.0):
        """Unit route direction (W,...,2) at arc length s (increasing s)."""
        return _hat(self.route_at(s + half_m)[..., :2] - self.route_at(s - half_m)[..., :2])

    def clearance(self, points, ground=True, moving=True):
        """Signed distance (W,...) from points (W,...,3) to the nearest surface (negative inside a solid) and
        the unit direction (W,...,3) from the point toward that surface. Ground uses the local-plane distance.
        ground / moving: include the ground / the moving spheres."""
        shape = points.shape[:-1]
        p = points.reshape(self.n_worlds, -1, 3)
        height, gx, gy = self.height_and_grad(p[..., :2])
        inv = torch.rsqrt(1 + gx * gx + gy * gy)
        d_ground = (p[..., 2] - height) * inv if ground else torch.full_like(height, math.inf)
        dir_ground = torch.stack((gx, gy, -torch.ones_like(gx)), -1) * (inv * _sign(d_ground))[..., None]
        dists, dirs = [d_ground[..., None]], [dir_ground[:, :, None]]
        for sdf, prims, mask in ((_sdf_cylinders, self.cyl, self.cyl_mask), (_sdf_boxes, self.box, self.box_mask),
                                 (_sdf_spheres, self.sph, self.sph_mask if moving else self.sph_mask & False)):
            sd, direction = sdf(p[:, :, None, :], prims[:, None])
            dists.append(torch.where(mask[:, None], sd, torch.full_like(sd, math.inf)))
            dirs.append(direction)
        dist, direction = torch.cat(dists, -1), torch.cat(dirs, 2)
        best = dist.argmin(-1)
        nearest = direction.gather(2, best[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
        return dist.gather(-1, best[..., None])[..., 0].reshape(shape), nearest.reshape(*shape, 3)

    def raycast(self, origins, dirs, max_range, march_step_m=0.5, budget=8_000_000, k_nearest=(8, 8, 4),
                bisections=3):
        """Distance (W,D,R) along unit rays dirs (W,D,R,3) from origins (W,D,3), capped at max_range.
        Exact for cylinders, boxes and spheres among the k_nearest of each kind per drone (all of them when no
        more than k lie within range); ground is marched inside the local height band, bisected, then refined
        by a secant step (exact on planes)."""
        n_w, n_d, n_r, _ = dirs.shape
        t = self._ray_ground(origins, dirs, max_range, math.ceil(max_range / march_step_m) + 1, bisections)
        kinds = ((self.cyl, self.cyl_mask, _bound_cylinders, self._ray_cylinders, k_nearest[0]),
                 (self.box, self.box_mask, _bound_boxes, self._ray_boxes, k_nearest[1]),
                 (self.sph, self.sph_mask, _bound_spheres, self._ray_spheres, k_nearest[2]))
        t = t.reshape(n_w * n_d, n_r)
        flat_o, flat_d = origins.reshape(-1, 3), dirs.reshape(-1, n_r, 3)
        for prims, mask, bound_fn, ray_fn, k in kinds:
            if not bool(mask.any()):
                continue
            bound = bound_fn(origins, prims)
            reach = (mask[:, None] & (bound <= max_range)).reshape(n_w * n_d, -1)
            pairs = reach.any(-1).nonzero()[:, 0]  # only drones with a primitive of this kind in range
            if pairs.numel() == 0:
                continue
            chunk = max(1, budget // (n_r * min(k, prims.shape[1])))
            for s in range(0, pairs.numel(), chunk):
                pc = pairs[s:s + chunk]
                sel, sel_mask = _nearest(prims[pc // n_d], reach[pc], bound.reshape(n_w * n_d, -1)[pc], k)
                hit = ray_fn(flat_o[pc, None], flat_d[pc, None], sel[:, None], sel_mask[:, None], max_range)
                t[pc] = torch.minimum(t[pc], hit[:, 0])
        return t.reshape(n_w, n_d, n_r)

    def _ground_cache(self, max_range):
        key = float(max_range)
        if key not in self._cache:
            h = self.heights
            n_w, g = h.shape[0], h.shape[-1]
            h00, h10, h01, h11 = h[:, :-1, :-1], h[:, :-1, 1:], h[:, 1:, :-1], h[:, 1:, 1:]
            table = torch.stack((h00, h10 - h00, h01 - h00, h11 - h10 - h01 + h00), -1)
            k = math.ceil(max_range / self.res) + 1  # band of heights a ray from this cell can reach
            if k <= (g - 1) // 2:
                hmax = torch.nn.functional.max_pool2d(h[:, None], 2 * k + 1, 1, k)[:, 0]
                hmin = -torch.nn.functional.max_pool2d(-h[:, None], 2 * k + 1, 1, k)[:, 0]
            else:
                hmax = h.amax((1, 2), keepdim=True).expand_as(h)
                hmin = h.amin((1, 2), keepdim=True).expand_as(h)
            self._cache[key] = (table.reshape(n_w * (g - 1) ** 2, 4), hmax.reshape(n_w, -1), hmin.reshape(n_w, -1))
        return self._cache[key]

    def _height_flat(self, table, x, y, cell0):
        """Bilinear height at (x, y) (M,S) from the per-cell coefficient table; cell0 (M,1) offsets each world."""
        g = self.heights.shape[-1]
        u = x.add(self.half).div_(self.res).clamp_(0, g - 1)
        v = y.add(self.half).div_(self.res).clamp_(0, g - 1)
        iu, iv = u.floor().clamp_(max=g - 2), v.floor().clamp_(max=g - 2)
        fx, fy = u.sub_(iu), v.sub_(iv)
        c = table[iv.mul_(g - 1).add_(iu).long().add_(cell0)]
        a, bx, by, bxy = c.unbind(-1)
        return torch.addcmul(bx, bxy, fy).mul_(fx).add_(a).addcmul_(by, fy)

    def _ray_ground(self, o, d, max_range, steps, bisections=3):
        n_w, n_d, n_r, _ = d.shape
        g = self.heights.shape[-1]
        table, hmax_map, hmin_map = self._ground_cache(max_range)
        idx = ((o[..., :2] + self.half) / self.res).round().clamp(0, g - 1).long()
        cell = idx[..., 1] * g + idx[..., 0]
        hmax, hmin = hmax_map.gather(1, cell)[..., None], hmin_map.gather(1, cell)[..., None]
        oz, dz = o[..., 2:3], d[..., 2]
        down = dz < -_TINY
        rate = torch.where(down, -dz, torch.ones_like(dz))
        t_enter = torch.where(oz > hmax, torch.where(down, (oz - hmax) / rate, torch.full_like(dz, math.inf)),
                              torch.zeros_like(dz))
        t_end = torch.where(down, ((oz - hmin) / rate).clamp(max=max_range), torch.full_like(dz, max_range))
        t_end = torch.maximum(t_end, t_enter.clamp(max=max_range))
        t = torch.full_like(dz, max_range)
        active = (t_enter <= max_range).reshape(-1).nonzero()[:, 0]
        if active.numel() == 0:
            return t
        world = active // (n_d * n_r)
        o_s = o.reshape(-1, 3)[active // n_r]
        d_s = d.reshape(-1, 3)[active]
        te, tn = t_enter.reshape(-1)[active], t_end.reshape(-1)[active]

        cell0 = (world * (g - 1) ** 2)[:, None]

        def at(tt):
            x, y, z = (torch.addcmul(o_s[:, k:k + 1], d_s[:, k:k + 1], tt) for k in range(3))
            return z.sub_(self._height_flat(table, x, y, cell0))

        frac_steps = torch.arange(steps, device=o.device, dtype=o.dtype) / (steps - 1)
        ts = te[:, None] + (tn - te)[:, None] * frac_steps
        f = at(ts)
        below = f <= 0
        first = below.int().argmax(-1, keepdim=True)
        lo_i = (first - 1).clamp(min=0)
        t_lo, t_hi = ts.gather(1, lo_i), ts.gather(1, first)
        f_lo, f_hi = f.gather(1, lo_i), f.gather(1, first)
        for _ in range(bisections):
            mid = (t_lo + t_hi) / 2
            f_mid = at(mid)
            go_hi = f_mid <= 0
            t_hi, f_hi = torch.where(go_hi, mid, t_hi), torch.where(go_hi, f_mid, f_hi)
            t_lo, f_lo = torch.where(go_hi, t_lo, mid), torch.where(go_hi, f_lo, f_mid)
        gap = f_lo - f_hi
        usable = gap.abs() > _TINY
        frac = torch.where(usable, f_lo / torch.where(usable, gap, torch.ones_like(gap)), torch.zeros_like(gap))
        hit = (t_lo + (t_hi - t_lo) * frac.clamp(0, 1))[:, 0]
        hit = torch.where(first[:, 0] == 0, ts[:, 0], hit)
        hit = torch.where(below.any(-1), hit, torch.full_like(hit, max_range))
        return t.reshape(-1).index_put((active,), hit).reshape(n_w, n_d, n_r)

    def _ray_spheres(self, o, d, prims, mask, max_range):
        c, r = prims[..., :3], prims[..., 3]
        oc = o[:, :, None, :] - c  # (W,dc,N,3)
        b = torch.einsum("wdri,wdni->wdrn", d, oc)
        disc = b * b - ((oc * oc).sum(-1) - r * r)[:, :, None]
        root = disc.clamp(min=0).sqrt()
        hit = (disc >= 0) & (root - b >= 0) & mask[:, :, None]
        return self._first_hit(hit, -b - root, max_range)

    def _ray_cylinders(self, o, d, prims, mask, max_range):
        cx, cy, z0, z1, r = (prims[..., k][:, :, None, :] for k in range(5))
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
        return self._first_hit(ok & (t_out >= t_in.clamp(min=0)) & mask[:, :, None], t_in, max_range)

    def _ray_boxes(self, o, d, prims, mask, max_range):
        cx, cy, cz, hx, hy, hz, yaw = (prims[..., k][:, :, None, :] for k in range(7))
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
        return self._first_hit((t_out >= t_in.clamp(min=0)) & mask[:, :, None], t_in, max_range)

    @staticmethod
    def _first_hit(hit, t_in, max_range):
        t = torch.where(hit, t_in.clamp(min=0), torch.full_like(t_in, max_range))
        return t.min(-1).values.clamp(max=max_range)


def _bound_cylinders(o, c):
    """Distance (W,dc,N) from origins (W,dc,3) to each capped cylinder (0 inside)."""
    rho = torch.hypot(o[..., 0, None] - c[:, None, :, 0], o[..., 1, None] - c[:, None, :, 1])
    dz = (o[..., 2, None] - (c[:, None, :, 2] + c[:, None, :, 3]) / 2).abs() - (c[:, None, :, 3] - c[:, None, :, 2]) / 2
    return torch.hypot((rho - c[:, None, :, 4]).clamp(min=0), dz.clamp(min=0))


def _bound_boxes(o, b):
    cs, sn = torch.cos(b[:, None, :, 6]), torch.sin(b[:, None, :, 6])
    dx, dy = o[..., 0, None] - b[:, None, :, 0], o[..., 1, None] - b[:, None, :, 1]
    qx = (cs * dx + sn * dy).abs() - b[:, None, :, 3]
    qy = (-sn * dx + cs * dy).abs() - b[:, None, :, 4]
    qz = (o[..., 2, None] - b[:, None, :, 2]).abs() - b[:, None, :, 5]
    return torch.stack((qx, qy, qz), -1).clamp(min=0).norm(dim=-1)


def _bound_spheres(o, s):
    return ((o[:, :, None, :] - s[:, None, :, :3]).norm(dim=-1) - s[:, None, :, 3]).clamp(min=0)


def _nearest(prims, reach, bound, k):
    """prims (M,N,P), reach and bound (M,N): the k closest reachable primitives per row."""
    if prims.shape[1] <= k:
        return prims, reach
    idx = bound.masked_fill(~reach, math.inf).topk(k, -1, largest=False).indices
    return prims.gather(1, idx[..., None].expand(-1, -1, prims.shape[-1])), reach.gather(1, idx)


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


def _pad_route(rows, device, dtype):
    k = max(len(r) for r in rows)
    data = np.stack([np.concatenate((r, np.repeat(r[-1:], k - len(r), 0))) for r in rows])
    return (torch.as_tensor(data, dtype=dtype, device=device),
            torch.as_tensor([len(r) for r in rows], device=device))


def _densify(pts):
    pts = np.asarray(pts, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = pts[np.concatenate(([True], seg > 1e-6))]
    cum = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    s = np.arange(0.0, cum[-1] + 1e-9, ROUTE_STEP_M)
    return np.stack([np.interp(s, cum, pts[:, k]) for k in (0, 1)], -1)


def _with_cap(xy, cap=ROUTE_CAP_M):
    return np.concatenate((xy, np.broadcast_to(cap, (len(xy),))[:, None]), 1)


def _overhead_cap(xy, boxes, heights, size, corridor=2.5, margin=1.1, slope=0.5):
    """AGL ceiling along xy (K,2) under boxes that overhang the route, eased in at `slope` m per m of route."""
    cap = np.full(len(xy), ROUTE_CAP_M)
    if not boxes:
        return cap
    b, ground = np.asarray(boxes, dtype=float), _ground_at(heights, size, xy)[:, None]
    cs, sn, bottom = np.cos(b[:, 6]), np.sin(b[:, 6]), b[:, 2] - b[:, 5]
    dx, dy = xy[:, 0, None] - b[:, 0], xy[:, 1, None] - b[:, 1]
    qx = np.maximum(np.abs(cs * dx + sn * dy) - b[:, 3], 0)
    qy = np.maximum(np.abs(-sn * dx + cs * dy) - b[:, 4], 0)
    over = (np.hypot(qx, qy) < corridor) & (bottom > ground + 0.5)
    hit = np.where(over, bottom - ground - margin, np.inf).min(1)
    s = np.arange(len(xy)) * ROUTE_STEP_M
    return np.minimum(cap, (hit[None] + slope * np.abs(s[:, None] - s[None])).min(1))


def _pillar_lane(cyl, along, across, half_m=30.0):
    """Lane both ways from the origin along `along`: a lateral offset per metre chosen by dynamic programming to keep
    _LANE_NEED_M from every pillar, stay near the axis and shift at most 0.5 m per metre."""
    c, ys, xs = np.asarray(cyl, dtype=float), np.arange(-8.0, 8.01, 0.5), np.arange(1.0, half_m + 0.01, 1.0)

    def side(sign):
        pts = sign * xs[:, None, None] * along + ys[None, :, None] * across
        clear = (np.hypot(pts[..., 0, None] - c[:, 0], pts[..., 1, None] - c[:, 1]) - c[:, 4]).min(-1)
        node = np.where(clear < _LANE_NEED_M, 1e3, 0.05 * np.abs(ys) + 2.0 / np.maximum(clear, 0.1))
        total, back = np.where(np.isclose(ys, 0.0), 0.0, np.inf), []
        for k in range(len(xs)):
            cand = np.stack((np.r_[np.inf, total[:-1]] + 0.5, total, np.r_[total[1:], np.inf] + 0.5))
            arg = cand.argmin(0)
            back.append(arg - 1)
            total = cand[arg, np.arange(len(ys))] + node[k]
        j, out = int(total.argmin()), []
        for k in reversed(range(len(xs))):
            out.append(pts[k, j])
            j += back[k][j]
        return np.array(out[::-1])

    return np.concatenate((side(-1.0)[::-1], np.zeros((1, 2)), side(1.0)))


def _relax(xy, heights, cyl, box, size, need=1.6, iters=30):
    """Push route points away from standing obstacles closer than `need`, smooth, and resample."""
    floor = [b for b in box if b[2] - b[5] < 0]
    if not (cyl or floor):
        return xy
    t = Terrain.from_lists(size, heights[None], [cyl], [floor], dtype=torch.float64)
    p = torch.as_tensor(xy)[None]
    for _ in range(iters):
        z = t.height(p) + 2.0
        c, d = t.clearance(torch.cat((p, z[..., None]), -1), ground=False)
        p = p - d[..., :2] * (need - c).clamp(0, 0.25)[..., None]
        p[:, 1:-1] = 0.5 * p[:, 1:-1] + 0.25 * (p[:, :-2] + p[:, 2:])
    return _densify(p[0].numpy())


def _build_world(family, rng, cfg):
    half = cfg.size_m / 2
    amp = cfg.max_height_m * rng.uniform(0.4, 1.0) if family == "rolling" else _FLAT_AMPLITUDE_M[family]
    heights = amp * _value_noise(rng, cfg.cells)
    cyl, box, sph = [], [], []
    waypoints = None
    theta = rng.uniform(0, 2 * math.pi)
    along, across = np.array((math.cos(theta), math.sin(theta))), np.array((-math.sin(theta), math.cos(theta)))
    if family == "pillars":
        count = int(rng.integers(cfg.pillars, 2 * cfg.pillars + 1))
        xy = _scatter(rng, count, half - 1)
        top = _ground_at(heights, cfg.size_m, xy) + rng.uniform(3.0, 8.0, count)
        radius = rng.uniform(*cfg.pillar_radius_m, count)
        cyl = [(x, y, -1.0, z, r) for (x, y), z, r in zip(xy, top, radius)]
        waypoints = _pillar_lane(cyl, along, across)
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
        waypoints = path[np.abs(s) <= half - 4.0]
    elif family == "gates":
        count = int(rng.integers(2, 5))
        spacing = (half - 10.0) / count
        waypoints = [-(half - 4.0) * along, np.zeros(2)]
        for k in range(count):
            s, lat = 8.0 + spacing * k + rng.uniform(-2, 2), rng.uniform(-3, 3)
            gap, z_gap = rng.uniform(3.0, 6.0), rng.uniform(2.5, 5.0)
            for side in (-1, 1):
                c = s * along + (lat + side * (gap / 2 + 0.3)) * across
                box.append((c[0], c[1], (z_gap + 0.5 - 1) / 2, 0.3, 0.3, (z_gap + 0.5 + 1) / 2, theta))
            c = s * along + lat * across
            box.append((c[0], c[1], z_gap + 0.25, 0.3, gap / 2 + 0.6, 0.25, theta))
            waypoints += [(s - 1.0) * along + lat * across, (s + 1.0) * along + lat * across]
        waypoints.append((half - 4.0) * along + lat * across)
        for c in _scatter(rng, int(rng.integers(1, 4)), half - 4):
            box.append((c[0], c[1], rng.uniform(2.5, 5.0), 3.0, 0.3, 0.25, rng.uniform(0, math.pi)))
    elif family == "dynamic":
        count = int(rng.integers(6, 13))
        xy = _scatter(rng, count, half - 2, clear=6.0)
        for (x, y), z in zip(xy, _ground_at(heights, cfg.size_m, xy) + rng.uniform(1.5, 5.0, count)):
            speed, heading = rng.uniform(1.0, 4.0), rng.uniform(0, 2 * math.pi)
            turn = 0.0 if rng.random() < 0.5 else rng.choice((-1, 1)) * rng.uniform(0.1, 0.5)
            sph.append((x, y, z, rng.uniform(0.3, 0.8), speed * math.cos(heading), speed * math.sin(heading), 0.0, turn))
    if waypoints is None:
        waypoints = np.stack((-_ROUTE_HALF_M * along, _ROUTE_HALF_M * along))
    xy = _relax(_densify(waypoints), heights, cyl, box, cfg.size_m)
    return heights, cyl, box, sph, _with_cap(xy, _overhead_cap(xy, box, heights, cfg.size_m))


def mixed_family(seed):
    """The family that 'mixed' terrain draws for this seed."""
    return FAMILIES[int(np.random.default_rng([int(seed), _SALT]).integers(len(FAMILIES)))]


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
    names = [family if family != "mixed" else mixed_family(s) for s in seeds]
    worlds = [_build_world(name, np.random.default_rng([int(s), _SALT, FAMILIES.index(name)]), cfg)
              for s, name in zip(seeds, names)]
    heights, cyl, box, sph, route = (list(x) for x in zip(*worlds))
    return Terrain.from_lists(cfg.size_m, np.stack(heights), cyl, box, sph, device=device, dtype=dtype,
                              seeds=torch.as_tensor(seeds), families=names, route=route)
