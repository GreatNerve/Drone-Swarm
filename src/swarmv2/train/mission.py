"""Formation slot-tracking mission on SwarmEnv (Stage B training, Phase 3 gate, Phase 5 runners).

Every world gets a formation target moving back and forth along the terrain's reference route (arc-length
parameterised, speed ramped at ACCEL_MPS2 and slowed for turns, narrow sections and the route ends), slots at target
AGL (capped under overhangs) above the ground under them, a mean wind, an agility alpha and a formation, all drawn from the
world seed. SwarmEnv only resets all worlds at once, so finished worlds are reset here, in place, with new seeds;
time limits are per world.
"""
import math

import numpy as np
import torch

from swarmv2.config import AeroConfig, TerrainConfig
from swarmv2.policy import observations as ob
from swarmv2.policy.wind_estimator import WindEstimatorConfig, WindHistory, step_features
from swarmv2.seeds import training_seeds
from swarmv2.sim import physics
from swarmv2.sim.comms import NeighbourLink
from swarmv2.sim.env import SwarmEnv
from swarmv2.sim.terrain import FAMILIES, ROUTE_STEP_M, Terrain, make_terrain, mixed_family

POPUPS = 2
from swarmv2.viewer.demo import formation_offsets

# family: one of FAMILIES, "mixed", or a tuple of families (seeds are filtered to those families).
DEFAULTS = {"family": "rolling", "flat": False, "wind_mps": (0.0, 0.0), "gusts": True, "crosswind": False,
            "moving_target": True, "formations": ("DIAMOND",), "formation_switch": False, "mode_switch": False,
            "formation_scale_m": 1.6, "target_agl_m": 3.0, "episode_s": 20.0,
            "comms": (0, 0.0, 0.0, 0.0), "comms_random": True, "actuator_noise": (0.0, 0.0, 0.0),
            "popups": 0.0, "leader": 0.0}
# leader: probability per episode that the target manoeuvres: random speed changes at up to 2.5 m/s^2 and sharp
# sideways jinks (bounded by route clearance) every 1.5-4 s
# popups: probability per episode of a sudden obstacle pair appearing ahead of the formation (second one on the dodge side)
# comms: neighbour link delay (control steps), loss prob, GPS pos/vel sigma; comms_random draws each in [0, value]
ACCEL_MPS2, LAT_ACCEL_MPS2, NARROW_GAIN, MIN_SPEED_MPS = 1.0, 1.0, 0.8, 0.5
_BRAKE_LOOK = torch.arange(0, 41) * ROUTE_STEP_M  # look-ahead for braking (covers 6 m/s at ACCEL_MPS2)
HOVER_U = (1 / 3, 0.5, 0.5, 0.5)
SLOT_RATE_MPS, SHIFT_RATE_MPS, AGL_RATE_MPS = 2.0, 1.0, 0.5  # directive changes move slots, never teleport them
_SALT = 0x5107


def options(env=None):
    unknown = set(env or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown mission options {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    return {**DEFAULTS, **(env or {})}


def _allowed(family):
    return None if isinstance(family, str) else set(family)


def pick_seeds(family, candidates, count):
    """The first `count` candidate seeds whose terrain belongs to `family`."""
    allowed, out = _allowed(family), []
    for s in candidates:
        if allowed is None or mixed_family(s) in allowed:
            out.append(int(s))
            if len(out) == count:
                break
    return out


def draw_training_seeds(rng, family, count):
    out = []
    while len(out) < count:
        out += pick_seeds(family, training_seeds(rng, 4 * count + 8), count - len(out))
    return out


def splice_terrain(old, new, idx):
    """Copy of `old` with worlds idx replaced by the worlds of `new` (primitive padding grows as needed)."""
    def rows(a, b):
        n = max(a.shape[1], b.shape[1])
        grow = lambda x: torch.cat((x, x.new_zeros(x.shape[0], n - x.shape[1], *x.shape[2:])), 1)
        out = grow(a)
        out[idx] = grow(b)
        return out

    def route(a, b):
        out = a.new_empty(a.shape[0], max(a.shape[1], b.shape[1]), a.shape[2])
        out[:, :a.shape[1]], out[:, a.shape[1]:] = a, a[:, -1:]
        b = torch.cat((b, b[:, -1:].expand(-1, out.shape[1] - b.shape[1], -1)), 1)
        out[idx] = b
        return out

    heights = old.heights.clone()
    heights[idx] = new.heights
    n = old.route_n.clone()
    n[idx] = new.route_n
    seeds, families = old.seeds.clone(), list(old.families)
    for k, w in enumerate(idx.tolist()):
        seeds[w], families[w] = new.seeds[k], new.families[k]
    return Terrain(heights, old.size_m, (rows(old.cyl, new.cyl), rows(old.cyl_mask, new.cyl_mask)),
                   (rows(old.box, new.box), rows(old.box_mask, new.box_mask)),
                   (rows(old.sph, new.sph), rows(old.sph_mask, new.sph_mask)), seeds, families,
                   (route(old.route, new.route), n))


def _approach(x, goal, max_step):
    """x moved toward goal by at most max_step (euclidean, last dim)."""
    d = goal - x
    return x + d * (max_step / d.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)


class SwarmMission:
    def __init__(self, n_worlds, n_drones, env=None, device="cpu", window=WindEstimatorConfig().window):
        o = self.opts = options(env)
        if not isinstance(o["family"], str) and not set(o["family"]) <= set(FAMILIES):
            raise ValueError(f"families must be among {FAMILIES}")
        self.env = SwarmEnv(n_worlds, n_drones, o["family"] if isinstance(o["family"], str) else "mixed", device,
                            aero=AeroConfig() if o["gusts"] else AeroConfig(sigma_g_mps=0.0),
                            terrain_cfg=TerrainConfig(max_height_m=0.0) if o["flat"] else None, episode_s=math.inf,
                            actuator_noise=o["actuator_noise"])
        self.n_worlds, self.n_drones, self.device, self.window = n_worlds, n_drones, self.env.device, window
        self.episode_s = o["episode_s"]
        self.link = NeighbourLink(n_worlds, n_drones, o["comms"][0], self.env.dt, self.env.device, self.env.dtype)

    # per-drone views of the per-world conditioning
    alpha_d = property(lambda self: self.alpha[:, None].expand(self.n_worlds, self.n_drones))
    agl_d = property(lambda self: self.agl[:, None].expand(self.n_worlds, self.n_drones))
    fw_d = property(lambda self: self.fw[:, None].expand(self.n_worlds, self.n_drones))

    def formation(self, preset, scale=None):
        scale = self.opts["formation_scale_m"] if scale is None else scale
        return torch.as_tensor(formation_offsets(preset, self.n_drones, scale), device=self.device,
                               dtype=self.env.dtype)

    def _attach_popups(self, rows=None):
        t = self.env.terrain
        self.popup_base = t.sph.shape[1]
        sph, mask = rows or (t.sph.new_zeros(self.n_worlds, POPUPS, 8), t.sph_mask.new_zeros(self.n_worlds, POPUPS))
        t.sph, t.sph_mask = torch.cat((t.sph, sph), 1), torch.cat((t.sph_mask, mask), 1)

    def _detach_popups(self):
        t, b = self.env.terrain, self.popup_base
        rows = t.sph[:, b:].clone(), t.sph_mask[:, b:].clone()
        t.sph, t.sph_mask = t.sph[:, :b], t.sph_mask[:, :b]
        return rows

    def reset(self, seeds):
        self.env.reset(seeds)
        self._attach_popups()
        w, d, dev = self.n_worlds, self.n_drones, self.device
        z = lambda *shape: torch.zeros(*shape, device=dev, dtype=self.env.dtype)
        self.env.wind.mean = z(w, 3)
        self.t, self.s, self.vel, self.speed, self.alpha, self.agl, self.fw = (z(w) for _ in range(7))
        self.dir = torch.ones(w, device=dev, dtype=self.env.dtype)
        self.heading, self.center, self.offsets, self.integral = z(w, 2), z(w, 2), z(w, d, 3), z(w, d, 3)
        self.goal_offsets, self.shift, self.goal_shift, self.goal_agl = z(w, d, 3), z(w, 3), z(w, 3), z(w)
        self.speed_cap = torch.full((w,), math.inf, device=dev, dtype=self.env.dtype)
        self.directive_formation, self.home = {}, {}
        self.switch_t, self.switch_alpha, self.switch_offsets = z(w), z(w), z(w, d, 3)
        self.u_prev, self.prev_v = z(w, d, 4), z(w, d, 3)
        self.history = WindHistory((w, d), self.window, dev, self.env.dtype)
        self.timed_out = torch.zeros(w, dtype=torch.bool, device=dev)
        self.popup_t = torch.full((w, POPUPS), math.inf, device=dev, dtype=self.env.dtype)
        self.popup_spec = z(w, POPUPS, 5)
        self.accel = torch.full((w,), ACCEL_MPS2, device=dev, dtype=self.env.dtype)
        self.shift_rate = torch.full((w,), SHIFT_RATE_MPS, device=dev, dtype=self.env.dtype)
        self.jink, self.man_t, self.man_rng = z(w, 3), torch.full((w,), math.inf, device=dev), [None] * w  # ahead m, lateral m, dz m, radius m, approach speed m/s
        self._init_rows(torch.arange(w, device=dev))
        return self.env.observe()

    def reset_worlds(self, mask, seeds):
        """Reset worlds where mask (W,) is true with new seeds (one per reset world); returns fresh observations."""
        env, idx = self.env, mask.nonzero().flatten()
        sub = make_terrain(env.family, seeds, env.device, env.terrain_cfg, env.dtype)
        rows = self._detach_popups()
        env.terrain = splice_terrain(env.terrain, sub, idx)
        self._attach_popups(rows)
        for k, w in enumerate(idx.tolist()):
            env.seeds[w] = int(seeds[k])
        p = env.offsets.expand(len(idx), -1, -1).clone()
        p[..., 2] = sub.height(p[..., :2]) + env.spawn_agl_m
        fresh = physics.hover_state(len(idx), self.n_drones, env.vehicle, env.device, env.dtype, p)
        for name in ("p", "v", "q", "omega", "thrust"):
            value = getattr(env.state, name).clone()
            value[idx] = getattr(fresh, name)
            setattr(env.state, name, value)
        env.wind.gust, env.wind.turb = env.wind.gust.clone(), env.wind.turb.clone()
        env.wind.gust[idx] = env.aero.sigma_g_mps * env.wind._noise(len(idx), 1)
        env.wind.turb[idx] = env.aero.sigma_turb_mps * env.wind._noise(len(idx), self.n_drones)
        env.collided = env.collided & ~mask[:, None]
        env.resample_actuators(mask)
        env._update_clearance()
        self._init_rows(idx)
        return env.observe()

    def _assign(self, w, offsets):
        """offsets reordered so no swap of two drones' new slots lowers the summed squared slot moves; with the
        synchronised straight-line moves of step() this keeps slot paths from crossing (CAPT, Turpin et al. 2014)."""
        cur = self.offsets[w, :, :2]
        order = list(range(self.n_drones))
        cost = lambda i, j: float((cur[i] - offsets[j, :2]).square().sum())
        improved = True
        while improved:
            improved = False
            for i in range(self.n_drones):
                for k in range(i + 1, self.n_drones):
                    a, b = order[i], order[k]
                    if cost(i, b) + cost(k, a) < cost(i, a) + cost(k, b) - 1e-9:
                        order[i], order[k], improved = b, a, True
        return offsets[order]

    def _speed_limits(self):
        """Per route point speed limit (W, K): lateral acceleration in turns and free width in narrow sections."""
        t = self.env.terrain
        s = torch.arange(t.route.shape[1], device=self.device, dtype=self.env.dtype).expand(self.n_worlds, -1) * ROUTE_STEP_M
        a, b, c = (t.route_at(s + ds)[..., :2] for ds in (-2.0, 0.0, 2.0))
        u, v = b - a, c - b
        turn = torch.atan2(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], (u * v).sum(-1)).abs()
        v_turn = (LAT_ACCEL_MPS2 * 2.0 / turn.clamp_min(1e-6)).sqrt()
        self.v_limit = torch.minimum(v_turn, NARROW_GAIN * t.route[..., 3]).clamp_min(MIN_SPEED_MPS)

    def _advance(self, dt):
        """Move the target along the route: ramp toward the cruise speed, brake ahead of slow sections and the route
        end; at an end, turn round (slot offsets mirrored so slots do not jump)."""
        t = self.env.terrain
        ahead = _BRAKE_LOOK.to(self.s)
        to_end = torch.where(self.dir > 0, t.route_len - self.s, self.s)
        idx = ((self.s[:, None] + self.dir[:, None] * ahead) / ROUTE_STEP_M).round().long()
        idx = torch.minimum(idx.clamp_min(0), t.route_n[:, None] - 1)
        lim = self.v_limit.gather(1, idx).masked_fill(ahead > to_end[:, None], 0.0)
        acc = self.accel
        allow = (lim.square() + 2 * acc[:, None] * ahead).sqrt().amin(1)
        allow = torch.minimum(allow, (2 * acc * to_end.clamp_min(0)).sqrt() + 0.05)
        goal = torch.minimum(self.cruise, allow)
        self.vel = torch.minimum(torch.maximum(goal, self.vel - 2 * acc * dt), self.vel + acc * dt)
        self.s = (self.s + self.dir * self.vel * dt).clamp(torch.zeros_like(t.route_len), t.route_len)
        turn = (torch.where(self.dir > 0, t.route_len - self.s, self.s) < 0.05) & (self.vel < 0.3)
        if bool(turn.any()):
            self.dir[turn] = -self.dir[turn]
            self.vel[turn] = 0.0
            for x in (self.offsets, self.goal_offsets, self.switch_offsets):
                x[turn, :, :2] *= -1

    def _init_rows(self, idx):
        o, env = self.opts, self.env
        mask = torch.zeros(self.n_worlds, dtype=torch.bool, device=self.device)
        mask[idx] = True
        for w in idx.tolist():
            c = np.asarray(o["comms"], dtype=float)
            if o["comms_random"]:
                c = c * np.random.default_rng([env.seeds[w], _SALT, 1]).random(4)
            self.link.configure(w, round(c[0]), *c[1:])
        self.link.reset(mask, env.state.p, env.state.v)
        for w in idx.tolist():
            r = np.random.default_rng([env.seeds[w], _SALT, 2])
            self.popup_t[w] = math.inf
            if r.random() < o["popups"]:
                t1 = r.uniform(3.0, max(3.5, self.episode_s - 6.0))
                side = r.choice((-1.0, 1.0))
                self.popup_t[w] = torch.tensor((t1, t1 + r.uniform(0.4, 1.5)))
                self.popup_spec[w, 0] = torch.tensor((r.uniform(5.0, 8.0), side * r.uniform(0.0, 1.0), r.uniform(-0.5, 0.5),
                                                      r.uniform(0.5, 1.0), r.uniform(0.0, 1.5)))
                self.popup_spec[w, 1] = torch.tensor((r.uniform(4.0, 7.0), -side * r.uniform(0.5, 2.0), r.uniform(-0.5, 0.5),
                                                      r.uniform(0.5, 1.0), r.uniform(0.0, 1.5)))
        for w in idx.tolist():
            r = np.random.default_rng([env.seeds[w], _SALT, 3])
            on = r.random() < o["leader"]
            self.man_rng[w] = r if on else None
            self.man_t[w] = r.uniform(1.5, 4.0) if on else math.inf
            self.accel[w] = r.uniform(1.5, 2.5) if on else ACCEL_MPS2
            self.shift_rate[w] = r.uniform(2.0, 3.0) if on else SHIFT_RATE_MPS
            self.jink[w] = 0.0
        t = env.terrain
        t.sph_mask = t.sph_mask.clone()
        t.sph_mask[idx, self.popup_base:] = False
        self._speed_limits()
        for w in idx.tolist():
            r = np.random.default_rng([env.seeds[w], _SALT])
            u = r.random()
            alpha = 0.0 if u < 0.3 else 1.0 if u < 0.6 else r.random()
            self.s[w], self.dir[w] = env.terrain.route_start[w], 1.0 if env.terrain.families[w] == "gates" else r.choice((-1.0, 1.0))
            tan = env.terrain.route_tangent(env.terrain.route_start)[w] * self.dir[w]
            heading = math.atan2(float(tan[1]), float(tan[0]))
            wind_dir = heading + r.choice((-0.5, 0.5)) * math.pi if o["crosswind"] else r.uniform(-math.pi, math.pi)
            wind = r.uniform(*o["wind_mps"])
            presets = o["formations"]
            k = int(r.integers(len(presets)))
            self.alpha[w] = alpha
            self.speed[w] = r.uniform(0.3, 1.0) * ob.cruise_speed_cap(alpha) if o["moving_target"] else 0.0
            env.wind.mean[w] = torch.tensor((wind * math.cos(wind_dir), wind * math.sin(wind_dir), 0.0))
            self.offsets[w] = self.formation(presets[k])
            self.home[w] = (presets[k], o["formation_scale_m"])
            self.switch_t[w] = math.inf
            if o["formation_switch"] or o["mode_switch"]:
                self.switch_t[w] = r.uniform(0.3, 0.7) * self.episode_s
                others = [p for p in presets if p != presets[k]] or list(presets)
                self.switch_offsets[w] = (self.formation(others[int(r.integers(len(others)))])
                                          if o["formation_switch"] else self.offsets[w])
                self.switch_alpha[w] = 1.0 - alpha if o["mode_switch"] else alpha
        mask = torch.zeros(self.n_worlds, dtype=torch.bool, device=self.device)
        mask[idx] = True
        for name in ("t", "vel"):
            getattr(self, name)[idx] = 0.0
        self.agl[idx], self.fw[idx] = o["target_agl_m"], 1.0
        self.goal_agl[idx], self.speed_cap[idx] = self.agl[idx], math.inf
        self.shift[idx], self.goal_shift[idx] = 0.0, 0.0
        self.integral[idx] = 0.0
        self.u_prev, self.prev_v = self.u_prev.clone(), self.prev_v.clone()  # callers may hold these tensors
        self.u_prev[idx] = torch.tensor(HOVER_U, device=self.device, dtype=self.env.dtype)
        self.prev_v[idx] = env.state.v[idx]
        self.timed_out[idx] = False
        for w in idx.tolist():
            self.directive_formation.pop(w, None)
        self.history.reset(mask[:, None].expand(-1, self.n_drones))
        self._update_targets()
        self.goal_offsets[idx] = self.offsets[idx]
        self._spawn(mask)

    def _spawn(self, mask):
        """Put the drones of worlds in mask on their slots, shrinking the formation toward its centre (down to half)
        while a slot is within 0.5 m of a surface; otherwise they keep SwarmEnv's spawn grid. A shrunk formation
        grows back to full size at SLOT_RATE_MPS."""
        env = self.env
        p, todo = env.state.p.clone(), mask.clone()
        for f in (1.0, 0.75, 0.5):
            xy = self.center[:, None] + f * (self.slot[..., :2] - self.center[:, None])
            agl = self.slot[..., 2] - env.terrain.height(self.slot[..., :2])  # slot AGL, capped under overhangs
            cand = torch.cat((xy, (env.terrain.height(xy) + agl).unsqueeze(-1)), -1)
            ok = todo & (env.terrain.clearance(cand)[0].amin(-1) > env.radius + 0.5)
            p[ok], todo = cand[ok], todo & ~ok
            self.offsets[ok] *= f
        env.state.p = p
        env._update_clearance()
        self._update_targets()

    def route_ahead(self, w, ahead_m):
        """Route xy (L, 2) of world w at distances ahead_m (L,) of the target along its direction of travel."""
        s = torch.zeros(self.n_worlds, len(ahead_m), device=self.device, dtype=self.env.dtype)
        s[w] = self.s[w] + self.dir[w] * torch.as_tensor(ahead_m).to(s)
        return self.env.terrain.route_at(s)[w, :, :2] + self.shift[w, :2]

    def _update_targets(self):
        """Slots ride the route: a slot's forward offset is arc length along it (straight past the ends), its lateral
        offset is along the local normal."""
        t = self.env.terrain
        here = t.route_at(self.s)
        h = self.heading = t.route_tangent(self.s) * self.dir[:, None]
        self.center = here[:, :2] + self.shift[:, :2]
        s_d = self.s[:, None] + self.dir[:, None] * self.offsets[..., 0]
        inside = torch.minimum(s_d.clamp_min(0), t.route_len[:, None])
        row, hd = t.route_at(inside), t.route_tangent(inside) * self.dir[:, None, None]
        normal = torch.stack((-hd[..., 1], hd[..., 0]), -1)
        xy = (row[..., :2] + self.shift[:, None, :2] + (s_d - inside)[..., None] * self.dir[:, None, None] * hd
              + self.offsets[..., 1:2] * normal)
        ground, gx, gy = self.env.terrain.height_and_grad(xy)
        agl = torch.minimum((self.agl + self.shift[:, 2])[:, None], row[..., 2]).clamp_min(1.0)
        self.slot = torch.cat((xy, (ground + agl).unsqueeze(-1)), -1)
        v = self.vel[:, None, None] * hd
        self.target_v = torch.cat((v, (gx * v[..., 0] + gy * v[..., 1]).unsqueeze(-1)), -1)
        self.env.set_target(self.slot, self.target_v, torch.atan2(hd[..., 1], hd[..., 0]))

    cruise = property(lambda self: torch.minimum(self.speed, self.speed_cap))

    def set_formation(self, w, preset, scale):
        """Move world w's slots (at SLOT_RATE_MPS) to a new formation; repeated calls with the same one are no-ops."""
        key = (preset, float(scale))
        if key != self.directive_formation.get(w):
            self.directive_formation[w] = key
            self.goal_offsets[w] = self._assign(w, self.formation(*key))

    def apply_directive(self, w, d):
        """Install a verified Layer 3 directive in world w: the target moves to the path point plus
        waypoint_offset_world, AGL and formation change smoothly, the target speed is capped at the cruise cap."""
        self.alpha[w] = d["agility_alpha"]
        self.speed_cap[w] = d["cruise_speed_cap_mps"]
        self.goal_agl[w] = d["target_agl_m"]
        self.goal_shift[w] = torch.as_tensor(d["waypoint_offset_world"], device=self.device, dtype=self.env.dtype)
        self.set_formation(w, d["formation_preset"], d["formation_scale_m"])

    def step(self, ctbr):
        """CTBR (W, D, 4) -> (obs, collided (W, D), done (W,)); done includes the per-world time limit."""
        env = self.env
        prev_v = env.state.v
        obs, collided, done = env.step(ctbr)
        s = env.state
        self.history.push(step_features(s.q, s.v, prev_v, ctbr[..., 0], env.vehicle, env.sim))
        self.link.step(s.p, s.v)
        self.prev_v = prev_v
        self.t = self.t + env.dt
        self._advance(env.dt)
        switch = self.t >= self.switch_t
        if bool(switch.any()):
            new_alpha = self.switch_alpha[switch]
            self.speed[switch] *= ob.cruise_speed_cap(new_alpha) / ob.cruise_speed_cap(self.alpha[switch])
            self.alpha[switch] = new_alpha
            for w in switch.nonzero().flatten().tolist():
                self.goal_offsets[w] = self._assign(w, self.switch_offsets[w])
            self.switch_t[switch] = math.inf
        d = self.goal_offsets - self.offsets  # every slot of a world arrives together (the farthest at SLOT_RATE_MPS)
        far = d.norm(dim=-1).amax(-1, keepdim=True).unsqueeze(-1)
        self.offsets = self.offsets + d * (SLOT_RATE_MPS * env.dt / far.clamp_min(1e-9)).clamp(max=1.0)
        self._manoeuvre()
        self.shift = _approach(self.shift, self.goal_shift + self.jink, (self.shift_rate * env.dt)[:, None])
        self.agl = self.agl + (self.goal_agl - self.agl).clamp(-AGL_RATE_MPS * env.dt, AGL_RATE_MPS * env.dt)
        self._update_targets()
        self.integral = ob.update_integral(self.integral, self.slot - s.p, self.alpha_d, env.dt)
        self._spawn_popups()
        self.timed_out = self.t >= self.episode_s - 1e-6
        return obs, collided, done | self.timed_out

    def _manoeuvre(self):
        """Leader manoeuvres: a new cruise speed, a sideways jink, or a return to the route centre."""
        for w in (self.man_t <= self.t.to(self.man_t)).nonzero().flatten().tolist():
            r = self.man_rng[w]
            self.man_t[w] = float(self.t[w]) + r.uniform(1.5, 4.0)
            kind = r.integers(3)
            if kind == 0:
                self.speed[w] = r.uniform(0.2, 1.0) * float(ob.cruise_speed_cap(self.alpha[w]))
            else:
                room = float(self.env.terrain.route_at(self.s)[w, 3]) - float(self.offsets[w, :, 1].abs().max()) - 1.5
                side = r.uniform(1.5, 3.0) * r.choice((-1.0, 1.0)) if kind == 1 else 0.0
                side = max(-room, min(room, side)) if room > 0 else 0.0
                h = self.heading[w]
                self.jink[w] = torch.cat((torch.stack((-h[1], h[0])) * side, h.new_zeros(1)))

    def _spawn_popups(self):
        """Obstacles that appear ahead of the formation centre (pushed further out if they would land on a drone)."""
        due = (self.popup_t <= self.t[:, None]).nonzero().tolist()
        if not due:
            return
        t, p = self.env.terrain, self.env.state.p
        for w, j in due:
            self.popup_t[w, j] = math.inf
            ahead, lat, dz, rad, speed = self.popup_spec[w, j].tolist()
            h = self.heading[w]
            normal = torch.stack((-h[1], h[0]))
            centre = torch.cat((p[w].mean(0)[:2], self.slot[w, :, 2].mean().view(1)))
            for _ in range(5):
                xy = centre[:2] + ahead * h + lat * normal
                c = torch.cat((xy, centre[2:] + dz))
                if float((p[w] - c).norm(dim=-1).min()) > rad + self.env.radius + 1.0:
                    break
                ahead += 2.0
            row = torch.cat((c, c.new_tensor([rad]), -speed * h, c.new_zeros(2)))
            k = self.popup_base + j
            t.sph[w, k] = row
            t.sph_mask[w, k] = True
