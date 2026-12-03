"""Batched, differentiable copy of SwarmEnv in torch: many flights at once on one device.

Flight response, observations and reward match env.py (tests/test_gpusim.py). Crashes do not end a flight here;
`gaps` gives the smallest surface gap of every drone so a trainer can penalise them smoothly.
"""
import numpy as np
import torch

from .config import REALISTIC_SENSING, Config, sample_sensing
from .env import (CLOSING_SPEED_CAP_M_S, GROUND_HEADWAY_S, GROUND_MARGIN_M, NEIGHBOR_HEADWAY_S, NEIGHBOR_MARGIN_M,
                  OBSTACLE_HEADWAY_S, OBSTACLE_MARGIN_M, OBSTACLE_WEIGHT, REWARD_ERROR_CAP_M, TRACKING_WEIGHT, SwarmEnv)
from .scenarios import formation, scenario_world

NEVER = 1e6
MIN_HISTORY = 4
BLOCK_STEPS = 40  # everything that depends on time alone is computed this many steps ahead
DANGER_OBJECTS = 12  # only the closest objects can be within the reward's danger margin
LOOK_AHEAD = (0.0, 1.0, 2.0, 3.2)
SENSING_KEYS = ("noise", "dropout", "gps_noise", "gps_bias", "packet_loss")
KINDS = ("turn", "terrain_follow", "canyon_run", "agile_leader", "gust")


def limit_norm(vector, limit):
    return vector * (limit / vector.norm(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0)


def closing_risk(gap, closing, base, headway):
    margin = base + headway * closing.clamp(0.0, CLOSING_SPEED_CAP_M_S)
    return (1.0 - gap / margin).clamp(0.0, 1.0) ** 2


class _LimitBlame(torch.autograd.Function):
    @staticmethod
    def forward(ctx, limit, envs, *tensors):
        ctx.limit, ctx.envs = limit, envs
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        flat = [None if g is None else g.reshape(ctx.envs, -1) for g in grads]
        size = sum(f.pow(2).sum(1) for f in flat if f is not None).sqrt()
        share = torch.where(torch.isfinite(size), (ctx.limit / size.clamp(min=1e-30)).clamp(max=1.0), 0.0)[:, None]
        return (None, None, *(None if g is None else (f.nan_to_num(0.0, 0.0, 0.0) * share).view_as(g)
                              for g, f in zip(grads, flat)))


def limit_blame(limit, envs, *tensors):
    """The tensors unchanged; going back, each flight's joint gradient is scaled down to at most `limit`."""
    return _LimitBlame.apply(limit, envs, *tensors)


def practice_shares(rates, focus):
    """Share of practice per flight type: `focus` of it follows the crash rates, the rest is split equally."""
    weights = np.asarray(rates, dtype=float) + 0.02  # one crash in a quiet type must not take it all
    return (1 - focus) / len(weights) + focus * weights / weights.sum()


def build_worlds(config, scenarios, seeds):
    """Obstacles, peaks and failures of every scenario x seed, exactly as SwarmEnv.reset draws them."""
    flights = []
    for scenario in scenarios:
        env = SwarmEnv(config, scenario)
        for seed in seeds:
            env.reset(seed=int(seed))
            flights.append((scenario, env.obstacle_list, env.peaks, env.failed_drone, env.failure_time, env.drift))
    count, rows = len(flights), max(1, max(len(f[1]) for f in flights))
    peaks = max(1, max(len(f[2]) for f in flights))
    w = {"obs_origin": np.zeros((count, rows, 3)), "obs_velocity": np.zeros((count, rows, 3, 3)),
         "obs_turn": np.full((count, rows, 2), NEVER), "obs_start": np.full((count, rows), NEVER),
         "obs_end": np.full((count, rows), -NEVER), "obs_radius": np.full((count, rows), 0.5),
         "peaks": np.tile([0., 0., 0., 1.], (count, peaks, 1)), "failed": np.zeros(count, dtype=np.int64),
         "failure_time": np.full(count, NEVER), "drift": np.zeros((count, 3)),
         "speed": np.zeros(count), "hills": np.zeros(count, dtype=bool)}
    for kind in KINDS:
        w[kind] = np.array([f[0] == kind or (kind == "terrain_follow" and f[0] == "hill_crossing") for f in flights])
    for i, (scenario, obstacles, peak_list, failed, failure_time, drift) in enumerate(flights):
        w["speed"][i] = 0.0 if scenario in ("hold", "pilot") else config.target_speed
        w["hills"][i] = scenario_world(scenario, config.world) == "hills"
        for k, o in enumerate(obstacles):
            velocities = [o.velocity, *(v for _, v in o.turns)]
            w["obs_origin"][i, k] = o.origin
            for j in range(3):
                w["obs_velocity"][i, k, j] = velocities[min(j, len(velocities) - 1)]
            for j, (at, _) in enumerate(o.turns):
                w["obs_turn"][i, k, j] = at
            w["obs_start"][i, k], w["obs_end"][i, k], w["obs_radius"][i, k] = o.start, o.end, o.radius
        for k, peak in enumerate(peak_list):
            w["peaks"][i, k] = peak
        if failed is not None:
            w["failed"][i], w["failure_time"][i], w["drift"][i] = failed, failure_time, drift
    return w


class GpuSwarm:
    def __init__(self, config, scenarios, envs, seeds, device="cpu", sensing=0.0, dtype=torch.float32, seed=0,
                 care=1.0):
        """care: how much of the reward's safety distances to use (1: all, as SwarmEnv)."""
        self.care = care
        self.config, self.envs, self.device, self.sensing, self.dtype = config, envs, device, sensing, dtype
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.pool = {k: torch.as_tensor(v, device=device, dtype=dtype if v.dtype == np.float64 else None)
                     for k, v in build_worlds(config, scenarios, seeds).items()}
        self.worlds = self.pool["speed"].shape[0]
        self.per_type = self.worlds // len(scenarios)
        self.shares = None  # practice share of every flight type; None: equal
        self.world = torch.zeros(envs, dtype=torch.long, device=device)
        self.offsets = self._tensor(formation(config.drones, config.spacing, config.geometry))
        self.behind = self._tensor([config.stand_off, 0., 0.])
        self.wind = self._tensor([0., 1.2, 0.2])
        self.radii = torch.full((envs, config.drones), config.radius, dtype=dtype, device=device)
        n = config.drones
        slowest = max(config.latency, sensing * REALISTIC_SENSING["latency"])
        history = max(MIN_HISTORY, int(round(slowest / config.dt)) + 1)  # broadcasts kept for delayed delivery
        self.eye = torch.eye(n, dtype=torch.bool, device=device)
        self.w = {k: v[torch.zeros(envs, dtype=torch.long, device=device)] for k, v in self.pool.items()}
        self.s = {key: torch.zeros(envs, *shape, dtype=dtype, device=device) for key, shape in {
            "pos": (n, 3), "vel": (n, 3), "cmd": (n, 3), "bias": (n, 3), "fix": (n, 3), "sent_pos": (history, n, 3),
            "sent_vel": (history, n, 3), "heard_pos": (n, n, 3), "heard_vel": (n, n, 3), "heard_step": (n, n)}.items()}
        self.step_count = torch.zeros(envs, dtype=torch.long, device=device)
        self.delay = torch.zeros(envs, dtype=torch.long, device=device)
        self.sense = {k: torch.zeros(envs, dtype=dtype, device=device) for k in SENSING_KEYS}
        self.reset(torch.ones(envs, dtype=torch.bool, device=device))

    def _tensor(self, value):
        return torch.as_tensor(np.asarray(value), dtype=self.dtype, device=self.device)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.generator, dtype=self.dtype, device=self.device)

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.generator, dtype=self.dtype, device=self.device)

    # World -------------------------------------------------------------------------------------------------------

    def ground(self, x, y):
        """Ground height at [..., envs, k] points."""
        hills = self.w["hills"]
        if not self.any_hills:
            return torch.zeros_like(x)
        height = (1.15 * torch.sin(0.55 * x) * (0.7 + 0.3 * torch.cos(0.3 * y)) + 0.75 * torch.sin(0.33 * x + 1.0)
                  + 0.5 * torch.sin(0.95 * x) * torch.cos(0.45 * y) + 0.28 * torch.sin(0.2 * x - 0.28 * y))
        p = self.w["peaks"][:, None]
        radius = ((x[..., None] - p[..., 0]) ** 2 + (y[..., None] - p[..., 1]) ** 2) / (2 * p[..., 3] ** 2)
        height = height + (p[..., 2] * torch.exp(-radius)).sum(-1)
        return torch.where(hills[:, None], height.clamp(min=0.0), torch.zeros_like(height))

    def target(self, t):
        c, w = self.config, self.w
        speed, zero = w["speed"], torch.zeros_like(t)
        x, y, z = 2 + speed * t, zero, zero + c.altitude
        vx, vy, vz = speed, zero, zero
        m = w["turn"]
        y, vy = torch.where(m, 1.8 * torch.sin(t * 0.22), y), torch.where(m, 1.8 * 0.22 * torch.cos(t * 0.22), vy)
        z, vz = torch.where(m, z + 0.35 * torch.sin(t * 0.3), z), torch.where(m, 0.105 * torch.cos(t * 0.3), vz)
        m = w["terrain_follow"]
        y, vy = torch.where(m, 1.2 * torch.sin(t * 0.18), y), torch.where(m, 1.2 * 0.18 * torch.cos(t * 0.18), vy)
        m, centre = w["canyon_run"], x - c.stand_off
        y = torch.where(m, 1.6 * torch.sin(0.22 * centre) + 0.55 * torch.sin(0.48 * centre + 0.7), y)
        vy = torch.where(m, speed * (1.6 * 0.22 * torch.cos(0.22 * centre)
                                     + 0.55 * 0.48 * torch.cos(0.48 * centre + 0.7)), vy)
        m = w["agile_leader"]
        x = torch.where(m, 2 + 0.75 * t + 1.1 * (1 - torch.cos(0.5 * t)), x)
        vx = torch.where(m, 0.75 + 0.55 * torch.sin(0.5 * t), vx)
        y = torch.where(m, 1.5 * torch.sin(0.45 * t) + 0.4 * torch.sin(1.1 * t), y)
        vy = torch.where(m, 0.675 * torch.cos(0.45 * t) + 0.44 * torch.cos(1.1 * t), vy)
        return torch.stack((x, y, z), -1), torch.stack((vx, vy, vz), -1)

    def slots(self, target, velocity):
        c = self.config
        slots = target[..., None, :] - self.behind + self.offsets
        if self.any_hills:
            z = torch.where(self.w["hills"][:, None], self._climbed(slots, velocity), slots[..., 2])
            slots = torch.cat((slots[..., :2], z[..., None]), -1)
        return slots

    def _climbed(self, slots, velocity):
        c = self.config
        fast = velocity[..., :2].norm(dim=-1) >= 0.3
        vx = torch.where(fast, velocity[..., 0], torch.full_like(velocity[..., 0], max(c.target_speed, 1.2)))[..., None]
        vy = torch.where(fast, velocity[..., 1], torch.zeros_like(velocity[..., 1]))[..., None]
        need = torch.stack([self.ground(slots[..., 0] + a * vx, slots[..., 1] + a * vy) for a in LOOK_AHEAD]).amax(0)
        return torch.maximum(slots[..., 2], need + c.radius + 0.22)

    def slot_velocity(self, target, velocity):
        """As SwarmEnv.slot_velocity."""
        c = self.config
        result = velocity[..., None, :].expand(*velocity.shape[:-1], c.drones, 3)
        if self.any_hills:
            flat = target[..., None, :] - self.behind + self.offsets
            level = torch.cat((velocity[..., :2], torch.zeros_like(velocity[..., 2:])), -1)[..., None, :]
            before, after = (self._climbed(flat + t * level, velocity) for t in (c.response_time, c.response_time + c.dt))
            climb = torch.where(self.w["hills"][:, None], (after - before) / c.dt, torch.zeros_like(after))
            result = torch.cat((result[..., :2], (result[..., 2] + climb)[..., None]), -1)
        return result

    def obstacles(self, t):
        w, t = self.w, t[..., None]
        first, second = w["obs_turn"][..., 0], w["obs_turn"][..., 1]
        v = w["obs_velocity"]
        legs = (torch.minimum(t, first) - w["obs_start"], (torch.minimum(t, second) - first).clamp(min=0.0),
                (t - second).clamp(min=0.0))
        position = w["obs_origin"] + sum(v[:, :, j] * legs[j][..., None] for j in range(3))
        velocity = torch.where((t >= second)[..., None], v[:, :, 2],
                               torch.where((t >= first)[..., None], v[:, :, 1], v[:, :, 0]))
        active = (w["obs_start"] <= t) & (t < w["obs_end"])
        return position, velocity, active

    @torch.no_grad()
    def _block(self):
        """Per step ahead: target velocity, slots, objects (position, speed, active), failed drones, time left and the
        velocity change of every substep's gust."""
        c = self.config
        steps = self.step_count + torch.arange(BLOCK_STEPS + 1, device=self.device)[:, None]
        t = steps.to(self.dtype) * c.dt
        target, velocity = self.target(t)
        late = (t - c.dt + 1e-6 >= self.w["failure_time"]) & (steps > 0)
        off = late[..., None] & (torch.arange(c.drones, device=self.device) == self.w["failed"][:, None])
        h = c.dt / c.substeps
        at = (steps - 1).to(self.dtype)[..., None] * c.dt + h * torch.arange(c.substeps, device=self.device)
        blown = (self.w["gust"][:, None] & (at >= 7) & (at < 9)).to(self.dtype)
        parts = (velocity, self.slots(target, velocity), self.slot_velocity(target, velocity), *self.obstacles(t), off, (1 - t / c.duration).clamp(min=0.0),
                 blown[..., None, None] * (self.wind * h))
        return list(zip(*(part.unbind(0) for part in parts)))

    def scene(self):
        """_block's values for the current step."""
        if self._scenes is None or self._at >= len(self._scenes):
            self._scenes, self._at = self._block(), 0
        return self._scenes[self._at]

    def floor(self):
        """Ground height under every drone."""
        if self._floor is None:
            self._floor = self.ground(self.s["pos"][..., 0], self.s["pos"][..., 1])
        return self._floor

    # Episodes ----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def reset(self, mask, worlds=None):
        index = mask.nonzero().squeeze(-1)
        if len(index) == 0:
            return
        c, n, count = self.config, self.config.drones, len(index)
        if worlds is None:
            worlds = self.rng.integers(self.worlds, size=count)
            if self.shares is not None:
                worlds = (self.rng.choice(len(self.shares), size=count, p=self.shares) * self.per_type
                          + worlds % self.per_type)
        self._place(index, torch.as_tensor(worlds, device=self.device))
        sensing = [sample_sensing(self.rng, self.sensing) for _ in range(count)]
        for key in SENSING_KEYS:
            self.sense[key][index] = self._tensor([s.get(key, getattr(c, key)) for s in sensing])
        self.delay[index] = torch.as_tensor([int(round(s.get("latency", c.latency) / c.dt)) for s in sensing],
                                            device=self.device)
        self.step_count[index] = 0
        target, velocity = self.target(torch.zeros(self.envs, dtype=self.dtype, device=self.device))
        s = self.s
        s["pos"][index] = self.slots(target, velocity)[index] + 0.14 * self._rand(count, n, 3) - 0.07
        s["vel"][index] = velocity[index, None].expand(count, n, 3).clone()
        s["cmd"][index] = s["vel"][index]
        s["bias"][index] = self.sense["gps_bias"][index, None, None] * self._randn(count, n, 3)
        s["fix"][index] = s["bias"][index]
        s["sent_pos"][index] = (s["pos"] + s["fix"])[index, None].expand(count, s["sent_pos"].shape[1], n, 3).clone()
        s["sent_vel"][index] = s["vel"][index, None].expand(count, s["sent_pos"].shape[1], n, 3).clone()
        s["heard_pos"][index] = (s["pos"] + s["fix"])[index, None].expand(count, n, n, 3).clone()
        s["heard_vel"][index] = s["vel"][index, None].expand(count, n, n, 3).clone()
        s["heard_step"][index] = 0

    def _place(self, index, worlds):
        self.world[index] = worlds
        for key in self.w:
            self.w[key][index] = self.pool[key][worlds]
        self.any_hills, self._scenes, self._floor = bool(self.w["hills"].any()), None, None

    def scenario(self):
        """Flight type index of every environment."""
        return self.world // self.per_type

    def moment(self, index, mark=None):
        """Everything needed to fly on from `mark` (a mark() of the current flights), one row per environment."""
        state, steps = mark or self.mark()
        return {**{k: v[index].detach() for k, v in state.items()}, "step_count": steps[index],
                "world": self.world[index], "delay": self.delay[index],
                **{f"sense_{k}": v[index] for k, v in self.sense.items()}}

    def mark(self):
        """The current state; steps never change it in place."""
        return self.s, self.step_count

    @torch.no_grad()
    def restore(self, index, moment):
        """Continue environments `index` from saved moments. Call between detach() and the next step."""
        self._place(index, moment["world"])
        self.step_count[index], self.delay[index] = moment["step_count"], moment["delay"]
        for key in self.s:
            self.s[key][index] = moment[key]
        for key in SENSING_KEYS:
            self.sense[key][index] = moment[f"sense_{key}"]

    def detach(self):
        self.s, self._floor = {k: v.detach().clone() for k, v in self.s.items()}, None

    def fade(self, keep):
        """Let only `keep` of the gradient of later steps reach earlier ones."""
        self.s = {k: keep * v + (1 - keep) * v.detach() for k, v in self.s.items()}

    def limit_blame(self, limit, memory=None):
        """Cap what each flight's later steps can send back through its state; returns the capped memory."""
        keys = [k for k, v in self.s.items() if v.requires_grad]
        extra = () if memory is None else (memory,)
        floor, *capped = limit_blame(limit, self.envs, self.floor(), *(self.s[k] for k in keys), *extra)
        self.s, self._floor = {**self.s, **dict(zip(keys, capped))}, floor
        return capped[-1] if extra else None

    def time(self):
        return self.step_count.to(self.dtype) * self.config.dt

    # Observations ------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def _nearest(self, distance, valid, count):
        """Indices [envs, drones, k] of the closest valid rows in sensor range, and which of them exist."""
        distance = torch.where(valid & (distance <= self.config.sensor_range), distance,
                               torch.full_like(distance, float("inf")))
        near, order = distance.topk(min(count, distance.shape[-1]), dim=-1, largest=False)
        return order, torch.isfinite(near)

    def _rows(self, rel, vel, radii, found, count, clean):
        if not clean:
            found = found & (self._rand(*found.shape) >= self.sense["dropout"][:, None, None])
            rel = rel + self.sense["noise"][:, None, None, None] * self._randn(*rel.shape)
        rows = torch.cat((rel, vel, radii[..., None], torch.ones_like(radii)[..., None]), -1) * found[..., None]
        if rows.shape[2] < count:
            rows = torch.cat((rows, rows.new_zeros(*rows.shape[:2], count - rows.shape[2], 8)), 2)
        return rows

    def observe(self, clean=False):
        """Observation dict with every key flattened to [envs * drones, ...]; clean: perfect sensing, as
        SwarmEnv.clean_observations (draws no random numbers)."""
        c, s, n, b = self.config, self.s, self.config.drones, self.envs
        _, slots, slot_velocity, position, speed, active, off, left, _ = self.scene()
        known = ~self.eye & ~off[:, None, :]
        if clean:
            estimates, heard_pos, heard_vel = s["pos"], s["pos"][:, None], s["vel"][:, None]
        else:
            estimates, heard_pos, heard_vel = s["pos"] + s["fix"], s["heard_pos"], s["heard_vel"]
            known = known & ((self.step_count[:, None, None] - s["heard_step"]) * c.dt
                             <= self.delay[:, None, None] * c.dt + c.stale_after + 1e-6)
        height = estimates[..., 2] - self.floor()
        own = torch.cat((slots - estimates, s["vel"], slot_velocity, s["cmd"],
                         self.offsets.expand(b, n, 3), height[..., None], left[:, None, None].expand(b, n, 1)), -1)
        rel, vel = heard_pos - estimates[:, :, None], heard_vel - s["vel"][:, :, None]
        order, found = self._nearest(rel.detach().norm(dim=-1), known, c.neighbors)
        pick = order[..., None].expand(*order.shape, 3)
        neighbors = self._rows(rel.gather(2, pick), vel.gather(2, pick),
                               torch.full_like(order, c.radius, dtype=self.dtype), found, c.neighbors, clean)
        # Every moving object, then the failed drones.
        position, speed = torch.cat((position, s["pos"]), 1), torch.cat((speed, s["vel"]), 1)
        radii = torch.cat((self.w["obs_radius"], self.radii), 1)
        valid = torch.cat((active[:, None].expand(b, n, -1), off[:, None, :] & ~self.eye), -1)
        with torch.no_grad():
            distance = (position[:, None] - s["pos"][:, :, None]).norm(dim=-1)
        order, found = self._nearest(distance, valid, c.obstacles)
        objects = self._rows(self._take(position, order) - s["pos"][:, :, None],
                             self._take(speed, order) - s["vel"][:, :, None],
                             radii.gather(1, order.flatten(1)).view_as(order), found, c.obstacles, clean)
        return {"self": own.flatten(0, 1), "neighbors": neighbors.flatten(0, 1), "obstacles": objects.flatten(0, 1)}

    @staticmethod
    def _take(values, order):
        """Rows `order` [envs, drones, k] of values [envs, rows, 3]."""
        index = order.flatten(1)[..., None].expand(-1, -1, 3)
        return values.gather(1, index).unflatten(1, order.shape[1:])

    # Flight ------------------------------------------------------------------------------------------------------

    def step(self, actions):
        """Fly one control step; returns per-drone reward (without the crash penalty), surface gap and slot error."""
        c, s, b, n = self.config, self.s, self.envs, self.config.drones
        self.step_count, self._at = self.step_count + 1, self._at + 1 if self._scenes else 0
        velocity, slots, _, position, speed, active, off, _, gusts = self.scene()
        previous, care = s["cmd"], self.care
        command = limit_norm(actions.reshape(b, n, 3) * c.max_speed, c.max_speed)
        command = torch.where(off[..., None], self.w["drift"][:, None].expand(b, n, 3), command)
        pos, vel, h = s["pos"], s["vel"], c.dt / c.substeps
        for push in gusts.unbind(1):
            wanted = command - vel  # reached at response_time, or slower at the acceleration limit
            gain = (c.max_accel * h / wanted.norm(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(max=h / c.response_time)
            vel = torch.addcmul(vel, wanted, gain) + push
            pos = torch.add(pos, vel, alpha=h)
        errors = (pos - slots).norm(dim=-1)
        velocity_error = (vel - velocity[:, None]).norm(dim=-1)
        differences = (command - previous).norm(dim=-1) / c.dt

        offset, relative = pos[:, :, None] - pos[:, None], vel[:, :, None] - vel[:, None]
        pair = offset.norm(dim=-1)
        closing = -(offset * relative).sum(-1) / pair.clamp(min=1e-9)
        pair_gap = torch.where(self.eye, torch.full_like(pair, 1e3), pair - 2 * c.radius)
        pair_risk = closing_risk(pair_gap, closing, care * NEIGHBOR_MARGIN_M, care * NEIGHBOR_HEADWAY_S)
        proximity = NEIGHBOR_MARGIN_M ** 2 * pair_risk.amax(-1)

        ahead = torch.cat((pos, pos + 0.05 * vel), 1)
        floor, floor_ahead = self.ground(ahead[..., 0], ahead[..., 1]).chunk(2, 1)
        height = pos[..., 2] - floor
        rise = (floor_ahead - floor) / 0.05
        danger = closing_risk(height - c.radius, rise - vel[..., 2], care * GROUND_MARGIN_M, care * GROUND_HEADWAY_S)

        to_failed = torch.where(off[:, None, :] & ~self.eye, pair_gap, torch.full_like(pair_gap, 1e3))
        with torch.no_grad():
            distance = (pos[:, :, None] - position[:, None]).norm(dim=-1) - self.w["obs_radius"][:, None]
            distance = torch.where(active[:, None], distance, torch.full_like(distance, 1e3))
            nearest, order = distance.topk(min(DANGER_OBJECTS, distance.shape[-1]), dim=-1, largest=False)
            radius = self.w["obs_radius"].gather(1, order.flatten(1)).view_as(order)
            center, speed = self._take(position, order), self._take(speed, order)
        offset = pos[:, :, None] - center
        distance = offset.norm(dim=-1)
        gap = torch.where(nearest < 1e3, distance - radius - c.radius, torch.full_like(distance, 1e3))
        object_closing = -(offset * (vel[:, :, None] - speed)).sum(-1) / distance.clamp(min=1e-9)
        danger = danger + closing_risk(torch.cat((gap, to_failed), -1), torch.cat((object_closing, closing), -1),
                                       care * OBSTACLE_MARGIN_M, care * OBSTACLE_HEADWAY_S).sum(-1)

        capped = errors.clamp(max=REWARD_ERROR_CAP_M)
        tracking = torch.where(capped <= 1.0, capped ** 2, 2.0 * capped - 1.0)
        cost = (tracking + TRACKING_WEIGHT * errors.clamp(max=1.0) + 0.12 * velocity_error.clamp(max=3.0) ** 2
                + 6 * proximity + OBSTACLE_WEIGHT * danger.clamp(max=2.0) + 0.005 * (command ** 2).sum(-1)
                + 0.001 * differences.clamp(max=20.0) ** 2)
        on = (~off).to(self.dtype)
        reward = c.dt * (1.0 - cost) * on
        gaps = torch.stack((pair_gap.amin(-1), gap.amin(-1), height - c.radius), -1)
        self._sense(pos, vel, command)
        self._floor = floor
        return {"reward": reward, "gaps": gaps, "errors": errors, "on": on, "relative_speed": velocity_error}

    def _sense(self, pos, vel, command):
        c, s, b, n = self.config, self.s, self.envs, self.config.drones
        bias_level = self.sense["gps_bias"][:, None, None]
        keep = float(np.exp(-c.dt / c.gps_tau))
        bias = keep * s["bias"] + bias_level * (1 - keep ** 2) ** 0.5 * self._randn(b, n, 3)
        fix = bias + self.sense["gps_noise"][:, None, None] * self._randn(b, n, 3)
        sent_pos = torch.cat(((pos + fix)[:, None], s["sent_pos"][:, :-1]), 1)
        sent_vel = torch.cat((vel[:, None], s["sent_vel"][:, :-1]), 1)
        rows = torch.arange(b, device=self.device)
        heard = (self._rand(b, n, n) >= self.sense["packet_loss"][:, None, None])
        message_pos = sent_pos[rows, self.delay][:, None].expand(b, n, n, 3)
        message_vel = sent_vel[rows, self.delay][:, None].expand(b, n, n, 3)
        when = (self.step_count - self.delay).clamp(min=0).to(self.dtype)[:, None, None].expand(b, n, n)
        self.s = {"pos": pos, "vel": vel, "cmd": command, "bias": bias, "fix": fix, "sent_pos": sent_pos,
                  "sent_vel": sent_vel, "heard_pos": torch.where(heard[..., None], message_pos, s["heard_pos"]),
                  "heard_vel": torch.where(heard[..., None], message_vel, s["heard_vel"]),
                  "heard_step": torch.where(heard, when, s["heard_step"])}
