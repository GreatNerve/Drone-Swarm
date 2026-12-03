"""Batched, differentiable copy of SwarmEnv in torch: many flights at once on one device.

Flight response, observations and reward match env.py (tests/test_gpusim.py). Crashes do not end a flight here;
`gaps` gives the smallest surface gap of every drone so a trainer can penalise them smoothly.
"""
import numpy as np
import torch

from .config import Config, sample_sensing
from .env import (CLOSING_SPEED_CAP_M_S, GROUND_HEADWAY_S, GROUND_MARGIN_M, NEIGHBOR_HEADWAY_S, NEIGHBOR_MARGIN_M,
                  OBSTACLE_HEADWAY_S, OBSTACLE_MARGIN_M, OBSTACLE_WEIGHT, REWARD_ERROR_CAP_M, TRACKING_WEIGHT, SwarmEnv)
from .scenarios import formation, scenario_world

NEVER = 1e6
MAX_DELAY = 4
LOOK_AHEAD = (0.0, 1.0, 2.0, 3.2)
SENSING_KEYS = ("noise", "dropout", "gps_noise", "gps_bias", "packet_loss")
KINDS = ("turn", "terrain_follow", "canyon_run", "agile_leader", "gust")


def limit_norm(vector, limit):
    return vector * (limit / vector.norm(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0)


def closing_risk(gap, closing, base, headway):
    margin = base + headway * closing.clamp(0.0, CLOSING_SPEED_CAP_M_S)
    return (1.0 - gap / margin).clamp(0.0, 1.0) ** 2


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
        w[kind] = np.array([f[0] == kind for f in flights])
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
    def __init__(self, config, scenarios, envs, seeds, device="cpu", sensing=0.0, dtype=torch.float32, seed=0):
        self.config, self.envs, self.device, self.sensing, self.dtype = config, envs, device, sensing, dtype
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.pool = {k: torch.as_tensor(v, device=device, dtype=dtype if v.dtype == np.float64 else None)
                     for k, v in build_worlds(config, scenarios, seeds).items()}
        self.worlds = self.pool["speed"].shape[0]
        self.offsets = self._tensor(formation(config.drones, config.spacing, config.geometry))
        n = config.drones
        self.eye = torch.eye(n, dtype=torch.bool, device=device)
        self.w = {k: v[torch.zeros(envs, dtype=torch.long, device=device)] for k, v in self.pool.items()}
        self.s = {key: torch.zeros(envs, *shape, dtype=dtype, device=device) for key, shape in {
            "pos": (n, 3), "vel": (n, 3), "cmd": (n, 3), "bias": (n, 3), "fix": (n, 3), "sent_pos": (MAX_DELAY, n, 3),
            "sent_vel": (MAX_DELAY, n, 3), "heard_pos": (n, n, 3), "heard_vel": (n, n, 3), "heard_step": (n, n)}.items()}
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
        """Ground height at [envs, k] points."""
        hills = self.w["hills"]
        if not bool(hills.any()):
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
        slots = target[:, None] - self._tensor([c.stand_off, 0., 0.]) + self.offsets
        if bool(self.w["hills"].any()):
            fast = velocity[:, :2].norm(dim=-1) >= 0.3
            vx = torch.where(fast, velocity[:, 0], torch.full_like(velocity[:, 0], max(c.target_speed, 1.2)))[:, None]
            vy = torch.where(fast, velocity[:, 1], torch.zeros_like(velocity[:, 1]))[:, None]
            need = torch.stack([self.ground(slots[..., 0] + a * vx, slots[..., 1] + a * vy) for a in LOOK_AHEAD]).amax(0)
            climbed = torch.maximum(slots[..., 2], need + c.radius + 0.22)
            z = torch.where(self.w["hills"][:, None], climbed, slots[..., 2])
            slots = torch.cat((slots[..., :2], z[..., None]), -1)
        return slots

    def obstacles(self, t):
        w, t = self.w, t[:, None]
        first, second = w["obs_turn"][..., 0], w["obs_turn"][..., 1]
        v = w["obs_velocity"]
        legs = (torch.minimum(t, first) - w["obs_start"], (torch.minimum(t, second) - first).clamp(min=0.0),
                (t - second).clamp(min=0.0))
        position = w["obs_origin"] + sum(v[:, :, j] * legs[j][..., None] for j in range(3))
        velocity = torch.where((t >= second)[..., None], v[:, :, 2],
                               torch.where((t >= first)[..., None], v[:, :, 1], v[:, :, 0]))
        active = (w["obs_start"] <= t) & (t < w["obs_end"])
        return position, velocity, active

    # Episodes ----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def reset(self, mask, worlds=None):
        index = mask.nonzero().squeeze(-1)
        if len(index) == 0:
            return
        c, n, count = self.config, self.config.drones, len(index)
        chosen = (torch.as_tensor(self.rng.integers(self.worlds, size=count), device=self.device)
                  if worlds is None else worlds)
        for key in self.w:
            self.w[key][index] = self.pool[key][chosen]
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
        s["sent_pos"][index] = (s["pos"] + s["fix"])[index, None].expand(count, MAX_DELAY, n, 3).clone()
        s["sent_vel"][index] = s["vel"][index, None].expand(count, MAX_DELAY, n, 3).clone()
        s["heard_pos"][index] = (s["pos"] + s["fix"])[index, None].expand(count, n, n, 3).clone()
        s["heard_vel"][index] = s["vel"][index, None].expand(count, n, n, 3).clone()
        s["heard_step"][index] = 0

    def detach(self):
        self.s = {k: v.detach().clone() for k, v in self.s.items()}

    def time(self):
        return self.step_count.to(self.dtype) * self.config.dt

    def disabled(self):
        """Drones that had failed before the latest step, as SwarmEnv counts them."""
        late = (self.time() - self.config.dt + 1e-6 >= self.w["failure_time"]) & (self.step_count > 0)
        return late[:, None] & (torch.arange(self.config.drones, device=self.device) == self.w["failed"][:, None])

    # Observations ------------------------------------------------------------------------------------------------

    def _nearest(self, rel, vel, radii, valid, count):
        """Nearest `count` valid rows: rel and vel are [envs, drones, rows, 3]."""
        distance = rel.detach().norm(dim=-1)
        distance = torch.where(valid & (distance <= self.config.sensor_range), distance,
                               torch.full_like(distance, float("inf")))
        k = min(count, distance.shape[-1])
        near, order = distance.topk(k, dim=-1, largest=False)
        found = torch.isfinite(near)
        found = found & (self._rand(*near.shape) >= self.sense["dropout"][:, None, None])
        pick = order[..., None].expand(*order.shape, 3)
        noise = self.sense["noise"][:, None, None, None] * self._randn(*order.shape, 3)
        rows = torch.cat((rel.gather(2, pick) + noise, vel.gather(2, pick), radii.gather(2, order)[..., None],
                          torch.ones_like(near)[..., None]), -1)
        rows = torch.where(found[..., None], rows, torch.zeros_like(rows))
        if k < count:
            rows = torch.cat((rows, rows.new_zeros(*rows.shape[:2], count - k, 8)), 2)
        return rows

    def observe(self):
        """Observation dict with every key flattened to [envs * drones, ...]."""
        c, s, n, b, t = self.config, self.s, self.config.drones, self.envs, self.time()
        target, velocity = self.target(t)
        slots, off = self.slots(target, velocity), self.disabled()
        estimates = s["pos"] + s["fix"]
        fresh = ((self.step_count[:, None, None] - s["heard_step"]) * c.dt
                 <= self.delay[:, None, None] * c.dt + c.stale_after + 1e-6)
        height = estimates[..., 2] - self.ground(s["pos"][..., 0], s["pos"][..., 1])
        left = (1 - t / c.duration).clamp(min=0.0)[:, None].expand(b, n)
        own = torch.cat((slots - estimates, s["vel"], velocity[:, None].expand(b, n, 3), s["cmd"],
                         self.offsets.expand(b, n, 3), height[..., None], left[..., None]), -1)
        neighbors = self._nearest(s["heard_pos"] - estimates[:, :, None], s["heard_vel"] - s["vel"][:, :, None],
                                  torch.full((b, n, n), c.radius, dtype=self.dtype, device=self.device),
                                  ~self.eye & ~off[:, None, :] & fresh, c.neighbors)
        position, speed, active = self.obstacles(t)
        position, speed = torch.cat((position, s["pos"]), 1), torch.cat((speed, s["vel"]), 1)
        radii = torch.cat((self.w["obs_radius"], torch.full((b, n), c.radius, dtype=self.dtype, device=self.device)), 1)
        valid = torch.cat((active[:, None].expand(b, n, -1), off[:, None, :] & ~self.eye), -1)
        objects = self._nearest(position[:, None] - s["pos"][:, :, None], speed[:, None] - s["vel"][:, :, None],
                                radii[:, None].expand(b, n, -1), valid, c.obstacles)
        return {"self": own.flatten(0, 1), "neighbors": neighbors.flatten(0, 1), "obstacles": objects.flatten(0, 1)}

    # Flight ------------------------------------------------------------------------------------------------------

    def step(self, actions):
        """Fly one control step; returns per-drone reward (without the crash penalty), surface gap and slot error."""
        c, s, b, n = self.config, self.s, self.envs, self.config.drones
        started = self.time()
        self.step_count = self.step_count + 1
        off = self.disabled()
        previous = s["cmd"]
        command = limit_norm(actions.reshape(b, n, 3) * c.max_speed, c.max_speed)
        command = torch.where(off[..., None], self.w["drift"][:, None].expand(b, n, 3), command)
        pos, vel, h = s["pos"], s["vel"], c.dt / c.substeps
        wind = self._tensor([0., 1.2, 0.2])
        for sub in range(c.substeps):
            at = started + sub * h
            gust = (self.w["gust"] & (at >= 7) & (at < 9)).to(self.dtype)[:, None, None] * wind
            vel = vel + (limit_norm((command - vel) / c.response_time, c.max_accel) + gust) * h
            pos = pos + vel * h
        t = self.time()
        target, velocity = self.target(t)
        slots = self.slots(target, velocity)
        errors = (pos - slots).norm(dim=-1)
        velocity_error = (vel - velocity[:, None]).norm(dim=-1)
        differences = (command - previous).norm(dim=-1) / c.dt

        offset, relative = pos[:, :, None] - pos[:, None], vel[:, :, None] - vel[:, None]
        pair = offset.norm(dim=-1)
        closing = -(offset * relative).sum(-1) / pair.clamp(min=1e-9)
        pair_gap = torch.where(self.eye, torch.full_like(pair, 1e3), pair - 2 * c.radius)
        pair_risk = closing_risk(pair_gap, closing, NEIGHBOR_MARGIN_M, NEIGHBOR_HEADWAY_S)
        proximity = NEIGHBOR_MARGIN_M ** 2 * pair_risk.amax(-1)

        height = pos[..., 2] - self.ground(pos[..., 0], pos[..., 1])
        rise = (self.ground(pos[..., 0] + 0.05 * vel[..., 0], pos[..., 1] + 0.05 * vel[..., 1])
                - self.ground(pos[..., 0], pos[..., 1])) / 0.05
        danger = closing_risk(height - c.radius, rise - vel[..., 2], GROUND_MARGIN_M, GROUND_HEADWAY_S)

        position, speed, active = self.obstacles(t)
        offset = pos[:, :, None] - position[:, None]
        distance = offset.norm(dim=-1)
        gap = torch.where(active[:, None], distance - self.w["obs_radius"][:, None] - c.radius,
                          torch.full_like(distance, 1e3))
        closing = -(offset * (vel[:, :, None] - speed[:, None])).sum(-1) / distance.clamp(min=1e-9)
        danger = danger + closing_risk(gap, closing, OBSTACLE_MARGIN_M, OBSTACLE_HEADWAY_S).sum(-1)
        to_failed = torch.where(off[:, None, :] & ~self.eye, pair_gap, torch.full_like(pair_gap, 1e3))
        failed_closing = -((pos[:, :, None] - pos[:, None]) * relative).sum(-1) / pair.clamp(min=1e-9)
        danger = danger + closing_risk(to_failed, failed_closing, OBSTACLE_MARGIN_M, OBSTACLE_HEADWAY_S).sum(-1)

        capped = errors.clamp(max=REWARD_ERROR_CAP_M)
        tracking = torch.where(capped <= 1.0, capped ** 2, 2.0 * capped - 1.0)
        cost = (tracking + TRACKING_WEIGHT * errors.clamp(max=1.0) + 0.12 * velocity_error.clamp(max=3.0) ** 2
                + 6 * proximity + OBSTACLE_WEIGHT * danger.clamp(max=2.0) + 0.005 * (command ** 2).sum(-1)
                + 0.001 * differences.clamp(max=20.0) ** 2)
        on = (~off).to(self.dtype)
        reward = c.dt * (1.0 - cost) * on
        gaps = torch.stack((pair_gap.amin(-1), gap.amin(-1), height - c.radius), -1)
        self._sense(pos, vel, command)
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
