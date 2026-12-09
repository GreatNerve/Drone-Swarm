from collections import deque
from functools import lru_cache
import copy
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .config import Config
from .geometry import limit_norm, swept_distance
from .scenarios import (PRACTICE_SCENARIOS, SCENARIOS, Obstacle, crossing, formation, ground_height, make_canyon_segment,
                        make_obstacles, make_peaks, make_terrain, scenario_world, target_state)

REWARD_ERROR_CAP_M = 5.0
FAILURE_PENALTY = 100.0
TRACKING_WEIGHT = 3.0  # linear cost per metre up to 1 m; the quadratic alone lets PPO drift 0.3-0.5 m off the slots
OBSTACLE_MARGIN_M = 1.0
OBSTACLE_WEIGHT = 3.0
# Risk zones grow with closing speed: margin = base + headway x closing speed (capped), so fast objects warn earlier.
OBSTACLE_HEADWAY_S = 0.5
GROUND_MARGIN_M = 0.2  # below the 0.22 m a slot keeps from the ground
GROUND_HEADWAY_S = 0.25
NEIGHBOR_MARGIN_M = 0.45
NEIGHBOR_HEADWAY_S = 0.25
CLOSING_SPEED_CAP_M_S = 4.0
RECOVERY_WINDOW_S = 5.0
FAILED_DRIFT_M_S = 0.15
ARRAY_STATE = ("positions", "velocities", "commands", "accelerations", "returns", "guide_position", "guide_velocity",
               "culprits", "disabled", "drift", "gps_bias", "gps_offset", "heard_positions", "heard_velocities",
               "heard_step")


def closing_speed(offset, relative_velocity):
    """Rate (m/s) at which the centre distance shrinks; negative when moving apart."""
    distance = np.linalg.norm(offset, axis=-1)
    return -np.sum(offset * relative_velocity, axis=-1) / np.maximum(distance, 1e-9)


def closing_risk(gap, closing, base, headway):
    """(1 - gap / margin)² in [0, 1], with margin = base + headway · closing speed (capped; receding counts as 0)."""
    margin = base + headway * np.clip(closing, 0.0, CLOSING_SPEED_CAP_M_S)
    return np.clip(1.0 - gap / margin, 0.0, 1.0) ** 2


class SwarmEnv(ParallelEnv):
    metadata = {"name": "swarmflow_v0", "render_modes": []}

    def __init__(self, config=None, scenario="crossing", render_mode=None):
        self.config = config or Config()
        if scenario not in SCENARIOS + PRACTICE_SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}. Choose from {SCENARIOS}")
        self.scenario = scenario
        self.render_mode = render_mode
        self.possible_agents = [f"drone_{i}" for i in range(self.config.drones)]
        self.agents = []
        self.offsets = formation(self.config.drones, self.config.spacing, self.config.geometry)
        self.guide_position = np.array([2., 0., self.config.altitude])
        self.guide_velocity = np.zeros(3)
        self.peaks = []
        self.continuous = False
        self._last_stream = 0.0
        self._canyon_built_to = 22.0
        self._peaks_built_to = 22.0
        self.rng = np.random.default_rng()

    @lru_cache(maxsize=None)
    def observation_space(self, agent):
        c = self.config
        return spaces.Dict({"self": spaces.Box(-np.inf, np.inf, (17,), np.float32),
                            "neighbors": spaces.Box(-np.inf, np.inf, (c.neighbors, 8), np.float32),
                            "obstacles": spaces.Box(-np.inf, np.inf, (c.obstacles, 8), np.float32)})

    @lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Box(-1., 1., (3,), np.float32)

    def _terrain_world(self):
        return scenario_world(self.scenario, self.config.world)

    def _height_above_ground(self, z):
        """Height (m) over the ground below each drone, as a downward range sensor measures it."""
        return z - ground_height(self.positions[:, 0], self.positions[:, 1], self._terrain_world(), self.peaks)

    def _ground_risk(self):
        ahead = self.positions[:, :2] + 0.05 * self.velocities[:, :2]
        rise = (ground_height(ahead[:, 0], ahead[:, 1], self._terrain_world(), self.peaks)
                - ground_height(self.positions[:, 0], self.positions[:, 1], self._terrain_world(), self.peaks)) / 0.05
        return closing_risk(self._height_above_ground(self.positions[:, 2]) - self.config.radius,
                            rise - self.velocities[:, 2], GROUND_MARGIN_M, GROUND_HEADWAY_S)

    def _min_fly_z(self, x, y):
        floor = ground_height(np.asarray(x), np.asarray(y), self._terrain_world(), getattr(self, "peaks", ()))
        return float(np.asarray(floor).reshape(-1)[0] + self.config.radius + 0.22)

    def target(self, time=None):
        """Reference stays on its path; it does not climb over hills."""
        if self.scenario == "pilot":
            return self.guide_position.copy(), self.guide_velocity.copy()
        return target_state(self.time if time is None else time, self.scenario, self.config)

    def slots(self, time=None):
        """Drones climb only as needed to clear local ground under their slots."""
        target, velocity = self.target(time)
        slots = target - np.array([self.config.stand_off, 0., 0.]) + self.offsets
        if self._terrain_world() == "hills":
            slots[:, 2] = self._climbed(slots, velocity)
        return slots

    def _climbed(self, slots, velocity):
        # Short look-ahead: climb late and stay close to the ridge, not high early.
        speed = float(np.linalg.norm(velocity[:2]))
        if speed >= 0.3:
            vx, vy = float(velocity[0]), float(velocity[1])
        else:
            vx, vy = float(max(self.config.target_speed, 1.2)), 0.0
        look = (0.0, 1.0, 2.0, 3.2)
        return np.array([max(slot[2], *(self._min_fly_z(slot[0] + t * vx, slot[1] + t * vy) for t in look))
                         for slot in slots])

    def slot_velocity(self):
        """The leader's velocity, plus over hills how fast each slot climbs one response time ahead."""
        c = self.config
        target, velocity = self.target()
        result = np.tile(velocity, (c.drones, 1))
        if self._terrain_world() == "hills":
            flat = target - np.array([c.stand_off, 0., 0.]) + self.offsets
            level = np.array([velocity[0], velocity[1], 0.])
            before, after = (self._climbed(flat + t * level, velocity) for t in (c.response_time, c.response_time + c.dt))
            result[:, 2] += (after - before) / c.dt
        return result

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.seed_value = seed
        self.agents = self.possible_agents[:]
        self.time = 0.0
        self.steps = 0
        self.guide_position = np.array([2., 0., self.config.altitude])
        self.guide_velocity = np.zeros(3)
        world = self._terrain_world()
        self.peaks = make_peaks(world, self.config, self.rng, 2.0, 22.0)
        self._peaks_built_to = 22.0
        self.positions = self.slots() + self.rng.uniform(-0.07, 0.07, (self.config.drones, 3))
        self.velocities = np.tile(self.target()[1], (self.config.drones, 1))
        self.commands = self.velocities.copy()
        self.accelerations = np.zeros_like(self.positions)
        self.obstacle_list = make_obstacles(self.scenario, self.config, self.rng)
        self.obstacle_list.extend(make_terrain(world, self.config, self.rng, self.peaks))
        self.disabled = np.zeros(self.config.drones, dtype=bool)
        self.failed_drone, self.failure_time, self.drift = None, None, np.zeros(3)
        if self.scenario == "drone_failure":
            self.failed_drone = int(self.rng.integers(self.config.drones))
            self.failure_time = float(self.rng.uniform(4.0, 8.0))
            angle = float(self.rng.uniform(0, 2 * np.pi))
            self.drift = np.array([np.cos(angle), np.sin(angle), 0.]) * float(self.rng.uniform(0, FAILED_DRIFT_M_S))
        self._reset_sensing()
        self._last_stream = 0.0
        self._canyon_built_to = 22.0
        self.events = {}
        self.collision = False
        self.failure = None
        self.culprits = np.zeros(self.config.drones, dtype=bool)
        self.min_clearance = float("inf")
        self.error_integral = 0.
        self.centroid_integral = 0.
        self.smoothness_integral = 0.
        self.returns = np.zeros(self.config.drones)
        self.last_observations = self._observe()
        return self.last_observations, {a: {} for a in self.agents}

    def _maybe_stream_world(self):
        if not self.continuous or self.failure or not self.agents:
            return
        if self.time - self._last_stream < 3.0:
            return
        self._last_stream = self.time
        # Drop finished movers so the list does not grow forever.
        self.obstacle_list = [o for o in self.obstacle_list
                              if o.end > self.time - 0.5 or not o.recovery]
        target, _ = self.target()
        # Only traffic scenarios auto-spawn movers; follow/hold/etc. stay empty unless Inject is used.
        if self.scenario in ("crossing", "double_crossing", "head_on"):
            angle = float(self.rng.choice([np.pi / 2, -np.pi / 2, np.pi]))
            try:
                self.inject(speed=float(self.rng.uniform(1.3, 1.9)),
                            radius=float(self.rng.uniform(0.55, 0.85)), angle=angle)
            except ValueError:
                pass
        if self._terrain_world() == "canyon" and target[0] + 12.0 > self._canyon_built_to:
            x0, x1 = self._canyon_built_to, self._canyon_built_to + 12.0
            self.obstacle_list.extend(make_canyon_segment(x0, x1, self.config, count=12,
                                                          tag=f"{self._canyon_built_to:.0f}"))
            self._canyon_built_to = x1
        if self._terrain_world() == "hills" and target[0] + 14.0 > self._peaks_built_to:
            x0, x1 = self._peaks_built_to, self._peaks_built_to + 14.0
            self.peaks.extend(make_peaks("hills", self.config, self.rng, x0, x1))
            # Keep nearby peaks only so the mesh stays bounded.
            self.peaks = [p for p in self.peaks if p[0] > target[0] - 18.0]
            self._peaks_built_to = x1
        traffic = sum(1 for o in self.active_obstacles() if o.recovery)
        if self._terrain_world() == "pillars" and traffic < self.config.obstacles:
            self.obstacle_list.append(Obstacle(
                f"pillar-stream-{self.steps}",
                np.array([float(target[0] + self.rng.uniform(6, 10)),
                          float(self.rng.uniform(-2.5, 2.5)), self.config.altitude]),
                np.zeros(3), float(self.rng.uniform(0.35, 0.55))))

    def active_obstacles(self, time=None):
        t = self.time if time is None else time
        return [o for o in self.obstacle_list if o.start <= t < o.end]

    def inject(self, speed=1.6, radius=0.7, angle=np.pi / 2):
        if not self.agents:
            raise ValueError("Reset the environment before injecting an object")
        if not np.isfinite([speed, radius, angle]).all() or not 0.3 <= speed <= 5 or not 0.2 <= radius <= 1.5:
            raise ValueError("Object speed must be 0.3–5 m/s and radius 0.2–1.5 m")
        traffic = [o for o in self.active_obstacles() if o.recovery]
        if len(traffic) >= self.config.obstacles:
            raise ValueError("Maximum simultaneous objects reached")
        obj = crossing(self.config, self.time, f"injected-{len(self.obstacle_list)}", speed,
                       radius, angle, self.scenario, target=self.target())
        self.obstacle_list.append(obj)
        self.last_observations = self._observe()
        return obj.name

    def steer(self, velocity=None, position=None):
        if self.scenario != "pilot":
            raise ValueError("Reference steering is only available in the pilot scenario")
        if not self.agents:
            raise ValueError("Reset the environment before steering the reference")
        if position is None and velocity is None:
            raise ValueError("Provide velocity and/or position")
        if position is not None:
            point = np.asarray(position, dtype=float).reshape(3)
            if not np.isfinite(point).all():
                raise ValueError("position must be finite")
            self.guide_position = point
            self.guide_velocity = np.zeros(3)
        if velocity is not None:
            command = np.asarray(velocity, dtype=float).reshape(3)
            if not np.isfinite(command).all():
                raise ValueError("velocity must be finite")
            self.guide_velocity = limit_norm(command, self.config.max_speed)
        self.last_observations = self._observe()

    def _reset_sensing(self):
        c, n = self.config, self.config.drones
        self.sensor_rng = np.random.default_rng(None if self.seed_value is None else [self.seed_value, 7])
        self.delay = int(round(c.latency / c.dt))
        self.gps_bias = self.sensor_rng.normal(0, c.gps_bias, (n, 3)) if c.gps_bias > 0 else np.zeros((n, 3))
        self.gps_offset = self.gps_bias.copy()
        message = (0, self.positions + self.gps_offset, self.velocities.copy())
        self.history = deque([message] * (self.delay + 1), maxlen=self.delay + 1)
        self.heard_positions = np.broadcast_to(message[1], (n, n, 3)).copy()  # [receiver, sender]
        self.heard_velocities = np.broadcast_to(message[2], (n, n, 3)).copy()
        self.heard_step = np.zeros((n, n), dtype=int)

    def _sense(self):
        """GPS fix of every drone and one radio broadcast; observations read them, physics never does.

        Each drone knows itself by its GPS fix (true position + drifting bias + white noise) and its
        neighbours by the fixes they broadcast `delay` steps ago; a lost packet leaves the last one received.
        """
        c, n = self.config, self.config.drones
        if c.gps_bias > 0:
            keep = np.exp(-c.dt / c.gps_tau)  # Ornstein-Uhlenbeck bias with stationary spread gps_bias
            self.gps_bias = keep * self.gps_bias + c.gps_bias * np.sqrt(1 - keep ** 2) * self.sensor_rng.normal(
                size=(n, 3))
        self.gps_offset = self.gps_bias + (self.sensor_rng.normal(0, c.gps_noise, (n, 3)) if c.gps_noise > 0 else 0.)
        self.history.append((self.steps, self.positions + self.gps_offset, self.velocities.copy()))
        sent, positions, velocities = self.history[0]
        heard = (self.sensor_rng.random((n, n)) >= c.packet_loss if c.packet_loss > 0
                 else np.ones((n, n), dtype=bool))
        self.heard_positions[heard] = np.broadcast_to(positions, (n, n, 3))[heard]
        self.heard_velocities[heard] = np.broadcast_to(velocities, (n, n, 3))[heard]
        self.heard_step[heard] = sent

    def _object_rows(self, positions, velocities, radii, own, count, origin=None, clean=False):
        rows = np.zeros((count, 8), dtype=np.float32)
        if len(positions) == 0:
            return rows
        rel = np.asarray(positions) - (self.positions[own] if origin is None else origin)
        distances = np.linalg.norm(rel, axis=1)
        indices = np.argsort(distances, kind="stable")
        indices = indices[distances[indices] <= self.config.sensor_range][:count]
        for k, j in enumerate(indices):
            if clean:  # no random draws, so computing clean rows never shifts the noise sequence
                rows[k, :3] = rel[j]
            elif self.rng.random() < self.config.dropout:
                continue
            else:
                rows[k, :3] = rel[j] + self.rng.normal(0, self.config.noise, 3)
            rows[k, 3:6] = velocities[j] - self.velocities[own]
            rows[k, 6:] = [radii[j], 1.]
        return rows

    def _ray_hit(self, origin, direction, positions, radii):
        if len(positions) == 0:
            return None
        offset = origin - positions
        b = 2.0 * offset @ direction
        c = np.einsum("ij,ij->i", offset, offset) - radii ** 2
        disc = b * b - 4.0 * c
        root = np.sqrt(np.maximum(disc, 0.0))
        entry = (-b - root) / 2.0
        exit_t = (-b + root) / 2.0
        hit = np.where(entry > 1e-6, entry, exit_t)
        hit = np.where((disc >= 0) & (hit > 1e-6) & (hit <= self.config.ray_range), hit, np.inf)
        best = float(np.min(hit))
        return None if not np.isfinite(best) else best

    def _fill_ray_rows(self, rows, own, positions, radii):
        empty = np.flatnonzero(rows[:, -1] <= 0.5)
        if len(empty) == 0 or self.config.rays <= 0:
            return rows
        origin = self.positions[own]
        hits = []
        for k in range(self.config.rays):
            angle = 2.0 * np.pi * k / self.config.rays
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            distance = self._ray_hit(origin, direction, positions, radii)
            if distance is not None:
                hits.append((distance, direction * distance))
        hits.sort(key=lambda item: item[0])
        for slot, (_, relative) in zip(empty, hits):
            rows[slot, :3] = relative
            rows[slot, 3:6] = 0.0
            rows[slot, 6] = 0.05
            rows[slot, 7] = 1.0
        return rows

    def sensing_realism(self):
        c = self.config
        return max(c.noise, c.dropout, c.gps_noise, c.gps_bias, c.latency, c.packet_loss) > 0

    def clean_observations(self):
        """Observations of the current state with perfect sensing (true positions, every neighbour heard now,
        no row noise or dropout), e.g. for a privileged teacher; they draw no random numbers."""
        return self._observe(clean=True) if self.sensing_realism() else self.last_observations

    def _observe(self, clean=False):
        result = {}
        active = self.active_obstacles()
        positions = np.array([o.position(self.time) for o in active]).reshape(-1, 3)
        velocities = np.array([o.velocity_at(self.time) for o in active]).reshape(-1, 3)
        radii = np.array([o.radius for o in active])
        slots, slot_velocity = self.slots(), self.slot_velocity()
        c = self.config
        estimates = self.positions if clean else self.positions + self.gps_offset
        fresh = (self.steps - self.heard_step) * c.dt <= self.delay * c.dt + c.stale_after + 1e-9
        if clean:
            fresh = np.ones_like(fresh)
            heard_positions = np.broadcast_to(self.positions, (c.drones, c.drones, 3))
            heard_velocities = np.broadcast_to(self.velocities, (c.drones, c.drones, 3))
        else:
            heard_positions, heard_velocities = self.heard_positions, self.heard_velocities
        heights = self._height_above_ground(estimates[:, 2])
        for i, agent in enumerate(self.possible_agents):
            others = (np.arange(c.drones) != i) & ~self.disabled & fresh[i]
            own = np.concatenate((slots[i] - estimates[i], self.velocities[i], slot_velocity[i],
                                  self.commands[i], self.offsets[i], [heights[i],
                                  max(0., 1 - self.time / c.duration)]))
            sensed = (positions, velocities, radii)
            failed = self.disabled & (np.arange(c.drones) != i)
            if failed.any():  # a failed drone is silent on the radio and sensed as an object
                sensed = (np.vstack((positions, self.positions[failed])),
                          np.vstack((velocities, self.velocities[failed])),
                          np.concatenate((radii, np.full(failed.sum(), c.radius))))
            obstacles = self._object_rows(*sensed, i, c.obstacles, clean=clean)
            if c.rays > 0:
                obstacles = self._fill_ray_rows(obstacles, i, sensed[0], sensed[2])
            result[agent] = {"self": own.astype(np.float32),
                "neighbors": self._object_rows(heard_positions[i, others], heard_velocities[i, others],
                    np.full(np.sum(others), c.radius), i, c.neighbors, origin=estimates[i], clean=clean),
                "obstacles": obstacles}
        return result

    def _clearance(self, before, after, start, end):
        """Minimum surface clearance of each drone over one straight integration segment."""
        c = self.config
        clearance = np.full(c.drones, np.inf)
        a, b = np.triu_indices(c.drones, 1)
        distances = swept_distance(before[a] - before[b], after[a] - after[b]) - 2 * c.radius
        np.minimum.at(clearance, a, distances)
        np.minimum.at(clearance, b, distances)
        for obstacle in self.obstacle_list:
            lo, hi = max(start, obstacle.start), min(end, obstacle.end)
            if lo >= hi:
                continue
            # Split at velocity changes so each piece is linear for both bodies.
            cuts = [lo, *(at for at, _ in obstacle.turns if lo < at < hi), hi]
            for t0, t1 in zip(cuts, cuts[1:]):
                p0 = before + (t0 - start) / (end - start) * (after - before)
                p1 = before + (t1 - start) / (end - start) * (after - before)
                dist = swept_distance(p0 - obstacle.position(t0), p1 - obstacle.position(t1))
                clearance = np.minimum(clearance, dist - c.radius - obstacle.radius)
        return clearance

    def _settle(self, event, settled):
        if settled and not self.failure:
            if event["settled_since_s"] is None:
                event["settled_since_s"] = self.time
        else:
            event["settled_since_s"] = None
        if event["settled_since_s"] is not None and self.time - event["settled_since_s"] + 1e-9 >= self.config.recovery_hold:
            event["recovery_s"] = max(0., self.time - event["measured_from_s"])

    def _update_recovery(self):
        c = self.config
        healthy = ~self.disabled
        settled = (np.max(np.linalg.norm(self.positions - self.slots(), axis=1)[healthy]) <= c.recovery_position and
                   np.max(np.linalg.norm(self.velocities - self.target()[1], axis=1)[healthy]) <= c.recovery_velocity)
        if self.failed_drone is not None and self.disabled[self.failed_drone]:
            event = self.events.setdefault("drone-failure", {"start_s": self.failure_time, "clear_s": None,
                     "measured_from_s": None, "recovery_s": None, "settled_since_s": None})
            # Measured from when the failed drone is two spacings from every healthy slot (the swarm has passed it).
            if event["clear_s"] is None and np.min(np.linalg.norm(
                    self.slots()[healthy] - self.positions[self.failed_drone], axis=1)) >= 2 * c.spacing:
                event["clear_s"] = event["measured_from_s"] = self.time
            if event["clear_s"] is not None and event["recovery_s"] is None:
                self._settle(event, settled)
        for obj in self.obstacle_list:
            if not obj.recovery or self.time < obj.start:
                continue
            event = self.events.setdefault(obj.name, {"start_s": obj.start, "clear_s": obj.end,
                     "measured_from_s": obj.end, "recovery_s": None, "settled_since_s": None})
            if self.time + 1e-9 < obj.end or event["recovery_s"] is not None:
                continue
            # A second object that arrives inside this event's recovery window disturbs the swarm again;
            # the event is then measured from the moment that object has left as well.
            overlapping = [o.end for o in self.obstacle_list if o is not obj and o.recovery
                           and o.start <= self.time < o.end and o.start < event["measured_from_s"] + RECOVERY_WINDOW_S]
            if overlapping:
                event["measured_from_s"] = max(event["measured_from_s"], max(overlapping))
                event["settled_since_s"] = None
                continue
            self._settle(event, settled)

    def step(self, actions):
        if not self.agents:
            return {}, {}, {}, {}, {}
        if set(actions) != set(self.agents):
            raise ValueError("Provide one action for each active agent")
        commands = np.asarray([actions[a] for a in self.agents], dtype=float)
        if commands.shape != (self.config.drones, 3) or not np.isfinite(commands).all():
            raise ValueError("Actions must be finite 3D vectors")
        if np.any(np.abs(commands) > 1 + 1e-6):
            raise ValueError("Actions must lie in [-1, 1]")
        c = self.config
        if self.failed_drone is not None and self.time + 1e-9 >= self.failure_time:
            self.disabled[self.failed_drone] = True
        previous = self.commands.copy()
        self.commands = limit_norm(commands * c.max_speed, c.max_speed)
        self.commands[self.disabled] = self.drift  # a failed drone ignores its action and drifts
        h = c.dt / c.substeps
        for sub in range(c.substeps):
            t0 = self.time + sub * h
            if self.scenario == "pilot":
                self.guide_position = self.guide_position + self.guide_velocity * h
                self.guide_position[0] = float(np.clip(self.guide_position[0], -55, 55))
                self.guide_position[1] = float(np.clip(self.guide_position[1], -55, 55))
                low = c.radius + 0.5
                if self._terrain_world() == "hills":
                    gx, gy = self.guide_position[0], self.guide_position[1]
                    vx, vy = self.guide_velocity[0], self.guide_velocity[1]
                    low = max(self._min_fly_z(gx + t * vx, gy + t * vy) for t in (0.0, 1.0, 2.0, 3.2))
                    if self.guide_position[2] <= low + 0.2 and self.guide_velocity[2] < 0:
                        self.guide_velocity[2] = 0.0
                self.guide_position[2] = float(np.clip(self.guide_position[2], low, 10 - c.radius))
            before = self.positions.copy()
            self.accelerations = limit_norm((self.commands - self.velocities) / c.response_time, c.max_accel)
            wind = np.array([0., 1.2, 0.2]) if self.scenario == "gust" and 7 <= t0 < 9 else 0.
            self.velocities += (self.accelerations + wind) * h
            self.positions += self.velocities * h
            clearance = self._clearance(before, self.positions, t0, t0 + h)
            self.min_clearance = min(self.min_clearance, float(clearance.min()))
            if np.any(clearance <= 0):
                self.collision = True
                self.failure = "collision"
                self.culprits |= clearance <= 0
            floor = c.radius + ground_height(self.positions[:, 0], self.positions[:, 1], self._terrain_world(),
                                             self.peaks)
            grounded = self.positions[:, 2] <= floor
            outside = (self.positions[:, 2] >= 10 - c.radius) | np.any(np.abs(self.positions[:, :2]) >= 60 - c.radius,
                                                                      axis=1)
            if np.any(grounded):
                self.collision = True
                self.failure = self.failure or "terrain"
                self.culprits |= grounded
            elif np.any(outside):
                self.failure = self.failure or "world_boundary"
                self.culprits |= outside
        self.steps += 1
        self.time = self.steps * c.dt
        errors = np.linalg.norm(self.positions - self.slots(), axis=1)
        velocity_error = np.linalg.norm(self.velocities - self.target()[1], axis=1)
        differences = np.linalg.norm(self.commands - previous, axis=1) / c.dt
        healthy = ~self.disabled
        self.error_integral += float(np.mean(errors[healthy] ** 2)) * c.dt
        self.centroid_integral += float(np.linalg.norm(self.positions[healthy].mean(axis=0)
                                                       - self.slots()[healthy].mean(axis=0)) ** 2) * c.dt
        self.smoothness_integral += float(np.mean(differences[healthy] ** 2)) * c.dt
        offset = self.positions[:, None] - self.positions[None, :]
        pair = np.linalg.norm(offset, axis=-1)
        np.fill_diagonal(pair, np.inf)
        closing = closing_speed(offset, self.velocities[:, None] - self.velocities[None, :])
        proximity = NEIGHBOR_MARGIN_M ** 2 * closing_risk(pair - 2 * c.radius, closing, NEIGHBOR_MARGIN_M,
                                                          NEIGHBOR_HEADWAY_S).max(axis=1)
        danger = self._ground_risk()
        for obj in self.active_obstacles():
            offset = self.positions - obj.position(self.time)
            gap = np.linalg.norm(offset, axis=1) - obj.radius - c.radius
            closing = closing_speed(offset, self.velocities - obj.velocity_at(self.time))
            danger += closing_risk(gap, closing, OBSTACLE_MARGIN_M, OBSTACLE_HEADWAY_S)
        for f in np.flatnonzero(self.disabled):
            offset = self.positions - self.positions[f]
            gap = np.linalg.norm(offset, axis=1) - 2 * c.radius
            gap[f] = np.inf
            closing = closing_speed(offset, self.velocities - self.velocities[f])
            danger += closing_risk(gap, closing, OBSTACLE_MARGIN_M, OBSTACLE_HEADWAY_S)
        reward = self._reward(errors, velocity_error, proximity, danger, differences)
        self.returns += reward
        self._update_recovery()
        if self.continuous and not self.failure:
            self._maybe_stream_world()
        self._sense()
        self.last_observations = self._observe()
        terminated = bool(self.failure)
        truncated = (not self.continuous) and (not terminated) and self.time >= c.duration - 1e-9
        agents = self.agents[:]
        infos = {a: {"slot_error_m": float(errors[i]), "failure": self.failure} for i, a in enumerate(agents)}
        if terminated or truncated:
            summary = self.summary()
            for info in infos.values():
                info["episode"] = summary
            self.agents = []
        return self.last_observations, dict(zip(agents, reward.tolist())), {a: terminated for a in agents}, {a: truncated for a in agents}, infos

    def _reward(self, errors, velocity_error, proximity, danger, differences):
        """Per-drone reward: +1 per second alive minus bounded costs, and a failure penalty.

        Every cost is capped, so even a badly drifted drone earns more (discounted) by staying
        alive than by ending the episode: ending early can never be the easiest way out.
        proximity (nearest-neighbour risk, at most 0.45²) and danger (summed object risk, capped at 2) use
        closing_risk, whose zone widens with closing speed but whose value stays in [0, 1], so the bound holds.
        The failure penalty goes to the drones that collided, grounded or left the world; the
        episode still ends for the whole team.
        drone_failure: the failed drone stays in the physics (it can be hit) but earns 0, is never penalised and
        is left out of slot metrics and recovery; its slot stays empty and the others keep their own slots.
        """
        c = self.config
        capped = np.minimum(errors, REWARD_ERROR_CAP_M)
        tracking = np.where(capped <= 1.0, capped ** 2, 2.0 * capped - 1.0)
        cost = (tracking + TRACKING_WEIGHT * np.minimum(errors, 1.0) + 0.12 * np.minimum(velocity_error, 3.0) ** 2 + 6 * proximity
                + OBSTACLE_WEIGHT * np.minimum(danger, 2.0)
                + 0.005 * np.sum(self.commands ** 2, axis=1) + 0.001 * np.minimum(differences, 20.0) ** 2)
        reward = c.dt * (1.0 - cost)
        if self.failure:
            reward -= np.where(self.culprits & ~self.disabled, FAILURE_PENALTY, 0.0)
        reward[self.disabled] = 0.0
        return reward

    def summary(self):
        duration = max(self.time, 1e-9)
        return {"scenario": self.scenario, "seed": self.seed_value, "drones": self.config.drones,
                "duration_s": self.time, "collision": self.collision, "failure": self.failure,
                "min_surface_clearance_m": self.min_clearance if np.isfinite(self.min_clearance) else None,
                "slot_rmse_m": float(np.sqrt(self.error_integral / duration)),
                "centroid_rmse_m": float(np.sqrt(self.centroid_integral / duration)),
                "command_derivative_rms_m_s2": float(np.sqrt(self.smoothness_integral / duration)),
                "mean_return": float(np.mean(self.returns)), "failed_drone": self.failed_drone,
                "events": [{"name": k, **{p: v for p, v in e.items() if p != "settled_since_s"}}
                           for k, e in self.events.items()]}

    def snapshot(self):
        return {"time": self.time, "scenario": self.scenario, "running": bool(self.agents),
                "positions": self.positions.tolist(), "velocities": self.velocities.tolist(),
                "accelerations": self.accelerations.tolist(), "slots": self.slots().tolist(),
                "target": self.target()[0].tolist(), "target_velocity": self.target()[1].tolist(),
                "geometry": self.config.geometry,
                "world": self._terrain_world(),
                "radius": self.config.radius,
                "peaks": [{"x": p[0], "y": p[1], "height": p[2], "width": p[3]} for p in self.peaks],
                "obstacles": [{"position": o.position(self.time).tolist(), "radius": o.radius,
                               "velocity": o.velocity_at(self.time).tolist(), "name": o.name} for o in self.active_obstacles()],
                "metrics": self.summary()}

    def capture_state(self):
        state = {key: getattr(self, key) for key in
                 ("time", "steps", "collision", "failure", "min_clearance",
                  "error_integral", "centroid_integral", "smoothness_integral", "seed_value",
                  "failed_drone", "failure_time")}
        for key in ARRAY_STATE:
            state[key] = getattr(self, key).copy()
        for key in ("obstacle_list", "events", "last_observations", "peaks", "history"):
            state[key] = copy.deepcopy(getattr(self, key))
        state["agents"] = self.agents[:]
        state["sensor_rng"] = copy.deepcopy(self.sensor_rng.bit_generator.state)
        return state

    def restore_state(self, state):
        for key in ("time", "steps", "collision", "failure", "min_clearance",
                    "error_integral", "centroid_integral", "smoothness_integral", "seed_value",
                    "failed_drone", "failure_time"):
            setattr(self, key, state[key])
        for key in ARRAY_STATE:
            setattr(self, key, np.array(state[key], copy=True))
        for key in ("obstacle_list", "events", "last_observations", "peaks", "history"):
            setattr(self, key, copy.deepcopy(state[key]))
        self.agents = list(state["agents"])
        self.sensor_rng.bit_generator.state = copy.deepcopy(state["sensor_rng"])

    def close(self):
        pass
