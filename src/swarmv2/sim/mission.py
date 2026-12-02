"""Seeded eight-drone missions for learning, evaluation and replay."""
from dataclasses import dataclass

import numpy as np

from ..config import VehicleConfig
from ..controllers.baseline_flight import COURSE_DEFINITIONS, Course, reference_positions
from ..policy.features import ego_features, neighbor_features
from ..policy.formation import formation_offsets
from .aerodynamics import WindField, rotation_matrix
from .physics import SwarmState, step
from .sensors import observe
from .terrain import PassingSphere, make_terrain
from .torch_physics import CONTROL_DT_S, GRAVITY

DRONES = 8
CASES = ("rolling", "pillars", "canyon", "gates", "head_on", "crossing", "mixed")
MISSION_WIND = {"rolling": 6.0, "pillars": 6.0, "canyon": 8.0, "gates": 8.0, "head_on": 8.0,
                "crossing": 8.0, "mixed": 10.0}
POLICY_INPUTS = ("ego", "neighbors", "height_patch", "ray_clearances", "reference_velocity", "privileged")
STATE_FIELDS = ("position", "velocity", "quaternion", "angular_velocity", "motor_thrust")
REFERENCE_FIELDS = ("targets", "slots", "slot_velocity", "target_velocity")
INJECTION_VELOCITIES = {"head_on": (-3.2, 0.0), "crossing_left": (0.0, -3.2), "crossing_right": (0.0, 3.2)}
INJECTION_LEAD_S = 3.0
INJECTION_HOLD_S = 8.0
_TRAFFIC_COURSES = {
    "head_on": Course("rolling", "COLUMN", 24.0, -15.0, 22.0),
    "crossing": Course("rolling", "DIAMOND", 24.0, -15.0, 22.0),
    "mixed": Course("canyon", "COLUMN", 32.0, -16.0, 37.0),
}
TRAFFIC_CASES = tuple(_TRAFFIC_COURSES)


@dataclass(frozen=True)
class Encounter:
    kind: str
    tick: int
    last_tick: int


def build_mission(case, seed, formation=None):
    if case not in CASES:
        raise ValueError(f"unknown swarm mission {case!r}")
    course = _TRAFFIC_COURSES[case] if case in _TRAFFIC_COURSES else COURSE_DEFINITIONS[case]
    if formation is not None:
        course = Course(course.terrain_kind, formation, course.travel_s, course.start_x, course.finish_x)
    times = CONTROL_DT_S * np.arange(round(course.duration_s / CONTROL_DT_S) + 1)
    extent = {"size_m": 110.0, "cells": 111} if case in ("gates", "mixed") else {}
    terrain = make_terrain(course.terrain_kind, seed=seed, **extent)
    if case == "mixed":
        # Keep the canyon through the middle and place the pillars and gates on the same route.
        pillars = make_terrain("pillars", seed=seed, **extent).fixed_obstacles
        for pillar in pillars:
            if abs(pillar["y"]) > 2.8:
                terrain.fixed_obstacles.append({**pillar, "base": float(terrain.sample(pillar["x"], pillar["y"]))})
        for x in (7.0, 27.0):
            terrain.fixed_obstacles.append({"kind": "gate", "x": x, "y": 0.0, "width": 5.2,
                                            "base": float(terrain.sample(x, 0.0)), "height": 4.1,
                                            "post": 0.2, "yaw": 0.0})
    offsets = formation_offsets(course.formation, DRONES, 1.6)
    altitude = 2.0 if case in _TRAFFIC_COURSES else 3.0
    profile = "gates" if case == "mixed" else case
    target, slots = reference_positions(profile, course, terrain, times, offsets, altitude)
    rng = np.random.default_rng(seed)
    encounters = []
    for kind, fraction in ({"head_on": (("head_on", 0.5),), "crossing": (("crossing", 0.5),),
                            "mixed": (("crossing", 0.34), ("head_on", 0.67))}.get(case, ())):
        encounter_time = (fraction + rng.uniform(-0.025, 0.025)) * course.travel_s
        tick = round(encounter_time / CONTROL_DT_S)
        lead = int(np.argmax(slots[tick, :, 0]))
        x, y = slots[tick, lead, :2]
        speed = float(rng.uniform(2.5, 4.0))
        direction = -1.0 if rng.integers(2) else 1.0
        velocity = (-speed, 0.0) if kind == "head_on" else (0.0, direction * speed)
        terrain.traffic.append(PassingSphere((float(x), float(y)), velocity, float(times[tick]),
                                             float(rng.uniform(0.65, 0.85))))
        recovery_window = 4.0 if kind == "head_on" else 1.0
        encounters.append(Encounter(kind, tick, min(len(times) - 1, tick + round(recovery_window / CONTROL_DT_S))))
    return terrain, course.formation, times, target, slots, tuple(encounters)


def pair_clearance(start, end, radius):
    """Per-drone minimum peer surface clearance along a control segment."""
    relative = start[:, :, None] - start[:, None, :]
    delta = (end[:, :, None] - end[:, None, :]) - relative
    duration = -(relative * delta).sum(axis=-1) / np.maximum((delta * delta).sum(axis=-1), 1e-12)
    distance = np.linalg.norm(relative + np.clip(duration, 0.0, 1.0)[..., None] * delta, axis=-1)
    indices = np.arange(distance.shape[-1])
    distance[:, indices, indices] = np.inf
    return distance.min(axis=-1) - 2.0 * radius


class MissionEnv:
    """A shared course with independently disturbed worlds and world-level termination."""

    def __init__(self, case, seed, worlds=1, wind_max=6.0, formation=None, encounter_start=False):
        if worlds < 1 or wind_max < 0.0:
            raise ValueError("worlds must be positive and wind non-negative")
        self.case, self.seed, self.worlds = case, seed, worlds
        self.terrain, self.formation, self.times, self.targets, self.slots, self.encounters = build_mission(
            case, seed, formation)
        self.slot_velocity = np.gradient(self.slots, CONTROL_DT_S, axis=0)
        self.target_velocity = np.gradient(self.targets, CONTROL_DT_S, axis=0)
        self.original_samples = len(self.times)
        self.injections = []
        self.vehicle = VehicleConfig()
        self.tick = 0
        self.active = np.ones(worlds, dtype=bool)
        self.state = SwarmState.hover(worlds, DRONES, vehicle=self.vehicle)
        rng = np.random.default_rng(seed)
        if encounter_start and self.encounters:
            encounter = self.encounters[int(rng.integers(len(self.encounters)))]
            candidate_tick = max(0, encounter.tick - round(rng.uniform(1.8, 3.5) / CONTROL_DT_S))
            candidates = self.slots[candidate_tick]
            clearance = self.terrain.clearance(candidates, self.vehicle.radius_m, self.times[candidate_tick])
            if np.all(clearance > 0.55):
                self.tick = candidate_tick
        initial = self.slots[self.tick] + rng.uniform(-0.12, 0.12, self.state.position.shape)
        radius = self.vehicle.radius_m
        safe = (self.terrain.clearance(initial.reshape(-1, 3), radius, self.time_s)
                .reshape(worlds, DRONES) > 0.35).all(axis=1)
        safe &= (pair_clearance(initial, initial, radius) > 0.35).all(axis=1)
        self.state.position[:] = np.where(safe[:, None, None], initial, self.slots[self.tick])
        self.state.velocity[:] = self.slot_velocity[self.tick] if self.tick else 0.0
        self.previous_action = np.zeros((worlds, DRONES, 4))
        self.previous_action[..., 0] = self.vehicle.mass_kg * GRAVITY / self.vehicle.max_total_thrust_n
        self.integral = np.zeros_like(self.state.position)
        self.wind = WindField(mean=(0.0, wind_max * 0.22, 0.0), sigma=wind_max * 0.16, seed=seed, worlds=worlds)
        self.wind.gust[:] = rng.uniform(-wind_max * 0.15, wind_max * 0.15, (worlds, 3))
        self.wind.gust[:, 2] *= 0.2
        self.clearance = self._terrain_clearance()
        self.peer = pair_clearance(self.state.position, self.state.position, radius)
        if np.any(self.clearance <= 0.0) or np.any(self.peer <= 0.0):
            raise ValueError(f"course {case} has unsafe spawn slots for seed {seed}")

    @property
    def time_s(self):
        return float(self.times[self.tick])

    @property
    def finished(self):
        return not self.active.any()

    def _terrain_clearance(self):
        return self.terrain.clearance(self.state.position.reshape(-1, 3), self.vehicle.radius_m,
                                      self.time_s).reshape(self.worlds, DRONES)

    def inject_traffic(self, direction):
        """Send an obstacle toward the lead slot and give it time to pass."""
        if direction not in INJECTION_VELOCITIES:
            raise ValueError(f"choose a traffic direction from {', '.join(INJECTION_VELOCITIES)}")
        if self.finished:
            raise ValueError("Reset the flight to add traffic.")
        self._schedule_traffic(self.tick, direction)
        return dict(self.injections[-1])

    def _schedule_traffic(self, tick, direction):
        intercept = tick + round(INJECTION_LEAD_S / CONTROL_DT_S)
        slots = self.slots[min(intercept, len(self.slots) - 1)]
        x, y, z = slots[int(np.argmax(slots[:, 0]))]
        altitude = z - self.terrain.sample(x, y)
        self.terrain.traffic.append(PassingSphere((float(x), float(y)), INJECTION_VELOCITIES[direction],
                                                 intercept * CONTROL_DT_S, 0.75, float(altitude)))
        kind = "head_on" if direction == "head_on" else "crossing"
        passing_s = 4.0 if kind == "head_on" else 1.0
        self.encounters += (Encounter(kind, intercept, intercept + round(passing_s / CONTROL_DT_S)),)
        self.injections.append({"tick": tick, "direction": direction})
        # Hold the final reference long enough to see traffic and formation recovery.
        last_tick = intercept + round(INJECTION_HOLD_S / CONTROL_DT_S)
        extra = last_tick + 1 - len(self.times)
        if extra > 0:
            self.times = CONTROL_DT_S * np.arange(last_tick + 1)
            for name in REFERENCE_FIELDS:
                field = getattr(self, name)
                setattr(self, name, np.concatenate((field, np.repeat(field[-1:], extra, axis=0))))

    def snapshot(self):
        """Save only mutable state. The reference and terrain regenerate from the seed."""
        import torch

        fields = {name: torch.from_numpy(getattr(self.state, name).copy()) for name in STATE_FIELDS}
        arrays = {name: torch.from_numpy(getattr(self, name).copy())
                  for name in ("active", "integral", "previous_action", "clearance", "peer")}
        return {"tick": self.tick, "state": fields, "arrays": arrays, "injections": [dict(row) for row in self.injections],
                "gust": torch.from_numpy(self.wind.gust.copy()), "wind_rng": self.wind.rng.bit_generator.state}

    def restore(self, snapshot):
        if self.injections:
            count = len(self.injections)
            del self.terrain.traffic[-count:]
            self.encounters = self.encounters[:-count]
            self.injections.clear()
            for name in (*REFERENCE_FIELDS, "times"):
                setattr(self, name, getattr(self, name)[:self.original_samples])
        for row in snapshot.get("injections", ()):
            self._schedule_traffic(row["tick"], row["direction"])
        self.tick = snapshot["tick"]
        # The constructor normalizes quaternions. Assign the saved state afterward to avoid rounding on resume.
        for name, value in snapshot["state"].items():
            setattr(self.state, name, value.cpu().numpy().copy())
        for name, value in snapshot["arrays"].items():
            setattr(self, name, value.cpu().numpy().copy())
        self.wind.gust[:] = snapshot["gust"].cpu().numpy()
        self.wind.rng.bit_generator.state = snapshot["wind_rng"]

    def observations(self):
        state = self.state
        target, slots, velocity = self.targets[self.tick], self.slots[self.tick], self.slot_velocity[self.tick]
        # The inference path supplies wind from the same onboard history estimator used in training.
        ego = ego_features(state, slots, velocity, np.zeros_like(state.position), self.integral,
                           cruise_speed_cap=3.0, target_agl=2.0 if self.case in (*_TRAFFIC_COURSES, "gates") else 3.0,
                           previous_action=self.previous_action)
        rotation = rotation_matrix(state.quaternion)
        reference = np.einsum("...ji,...j->...i", rotation, velocity)
        sensors = observe(self.terrain, state, self.time_s)
        rmse = np.sqrt(np.mean(np.sum((state.position - slots) ** 2, axis=-1), axis=1))
        privileged = np.column_stack((state.position.mean(axis=1), state.velocity.mean(axis=1),
                                      np.minimum(self.clearance, self.peer).min(axis=1), rmse))
        return {"ego": ego.astype(np.float32), "neighbors": neighbor_features(state.position, state.velocity),
                "height_patch": sensors["height_patch"], "ray_clearances": sensors["ray_clearances"],
                "reference_velocity": reference,
                "privileged": np.broadcast_to(privileged[:, None, :], (self.worlds, DRONES, 8)).copy(),
                "slots": slots, "target": target}

    def step_actions(self, action):
        if self.finished:
            raise ValueError("mission is finished")
        start_time = self.time_s
        old = self.state
        alive = self.active.copy()
        candidate = step(old, action, wind=self.wind.at(old.position), vehicle=self.vehicle)
        finite = np.logical_and.reduce([np.isfinite(getattr(candidate, name)).all(axis=(1, 2)) for name in STATE_FIELDS])
        advance = (alive & finite)[:, None, None]
        self.state = SwarmState(*(np.where(advance, getattr(candidate, name), getattr(old, name))
                                  for name in STATE_FIELDS))
        self.wind.step(CONTROL_DT_S)
        self.tick += 1
        sweep = np.stack((old.position, self.state.position)).reshape(2, -1, 3)
        radius = self.vehicle.radius_m
        clearance = self.terrain.swept_clearance(sweep, (start_time, self.time_s), radius).reshape(self.worlds, DRONES)
        peer = pair_clearance(old.position, self.state.position, radius)
        gap = np.minimum(clearance, peer)
        previous_gap = np.minimum(self.clearance, self.peer)
        closing = np.maximum(previous_gap - gap, 0.0) / CONTROL_DT_S
        self.clearance, self.peer = self._terrain_clearance(), pair_clearance(self.state.position, self.state.position, radius)
        failure = alive & ((gap <= 0.0).any(axis=1) | ~finite)
        timeout = self.tick == len(self.times) - 1
        terminal = failure | (timeout & alive)
        self.active &= ~terminal

        offset = self.slots[self.tick] - self.state.position
        track = np.linalg.norm(offset, axis=-1)
        progress = np.linalg.norm(self.slots[self.tick] - old.position, axis=-1) - track
        tracking_velocity = np.linalg.norm(self.slot_velocity[self.tick] - self.state.velocity, axis=-1)
        action_delta = np.linalg.norm(action - self.previous_action, axis=-1)
        risk = np.maximum(0.75 - gap, 0.0).clip(0.0, 1.5) ** 2 * (1.0 + closing.clip(0.0, 5.0))
        velocity_error = tracking_velocity.clip(0.0, 10.0)
        reward = (0.3 + 2.0 * progress - 0.3 * track - 0.04 * velocity_error ** 2
                  - 0.02 * action_delta - 0.7 * risk - 12.0 * failure[:, None])
        self.integral = np.clip(self.integral + CONTROL_DT_S * offset, -2.0, 2.0)
        self.previous_action = np.asarray(action, dtype=float).copy()
        reward = np.where(alive[:, None], reward, 0.0).astype(np.float32)
        info = {"failure": failure, "terrain_clearance": clearance, "peer_clearance": peer, "track": track}
        return reward, terminal, info
