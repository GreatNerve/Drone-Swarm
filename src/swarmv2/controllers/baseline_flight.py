"""Seeded cooperative flight courses shared by validation and the live viewer."""
from dataclasses import dataclass, replace

import numpy as np

from ..config import VehicleConfig, WindConfig
from ..policy.formation import formation_offsets, rotate_offsets
from ..sim.aerodynamics import WindField
from ..sim.physics import SwarmState, step
from ..sim.terrain import TERRAIN_KINDS, make_terrain, pillar_course_y
from ..sim.torch_physics import CONTROL_DT_S
from .geometric_baseline import GeometricBaseline

COURSES = ("crosswind_hover", "stacked_hover", *TERRAIN_KINDS)


@dataclass(frozen=True)
class Course:
    terrain_kind: str
    formation: str
    travel_s: float
    start_x: float = 0.0
    finish_x: float = 0.0

    @property
    def duration_s(self):
        return self.travel_s + (2.0 if self.start_x != self.finish_x else 0.0)


COURSE_DEFINITIONS = {
    "crosswind_hover": Course("rolling", "DIAMOND", 10.0),
    "stacked_hover": Course("rolling", "DIAMOND", 10.0),
    "rolling": Course("rolling", "DIAMOND", 20.0, -12.0, 22.0),
    "canyon": Course("canyon", "COLUMN", 27.0, -13.0, 27.0),
    "pillars": Course("pillars", "COLUMN", 27.0, 1.0, 37.0),
    "gates": Course("gates", "COLUMN", 30.0, 4.0, 43.0),
    "dynamic": Course("dynamic", "COLUMN", 28.0, -16.0, 20.0),
}


def reference_positions(name, course, terrain, times, offsets, target_agl):
    progress = np.clip(times / course.travel_s, 0.0, 1.0)
    x = course.start_x + (course.finish_x - course.start_x) * (0.5 - 0.5 * np.cos(np.pi * progress))

    def centerline(values):
        if name == "pillars":
            return pillar_course_y(values)
        if name == "rolling":
            return 2.0 * np.sin(values / 8.0)
        return np.zeros_like(values)

    y = centerline(x)
    target = np.stack((x, y, terrain.sample(x, y) + target_agl), axis=-1)
    heading = np.arctan2(centerline(x + 0.05) - centerline(x - 0.05), 0.1)
    slots = target[:, None, :] + rotate_offsets(np.broadcast_to(offsets, (len(times), *offsets.shape)), heading)
    if course.formation == "COLUMN":
        slots[..., 0] = x[:, None] + offsets[..., 0]
        slots[..., 1] = centerline(slots[..., 0]) + offsets[..., 1]
    ground = terrain.sample(slots[..., 0], slots[..., 1])
    if name == "gates":
        slots[..., 2] = ground + 1.85
    elif name in ("crosswind_hover", "stacked_hover"):
        slots[..., 2] = np.maximum(slots[..., 2], ground + 1.5)
    elif name == "dynamic":
        centers = terrain.sphere_centers(np.minimum(times, course.travel_s + 2.0))
        distance_sq = ((slots[..., None, :2] - centers[:, None, :, :2]) ** 2).sum(-1)
        # Raise the reference smoothly above traffic predicted from the scripted obstacle motion.
        offsets_z = 2.5 * np.exp(-distance_sq / (2.0 * 3.5 ** 2))
        slots[..., 2] = ground + 2.5 + offsets_z.max(axis=-1)
    else:
        slots[..., 2] = ground + target_agl
    if name == "stacked_hover":
        slots[:, 1] = slots[:, 0] + (0.15, 0.0, 1.1)
    return target, slots


class BaselineFlight:
    """One batch of independent worlds on the same scripted cooperative course."""

    def __init__(self, name, seeds, drones=8, formation=None, scale=1.6, target_agl=3.0, vehicle=None,
                 wind_config=None):
        course = COURSE_DEFINITIONS[name]
        self.name = name
        self.seeds = tuple(seeds)
        self.formation = formation or course.formation
        course = replace(course, formation=self.formation)
        self.scale = scale
        self.target_agl = target_agl
        self.vehicle = vehicle or VehicleConfig()
        self.tick = 0
        self.dt = CONTROL_DT_S
        self.times = self.dt * np.arange(round(course.duration_s / self.dt) + 1)
        terrain_extent = {"size_m": 110.0, "cells": 111} if name == "gates" else {}
        self.terrains = [make_terrain(course.terrain_kind, seed=seed, **terrain_extent) for seed in self.seeds]
        offsets = formation_offsets(self.formation, drones, scale)
        references = [reference_positions(name, course, terrain, self.times, offsets, target_agl)
                      for terrain in self.terrains]
        self.targets = np.stack([target for target, _ in references], axis=1)
        self.slots = np.stack([slots for _, slots in references], axis=1)
        self.slot_velocities = np.gradient(self.slots, self.dt, axis=0)
        self.target_velocities = np.gradient(self.targets, self.dt, axis=0)
        self.state = SwarmState.hover(len(self.seeds), drones, vehicle=self.vehicle)
        perturbations = [np.random.default_rng(seed).uniform(-0.05, 0.05, (drones, 3)) for seed in self.seeds]
        self.state.position[:] = self.slots[0] + perturbations
        self.controller = GeometricBaseline(self.vehicle)
        hover = name in ("crosswind_hover", "stacked_hover")
        wind_config = wind_config or WindConfig()
        mean = (0.0, 8.0, 0.0) if hover else wind_config.mean_mps
        sigma = 0.0 if hover else wind_config.gust_sigma_mps
        self.wind_fields = [WindField(mean=mean, sigma=sigma, tau_s=wind_config.gust_tau_s,
                                      seed=seed, shear_per_m=0.0 if hover else 0.012)
                            for seed in self.seeds]

    @property
    def time_s(self):
        return float(self.times[self.tick])

    @property
    def finished(self):
        return self.tick == len(self.times) - 1

    def wind(self):
        return np.concatenate([field.at(self.state.position[index:index + 1])
                               for index, field in enumerate(self.wind_fields)])

    def advance(self):
        if self.finished:
            return
        wind = self.wind()
        action = self.controller.act(self.state, self.slots[self.tick], self.slot_velocities[self.tick], wind=wind)
        self.state = step(self.state, action, wind=wind, vehicle=self.vehicle)
        for field in self.wind_fields:
            field.step(self.dt)
        self.tick += 1
