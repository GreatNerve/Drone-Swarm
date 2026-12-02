"""Live viewer for the eight-drone training missions."""
from pathlib import Path

import torch

from ..config import DemoConfig
from ..controllers.mission_baseline import MissionBaseline
from ..controllers.traffic import TrafficFollower
from ..policy.inference import SwarmController, load_swarm
from ..policy.traffic_planner import load_planner
from ..sim.mission import DRONES, MISSION_WIND, MissionEnv
from ..sim.torch_physics import CONTROL_DT_S
from .sim_scene import SimulationScene


class MissionScene(SimulationScene):
    """Run the same mission and learned observations as the evaluator."""

    def __init__(self, terrain_kind, seed=1000, checkpoint=None, formation=None, *, controller_kind=None):
        self.config = DemoConfig(drones=DRONES)
        self.seed = seed
        self.terrain_kind = terrain_kind
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.controller_kind = controller_kind or ("learned" if self.checkpoint else "baseline")
        self.traffic_injection = self.controller_kind in ("traffic-teacher", "traffic-planner")
        self.flight = MissionEnv(terrain_kind, seed, wind_max=MISSION_WIND[terrain_kind], formation=formation)
        self.formation = self.flight.formation
        self.terrain_field = self.flight.terrain
        self.min_terrain_clearance = float(self.flight.clearance.min())
        self.min_pair_distance = float(self.flight.peer.min()) + 2 * self.flight.vehicle.radius_m
        self.crashed = False
        if self.controller_kind == "traffic-planner":
            planner = load_planner(self.checkpoint, torch.device("cpu"))
            self.controller = TrafficFollower(self.flight, planner.offsets)
            self.controller_label = "6-DoF learned traffic planner"
            self.decision = self.make_decision("The learned planner adjusts slots around nearby traffic.")
        elif self.controller_kind == "traffic-teacher":
            self.controller = TrafficFollower(self.flight)
            self.controller_label = "6-DoF traffic teacher"
            self.decision = self.make_decision("The teacher adjusts slots using observations of nearby traffic.")
        elif self.controller_kind == "learned":
            device = torch.device("cpu")
            policy, wind = load_swarm(self.checkpoint, device)
            self.controller = SwarmController(policy, wind, device)
            self.controller_label = "6-DoF trained swarm"
            self.decision = self.make_decision("The learned swarm is following the course reference.")
        else:
            self.controller = MissionBaseline(self.flight)
            self.controller_label = "6-DoF PyTorch baseline"
            self.decision = self.make_decision(
                "The geometric baseline predicts traffic and returns to the formation slots."
                if self.flight.encounters else "The geometric baseline tracks this mission's reference.")

    def restart(self, seed, drones, formation):
        if drones != DRONES:
            raise ValueError(f"the swarm missions use {DRONES} drones")
        return MissionScene(self.terrain_kind, seed, self.checkpoint, formation,
                            controller_kind=self.controller_kind)

    def terrain(self):
        return {**super().terrain(), "traffic_injection": self.traffic_injection}

    def inject_traffic(self, time_s, direction):
        self._advance(time_s)
        row = self.flight.inject_traffic(direction)
        return {**row, "time_s": self.sim_time, "count": len(self.flight.injections)}

    def traffic_recording(self):
        return {"case": self.terrain_kind, "formation": self.formation, "seed": self.seed,
                "injections": self.flight.injections}

    @property
    def collision(self):
        return self.crashed

    def _advance(self, time_s):
        tick = int((time_s + 1e-9) / CONTROL_DT_S)
        while not self.flight.finished and self.flight.tick < tick:
            action = self.controller.act(self.flight)
            _, _, info = self.flight.step_actions(action)
            self.crashed |= bool(info["failure"][0])
            self.min_terrain_clearance = min(self.min_terrain_clearance, float(info["terrain_clearance"].min()))
            pair_gap = float(info["peer_clearance"].min()) + 2 * self.flight.vehicle.radius_m
            self.min_pair_distance = min(self.min_pair_distance, pair_gap)

    def _frame_context(self):
        tick = self.flight.tick
        wind = self.flight.wind.at(self.state.position)[0]
        return self.flight.targets[tick], self.flight.slots[tick], self.flight.target_velocity[tick], wind
