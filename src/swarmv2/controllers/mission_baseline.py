"""Geometric tracking with scripted traffic prediction for the mission baseline."""
import numpy as np

from ..sim.torch_physics import CONTROL_DT_S
from .geometric_baseline import GeometricBaseline

BYPASS_OFFSET_M = 1.65
BYPASS_WIDTH_M = 3.3


class MissionBaseline:
    """Track a smooth bypass around each scripted sphere, then rejoin the mission slots."""

    def __init__(self, env):
        self.controller = GeometricBaseline(env.vehicle)
        self.slots = env.slots
        self.velocity = env.slot_velocity
        if env.encounters:
            self.slots = env.slots.copy()
            centers = env.terrain.sphere_centers(env.times)
            separation = env.slots[..., None, :2] - centers[:, None, :, :2]
            # A lateral pass keeps the column under the gate beams on the mixed course.
            # For a crossing sphere, climbing avoids committing to either side of its path.
            for index, encounter in enumerate(env.encounters):
                axis = 1 if encounter.kind == "head_on" else 2
                distance_squared = (separation[..., index, :] ** 2).sum(axis=-1)
                self.slots[..., axis] += BYPASS_OFFSET_M * np.exp(-distance_squared / (2.0 * BYPASS_WIDTH_M ** 2))
            self.velocity = np.gradient(self.slots, CONTROL_DT_S, axis=0)

    def act(self, env):
        return self.controller.act(env.state, self.slots[env.tick], self.velocity[env.tick],
                                   wind=env.wind.at(env.state.position))
