"""Short memory for sensed objects and neighbours: one that vanishes for a moment is kept, moving on at its last velocity."""
import torch

MATCH_M = 0.6  # a seen object this close to where a remembered one should be is the same one


class ObjectTracker:
    def __init__(self, hold: int, dt: float):
        self.hold, self.dt, self.kept = hold, dt, None

    def reset(self) -> None:
        self.kept = None

    def __call__(self, rows: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """rows [drones, objects, 8] (offset, relative velocity, radius, seen) with vanished objects put back."""
        speed = own[:, None, 3:6]
        if self.kept is not None and len(self.kept[0]) == len(rows):
            old, age = self.kept
            velocity = old[..., 3:6] - speed
            old = torch.cat((old[..., :3] + velocity * self.dt, velocity, old[..., 6:]), -1)
            seen, alive = rows[..., 7] > 0, (old[..., 7] > 0) & (age < self.hold)
            near = (torch.cdist(old[..., :3], rows[..., :3]) < MATCH_M) & seen[:, None]
            lost = alive & ~near.any(-1)
            both = torch.cat((rows, old * lost[..., None]), 1)
            ages = torch.cat((torch.zeros_like(age), age + 1), 1)
            distance = both[..., :3].norm(dim=-1).masked_fill(both[..., 7] == 0, float("inf"))
            order = distance.argsort(dim=-1, stable=True)[:, :rows.shape[1]]
            keep = order[..., None].expand(-1, -1, 8)
            changed = lost.any(-1)
            rows = torch.where(changed[:, None, None], both.gather(1, keep), rows)
            age = torch.where(changed[:, None], ages.gather(1, order), torch.zeros_like(age))
        else:
            age = torch.zeros_like(rows[..., 7])
        self.kept = torch.cat((rows[..., :3], rows[..., 3:6] + speed, rows[..., 6:]), -1), age
        return rows


class Trackers:
    """One tracker for objects and one for neighbours; hold 0 changes nothing."""

    def __init__(self, hold: int, dt: float):
        self.each = {key: ObjectTracker(hold, dt) for key in ("obstacles", "neighbors")} if hold else {}

    def reset(self) -> None:
        for tracker in self.each.values():
            tracker.reset()

    def __call__(self, observation: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {**observation, **{k: t(observation[k], observation["self"]) for k, t in self.each.items()}}
