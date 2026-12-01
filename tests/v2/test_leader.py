import torch

from swarmv2.train.mission import SwarmMission


def _run(leader, steps=750):
    m = SwarmMission(2, 8, {"family": "rolling", "leader": leader, "episode_s": 30.0})
    m.reset([100001, 100002])
    u = torch.zeros(2, 8, 4)
    u[..., 0] = 0.9 * 9.81
    vel, shift = [], []
    for _ in range(steps):
        m.step(u)
        vel.append(m.vel.clone())
        shift.append(m.shift.norm(dim=-1))
    return torch.stack(vel), torch.stack(shift)


def test_leader_changes_speed_and_jinks():
    vel, shift = _run(1.0)
    dv = vel.diff(dim=0) / 0.02
    assert (dv < -0.5).any() and (dv > 0.5).any()
    assert shift.max() > 1.0


def test_leader_off_has_no_jinks():
    _, shift = _run(0.0, 300)
    assert shift.max() == 0.0
