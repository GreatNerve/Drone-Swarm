import torch

from swarmv2.train.mission import SwarmMission


def test_popup_pair_appears_ahead_and_survives_other_resets():
    m = SwarmMission(3, 8, {"family": "rolling", "popups": 1.0, "episode_s": 12.0})
    m.reset([100001, 100002, 100003])
    u = torch.zeros(3, 8, 4)
    u[..., 0] = 0.9 * 9.81
    first = m.popup_t[:, 0].clone()
    while not bool((m.t >= first.max()).all()):
        m.step(u)
    t = m.env.terrain
    rows = t.sph[:, m.popup_base:m.popup_base + 1, :3]
    assert t.sph_mask[:, m.popup_base].all()
    rel = rows[:, 0, :2] - m.env.state.p.mean(1)[:, :2]
    assert ((rel * m.heading).sum(-1) > 2.0).all()
    assert (m.env.clearance > -1.0).all()
    m.reset_worlds(torch.tensor([True, False, False]), [100010])
    assert not m.env.terrain.sph_mask[0, m.popup_base:].any()
    assert m.env.terrain.sph_mask[1:, m.popup_base].all()


def test_popups_off_by_default():
    m = SwarmMission(2, 4, {"family": "rolling"})
    m.reset([100001, 100002])
    assert torch.isinf(m.popup_t).all()
