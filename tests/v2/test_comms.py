import torch

from swarmv2.policy.swarm_net import neighbour_features
from swarmv2.sim.comms import NeighbourLink


def _link(delay=0, loss=0.0, pos=0.0, vel=0.0, max_delay=5):
    link = NeighbourLink(2, 4, max_delay, 0.02, "cpu", torch.float32)
    link.configure(torch.arange(2), delay, loss, pos, vel)
    return link


def _traj(n=10):
    g = torch.Generator().manual_seed(0)
    return [(torch.randn(2, 4, 3, generator=g), torch.randn(2, 4, 3, generator=g)) for _ in range(n)]


def test_perfect_link_is_truth():
    link, traj = _link(), _traj()
    link.reset(torch.ones(2, dtype=torch.bool), *traj[0])
    for p, v in traj[1:]:
        link.step(p, v)
        op, ov = link.view()
        assert torch.allclose(op, p[:, None].expand_as(op)) and torch.allclose(ov, v[:, None].expand_as(ov))
        a = neighbour_features(p, v, others=(op, ov))
        b = neighbour_features(p, v)
        assert all(torch.allclose(x, y) for x, y in zip(a, b))


def test_delay_dead_reckons_old_message():
    link, traj = _link(delay=3), _traj()
    link.reset(torch.ones(2, dtype=torch.bool), *traj[0])
    for p, v in traj[1:]:
        link.step(p, v)
    p_old, v_old = traj[-4]
    op, _ = link.view()
    assert torch.allclose(op, (p_old + v_old * 3 * 0.02)[:, None].expand_as(op), atol=1e-6)


def test_total_loss_keeps_last_message_and_ages():
    link, traj = _link(loss=1.0), _traj()
    link.reset(torch.ones(2, dtype=torch.bool), *traj[0])
    for p, v in traj[1:]:
        link.step(p, v)
    p0, v0 = traj[0]
    assert torch.all(link.age == len(traj) - 1)
    op, _ = link.view()
    assert torch.allclose(op, (p0 + v0 * (len(traj) - 1) * 0.02)[:, None].expand_as(op), atol=1e-6)


def test_gps_noise_is_shared_by_receivers():
    link, (p, v) = _link(pos=0.5), _traj(1)[0]
    link.reset(torch.ones(2, dtype=torch.bool), p, v)
    link.step(p, v)
    op, _ = link.view()
    assert not torch.allclose(op[:, 0], p) and torch.allclose(op[:, 0], op[:, 1])
