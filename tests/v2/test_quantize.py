import torch

from swarmv2.deploy.quantize import Actor, footprint, latency_ms, macs, quantize
from swarmv2.policy.observations import EGO_DIM
from swarmv2.policy.swarm_net import K_NEIGHBOURS, SwarmNet


def _x(g, w=3, d=4):
    return {"ego": torch.randn(w, d, EGO_DIM, generator=g), "nbr": torch.randn(w, d, K_NEIGHBOURS, 7, generator=g),
            "nbr_w": torch.rand(w, d, K_NEIGHBOURS, generator=g), "patch": torch.randn(w, d, 9, 9, generator=g),
            "rays": torch.rand(w, d, 80, generator=g)}


def test_int8_actor_close_to_fp32():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    net = SwarmNet(EGO_DIM, width=32)
    torch.nn.init.normal_(net.actor[-1].weight, std=0.1)
    actor = Actor(net).eval()
    q = quantize(actor, [_x(g) for _ in range(8)])
    x = _x(g)
    with torch.no_grad():
        a, b = actor(x), q(x)
    assert a.shape == (3, 4, 4) and 0 < (a - b).abs().max() < 0.05
    f = footprint(actor)
    assert f["int8_kb"] < f["fp32_kb"] / 3
    assert macs(actor, x) > 0 and latency_ms(q, x, count=3) > 0
