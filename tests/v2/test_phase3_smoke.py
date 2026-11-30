"""Phase 3 smoke: swarm net for any drone count and one tiny Beta-PPO update on synthetic data."""
import torch

from swarmv2.gates import phase3
from swarmv2.policy.swarm_net import K_NEIGHBOURS, SwarmNet, neighbour_features, to_ctbr
from swarmv2.train import curriculum
from swarmv2.train import train_bptt
from swarmv2.train.mission import SwarmMission, pick_seeds
from swarmv2.train.train_ppo import PPOConfig, gae, make_wind_estimator, ppo_update, warm_start


def inputs(w, d, ego_dim=20):
    pos, vel = torch.randn(w, d, 3) * 3, torch.randn(w, d, 3)
    nbr, nw = neighbour_features(pos, vel, torch.rand(w, d))
    return {"ego": torch.randn(w, d, ego_dim), "nbr": nbr, "nbr_w": nw, "patch": torch.randn(w, d, 9, 9),
            "rays": torch.rand(w, d, 80)}


def test_net_any_drone_count_and_update():
    torch.manual_seed(0)
    net = SwarmNet(20, width=32, central_critic=True)
    for d in (1, 3, 8, 16):
        u, logp, v = net.act(inputs(2, d))
        assert u.shape == (2, d, 4) and logp.shape == v.shape == (2, d)
        assert torch.isfinite(to_ctbr(u)).all()
    t, w, d = 4, 2, 3
    x = inputs(t * w, d)
    with torch.no_grad():
        u, logp, v = net.act(x)
    r = torch.randn(t, w, d)
    adv, ret = gae(r, v.view(t, w, d), torch.zeros(w, d), torch.ones(t, w, d), 0.99, 0.95)
    batch = {"x": x, "u": u, "logp": logp, "adv": adv.reshape(t * w, d), "ret": ret.reshape(t * w, d),
             "mask": torch.ones(t * w, d)}
    before = [p.clone() for p in net.parameters()]
    stats = ppo_update(net, torch.optim.Adam(net.parameters(), 1e-3), batch, PPOConfig(epochs=1, minibatches=2))
    assert all(map(lambda s: s == s, stats.values()))
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    assert x["nbr"].shape[2] == K_NEIGHBOURS


def test_curriculum_and_gate_wiring():
    assert sorted(curriculum.STAGES) == [1, 2, 3, 4]
    check = curriculum.promotion_check(curriculum.STAGES[1])
    assert check({"update": 100, "train_success": 0.99, "val_success": 0.99})
    assert not check({"update": 100, "train_success": 0.5, "val_success": 0.99})
    assert callable(phase3.main) and callable(curriculum.main)


def test_mission_resets_worlds_in_place():
    m = SwarmMission(3, 4, {"family": ("canyon", "gates"), "wind_mps": (2.0, 4.0), "episode_s": 0.1})
    m.reset(pick_seeds(("canyon", "gates"), range(100), 3))
    assert set(m.env.terrain.families) <= {"canyon", "gates"}
    keep = m.env.state.p[1].clone()
    obs = m.reset_worlds(torch.tensor([True, False, True]), [101, 102])
    assert m.env.seeds[0] == 101 and m.env.seeds[2] == 102 and torch.equal(m.env.state.p[1], keep)
    assert all(torch.isfinite(v).all() for v in obs.values())
    hover = torch.tensor([0.9 * 9.81, 0.0, 0.0, 0.0]).expand(3, 4, 4)
    for _ in range(5):
        obs, collided, done = m.step(hover)
    assert done.all() and m.timed_out.all() and m.slot.shape == (3, 4, 3)


def test_bptt_checkpoint_warm_starts_branch_a(tmp_path):
    ckpt = tmp_path / "bptt.pt"
    assert train_bptt.main(["--smoke", "--iterations", "1", "--checkpoint", str(ckpt)]) == 0
    policy, estimator = train_bptt.load_checkpoint(ckpt)
    net, est = SwarmNet(policy.cfg.obs_dim, width=policy.cfg.hidden), make_wind_estimator("cpu")
    assert warm_start(net, ckpt, est) == 8
    assert torch.equal(net.actor_enc.ego[2].weight, policy.actor[2].weight)
    assert torch.equal(net.critic_enc.ego[0].weight, policy.critic[0][0].weight)
    assert all(torch.equal(a, b) for a, b in zip(est.parameters(), estimator.parameters()))
