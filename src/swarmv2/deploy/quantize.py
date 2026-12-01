"""Int8 deployment check for the SwarmNet actor (the part that flies onboard).

Simulated integer inference: weights int8 symmetric per output channel; inputs of every Linear/Conv int8 symmetric
per tensor, scales calibrated (abs max) on observations from fp32 flights over validation seeds. Attention matmuls,
softmax, LayerNorm and activations stay float (an MCU port keeps them in fixed point or float).
Reports actor size, MACs per drone step, action error and fp32/int8 latency on this machine.
"""
import argparse
import copy
import time

import torch
from torch import nn

from swarmv2.io.files import write_json_atomic
from swarmv2.seeds import VALIDATION


def _fake_int8(x, scale):
    return torch.clamp(torch.round(x / scale), -127, 127) * scale


def _layers(model):
    return [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


class Actor(nn.Module):
    """Deterministic onboard actor: observation dict -> Beta mean action in [0, 1]."""

    def __init__(self, model):
        super().__init__()
        self.enc, self.head = model.actor_enc, model.actor

    def forward(self, x):
        a, b = (nn.functional.softplus(self.head(self.enc(x))) + 1.0).chunk(2, -1)
        return a / (a + b)


def quantize(actor, calib):
    """Copy of actor with int8 weights and calibrated int8 layer inputs; calib: list of observation dicts."""
    q = copy.deepcopy(actor).eval()
    amax = {}
    hooks = [m.register_forward_pre_hook(lambda m, a: amax.__setitem__(m, max(amax.get(m, 0.0), float(a[0].abs().max()))))
             for m in _layers(q)]
    with torch.no_grad():
        for x in calib:
            q(x)
    for h in hooks:
        h.remove()
    with torch.no_grad():
        for m in _layers(q):
            w = m.weight
            s = w.abs().flatten(1).amax(1).clamp_min(1e-12) / 127
            m.weight.copy_(_fake_int8(w, s.view(-1, *[1] * (w.dim() - 1))))
            scale = max(amax.get(m, 0.0), 1e-12) / 127
            m.register_forward_pre_hook(lambda m, a, s=scale: (_fake_int8(a[0], s),) + a[1:])
    return q


def footprint(actor):
    params = sum(p.numel() for p in actor.parameters())
    weights = sum(m.weight.numel() for m in _layers(actor))
    return {"params": params, "fp32_kb": params * 4 / 1024,
            "int8_kb": (weights + 4 * (params - weights) + 4 * sum(m.weight.shape[0] for m in _layers(actor))) / 1024}


def macs(actor, x):
    total = [0]

    def count(m, a, out):
        total[0] += m.weight.numel() * out.numel() // m.weight.shape[0]

    hooks = [m.register_forward_hook(count) for m in _layers(actor)]
    with torch.no_grad():
        actor(x)
    for h in hooks:
        h.remove()
    drones = x["ego"].shape[0] * x["ego"].shape[1]
    return total[0] // drones


def _one_drone(x):
    return {k: v[:1, :1] for k, v in x.items()}


def latency_ms(actor, x, count=200):
    x = _one_drone(x)
    with torch.no_grad():
        for _ in range(10):
            actor(x)
        t = time.perf_counter()
        for _ in range(count):
            actor(x)
    return (time.perf_counter() - t) / count * 1e3


def collect(checkpoint, seeds, steps, drones=8, every=5):
    """Observation dicts from fp32 flights of the checkpoint (mission defaults, one world per seed)."""
    from swarmv2.train.mission import SwarmMission
    from swarmv2.train.train_ppo import load_policy, observe, to_ctbr, wind_estimate
    model, estimator, _ = load_policy(checkpoint)
    m = SwarmMission(len(seeds), drones, {"family": "mixed"})
    obs, out = m.reset(list(seeds)), []
    with torch.no_grad():
        for k in range(steps):
            x = observe(m, obs, wind_estimate(estimator, m))
            if k % every == 0:
                out.append(x)
            obs, _, _ = m.step(to_ctbr(model.act(x, deterministic=True)[0]))
    return model, out


def report(checkpoint, calib_seeds=4, eval_seeds=4, steps=250):
    seeds = list(VALIDATION)
    model, calib = collect(checkpoint, seeds[:calib_seeds], steps)
    _, held = collect(checkpoint, seeds[calib_seeds:calib_seeds + eval_seeds], steps)
    actor = Actor(model).eval()
    q = quantize(actor, calib)
    with torch.no_grad():
        err = torch.cat([(actor(x) - q(x)).abs().flatten(0, 1) for x in held])
    return {"checkpoint": str(checkpoint), **footprint(actor), "macs_per_drone_step": macs(actor, held[0]),
            "action_abs_err_mean": float(err.mean()), "action_abs_err_p99": float(err.quantile(0.99)),
            "action_abs_err_max": float(err.max()),
            "latency_ms_fp32": latency_ms(actor, held[0]), "latency_ms_int8_sim": latency_ms(q, held[0]),
            "note": "actions in [0, 1]; latency is this PC (one drone, batch 1), not the MCU"}


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarmv2 quantize", description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default="models/v2/curriculum/stage4/best.pt")
    p.add_argument("--out", default="runs/v2/quant/report.json")
    p.add_argument("--steps", type=int, default=250)
    a = p.parse_args(argv)
    r = report(a.checkpoint, steps=a.steps)
    write_json_atomic(a.out, r)
    for k, v in r.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
