"""Phase 2 gate on validation seeds 1000-1999.

STEADY (alpha = 0): position RMSE < 0.15 m and tilt std < 2.5 deg under 6 m/s mean wind plus OU gusts
(sigma_g, tau_g from AeroConfig, reported in the JSON). AGILE switch: alpha 0 -> 1 mid-flight raises the measured
cruise speed > 2.5x with no crash and no oscillation; cruise_speed_cap(alpha) is explicit and reported.
"""
import argparse
import math

import numpy as np
import torch

from swarmv2.config import AeroConfig
from swarmv2.io.files import write_json_atomic
from swarmv2.policy.ego_policy import EgoPolicy
from swarmv2.policy.observations import V_AGILE_MPS, V_STEADY_MPS, cruise_speed_cap
from swarmv2.policy.wind_estimator import WindEstimator
from swarmv2.seeds import check
from swarmv2.train import domain_rand
from swarmv2.train.rollout import FlightSim
from swarmv2.train.train_bptt import load_checkpoint

RMSE_MAX_M = 0.15
TILT_STD_MAX_DEG = 2.5
SPEED_RATIO_MIN = 2.5
RATE_RMS_MAX_DPS = 30.0
WIND_MPS = 6.0


def _headings(seeds):
    return torch.tensor([np.random.default_rng(s).uniform(-math.pi, math.pi) for s in seeds], dtype=torch.float32)


@torch.no_grad()
def _run(env, policy, estimator, steps, on_step=None):
    out = []
    for t in range(steps):
        if on_step is not None:
            on_step(t)
        obs, _ = env.observe(estimator)
        ctbr, x = policy.mean_action(obs)
        _, _, info = env.step(ctbr, x)
        out.append((env.state.p[:, 0].clone(), env.state.v[:, 0].clone(), env.state.omega[:, 0].clone(),
                    info["tilt"][:, 0].clone(), info["crashed"].clone(), (env.target - env.state.p)[:, 0].clone()))
    return [torch.stack(z) for z in zip(*out)]  # each (T, W, ...)


def steady(policy, estimator, seeds, burn_in, steps):
    params = domain_rand.nominal(len(seeds), WIND_MPS, _headings(seeds))
    env = FlightSim(params, seed=seeds[0], window=estimator.cfg.window)
    env.reset(torch.ones(len(seeds), dtype=torch.bool), alpha=torch.zeros(len(seeds)),
              cruise=torch.zeros(len(seeds), dtype=torch.bool), offset_m=0.0)
    _, _, _, tilt, crashed, err = _run(env, policy, estimator, burn_in + steps)
    err, tilt = err[burn_in:], tilt[burn_in:]
    rmse = float(err.pow(2).sum(-1).mean().sqrt())
    tilt_std = float(torch.rad2deg(tilt).std(0).mean())
    return {"rmse_m": rmse, "tilt_std_deg": tilt_std, "crashes": int(crashed.any(0).sum()),
            "passed": rmse < RMSE_MAX_M and tilt_std < TILT_STD_MAX_DEG}


def agile_switch(policy, estimator, seeds, phase_steps, measure_steps):
    n = len(seeds)
    env = FlightSim(domain_rand.nominal(n, 0.0), seed=seeds[0], window=estimator.cfg.window)
    env.reset(torch.ones(n, dtype=torch.bool), alpha=torch.zeros(n), cruise=torch.ones(n, dtype=torch.bool))

    def switch(t):
        if t == phase_steps:
            env.alpha = torch.ones_like(env.alpha)

    _, v, omega, tilt, crashed, _ = _run(env, policy, estimator, 2 * phase_steps, switch)
    speed = v[..., :2].norm(dim=-1)
    v0 = float(speed[phase_steps - measure_steps:phase_steps].mean())
    v1 = float(speed[-measure_steps:].mean())
    ratio = v1 / max(v0, 1e-6)
    rate_rms = float(torch.rad2deg(omega[phase_steps:]).pow(2).sum(-1).mean().sqrt())
    n_crash = int(crashed.any(0).sum())
    return {"speed_alpha0_mps": v0, "speed_alpha1_mps": v1, "speed_ratio": ratio,
            "cap_alpha0_mps": cruise_speed_cap(0.0), "cap_alpha1_mps": cruise_speed_cap(1.0),
            "rate_rms_after_switch_dps": rate_rms, "max_tilt_deg": float(torch.rad2deg(tilt).max()),
            "crashes": n_crash,
            "passed": ratio > SPEED_RATIO_MIN and n_crash == 0 and rate_rms < RATE_RMS_MAX_DPS}


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarmv2 gate-phase2", description=__doc__)
    p.add_argument("--checkpoint", default="runs/v2/phase2/bptt.pt")
    p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--out", default="runs/v2/gates/phase2.json")
    p.add_argument("--smoke", action="store_true", help="untrained policy unless --checkpoint exists, tiny run")
    a = p.parse_args(argv)
    hz = 50
    if a.smoke:
        n_seeds, burn_in, steps, phase, measure = 2, 2, 4, 4, 2
        try:
            policy, estimator = load_checkpoint(a.checkpoint)
        except FileNotFoundError:
            policy, estimator = EgoPolicy(), WindEstimator()
    else:
        n_seeds, burn_in, steps, phase, measure = a.seeds, 3 * hz, 10 * hz, 6 * hz, 2 * hz
        policy, estimator = load_checkpoint(a.checkpoint)
    policy.eval(), estimator.eval()
    seeds = [check(s, "validation") for s in range(1000, 1000 + n_seeds)]
    aero = AeroConfig()
    report = {"phase": 2, "smoke": a.smoke, "checkpoint": a.checkpoint, "seeds": [seeds[0], seeds[-1]],
              "wind_mean_mps": WIND_MPS, "sigma_g_mps": aero.sigma_g_mps, "tau_g_s": aero.tau_g_s,
              "cruise_speed_cap": f"{V_STEADY_MPS} + ({V_AGILE_MPS} - {V_STEADY_MPS}) * alpha",
              "thresholds": {"rmse_m": RMSE_MAX_M, "tilt_std_deg": TILT_STD_MAX_DEG,
                             "speed_ratio": SPEED_RATIO_MIN, "rate_rms_dps": RATE_RMS_MAX_DPS},
              "steady": steady(policy, estimator, seeds, burn_in, steps),
              "agile_switch": agile_switch(policy, estimator, seeds, phase, measure)}
    report["passed"] = report["steady"]["passed"] and report["agile_switch"]["passed"]
    write_json_atomic(a.out, report)
    print(report)
    return 0 if report["passed"] or a.smoke else 1


if __name__ == "__main__":
    raise SystemExit(main())
