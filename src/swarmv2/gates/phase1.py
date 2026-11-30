"""Phase 1 exit gate (no-push/plan.md section 4): wind hover, AGL target following, 1,024-world throughput.

Thresholds (fixed here, before tuning): (a) hover in 8 m/s mean wind with sigma_g = 1.5 m/s, tau_g = 2.0 s:
position RMSE <= 0.5 m and max drift <= 1.5 m after a 5 s settle, no NaN, no collision; (b) 2 m/s target over
rolling terrain at 3 m AGL: horizontal RMSE <= 1.0 m, AGL RMSE <= 0.5 m after 3 s, no collision; (c) 1,024 x 8
drones in mixed terrain with 8 m/s wind: zero NaN over the run, throughput reported.
"""
import math
import time

import torch

from swarmv2.config import AeroConfig
from swarmv2.controllers import GeometricController
from swarmv2.sim.env import SwarmEnv

HOVER = {"mean_wind_mps": 8.0, "sigma_g_mps": 1.5, "tau_g_s": 2.0, "agl_m": 10.0, "settle_s": 5.0,
         "rmse_max_m": 0.5, "drift_max_m": 1.5}
FOLLOW = {"speed_mps": 2.0, "agl_m": 3.0, "mean_wind_mps": 3.0, "settle_s": 3.0, "rmse_max_m": 1.0,
          "agl_rmse_max_m": 0.5}


def _nan_count(*tensors):
    return int(sum((~torch.isfinite(t)).sum().item() for t in tensors))


def hover(device="cpu", n_worlds=16, duration_s=20.0, seed=1000):
    aero = AeroConfig(sigma_g_mps=HOVER["sigma_g_mps"], tau_g_s=HOVER["tau_g_s"])
    env = SwarmEnv(n_worlds, 1, "rolling", device, aero=aero, wind_mean=(HOVER["mean_wind_mps"], 0.0, 0.0),
                   spawn_agl_m=HOVER["agl_m"], episode_s=duration_s + 1, with_sensors=False)
    obs = env.reset(seed)
    ctrl = GeometricController(n_worlds, 1, device=device)
    target = obs["p"].clone()
    errors, collided = [], torch.zeros(n_worlds, 1, dtype=torch.bool, device=device)
    for k in range(int(duration_s / env.dt)):
        obs, hit, _ = env.step(ctrl(env.state, target))
        collided |= hit
        if env.t >= HOVER["settle_s"]:
            errors.append((obs["p"] - target).norm(dim=-1))
    err = torch.stack(errors)
    rmse, drift = err.pow(2).mean().sqrt().item(), err.max().item()
    nans = _nan_count(env.state.p, env.state.q)
    ok = nans == 0 and not bool(collided.any()) and rmse <= HOVER["rmse_max_m"] and drift <= HOVER["drift_max_m"]
    return {"pass": ok, "rmse_m": round(rmse, 4), "max_drift_m": round(drift, 4), "nans": nans,
            "collisions": int(collided.sum()), "worlds": n_worlds, "duration_s": duration_s, **HOVER}


def follow(device="cpu", n_worlds=8, duration_s=15.0, seed=1000):
    env = SwarmEnv(n_worlds, 1, "rolling", device, wind_mean=(FOLLOW["mean_wind_mps"], 0.0, 0.0),
                   spawn_agl_m=FOLLOW["agl_m"], episode_s=duration_s + 1, with_sensors=False)
    obs = env.reset(seed)
    ctrl = GeometricController(n_worlds, 1, device=device)
    heading = torch.linspace(0, 2 * math.pi, n_worlds + 1, device=device)[:-1, None]
    direction = torch.stack((torch.cos(heading), torch.sin(heading), torch.zeros_like(heading)), -1)
    start, velocity = obs["p"].clone(), FOLLOW["speed_mps"] * direction
    xy_err, agl_err, min_agl = [], [], math.inf
    collided = torch.zeros(n_worlds, 1, dtype=torch.bool, device=device)
    for k in range(int(duration_s / env.dt)):
        target = start + velocity * env.t
        env.set_target(target, velocity, heading)
        obs, hit, _ = env.step(ctrl(env.state, target, velocity, heading, terrain=env.terrain, agl=FOLLOW["agl_m"]))
        collided |= hit
        agl = obs["p"][..., 2] - env.terrain.height(obs["p"][..., :2])
        min_agl = min(min_agl, agl.min().item())
        if env.t >= FOLLOW["settle_s"]:
            xy_err.append((obs["p"][..., :2] - (start + velocity * env.t)[..., :2]).norm(dim=-1))
            agl_err.append(agl - FOLLOW["agl_m"])
    rmse = torch.stack(xy_err).pow(2).mean().sqrt().item()
    agl_rmse = torch.stack(agl_err).pow(2).mean().sqrt().item()
    nans = _nan_count(env.state.p, env.state.q)
    ok = (nans == 0 and not bool(collided.any()) and rmse <= FOLLOW["rmse_max_m"]
          and agl_rmse <= FOLLOW["agl_rmse_max_m"])
    return {"pass": ok, "xy_rmse_m": round(rmse, 4), "agl_rmse_m": round(agl_rmse, 4),
            "min_agl_m": round(min_agl, 3), "nans": nans, "collisions": int(collided.sum()),
            "worlds": n_worlds, "duration_s": duration_s, **FOLLOW}


def throughput(device="cpu", n_worlds=1024, n_drones=8, steps=50, seed=2000, with_sensors=True):
    env = SwarmEnv(n_worlds, n_drones, "mixed", device, wind_mean=(8.0, 0.0, 0.0), episode_s=1e9,
                   with_sensors=with_sensors)
    obs = env.reset(seed)
    ctrl = GeometricController(n_worlds, n_drones, device=device)
    target = obs["p"].clone()
    nans = 0
    sync = torch.cuda.synchronize if env.device.type == "cuda" else (lambda: None)
    env.step(ctrl(env.state, target))  # warm-up
    sync()
    began = time.perf_counter()
    for _ in range(steps):
        obs, _, _ = env.step(ctrl(env.state, target))
        nans += _nan_count(obs["p"], obs["q"], *(obs[k] for k in ("rays", "height_patch") if k in obs))
    sync()
    seconds = time.perf_counter() - began
    return {"pass": nans == 0, "device": str(env.device), "worlds": n_worlds, "drones": n_drones, "steps": steps,
            "nans": nans, "sensors": with_sensors, "ms_per_step": round(1000 * seconds / steps, 2),
            "env_steps_per_s": round(n_worlds * steps / seconds), "drone_steps_per_s": round(
                n_worlds * n_drones * steps / seconds)}


def run(smoke=False, device="cpu"):
    results = {"hover_wind": hover(device, 4 if smoke else 16, 10.0 if smoke else 20.0),
               "follow_terrain": follow(device, 4 if smoke else 8, 10.0 if smoke else 15.0),
               "parallel_1024": throughput(device, steps=10 if smoke else 50)}
    results["pass"] = all(r["pass"] for r in results.values())
    results["smoke"] = smoke
    return results


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(prog="swarmv2 gate1", description="Phase 1 exit gate: wind hover, terrain following, 1,024 envs")
    p.add_argument("--smoke", action="store_true", help="Shorter runs and fewer worlds")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", help="Also write the JSON result to this path")
    a = p.parse_args(argv)
    result = run(a.smoke, a.device)
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    for name in ("hover_wind", "follow_terrain", "parallel_1024"):
        print(f"{'PASS' if result[name]['pass'] else 'FAIL'} {name}")
    print(f"{'PASS' if result['pass'] else 'FAIL'} gate1{' (smoke)' if a.smoke else ''}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
