"""Phase 4 gate: shield on vs off in dense canyons, zero 50 Hz stalls with the async planner, mixed-terrain missions.

The flier is the geometric baseline tracking its formation slot, or a trained swarm_net checkpoint (--policy);
the shield (geometric backup), the planner and the physics are the real modules. Seeds are test seeds (100000+).
    uv run python -m swarmv2.gates.phase4 [--smoke] [--policy CHECKPOINT] [--out FILE]
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from swarmv2.config import AeroConfig, SimConfig, VehicleConfig
from swarmv2.controllers.geometric_baseline import GeometricController, shield_backup
from swarmv2.reasoning.digest import build_digest
from swarmv2.reasoning.planner import AsyncPlanner
from swarmv2.reasoning.verifier import Verifier
from swarmv2.safety.vo_shield import ShieldConfig, VOShield
from swarmv2.sim.aerodynamics import WindField, make_hooks
from swarmv2.sim.physics import hover_state, step
from swarmv2.sim.terrain import make_terrain

VEHICLE, SIM, AERO = VehicleConfig(), SimConfig(), AeroConfig()
DT = 1.0 / SIM.control_hz
SPACING = 0.25
FIXED = {"formation_preset": "DIAMOND", "formation_scale_m": 1.6, "cruise_speed_cap_mps": 3.0,
         "target_agl_m": 3.0, "agility_alpha": 0.3}
STALL_MS = 5.0
TEST_SEEDS = 100_000


def slot_offsets(preset, n, scale):
    """(n, 2) offsets (forward, left) in the heading frame."""
    i = np.arange(n)
    if preset == "COLUMN":
        return np.stack((-i * scale, 0 * i), 1)
    if preset == "LINE":
        return np.stack((0 * i, (i - (n - 1) / 2) * scale), 1)
    if preset == "V_SHAPE":
        k = (i + 1) // 2
        return np.stack((-k * scale, np.where(i % 2 == 1, 1, -1) * k * scale), 1)
    lattice = sorted(((x, y) for x in range(-4, 5) for y in range(-4, 5)),
                     key=lambda c: (abs(c[0]) + abs(c[1]), math.atan2(c[1], c[0])))
    return np.array(lattice[:n], dtype=float) * scale


class Paths:
    """Dense centre-line per world: the canyon midline, or a straight line along +x."""

    def __init__(self, terrain, family):
        w = terrain.n_worlds
        if family == "canyon":
            n = int(terrain.box_mask[0].sum()) // 2
            pts = ((terrain.box[:, 0:2 * n:2, :2] + terrain.box[:, 1:2 * n:2, :2]) / 2).numpy()
        else:
            x = np.linspace(-36.0, 36.0, 9)
            pts = np.stack([np.stack([x, 0 * x], -1)] * w)
        cum = np.concatenate((np.zeros((w, 1)), np.cumsum(np.linalg.norm(np.diff(pts, axis=1), axis=-1), 1)), 1)
        s = np.arange(int(cum[:, -1].max() / SPACING) + 1) * SPACING
        dense = np.stack([np.stack([np.interp(np.minimum(s, cum[k, -1]), cum[k], pts[k, :, c]) for c in (0, 1)], -1)
                          for k in range(w)])
        self.xy, self.length = torch.as_tensor(dense, dtype=torch.float32), torch.as_tensor(cum[:, -1], dtype=torch.float32)
        self.rows = torch.arange(w)

    def at(self, s):
        k = self.xy.shape[1] - 1
        idx = (s / SPACING).round().long().clamp(0, k)
        ahead = (idx + 4).clamp(max=k)
        back = (idx - 4).clamp(min=0)
        tangent = self.xy[self.rows, ahead] - self.xy[self.rows, back]
        return self.xy[self.rows, idx], tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def nearest_s(self, xy):
        return (self.xy - xy[:, None]).norm(dim=-1).argmin(-1).float() * SPACING


def _frame(xy_center, tangent, offsets):
    left = torch.stack((-tangent[..., 1], tangent[..., 0]), -1)
    return xy_center[:, None] + offsets[..., :1] * tangent[:, None] + offsets[..., 1:] * left[:, None]


def run(family, n_worlds, n_drones, steps, shield_on, planner=None, wind_mean=(2.0, 0.0, 0.0), lookahead_m=5.0,
        directive=FIXED, shield_cfg=ShieldConfig(), seed0=TEST_SEEDS, backend=None, sync=True, shield_mode="backup",
        pilot=None):
    """planner: None (fixed directive), 'heuristic' or 'custom' (uses backend); pilot: None (geometric baseline) or
    a factory (n_worlds, n_drones) -> callable(state, terrain, slot, alpha, agl) -> CTBR. Returns metrics."""
    terrain = make_terrain(family, np.arange(seed0, seed0 + n_worlds), split="test")
    paths = Paths(terrain, family)
    wind = WindField(n_worlds, n_drones, mean=wind_mean, aero=AERO, terrain_height=lambda p: terrain.height(p[..., :2]), seed=seed0)
    hooks = make_hooks(VEHICLE, AERO, wind=wind)
    shield = VOShield(VEHICLE, SIM, replace(shield_cfg, mode=shield_mode), backup=shield_backup(VEHICLE, SIM),
                      enabled=shield_on)
    flier = pilot(n_worlds, n_drones) if pilot else GeometricController(n_worlds, n_drones, VEHICLE, SIM)
    planners = ([AsyncPlanner(backend=backend, verifier=Verifier(), sync=sync) for _ in range(n_worlds)] if planner else None)
    cache, start = {}, 8.0

    def offsets_of(d):
        key = (d["formation_preset"], round(d["formation_scale_m"], 3))
        if key not in cache:
            cache[key] = torch.as_tensor(slot_offsets(key[0], n_drones, key[1]), dtype=torch.float32)
        return cache[key]

    s = torch.full((n_worlds,), start)
    center, tangent = paths.at(s)
    xy0 = _frame(center, tangent, torch.as_tensor(slot_offsets("COLUMN", n_drones, 1.0), dtype=torch.float32).expand(n_worlds, -1, -1))
    p0 = torch.cat((xy0, (terrain.height(xy0) + 3.0).unsqueeze(-1)), -1)
    state = hover_state(n_worlds, n_drones, VEHICLE, p=p0)
    crashed, touching = torch.zeros(n_worlds, n_drones, dtype=torch.bool), torch.zeros(n_worlds, n_drones, dtype=torch.bool)
    done_at = torch.full((n_worlds,), float("inf"))
    events, speed_sum, speed_n, rmse_sum, rmse_n, prev_heading = 0, 0.0, 0, 0.0, 0, [None] * n_worlds
    update_ms, digest_ms, loop_ms, last_signals = [], [], [], [{}] * n_worlds
    cached, rmse_w = [None] * n_worlds, torch.zeros(n_worlds)
    for k in range(steps):
        t0 = time.perf_counter()
        t = k * DT
        dirs = [planners[w].directive if planners else directive for w in range(n_worlds)]
        if planners and k % 5 == 0:
            tick = time.perf_counter()
            lead = paths.at(s + 6.0)[0]
            mean_wind = wind.mean.reshape(-1, 3)
            for w in range(n_worlds):
                cached[w] = build_digest(state, terrain, w, torch.cat((lead[w], p0[w, 0, 2:])), None,
                                         mean_wind[min(w, len(mean_wind) - 1)] + wind.gust[w, 0], float(rmse_w[w]), t,
                                         prev_heading[w])
            digest_ms.append((time.perf_counter() - tick) * 1e3)
        if planners:
            tick = time.perf_counter()
            for w in range(n_worlds):
                d = cached[w]
                signals = {"width_ahead_m": min(d["terrain"]["width_ahead_m"][:2]), "wind_speed_mps": d["wind"]["speed_mps"],
                           "heading_change_deg": d["target"]["heading_change_deg"], "slot_rmse_m": d["swarm"]["slot_rmse_m"]}
                before = planners[w].stats["requests"]
                planners[w].update(t, dict(d), signals)
                if planners[w].stats["requests"] != before:
                    prev_heading[w] = d["target"]["heading_deg"]
            update_ms.append((time.perf_counter() - tick) * 1e3 / n_worlds)
        cruise = torch.tensor([d["cruise_speed_cap_mps"] for d in dirs])
        agl = torch.tensor([d["target_agl_m"] for d in dirs])
        alpha = torch.tensor([d.get("agility_alpha", 0.3) for d in dirs])
        offsets = torch.stack([offsets_of(d) for d in dirs])
        s = torch.minimum(s + cruise * DT, paths.nearest_s(state.p.mean(1)[:, :2]) + 3.0)
        center, tangent = paths.at(s)
        aim, _ = paths.at(s + lookahead_m)
        slot = _frame(center, tangent, offsets)
        goal_xy = _frame(aim, tangent, offsets)
        if pilot:
            goal = torch.cat((goal_xy, (terrain.height(goal_xy) + agl[:, None]).unsqueeze(-1)), -1)
            action = flier(state, terrain, goal, alpha, agl)
        else:
            slot3 = torch.cat((slot, (terrain.height(slot) + agl[:, None]).unsqueeze(-1)), -1)
            v_ff = torch.cat(((tangent * cruise[:, None])[:, None].expand(-1, n_drones, -1), torch.zeros_like(slot3[..., :1])), -1)
            yaw = torch.atan2(tangent[:, 1], tangent[:, 0])[:, None].expand(-1, n_drones)
            action = flier(state, slot3, v_ff, yaw)
        action = shield(state, action, terrain, wind.sample(state.p))
        wind.step(DT)
        state = step(state, action, VEHICLE, SIM, drag_body=hooks["drag_body"], external_world=hooks["external_world"])
        terrain.step(DT)
        if not bool(torch.isfinite(state.p).all()):
            raise FloatingPointError("non-finite state")
        clear = terrain.clearance(state.p)[0] - VEHICLE.collision_radius_m  # as SwarmEnv
        dist = (state.p[:, :, None] - state.p[:, None]).norm(dim=-1) + torch.eye(n_drones)[None] * 1e9
        hit = (clear < 0) | (dist.amin(-1) < 2 * VEHICLE.collision_radius_m)
        events += int((hit & ~touching).sum())
        touching = hit
        alive = ~crashed & (done_at.isinf())[:, None]
        speed_sum += float((state.v.norm(dim=-1) * alive).sum())
        speed_n += int(alive.sum())
        rmse_w = (state.p[..., :2] - slot).norm(dim=-1).pow(2).mean(-1).sqrt()
        rmse_sum += float(rmse_w.mean())
        rmse_n += 1
        crashed |= hit
        finished = paths.nearest_s(state.p.mean(1)[:, :2]) >= paths.length - 2.0
        done_at = torch.where(finished & done_at.isinf(), torch.full_like(done_at, t), done_at)
        loop_ms.append((time.perf_counter() - t0) * 1e3)
        if bool(torch.isfinite(done_at).all()):
            break
    stats = shield.stats()
    return {"family": family, "worlds": n_worlds, "drones": n_drones, "steps": k + 1, "collision_events": events,
            "colliding_drones": int(crashed.sum()), "mean_speed_mps": speed_sum / max(1, speed_n),
            "slot_rmse_m": rmse_sum / max(1, rmse_n), "completed": int(torch.isfinite(done_at).sum()),
            "completion_s": float(done_at[torch.isfinite(done_at)].mean()) if bool(torch.isfinite(done_at).any()) else None,
            "shield": stats, "max_update_ms": max(update_ms, default=0.0), "max_digest_ms": max(digest_ms, default=0.0),
            "stalls": sum(m > STALL_MS for m in update_ms), "mean_loop_ms": float(np.mean(loop_ms)),
            "planner": ([{"stats": p.stats, "faults": p.faults[:3], "trace": p.trace(3)} for p in planners[:1]] if planners else None)}


def gate_shield(smoke, pilot=None):
    n_worlds, n_drones, steps = (2, 3, 60) if smoke else (8, 8, 1400)
    common = dict(family="canyon", n_worlds=n_worlds, n_drones=n_drones, steps=steps, wind_mean=(2.0, 1.0, 0.0),
                  pilot=pilot,
                  directive={**FIXED, "formation_preset": "COLUMN", "formation_scale_m": 1.0, "cruise_speed_cap_mps": 4.5})
    off, on = run(shield_on=False, **common), run(shield_on=True, **common)
    base = off["collision_events"]
    reduction = None if base == 0 else 1.0 - on["collision_events"] / base
    penalty = 1.0 - on["mean_speed_mps"] / max(off["mean_speed_mps"], 1e-6)
    return {"off": off, "on": on, "collision_reduction": reduction, "speed_penalty": penalty,
            "intervention_rate": on["shield"]["intervention_rate"],
            "pass": bool(reduction is not None and reduction > 0.70 and penalty < 0.05)}


def gate_stalls(smoke, pilot=None):
    calls = {"n": 0}

    def slow_backend(digest):
        calls["n"] += 1
        time.sleep(0.05 if smoke else 0.4)
        if calls["n"] == 2:
            return "{not json"
        from swarmv2.reasoning.heuristic_fallback import plan
        return plan(digest)

    result = run("rolling", 1 if smoke else 4, 3 if smoke else 8, 80 if smoke else 600, True, planner="custom",
                 backend=slow_backend, sync=False, pilot=pilot)
    return {"run": result, "stalls": result["stalls"], "max_update_ms": result["max_update_ms"],
            "pass": result["stalls"] == 0}


def gate_mission(smoke, pilot=None):
    n_worlds, n_drones, steps = (1, 3, 40) if smoke else (4, 8, 900)
    phases = [("open_valley", "rolling", (1.5, 0.0, 0.0)), ("narrow_gorge", "canyon", (2.0, 1.0, 0.0)),
              ("windy_ridge", "rolling", (8.0, 2.0, 0.0))]
    rows = []
    for name, family, wind in phases:
        kw = dict(family=family, n_worlds=n_worlds, n_drones=n_drones, steps=steps, shield_on=True, wind_mean=wind,
                  lookahead_m=2.0, pilot=pilot)
        rows.append({"phase": name, "fixed": run(planner=None, **kw), "planner": run(planner="heuristic", **kw)})
    total = lambda key, side: sum(r[side][key] for r in rows)
    coll_f, coll_p = total("collision_events", "fixed"), total("collision_events", "planner")
    rmse_f, rmse_p = total("slot_rmse_m", "fixed"), total("slot_rmse_m", "planner")
    done_f, done_p = total("completed", "fixed"), total("completed", "planner")
    better = coll_p < coll_f or (coll_p == coll_f and (done_p > done_f or (done_p == done_f and rmse_p <= rmse_f)))
    return {"phases": rows, "collisions": {"fixed": coll_f, "planner": coll_p}, "completed": {"fixed": done_f, "planner": done_p},
            "slot_rmse_m": {"fixed": rmse_f, "planner": rmse_p}, "pass": bool(better)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="swarmv2.gates.phase4")
    parser.add_argument("--smoke", action="store_true", help="tiny run for wiring checks (not a verdict)")
    parser.add_argument("--out", default=None, help="JSON output path")
    parser.add_argument("--only", choices=("shield", "stalls", "mission"), default=None)
    parser.add_argument("--policy", help="swarm_net checkpoint to fly (default or missing: the geometric baseline)")
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    pilot = None
    if args.policy and Path(args.policy).exists():
        from swarmv2.eval.runners import PolicyPilot
        pilot = lambda n_worlds, n_drones: PolicyPilot(args.policy, n_worlds, n_drones, dt=DT)
    elif args.policy:
        print(f"no checkpoint at {args.policy}; flying the geometric baseline", file=sys.stderr)
    gates = {"shield": gate_shield, "stalls": gate_stalls, "mission": gate_mission}
    report = {"gate": "phase4", "smoke": args.smoke, "seeds": f"{TEST_SEEDS}+",
              "flier": args.policy if pilot else "geometric_baseline"}
    for name, fn in gates.items():
        if args.only in (None, name):
            report[name] = fn(args.smoke, pilot)
    report["passed"] = all(report[n]["pass"] for n in gates if n in report)
    text = json.dumps(report, indent=2, default=float)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if (report["passed"] or args.smoke) else 1


if __name__ == "__main__":
    sys.exit(main())
