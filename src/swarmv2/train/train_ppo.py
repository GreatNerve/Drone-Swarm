"""Stage B: vectorized parameter-sharing Beta-PPO with GAE over (worlds, drones), resumable and Ctrl+C safe.

Output folder: latest.pt (every update, exact resume incl. RNG states), best.pt / best.json (validation seeds
1000-1999), training.jsonl, evaluations.jsonl.
"""
import argparse
import json
import math
import signal
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .. import seeds as seedlib
from ..device import resolve
from ..io.files import (append_jsonl, dumps, load_torch, read_jsonl, save_torch_atomic, write_json_atomic,
                        write_text_atomic)
from ..policy.swarm_net import SwarmNet, neighbour_features, to_ctbr

CHECKPOINT_FORMAT = "swarmv2-ppo-1"
COLLISION_PENALTY = 10.0
NEAR_OBSTACLE_M = 2.0


@dataclass
class PPOConfig:
    worlds: int = 16
    drones: int = 8
    horizon: int = 128
    updates: int = 2000
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.003
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    width: int = 128
    central_critic: bool = True
    eval_every: int = 25
    eval_seeds: int = 8
    eval_steps: int = 1000


SMOKE = {"worlds": 2, "drones": 3, "horizon": 6, "updates": 1, "epochs": 1, "minibatches": 2,
         "eval_every": 1, "eval_seeds": 1, "eval_steps": 6, "width": 32}


# ---- adapters to the env / observation / reward modules (one place to fix if their names change) ----

def make_env(worlds, drones, device, env_kwargs):
    from ..sim.env import SwarmEnv
    return SwarmEnv(n_worlds=worlds, n_drones=drones, device=device, **env_kwargs)


def make_wind_estimator(device):
    try:
        from ..policy.wind_estimator import WindEstimator
    except ImportError:
        return None
    return WindEstimator().to(device)


def wind_estimate(estimator, obs):
    if estimator is None:
        return obs.get("wind_hat", torch.zeros_like(obs["vel"]))
    with torch.no_grad():
        return estimator.update(obs) if hasattr(estimator, "update") else estimator(obs)


def observe(obs, wind_hat):
    from ..policy.observations import build_ego_obs
    alive = obs.get("alive")
    nbr, w = neighbour_features(obs["pos"], obs["vel"], obs.get("yaw"), alive=alive)
    x = {"ego": build_ego_obs(obs, wind_hat), "nbr": nbr, "nbr_w": w, "patch": obs["height_patch"],
         "rays": obs["rays"].flatten(2)}
    if alive is not None:
        x["alive"] = alive.float()
    return x


def reward(obs, ctbr, prev_ctbr, collisions):
    from ..policy.reward import compute_reward
    r = compute_reward(obs, ctbr, prev_ctbr)
    return r - COLLISION_PENALTY * collisions.float()


def slot_error(obs):
    if "slot_error" in obs:
        return obs["slot_error"]
    if "slot" in obs:
        return (obs["pos"] - obs["slot"]).norm(dim=-1)
    return None


def env_dt(env):
    return float(getattr(env, "dt", 0.02))


# ---- PPO core ----

def gae(rewards, values, next_value, nonterminal, gamma, lam):
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(rewards.shape[0])):
        nv = next_value if t == rewards.shape[0] - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * nonterminal[t] - values[t]
        last = delta + gamma * lam * nonterminal[t] * last
        adv[t] = last
    return adv, adv + values


def ppo_update(model, optimizer, batch, cfg, generator=None):
    """batch: x (dict of (N, D, ...)), u, logp, adv, ret, mask (N, D). Rows keep their drones together."""
    n = batch["u"].shape[0]
    mask = batch["mask"]
    adv = batch["adv"]
    m = mask.sum().clamp_min(1.0)
    mean = (adv * mask).sum() / m
    std = (((adv - mean) ** 2 * mask).sum() / m).sqrt()
    adv = (adv - mean) / (std + 1e-8)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
    count = 0
    size = max(1, n // cfg.minibatches)
    for _ in range(cfg.epochs):
        order = torch.randperm(n, generator=generator).to(mask.device)
        for start in range(0, n, size):
            idx = order[start:start + size]
            x = {k: v[idx] for k, v in batch["x"].items()}
            mk = mask[idx]
            mn = mk.sum().clamp_min(1.0)
            logp, ent, value = model.evaluate(x, batch["u"][idx])
            ratio = (logp - batch["logp"][idx]).exp()
            a = adv[idx]
            pl = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            policy_loss = (pl * mk).sum() / mn
            value_loss = (((value - batch["ret"][idx]) ** 2) * mk).sum() / mn
            entropy = (ent * mk).sum() / mn
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                stats["approx_kl"] += (((ratio - 1) - (logp - batch["logp"][idx])) * mk).sum().item() / mn.item()
                stats["clip_frac"] += (((ratio - 1).abs() > cfg.clip).float() * mk).sum().item() / mn.item()
            count += 1
    return {k: v / max(count, 1) for k, v in stats.items()}


class Runner:
    """Steps W worlds; finished worlds wait (masked) until all are done, unless the env resets worlds itself."""

    def __init__(self, env, estimator, rng, worlds):
        self.env, self.estimator, self.rng, self.worlds = env, estimator, rng, worlds
        self.reset()

    def reset(self):
        self.obs = self.env.reset(seedlib.training_seeds(self.rng, self.worlds))
        w, d = self.obs["pos"].shape[:2]
        self.active = torch.ones(w, dtype=torch.bool, device=self.obs["pos"].device)
        self.collided = torch.zeros(w, dtype=torch.bool, device=self.active.device)
        self.prev = torch.zeros(w, d, 4, device=self.active.device)
        self.x = observe(self.obs, wind_estimate(self.estimator, self.obs))

    def step(self, ctbr):
        obs, collisions, done = self.env.step(ctbr)
        collisions = collisions.bool()
        done = done.bool()
        if done.dim() == 2:
            done = done.all(-1)
        r = reward(obs, ctbr, self.prev, collisions)
        self.prev = ctbr
        self.obs = obs
        self.collided |= collisions.any(-1) & self.active
        finished = done & self.active
        episodes = [(not c) for c in self.collided[finished].tolist()]
        self.active &= ~done
        term = collisions | done[:, None]
        if not self.active.any():
            self.reset()
        else:
            self.x = observe(obs, wind_estimate(self.estimator, obs))
        return r, term, episodes


def collect(model, runner, horizon):
    xs, us, logps, values, rewards, terms, masks, episodes = [], [], [], [], [], [], [], []
    for _ in range(horizon):
        x = runner.x
        mask = runner.active[:, None].float() * x.get("alive", torch.ones_like(x["nbr_w"][..., 0]))
        with torch.no_grad():
            u, logp, v = model.act(x)
        r, term, eps = runner.step(to_ctbr(u))
        xs.append(x)
        us.append(u)
        logps.append(logp)
        values.append(v)
        rewards.append(r * mask)
        terms.append(term.float())
        masks.append(mask)
        episodes += eps
    with torch.no_grad():
        next_v = model.value(runner.x)
    x = {k: torch.stack([s[k] for s in xs]) for k in xs[0]}
    return x, torch.stack(us), torch.stack(logps), torch.stack(values), torch.stack(rewards), \
        torch.stack(terms), torch.stack(masks), next_v, episodes


@torch.no_grad()
def evaluate(model, drones, seeds, env_kwargs, steps, device, estimator=None):
    """Deterministic episodes; per world: success (no collision), slot RMSE and slot-recovery times (s)."""
    env = make_env(len(seeds), drones, device, env_kwargs)
    obs = env.reset(np.asarray(seeds))
    dt = env_dt(env)
    w = len(seeds)
    collided = torch.zeros(w, dtype=torch.bool, device=device)
    active = torch.ones(w, dtype=torch.bool, device=device)
    passed_at = torch.full((w,), math.nan, device=device)
    was_near = torch.zeros(w, dtype=torch.bool, device=device)
    recoveries = [[] for _ in range(w)]
    sq_err, err_n = torch.zeros(w, device=device), torch.zeros(w, device=device)
    max_range = float(getattr(env, "ray_max_range_m", 10.0))
    for t in range(steps):
        u, _, _ = model.act(observe(obs, wind_estimate(estimator, obs)), deterministic=True)
        obs, collisions, done = env.step(to_ctbr(u))
        done = done.bool() if done.dim() == 1 else done.bool().all(-1)
        collided |= collisions.bool().any(-1) & active
        near = (obs["rays"].flatten(2).amin(-1) * max_range < NEAR_OBSTACLE_M).any(-1)
        err = slot_error(obs)
        if err is not None:
            rmse = err.pow(2).mean(-1).sqrt()
            sq_err += rmse.pow(2) * active
            err_n += active.float()
            passed_at = torch.where(was_near & ~near & active, torch.full_like(passed_at, t * dt), passed_at)
            back = ~torch.isnan(passed_at) & (rmse < 0.35) & ~near
            for i in back.nonzero().flatten().tolist():
                recoveries[i].append(t * dt - passed_at[i].item())
            passed_at = torch.where(back, torch.full_like(passed_at, math.nan), passed_at)
        was_near = near
        active &= ~done
        if not active.any():
            break
    end = (t + 1) * dt
    for i in (~torch.isnan(passed_at)).nonzero().flatten().tolist():
        if end - passed_at[i].item() >= 3.5:
            recoveries[i].append(math.inf)
    return {"success": (~collided).tolist(),
            "slot_rmse": (sq_err / err_n.clamp_min(1)).sqrt().tolist() if err_n.any() else [None] * w,
            "recovery_s": recoveries, "steps": t + 1}


# ---- Ctrl+C ----

class TrainingStopped(KeyboardInterrupt):
    """Raised once latest.pt is saved after a requested stop."""


class StopRequest:
    """First Ctrl+C (Ctrl+Break on Windows): stop after the current update and save; second: stop now."""

    def __init__(self):
        self.requested, self._previous = False, {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGBREAK"):
                number = getattr(signal, name, None)
                if number is not None:
                    try:
                        self._previous[number] = signal.signal(number, self._handle)
                    except (ValueError, OSError):
                        pass
        return self

    def _handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print("\nStopping after this update, then saving latest.pt. Ctrl+C again stops at once.", flush=True)

    def __exit__(self, *exc):
        for number, handler in self._previous.items():
            try:
                signal.signal(number, handler)
            except (ValueError, OSError):
                pass
        return False


# ---- checkpoints ----

def _device_rng(device):
    kind = str(device).split(":")[0]
    if kind == "cuda":
        return torch.cuda.get_rng_state()
    if kind == "mps":
        return torch.mps.get_rng_state()
    return None


def _set_device_rng(device, state):
    kind = str(device).split(":")[0]
    if state is None:
        return
    if kind == "cuda":
        torch.cuda.set_rng_state(state.cpu())
    elif kind == "mps":
        torch.mps.set_rng_state(state.cpu())


def warm_start(model, path, estimator=None):
    """Copy every tensor of a BPTT (or PPO) checkpoint whose name and shape match; returns the count."""
    data = load_torch(path)
    state = data.get("model", data)
    own = model.state_dict()
    copied = 0
    for name, tensor in state.items():
        for target in (name, f"actor_enc.ego.{name}", f"critic_enc.ego.{name}"):
            if target in own and own[target].shape == tensor.shape:
                own[target] = tensor
                copied += 1
    model.load_state_dict(own)
    if estimator is not None and isinstance(data.get("wind_estimator"), dict):
        estimator.load_state_dict(data["wind_estimator"])
    return copied


def load_policy(path, device="cpu"):
    data = load_torch(path, map_location=device)
    model = SwarmNet(**data["spec"]).to(device)
    model.load_state_dict(data["model"])
    model.eval()
    estimator = make_wind_estimator(device)
    if estimator is not None and data.get("wind_estimator") is not None:
        estimator.load_state_dict(data["wind_estimator"])
    return model, estimator, data


def _trim_log(path, updates):
    rows = read_jsonl(path)
    kept = [r for r in rows if r.get("update", 0) <= updates]
    if len(kept) != len(rows):
        write_text_atomic(path, "".join(dumps(r) + "\n" for r in kept))


def score_of(result):
    s = float(np.mean(result["success"]))
    rmse = [v for v in result["slot_rmse"] if v is not None]
    return s - 0.05 * (float(np.mean(rmse)) if rmse else 0.0)


def train(out, cfg=None, env_kwargs=None, seed=0, device="cpu", init_from=None, fresh=False,
          promote=None, log_every=1):
    """Train into `out` and return a summary. promote(summary_row) -> True stops early (curriculum promotion)."""
    cfg = cfg or PPOConfig()
    env_kwargs = env_kwargs or {}
    out = Path(out)
    device = resolve(device) if isinstance(device, str) else device
    resume = out / "latest.pt"
    data = None
    if resume.exists() and not fresh:
        data = load_torch(resume, map_location=device)
        cfg = PPOConfig(**data["config"])
        print(f"Resuming {resume} at update {data['progress']['updates']}", flush=True)
    progress = (data or {}).get("progress", {"updates": 0, "env_steps": 0, "best_score": None, "episodes": 0})
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    if data:
        rng.bit_generator.state = json.loads(progress["numpy_rng"])
        torch.set_rng_state(progress["torch_rng"].cpu())
        gen.set_state(progress["shuffle_rng"].cpu())
        if progress.get("device") == str(device):
            _set_device_rng(device, progress.get("device_rng"))
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg.worlds, cfg.drones, device, env_kwargs)
    estimator = make_wind_estimator(device)
    if data and hasattr(env, "load_state_dict") and data.get("env_state") is not None:
        env.load_state_dict(data["env_state"])
    runner = Runner(env, estimator, rng, cfg.worlds)
    x0 = runner.x
    spec = {"ego_dim": x0["ego"].shape[-1], "patch_size": x0["patch"].shape[-1], "n_rays": x0["rays"].shape[-1],
            "width": cfg.width, "central_critic": cfg.central_critic}
    model = SwarmNet(**(data["spec"] if data else spec)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    if data:
        model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        if estimator is not None and data.get("wind_estimator") is not None:
            estimator.load_state_dict(data["wind_estimator"])
        for name in ("training.jsonl", "evaluations.jsonl"):
            _trim_log(out / name, progress["updates"])
    elif init_from:
        print(f"Warm start from {init_from}: {warm_start(model, init_from, estimator)} tensors copied", flush=True)
    write_json_atomic(out / "config.json", {"ppo": asdict(cfg), "env": env_kwargs, "seed": seed,
                                            "init_from": str(init_from) if init_from else None})
    best = progress.get("best_score")
    best = -math.inf if best is None else best
    recent = []

    def checkpoint():
        prog = {**progress, "best_score": best if math.isfinite(best) else None,
                "numpy_rng": json.dumps(rng.bit_generator.state), "torch_rng": torch.get_rng_state(),
                "shuffle_rng": gen.get_state(), "device": str(device), "device_rng": _device_rng(device)}
        return {"format": CHECKPOINT_FORMAT, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "spec": model.spec, "config": asdict(cfg), "env": env_kwargs, "progress": prog,
                "wind_estimator": estimator.state_dict() if estimator is not None else None,
                "env_state": env.state_dict() if hasattr(env, "state_dict") else None}

    started = time.monotonic()
    row = {}
    with StopRequest() as stop:
        while progress["updates"] < cfg.updates:
            x, u, logp, v, r, term, mask, next_v, episodes = collect(model, runner, cfg.horizon)
            adv, ret = gae(r, v, next_v, 1.0 - term, cfg.gamma, cfg.lam)
            t, w = u.shape[:2]
            flat = lambda z: z.reshape(t * w, *z.shape[2:])
            batch = {"x": {k: flat(z) for k, z in x.items()}, "u": flat(u), "logp": flat(logp),
                     "adv": flat(adv), "ret": flat(ret), "mask": flat(mask)}
            stats = ppo_update(model, optimizer, batch, cfg, gen)
            progress["updates"] += 1
            progress["env_steps"] += t * w
            progress["episodes"] += len(episodes)
            recent = (recent + episodes)[-200:]
            row = {"update": progress["updates"], "env_steps": progress["env_steps"],
                   "reward": (r.sum() / mask.sum().clamp_min(1)).item(),
                   "train_success": float(np.mean(recent)) if recent else None,
                   "seconds": round(time.monotonic() - started, 1), **stats}
            if progress["updates"] % cfg.eval_every == 0 or progress["updates"] == cfg.updates:
                model.eval()
                val = list(range(seedlib.VALIDATION.start, seedlib.VALIDATION.start + cfg.eval_seeds))
                result = evaluate(model, cfg.drones, val, env_kwargs, cfg.eval_steps, device, estimator)
                model.train()
                score = score_of(result)
                row.update({"val_success": float(np.mean(result["success"])), "val_score": score})
                append_jsonl(out / "evaluations.jsonl", {"update": progress["updates"], "score": score,
                                                         "success": row["val_success"]})
                if score > best:
                    best = score
                    save_torch_atomic(checkpoint(), out / "best.pt")
                    write_json_atomic(out / "best.json", {"update": progress["updates"], "score": score})
            append_jsonl(out / "training.jsonl", row)
            save_torch_atomic(checkpoint(), resume)
            if progress["updates"] % log_every == 0:
                print(dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if promote is not None and promote(row):
                row["promoted"] = True
                break
            if stop.requested:
                raise TrainingStopped
    return {"out": str(out), "updates": progress["updates"], "best_score": best if math.isfinite(best) else None,
            "promoted": bool(row.get("promoted")), "last": row}


def main(argv=None):
    p = argparse.ArgumentParser(description="Swarm-V2 Beta-PPO (Stage B)")
    p.add_argument("--out", default="models/v2/ppo")
    p.add_argument("--stage", type=int, default=1, help="curriculum stage whose environment to use")
    p.add_argument("--init-from", help="BPTT or PPO checkpoint to warm start from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--fresh", action="store_true", help="ignore an existing latest.pt")
    p.add_argument("--smoke", action="store_true")
    for name, value in asdict(PPOConfig()).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value) if not isinstance(value, bool) else int,
                       default=None)
    a = p.parse_args(argv)
    from .curriculum import STAGES
    over = {k: (bool(v) if isinstance(getattr(PPOConfig, k), bool) else v)
            for k, v in vars(a).items() if k in PPOConfig.__dataclass_fields__ and v is not None}
    cfg = PPOConfig(**{**(SMOKE if a.smoke else {}), **over})
    try:
        summary = train(a.out, cfg, STAGES[a.stage].env, a.seed, a.device, a.init_from, a.fresh)
    except KeyboardInterrupt:
        print("Stopped; run the same command to resume from latest.pt.", flush=True)
        return 130
    print(dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
