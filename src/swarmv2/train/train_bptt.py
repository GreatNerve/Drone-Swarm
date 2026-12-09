"""Stage A: differentiable BPTT warm-up through the 6-DoF physics (truncated windows, H ~ U[30, 60]).

The gradient through the state transition decays by gamma_grad per control step; smooth penalties only.
The wind estimator is trained jointly by supervised loss against the true body-frame wind. Checkpoints are saved
every log_every iterations and on Ctrl+C; rerunning resumes weights, optimizer, RNG and worlds exactly.
"""
import argparse
import json
import time
from pathlib import Path
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from swarmv2.device import resolve
from swarmv2.io.files import load_torch, save_torch_atomic
from swarmv2.policy.ego_policy import EgoPolicy, EgoPolicyConfig
from swarmv2.policy.wind_estimator import WindEstimator, WindEstimatorConfig, true_body_wind
from swarmv2.seeds import training_seeds
from swarmv2.train import domain_rand
from swarmv2.train.rollout import FlightSim


@dataclass(frozen=True)
class BPTTConfig:
    worlds: int = 256
    horizon: tuple = (30, 60)
    iterations: int = 3000
    episode_steps: int = 500
    lr: float = 3e-4
    grad_decay: float = 0.94
    grad_clip: float = 1.0
    alpha_switch_prob: float = 0.005
    wind_loss_weight: float = 1.0
    seed: int = 0
    device: str = "cpu"
    checkpoint: str = "runs/v2/phase2/bptt.pt"
    log_every: int = 50


SMOKE = dict(worlds=4, horizon=(3, 4), iterations=2, episode_steps=8, log_every=1,
             checkpoint="runs/v2/phase2/bptt_smoke.pt")


def save_checkpoint(path, policy, estimator, cfg, iteration, extra=None):
    save_torch_atomic({"policy": policy.state_dict(), "policy_cfg": asdict(policy.cfg),
                       "estimator": estimator.state_dict(), "estimator_cfg": asdict(estimator.cfg),
                       "train_cfg": asdict(cfg), "iteration": iteration, **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    data = load_torch(path, map_location=device)
    policy = EgoPolicy(EgoPolicyConfig(**data["policy_cfg"])).to(device)
    policy.load_state_dict(data["policy"])
    estimator = WindEstimator(WindEstimatorConfig(**data["estimator_cfg"])).to(device)
    estimator.load_state_dict(data["estimator"])
    return policy, estimator


def train(cfg=BPTTConfig(), fresh=False):
    device = resolve(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(int(training_seeds(rng, 1)[0]))
    policy, estimator = EgoPolicy().to(device), WindEstimator().to(device)
    opt = torch.optim.Adam(list(policy.parameters()) + list(estimator.parameters()), lr=cfg.lr)
    env = FlightSim(domain_rand.sample(cfg.worlds, gen, device=device), seed=int(training_seeds(rng, 1)[0]),
                    window=estimator.cfg.window)
    start, first, history = time.time(), 0, []
    if Path(cfg.checkpoint).exists() and not fresh:
        data = load_torch(cfg.checkpoint, map_location=device)
        policy.load_state_dict(data["policy"])
        estimator.load_state_dict(data["estimator"])
        if "optimizer" in data:
            opt.load_state_dict(data["optimizer"])
            rng.bit_generator.state = json.loads(data["numpy_rng"])
            torch.set_rng_state(data["torch_rng"].cpu())
        if "env" in data:
            env.load_state_dict(data["env"])
            gen.set_state(data["gen_rng"].cpu())
        first, history = data["iteration"], data.get("history", [])
        print(f"Resuming {cfg.checkpoint} at iteration {first}", flush=True)

    def save(iteration):
        save_checkpoint(cfg.checkpoint, policy, estimator, cfg, iteration,
                        {"history": history, "optimizer": opt.state_dict(),
                         "numpy_rng": json.dumps(rng.bit_generator.state), "torch_rng": torch.get_rng_state(),
                         "env": env.state_dict(), "gen_rng": gen.get_state()})

    completed = first
    try:
        for it in range(first, cfg.iterations):
            horizon = int(rng.integers(cfg.horizon[0], cfg.horizon[1] + 1))
            total_r, total_w, crashed = 0.0, 0.0, torch.zeros(cfg.worlds, dtype=torch.bool, device=device)
            for _ in range(horizon):
                obs, wind_est = env.observe(estimator)
                ctbr, x = policy.mean_action(obs)
                r, _, info = env.step(ctbr, x, cfg.grad_decay)
                live = (~crashed).to(r.dtype)  # after a crash the world has no ground contact: drop its terms
                total_r = total_r + (r.squeeze(-1) * live).mean()
                sq = (wind_est - true_body_wind(env.state.q.detach(), info["wind"]).detach()).pow(2).mean((-2, -1))
                total_w = total_w + (sq * live).sum() / live.sum().clamp_min(1.0)
                crashed |= info["crashed"]
                with torch.no_grad():
                    flip = env._rand(cfg.worlds, 1) < cfg.alpha_switch_prob
                    env.alpha = torch.where(flip, env._rand(cfg.worlds, 1), env.alpha)
            loss = -total_r / horizon + cfg.wind_loss_weight * total_w / horizon
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
            torch.nn.utils.clip_grad_norm_(estimator.parameters(), cfg.grad_clip)
            opt.step()
            env.detach()
            done = crashed | (env.t >= cfg.episode_steps)
            if done.any():
                env.params = env.params.where(done, domain_rand.sample(cfg.worlds, gen, device=device))
                env.reset(done)
            if it % cfg.log_every == 0 or it == cfg.iterations - 1:
                row = {"iter": it, "reward": float(total_r.detach()) / horizon, "wind_mse": float(total_w.detach()) / horizon,
                       "grad_norm": float(grad_norm), "crash_frac": float(crashed.float().mean()),
                       "elapsed_s": round(time.time() - start, 1)}
                history.append(row)
                print(row, flush=True)
                save(it + 1)
            completed = it + 1
    except KeyboardInterrupt:
        save(completed)
        raise
    save(max(first, cfg.iterations))
    return policy, estimator, history


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarmv2 train-bptt", description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--iterations", type=int)
    p.add_argument("--worlds", type=int)
    p.add_argument("--device")
    p.add_argument("--seed", type=int)
    p.add_argument("--checkpoint")
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    a = p.parse_args(argv)
    cfg = replace(BPTTConfig(), **SMOKE) if a.smoke else BPTTConfig()
    over = {k: v for k, v in vars(a).items() if k not in ("smoke", "fresh") and v is not None}
    cfg = replace(cfg, **over)
    try:
        train(cfg, a.fresh)
    except KeyboardInterrupt:
        print("Stopped; run the same command to resume.", flush=True)
        return 130
    print(f"checkpoint: {cfg.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
