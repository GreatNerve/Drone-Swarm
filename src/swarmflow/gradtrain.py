"""Short-horizon actor-critic (SHAC) on GpuSwarm: reward gradients flow through the flight model into the policy.

The policy learns from its own practice flights without a teacher. Crashes are penalised by how deep and how long the
surfaces overlap, a smooth version of SwarmEnv's crash penalty, so the move that caused one gets the blame directly.
"""
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import Config
from .curriculum import PIPELINE_VERSION, SHOWCASE_SCENARIOS
from .evaluate import aggregate, checkpoint_score, selection_score
from .files import append_jsonl, load_torch, read_json, save_torch_atomic, write_json_atomic
from .gpusim import GpuSwarm
from .parallel import Pool, episode, model_spec, resolve_workers, set_controller
from .policy import CHECKPOINT_FORMAT, ActorCritic
from .train import SELECTION_SEED_START, TRAINING_SEEDS, StopRequest, TrainingStopped

CRASH_GAP_M = 0.15  # practice keeps this much spare room; only less costs extra
CRASH_SOFTNESS_M = 0.04
CRASH_WEIGHT = 150.0  # per second and metre of missing room
LOST_ERROR_M = 8.0
SETTINGS = ("scenarios", "total_steps", "envs", "horizon", "seed", "lr", "final_lr", "gamma", "lam", "noise", "width",
            "sensing", "crash_weight", "crash_room", "training_seeds", "eval_every", "eval_seeds")


def crash_cost(gaps, weight=CRASH_WEIGHT, room=CRASH_GAP_M):
    return weight * CRASH_SOFTNESS_M * F.softplus((room - gaps) / CRASH_SOFTNESS_M).sum(-1)


def validate(model, config, scenarios, seeds, pool):
    """Fly the real SwarmEnv with clean sensing on the selection seeds."""
    pool.broadcast(set_controller, ("model", model_spec(model)))
    jobs = [(config, scenario, SELECTION_SEED_START + s) for scenario in scenarios for s in range(seeds)]
    summary = aggregate([row for row, _ in pool.map(episode, jobs)])
    rows = list(summary.values())
    return {"score": checkpoint_score(summary), "plain_score": selection_score(summary),
            "success_rate": sum(r["success_rate"] for r in rows) / len(rows),
            "mean_slot_rmse_m": sum(r["mean_slot_rmse_m"] for r in rows) / len(rows),
            "events": sum(r["events"] for r in rows), "recovered_events": sum(r["recovered_events"] for r in rows),
            "summary": summary}


def grad_train(scenarios=SHOWCASE_SCENARIOS, output="models/practice-seed0", total_steps=20_000_000, envs=128, horizon=40,
               seed=0, device="cuda", lr=1e-3, final_lr=5e-5, gamma=0.99, lam=0.95, noise=0.05, width=128, sensing=1.5,
               crash_weight=CRASH_WEIGHT, crash_room=CRASH_GAP_M, training_seeds=1000, eval_every=1_000_000,
               eval_seeds=20, workers=None, resume=None, config=None, stop_at=None):
    """Train until total_steps and return best.pt. Run it again with the same output to continue after a stop.

    resume starts a new run from another checkpoint's weights.
    """
    target, config = Path(output), config or Config()
    if (target / "finished.json").exists():
        print(f"{target} already finished; skipping.", flush=True)
        return target / "best.pt"
    saved = load_torch(target / "latest.pt") if (target / "latest.pt").exists() else None
    if saved and not saved.get("progress", {}).get("critic_optimizer"):
        raise ValueError(f"{target} holds a different kind of training run; choose another output folder")
    if saved:
        config = Config(**saved["config"])
        settings = saved["training"]
        (scenarios, total_steps, envs, horizon, seed, lr, final_lr, gamma, lam, noise, width, sensing, crash_weight,
         crash_room, training_seeds, eval_every, eval_seeds) = (settings[k] for k in SETTINGS)
    else:
        values = locals()
        settings = {**{k: values[k] for k in SETTINGS}, "scenarios": list(scenarios), "algorithm": "shac",
                    "resume": str(resume) if resume else None, "pipeline_version": PIPELINE_VERSION,
                    "residual": True, "target_environment_steps": total_steps}
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / "config.json", {**settings, "config": config.to_dict()})
    torch.manual_seed(seed)
    model, slow = (ActorCritic(separate_critic=True, width=width, gap_features=True, threat_features=True, residual=True)
                   for _ in range(2))
    torch.nn.init.zeros_(model.actor.weight)  # the first flight steers to its slot and knows no dodging
    if saved or resume:
        model.load_state_dict(saved["model"] if saved else load_torch(resume)["model"])
    slow.load_state_dict(saved["progress"]["slow"] if saved else model.state_dict())
    model.to(device)
    slow.to(device).requires_grad_(False)
    actor, critic = model.actor_parameters(), model.critic_parameters()
    actor_opt = torch.optim.Adam(actor, lr=lr, betas=(0.7, 0.95))
    critic_opt = torch.optim.Adam(critic, lr=lr)
    progress = {"steps": 0, "updates": 0, "best": -1e9, "next_eval": 0, "seconds": 0.0}
    if saved:
        actor_opt.load_state_dict(saved["progress"]["actor_optimizer"])
        critic_opt.load_state_dict(saved["progress"]["critic_optimizer"])
        progress = {k: saved["progress"][k] for k in progress}
        print(f"Continuing {target} at {progress['steps']:,} steps", flush=True)
    sim = GpuSwarm(config, scenarios, envs, range(TRAINING_SEEDS[0], TRAINING_SEEDS[0] + training_seeds), device=device,
                   sensing=sensing, seed=seed + progress["updates"])
    n, length, n_steps = config.drones, int(round(config.duration / config.dt)), envs * horizon
    # First flights are cut at different moments, so every later batch covers all flight phases.
    cut = torch.arange(envs, device=device) % max(1, length // horizon)
    session, already = time.monotonic(), progress["seconds"]

    def data(extra=None):
        return {"format": CHECKPOINT_FORMAT, "model": model.state_dict(), "config": config.to_dict(),
                "environment_steps": progress["steps"], "training": settings, "central_critic": False,
                "separate_critic": True, "network": model.network_spec(), **(extra or {})}

    def save():
        progress["seconds"] = already + time.monotonic() - session
        save_torch_atomic(data({"progress": {**progress, "slow": slow.state_dict(),
                                             "actor_optimizer": actor_opt.state_dict(),
                                             "critic_optimizer": critic_opt.state_dict()}}), target / "latest.pt")

    with Pool(resolve_workers(workers)) as pool, StopRequest(stop_at) as stop:
        while True:
            done = min(1.0, progress["steps"] / total_steps)
            if progress["steps"] >= progress["next_eval"] or done >= 1.0:
                row = validate(model, config, scenarios, eval_seeds, pool)
                row.update(type="evaluation", reason="start" if progress["steps"] == 0 else "practice", bc_coef=0.0,
                           environment_steps=progress["steps"], scenarios=list(scenarios),
                           seeds=[SELECTION_SEED_START, SELECTION_SEED_START + eval_seeds - 1])
                row["best"] = row["score"] > progress["best"]
                append_jsonl(target / "evaluations.jsonl", row)
                print(f"[eval] steps {progress['steps']:,}  score {row['plain_score']:.3f}  success "
                      f"{row['success_rate']:.1%}  slot RMSE {row['mean_slot_rmse_m']:.3f} m  recovered "
                      f"{row['recovered_events']}/{row['events']}", flush=True)
                progress["next_eval"] = progress["steps"] + eval_every
                if row["best"]:
                    progress["best"] = row["score"]
                    save_torch_atomic(data(), target / "best.pt")
                    write_json_atomic(target / "best.json", {**row, "checkpoint": "best.pt"})
                save()
            if done >= 1.0:
                write_json_atomic(target / "finished.json", {
                    "environment_steps": progress["steps"], "target_environment_steps": total_steps,
                    "best_score": progress["best"], "updates_this_run": progress["updates"],
                    "best_environment_steps": read_json(target / "best.json")["environment_steps"],
                    "training_seconds_total": round(progress["seconds"], 1)})
                return target / "best.pt"
            if stop.requested:
                save()
                print(f"Stopped and saved at {progress['steps']:,} steps; run the same command to continue.", flush=True)
                raise TrainingStopped
            rate = final_lr + (lr - final_lr) * (1 - done)
            for group in (*actor_opt.param_groups, *critic_opt.param_groups):
                group["lr"] = rate

            # Actor: fly `horizon` steps and follow the gradient of the discounted reward through the flight model.
            observations, rewards, crashes, errors = [], [], 0, 0.0
            total, scale = 0.0, 1.0
            observation = sim.observe()
            for _ in range(horizon):
                observations.append({k: v.detach() for k, v in observation.items()})
                raw = model.act_from_hidden(model.encode(observation), observation["self"])
                action = (raw + noise * torch.randn_like(raw)).tanh()
                out = sim.step(action)
                reward = out["reward"] - config.dt * crash_cost(out["gaps"], crash_weight, crash_room) * out["on"]
                total = total + scale * reward.sum() / (envs * n)
                scale *= gamma
                rewards.append(reward.detach().flatten())
                with torch.no_grad():
                    crashes = crashes + (out["gaps"].amin(-1) <= 0).float().mean().item()
                    errors += out["errors"].mean().item()
                observation = sim.observe()
            last = {k: v.detach() for k, v in observation.items()}
            loss = -(total + scale * slow.value(observation).sum() / (envs * n))
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor, 1.0)
            if torch.isfinite(norm):
                actor_opt.step()

            # Critic: TD(lambda) targets of the same practice, with a slowly moving copy for the bootstrap.
            with torch.no_grad():
                stacked = {k: torch.stack([o[k] for o in (*observations, last)]) for k in last}
                values = torch.stack([slow.value({k: v[i] for k, v in stacked.items()}) for i in range(horizon + 1)])
                targets, running = [], values[-1]
                for i in reversed(range(horizon)):
                    running = rewards[i] + gamma * ((1 - lam) * values[i + 1] + lam * running)
                    targets.append(running)
                targets = torch.stack(targets[::-1]).flatten()
                flat = {k: v[:-1].flatten(0, 1) for k, v in stacked.items()}
            fit = 0.0
            for rows in torch.randperm(len(targets), device=device).split(8192):
                value_loss = F.mse_loss(model.value({k: v[rows] for k, v in flat.items()}), targets[rows])
                critic_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic, 1.0)
                critic_opt.step()
                fit += value_loss.item() * len(rows) / len(targets)
            with torch.no_grad():
                for old, new in zip(slow.parameters(), model.parameters()):
                    old.lerp_(new, 0.2)

            sim.detach()
            lost = out["errors"].detach().amax(-1) > LOST_ERROR_M
            ended = sim.step_count >= length
            cut = cut - 1
            sim.reset(ended | lost | (cut == 0))
            progress["updates"] += 1
            progress["steps"] += n_steps
            if progress["updates"] % 10 == 0:
                seconds = already + time.monotonic() - session
                row = {"type": "practice", "phase": "practice", "update": progress["updates"],
                       "minutes": round(seconds / 60, 2), "environment_steps": progress["steps"], "reward_per_s": torch.stack(rewards).mean().item() / config.dt, "touch_share": crashes / horizon,
                       "error_m": errors / horizon, "critic_loss": fit, "critic_var": targets.var().item(),
                       "grad_norm": float(norm), "lr": rate}
                append_jsonl(target / "training.jsonl", row)
                print(f"steps {progress['steps']:,}  {seconds / 60:.1f} min  reward/s {row['reward_per_s']:.3f}  touching "
                      f"{row['touch_share']:.3%}  error {row['error_m']:.3f} m", flush=True)
