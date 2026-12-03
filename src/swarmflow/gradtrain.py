"""Short-horizon actor-critic (SHAC) on GpuSwarm: reward gradients flow through the flight model into the policy.

The policy learns from its own practice flights without a teacher. Crashes are penalised by how deep and how long the
surfaces overlap, a smooth version of SwarmEnv's crash penalty, so the move that caused one gets the blame directly.
The critic, which only exists in practice, sees perfect sensing; the policy flies on what its sensors give it.
"""
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import Config
from .curriculum import PIPELINE_VERSION, SHOWCASE_SCENARIOS
from .evaluate import aggregate, checkpoint_score, selection_score
from .files import append_jsonl, load_torch, read_json, save_torch_atomic, write_json_atomic
from .gpusim import GpuSwarm, practice_shares
from .gputest import gpu_summary
from .parallel import Pool, episode, model_spec, resolve_workers, set_controller
from .policy import CHECKPOINT_FORMAT, ActorCritic
from .train import SELECTION_SEED_START, TRAINING_SEEDS, StopRequest, TrainingStopped

CRASH_GAP_M = 0.15  # practice keeps this much spare room; only less costs extra
CRASH_SOFTNESS_M = 0.04
CRASH_WEIGHT = 150.0  # per second and metre of missing room
LOST_ERROR_M = 8.0
NEAR_MISS_M = 0.05  # practice pieces that come closer than this are flown again and count for the flight type's share
MAX_REPLAYS = 8
HORIZON = 40
EVAL_UPDATES = 200  # the practice command scores the model this often
BREAKDOWN_DROP = 0.1  # a score this far below the best is a breakdown: continue from the best model, carefully
CLOSE = {"care": 0.3, "crash_room": 0.12, "precise": 6.0, "quiet": 0.12}  # practice --close: dodge closer, fly more exactly
HOLD_STEPS = 3  # saved models remember vanished objects this long in flight; practice itself does not
MAX_RETURNS = 3  # in a row without a new best: then practice goes on as it is
SETTINGS = ("scenarios", "total_steps", "envs", "horizon", "seed", "lr", "final_lr", "gamma", "lam", "noise", "width",
            "sensing", "crash_weight", "crash_room", "training_seeds", "eval_every", "eval_seeds", "memory",
            "clean_critic", "average", "replay", "focus", "grad_keep", "blame_limit", "guard", "slot_features", "extra",
            "care", "precise", "quiet")


def crash_cost(gaps, weight=CRASH_WEIGHT, room=CRASH_GAP_M):
    return weight * CRASH_SOFTNESS_M * F.softplus((room - gaps) / CRASH_SOFTNESS_M).sum(-1)


class CrashBank:
    """Moments shortly before a crash or near miss, kept until flown safely or tried MAX_REPLAYS times."""

    def __init__(self, size=256):
        self.size, self.rows, self.tries = size, None, np.full(size, -1)  # -1: free

    def __len__(self):
        return int((self.tries >= 0).sum())

    def add(self, moments):
        count = min(len(moments["world"]), self.size)
        if self.rows is None:
            self.rows = {k: v.new_zeros(self.size, *v.shape[1:]) for k, v in moments.items()}
        slots = np.argsort(-np.where(self.tries < 0, MAX_REPLAYS, self.tries), kind="stable")[:count]
        self.tries[slots] = 0
        for key, value in moments.items():
            self.rows[key][torch.as_tensor(slots, device=value.device)] = value[:count]

    def draw(self, rng, count):
        stored = np.flatnonzero(self.tries >= 0)
        return rng.choice(stored, size=min(count, len(stored)), replace=False)

    def take(self, slots):
        return {k: v[torch.as_tensor(slots, device=v.device)] for k, v in self.rows.items()}

    def report(self, slot, crashed):
        self.tries[slot] += 1
        if not crashed or self.tries[slot] >= MAX_REPLAYS:
            self.tries[slot] = -1


def validate(model, config, scenarios, seeds, pool):
    """Fly the selection seeds with clean sensing: on the GPU if the model is there, else in SwarmEnv."""
    device = next(model.parameters()).device
    if device.type == "cuda":
        summary = gpu_summary(model, config, scenarios, range(SELECTION_SEED_START, SELECTION_SEED_START + seeds), device)
    else:
        pool.broadcast(set_controller, ("model", model_spec(model)))
        jobs = [(config, scenario, SELECTION_SEED_START + s) for scenario in scenarios for s in range(seeds)]
        summary = aggregate([row for row, _ in pool.map(episode, jobs)])
    rows = list(summary.values())
    return {"score": checkpoint_score(summary, NEAR_MISS_M), "plain_score": selection_score(summary),
            "success_rate": sum(r["success_rate"] for r in rows) / len(rows),
            "mean_slot_rmse_m": sum(r["mean_slot_rmse_m"] for r in rows) / len(rows),
            "events": sum(r["events"] for r in rows), "recovered_events": sum(r["recovered_events"] for r in rows),
            "summary": summary}


def grad_train(scenarios=SHOWCASE_SCENARIOS, output="models/practice-seed0", total_steps=20_000_000, envs=128, horizon=40,
               seed=0, device="cuda", lr=1e-3, final_lr=5e-5, gamma=0.99, lam=0.95, noise=0.05, width=128, sensing=1.5,
               crash_weight=CRASH_WEIGHT, crash_room=CRASH_GAP_M, training_seeds=1000, eval_every=1_000_000,
               eval_seeds=20, workers=None, resume=None, config=None, stop_at=None, memory=32, clean_critic=True,
               average=0.98, replay=0.25, focus=0.5, grad_keep=1.0, blame_limit=30.0, guard=True,
               slot_features=True, extra=(), care=1.0, precise=0.0, quiet=0.0):
    """Train until total_steps and return best.pt. Run it again with the same output to continue after a stop.

    resume starts a new run from another checkpoint's weights. average: decay of the averaged copy that is scored next
    to the model (0: off); replay: share of new flights that start shortly before a stored crash; focus: share of
    practice that follows the crash rates of the flight types; grad_keep: share of each step's gradient that reaches
    the step before (1: all); blame_limit: most that one flight's later steps can send back through its state, so a
    few chaotic flights cannot decide an update (0: no limit); slot_features: tell the model how objects will pass
    its slot (not yet proven); extra: flight types for practice only, never scored; guard: after a breakdown, continue from the best model;
    care: share of the reward's safety distances to keep; precise: extra cost per squared metre from the slot, as the
    score counts it; quiet: see Actor.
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
        if not set(SETTINGS) <= set(settings):
            raise ValueError(f"{target} was started by an older version; choose another output folder")
        (scenarios, total_steps, envs, horizon, seed, lr, final_lr, gamma, lam, noise, width, sensing, crash_weight,
         crash_room, training_seeds, eval_every, eval_seeds, memory, clean_critic, average, replay, focus,
         grad_keep, blame_limit, guard, slot_features, extra, care, precise, quiet) = (settings[k] for k in SETTINGS)
    else:
        values = locals()
        settings = {**{k: values[k] for k in SETTINGS}, "scenarios": list(scenarios), "algorithm": "shac",
                    "resume": str(resume) if resume else None, "pipeline_version": PIPELINE_VERSION,
                    "residual": True, "target_environment_steps": total_steps}
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / "config.json", {**settings, "config": config.to_dict()})
    torch.manual_seed(seed)
    model, slow, mean = (ActorCritic(separate_critic=True, width=width, gap_features=True, threat_features=True,
                                     residual=True, memory=memory, slot_features=slot_features, quiet=quiet, hold=HOLD_STEPS) for _ in range(3))
    torch.nn.init.zeros_(model.actor.weight)  # the first flight steers to its slot and knows no dodging
    if saved:
        model.load_state_dict(saved["model"])
    elif resume:  # a checkpoint without memory starts with an empty one
        missing, unexpected = model.load_state_dict(load_torch(resume)["model"], strict=False)
        if unexpected or any(not k.startswith(("recall.", "remember.")) for k in missing):
            raise ValueError(f"{resume} does not match this policy architecture")
    slow.load_state_dict(saved["progress"]["slow"] if saved else model.state_dict())
    mean.load_state_dict(saved["progress"]["mean"] if saved else model.state_dict())
    model.to(device)
    slow.to(device).requires_grad_(False)
    mean.to(device).requires_grad_(False)
    actor, critic = model.actor_parameters(), model.critic_parameters()

    def optimizers():
        return torch.optim.Adam(actor, lr=lr, betas=(0.7, 0.95)), torch.optim.Adam(critic, lr=lr)

    actor_opt, critic_opt = optimizers()
    progress = {"steps": 0, "updates": 0, "best": -1e9, "next_eval": 0, "seconds": 0.0, "step_scale": 1.0,
                "returns": 0}
    if saved:
        actor_opt.load_state_dict(saved["progress"]["actor_optimizer"])
        critic_opt.load_state_dict(saved["progress"]["critic_optimizer"])
        progress = {k: saved["progress"][k] for k in progress}
        print(f"Continuing {target} at {progress['steps']:,} steps", flush=True)
    flown = (*scenarios, *extra)
    sim = GpuSwarm(config, flown, envs, range(TRAINING_SEEDS[0], TRAINING_SEEDS[0] + training_seeds), device=device,
                   sensing=sensing, seed=seed + progress["updates"], care=care)
    n, length, n_steps = config.drones, int(round(config.duration / config.dt)), envs * horizon
    # First flights are cut at different moments, so every later batch covers all flight phases.
    cut = torch.arange(envs, device=device) % max(1, length // horizon)
    rng, bank, replayed = np.random.default_rng([seed, progress["updates"]]), CrashBank(max(256, envs)), np.full(envs, -1)
    crashed_by_type, flown_by_type = np.zeros(len(flown)), np.zeros(len(flown))
    state = torch.zeros(envs * n, memory, device=device) if memory else None
    session, already = time.monotonic(), progress["seconds"]

    def data(extra=None, flyer=model):
        return {"format": CHECKPOINT_FORMAT, "model": flyer.state_dict(), "config": config.to_dict(),
                "environment_steps": progress["steps"], "training": settings, "central_critic": False,
                "separate_critic": True, "network": model.network_spec(), **(extra or {})}

    def save():
        progress["seconds"] = already + time.monotonic() - session
        save_torch_atomic(data({"progress": {**progress, "slow": slow.state_dict(), "mean": mean.state_dict(),
                                             "actor_optimizer": actor_opt.state_dict(),
                                             "critic_optimizer": critic_opt.state_dict()}}), target / "latest.pt")

    with Pool(0 if str(device).startswith("cuda") else resolve_workers(workers)) as pool, StopRequest(stop_at) as stop:
        while True:
            done = min(1.0, progress["steps"] / total_steps)
            if progress["steps"] >= progress["next_eval"] or done >= 1.0:
                row, flyer = validate(model, config, scenarios, eval_seeds, pool), model
                row["averaged"] = False
                if average and progress["updates"]:
                    other = validate(mean, config, scenarios, eval_seeds, pool)
                    scores = {"latest_score": row["plain_score"], "averaged_score": other["plain_score"]}
                    if other["score"] > row["score"]:
                        row, flyer = {**other, "averaged": True}, mean
                    row.update(scores)
                    print(f"[eval] latest {scores['latest_score']:.3f}  averaged {scores['averaged_score']:.3f}", flush=True)
                row.update(type="evaluation", reason="start" if progress["steps"] == 0 else "practice", bc_coef=0.0,
                           environment_steps=progress["steps"], scenarios=list(scenarios),
                           seeds=[SELECTION_SEED_START, SELECTION_SEED_START + eval_seeds - 1])
                row["best"] = row["score"] > progress["best"]
                row["returned_to_best"] = bool(guard and not row["best"] and progress["returns"] < MAX_RETURNS
                                               and row["score"] < progress["best"] - BREAKDOWN_DROP)
                append_jsonl(target / "evaluations.jsonl", row)
                print(f"[eval] steps {progress['steps']:,}  score {row['plain_score']:.3f}  success "
                      f"{row['success_rate']:.1%}  slot RMSE {row['mean_slot_rmse_m']:.3f} m  recovered "
                      f"{row['recovered_events']}/{row['events']}", flush=True)
                progress["next_eval"] = progress["steps"] + eval_every
                if row["best"]:
                    progress["best"], progress["returns"] = row["score"], 0
                    save_torch_atomic(data(flyer=flyer), target / "best.pt")
                    write_json_atomic(target / "best.json", {**row, "checkpoint": "best.pt"})
                elif row["returned_to_best"]:
                    good = load_torch(target / "best.pt")["model"]
                    for net in (model, slow, mean):
                        net.load_state_dict(good)
                    actor_opt, critic_opt = optimizers()
                    progress["step_scale"], progress["returns"] = progress["step_scale"] / 2, progress["returns"] + 1
                    print("[eval] breakdown: back to the best model with half the step size", flush=True)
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
            rate = progress["step_scale"] * (final_lr + (lr - final_lr) * (1 - done))
            for group in (*actor_opt.param_groups, *critic_opt.param_groups):
                group["lr"] = rate

            # Actor: fly `horizon` steps and follow the gradient of the discounted reward through the flight model.
            views, rewards, near, touching, errors = [], [], [], [], []  # views: what the critic sees
            total, scale, mark, before = 0.0, 1.0, sim.mark(), state
            observation = sim.observe()
            for k in range(horizon):
                with torch.no_grad():
                    view = sim.observe(clean=True) if clean_critic else observation
                    views.append({key: v.detach() for key, v in view.items()})
                raw, state = model.act_step(observation, state)
                action = (raw + noise * torch.randn_like(raw)).tanh()
                if k and grad_keep < 1:
                    sim.fade(grad_keep)
                out = sim.step(action)
                if blame_limit:
                    state = sim.limit_blame(blame_limit / (envs * n), state)
                reward = out["reward"] - config.dt * crash_cost(out["gaps"], crash_weight, crash_room) * out["on"]
                if precise:
                    reward = reward - config.dt * precise * out["errors"].clamp(max=1.0) ** 2 * out["on"]
                total = total + scale * reward.sum() / (envs * n)
                scale *= gamma
                rewards.append(reward.detach().flatten())
                with torch.no_grad():
                    gap = out["gaps"].amin(-1)
                    near.append(((gap < NEAR_MISS_M) & (out["on"] > 0)).any(-1))
                    touching.append((gap <= 0).float().mean())
                    errors.append(out["errors"].mean())
                observation = sim.observe()
            view = sim.observe(clean=True) if clean_critic else observation
            last = {k: v.detach() for k, v in view.items()}
            loss = -(total + scale * slow.value(view).sum() / (envs * n))
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor, 1.0)
            if torch.isfinite(norm):
                actor_opt.step()

            # Critic: TD(lambda) targets of the same practice, with a slowly moving copy for the bootstrap.
            with torch.no_grad():
                stacked = {k: torch.stack([o[k] for o in (*views, last)]) for k in last}
                values = torch.cat([slow.value({k: v[i:i + 10].flatten(0, 1) for k, v in stacked.items()})
                                    for i in range(0, horizon + 1, 10)]).unflatten(0, (horizon + 1, -1))
                targets, running = [], values[-1]
                for i in reversed(range(horizon)):
                    running = rewards[i] + gamma * ((1 - lam) * values[i + 1] + lam * running)
                    targets.append(running)
                targets = torch.stack(targets[::-1]).flatten()
                flat = {k: v[:-1].flatten(0, 1) for k, v in stacked.items()}
            fit = 0.0
            for rows in torch.randperm(len(targets), device=device).split(8192):
                value_loss = F.mse_loss(model.value({k: v[rows] for k, v in flat.items()}), targets[rows])
                if not torch.isfinite(value_loss):  # a broken flight teaches nothing
                    continue
                critic_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic, 1.0)
                critic_opt.step()
                fit += value_loss.item() * len(rows) / len(targets)
            with torch.no_grad():
                for old, new in zip(slow.parameters(), model.parameters()):
                    old.lerp_(new, 0.2)
                step = 1 - min(average, (1 + progress["updates"]) / (10 + progress["updates"]))
                for old, new in zip(mean.parameters(), model.parameters()):
                    old.lerp_(new, step)

                # Crashes and near misses: store the moment they started from and practise their flight types more.
                sim.detach()
                near = torch.stack(near)
                hit, stuck, kind = torch.stack((near.any(0), near[0], sim.scenario())).cpu().numpy()
                for env in np.flatnonzero(replayed >= 0):
                    bank.report(replayed[env], bool(hit[env]))
                fresh = replayed < 0
                crashed_by_type *= 0.98
                flown_by_type *= 0.98
                np.add.at(crashed_by_type, kind[fresh], hit[fresh])
                np.add.at(flown_by_type, kind[fresh], 1.0)
                replayed[:] = -1
                new = np.flatnonzero((hit > 0) & (stuck == 0) & fresh)
                if replay and len(new):
                    index = torch.as_tensor(new, device=device)
                    moments = sim.moment(index, mark)
                    if memory:
                        moments["memory"] = before.detach().unflatten(0, (envs, n))[index]
                    bank.add(moments)

                lost = ~(out["errors"].amax(-1) <= LOST_ERROR_M)  # also true for a broken (nan) flight
                cut = cut - 1
                over = (sim.step_count >= length) | lost | (cut == 0)
                sim.shares = practice_shares(crashed_by_type / np.maximum(flown_by_type, 1.0), focus) if focus else None
                sim.reset(over)
                if memory:
                    state = state.detach().unflatten(0, (envs, n)).clone()
                    state[over] = 0.0
                again = np.flatnonzero(over.cpu().numpy())
                again = again[rng.random(len(again)) < replay]
                slots = bank.draw(rng, len(again))
                if len(slots):
                    again = again[:len(slots)]
                    index, moments = torch.as_tensor(again, device=device), bank.take(slots)
                    if memory:
                        state[index] = moments["memory"]
                    sim.restore(index, moments)
                    replayed[again] = slots
                if memory:
                    state = state.flatten(0, 1)
            progress["updates"] += 1
            progress["steps"] += n_steps
            if progress["updates"] % 10 == 0:
                seconds = already + time.monotonic() - session
                row = {"type": "practice", "phase": "practice", "update": progress["updates"],
                       "minutes": round(seconds / 60, 2), "environment_steps": progress["steps"], "reward_per_s": torch.stack(rewards).mean().item() / config.dt, "touch_share": torch.stack(touching).mean().item(),
                       "error_m": torch.stack(errors).mean().item(), "stored_crashes": len(bank),
                       "crash_rates": (crashed_by_type / np.maximum(flown_by_type, 1.0)).round(4).tolist(), "critic_loss": fit, "critic_var": targets.var().item(),
                       "grad_norm": float(norm), "lr": rate}
                append_jsonl(target / "training.jsonl", row)
                print(f"steps {progress['steps']:,}  {seconds / 60:.1f} min  reward/s {row['reward_per_s']:.3f}  touching "
                      f"{row['touch_share']:.3%}  error {row['error_m']:.3f} m", flush=True)
