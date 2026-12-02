"""Resumable parameter-sharing Beta-PPO for eight drones on mixed 6-DoF missions."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..device import DEVICES
from ..io.files import load_torch, write_json_atomic
from ..policy.ego_policy import EgoPolicy
from ..policy.inference import ObservationEncoder, load_wind
from ..policy.swarm_net import SwarmPolicy
from ..seeds import TRAIN
from ..sim.mission import DRONES, POLICY_INPUTS, MissionEnv
from .common import checkpoint_save, checkpoint_start, ppo_update, seed_update, setup
from .curriculum import MISSION_CASES, STAGES

DEFAULT_OUTPUT = "models/v2/seed-0/swarm.pt"


def new_episode(seed, stage, episode, worlds):
    pool = MISSION_CASES[stage]
    stage_number = int(stage.replace(".", ""))
    draws = np.random.default_rng(np.random.SeedSequence((seed, stage_number, episode)))
    case = pool[episode % len(pool)]
    world_seed = int(draws.integers(TRAIN.start, TRAIN.stop))
    cycle = episode // len(pool)
    return MissionEnv(case, world_seed, worlds, STAGES[stage].wind_max_mps, encounter_start=cycle % 2 == 0)


@torch.no_grad()
def collect_mission(env, observe, policy, horizon):
    inputs, units, log_probs, rewards, terminals, values, valid = [], [], [], [], [], [], []
    device = observe.device
    for _ in range(horizon):
        active = env.active.copy()
        tensors = observe(env.observations(), env)
        distribution, value = policy(**tensors)
        sampling = distribution
        if device.type == "mps":
            sampling = torch.distributions.Beta(distribution.concentration1.cpu(), distribution.concentration0.cpu())
        unit = sampling.sample().to(device).clamp(1e-6, 1.0 - 1e-6)
        reward, terminal, _ = env.step_actions(EgoPolicy.to_ctbr(unit).cpu().numpy())
        inputs.append(tensors)
        units.append(unit)
        log_probs.append(distribution.log_prob(unit).sum(-1))
        rewards.append(torch.from_numpy(reward).to(device))
        terminals.append(torch.as_tensor(terminal | ~active, device=device)[:, None])
        valid.append(torch.from_numpy(active).to(device))
        values.append(value)
        if env.finished:
            break
    if env.finished:
        bootstrap = torch.zeros_like(values[-1])
    else:
        _, bootstrap = policy(**observe(env.observations(), env, remember=False))
    return (inputs, units, log_probs, rewards, terminals, values, bootstrap), valid


def run(stages=tuple(STAGES), updates_per_stage=240, worlds=8, rollout=96, seed=0, output=DEFAULT_OUTPUT,
        resume=None, ego_checkpoint=None, device="cpu", threads=2, minibatch=64):
    target_device = setup(seed, device, threads, worlds=worlds, rollout=rollout, minibatch=minibatch,
                          updates_per_stage=updates_per_stage)
    stages = tuple(stages)
    if not stages or any(stage not in STAGES for stage in stages) or list(stages) != sorted(set(stages)):
        raise ValueError("choose one or more unique curriculum stages in ascending order")
    if ego_checkpoint and resume:
        raise ValueError("choose an ego checkpoint for a fresh run or a swarm checkpoint to resume")
    output = Path(output)
    policy = SwarmPolicy().to(target_device)
    saved = load_torch(resume) if resume else {}
    source = load_torch(ego_checkpoint) if ego_checkpoint else saved
    if ego_checkpoint:
        if source.get("stage") not in ("bptt", "ego_ppo"):
            raise ValueError("warm-start requires an ego PPO or BPTT checkpoint")
        policy.warm_start(source["model"])
    estimator = load_wind(source, target_device)
    optimizer = torch.optim.AdamW([
        {"params": policy.ego.parameters(), "lr": 5e-5 if estimator is not None or ego_checkpoint else 2.5e-4},
        {"params": [param for name, param in policy.named_parameters() if not name.startswith("ego.")]}
    ], lr=2.5e-4)
    settings = {"stages": list(stages), "worlds": worlds, "rollout": rollout, "seed": seed, "minibatch": minibatch}
    total_updates = checkpoint_start(output, resume, "swarm_ppo", settings, policy, optimizer, estimator)
    start_stage = saved.get("stage_index", 0)
    episode = saved.get("episode", 0)
    counts = Counter(saved.get("case_steps", {}))
    previous_updates = saved.get("stage_updates", 0)
    if previous_updates > updates_per_stage:
        raise ValueError("updates-per-stage is below the active stage's saved update count")
    for stage_index in range(start_stage, len(stages)):
        stage = stages[stage_index]
        start_update = previous_updates if stage_index == start_stage else 0
        if stage_index != start_stage:
            episode = 0
        env = None
        encoder = ObservationEncoder(target_device, POLICY_INPUTS, estimator)
        if stage_index == start_stage and saved.get("mission") is not None and start_update < updates_per_stage:
            env = new_episode(seed, stage, episode, worlds)
            env.restore(saved["mission"])
            if saved.get("history") is not None:
                encoder.history = saved["history"].to(target_device)
        for update in range(start_update, updates_per_stage):
            seed_update(seed, 100 + int(stage.replace(".", "")), update)
            if env is None:
                env = new_episode(seed, stage, episode, worlds)
                encoder.history = None
            batch, valid = collect_mission(env, encoder, policy, rollout)
            loss = ppo_update(policy, optimizer, policy, *batch, entropy_weight=0.002,
                              valid=valid, minibatch=minibatch)
            steps = int(torch.stack(valid).sum().item()) * DRONES
            counts[env.case] += steps
            total_updates += 1
            done = env.finished
            print(f"swarm {stage} {update + 1}/{updates_per_stage} {env.case} seed={env.seed} "
                  f"t={env.time_s:.2f}s agent_steps={steps} loss={loss:.5f}", flush=True)
            if done:
                episode += 1
            history = None if done or encoder.history is None else encoder.history.cpu()
            checkpoint_save(output, "swarm_ppo", settings, total_updates, policy, optimizer, estimator,
                            stage_index=stage_index, stage_updates=update + 1, episode=episode,
                            mission=None if done else env.snapshot(), history=history, case_steps=dict(counts))
            if done:
                env = None
    if output.exists():
        latest = load_torch(output)
        write_json_atomic(output.with_suffix(".json"), {
            "checkpoint": output.name, "updates": latest["updates"], "stages": list(stages),
            "case_agent_steps": latest["case_steps"], "drones": DRONES,
        })
        return output
    return Path(resume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=tuple(STAGES), default=list(STAGES))
    parser.add_argument("--updates-per-stage", type=int, default=240)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--rollout", type=int, default=96)
    parser.add_argument("--minibatch", type=int, default=64, help="world rows per optimizer minibatch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--ego-checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
