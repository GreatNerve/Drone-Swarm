"""Checkpoint and PPO mechanics shared by the Swarm-V2 trainers."""
import math
from pathlib import Path

import numpy as np
import torch

from ..device import resolve
from ..io.files import load_torch, save_torch_atomic
from ..policy.ego_policy import EgoPolicy
from ..policy.wind_estimator import push_history
from ..seeds import TRAIN, check


def setup(seed, device, threads, **budgets):
    check(seed, "train")
    for name, value in budgets.items():
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    target = resolve(device)
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    print(f"training device={target} seed={seed}", flush=True)
    return target


def seed_update(seed, phase, update):
    """Use the same training world and policy samples when an update is retried."""
    environment_seed, policy_seed = np.random.SeedSequence((seed, phase, update)).generate_state(2)
    torch.manual_seed(int(policy_seed))
    return int(environment_seed % len(TRAIN))


def checkpoint_start(output, resume, stage, settings, policy, optimizer, wind=None):
    output = Path(output)
    if resume is None:
        if output.exists():
            raise ValueError(f"{output} already exists; resume it or choose a different --output")
        return 0
    saved = load_torch(resume)
    if saved.get("stage") != stage or saved.get("settings") != settings or "optimizer" not in saved:
        raise ValueError("resume requires a training checkpoint from the same trainer with matching settings")
    if output.exists() and output.resolve() != Path(resume).resolve():
        raise ValueError(f"{output} already exists; resume it or choose a different --output")
    policy.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    if wind is not None:
        wind.load_state_dict(saved["wind"])
    return saved["updates"]


def checkpoint_save(output, stage, settings, updates, policy, optimizer, wind=None, **extra):
    state = {"stage": stage, "settings": settings, "updates": updates, "model": policy.state_dict(),
             "optimizer": optimizer.state_dict(), **extra}
    if wind is not None:
        state["wind"] = wind.state_dict()
    save_torch_atomic(state, output)


def optimize(loss, optimizer, parameters):
    if not math.isfinite(loss.item()):
        raise ValueError("training loss is non-finite; the last completed update is still saved")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def collect_rollout(env, observe, forward, rollout):
    observations, actions, log_probs, rewards, terminals, values = [], [], [], [], [], []
    observation = env.reset()
    for _ in range(rollout):
        tensors = observe(observation, env)
        distribution, value = forward(**tensors)
        unit_action = distribution.sample().clamp(1e-6, 1.0 - 1e-6)
        action = EgoPolicy.to_ctbr(unit_action)
        observation, reward, done, info = env.step_actions(action.cpu().numpy())
        observations.append(tensors)
        actions.append(unit_action)
        log_probs.append(distribution.log_prob(unit_action).sum(-1))
        rewards.append(torch.as_tensor(reward, device=value.device))
        failed = np.broadcast_to(info["failure"].any(axis=-1, keepdims=True), reward.shape).copy()
        terminals.append(torch.as_tensor(failed, device=value.device))
        values.append(value)
        if done.any():
            break
    _, bootstrap = forward(**observe(observation, env))
    return observations, actions, log_probs, rewards, terminals, values, bootstrap


def observer(device, keys, estimator=None):
    history = None

    def observe(observation, env):
        nonlocal history
        tensors = {key: torch.as_tensor(observation[key], dtype=torch.float32, device=device) for key in keys}
        ego = tensors["ego"]
        if estimator is None:
            estimate = torch.zeros_like(ego[..., 15:18])
        else:
            action = torch.as_tensor(env.previous_action, dtype=ego.dtype, device=device)
            if history is None:
                history = ego.new_zeros((*ego.shape[:-1], 16, 13))
            history = push_history(history, ego, action)
            estimate = estimator(history)
        tensors["ego"] = torch.cat((ego[..., :15], estimate, ego[..., 18:]), dim=-1)
        return tensors

    return observe


def ppo_update(evaluate, optimizer, policy, observations, actions, log_probs, rewards, terminals, values,
               bootstrap, entropy_weight):
    """Fit one clipped-PPO batch, bootstrapping at the rollout boundary."""
    values = torch.stack(values)
    rewards = torch.stack(rewards)
    terminals = torch.stack(terminals)
    advantages = torch.zeros_like(rewards)
    last = torch.zeros_like(bootstrap)
    for index in reversed(range(len(rewards))):
        mask = ~terminals[index]
        last = rewards[index] + 0.99 * bootstrap * mask - values[index] + 0.99 * 0.95 * mask * last
        advantages[index] = last
        bootstrap = values[index]
    returns = (advantages + values).reshape(-1)
    advantages = advantages.reshape(-1)
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    inputs = {key: torch.cat([obs[key] for obs in observations]) for key in observations[0]}
    actions = torch.cat(actions).clamp(1e-6, 1.0 - 1e-6)
    old_log_prob = torch.cat(log_probs).reshape(-1)
    for epoch in range(4):
        distribution, value = evaluate(**inputs)
        log_ratio = distribution.log_prob(actions).sum(-1).reshape(-1) - old_log_prob
        ratio = log_ratio.exp()
        if epoch and (ratio - 1 - log_ratio).mean().item() > 0.03:
            break
        policy_loss = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
        value_loss = torch.nn.functional.mse_loss(value.reshape(-1), returns)
        loss = policy_loss + 0.5 * value_loss - entropy_weight * distribution.entropy().sum(-1).mean()
        optimize(loss, optimizer, policy.parameters())
    return loss.item()
