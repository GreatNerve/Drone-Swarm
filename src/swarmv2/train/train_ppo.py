"""Vectorized parameter-sharing Beta-PPO for the Phase 3 swarm policy."""
import argparse
from pathlib import Path


def run(stages=("3.1",), updates_per_stage=100, worlds=32, rollout=64, seed=0,
        output="models/v2/phase3/best.pt", resume=None):
    import torch
    from ..policy.ego_policy import EgoPolicy
    from ..policy.swarm_net import SwarmPolicy
    from ..train.curriculum import save_state, stage_spec
    from ..train.swarm_env import SwarmEnv, SwarmEnvConfig

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                          else "cpu")
    policy = SwarmPolicy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=2.5e-4)
    stage_state = {"stage": stages[0], "completed": [], "metrics": {}}
    for stage in stages:
        spec = stage_spec(stage)
        env = SwarmEnv(SwarmEnvConfig(worlds=worlds, drones=spec.drones, terrain_kind=spec.terrain,
                                      seed=seed + int(stage.replace('.', '')), duration_s=spec.duration_s,
                                      wind_mean_mps=(spec.wind_max_mps * 0.45, 1.0, 0.0),
                                      wind_gust_sigma_mps=spec.wind_max_mps * 0.2))
        for update in range(updates_per_stage):
            observation = env.reset()
            transitions = []
            for _ in range(rollout):
                tensors = {key: torch.as_tensor(observation[key], device=device).float()
                           for key in ("ego", "neighbors", "height_patch", "ray_clearances", "privileged")}
                distribution, value = policy(**tensors)
                unit = distribution.rsample()
                action = EgoPolicy.to_ctbr(unit)
                log_prob = distribution.log_prob(torch.clamp(unit, 1e-6, 1 - 1e-6)).sum(-1)
                next_observation, reward, done, info = env.step_actions(action.detach().cpu().numpy())
                transitions.append({**{key: value.detach() for key, value in tensors.items()},
                                    "unit": unit.detach(), "log_prob": log_prob.detach(),
                                    "value": value.detach(), "reward": torch.as_tensor(reward, device=device),
                                    "done": torch.as_tensor(done, device=device)})
                observation = next_observation
                if done.any():
                    break
            rewards = torch.stack([item["reward"] for item in transitions])
            dones = torch.stack([item["done"] for item in transitions])
            values = torch.stack([item["value"] for item in transitions])
            advantages = torch.zeros_like(rewards)
            last = torch.zeros_like(rewards[0])
            for index in reversed(range(len(transitions))):
                next_value = values[index + 1] if index + 1 < len(values) else torch.zeros_like(values[index])
                mask = 1.0 - dones[index].float()
                delta = rewards[index] + 0.99 * next_value * mask - values[index]
                last = delta + 0.99 * 0.95 * mask * last
                advantages[index] = last
            returns = (advantages + values).reshape(-1).detach()
            advantages = advantages.reshape(-1).detach()
            advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
            flat = {key: torch.cat([item[key] for item in transitions], dim=0)
                    for key in ("ego", "neighbors", "height_patch", "ray_clearances", "privileged")}
            units = torch.cat([item["unit"] for item in transitions], dim=0)
            old_log_prob = torch.cat([item["log_prob"] for item in transitions], dim=0).detach()
            for _ in range(4):
                distribution, value = policy(**flat)
                log_prob = distribution.log_prob(torch.clamp(units, 1e-6, 1 - 1e-6)).sum(-1)
                ratio = torch.exp(log_prob - old_log_prob)
                policy_loss = -torch.min(ratio * advantages,
                                         torch.clamp(ratio, 0.8, 1.2) * advantages).mean()
                value_loss = torch.nn.functional.mse_loss(value.reshape(-1), returns)
                loss = policy_loss + 0.5 * value_loss - 0.002 * distribution.entropy().sum(-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
            if update % 10 == 0:
                print(f"stage {stage} update {update:04d} loss {loss.item():.4f}", flush=True)
            stage_state["metrics"][stage] = {"failure_rate": float(dones.float().mean().item())}
            save_state(Path(output).parent / "curriculum.json", stage_state)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "stages": list(stages)}, path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=["3.1", "3.2", "3.3", "3.4"])
    parser.add_argument("--updates-per-stage", type=int, default=100)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--rollout", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="models/v2/phase3/best.pt")
    args = parser.parse_args(argv)
    print(run(args.stages, args.updates_per_stage, args.worlds, args.rollout, args.seed, args.output))


if __name__ == "__main__":
    main()
