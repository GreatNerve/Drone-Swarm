"""Polish the single-drone policy with Beta-PPO and the warm-up wind estimator."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from ..device import DEVICES
from ..io.files import load_torch
from ..policy.ego_policy import EgoPolicy
from ..policy.wind_estimator import FLIGHT_HISTORY_FEATURES, WindEstimator
from .common import checkpoint_save, checkpoint_start, collect_rollout, observer, ppo_update, seed_update, setup
from .swarm_env import SwarmEnv, SwarmEnvConfig

DEFAULT_OUTPUT = "models/v2/phase2/ppo.pt"


def run(updates=100, worlds=32, rollout=128, seed=0, checkpoint=None, output=DEFAULT_OUTPUT,
        device="cpu", threads=2, resume=None):
    target_device = setup(seed, device, threads, updates=updates, worlds=worlds, rollout=rollout)
    if checkpoint and resume:
        raise ValueError("choose either --checkpoint to warm-start or --resume to continue")
    policy = EgoPolicy().to(target_device)
    source = load_torch(checkpoint or resume) if checkpoint or resume else {}
    estimator = None
    if "wind" in source:
        estimator = WindEstimator(features=FLIGHT_HISTORY_FEATURES).to(target_device).eval()
        estimator.load_state_dict(source["wind"])
    if checkpoint:
        policy.load_state_dict(source["model"])
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-4)
    output = Path(output)
    settings = {"seed": seed, "worlds": worlds, "rollout": rollout}
    start = checkpoint_start(output, resume, "ego_ppo", settings, policy, optimizer)
    if start >= updates and resume is not None:
        return Path(resume)
    for update in range(start, updates):
        episode_seed = seed_update(seed, 20, update)
        wind = 2.0 + 6.0 * (episode_seed % 101) / 100
        env = SwarmEnv(SwarmEnvConfig(worlds=worlds, drones=1, seed=episode_seed, ray_sensors=False,
                                      wind_mean_mps=(0.0, wind, 0.0), wind_gust_sigma_mps=1.5))
        agility = (0.0, 0.5, 1.0)[update % 3]
        env.mode = replace(env.mode, agility_alpha=agility, flight_mode="AGILE" if agility > 0.5 else "STEADY",
                           cruise_speed_cap_mps=1.2 + 2.8 * agility)
        inputs = observer(target_device, ("ego",), estimator)

        def forward(ego):
            return policy.distribution(ego)

        batch = collect_rollout(env, inputs, forward, rollout)
        loss = ppo_update(forward, optimizer, policy, *batch, entropy_weight=0.005)
        checkpoint_save(output, "ego_ppo", settings, update + 1, policy, optimizer, estimator, feature_dim=22)
        print(f"ego-ppo {update + 1}/{updates} agent_steps={len(batch[0]) * worlds} loss={loss:.5f}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=100, help="total updates, including any resumed updates")
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="BPTT checkpoint to warm-start from")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
