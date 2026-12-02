"""Verify the Make training target, checkpoint handoff and resume in a temporary directory."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from ..io.files import load_torch


def main():
    with TemporaryDirectory(prefix="swarmv2-training-") as directory:
        settings = [f"V2_MODEL_DIR={directory}", "SEED=0", "V2_DEVICE=cpu", "V2_THREADS=2",
                    "V2_BPTT_WORLDS=2", "V2_BPTT_HORIZON=3", "V2_PPO_WORLDS=1", "V2_PPO_ROLLOUT=1"]
        for updates in (1, 2):
            subprocess.run(["make", "train-ego", *settings, f"V2_BPTT_UPDATES={updates}",
                            f"V2_PPO_UPDATES={updates}"], check=True)
            for name in ("bptt.pt", "ppo.pt"):
                checkpoint = load_torch(Path(directory) / name)
                if checkpoint["updates"] != updates or "optimizer" not in checkpoint or "wind" not in checkpoint:
                    raise RuntimeError(f"{name} is missing training state after update {updates}")
                if not all(torch.isfinite(tensor).all() for tensor in checkpoint["model"].values()):
                    raise RuntimeError(f"{name} contains non-finite model weights")
        swarm_settings = [*settings, "V2_SWARM_STAGES=3.4", "V2_SWARM_WORLDS=2", "V2_SWARM_ROLLOUT=4"]
        last_tick = None
        for updates in (1, 2):
            subprocess.run(["make", "train", *swarm_settings, f"V2_SWARM_UPDATES={updates}"], check=True)
            checkpoint = load_torch(Path(directory) / "swarm.pt")
            tick = checkpoint["mission"]["tick"]
            if checkpoint["updates"] != updates or checkpoint["case_steps"] != {"mixed": 64 * updates}:
                raise RuntimeError("eight-drone training skipped steps or lost progress on resume")
            if last_tick is not None and tick != last_tick + 4:
                raise RuntimeError("eight-drone training failed to continue the same mission on resume")
            if "wind" not in checkpoint or not all(torch.isfinite(value).all() for value in checkpoint["model"].values()):
                raise RuntimeError("eight-drone checkpoint is missing the warm start or has non-finite weights")
            last_tick = tick
    print("Swarm-V2 training smoke passed", flush=True)


if __name__ == "__main__":
    main()
