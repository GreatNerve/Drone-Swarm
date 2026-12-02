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
            subprocess.run(["make", "train", *settings, f"V2_BPTT_UPDATES={updates}",
                            f"V2_PPO_UPDATES={updates}"], check=True)
            for name in ("bptt.pt", "ppo.pt"):
                checkpoint = load_torch(Path(directory) / name)
                if checkpoint["updates"] != updates or "optimizer" not in checkpoint or "wind" not in checkpoint:
                    raise RuntimeError(f"{name} is missing training state after update {updates}")
                if not all(torch.isfinite(tensor).all() for tensor in checkpoint["model"].values()):
                    raise RuntimeError(f"{name} contains non-finite model weights")
    print("Swarm-V2 training smoke passed", flush=True)


if __name__ == "__main__":
    main()
