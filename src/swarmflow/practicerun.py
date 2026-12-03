"""Unattended practice: train (or continue), log to <output>.log, then test the best model on new flights.

python -m swarmflow.practicerun <output> [any `practice` option]
"""
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

TEST_SEEDS = range(700000, 700020)


def report(checkpoint: Path, device: str = "cuda", seeds=TEST_SEEDS, scenarios=None) -> list[str]:
    from .config import REALISTIC_SENSING
    from .curriculum import SHOWCASE_SCENARIOS
    from .evaluate import selection_score
    from .gputest import gpu_summary
    from .policy import LearnedController
    scenarios = scenarios or SHOWCASE_SCENARIOS
    loaded = LearnedController(checkpoint)
    lines = []
    for name, config in (("perfect sensors", loaded.config), ("noisy sensors", replace(loaded.config, **REALISTIC_SENSING))):
        rows = gpu_summary(loaded.model.to(device), config, scenarios, seeds, device)
        values = list(rows.values())
        crashes = {k: v["failures"] for k, v in rows.items() if v["failures"]}
        lines.append(f"[test] {name}: score {selection_score(rows):.4f}  crashes {sum(crashes.values())}/"
                     f"{len(scenarios) * len(seeds)}  distance {sum(v['mean_slot_rmse_m'] for v in values) / len(values):.3f} m"
                     f"  recovered {sum(v['recovered_events'] for v in values)}/{sum(v['events'] for v in values)}"
                     + (f"  crashed in {crashes}" if crashes else ""))
    return lines


def main() -> int:
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "swarmflow", "practice", "--device", "cuda", "--output", str(output), *sys.argv[2:]]
    with open(f"{output}.log", "a", encoding="utf-8") as log:
        def say(text: str) -> None:
            print(text, flush=True)
            log.write(text + "\n")
            log.flush()
        say(f"--- {datetime.now():%Y-%m-%d %H:%M}  log: {output}.log")
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
        lines = iter(child.stdout.readline, "")
        while True:
            try:  # Ctrl+C also reaches the training, which saves and stops by itself
                line = next(lines, None)
            except KeyboardInterrupt:
                lines = iter(child.stdout.readline, "")
                continue
            if line is None:
                break
            say(line.rstrip())
        if child.wait():
            return child.returncode
        say("Testing the best model on new flights ...")
        for line in report(output / "best.pt"):
            say(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
