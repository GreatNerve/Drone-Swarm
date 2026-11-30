"""`swarmflow preflight`: check a training machine before the long run (about 10-15 minutes there).

Prints the device, worker count and hardware; runs the unit tests (`pytest -q`); runs the whole pipeline with tiny
budgets (`pipeline --smoke`: stages 1-3, showcase, quantization), `status` and `benchmark` in a temporary folder
through the same commands the real run uses; then prints PASS or FAIL and an estimate of the full run's time on this
machine from the measured speeds and the configured stage budgets.
"""
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .curriculum import COMMON, SHOWCASE_SCENARIOS, STAGES
from .files import read_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_SEEDS = 20  # held-out test and quantization flight-check episodes per scenario in the real run
# `make benchmark` episodes: held-out (learned, baseline, filter), robustness (12 x 3 levels x 2), sizes (4 x 5 x 2).
BENCHMARK_EPISODES = 18 * 3 * 20 + 12 * 3 * 2 * 20 + 4 * 5 * 2 * 20


def _clock(seconds):
    minutes = int(round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def machine(device, workers):
    """Print the hardware, the device training will use and the worker count; returns (device, workers)."""
    import torch
    from .parallel import describe_device, pick_device, resolve_workers
    print(f"System:  {platform.system()} {platform.release()} ({platform.machine()}), Python "
          f"{platform.python_version()}, PyTorch {torch.__version__}", flush=True)
    print(f"CPU:     {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores", flush=True)
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    mps = getattr(torch.backends, "mps", None)
    print(f"GPU:     {', '.join(gpus) if gpus else 'no CUDA GPU'}"
          + ("; Apple MPS available" if mps is not None and mps.is_available() else ""), flush=True)
    chosen = pick_device(device)
    count = resolve_workers(workers, limit=COMMON["envs"])
    print(f"Device:  {describe_device(chosen)} (--device {device or 'auto'})", flush=True)
    print(f"Workers: {count if count > 1 else 'none (in this process)'} (--workers "
          f"{'auto: CPU count - 1, at most ' + str(COMMON['envs']) if workers is None else workers})", flush=True)
    return chosen, count


def _run(title, command, log, cwd):
    """Run one step, its output going to `log`; True if it exited cleanly."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        filter(None, (str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH"))))}
    print(f"\n[{title}] {' '.join(command[1:])}\n  log: {log}", flush=True)
    began = time.monotonic()
    with open(log, "w", encoding="utf-8", errors="replace") as handle:
        code = subprocess.run(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    print(f"  {'ok' if code == 0 else f'FAILED (exit code {code})'} in {_clock(time.monotonic() - began)}", flush=True)
    if code != 0:
        lines = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
        print("  last lines:\n    " + "\n    ".join(lines[-25:]), flush=True)
    return code == 0


def _episode_seconds(rows, slots):
    """One episode's compute time from validation rows (wall seconds of n episodes spread over `slots`)."""
    times = [row["seconds"] * min(slots, len(row["scenarios"])) / len(row["scenarios"]) for row in rows
             if row.get("seconds") is not None and row.get("scenarios")]
    return sorted(times)[len(times) // 2] if times else None


def estimate(models, workers):
    """Seconds of the real run's parts on this machine, extrapolated from the smoke run in `models`."""
    slots = max(1, workers)
    parts, noteacher, episode = {}, 0.0, None
    for number, stage in STAGES.items():
        folder = Path(models) / f"stage{number}-seed0"
        rows = read_jsonl(folder / "training.jsonl")
        ppo = [r for r in rows if r.get("type") == "ppo"]
        clones = [r for r in rows if r.get("type") == "behavior_cloning" and "collect_seconds" in r]
        episode = _episode_seconds(read_jsonl(folder / "evaluations.jsonl"), slots) or episode
        if not ppo or episode is None:
            return None
        seconds = stage.steps / ppo[-1]["environment_steps_per_second"]
        validations = 1 + math.ceil(stage.steps / COMMON["eval_every"])
        seconds += validations * len(stage.scenarios) * COMMON["eval_seeds"] * episode / slots
        noteacher += seconds
        if clones:
            lane_step = sum(r["collect_seconds"] for r in clones) / sum(r["environment_steps"] * r["lanes"]
                                                                         for r in clones)
            fit_rate = sum(r["agent_samples"] * r["epochs"] for r in clones) / max(
                1e-3, sum(r["fit_seconds"] for r in clones))
            from .train import clone_lanes
            lanes = clone_lanes(stage.clone_steps, COMMON["envs"])
            rounds = stage.dagger_rounds + 1
            seconds += rounds * stage.clone_steps * lane_step / min(lanes, slots)
            samples = stage.clone_steps * 8 * rounds * (rounds + 1) / 2  # the dataset grows by one round each time
            seconds += samples * clones[-1]["epochs"] / fit_rate
        parts[f"stage {number}"] = seconds
    test = len(SHOWCASE_SCENARIOS) * TEST_SEEDS * episode / slots
    parts["showcase + quantization"] = 3 * test + 5 * test + 2 * len(SHOWCASE_SCENARIOS) * episode
    return {"parts": parts, "total": sum(parts.values()),
            "noteacher": noteacher + 3 * test, "benchmark": BENCHMARK_EPISODES * episode / slots}


def run_preflight(skip_tests=False, device=None, workers=None, keep=False):
    began = time.monotonic()
    print("SwarmFlow preflight: checks this machine before the long training run\n", flush=True)
    chosen, count = machine(device, workers)
    folder = Path(tempfile.mkdtemp(prefix="swarmflow-preflight-"))
    python = [sys.executable, "-m", "swarmflow"]
    pool = ["--workers", str(workers)] if workers is not None else []
    models, results = folder / "smoke-models", {}
    if skip_tests:
        print("\n[unit tests] skipped (--skip-tests)", flush=True)
    elif not (PROJECT_ROOT / "tests").is_dir():
        print(f"\n[unit tests] FAILED: no tests/ folder under {PROJECT_ROOT}", flush=True)
        results["unit tests"] = False
    else:
        results["unit tests"] = _run("unit tests", [sys.executable, "-m", "pytest", "-q"], folder / "pytest.log",
                                     PROJECT_ROOT)
    results["pipeline"] = _run("pipeline", python + ["pipeline", "--smoke", "--models", str(models),
                                                     "--allow-sleep", "--device", chosen] + pool, folder / "pipeline.log", folder)
    if results["pipeline"]:
        results["status"] = _run("status", python + ["status", "--models", str(models)], folder / "status.log",
                                 folder)
        results["benchmark"] = _run("benchmark", python + ["benchmark", "--models", str(models), "--output",
                                                           str(folder / "benchmark"), "--seeds", "1"]
                                    + pool, folder / "benchmark.log", folder)
        expected = [models / "showcase" / "summary.json", models / "showcase" / "quantized" / "report.json",
                    folder / "benchmark" / "benchmark.json", folder / "benchmark" / "BENCHMARK.md"]
        missing = [str(path) for path in expected if not path.exists()]
        if missing:
            print(f"\nMissing outputs: {', '.join(missing)}", flush=True)
        results["outputs"] = not missing
    passed = all(results.values())
    print(f"\nPreflight took {_clock(time.monotonic() - began)}.", flush=True)
    found = estimate(models, count if count > 1 else 0) if results["pipeline"] else None
    if found:
        print(f"\nEstimated time on this machine ({chosen}, {count if count > 1 else 0} workers; rough, +-30%):",
              flush=True)
        for name, seconds in found["parts"].items():
            print(f"  {name:24s} {_clock(seconds)}", flush=True)
        print(f"  {'make training':24s} {_clock(found['total'])}  (stages + showcase + quantization, one seed)",
              flush=True)
        print(f"  {'make train-noteacher':24s} {_clock(found['noteacher'])}", flush=True)
        print(f"  {'make benchmark':24s} {_clock(found['benchmark'])}", flush=True)
    for name, ok in results.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}", flush=True)
    if passed and not keep:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        print(f"Logs and outputs kept in {folder}", flush=True)
    print(f"\nPREFLIGHT {'PASS: start the long run (make training, or make train-session HOURS=...)' if passed else 'FAIL: fix the failures above before the long run'}",
          flush=True)
    return 0 if passed else 1
