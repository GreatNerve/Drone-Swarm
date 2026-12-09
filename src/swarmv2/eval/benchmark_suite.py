"""Phase 5 ablation benchmark: 5 variants on held-out seeds, cached per seed, JSON + Markdown with 95% CIs.

A runner is a callable (seed) -> episode dict (see eval.metrics). Real adapters call eval.runners lazily
(classical_episode, swarm_episode with the variant's flags); --smoke uses a deterministic fake runner.
"""
import argparse
from pathlib import Path

import numpy as np

from .. import seeds as seed_rules
from ..io.files import read_json, write_json_atomic, write_text_atomic
from .metrics import learning_checks, mean_ci95
from .report import build_report, markdown

VARIANTS = ("classical", "rl_no_wind_estimator", "rl_no_shield", "rl_no_layer3", "full", "full_int8")
FLAGS = {"rl_no_wind_estimator": {"wind_estimator": False}, "rl_no_shield": {"shield": False},
         "rl_no_layer3": {"reasoning": False}, "full": {}, "full_int8": {"int8": True}}
FIRST_SEED = seed_rules.TEST_START


def _adapter(variant, **options):
    def run(seed):
        from . import runners
        if variant == "classical":
            episode = runners.classical_episode(seed, **{k: v for k, v in options.items() if k != "checkpoint"})
        else:
            episode = runners.swarm_episode(seed, **FLAGS[variant], **options)
        return {**episode, "scenario": variant, "seed": seed}

    return run


def real_runners(variants=VARIANTS, **options):
    """options: checkpoint, episode_s, drones (passed to eval.runners; None values are dropped)."""
    options = {k: v for k, v in options.items() if v is not None}
    return {v: _adapter(v, **options) for v in variants}


def fake_runners(variants=VARIANTS):
    quality = {"classical": 0.6, "rl_no_wind_estimator": 0.8, "rl_no_shield": 0.75, "rl_no_layer3": 0.85, "full": 1.0, "full_int8": 0.98}

    def make(variant, index):
        def run(seed):
            rng = np.random.default_rng([seed, index])
            q = quality[variant]
            collision = bool(rng.random() > q ** 0.25)
            return {"scenario": variant, "seed": seed, "drones": 8, "duration_s": 20.0,
                    "failure": "collision" if collision else None, "collision": collision,
                    "min_clearance_m": float(rng.uniform(0.05, 0.4) * q),
                    "slot_rmse_m": float(rng.uniform(0.1, 0.3) / q),
                    "tilt_jitter_deg": float(rng.uniform(0.5, 1.5) / q),
                    "reasoning_transitions": int(rng.integers(1, 6)) if variant != "rl_no_layer3" else 0,
                    "events": [{"name": "obstacle", "recovery_s": float(rng.uniform(1.0, 4.0) / q)}]}
        return run

    return {v: make(v, VARIANTS.index(v)) for v in variants}


def run_variant(name, runner, seeds, cache_dir):
    cache_dir = Path(cache_dir) / name
    episodes = []
    for seed in seeds:
        path = cache_dir / f"{seed}.json"
        if path.exists():
            episodes.append(read_json(path))
            continue
        episode = runner(seed)
        write_json_atomic(path, episode)
        episodes.append(episode)
    return episodes


def run_suite(runners, seeds, out_dir, config=None):
    for seed in seeds:
        seed_rules.check(seed, "test")
    out_dir = Path(out_dir)
    stamp = out_dir / "cache" / "config.json"
    if config is not None:
        if stamp.exists() and read_json(stamp) != config:
            raise RuntimeError(f"{out_dir} caches episodes of another configuration {read_json(stamp)}; use another --out")
        write_json_atomic(stamp, config)
    episodes = []
    for name, runner in runners.items():
        episodes += run_variant(name, runner, seeds, out_dir / "cache")
    report = build_report(episodes, "Swarm-V2 ablation benchmark",
                          metadata={"seeds": f"{seeds[0]}..{seeds[-1]} ({len(seeds)})", "variants": ", ".join(runners)})
    if "full" in runners:
        report["checks"] = learning_checks([e for e in episodes if e["scenario"] == "full"])
    report["recovery_s"] = {name: mean_ci95(ev["recovery_s"] for e in episodes if e["scenario"] == name
                                            and not e["failure"] for ev in e.get("events", []))
                            for name in runners}
    report["collision_rate"] = {name: 1.0 - row["success"]["rate"] for name, row in report["summary"].items()}
    return report


def markdown_with_recovery(report):
    lines = ["", "| Variant | Collision rate | Recovery time s (95% CI) |", "| --- | --- | --- |"]
    for name, stat in report["recovery_s"].items():
        ci = "-" if stat["mean"] is None else f"{stat['mean']:.2f}" + (
            f" [{stat['low']:.2f}, {stat['high']:.2f}]" if stat["low"] is not None else "")
        lines.append(f"| {name} | {report['collision_rate'][name]:.1%} | {ci} |")
    return markdown(report) + "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="runs/phase5")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--checkpoint", help="swarm policy checkpoint (default: eval.runners.DEFAULT_CHECKPOINT)")
    parser.add_argument("--episode-s", type=float, help="episode length (default 20 s)")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--drones", type=int, help="swarm size (default 8; scaling runs use 16, 32)")
    parser.add_argument("--popups", type=float, help="probability of a sudden obstacle pair per episode (1 = every)")
    parser.add_argument("--leader", type=float, help="probability of leader speed changes and sharp jinks per episode")
    parser.add_argument("--comms", help="neighbour link: delay_steps,loss,pos_sigma_m,vel_sigma_mps (default perfect)")
    parser.add_argument("--smoke", action="store_true", help="fake runner, 8 seeds")
    args = parser.parse_args(argv)
    n = 8 if args.smoke else args.episodes
    seeds = list(range(args.first_seed, args.first_seed + n))
    variants = tuple(args.variants.split(","))
    comms = tuple(float(x) for x in args.comms.split(",")) if args.comms else None
    runners = fake_runners(variants) if args.smoke else real_runners(variants, checkpoint=args.checkpoint,
                                                                      episode_s=args.episode_s, comms=comms,
                                                                      drones=args.drones, popups=args.popups,
                                                                      leader=args.leader)
    out = Path(args.out)
    config = None if args.smoke else {"checkpoint": args.checkpoint, "episode_s": args.episode_s, "comms": comms,
                                        "drones": args.drones, "popups": args.popups, "leader": args.leader}
    report = run_suite(runners, seeds, out, config)
    write_json_atomic(out / "benchmark.json", report)
    write_text_atomic(out / "benchmark.md", markdown_with_recovery(report))
    print(f"wrote {out / 'benchmark.json'} and {out / 'benchmark.md'}")
    return report


if __name__ == "__main__":
    main()
