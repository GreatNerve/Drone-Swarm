"""Frozen-seed Phase 5 matrix runner and ablation report writer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from ..eval.report import build_report, write_report
from ..eval.scenarios import SCENARIOS, VARIANTS, run_episodes
from ..seeds import TEST_START


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_matrix(seeds, scenarios=None, variants=None, layer3_backend=None):
    scenarios = list(scenarios or SCENARIOS)
    variants = list(variants or VARIANTS)
    rows = []
    for variant in variants:
        for scenario in scenarios:
            print(f"running {variant} / {scenario} on {len(seeds)} held-out seeds", flush=True)
            rows.extend(run_episodes(scenario, variant, seeds, layer3_backend=layer3_backend))
    manifest = ",".join(str(seed) for seed in seeds)
    report = build_report(rows, "Swarm-V2 held-out benchmark", group_keys=("scenario", "variant"), metadata={
        "git_sha": _git_sha(), "seed_start": int(seeds[0]), "seed_count": len(seeds),
        "seed_manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "scenarios": scenarios, "variants": variants, "policy_backend": "geometric fallback",
    })
    report["matrix"] = {variant: {scenario: sum(1 for row in rows if row["variant"] == variant
                                               and row["scenario"] == scenario)
                                  for scenario in scenarios} for variant in variants}
    report["episodes"] = rows
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=TEST_START)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--output", default="results/v2_benchmark.json")
    parser.add_argument("--report", default="results/v2_report.md")
    args = parser.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    report = run_matrix(seeds, args.scenarios, args.variants)
    report["name"] = "Swarm-V2 held-out benchmark"
    write_report(report, Path(args.output), Path(args.report))
    print(f"wrote {args.output} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
