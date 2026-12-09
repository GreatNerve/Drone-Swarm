"""Report benchmark (`swarmflow benchmark`): every number and figure for the report from trained runs.

Parts: held-out zero-crash test, statistics across training seeds, sensing robustness, swarm-size generalisation,
learning curves (RL vs imitation), deployment size, and an optional encoder ablation. Writes JSON, Markdown and CSV
to results/benchmark/, plus figures when matplotlib is installed (optional extra `report`).

Each evaluation unit (one controller x config x scenario x seed range) is cached in <output>/cache under a hash of
its full specification, including the checkpoint's content hash: a re-run skips finished units, and a changed model
or setting is evaluated afresh. Episodes are deterministic, so cached and fresh results are identical.
"""
import csv
import hashlib
import json
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import REALISTIC_SENSING
from .curriculum import NO_TEACHER_DIR, SHOWCASE_SCENARIOS, TEST_SEED_START, default_model, trained_runs, \
    training_chain
from .evaluate import RECOVERY_LIMIT_S, aggregate, learning_checks, min_obstacle_clearance, selection_score
from .files import load_torch, portable_path, read_json, read_jsonl, save_torch_atomic, write_json_atomic, \
    write_text_atomic

OUTPUT_DIR = Path("results") / "benchmark"
CACHE_VERSION = 1
PARTS = ("heldout", "seeds", "robustness", "sizes", "curves", "deployment")
OBSTACLE_SCENARIOS = ("crossing", "head_on", "double_crossing", "multi_crossing", "recover_crossing", "popup",
                      "manoeuvring", "drone_failure", "slalom", "dense", "pillar_field", "canyon_run")
SIZE_SCENARIOS = ("hold", "follow", "crossing", "multi_crossing")
SWARM_SIZES = (2, 4, 8, 16, 32)
SENSING_LEVELS = (0.0, 1.0, 2.0)  # multiples of config.REALISTIC_SENSING
# ESP32 (classic, dual-core Xtensa LX6) assumptions for a rough feasibility estimate, not a measurement.
ESP32 = {"sram_bytes": 520 * 1024, "usable_sram_bytes": 300 * 1024, "flash_bytes": 4 * 1024 * 1024,
         "clock_hz": 240e6, "macs_per_cycle": {"fp32": 0.2, "fp16": 0.2, "int8": 0.5}}
ESP32_NOTE = ("Estimate, not a measurement: classic ESP32 at 240 MHz, 520 KB SRAM of which ~300 KB assumed free for "
              "the application, 4 MB flash holding the weights; one core at 0.2 MAC/cycle in float32 (fp16 weights are "
              "converted to float32) and 0.5 MAC/cycle for int8 (no SIMD); tanh/softmax and sensing excluded.")
# Two-sided 95% Student t critical values for 1..30 degrees of freedom.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
SEED_CI = "95% CI across training seeds (Student t, n = number of training seeds)"
EPISODE_CI = "95% CI across episodes (normal approximation, n = episodes)"


# ---- statistics and configs ----

def mean_ci(values):
    """Mean and two-sided 95% Student-t interval of independent values (e.g. one per training seed)."""
    values = [float(v) for v in values if v is not None]
    n = len(values)
    if not n:
        return {"mean": None, "low": None, "high": None, "n": 0}
    mean = float(np.mean(values))
    if n < 2:
        return {"mean": mean, "low": None, "high": None, "n": 1}
    half = (T95[n - 2] if n - 1 <= len(T95) else 1.96) * float(np.std(values, ddof=1)) / np.sqrt(n)
    return {"mean": mean, "low": mean - half, "high": mean + half, "n": n}


def sensing_config(config, level):
    """`config` with every REALISTIC_SENSING value scaled by `level` (0: clean)."""
    return replace(config, **{key: value * level for key, value in REALISTIC_SENSING.items()})


def size_config(config, drones):
    """`config` for a swarm of `drones` with the trained spacing and neighbour view (zero-shot size test).

    The grid formation grows to ceil(sqrt(n)) columns (32 drones: 6 x 1.25 m = 6.25 m wide), well inside the
    +-60 m world, so no spacing or world change is needed; each drone still sees its 6 nearest neighbours.
    """
    return replace(config, drones=int(drones))


# ---- network size math ----

SLOT_INPUTS = 9  # extra inputs per object row with slot_features

def _set_sizes(width, gap, threat):
    return 7 + (3 if gap else 0) + (3 if threat else 0), (4 if threat else 1), width // 2


def actor_parameters(width, gap_features=False, threat_features=False, memory=0, slot_features=False):
    """Parameters of the deployed actor (policy.ActorOnly)."""
    w = width
    inputs, queries, half = _set_sizes(w, gap_features, threat_features)
    per_set = (inputs * half + half + half * w + w + queries * w + 3 * w * w + 3 * w + w * w + w
               + ((queries * w * w + w) if threat_features else 0))
    recall = 3 * memory * (w + memory + 2) + 3 * memory + 3 if memory else 0
    return ((17 * w + w) + 2 * per_set + (3 * w * 2 * w + 2 * w) + (2 * w * w + w) + (3 * w + 3) + recall
            + (SLOT_INPUTS * half if slot_features else 0))


def actor_macs(width, gap_features=False, threat_features=False, neighbors=6, obstacles=6, memory=0,
               slot_features=False):
    """Multiply-accumulates for one drone decision (one observation), counting every matrix product."""
    w = width
    inputs, queries, half = _set_sizes(w, gap_features, threat_features)

    def set_encoder(k):
        mlp = k * (inputs * half + half * w)
        attention = queries * w * w + 2 * k * w * w + 2 * queries * k * w + queries * w * w
        return mlp + attention + (queries * w * w if threat_features else 0)

    return (17 * w + set_encoder(neighbors) + set_encoder(obstacles) + 3 * w * 2 * w + 2 * w * w + w * 3
            + 3 * memory * (w + memory) + 3 * memory + (SLOT_INPUTS * obstacles * half if slot_features else 0))


def actor_activations(width, gap_features=False, threat_features=False, neighbors=6, obstacles=6, memory=0,
                      slot_features=False):
    """Upper bound on float activations for one decision: every intermediate tensor held at once."""
    w = width
    inputs, queries, half = _set_sizes(w, gap_features, threat_features)

    def set_encoder(k):
        return (k * 8 + k * inputs + k * half + k * w + 2 * k * w + queries * w + queries * k + 2 * queries * w
                + (w if threat_features else 0))

    slot = SLOT_INPUTS * obstacles if slot_features else 0
    return 17 + w + set_encoder(neighbors) + set_encoder(obstacles) + 3 * w + 2 * w + w + 3 + 5 * memory + slot


def esp32_estimate(weight_bytes, activation_bytes, macs, precision, period_s):
    rate = ESP32["clock_hz"] * ESP32["macs_per_cycle"]["int8" if precision == "int8" else precision]
    latency = macs / rate
    fits_flash = weight_bytes <= ESP32["flash_bytes"]
    fits_ram = activation_bytes <= ESP32["usable_sram_bytes"]
    return {"estimated_ms_per_decision": 1000 * latency, "control_period_ms": 1000 * period_s,
            "weights_fit_flash": fits_flash, "activations_fit_sram": fits_ram,
            "weights_and_activations_fit_sram": weight_bytes + activation_bytes <= ESP32["usable_sram_bytes"],
            "feasible_estimate": fits_flash and fits_ram and latency <= period_s}


# ---- cached, parallel evaluation ----

@lru_cache(maxsize=None)
def _hash_file(path, mtime_ns, size):
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hash(path):
    stat = Path(path).stat()
    return _hash_file(str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)


def unit(policy, checkpoint, config, scenario, seeds, safety_filter=False):
    """One evaluation unit: a controller flying one scenario over a seed range under one config."""
    return {"policy": policy, "checkpoint": None if checkpoint is None else str(checkpoint), "config": config,
            "scenario": scenario, "seeds": range(seeds.start, seeds.stop), "safety_filter": bool(safety_filter)}


def unit_spec(item):
    """What a unit's result depends on; the checkpoint enters by content, so copies share the cache."""
    return {"version": CACHE_VERSION, "policy": item["policy"], "safety_filter": item["safety_filter"],
            "checkpoint_sha1": file_hash(item["checkpoint"]) if item["checkpoint"] else None,
            "config": item["config"].to_dict(), "scenario": item["scenario"],
            "seeds": [item["seeds"].start, item["seeds"].stop]}


class Evaluator:
    """Runs units through one spawned worker pool, reusing every unit already stored in `cache`."""

    def __init__(self, cache, workers=None):
        self.cache, self.workers, self.pool = Path(cache), workers, None
        self.fresh = self.reused = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()
        return False

    def path(self, item):
        spec = unit_spec(item)
        key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
        tag = item["policy"] + ("-filter" if item["safety_filter"] else "")
        return self.cache / f"{item['scenario']}-{tag}-{item['config'].drones}d-{key}.json", spec

    def _load(self, path):
        try:
            return read_json(path)["episodes"]
        except (OSError, ValueError, KeyError):
            return None

    def run(self, items):
        """Episode lists for `items`, in order; missing units are flown in parallel and stored as they finish."""
        from .parallel import Pool, episode, resolve_workers, set_controller
        paths = [self.path(item) for item in items]
        results = [self._load(path) for path, _ in paths]
        self.reused += sum(r is not None for r in results)
        groups = {}
        for index, item in enumerate(items):
            if results[index] is None:
                key = (item["policy"], item["checkpoint"], item["safety_filter"], item["config"])
                groups.setdefault(key, []).append(index)
        for (policy, checkpoint, safety_filter, config), indices in groups.items():
            if self.pool is None:
                self.pool = Pool(resolve_workers(self.workers))
            self.pool.broadcast(set_controller, ("make", config, policy, checkpoint, safety_filter, None))
            name = policy + (" + safety filter" if safety_filter else "") + (
                f" ({portable_path(checkpoint)})" if checkpoint else "")
            print(f"  evaluating {name}, {config.drones} drones: {len(indices)} scenario(s) x "
                  f"{len(items[indices[0]]['seeds'])} seeds", flush=True)
            chunk = []
            for position, index in enumerate(indices):
                chunk.append(index)
                jobs = sum(len(items[i]["seeds"]) for i in chunk)
                if jobs >= 4 * self.pool.slots or position == len(indices) - 1:
                    work = [(config, items[i]["scenario"], seed) for i in chunk for seed in items[i]["seeds"]]
                    flown = [summary for summary, _ in self.pool.map(episode, work)]
                    for i in chunk:
                        count = len(items[i]["seeds"])
                        results[i], flown = flown[:count], flown[count:]
                        path, spec = paths[i]
                        write_json_atomic(path, {"spec": spec, "episodes": results[i]})
                        self.fresh += 1
                    chunk = []
        return results


# ---- metrics ----

def _quick(episodes):
    return [event for e in episodes if not e["failure"] for event in e["events"]
            if event["recovery_s"] is not None and event["recovery_s"] <= RECOVERY_LIMIT_S]


def scenario_row(episodes):
    (name, row), = aggregate(episodes).items()
    out = {"scenario": name, "episodes": row["episodes"], "failures": row["failures"], "collisions": row["collisions"],
           "success_rate": row["success_rate"], "events": row["events"],
           "recovered_within_5s": len(_quick(episodes)), "mean_slot_rmse_m": row["mean_slot_rmse_m"],
           "slot_rmse_ci95_episodes_m": row["slot_rmse_ci95_m"],
           "min_surface_clearance_m": row["min_surface_clearance_m"]}
    if "filter_share" in row:
        out["filter_share"] = row["filter_share"]
    return out


def overall(episodes):
    """Totals, acceptance checks and test score over every episode of one controller."""
    summary = aggregate(episodes)
    checks = learning_checks({"episodes": episodes, "summary": summary})
    events = sum(len(e["events"]) for e in episodes)
    quick = len(_quick(episodes))
    failures = sum(bool(e["failure"]) for e in episodes)
    slot = np.array([e["slot_rmse_m"] for e in episodes], dtype=float)
    half = 1.96 * float(np.std(slot, ddof=1)) / np.sqrt(len(slot)) if len(slot) > 1 else None
    out = {"episodes": len(episodes), "failures": failures, "collisions": sum(bool(e["collision"]) for e in episodes),
           "success_rate": 1.0 - failures / len(episodes), "events": events, "recovered_within_5s": quick,
           "recovery_rate": quick / events if events else None,
           "mean_slot_rmse_m": float(np.mean([r["mean_slot_rmse_m"] for r in summary.values()])),
           "episode_slot_rmse_m": {"mean": float(slot.mean()), "ci95": None if half is None else
                                   [float(slot.mean()) - half, float(slot.mean()) + half], "method": EPISODE_CI},
           "min_obstacle_clearance_m": min_obstacle_clearance(summary),
           "score": selection_score(summary), "checks": checks, "passed": all(c["passed"] for c in checks)}
    if any("filter_decisions" in e for e in episodes):
        decisions = sum(e.get("filter_decisions", 0) for e in episodes)
        out["filter_share"] = sum(e.get("filter_interventions", 0) for e in episodes) / decisions if decisions else 0.0
    return out


def _evaluate(evaluator, label, policy, checkpoint, config, scenarios, seeds, safety_filter=False):
    lists = evaluator.run([unit(policy, checkpoint, config, s, seeds, safety_filter) for s in scenarios])
    return {"controller": label, "overall": overall([e for rows in lists for e in rows]),
            "scenarios": [scenario_row(rows) for rows in lists]}


def _config(checkpoint):
    from .policy import LearnedController
    return LearnedController(checkpoint).config


# ---- parts ----

def heldout_part(evaluator, checkpoint, scenarios, seeds, safety_filter=True):
    config = _config(checkpoint)
    controllers = [("learned", "learned", checkpoint, False), ("baseline", "baseline", None, False)]
    if safety_filter:
        controllers.append(("learned_with_filter", "learned", checkpoint, True))
    return {"checkpoint": portable_path(checkpoint), "seeds": [seeds.start, seeds.stop - 1],
            "scenarios": list(scenarios),
            "controllers": {label: _evaluate(evaluator, label, policy, path, config, scenarios, seeds, sf)
                            for label, policy, path, sf in controllers}}


SEED_METRICS = ("success_rate", "failures", "recovery_rate", "mean_slot_rmse_m", "min_obstacle_clearance_m", "score")


def seeds_part(evaluator, models_dir, scenarios, seeds, label):
    """Each training seed's best.pt on the held-out seeds, and mean +- 95% CI across those seeds."""
    runs = trained_runs(models_dir)
    if not runs:
        return None
    rows = []
    for run in runs:
        best = _read(run / "best.json") or {}
        result = _evaluate(evaluator, run.name, "learned", run / "best.pt", _config(run / "best.pt"), scenarios, seeds)
        rows.append({"run": portable_path(run), "best_environment_steps": best.get("environment_steps"),
                     "best_bc_coef": best.get("bc_coef"), "overall": result["overall"]})
    return {"group": label, "models": portable_path(models_dir), "training_seeds": len(rows), "runs": rows,
            "ci_method": SEED_CI if len(rows) > 1 else "one training seed: no across-seed interval",
            "passed_all_checks": sum(r["overall"]["passed"] for r in rows),
            "across_training_seeds": {m: mean_ci([r["overall"][m] for r in rows]) for m in SEED_METRICS}}


def robustness_part(evaluator, checkpoint, scenarios, seeds, levels):
    config = _config(checkpoint)
    rows = []
    for level in levels:
        noisy = sensing_config(config, level)
        for label, policy, path in (("learned", "learned", checkpoint), ("baseline", "baseline", None)):
            result = _evaluate(evaluator, label, policy, path, noisy, scenarios, seeds)
            rows.append({"level": level, **result})
    return {"scenarios": list(scenarios), "seeds": [seeds.start, seeds.stop - 1], "preset": REALISTIC_SENSING,
            "levels": list(levels), "rows": rows}


def sizes_part(evaluator, checkpoint, scenarios, seeds, sizes):
    config = _config(checkpoint)
    rows = []
    for drones in sizes:
        sized = size_config(config, drones)
        for label, policy, path in (("learned", "learned", checkpoint), ("baseline", "baseline", None)):
            rows.append({"drones": drones, **_evaluate(evaluator, label, policy, path, sized, scenarios, seeds)})
    return {"trained_drones": config.drones, "neighbors": config.neighbors, "spacing_m": config.spacing,
            "scenarios": list(scenarios), "seeds": [seeds.start, seeds.stop - 1], "rows": rows}


def ablation_part(evaluator, checkpoints, scenarios, seeds):
    rows = []
    for checkpoint in checkpoints:
        data = load_torch(checkpoint)
        result = _evaluate(evaluator, Path(checkpoint).as_posix(), "learned", checkpoint, _config(checkpoint),
                           scenarios, seeds)
        rows.append({"checkpoint": portable_path(checkpoint), "network": data.get("network"),
                     "environment_steps": data.get("environment_steps"), **result})
    return {"scenarios": list(scenarios), "seeds": [seeds.start, seeds.stop - 1], "rows": rows}


def _read(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def curves_part(groups):
    """Learning curves of every run's stage chain, laid end to end, with the step where imitation reaches 0."""
    runs, rows = [], []
    for label, models_dir in groups:
        for run in trained_runs(models_dir):
            x0, bc_zero, used = 0, [], False
            for folder in training_chain(run):
                settings = _read(folder / "config.json") or {}
                start = settings.get("stage_start_environment_steps") or 0
                updates = [r for r in read_jsonl(folder / "training.jsonl") if r.get("type") == "ppo"]
                evaluations = read_jsonl(folder / "evaluations.jsonl")
                base = {"group": label, "run": run.name, "stage": folder.name}
                for r in evaluations:
                    success = r.get("success_rate")
                    rows.append({**base, "kind": "validation", "environment_steps": r["environment_steps"],
                                 "pipeline_steps": x0 + r["environment_steps"] - start, "score": r.get("score"),
                                 "failure_rate": None if success is None else 1 - success,
                                 "slot_rmse_m": r.get("mean_slot_rmse_m"),
                                 "min_clearance_m": r.get("min_obstacle_clearance_m"), "reward": None,
                                 "bc_coef": r.get("bc_coef"), "best": r.get("best")})
                imitation = False
                for r in updates:
                    x = x0 + r["environment_steps"] - start
                    bc = r.get("bc_coef") or 0.0
                    imitation = imitation or bc > 0
                    if imitation and bc == 0 and not any(z["stage"] == folder.name for z in bc_zero):
                        bc_zero.append({"stage": folder.name, "environment_steps": r["environment_steps"],
                                        "pipeline_steps": x})
                    rows.append({**base, "kind": "update", "environment_steps": r["environment_steps"],
                                 "pipeline_steps": x, "score": None, "failure_rate": r.get("recent_failure_rate"),
                                 "slot_rmse_m": r.get("recent_slot_rmse_m"), "min_clearance_m": None,
                                 "reward": r.get("mean_step_reward"), "bc_coef": bc, "best": None})
                used = used or imitation
                last_x0, last_start = x0, start
                x0 += max([r["environment_steps"] for r in updates + evaluations] or [start]) - start
            best = _read(run / "best.json") or {}
            best_steps, best_bc = best.get("environment_steps"), best.get("bc_coef")
            runs.append({"group": label, "run": run.name, "pipeline_steps": x0, "used_imitation": used,
                         "bc_zero": bc_zero, "best_environment_steps": best_steps,
                         "best_pipeline_steps": None if best_steps is None else last_x0 + best_steps - last_start,
                         "best_bc_coef": best_bc, "best_in_pure_rl_phase": None if best_bc is None else best_bc == 0})
    return {"runs": runs, "rows": rows}


def deployment_part(checkpoint, output):
    """Size, memory, MACs, CPU time and action error of every quantize preset, plus an ESP32 estimate."""
    import torch
    from . import quantize
    from .policy import CHECKPOINT_FORMAT, LearnedController, tensors
    data = load_torch(checkpoint)
    if data.get("format") != CHECKPOINT_FORMAT:
        return {"skipped": f"{checkpoint} is not a full training checkpoint"}
    network = data.get("network") or {"width": 64}
    width, gap, threat = int(network.get("width", 64)), bool(network.get("gap_features")), \
        bool(network.get("threat_features"))
    memory, slot = int(network.get("memory") or 0), bool(network.get("slot_features"))
    reference = LearnedController(checkpoint)
    config = reference.config
    macs = actor_macs(width, gap, threat, config.neighbors, config.obstacles, memory, slot)
    activation_bytes = 4 * actor_activations(width, gap, threat, config.neighbors, config.obstacles, memory, slot)
    samples = quantize._sample_observations(config, ["crossing", "multi_crossing"], reference, seeds=1, every=8)
    reference_actions = quantize._actions(reference, samples)
    flights = {}
    report_path = Path(checkpoint).parent / "quantized" / "report.json"
    if report_path.exists():
        flights = {row["variant"]: row for row in (_read(report_path) or {}).get("variants", [])}
    one = tensors({key: np.stack([o[key] for o in samples[0].values()])[:1]
                   for key in ("self", "neighbors", "obstacles")})
    rows = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name in quantize.VARIANTS:
            variant = quantize.build_variant(data, name, checkpoint)
            path = Path(output) / "deployment" / f"{name}.pt"
            save_torch_atomic(variant, path)
            stored = list(variant["weights"].values()) + list(variant["scales"].values())
            weight_bytes = sum(t.numel() * t.element_size() for t in stored)
            controller = LearnedController(path)
            error = np.abs(quantize._actions(controller, samples) - reference_actions)
            with torch.no_grad():
                for _ in range(20):
                    controller.model.act(one)
                began = time.perf_counter()
                for _ in range(200):
                    controller.model.act(one)
            precision = variant["precision"]
            row = {"variant": name, "precision": precision,
                   "parameters": sum(t.numel() for t in variant["weights"].values()),
                   "weight_bytes": weight_bytes, "file_bytes": path.stat().st_size,
                   "activation_bytes_upper_bound": activation_bytes, "ram_bytes_weights_plus_activations":
                       weight_bytes + activation_bytes, "macs_per_decision": macs,
                   "cpu_ms_per_decision": 1000 * (time.perf_counter() - began) / 200,
                   "compute": getattr(controller.model, "compute", "float32"),
                   "mean_action_error": float(error.mean()), "max_action_error": float(error.max()),
                   "esp32": esp32_estimate(weight_bytes, activation_bytes, macs, precision, config.dt)}
            flight = flights.get(name)
            if flight and "failures" in flight:
                row["flight_check"] = {k: flight.get(k) for k in ("episodes", "failures", "recovered_within_limit",
                                                                   "events", "mean_slot_rmse_m", "passes_verdict")}
            rows.append(row)
    finally:
        torch.set_num_threads(threads)
    fp32 = next(r for r in rows if r["variant"] == "fp32")
    for row in rows:
        if "flight_check" in row and "flight_check" in fp32:
            row["failures_vs_fp32"] = row["flight_check"]["failures"] - fp32["flight_check"]["failures"]
    return {"checkpoint": portable_path(checkpoint), "network": network, "observation_rows":
            {"neighbors": config.neighbors, "obstacles": config.obstacles},
            "analytic_parameters": actor_parameters(width, gap, threat, memory, slot), "macs_per_decision": macs,
            "cpu_threads": 1, "action_error_samples": int(reference_actions.size // 3),
            "flight_check_source": portable_path(report_path) if flights else None,
            "esp32_assumptions": {**ESP32, "note": ESP32_NOTE}, "variants": rows}


# ---- outputs ----

def _fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ci(stat, digits=3):
    if stat["mean"] is None:
        return "-"
    if stat["low"] is None:
        return f"{stat['mean']:.{digits}f}"
    return f"{stat['mean']:.{digits}f} [{stat['low']:.{digits}f}, {stat['high']:.{digits}f}]"


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + [
        "| " + " | ".join(_fmt(c) for c in row) + " |" for row in rows]


def _overall_cells(o):
    return [f"{o['failures']}/{o['episodes']}", o["collisions"], f"{o['recovered_within_5s']}/{o['events']}",
            o["mean_slot_rmse_m"], o["min_obstacle_clearance_m"], o["score"], o["passed"]]


OVERALL_HEADER = ["Failures", "Collisions", "Recovered <= 5 s", "Slot RMSE m", "Min obstacle clearance m",
                  "Test score", "All 3 checks"]


def markdown(report):
    lines = ["# SwarmFlow benchmark", "", f"- Generated {report['generated']}; held-out seeds "
             f"{report['seeds'][0]}..{report['seeds'][1]} ({report['seeds'][1] - report['seeds'][0] + 1} per scenario)",
             f"- Learned model: `{report['checkpoint']}`",
             f"- Confidence intervals: **{EPISODE_CI}** where marked 'episodes'; **{SEED_CI}** where marked "
             "'training seeds'. Only the latter reflects training variability.", ""]
    held = report.get("heldout")
    if held:
        lines += ["## 1. Held-out test (policy alone is the verdict)", ""]
        lines += _table(["Controller"] + OVERALL_HEADER,
                        [[label] + _overall_cells(c["overall"]) for label, c in held["controllers"].items()])
        for label, c in held["controllers"].items():
            lines += ["", f"Acceptance checks, {label}:", ""]
            lines += [f"- [{'PASS' if k['passed'] else 'FAIL'}] {k['name']}: {k['detail']}" for k in c["overall"]["checks"]]
        if "learned_with_filter" in held["controllers"]:
            share = held["controllers"]["learned_with_filter"]["overall"].get("filter_share") or 0.0
            lines += ["", f"`learned_with_filter` is the policy plus the safety layer (teacher on {share:.3%} of drone "
                      "decisions), reported separately from the policy alone."]
        lines += ["", "Per scenario (success rate / slot RMSE m / min clearance m):", ""]
        labels = list(held["controllers"])
        per = {label: {r["scenario"]: r for r in held["controllers"][label]["scenarios"]} for label in labels}
        lines += _table(["Scenario"] + [f"{label} success" for label in labels] + ["learned recovered <= 5 s"]
                        + [f"{label} slot RMSE" for label in labels] + [f"{label} min clearance" for label in labels],
                        [[s] + [per[label][s]["success_rate"] for label in labels]
                         + [f"{per['learned'][s]['recovered_within_5s']}/{per['learned'][s]['events']}"]
                         + [per[label][s]["mean_slot_rmse_m"] for label in labels]
                         + [per[label][s]["min_surface_clearance_m"] for label in labels] for s in held["scenarios"]])
        lines.append("")
    groups = [g for g in (report.get("seed_stats"), report.get("seed_stats_noteacher")) if g]
    if groups:
        lines += ["## 2. Across training seeds", "", f"Each training seed's `best.pt` on the held-out seeds. Intervals: "
                  f"{SEED_CI}.", ""]
        for g in groups:
            lines += [f"**{g['group']}** ({g['training_seeds']} training seed(s); {g['passed_all_checks']} passed all "
                      f"3 checks; {g['ci_method']})", ""]
            lines += _table(["Run", "best.pt at step", "bc_coef at best"] + OVERALL_HEADER,
                            [[Path(r["run"]).name, r["best_environment_steps"], r["best_bc_coef"]] + _overall_cells(r["overall"])
                             for r in g["runs"]])
            lines += [""] + _table(["Metric", "Mean [95% CI across training seeds]"],
                                   [[m, _ci(s)] for m, s in g["across_training_seeds"].items()]) + [""]
    robust = report.get("robustness")
    if robust:
        lines += ["## 3. Sensing robustness", "", f"Obstacle scenarios ({', '.join(robust['scenarios'])}); level x "
                  f"REALISTIC_SENSING {robust['preset']} (0 = clean, 1 = realistic, 2 = harsher).", ""]
        lines += _table(["Level", "Controller"] + OVERALL_HEADER,
                        [[f"{r['level']:g}", r["controller"]] + _overall_cells(r["overall"]) for r in robust["rows"]]) + [""]
    sizes = report.get("sizes")
    if sizes:
        lines += ["## 4. Swarm-size generalisation (zero-shot)", "",
                  f"Trained with {sizes['trained_drones']} drones and a {sizes['neighbors']}-nearest-neighbour view; "
                  f"spacing {sizes['spacing_m']} m unchanged; scenarios {', '.join(sizes['scenarios'])}.", ""]
        lines += _table(["Drones", "Controller"] + OVERALL_HEADER,
                        [[r["drones"], r["controller"]] + _overall_cells(r["overall"]) for r in sizes["rows"]]) + [""]
    curves = report.get("curves")
    if curves:
        lines += ["## 5. RL vs imitation", "", "Imitation weight `bc_coef` fades to 0; after that the policy is "
                  "trained by PPO alone. Curves: `learning_curves.csv` (and `figures/learning_curves.png`).", ""]
        lines += _table(["Group", "Run", "PPO steps (all stages)", "Used imitation", "bc_coef reaches 0 at",
                         "best.pt at step", "bc_coef at best", "best.pt in pure-RL phase"],
                        [[r["group"], r["run"], r["pipeline_steps"], r["used_imitation"],
                          "; ".join(f"{z['stage']} step {z['environment_steps']:,}" for z in r["bc_zero"]) or "-",
                          r["best_environment_steps"], r["best_bc_coef"], r["best_in_pure_rl_phase"]]
                         for r in curves["runs"]])
        teacher, pure = report.get("seed_stats"), report.get("seed_stats_noteacher")
        if teacher and pure:
            lines += ["", "Held-out comparison (mean [95% CI across training seeds]):", ""]
            lines += _table(["Metric", "teacher warm start", "no teacher"],
                            [[m, _ci(teacher["across_training_seeds"][m]), _ci(pure["across_training_seeds"][m])]
                             for m in SEED_METRICS])
        elif not pure:
            lines += ["", f"No no-teacher run found in `{report.get('noteacher') or NO_TEACHER_DIR.as_posix()}` "
                      "(make train-noteacher)."]
        lines.append("")
    deploy = report.get("deployment")
    if deploy and "variants" in deploy:
        lines += ["## 6. Deployment size", "", f"Per drone decision: {deploy['macs_per_decision']:,} MACs "
                  f"({deploy['network']}); CPU time with 1 PyTorch thread on this machine; action error vs the "
                  f"training checkpoint over {deploy['action_error_samples']:,} drone states.", ""]
        lines += _table(["Variant", "Parameters", "Weights KB", "File KB", "RAM KB (weights + activations)",
                         "CPU ms/decision", "Mean / max action error", "Failures vs fp32", "ESP32 ms (est.)",
                         "ESP32 feasible (est.)"],
                        [[r["variant"], r["parameters"], r["weight_bytes"] / 1024, r["file_bytes"] / 1024,
                          r["ram_bytes_weights_plus_activations"] / 1024, r["cpu_ms_per_decision"],
                          f"{r['mean_action_error']:.5f} / {r['max_action_error']:.4f}", r.get("failures_vs_fp32"),
                          r["esp32"]["estimated_ms_per_decision"], r["esp32"]["feasible_estimate"]]
                         for r in deploy["variants"]])
        lines += ["", f"ESP32: {ESP32_NOTE} Activations are an upper bound (no buffer reuse). Flight-check accuracy: "
                  + (f"`{deploy['flight_check_source']}`." if deploy["flight_check_source"] else
                     "run `make quantize` first to add each preset's flight check."), ""]
    ablation = report.get("ablation")
    if ablation:
        lines += ["## 7. Encoder ablation", "", "Only compare checkpoints trained with the same budget and seed apart "
                  "from the encoder.", ""]
        lines += _table(["Checkpoint", "Gap features", "Threat features"] + OVERALL_HEADER,
                        [["/".join(Path(r["checkpoint"]).parts[-2:]), (r["network"] or {}).get("gap_features"),
                          (r["network"] or {}).get("threat_features")] + _overall_cells(r["overall"])
                         for r in ablation["rows"]]) + [""]
    lines += [f"Evaluation units: {report['units']['fresh']} flown now, {report['units']['reused']} reused from cache.", ""]
    return "\n".join(lines)


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def _flat(o):
    return {k: v for k, v in o.items() if not isinstance(v, (dict, list))}


def write_csvs(report, output):
    held = report.get("heldout")
    if held:
        _write_csv(output / "heldout.csv", [{"controller": label, **r} for label, c in held["controllers"].items()
                                            for r in [{"scenario": "ALL", **_flat(c["overall"])}] + c["scenarios"]])
    _write_csv(output / "training_seeds.csv",
               [{"group": g["group"], "run": r["run"], "best_environment_steps": r["best_environment_steps"],
                 "best_bc_coef": r["best_bc_coef"], **_flat(r["overall"])}
                for g in (report.get("seed_stats"), report.get("seed_stats_noteacher")) if g for r in g["runs"]]
               + [{"group": g["group"], "run": f"mean (CI: {SEED_CI})", **{
                   f"{m}{suffix}": s[key] for m, s in g["across_training_seeds"].items()
                   for suffix, key in (("", "mean"), ("_ci95_low", "low"), ("_ci95_high", "high"))}}
                  for g in (report.get("seed_stats"), report.get("seed_stats_noteacher")) if g])
    for name, key, column in (("robustness", "robustness", "level"), ("swarm_size", "sizes", "drones"),
                              ("ablation", "ablation", "checkpoint")):
        part = report.get(key)
        if part:
            _write_csv(output / f"{name}.csv", [{column: row.get(column), "controller": row["controller"], **r}
                                               for row in part["rows"]
                                               for r in [{"scenario": "ALL", **_flat(row["overall"])}]
                                               + row["scenarios"]])
    if report.get("curves"):
        _write_csv(output / "learning_curves.csv", report["curves"]["rows"])
    deploy = report.get("deployment")
    if deploy and "variants" in deploy:
        _write_csv(output / "deployment.csv", [{**_flat(r), **{f"esp32_{k}": v for k, v in r["esp32"].items()}}
                                               for r in deploy["variants"]])


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")


def write_figures(report, output):
    """PNG figures; returns their paths, or None when matplotlib is not installed."""
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.ticker import ScalarFormatter
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2})
    curves = report.get("curves")
    if curves and curves["rows"]:
        panels = (("validation", "score", "Validation score"), ("validation", "failure_rate", "Validation failure rate"),
                  ("validation", "slot_rmse_m", "Validation slot RMSE (m)"),
                  ("validation", "min_clearance_m", "Validation min clearance (m)"),
                  ("update", "reward", "Mean step reward (training)"), ("update", "bc_coef", "Imitation weight bc_coef"))
        figure, axes = plt.subplots(2, 3, figsize=(15, 8))
        for index, run in enumerate(curves["runs"]):
            color = COLORS[index % len(COLORS)]
            style = "--" if not run["used_imitation"] else "-"
            name = f"{run['group']} {run['run']}"
            for ax, (kind, key, title) in zip(axes.flat, panels):
                points = [(r["pipeline_steps"], r[key]) for r in curves["rows"] if r["group"] == run["group"]
                          and r["run"] == run["run"] and r["kind"] == kind and r[key] is not None]
                if points:
                    ax.plot(*zip(*points), style, color=color, label=name, marker="o" if kind == "validation" else None,
                            markersize=4)
                for zero in run["bc_zero"]:
                    ax.axvline(zero["pipeline_steps"], color=color, linestyle=":", linewidth=1)
            if run["best_pipeline_steps"] is not None:
                axes.flat[0].axvline(run["best_pipeline_steps"], color=color, linestyle="-.", linewidth=1)
        for ax, (_, _, title) in zip(axes.flat, panels):
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("PPO environment steps (stages end to end)", fontsize=8)
        axes.flat[0].legend(fontsize=8)
        figure.suptitle("Learning curves. Dotted: bc_coef reaches 0 in a stage (pure RL after it); dash-dot (score "
                        "panel): best.pt; dashed curves: no teacher", fontsize=11)
        figure.tight_layout()
        written.append(folder / "learning_curves.png")
        figure.savefig(written[-1], dpi=130)
        plt.close(figure)
    for key, column, title, xlabel in (("robustness", "level", "Sensing robustness (obstacle scenarios)",
                                        "Sensing level (x REALISTIC_SENSING)"),
                                       ("sizes", "drones", "Swarm-size generalisation (trained with 8)", "Drones")):
        part = report.get(key)
        if not part:
            continue
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        for index, label in enumerate(("learned", "baseline")):
            rows = [r for r in part["rows"] if r["controller"] == label]
            xs = [r[column] for r in rows]
            axes[0].plot(xs, [r["overall"]["success_rate"] for r in rows], "-o", color=COLORS[index], label=label)
            axes[1].plot(xs, [r["overall"]["mean_slot_rmse_m"] for r in rows], "-o", color=COLORS[index], label=label)
        for ax, ylabel in zip(axes, ("Episode success rate", "Mean slot RMSE (m)")):
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if column == "drones":
                ax.set_xscale("log", base=2)
                ax.set_xticks(sorted({r["drones"] for r in part["rows"]}))
                ax.get_xaxis().set_major_formatter(ScalarFormatter())
            else:
                ax.set_xticks(sorted({r["level"] for r in part["rows"]}))
            ax.legend(fontsize=8)
        axes[0].set_ylim(-0.02, 1.02)
        figure.suptitle(title)
        figure.tight_layout()
        written.append(folder / f"{'robustness' if key == 'robustness' else 'swarm_size'}.png")
        figure.savefig(written[-1], dpi=130)
        plt.close(figure)
    return written


# ---- entry point ----

def run_benchmark(models_dir="models", output=OUTPUT_DIR, checkpoint=None, noteacher_dir=None, seeds=20,
                  seed_start=TEST_SEED_START, scenarios=SHOWCASE_SCENARIOS, robust_scenarios=OBSTACLE_SCENARIOS,
                  levels=SENSING_LEVELS, sizes=SWARM_SIZES, size_scenarios=SIZE_SCENARIOS, parts=PARTS,
                  ablation=(), safety_filter=True, figures=True, workers=None):
    """Run the chosen parts and write benchmark.json, BENCHMARK.md, CSVs and (optionally) figures to `output`."""
    from datetime import datetime
    models_dir, output = Path(models_dir), Path(output)
    noteacher_dir = Path(noteacher_dir) if noteacher_dir else models_dir / NO_TEACHER_DIR.name
    checkpoint = Path(checkpoint) if checkpoint else default_model(models_dir)
    if checkpoint is None and set(parts) - {"curves", "seeds"}:
        raise ValueError(f"No trained model under {models_dir}/; train first or pass --checkpoint")
    if checkpoint is not None and not checkpoint.exists():
        raise ValueError(f"{checkpoint} does not exist")
    held_seeds = range(seed_start, seed_start + seeds)
    report = {"generated": datetime.now().isoformat(timespec="seconds"),
              "checkpoint": portable_path(checkpoint), "seeds": [held_seeds.start, held_seeds.stop - 1],
              "parts": list(parts), "noteacher": portable_path(noteacher_dir)}
    print(f"SwarmFlow benchmark -> {output}/ (cached units in {output / 'cache'} are reused)", flush=True)
    with Evaluator(output / "cache", workers) as evaluator:
        if "heldout" in parts:
            print("1. Held-out test", flush=True)
            report["heldout"] = heldout_part(evaluator, checkpoint, scenarios, held_seeds, safety_filter)
        if "seeds" in parts:
            print("2. Training seeds", flush=True)
            report["seed_stats"] = seeds_part(evaluator, models_dir, scenarios, held_seeds, "teacher warm start")
            report["seed_stats_noteacher"] = seeds_part(evaluator, noteacher_dir, scenarios, held_seeds, "no teacher")
        if "robustness" in parts:
            print("3. Sensing robustness", flush=True)
            report["robustness"] = robustness_part(evaluator, checkpoint, robust_scenarios, held_seeds, levels)
        if "sizes" in parts:
            print("4. Swarm sizes", flush=True)
            report["sizes"] = sizes_part(evaluator, checkpoint, size_scenarios, held_seeds, sizes)
        if ablation:
            print("7. Encoder ablation", flush=True)
            report["ablation"] = ablation_part(evaluator, [Path(p) for p in ablation], scenarios, held_seeds)
        report["units"] = {"fresh": evaluator.fresh, "reused": evaluator.reused}
    if "curves" in parts:
        report["curves"] = curves_part([("teacher warm start", models_dir), ("no teacher", noteacher_dir)])
    if "deployment" in parts:
        print("6. Deployment size", flush=True)
        report["deployment"] = deployment_part(checkpoint, output)
    write_csvs(report, output)
    figures_written = write_figures(report, output) if figures else []
    if figures_written is None:
        print("matplotlib is not installed, so no figures were drawn (install it with `uv sync --extra report` or "
              "`pip install matplotlib`); JSON, CSV and Markdown are complete.", flush=True)
    report["figures"] = [portable_path(p) for p in figures_written or []]
    write_json_atomic(output / "benchmark.json", report)
    write_text_atomic(output / "BENCHMARK.md", markdown(report))
    held = report.get("heldout")
    if held:
        for label, c in held["controllers"].items():
            o = c["overall"]
            print(f"  {label:20s} failures {o['failures']}/{o['episodes']}  recovered {o['recovered_within_5s']}/"
                  f"{o['events']}  all checks {'PASS' if o['passed'] else 'FAIL'}", flush=True)
    print(f"Benchmark written to {output / 'BENCHMARK.md'} ({report['units']['fresh']} units flown, "
          f"{report['units']['reused']} reused)", flush=True)
    return report
