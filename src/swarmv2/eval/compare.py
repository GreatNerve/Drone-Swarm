"""Side-by-side JSON and Markdown comparison of two evaluation reports."""
import json
from pathlib import Path

from ..io.files import read_json, write_json_atomic, write_text_atomic
from .metrics import EXTENDED_TELEMETRY, mean_ci95

COMPARE_KEYS = ("success", "slot_rmse_m", "min_clearance_m", *EXTENDED_TELEMETRY)
PAIRED_MEAN_KEYS = frozenset(("slot_rmse_m", *EXTENDED_TELEMETRY))


def _metric(row, key):
    value = row.get(key)
    if isinstance(value, dict):
        return value.get("rate", value.get("mean"))
    return value


def _interval(row, key):
    value = row.get(key)
    if not isinstance(value, dict):
        return None
    return {name: value.get(name) for name in ("rate", "mean", "low", "high", "n") if value.get(name) is not None}


def _fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_interval(interval, rate=False):
    if not interval:
        return "-"
    centre = interval.get("rate", interval.get("mean"))
    if centre is None:
        return "-"
    value = f"{centre:.1%}" if rate else f"{centre:.3f}"
    if interval.get("low") is None or interval.get("high") is None:
        return value
    bounds = (f"{interval['low']:.1%}, {interval['high']:.1%}" if rate
              else f"{interval['low']:.3f}, {interval['high']:.3f}")
    return f"{value} [{bounds}]"


def _episodes_by_seed(report, group):
    """Pair only unambiguous seed rows from the same scenario (and variant, when grouped)."""
    rows, repeated = {}, set()
    for row in report.get("episodes") or ():
        scenario, variant, seed = row.get("scenario"), row.get("variant"), row.get("seed")
        if seed is None or (group != scenario and group != f"{scenario}/{variant}"):
            continue
        if seed in rows:
            repeated.add(seed)
        rows[seed] = row
    return {seed: row for seed, row in rows.items() if seed not in repeated}


def _paired_mean_deltas(before, after, keys):
    matched = before.keys() & after.keys()
    result = {}
    for key in keys:
        diffs = [after[seed][key] - before[seed][key] for seed in matched
                 if before[seed].get(key) is not None and after[seed].get(key) is not None]
        stat = mean_ci95(diffs)
        if stat["n"]:
            result[key] = stat
    return result


def markdown(report):
    """Show each report's source intervals and the paired mean delta when available."""
    lines = ["# Evaluation comparison", "",
             f"- baseline: `{report['reports'][0]}`",
             f"- candidate: `{report['reports'][1]}`", ""]
    for scenario, metrics in report["summary"].items():
        lines += [f"## {scenario}", "",
                  "| Metric | Baseline (95% CI) | Candidate (95% CI) | Delta | Paired mean delta (95% CI) |",
                  "| --- | --- | --- | --- | --- |"]
        for key, pair in metrics.items():
            if key.startswith("delta_"):
                continue
            intervals = report.get("intervals", {}).get(scenario, {}).get(key, [None, None])
            baseline, candidate = (_fmt_interval(interval, key == "success") if interval else _fmt(value)
                                   for interval, value in zip(intervals, pair))
            delta = metrics.get(f"delta_{key}")
            sign = "+" if delta is not None and delta >= 0 else ""
            paired = report.get("paired_deltas", {}).get(scenario, {}).get(key)
            paired_text = f"{_fmt_interval(paired)} (n={paired['n']})" if paired else "-"
            lines.append(f"| {key} | {baseline} | {candidate} | "
                         f"{'-' if delta is None else sign + _fmt(delta)} | {paired_text} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def compare_reports(paths, output=None, keys=COMPARE_KEYS, markdown_path=None):
    paths = [Path(p) for p in paths]
    if len(paths) != 2:
        raise ValueError("compare requires exactly two report paths")
    loaded = []
    for path in paths:
        try:
            loaded.append(read_json(path))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}: {error}") from error
    left, right = (item.get("summary") or {} for item in loaded)
    summary, intervals, paired_deltas = {}, {}, {}
    for name in dict.fromkeys([*left, *right]):
        a, b = left.get(name, {}), right.get(name, {})
        entry, interval_entry = {}, {}
        for key in keys:
            pair = [_metric(a, key), _metric(b, key)]
            if pair == [None, None]:
                continue
            entry[key] = pair
            interval_entry[key] = [_interval(a, key), _interval(b, key)]
            if None not in pair:
                entry[f"delta_{key}"] = pair[1] - pair[0]
        summary[name] = entry
        intervals[name] = interval_entry
        before = _episodes_by_seed(loaded[0], name)
        after = _episodes_by_seed(loaded[1], name)
        mean_keys = (key for key in interval_entry if key in PAIRED_MEAN_KEYS)
        paired = _paired_mean_deltas(before, after, mean_keys)
        if paired:
            paired_deltas[name] = paired
    report = {"reports": [p.as_posix() for p in paths], "summary": summary, "intervals": intervals,
              "paired_deltas": paired_deltas}
    if output:
        write_json_atomic(output, report)
        markdown_path = Path(markdown_path) if markdown_path else Path(output).with_suffix(".md")
    if markdown_path:
        write_text_atomic(markdown_path, markdown(report))
    return report
