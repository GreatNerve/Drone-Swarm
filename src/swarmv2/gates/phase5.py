"""Phase 5 gate: ablation benchmark with reproducible JSON + Markdown (95% CIs)."""
from ..eval.benchmark_suite import main as benchmark_main


def main(argv=None):
    report = benchmark_main(argv)
    return 0 if all(c["passed"] for c in report.get("checks", [])) or "--smoke" in (argv or []) else 1


if __name__ == "__main__":
    raise SystemExit(main())
