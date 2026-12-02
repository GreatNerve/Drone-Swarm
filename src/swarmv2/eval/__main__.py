"""CLI for evaluation report tooling."""
import argparse
from pathlib import Path

from .compare import compare_reports


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m swarmv2.eval")
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="compare two evaluation JSON reports")
    compare.add_argument("reports", nargs=2, metavar=("BASELINE", "CANDIDATE"))
    compare.add_argument("--output", type=Path, default=Path("comparison.json"))
    compare.add_argument("--markdown", type=Path, default=None)
    commands.add_parser("benchmark", add_help=False, help="run the frozen-seed benchmark matrix")
    args, extra = parser.parse_known_args(argv)
    if args.command == "benchmark":
        from .benchmark_suite import main as benchmark
        return benchmark(extra)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        report = compare_reports(args.reports, args.output, markdown_path=args.markdown or args.output.with_suffix(".md"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"wrote {args.output} and {Path(args.markdown or args.output.with_suffix('.md'))}")
    print(f"compared {len(report['summary'])} scenario(s)")


if __name__ == "__main__":
    main()
