import argparse
import sys

from .config import FORMATIONS, DemoConfig, ViewerConfig


def _safe_output():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def _gate1(args):
    import json
    from pathlib import Path
    from .gates import phase1
    result = phase1.run(args.smoke, args.device)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    for name in ("hover_wind", "follow_terrain", "parallel_1024"):
        print(f"{'PASS' if result[name]['pass'] else 'FAIL'} {name}")
    print(f"{'PASS' if result['pass'] else 'FAIL'} gate1{' (smoke)' if args.smoke else ''}")
    if not result["pass"]:
        raise SystemExit(1)


def main(argv=None):
    _safe_output()
    parser = argparse.ArgumentParser(prog="swarmv2", description="Swarm-V2: 6-DoF terrain-aware drone swarm")
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("view", help="Open the 3D viewer")
    view.add_argument("--demo", action="store_true",
                      help="Phase 0 scene: a scripted tilted swarm over procedural terrain with mock reasoning "
                           "(no physics yet)")
    view.add_argument("--live", action="store_true",
                      help="Phase 1: stream SwarmEnv flown by the geometric baseline (rolling terrain, wind)")
    view.add_argument("--port", type=int, default=ViewerConfig.port)
    view.add_argument("--seed", type=int, default=1000, help="Terrain and wind seed (default: validation seed 1000)")
    view.add_argument("--drones", type=int, default=DemoConfig.drones)
    view.add_argument("--formation", choices=FORMATIONS, default=DemoConfig.formation)
    view.add_argument("--no-browser", action="store_true")
    commands.add_parser("info", help="Show Python, PyTorch and the compute device")
    bench = commands.add_parser("bench", help="Env throughput at 1,024 worlds x 8 drones (CPU, and CUDA if present)")
    bench.add_argument("--worlds", type=int, default=1024)
    bench.add_argument("--drones", type=int, default=8)
    bench.add_argument("--steps", type=int, default=30)
    gate1 = commands.add_parser("gate1", help="Phase 1 exit gate: wind hover, terrain following, 1,024 envs")
    gate1.add_argument("--smoke", action="store_true", help="Shorter runs and fewer worlds")
    gate1.add_argument("--device", default="cpu")
    gate1.add_argument("--out", help="Also write the JSON result to this path")
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            from . import PHASE, __version__
            from .device import describe
            print(f"swarmv2 {__version__} (phase {PHASE})\n{describe()}")
            return
        if args.command == "bench":
            import json
            from .bench import run
            for row in run(args.worlds, args.drones, args.steps):
                print(json.dumps(row))
            return
        if args.command == "gate1":
            return _gate1(args)
        if args.live:
            from .viewer.live import LiveScene
            from .viewer.server import serve

            def factory(seed, drones, formation):
                return LiveScene(DemoConfig(drones=drones, formation=formation), seed=seed)

            serve(factory(args.seed, args.drones, args.formation), ViewerConfig(port=args.port),
                  open_browser=not args.no_browser, scene_factory=factory,
                  note="Live: SwarmEnv physics flown by the geometric baseline.")
            return
        if not args.demo:
            parser.error("choose `swarmv2 view --demo` (scripted) or `swarmv2 view --live` (simulator)")
        from .viewer.demo import DemoScene
        from .viewer.server import serve
        scene = DemoScene(DemoConfig(drones=args.drones, formation=args.formation), seed=args.seed)
        serve(scene, ViewerConfig(port=args.port), open_browser=not args.no_browser)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        raise SystemExit(130)
