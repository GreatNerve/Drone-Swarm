import argparse
from pathlib import Path
import sys

from .config import FORMATIONS, DemoConfig, ViewerConfig


def _safe_output():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _safe_output()
    parser = argparse.ArgumentParser(prog="swarmv2", description="Swarm-V2: 6-DoF terrain-aware drone swarm")
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("view", help="Open the 3D viewer")
    source = view.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true",
                        help="Scripted swarm over procedural terrain with mock reasoning")
    source.add_argument("--controller", choices=("baseline",),
                        help="Run the 6-DoF simulator with the classical geometric baseline")
    source.add_argument("--replay", type=Path, help="Play a recorded crosswind-hover run")
    view.add_argument("--port", type=int, default=ViewerConfig.port)
    view.add_argument("--seed", type=int, default=1000, help="Terrain and wind seed (default: validation seed 1000)")
    view.add_argument("--drones", type=int, default=DemoConfig.drones)
    view.add_argument("--formation", choices=FORMATIONS)
    view.add_argument("--terrain", choices=("rolling", "canyon", "pillars", "gates", "dynamic",
                                           "crosswind_hover", "stacked_hover"), default="rolling")
    view.add_argument("--no-browser", action="store_true")
    commands.add_parser("info", help="Show Python, PyTorch and the compute device")
    commands.add_parser("smoke", help="Run the browser-free Phase 0 gate smoke test")
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            from . import PHASE, __version__
            from .device import describe
            print(f"swarmv2 {__version__} (phase {PHASE})\n{describe()}")
            return
        if args.command == "smoke":
            from .smoke import run
            raise SystemExit(0 if run() else 1)
        from .viewer.server import serve
        if args.controller:
            from .viewer.sim_scene import SimulationScene
            scene = SimulationScene(DemoConfig(drones=args.drones), seed=args.seed,
                                    terrain_kind=args.terrain, formation=args.formation)
        elif args.replay is not None:
            from .viewer.replay import HoverReplay
            scene = HoverReplay(args.replay)
        else:
            from .viewer.demo import DemoScene
            scene = DemoScene(DemoConfig(drones=args.drones, formation=args.formation or DemoConfig.formation),
                              seed=args.seed)
        serve(scene, ViewerConfig(port=args.port), open_browser=not args.no_browser)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        raise SystemExit(130)
