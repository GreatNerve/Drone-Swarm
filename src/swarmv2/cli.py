import argparse
import sys

from .config import FORMATIONS, DemoConfig, ViewerConfig


def _safe_output():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


# Subcommands that hand their remaining arguments to a module's main(argv); `swarmv2 <name> --help` shows them.
PASSTHROUGH = {
    "train-bptt": ("swarmv2.train.train_bptt", "Phase 2 Stage A: BPTT warm-up of the ego policy and wind estimator"),
    "train-ppo": ("swarmv2.train.curriculum", "Phase 3 Stage B: Beta-PPO through the 4-stage curriculum (resumable)"),
    "gate1": ("swarmv2.gates.phase1", "Phase 1 exit gate: wind hover, terrain following, 1,024 envs"),
    "gate2": ("swarmv2.gates.phase2", "Phase 2 exit gate: STEADY hold, AGILE switch"),
    "gate3": ("swarmv2.gates.phase3", "Phase 3 exit gate: held-out completion, slot recovery, 16 drones"),
    "gate4": ("swarmv2.gates.phase4", "Phase 4 exit gate: shield, planner stalls, mixed-terrain mission"),
    "gate5": ("swarmv2.gates.phase5", "Phase 5 exit gate: ablation benchmark checks"),
    "benchmark": ("swarmv2.eval.benchmark_suite", "Phase 5 ablation benchmark (JSON + Markdown, 95%% CIs)"),
    "quantize": ("swarmv2.deploy.quantize", "Int8 actor: size, MACs, action error, latency"),
}


def main(argv=None):
    _safe_output()
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in PASSTHROUGH:
        import importlib
        code = importlib.import_module(PASSTHROUGH[argv[0]][0]).main(argv[1:])
        return code if isinstance(code, int) else 0
    parser = argparse.ArgumentParser(prog="swarmv2", description="Swarm-V2: 6-DoF terrain-aware drone swarm")
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("view", help="Open the 3D viewer")
    view.add_argument("--demo", action="store_true",
                      help="Phase 0 scene: a scripted tilted swarm over procedural terrain with mock reasoning "
                           "(no physics yet)")
    view.add_argument("--live", action="store_true",
                      help="Phase 1: stream SwarmEnv flown by the geometric baseline (rolling terrain, wind)")
    view.add_argument("--mission", action="store_true",
                      help="Stress mission (pop-ups, manoeuvring leader, radio delay/loss): baseline, or --policy")
    view.add_argument("--policy", help="SwarmNet checkpoint for --mission (default: geometric baseline)")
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
    for name, (_, text) in PASSTHROUGH.items():
        commands.add_parser(name, help=text)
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
        if args.mission:
            from .viewer.mission_scene import MissionScene
            from .viewer.server import serve
            seed = args.seed if args.seed != 1000 else 100000

            def mission(seed, drones, formation):
                return MissionScene(drones, seed, args.policy)

            serve(mission(seed, args.drones, args.formation), ViewerConfig(port=args.port),
                  open_browser=not args.no_browser, scene_factory=mission,
                  note="Mission: pop-up obstacles, manoeuvring leader, radio delay and loss.")
            return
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
