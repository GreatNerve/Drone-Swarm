"""Fast, browser-free Phase 0 gate smoke test."""
from collections import Counter
from pathlib import Path
import time

import swarmv2
from .viewer.demo import DemoScene
from .viewer.scene import validate_frame


def run(seed=1000):
    started = time.perf_counter()
    scene = DemoScene(seed=seed)
    terrain = scene.terrain()
    frame = validate_frame(scene.frame(30.0))
    for moment in (0.0, 1.5, 12.0, 60.0, 120.0):
        validate_frame(scene.frame(moment))
    for _ in range(5):
        scene.frame(30.0)
    count = 100
    began = time.perf_counter()
    for index in range(count):
        scene.frame(30.0 + index * 0.033)
    frame_hz = count / (time.perf_counter() - began)
    trace = scene.trace(120.0)
    statuses = Counter(entry["decision"]["verifier_status"] for entry in trace)
    package = Path(swarmv2.__file__).parent
    legacy_imports = sum(
        "swarmflow" in line
        for path in package.rglob("*.py")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.lstrip().startswith(("import ", "from ")))
    checks = {
        "terrain heightfield": len(terrain["heights"]) == terrain["cells"],
        "fixed gate rendered": any(item["kind"] == "gate" for item in terrain["obstacles"]),
        "8 unit-quaternion drones": len(frame["drones"]) == 8,
        "raycast lines": len(frame["raycasts"]) == 32,
        "reasoning trace": statuses["OK"] > 0 and statuses["CLAMPED"] > 0 and statuses["FALLBACK"] > 0,
        "zero legacy imports": legacy_imports == 0,
    }
    print(f"scene seed: {seed}")
    print(f"terrain: {terrain['cells']}x{terrain['cells']} cells, {len(terrain['obstacles'])} obstacles")
    print(f"frame generation: {frame_hz:,.1f} frames/s (server-side; browser FPS is measured by make v2-view)")
    print("verifier statuses: " + ", ".join(f"{key}={value}" for key, value in sorted(statuses.items())))
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    elapsed = time.perf_counter() - started
    passed = all(checks.values())
    print(f"SMOKE {'PASS' if passed else 'FAIL'} in {elapsed:.2f}s")
    return passed
