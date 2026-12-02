# SWARM-V2 phase gates

## Phase 0 — PASSED (2026-12-02)

Verified on the `swarmv2-phase0` working tree in the `Drone-Swarm` checkout, based on commit
`2603bce8a505bf52f22ed2511bc1b8e044e1cd39`. The Phase 0 changes are local. Hardware was an Apple M4
MacBook Air with 16 GB RAM. The project environment used Python 3.12.13 and PyTorch 2.14.0.

### Files

- `src/swarmv2/types.py` and `src/swarmv2/seeds.py` define the viewer, directive and seed contracts.
- `src/swarmv2/viewer/{demo,scene,server}.py` and `viewer/web/app.js` serve and render the demo.
- `src/swarmv2/eval/{__main__,compare,metrics}.py` implement the comparison CLI and interval calculations.
- `src/swarmv2/io/__init__.py` removes a docstring match from the isolation scan.
- `Makefile` exposes `v2-test`, `v2-view` and `v2-smoke`. The default `v2-test` scope is the Phase 0 suite.
- `tests/v2/test_{phase0,scaffold,scene,viewer_api,metrics}.py` cover the contracts, viewer and reports.

### Exit gates

- [x] Isolation. Zero matches for `rg -n 'from swarmflow|import swarmflow' src/swarmv2/`. Exit status 1 indicated no matches.
- [x] Schema and metric tests. Seven of seven tests passed. The full Phase 0 suite passed all 31 tests, including the localhost API tests.
- [x] Browser render. Native Chrome displayed 60 FPS in sampled HUD windows with the eight-drone scene,
  the 81 × 81 heightfield, canyon, pillars, gate, wind arrows, raycasts and live mock rationale. The FPS
  value comes from the viewer's render loop. Visual inspection and the pose tests verified quaternion
  attitude rendering. Both overlays could be toggled. Reset returned the paused scene to running
  with the Pause button restored.
- [x] Eval comparison. `python -m swarmv2.eval compare a.json b.json` wrote valid JSON and Markdown. The
  synthetic fixture used validation seeds, including one unmatched row per report. The matched seeds
  produced the expected RMSE delta and 95% interval.

### Verification output

```text
.venv/bin/python -m pytest tests/v2/test_phase0.py -q
.......                                                                  [100%]
7 passed in 0.25s

.venv/bin/python -m pytest -q tests/v2/test_phase0.py tests/v2/test_scaffold.py tests/v2/test_scene.py tests/v2/test_viewer_api.py tests/v2/test_metrics.py
...............................                                          [100%]
31 passed in 4.32s

.venv/bin/python -m swarmv2 smoke
scene seed: 1000
terrain: 81x81 cells, 15 obstacles
frame generation: 732.5 frames/s (server-side; browser FPS is measured by make v2-view)
verifier statuses: CLAMPED=10, FALLBACK=7, OK=64
[PASS] terrain heightfield
[PASS] fixed gate rendered
[PASS] 8 unit-quaternion drones
[PASS] raycast lines
[PASS] reasoning trace
[PASS] zero legacy imports
SMOKE PASS in 0.19s

.venv/bin/python -m swarmv2 view --demo --no-browser
Swarm-V2 viewer: http://127.0.0.1:8770/  (Ctrl+C to stop)
Phase 0 demo: scripted poses, no physics; the frame schema is the one the simulator uses.

wrote comparison.json and comparison.md
compared 1 scenario(s)
canyon paired slot_rmse_m: mean=-0.115 CI95=[-0.150, -0.080] n=2
JSON parsed and Markdown delta report verified

.venv/bin/python -m swarmv2 info
swarmv2 0.0.1 (phase 0)
python 3.12.13 on Darwin arm64
torch 2.14.0 (CUDA build: none)
cuda available: False
mps available: True
auto device: mps
```

### Locked interfaces

- Viewer schema 2. Positions use metres in a z-up world frame. Unit Hamilton quaternions (w, x, y, z)
  rotate body axes into that world frame. Terrain is fetched on viewer load and reset.
- Training seeds are 0–999, validation seeds are 1000–1999, scaling seeds are 2000–2999 and frozen benchmark
  seeds are 100000–100099. The Phase 0 runs used no frozen benchmark worlds.
- Mean metrics and matched-seed mean deltas use a deterministic percentile bootstrap. Absolute
  completion rates use Wilson intervals. Paired mean deltas report the contributing seed count.
- Layer 1 will use batched PyTorch with a CPU reference and an MPS performance target on this Mac.

### Review boundary

The demo uses scripted poses and mock Layer 3 decisions. The existing prototype physics, controller,
training, shield and benchmark code are pending their phase gates. Phase 1 begins after Phase 0 review.

## Phase 1 in progress — Crosswind hover replay (2026-12-02)

The SE(3) baseline flew ten single-drone hover episodes with seeded starting positions and terrain.
Each ran for 10 s at 50 Hz control and 250 Hz physics on the PyTorch CPU path. The controller received
the true steady +Y wind vector at 8 m/s for feed-forward. The initial drone heading was +X. Position
RMSE uses all 500 post-step states, including the startup transient.

```text
.venv/bin/python -m swarmv2.eval.hover
seed=1000 survived=True hover_rmse_m=0.02566 min_terrain_clearance_m=2.8178
seed=1001 survived=True hover_rmse_m=0.01654 min_terrain_clearance_m=2.7793
seed=1002 survived=True hover_rmse_m=0.02181 min_terrain_clearance_m=2.8184
seed=1003 survived=True hover_rmse_m=0.02011 min_terrain_clearance_m=2.8191
seed=1004 survived=True hover_rmse_m=0.02288 min_terrain_clearance_m=2.7801
seed=1005 survived=True hover_rmse_m=0.03604 min_terrain_clearance_m=2.7762
seed=1006 survived=True hover_rmse_m=0.02635 min_terrain_clearance_m=2.7990
seed=1007 survived=True hover_rmse_m=0.03345 min_terrain_clearance_m=2.8183
seed=1008 survived=True hover_rmse_m=0.03283 min_terrain_clearance_m=2.7926
seed=1009 survived=True hover_rmse_m=0.02560 min_terrain_clearance_m=2.7716
Crosswind hover PASS (10.0 s, 8.0 m/s along +Y, RMSE limit 0.20 m per seed)
replay seed=1000 samples=501 peak_motor_n=2.5305 peak_tilt_deg=11.70
wrote results/v2/crosswind_hover.json
Second run matches the saved replay byte for byte
34 passed in 5.84s
```

Chrome played the recorded trajectory, held on its final sample, and restarted from the beginning on
Reset. The HUD displayed 8.0 m/s wind, attitude, position error, terrain clearance, collective and all
four motor thrusts.

```sh
.venv/bin/python -m swarmv2 view --replay results/v2/crosswind_hover.json
```

The viewer and baseline evaluation now use the shared PyTorch plant. The saved seven-course baseline
matrix covers 70 eight-drone runs on validation seeds 1000–1009, all passing. The worst rolling-hills
tracking RMSE was 0.1214 m and the worst eight-drone crosswind hover RMSE was 0.0299 m. The physics,
sensor and autograd suite passed 17 tests. Live browser inspection of the shared-plant crosswind
course remains pending for the Phase 1 review.

## Single-drone training setup (2026-12-02)

`make train-ego` runs the differentiable warm-up and then single-drone Beta-PPO. Both stages save model
and optimizer state after each completed update. `make v2-train-smoke` verified warm-start and
resume on CPU with two temporary updates per stage. Phase 2 flight metrics require a training run
and validation before the swarm curriculum can be evaluated.

## Eight-drone training setup (2026-12-02)

`make train` warm-starts swarm PPO from the single-drone checkpoint and saves model, optimizer,
active mission, and wind-observation history together. All seven training missions use the same
reference, simulator, obstacle paths, and collision checks as `make eval-swarm` and the learned
viewer. The final stage includes a combined canyon, hills, pillars, gates, and moving traffic
course.

All 77 V2 tests passed. A temporary run using the saved single-drone PPO checkpoint completed
one update in each of the four stages with eight parallel worlds. The smoke test also resumed the
same mixed mission at the saved tick. The two-update smoke checkpoint produced a validation
report and completed zero of three traffic flights.

### Full run and moving-traffic validation

The seed-0 checkpoint completed 960 PPO updates across all four stages. It completed 12 of 12 flights
on rolling hills, pillars, canyon and gates on validation seeds 1000–1002. It completed zero of 36
head-on, crossing and mixed flights on seeds 1000–1011. Replays of seeds 1000 and 1003 showed the
lead drone colliding with the first sphere about 0.10–0.24 s before the scheduled intercept in all
six flights. The learned validation reports are in `models/v2/seed-0/`.

The geometric baseline plans a lateral pass for head-on traffic and a climb for crossing traffic
using the simulator's scripted trajectories. It completed all 36 traffic flights on the same seeds,
with 192 of 192 required gate crossings and 48 of 48 encounter recoveries. The minimum course and
peer clearances were 0.256 m and 1.021 m. The report is
`models/v2/seed-0/swarm-baseline-traffic-validation.json`.

Two imitation trials trained a traffic-conditioned action correction for the saved PPO actor using
geometric controller labels on training seeds 31–35 and 41–43. The second trial added labels on
states visited by the first learner. Each completed zero of nine traffic flights on validation
seeds 1000–1002. The direct-control checkpoint's traffic-avoidance gate remains open.

### Learned slot-offset planner

The observation-based teacher passed one full flight of each traffic course on seed 1000. The
planner learned lateral and vertical offset magnitudes from 30,551 labels across eight training
seeds and two worlds per course. The geometric controller tracks those offsets. The simulator
provides idealized traffic tracks within 12 m and wind for the geometric controller.

The planner completed all 36 regression flights on seeds 1000–1011 and all 30 fresh flights on
seeds 1012–1021. Across both groups it recovered after 88 of 88 encounters and made 352 of 352
required gate crossings. On the fresh seeds the minimum course clearance was 0.292 m and the
longest measured recovery was 1.32 s. The scripted baseline passed the same 30 fresh flights
with 0.215 m minimum course clearance and a 1.22 s longest recovery. Reports are
`traffic-planner-regression.json`, `traffic-planner-validation.json` and
`traffic-baseline-validation.json` under `models/v2/seed-0/`.

The live injection pilot added head-on traffic at 3 s, a left-side crossing at 10 s and a
right-side crossing at 20 s on rolling terrain. The last injection extended the flight from
22 s to 31 s. The viewer recording was replayed during training on four training seeds with
two worlds each. That planner finished all three recorded replays on validation seeds 1022–1024
and recovered after all nine encounters. The recording, checkpoint, and report are
`traffic-injection-pilot.json`, `traffic-injection-pilot.pt`, and
`traffic-injection-pilot-validation.json` under `models/v2/seed-0/`.
