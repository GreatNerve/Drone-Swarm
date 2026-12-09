# SwarmFlow

All training methods, runs and test results so far: [TRAINING_RESULTS.md](TRAINING_RESULTS.md). Best model: `models/practice-close/best.pt`.

An independent reinforcement-learning environment for a drone swarm that follows a reference target, makes room for obstacles, and recovers the **same assigned formation slots** afterward.

Start with the [research and execution plan](docs/research-plan.md). It connects six primary research sources to concrete design decisions and distinguishes established results from hypotheses. The main recommendation is to learn swarm motion above a stable flight controller and study formation recovery explicitly.

## Setup and run

SwarmFlow runs locally on Python 3.12. From the project directory, install the environment and development dependencies:

```sh
make install        # uv sync --python 3.12 --extra dev --cache-dir .uv-cache
```

Start the interactive viewer with:

```sh
make run
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765). Under **Mission → Controller**, choose the current best trained model, a dated previous run, the hand-coded predictive baseline, or the slot-only controller. **Run**, **Reset**, and **Watch test** use that choice. Each model date is labeled by its source (training, commit, or file modification). The viewer starts with the showcase winner when available, then looks for the best stage checkpoint, and otherwise starts with the baseline.

**To train the model yourself, follow [guide.md](guide.md)**; the whole curriculum is one command:

```sh
make training                      # stage 1 -> 2 -> 3 (about 4 h), the held-out showcase test, then quantization
make run train                     # the same, with the viewer open: live progress, then the best model
make status                        # where training stands; Ctrl+C any time, the same command continues exactly
make run                           # viewer with the best model and its "Did the model learn correctly?" panel
```

Training can be stopped with Ctrl+C and continued with the same command as often as you like (train an hour, test, train another hour), works the same on macOS, Windows and Linux, and keeps the computer awake by itself. After training, `models/showcase/quantized/` holds fp32 / fp16 / int8 copies of the model with an accuracy and size report (`make quantize` to rebuild with other presets). The showcase also reports the model behind an optional safety filter, separately from the policy alone. See [guide.md](guide.md) sections 2, 4 and 5.

### Full-day run without a teacher (NVIDIA GPU)

**1. Install** (the last line must print `True`)

```sh
git checkout swarmv2-phase0
git pull
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[dev]"
python -c "import torch; print(torch.cuda.is_available())"
```

At the start of a new run the program measures the GPU (about 15 seconds) and picks how many flights to practise at once, so a bigger GPU is used fully. Set it by hand with `--envs`. Run length is counted in learning updates, so it means the same on any machine.

**2. Try both versions first** (300 updates each)

```sh
python -m swarmflow practice --device cuda --updates 300 --output models/trial-new
python -m swarmflow practice --device cuda --updates 300 --no-slot-features --output models/trial-old
```

Compare the last `[eval] steps ... score` line of each. Keep the version with the higher score; a difference under about 0.003 can be luck. If neither is above 0.944 (about where earlier models got stuck), do not start the full run: it would probably stay stuck at the same level.

**3. Full run** (add `--no-slot-features` if trial-old won)

```sh
python -m swarmflow practice --device cuda --output models/fullday
```

It does 4,000 updates. Choose another length with `--updates` on the first start; length and number of flights cannot be changed later. Ctrl+C saves, and the same command continues. Every 200 updates it prints a score; the best model is kept in `models/fullday/best.pt`. Always use a new folder for a new run. If the score is below 0.90 after 400 updates, stop.

Or let one command train, log to `models/fullday.log` and test the best model at the end (on Windows without make: `.\make practice models/fullday`): `make practice OUT=models/fullday`. Follow it from another terminal with `make practice-log OUT=models/fullday`.

**4. Finish with closer dodging** (after the full run; keep it only if it crashes no more than before)

```sh
python -m swarmflow practice --device cuda --close --resume models/fullday/best.pt --lr 0.0004 --updates 1000 --output models/fullday-close
```

`--close` shrinks the safety distances used in practice, so drones stay nearer their places. Test both models, also with noisy sensors.

**5. Test the model**

```sh
python -m swarmflow showcase models/fullday                                            # new flights, against the controller
python -m swarmflow.stress controller models/fullday/best.pt --seeds 12                # 22 hard situations
python -m swarmflow.stress controller models/fullday/best.pt --seeds 12 --safety-filter
```

Optional: `--blame-recent` (not yet proven) blames a crash mostly on the last moves.

[training.md](training.md) explains the training method, the code, and why the earlier 2–5 minute runs did not learn. Use `make help` to list all commands. Extra baseline eval targets: `eval-heldout` (seeds 100000+), `eval-noisy`, `eval-dense`.

## Run the interactive laboratory

On this Mac, double-click **[Launch SwarmFlow.command](Launch%20SwarmFlow.command)**. It opens the browser and starts the server, or reuses it if already running. Click **Repeat flights** for a continuous demonstration. Keep the launcher's Terminal window open; Control+C stops a server it started. Local demos work without internet after the Python environment is installed.

The launcher works from this folder even if it is moved. On a new Mac, install [uv](https://docs.astral.sh/uv/getting-started/installation/) first; the launcher will create the Python environment on first use. That initial setup requires internet. Logs are saved to `runs/local-demo.log`.

The launcher starts the same viewer as `make run`: with a trained model under `models/` it opens in **learned checkpoint** mode, otherwise in **predictive baseline** mode. It reuses a SwarmFlow viewer that is already running. Check **Active controller** to see which one is flying, and use the **Controller** menu to switch.

From this `neww` directory:

```sh
uv sync --python 3.12 --extra dev --cache-dir .uv-cache
.venv/bin/python -m swarmflow view
```

Open **http://127.0.0.1:8765**. Choose a scenario and press **Start flight**. During a flight, press **Send a crossing object** or **Send from ahead**. Adjust object speed/radius, drag to orbit, switch to top view, and save a PNG. Change scenario, drone count or seed, then press **Reset**. The default episode is 24 simulated seconds; use `view --duration 60` for a longer interactive session.

When a test finishes or fails, click **Run again** to reset and start the selected scenario in one click. **Repeat flights** starts flying immediately and automatically starts another episode whenever the current test ends. **Pause flight** stops the motion and turns repetition off. **Reset** resets the scene without starting it.

The **predictive classical baseline** is always available as the reference for evaluating RL. The learned policy is the trained network from `models/showcase/best.pt` (or `--checkpoint`). Failure ends the flight; there is no hidden position correction or collision-avoidance wrapper around a learned policy.

## What is implemented

- PettingZoo parallel environment with Gymnasium spaces and simultaneous 3D velocity commands.
- Fixed target-relative slot identity, finite controller response, acceleration/speed command limits, and collision checks over every integration segment.
- Local masked neighbor/obstacle observations, configurable sensor range, position noise and observation dropout.
- Nine scenarios: hold, follow, crossing, head-on, repeated crossings, static spheres, a dense sphere cluster, smooth target turns, and wind gusts.
- Live object injection, 3D browser visualization, individual slot markers, trails and telemetry.
- A sampled predictive baseline, a no-avoidance ablation, and a shared neural policy with masked set encoders.
- Behavior-cloning warm start with DAgger, clipped parameter-sharing PPO with a separate critic, 8 parallel environments, reward scaling, a three-stage curriculum, best-checkpoint selection on validation seeds, resumable training, and a held-out showcase test. See [training.md](training.md).
- Per-episode collision/failure, minimum surface clearance, slot and centroid RMSE, command smoothness, and per-event recovery measurements. Evaluation reports include success rate and slot-RMSE confidence intervals; `python -m swarmflow compare a.json b.json` diffs two reports.

This first environment models **stabilized translational flight**, not full rotor/attitude physics. Drone tilt in the viewer is illustrative. There is no downwash, motor model, camera perception, physical contact response or hardware flight validation. The plan specifies a later PyBullet validation stage.

## Research conclusions

The papers led to a scoped benchmark rather than a claim of a new flight-control method. The evidence supports shared local policies, permutation-invariant neighbor representations, PPO as a reasonable cooperative-learning baseline, predictive relative-motion reasoning, and explicit formation-recovery measurements. It does not support claiming formal safety, dense-obstacle generalization, physical-flight validity or a qualified learned policy from the current development runs.

Accordingly, the project first learns velocity-level swarm movement above a stabilized flight model, keeps persistent target-relative slot identities, compares against a visible predictive controller, and measures collision, clearance, formation error and recovery separately. Full multirotor physics and hardware validation remain future experiments. Dense sphere clusters and optional rangefinder hits are in the environment; full-height mesh walls are not. The complete paper-by-paper rationale and implementation status are documented in [sofar.md](sofar.md).

## Evaluate and test

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m swarmflow eval --seeds 3 --output runs/baseline.json
.venv/bin/python -m swarmflow eval --policy slot --scenarios crossing head_on double_crossing multi_crossing --seeds 3 --output runs/no-avoidance.json
.venv/bin/python -m swarmflow eval --drones 16 --scenarios crossing head_on --seeds 2 --seed-start 2000 --output runs/scaling-16.json
```

Use `--trace` to save trajectory snapshots alongside the JSON report. Seeds 1000–1999 are development validation seeds; 2000–2001 have also been used for the included scaling check. Reserve seeds **100000+** for an untouched final test set. Training episode generation uses 0–999; the CLI training seed controls network initialization, task selection and episode sampling.

Initial measured results: **24/24 nominal eight-drone baseline episodes completed without collision**, with all 12 encountered recovery events completed; the no-avoidance controller collided in 9/9 obstacle trials. Four additional 16-drone trials also completed without collision. These small development checks do not establish a general collision-free guarantee. See [validation details and limitations](docs/validation.md).

## Train RL

Step-by-step commands are in **[guide.md](guide.md)**; the method, the code walkthrough and the research behind each choice are in **[training.md](training.md)**.

```sh
make test                          # unit tests
make train-smoke                   # about 1 min; checks the machinery only, not the task
make training                      # full curriculum for seed 0, then models/showcase (re-run to continue after a stop)
make run train                     # the same with the live viewer (python -m swarmflow pipeline --view)
make train-full-multi              # seeds 0 1 2; the showcase keeps the best seed
make train-stage1                  # or one stage at a time (train-stage2, train-stage3, continue-stageN, eval-stageN)
make showcase                      # choose the best run, test it on held-out seeds, store it in models/showcase
python -m swarmflow practice       # no teacher, GPU simulator; then: python -m swarmflow showcase models/practice-seed0
```

Each stage writes `models/stageN-seedS/` with `best.pt` (best validated checkpoint), `latest.pt` (for continuing), logs and settings; the next stage starts from the previous stage's `best.pt`. PPO's reported `steps` count environment advances summed over the 8 parallel environments; multiply by the drone count for agent transitions. Default training is **parameter-sharing IPPO with a separate local critic**; use `--critic central` for a MAPPO-style value head and `--failure-reset` for pre-collision restores. Checkpoints from before this pipeline (`swarmflow-v1/v2` in `runs/`) can still be viewed but not resumed.

## Swarm-V2 (in progress)

`src/swarmv2/` is the next-generation rebuild described in `no-push/plan.md`: a batched PyTorch 6-DoF simulator with terrain, wind and downwash, a mode-conditioned attention policy, a toggleable safety shield and an asynchronous reasoning layer, built phase by phase behind measured exit gates. `src/swarmflow/` (everything above) stays unchanged as the v1 baseline; v2 never imports it.

Run book (each step resumes where it stopped; Ctrl+C saves first):

```sh
make v2-preflight      # all v2 tests, every gate --smoke, tiny train-bptt / train-ppo runs with resume (runs/v2/smoke)
make v2-gate1          # Phase 1: geometric baseline hover in wind, terrain following, 1,024 worlds
make v2-train-bptt     # Phase 2 Stage A: BPTT ego policy + wind estimator -> runs/v2/phase2/bptt.pt
make v2-gate2          # STEADY hold and AGILE switch of that checkpoint
make v2-train          # Phase 3 Stage B: 4-stage Beta-PPO curriculum, warm-started from bptt.pt -> models/v2/curriculum
make v2-gate3 v2-gate4 # held-out swarm gate; shield / planner / mission gate flying stage4/best.pt
make v2-benchmark      # Phase 5: ablation (incl. full_int8) on seeds 100000+ -> runs/phase5/benchmark.{json,md} (v2-gate5 checks)
make v2-train-rl-only  # comparison: PPO without the BPTT policy warm start -> models/v2/curriculum_rl_only
make v2-quantize       # int8 actor: size, MACs per drone step, action error vs fp32 -> runs/v2/quant/report.json
```

Stress and scaling benchmarks (add `--checkpoint` for the RL-only model):

```sh
python -m swarmv2 benchmark --popups 1 --leader 1 --comms 5,0.25,0.1,0.1 --out runs/phase5/stress
python -m swarmv2 benchmark --drones 16 --out runs/phase5/d16   # and --drones 32
```

Training realism (curriculum stages 2-4): neighbour radio with delay, packet loss and GPS noise; motor thrust spread and noise; sudden pop-up obstacle pairs and a manoeuvring leader (stages 3-4).

`python -m swarmv2 <command> --help` lists the options of train-bptt, train-ppo, gate1..gate5 and benchmark; `python -m swarmv2 view --live` streams the simulator flown by the baseline, and `python -m swarmv2 view --mission [--policy models/v2/curriculum/stage4/best.pt]` the stress mission.

## Files

- `src/swarmflow/env.py`, `scenarios.py`, `config.py`: environment, scenarios and experiment contract.
- `src/swarmflow/baseline.py`: predictive and slot-only controllers.
- `src/swarmflow/policy.py`, `train.py`, `evaluate.py`: learning and measurement.
- `src/swarmflow/gpusim.py`, `gradtrain.py`: batched GPU simulator and teacher-free training through it (`practice`).
- `src/swarmflow/curriculum.py`: training stages, the resumable pipeline, and the showcase (best model + held-out test).
- `src/swarmflow/shield.py`, `quantize.py`: the optional safety filter and the post-training quantization.
- `src/swarmflow/files.py`, `awake.py`: crash-safe checkpoint and log files on every OS, and keeping the computer awake.
- `src/swarmflow/server.py`, `web/`: local interactive viewer; no JavaScript build system or external CDN required.
- `tests/`: behavior and algorithm regression checks.
- `guide.md`, `training.md`: how to train, and how the training works.
- `docs/research-plan.md`, `docs/implementation.md`, `docs/validation.md`: sources, specification, and evidence.
- `sofar.md`: current research conclusions and paper-to-feature implementation map.
- `models/`: trained stages (`stageN-seedS/`) and the selected model (`showcase/`).
- `runs/`: evaluation reports, test-suite outputs and older checkpoints.

The environment and all project artifacts live here in `neww`. No code or assets are imported from the earlier project or the reference repository.
