# SwarmFlow

## Swarm-V2 quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root:

```sh
make install       # Set up Python 3.12 and project dependencies
make train         # Train the eight-drone 6-DoF swarm with Beta-PPO
make run           # Fly the saved checkpoint at http://127.0.0.1:8770
make eval-swarm    # Evaluate learned flights on validation seeds
```

`make train` uses the single-drone PPO checkpoint in `models/v2/seed-0/ppo.pt` to initialize the swarm actor and wind estimator. If the checkpoint is missing, Make runs the single-drone warm-up and PPO first. `make train-ego` runs those single-drone stages on their own.

The swarm learns to follow a moving reference and keep its eight assigned slots. The curriculum starts on hills, adds pillar fields and gates, then adds canyon routes, head-on objects, and crossing traffic. Its final stage includes a single mission combining hills, a canyon, pillars, gates, head-on traffic, crossing traffic, and wind. Earlier courses stay in the rotation. Training includes downwash and detects terrain, obstacle, and peer collisions between control samples.

The trainer writes `models/v2/seed-0/swarm.pt` after each update. Run `make train` again with the same settings after Ctrl+C to continue from that update, including an active mission. The defaults are eight parallel worlds and 240 updates per stage. Set `SEED=1` for another run, `V2_DEVICE=cuda` on a CUDA machine, or `V2_THREADS=4` to change the CPU thread count. `V2_SWARM_UPDATES` changes the per-stage budget. Increasing it after all stages complete extends the final stage.

`make run` loads the swarm checkpoint if it exists and uses the geometric baseline otherwise. Restart `make run` after the first checkpoint is written. In learned mode, use Reset to load the most recent saved checkpoint. Set `V2_SCENARIO` to `rolling`, `pillars`, `canyon`, `gates`, `head_on`, `crossing`, or `mixed` to choose a flight. `make eval-swarm` writes `swarm-validation.json` next to the checkpoint on validation seeds 1000–1002. It reports route completion, tracking error, clearance, gate crossings, and formation recovery after encounters.

```sh
make run V2_SCENARIO=mixed
make eval-swarm V2_EVAL_ARGS='--cases head_on crossing mixed --seeds 1000 1001 1002'
make eval-swarm V2_EVAL_ARGS='--controller baseline --cases head_on crossing mixed'
make v2-train-smoke  # Exercise training and resume with temporary checkpoints
make v2-test         # Run the Swarm-V2 tests
```

The geometric baseline uses the scripted traffic trajectories to plan bypasses. Use
`make v2-view-baseline V2_VIEW_ARGS='--terrain mixed'` to watch it fly the combined course. Its
evaluation uses the same mission, gate checks, and formation recovery metrics as the neural policy.

See [PROGRESS.md](PROGRESS.md) for the measured baseline and phase-gate status.

### Learned traffic planner

```sh
make train-traffic  # Train a slot-offset planner from geometric demonstrations
make eval-traffic   # Fly head-on, crossing and mixed validation courses
make view-traffic   # Open the learned planner on the mixed course
```

In the viewer, choose **Head-on**, **Crossing from left**, or **Crossing from right** under
**Inject traffic** and click **Add object**. You can inject while flying or paused. Use
`make view-traffic V2_SCENARIO=rolling` for a course with no scheduled traffic. Click
**Save for training** to download the injection timings from the current flight.
A late injection extends the flight at the final formation slots so the traffic can pass.

```sh
make train-traffic V2_TRAFFIC_CHECKPOINT=models/v2/seed-0/traffic-custom.pt \
  V2_TRAFFIC_TRAIN_ARGS='--injections "/path/to/traffic-rolling-1000.json"'
make eval-traffic V2_TRAFFIC_CHECKPOINT=models/v2/seed-0/traffic-custom.pt \
  V2_EVAL_ARGS='--injections "/path/to/traffic-rolling-1000.json"'
make view-traffic V2_TRAFFIC_CHECKPOINT=models/v2/seed-0/traffic-custom.pt
```

Training replays the recording's course, formation, traffic directions and insertion times on
training terrain and wind seeds. Evaluation replays the same timings on validation seeds. The
planner uses simulated traffic tracks within 12 m and the geometric controller tracks its offsets.

## SwarmFlow v1

An independent reinforcement-learning environment for a drone swarm that follows a reference target, makes room for obstacles, and recovers the **same assigned formation slots** afterward.

Start with the [research and execution plan](docs/research-plan.md). It connects six primary research sources to concrete design decisions and distinguishes established results from hypotheses. The main recommendation is to learn swarm motion above a stable flight controller and study formation recovery explicitly.

## Setup and run

SwarmFlow runs locally on Python 3.12. From the project directory, install the environment and development dependencies:

```sh
make install        # uv sync --python 3.12 --extra dev --cache-dir .uv-cache
```

Start the interactive viewer with:

```sh
make v1-run
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765). The viewer automatically loads the trained model in `models/showcase/best.pt` when it exists; otherwise it runs the predictive classical baseline. The **Controller** menu switches between the learned policy, the baseline and the slot-only ablation.

**To train the model yourself, follow [guide.md](guide.md)**; the whole curriculum is one command:

```sh
make training                      # stage 1 -> 2 -> 3 (about 4 h), the held-out showcase test, then quantization
make run-train                     # the same, with the viewer open: live progress, then the best model
make status                        # where training stands; Ctrl+C any time, the same command continues exactly
make v1-run                        # viewer with the best model and its "Did the model learn correctly?" panel
```

Training can be stopped with Ctrl+C and continued with the same command as often as you like (train an hour, test, train another hour), works the same on macOS, Windows and Linux, and keeps the computer awake by itself. After training, `models/showcase/quantized/` holds fp32 / fp16 / int8 copies of the model with an accuracy and size report (`make quantize` to rebuild with other presets). The showcase also reports the model behind an optional safety filter, separately from the policy alone. See [guide.md](guide.md) sections 2, 4 and 5.

[training.md](training.md) explains the training method, the code, and why the earlier 2–5 minute runs did not learn. Use `make help` to list all commands. Extra baseline eval targets: `eval-heldout` (seeds 100000+), `eval-noisy`, `eval-dense`.

## Run the interactive laboratory

On this Mac, double-click **[Launch SwarmFlow.command](Launch%20SwarmFlow.command)**. It opens the browser and starts the server, or reuses it if already running. Click **Repeat flights** for a continuous demonstration. Keep the launcher's Terminal window open; Control+C stops a server it started. Local demos work without internet after the Python environment is installed.

The launcher works from this folder even if it is moved. On a new Mac, install [uv](https://docs.astral.sh/uv/getting-started/installation/) first; the launcher will create the Python environment on first use. That initial setup requires internet. Logs are saved to `runs/local-demo.log`.

The launcher starts the same viewer as `make v1-run`. With a trained model under `models/`, it opens in **learned checkpoint** mode. Otherwise, it opens in **predictive baseline** mode. It reuses a SwarmFlow viewer that is already running. Check **Active controller** to see which one is flying, and use the **Controller** menu to switch.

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
make run-train                     # the same with the live viewer (python -m swarmflow pipeline --view)
make train-full-multi              # seeds 0 1 2; the showcase keeps the best seed
make train-stage1                  # or one stage at a time (train-stage2, train-stage3, continue-stageN, eval-stageN)
make showcase                      # choose the best run, test it on held-out seeds, store it in models/showcase
```

Each stage writes `models/stageN-seedS/` with `best.pt` (best validated checkpoint), `latest.pt` (for continuing), logs and settings; the next stage starts from the previous stage's `best.pt`. PPO's reported `steps` count environment advances summed over the 8 parallel environments; multiply by the drone count for agent transitions. Default training is **parameter-sharing IPPO with a separate local critic**; use `--critic central` for a MAPPO-style value head and `--failure-reset` for pre-collision restores. Checkpoints from before this pipeline (`swarmflow-v1/v2` in `runs/`) can still be viewed but not resumed.

## Files

- `src/swarmflow/env.py`, `scenarios.py`, `config.py`: environment, scenarios and experiment contract.
- `src/swarmflow/baseline.py`: predictive and slot-only controllers.
- `src/swarmflow/policy.py`, `train.py`, `evaluate.py`: learning and measurement.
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
