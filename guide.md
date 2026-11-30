# Training guide: how to train, store and show the model

This guide lists the exact commands to train the drone policy yourself, store the results, and show the best model in the viewer. It also lists what **not** to do. [training.md](training.md) explains how the training works and why.

## Run book (the long run, in order)

1. `make install`: sets up `.venv`. The lockfile (`uv.lock`, revision 5) needs a recent uv; if `uv sync` complains, run `uv self update` first.
2. `make preflight`: run this **first on the training machine** (10–15 min). It prints the device and worker count, runs the unit tests, runs the whole pipeline (stages 1–3, showcase, quantization) and `benchmark` with tiny budgets in a temporary folder, and ends with `PREFLIGHT PASS` or `FAIL` and an estimate of the full run's time on that machine. Do not start the long run on a FAIL.
3. `make train-session HOURS=3`, repeated until `make status` shows the showcase (each session continues exactly where the last stopped), or `make training` in one go.
4. `make train-noteacher`: the pure-PPO comparison into `models/noteacher`, after the main run.
5. `make status` at any time; `make run` opens the viewer with the best model so far.
6. `make benchmark`: every report number and figure in `results/benchmark/`.

Options: `WORKERS=N` and `DEVICE=cpu|mps|cuda` work with every command above (default: a GPU if present, CPU count − 1 workers).

Run every command from the project folder (`BTP/Drone-Swarm`). The training runs the same way on macOS, Windows and Linux.

**Windows without `make`:** every `make` command below has a Python equivalent; run it with `.venv\Scripts\python` instead of `.venv/bin/python` (PowerShell or Command Prompt), for example:

```bat
.venv\Scripts\python -m swarmflow pipeline        :: make training
.venv\Scripts\python -m swarmflow status          :: make status
.venv\Scripts\python -m swarmflow quantize        :: make quantize
.venv\Scripts\python -m pytest -q                 :: make test
```

`make` itself also works from Git Bash once it is installed (for example `choco install make` or `winget install GnuWin32.Make`).

---

## 1. One-time setup

```sh
make install          # uv sync --python 3.12 --extra dev --extra report --cache-dir .uv-cache
make preflight        # 10-15 min: unit tests + the whole pipeline with tiny budgets + a time estimate
```

If Python 3.12 is not installed, use the version you have (3.11 to 3.13 work): `make install PY_VERSION=3.11`, or `uv sync --python 3.11 --extra dev`.

## 2. Train: one command

There are two ways to start the full training. Both run the same training and store the same results.

| Command | What it does | Python equivalent |
| --- | --- | --- |
| `make training` | Full training in the terminal: stage 1 → 2 → 3, then the showcase test. | `.venv/bin/python -m swarmflow pipeline` |
| `make run train` (same as `make run-train`) | The same training, **plus the viewer** in your browser. It shows live progress, flies the best model found so far, and switches to the final best model at the end. | `.venv/bin/python -m swarmflow pipeline --view` |

The training keeps the computer awake by itself while it runs (macOS, Windows and Linux), so `caffeinate` is no longer needed; pass `--allow-sleep` to turn that off. Keep a laptop on its charger.

### What happens, in order

1. **Stage 1, formation keeping** (hold, follow, turn, and `agile_leader`: the target speeds up, brakes and weaves), saved to `models/stage1-seed0/`:
   - behavior cloning from the hand-coded controller, with 3 DAgger rounds;
   - 1,000,000 PPO steps.
2. **Stage 2, moving obstacles** (adds crossing, head-on and overlapping objects: `multi_crossing` sends 2–4 objects from mixed sides 0.4–4 s apart; `recover_crossing` sends a second object while drones fly back to their slots; `popup` objects appear 2–3.5 m away; `manoeuvring` objects change heading mid-flight; in `drone_failure` one drone stops responding at 4–8 s and drifts, and the others fly around it), saved to `models/stage2-seed0/`:
   - starts from stage 1's `best.pt`;
   - behavior cloning + 3 DAgger rounds on these obstacle scenarios, so the network learns avoidance from the teacher;
   - 1,000,000 PPO steps with an imitation loss (fine-tuning; the best of the cloned start and the PPO checkpoints is kept).
3. **Stage 3, the full benchmark** (adds repeated crossings, wind, and every environment: `slalom` and `dense` static spheres, `pillar_field` in the pillar world, `canyon_run` along the canyon centreline, `terrain_follow` over hills), saved to `models/stage3-seed0/`: the same recipe, starting from stage 2's `best.pt`, 30,000 cloning steps per round and 1,400,000 PPO steps (scaled to its 18 scenarios). Static obstacles can sit on formation slots, so these five scenarios are judged on zero crashes, not on slot error.
4. **Showcase**:
   - picks the best final model (across all trained seeds);
   - tests it against the hand-coded baseline on 18 scenarios × 20 seeds it has never seen;
   - tests the same model again behind the optional safety filter (section 4), reported separately;
   - stores everything in `models/showcase/`.
5. **Quantization**: small copies of the showcase model in `models/showcase/quantized/` (section 5).

Every training episode (all stages) draws its own GPS bias and noise, radio latency, packet loss and sensor noise, from clean (a quarter of episodes) up to 1.5× the realistic level in `config.REALISTIC_SENSING`, so the policy does not rely on perfect information (`--sensor-randomization`, 0 turns it off). The teacher labels each of these noisy states from clean observations of the same state. Validation and `best.pt` selection use clean sensing; `make eval-robust` tests the showcase model at the realistic level (`eval --realistic-sensing`, or `--gps-noise`, `--gps-bias`, `--latency`, `--packet-loss`).

Every 100,000 steps the model is validated on 20 seeds per scenario. Whenever it beats its previous best it is saved as `best.pt`; the score asks for at least 0.15 m clearance from moving objects, not only for no crash (training.md Part F). Each stage continues from the previous stage's `best.pt`.

### What you see while it runs

- **Terminal:** one line per update:
  - progress %, speed and ETA;
  - reward, share of failed episodes and slot error (last 100 episodes);
  - KL and value loss.

  Every validation prints its score and says when a new `best.pt` was saved.
- **Browser (`make run train`):** the section **"Did the model learn correctly?"** refreshes every 10 s:
  - a progress bar (stage, %, steps/s, time left in the stage, last and best validation score);
  - training curves for every stage;
  - the drones flown by the best model saved so far.

  Press **Run** to watch them. After the pipeline finishes, the page shows the final verdict and the learned-vs-baseline table, and the viewer keeps running until you press Ctrl+C.

### Time

`make preflight` prints the estimate for your machine, per stage, from the speeds it measures. On a 16-thread laptop CPU (no GPU) it estimated about 5 h for `make training` (stage 1 ~1 h, stage 2 ~1 h 10 min, stage 3 ~2 h 45 min, showcase + quantization ~20 min), about 4 h for `make train-noteacher` and under 30 min for `make benchmark`. A laptop that throttles (battery, silent/eco power profile, heat) measured up to 4× slower, so keep it on the charger in a performance power mode.

You do not have to train it in one go: see "Stop, test, continue" below.

### Which machine: Mac or NVIDIA workstation

The same command works on both; nothing needs to be set by hand.

- **Device (`--device auto`, the default for `train` and `pipeline`):** an NVIDIA GPU (`cuda`) if PyTorch sees one, else the Apple GPU (`mps`) if it passes a quick self-check, else the CPU. The first line of each stage prints the choice, e.g. `Device: cuda (NVIDIA RTX 4090); 15 worker processes; 4 PyTorch thread(s)`. The GPU runs the PPO updates; checkpoints load on any machine, so you can train on one and test or continue on the other.
- **Workers (`--workers N`):** the environments, the teacher's labels during cloning and every validation and test episode run in N separate processes (default: one less than the CPU count, at most the 16 training environments; `--workers 0` or `1` keeps everything in one process). Results are the same for every N, so you can change it between sessions. `eval`, `showcase` and `quantize` accept `--workers` too.
- **NVIDIA workstation (Windows or Linux):** install a CUDA build of PyTorch (see pytorch.org; the default Windows wheel is CPU-only), check with `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"`, then `make training` or `.venv\Scripts\python -m swarmflow pipeline`.
- **Mac (Apple Silicon):** `make training`. If MPS fails its self-check the run says so and uses the CPU, which is still fast with the worker processes.
- Continuing on another kind of device works, but from then on the random numbers drawn on the GPU differ, so the continuation is not bit-identical.

On a 16-thread laptop CPU, 15 workers stepped the environments about 2× faster than one process (the network, computed between steps, then takes about 40% of the time), and evaluation ran about 3.6× faster with 4 workers.

This is pipeline version 11 of the training (versions 6–11 are listed at the end of [training.md](training.md)). The earlier versions are explained there:

- **Part C:** the fixes after the first run.
- **Part D:** after the second run, a cautious teacher and slalom removed.
- **Part E:** after the third run, a teacher margin of 0.7 / 0.3 m, recovery counted after overlapping objects, and 1M PPO steps in stages 2–3 (was 2M).
- **Part F:** crash-proof long runs, exact stop and continue, a clearance-aware choice of `best.pt` on 20 seeds, the safety filter and quantization.

When you start it, the older runs' folders are moved to `models/<name>-old-<date>` automatically, and everything trains again. Nothing is deleted.

### Stop, test, continue

You can train for an hour, look at the model, and train another hour, as often as you like.

**Timed sessions:** `make train-session HOURS=2` (or `python -m swarmflow pipeline --hours 2`, or `--minutes 30`) trains for that long, then stops and saves exactly as Ctrl+C does and prints the commands to test the saved models. Run it again, with any length, to continue. `train` accepts the same `--hours`/`--minutes`.

1. **Stop:** press **Ctrl+C** once. The training finishes the update it is on (a few seconds; during behavior cloning, the current round, up to a few minutes), saves, and exits with "Stopped after the last update ... run the same command to continue". Pressing Ctrl+C a second time exits at once; the last saved update is kept.
2. **Look:** `make status` shows every stage, how far it got and its best validation score, and prints the exact commands to test and watch its `best.pt`:

   ```sh
   make status                       # python -m swarmflow status
   make eval-stage1                  # 20 development seeds; or the eval command printed by status
   make run                          # the viewer picks the best model so far
   ```

3. **Continue:** run the **same command** you started with (`make training`, `make run train`, `make train-stageN` or the Python equivalents). It continues exactly where it stopped:
   - finished stages are skipped;
   - an unfinished stage continues from its `latest.pt` with its original settings, the same learning-rate and imitation schedules, its counters, its random state and its saved teacher data; a stop during behavior cloning continues at the next cloning round;
   - only the few episodes that were in flight when it stopped are started again.

A crash, a power cut, closing the terminal or the laptop sleeping loses at most the update (or cloning round) that was in progress; run the same command again. Checkpoints and logs are written so that an interruption can never corrupt them, and a file briefly locked by the viewer, an antivirus scanner or cloud sync (common on Windows) is retried instead of stopping the run.

### More seeds (recommended for the report)

```sh
make train-full-multi                      # seeds 0 1 2, about 12 h  (python -m swarmflow pipeline --seeds 0 1 2)
make training SEED=1                       # or add one seed at a time
```

The showcase always keeps the best seed, which is the most direct way to pass the zero-failure check (one graze in 140 episodes fails it). Report the others too, because RL results vary between seeds. Thanks to stop and continue, the 12 hours can be spread over several sessions.

## 3. Where the results are stored

```text
models/
  stage1-seed0/ stage2-seed0/ stage3-seed0/   one folder per stage and seed
    best.pt               best validated checkpoint of that stage
    latest.pt             last update, only for continuing an interrupted run
    checkpoints/          snapshots every 500,000 steps
    training.jsonl        every cloning round and PPO update
    evaluations.jsonl     every validation (the learning curve)
    best.json             metrics of best.pt
    config.json           all settings;  finished.json appears when the stage is done
    teacher-data/         the cloning data, kept only until the stage finishes (for an exact continue)
  showcase/                                   THE RESULT used by the viewer and the presentation
    best.pt               the selected model
    SUMMARY.md            verdict (policy alone, and with the safety filter), per-stage table, checks, learned vs baseline
    summary.json          the same, machine-readable
    test_learned.json, test_learned_filter.json, test_baseline.json, test_compare.json   held-out test reports
    history/              training logs of every stage behind the selected model
    quantized/            fp32 / fp16 / int8 / int8-dynamic copies, QUANTIZATION.md and report.json
  showcase-archive/<date>/                    the previous showcase, each time a new one is built
```

`models/best.pt` and `models/latest.pt` directly inside `models/` were not produced by this code, and the viewer ignores them.

## 4. Show the result

```sh
make run              # or double-click "Launch SwarmFlow.command"   (python -m swarmflow view)
```

Open <http://127.0.0.1:8765>. The viewer uses the best model automatically: `models/showcase/best.pt`, or, before the showcase exists, the best stage checkpoint. It keeps checking `models/`, so a newer best model is picked up without restarting.

1. **Active controller** reads `learned checkpoint`, and the yellow note shows which file is flying.
2. Pick a scenario and press **Run**. Only the network flies the drones; no baseline or safety filter runs behind it.
3. Switch **Controller** to *Predictive baseline* and run the same seed to compare. *Slot-only* shows what happens with no avoidance.
4. **"Did the model learn correctly?"**:
   - **Verdict**: `LEARNED CORRECTLY` only if every acceptance check passed on the held-out seeds (no failures; at least 95% of disturbances recovered within 5 s; slot error below 0.35 m on hold, follow, turn and agile_leader).
   - **With safety filter**: the verdict of the same model behind the safety filter (below), and how often the filter took over.
   - **Curves**: a rising validation score and falling failures show learning; ◆ marks the saved `best.pt`.
   - **Table**: learned policy vs baseline on the held-out seeds.

Other viewer commands: `make view-baseline` (no trained model), and `python -m swarmflow view --checkpoint <file> --port 8766` for one fixed checkpoint (a quantized `model.pt` works too).

### The safety filter (optional, reported separately)

The policy alone has to pass the verdict with no help. Separately, the showcase also tests it behind a **safety filter**: before each step, every drone's commanded motion is predicted 1 s ahead; if it would come within 0.1 m of a neighbour or an object, that drone flies the hand-coded controller for 0.5 s instead. In development tests it took over 0.04–0.06% of drone decisions and removed the remaining graze (0/140 failures, 80/80 disturbances recovered). A result with the filter is "policy + safety layer", never "the policy learned it"; report both lines from `SUMMARY.md`.

```sh
make eval-filter      # python -m swarmflow eval --policy learned --safety-filter --checkpoint models/showcase/best.pt ...
make view-filter      # python -m swarmflow view --safety-filter --checkpoint models/showcase/best.pt
```

`--filter-margin` and `--filter-horizon` change the 0.1 m and 1 s.

### Benchmark for the report (one command)

After training (and `make train-noteacher` for the RL-only comparison), one command produces every number and figure:

```sh
make benchmark                 # python -m swarmflow benchmark --seeds 20   (WORKERS=N to set worker processes)
uv sync --extra dev --extra report   # optional: matplotlib, for the figures
```

It writes `results/benchmark/`: `BENCHMARK.md` (all tables), `benchmark.json`, one CSV per part and, with matplotlib, `figures/` (learning curves, robustness, swarm size). Without matplotlib everything except the figures is still written.

1. **Held-out test** (seeds 100000+, all 18 showcase scenarios): learned vs baseline, and learned behind the safety filter as a separate line; failures, collisions, recoveries within 5 s, slot RMSE, minimum clearance, the three checks.
2. **Training seeds**: each `stage3-seedS/best.pt` (and each no-teacher seed) on the same seeds; mean and **95% CI across training seeds** (Student t). Intervals marked "episodes" only describe episode spread, not training variability.
3. **Robustness**: obstacle scenarios clean, with `REALISTIC_SENSING` and with twice its values (`--levels 0 1 2`).
4. **Swarm sizes**: the 8-drone model zero-shot at 2, 4, 8, 16 and 32 drones (same spacing and 6-neighbour view), learned vs baseline.
5. **RL vs imitation**: learning curves of every run, the step where `bc_coef` reaches 0 in each stage, whether `best.pt` was chosen in the pure-RL phase, and teacher vs no-teacher on the held-out seeds.
6. **Deployment**: per quantize preset, parameters, bytes, RAM (weights + activations, upper bound), MACs and CPU time per drone decision, action error vs fp32 (plus the flight check from `make quantize` if it ran) and an ESP32 feasibility *estimate* with its assumptions stated.
7. **Encoder ablation** (off by default): `--ablation A.pt B.pt` evaluates the given checkpoints side by side; compare only runs that differ in the encoder alone.

Every evaluation is cached in `results/benchmark/cache/` by its settings and the model's content, so an interrupted or repeated run only flies what is missing; a retrained model is evaluated afresh. `--parts`, `--scenarios`, `--sizes`, `--seeds` and `--checkpoint` narrow it, e.g. `python -m swarmflow benchmark --parts heldout sizes --seeds 5`.

## 5. Quantized models

After the showcase, the pipeline builds small copies of `models/showcase/best.pt` in `models/showcase/quantized/` and checks each one against the original. They keep only the network part that flies the drones (no critic, no optimizer state), so even `fp32` is about 6 times smaller than the checkpoint.

```sh
make quantize                                            # the default presets below
make quantize VARIANTS="int8 int8-per-tensor"            # choose presets
python -m swarmflow quantize --list                      # all presets
python -m swarmflow quantize --checkpoint models/stage2-seed0/best.pt --seeds 20 --safety-filter
python -m swarmflow quantize --seed-start 100000         # check on the held-out seeds for the report
```

| Preset | What it stores | Size (run 3 model) |
| --- | --- | --- |
| `fp32` (default) | the actor in float32 | about 1.1 MB (17% of the checkpoint) |
| `fp16` (default) | half-precision weights, computed in float32 | about 0.55 MB |
| `int8` (default) | 8-bit weights, one scale per output channel, computed in float32 | about 0.3 MB |
| `int8-dynamic` (default) | the same 8-bit weights run by PyTorch's dynamic INT8 kernels (inputs quantized too); falls back to `int8` behaviour where the machine has no quantized engine | about 0.3 MB |
| `int8-per-tensor` | 8-bit weights with one scale per matrix | about 0.3 MB |
| `int8-keep-head` | like `int8`, but the final action layer stays float32 | about 0.3 MB |

`QUANTIZATION.md` lists, for the original and every preset: file size, the largest change in the commanded velocity, time per team step, and the flight check on the 18 showcase scenarios × 20 development seeds (failures, recovered disturbances, slot error, clearance and the three verdict checks). Every file loads on any computer (`torch.load(..., weights_only=True)`), and a preset is used like any checkpoint:

```sh
python -m swarmflow view --checkpoint models/showcase/quantized/int8/model.pt --port 8766
python -m swarmflow eval --policy learned --checkpoint models/showcase/quantized/int8/model.pt --seeds 20
```

Quantized files are for flying and testing only; they cannot be trained further. Skip the step with `python -m swarmflow pipeline --no-quantize`.

## 6. Stage by stage (optional)

These use the same settings as `make training`:

```sh
make train-stage1     make eval-stage1        # python -m swarmflow train --stage 1
make train-stage2     make eval-stage2        # starts from models/stage1-seed0/best.pt
make train-stage3     make eval-stage3        # starts from models/stage2-seed0/best.pt
make showcase                                 # choose, test on held-out seeds, store in models/showcase
make continue-stage2                          # finish an interrupted stage (re-running make train-stage2 does the same)
```

The numbered tests `make test-9`, `test-10` and `test-11` compare each stage's `best.pt` with the baseline on the same 20 seeds. They reuse trained models and only train when one is missing.

## 7. Do and don't

**Do**

- Run `make preflight` once on the training machine before a long training run.
- Keep a laptop on its charger (sleep is blocked automatically during training).
- Stop with Ctrl+C whenever you like and re-run the same command; it continues exactly where it stopped.
- Judge the model by the **viewer verdict**, the **validation curve** and `models/showcase/SUMMARY.md`.
- Train more than one seed for the report (`make train-full-multi`).
- Zip `models/showcase/` to share the result; it holds the model, its test reports and its training history.

**Don't**

- **Don't delete or edit files in a `models/stageN-seedS/` folder while it trains.** `latest.pt` is needed to continue, and `config.json` and `best.json` drive the resume and the model choice.
- **Don't run two trainings into the same folder at the same time**, for example `make training` in two terminals. Train different seeds instead (`SEED=1`).
- **Don't change `--drones`, `--duration`, `--noise` or `--dropout` between stages.** A stage can only continue from a checkpoint with the same environment settings.
- **Don't start a stage before the previous one has finished.** Stage 2 starts from stage 1's `best.pt`; `make training` handles the order for you.
- **Don't judge the model by training reward or loss alone.** Training uses exploration noise; the validation score and the held-out verdict are the real measures.
- **Don't tune anything on the held-out test seeds (100000+).** They are only for the final showcase test; use seeds 1000+ (`make eval-stageN`) while experimenting.
- **Don't try to resume old checkpoints from `runs/`** (format `swarmflow-v2`). They were trained with the old broken reward and network. They can still be *viewed* with `--checkpoint`, but not continued.
- **Don't shorten the stage budgets to make training finish faster.** The earlier 2–5 minute runs are exactly what failed (see section 2 of training.md).
- **Don't show `models/best.pt` directly inside `models/` as our result.** It was not produced by this code.
- **Don't present the with-filter verdict as the policy's own result.** It is the policy plus a safety layer.

## 8. Troubleshooting

| Message | Meaning and fix |
| --- | --- |
| `... already holds a trained model; use --continue` | That folder already has a run. Use `make training` or `make train-stageN` (both continue automatically), `make continue-stageN`, or another `--output`. |
| `Warning: could not save latest.pt (...)` | Another program held the file for over a minute (antivirus, cloud sync, a file viewer). Training keeps going and saves again after the next update; close that program if it repeats. |
| `PPO produced non-finite values in 3 updates in a row` | The update was rolled back twice with a halved learning rate and still failed. `latest.pt` holds the last good update; run the same command to continue. |
| `... is an actor-only (deployment or quantized) model` | Quantized files cannot be trained; continue from the stage's `latest.pt` or `best.pt`. |
| `No interpreter found for Python 3.12` (make install) | Use the installed version: `make install PY_VERSION=3.11`. |
| `Stage 2 starts from models/stage1-seed0/best.pt; train stage 1 first` | Run the stages in order, or just use `make training`. |
| `... is a swarmflow-v2 checkpoint trained with the old reward and network` | An old run cannot be resumed; train fresh. |
| `Resume checkpoint has incompatible environment configuration` | The environment settings differ from the checkpoint; use the same ones in every stage. |
| `Port 8765 is already in use` (with `make run train`) | A viewer is already running; it follows the training too. Or close it and run again. |
| Verdict `NOT LEARNED YET` | Read the failing check and the curves, then see section 6.3 of [training.md](training.md). |
