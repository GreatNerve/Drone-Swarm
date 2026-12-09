# SwarmFlow / Swarm-V2: training and results report

Drone-swarm formation flight with a shared learned policy (8 drones, follow a moving target, dodge moving or static objects, return to own slot).
Report date: 2026-12-10. Every number below was read from files in the git repo (branch noted per row). "unknown" means no file states it.
Times are as logged (IST, +05:30, where git shows it).

Score used everywhere: `selection_score = success_rate - 0.25*min(slot_RMSE, 2 m) - 0.25*(1 - recovered_fraction)` (1.0 = perfect).
Validation `score` in `best.json` can also subtract a clearance penalty (`checkpoint_score`); `plain_score` is without it.

---

## 1. TL;DR

| Item | Value |
| --- | --- |
| Best model | `practice-close` (teacher-free "practice" training, SHAC, fine-tuned with `--close`) |
| Branch / path | `swarmv2-phase0` : `models/practice-close/best.pt` (3,424,127 bytes) |
| Test, perfect sensors | score **0.9729**, crashes **0/360**, slot distance **0.109 m**, recovered **277/277** |
| Test, noisy sensors | score 0.9328, crashes 7/360, slot distance 0.180 m, recovered 274/277 |
| Best validation | 0.9719 at 8.19M of 13.31M env steps (update 1300 total), 4289 s (71.5 min) |
| Test set | 18 scenarios x 20 seeds (700000-700019) = 360 episodes, scored on the fast batched simulator |
| Best model on the official evaluator (`SwarmEnv`, held-out seeds 100000-100019) | `pipeline-20261203` (branch `training-run-20261203`): learned 0.951 vs baseline 0.949; 359/360 episodes ok; with safety filter 360/360 |

Important caveat: `practice-close` was scored with the quick batched test (`gputest.py`: "The official score still comes from SwarmEnv"). It has no official `showcase` run, no quantization and no overlap test yet. See section 7.

Run or view it (commands from `guide.md`, `README.md`, `Makefile`, `practicerun.py`):

```sh
# view in the browser (http://127.0.0.1:8766)
python -m swarmflow view --checkpoint models/practice-close/best.pt --port 8766
# official-style held-out test vs the hand-coded controller (not yet run for this model)
python -m swarmflow showcase models/practice-close
# 22 hard situations, with and without the safety filter
python -m swarmflow.stress controller models/practice-close/best.pt --seeds 12
python -m swarmflow.stress controller models/practice-close/best.pt --seeds 12 --safety-filter
# plain evaluation
python -m swarmflow eval --policy learned --checkpoint models/practice-close/best.pt --seeds 20
# train a practice run, log to <OUT>.log and test the best model (Makefile target)
make practice OUT=models/fullday        # follow: make practice-log OUT=models/fullday
# default viewer (loads models/showcase/best.pt) and the curriculum pipeline
make run        # make training    # make status    # make quantize
```

Setup: `make install` (Python 3.12, uv).

---

## 1a. All results in one table

Every trained model and every run of at least 1M steps, oldest first. Validation = best score on seeds 5000-5019 during training. Test = held-out flights after training. "360" = 18-scenario set, "140"/"160" = easier 7-8 scenario set (not comparable, see section 4). PPO runs in 3 Dec rows were checked on 5 seeds only.

| Date (2026) | Run / model | Method | Steps | Validation (best) | Test result |
| --- | --- | --- | --- | --- | --- |
| 28 Sep | Run 1, pipeline v1 (`previous-runs/run1`) | clone + PPO | 5M | 0.496 | 0.513 vs baseline 0.962; 138/160 ok (160) |
| 28 Sep | Run 2, pipeline v2 (`previous-runs/run2`) | clone + DAgger + PPO | 5M | 0.861 | 0.815 vs 0.962; 148/160 ok (160) |
| 28 Sep | Run 3, pipeline v3 (`previous-runs/run3`, sumit showcase) | clone + DAgger + PPO, cautious teacher | 0.7M chosen | 0.957 | 0.936 vs 0.970; 138/140 ok (140) |
| 27 Nov | pipeline v5 (`previous-runs/run0-main-showcase-20261127`) | clone + DAgger + PPO | 3M (chosen 1.6M) | 0.9273 | 0.945 vs 0.970; 140/140 ok (140) |
| 1 Dec | pipeline v11 seed 0 (`models/showcase`) | clone + DAgger + PPO, imitation fade | 3.4M | 0.8764 | 0.890 vs 0.951; 351/360 ok; filter 354/360 (360) |
| 1 Dec | pipeline v11 seeds 1, 2 (nishant) | same | 3.4M each | 0.870 / 0.871 | not run |
| 3 Dec | PPO tuning, 12 runs (`exp3`-`exp7`, `final`) | PPO from stage-2 clone, one knob each | 1.03M each | 0.934-0.940 | not run |
| 3 Dec | SHAC first tests (`exp9` a/d/e) | practice (SHAC), 11 scenarios | 1.2-1.5M | 0.916 / 0.951 / 0.957 | not run |
| 3 Dec | `exp10` | practice, plain SHAC | 2.65M | 0.9199 | not run |
| 3 Dec | `exp11` | + memory, clean critic, averaging, crash replay | 3.0M | 0.9323 | not run |
| 3 Dec | `exp12` | + blame limit, guard | 3.0M | 0.9397 | not run |
| 3 Dec | `trial10` | + slot features, hill scenarios | 1.1M | 0.9059 | not run |
| 3 Dec | `trial-new` / `trial-old` | practice with / without slot features | 1.0M each | 0.9146 / 0.9196 | not run |
| 3 Dec | `trial12` / `trial13` | practice, 256 envs | 8.2M / 15.2M | 0.9612 | not run |
| 3 Dec | **`practice-close`** (= `trial14`) | practice, close fine-tune of trial13 | 13.3M | **0.9719** | **0.9729, 0/360 crashes**; noisy sensors 0.9328, 7/360 (360) |
| 3 Dec | **`pipeline-20261203`** | clone + DAgger + pure PPO, pipeline v12 | 21.0M | 0.9187 | **0.951 vs 0.949; 359/360 ok; filter 360/360** (360) |

Runs under 1M steps (35 local test runs) are left out. No training runs exist between 22 Sep and 26 Nov.

---

## 2. Training methods used so far

| Method | What it is (1-3 lines) | Where used |
| --- | --- | --- |
| Hand-coded predictive baseline / teacher | `PredictiveController`: samples velocities, predicts 2 s ahead, penalizes clearance violations. Not ORCA. Teacher margins soft/hard 0.35/0.08 m (baseline), 0.6/0.25 (v3), 0.7/0.3 (v4+). | All pipelines; comparison line in every test |
| Behaviour cloning, DART | Round 0: teacher flies with noise std 0.3, clean teacher commands are labels. | Start of every stage, pipelines v1-v12 |
| Behaviour cloning, DAgger | Rounds 1-3: student flies, teacher labels every visited state, refit on all data. 15 epochs per round. Clone steps/round: 10k (stage 1), 20k (stage 2), 30k (stage 3 from v9; 20k before). Teacher labels from clean observations since v9. | Same |
| PPO (IPPO, parameter sharing) | One network for all drones, separate critic, tanh-Gaussian velocity actions, GAE (gamma 0.99, lambda 0.95), clip 0.2, 5 epochs, KL limit 0.03. Bounded reward (+1/s alive, capped costs, -100 per drone in a failure). Best checkpoint chosen on seeds 5000-5019. | All pipelines |
| Imitation loss inside PPO | `bc_coef` 1.0 -> 0.5 (v3-v9); 1.0 -> 0 by 60% of each stage's PPO (v10+, then pure PPO). | v2+ |
| Crash replay (`failure_reset`) | Restore a state about 2 s before a crash and re-fly with fresh rollouts. On in stages 2-3. | v2+ |
| Sensor randomisation | Per episode GPS bias/noise, latency, packet loss, sensor noise up to 1.5x realistic level. | v8+ (pipeline v11/v12 configs: 1.5) |
| Curriculum stage 1 | hold, follow, turn, agile_leader (v1-v4 stage 1: hold, follow, turn) | Formation keeping |
| Curriculum stage 2 | stage 1 + crossing, head_on, multi_crossing, recover_crossing, popup, manoeuvring, drone_failure (v1-v5: + crossing, head_on) | Moving objects |
| Curriculum stage 3 | all 18: stage 2 + double_crossing, gust, slalom, dense, pillar_field, canyon_run, terrain_follow (v1-v5 had 7-8 scenarios: hold, follow, crossing, head_on, double_crossing, turn, gust; slalom only in runs 1-2) | Full benchmark |
| Budgets per pipeline | v1-v4: 1M/2M/2M then 1M/1M/1M PPO steps, 8 envs. v11 (swarmv2-phase0 `models/stage*-seed0`): 1M / 1M / 1.4M, 16 envs x 128. v12 (`pipeline-20261203`): 4M / 12M / 16M, 64 envs x 128, minibatch 4096, lr 3e-4 / 1e-4 / 1e-4. | `curriculum.py`, `config.json` files |
| Practice (SHAC, no teacher) | `swarmflow practice`: short-horizon actor-critic on a batched simulator (`GpuSwarm`). Reward gradients flow through the flight model into the policy. Smooth crash penalty by overlap depth and time (weight 150). Crash bank replays near-misses (max 8 tries). Perfect-sensing critic, noisy policy inputs. Policy has GRU memory (32), residual action, slot features, `quiet` calm-flight term. 256 envs x horizon 40 (10,240 steps/update). | trial-old/new, practice-close |
| Practice `--close` | Shrinks safety distances so drones stay nearer their slots: care 0.3, crash_room 0.12 (was 0.15), precise 6.0, quiet 0.12. | practice-close |
| Safety filter (shield), opt-in | Roll each drone's command 1 s ahead; if surface gap < 0.1 m, that drone flies the predictive baseline for 0.5 s. Reported separately as "policy + safety layer". | Showcase reports |
| Post-training quantization | Keep actor only; presets fp32, fp16, int8 (per-channel, float compute), int8-dynamic (oneDNN INT8 kernels), int8-per-tensor, int8-keep-head. | `swarmflow quantize` (runs after showcase) |
| Swarm-V2 Stage A: BPTT | Differentiable warm-up through batched 6-DoF physics (truncated windows H~U[30,60], gradient decay 0.94). Ego policy + wind estimator trained jointly. | `src/swarmv2/train/train_bptt.py` |
| Swarm-V2 Stage B: Beta-PPO | Parameter-sharing Beta-PPO with GAE over (worlds, drones); 4-stage curriculum (open space + wind; rolling/pillars; canyons + dynamic obstacles + heavy crosswind; formation morphing + STEADY/AGILE switches); radio delay/loss, GPS noise, actuator noise, pop-up obstacles, manoeuvring leader. | `train_ppo.py`, `curriculum.py` (swarmv2-phase0 code) |
| Swarm-V2 other layers | Predictive shield (VO/HOCBF), asynchronous reasoning layer (planner, verifier), geometric SE(3) baseline, int8 actor report. Phases 0-5 gated. | `src/swarmv2/` |

Seed ranges (same everywhere): training 0-999, selection/validation 5000+, development 1000-1019, held-out test 100000-100019 (practice test: 700000-700019; overlap test: 110000-110099).

---

## 3. Timeline of training runs

| Date (2026) | Branch | Run | Method | Steps | Training time | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 18-21 Sep | main (`results/archive`, `results/submit`) | BTP1_v1 (earlier project) | PPO actor-critic, attitude-level quadrotor, pass/fail gates | about 2.66M (last run) | unknown | ~100 archived runs, all 3 gates failed (`hold_failed`, errors 45 / 172 / 145) |
| 27 Sep | main | early SwarmFlow RL tests | PPO 2-5 min runs | 512 to 150k | 2-5 min each | did not learn (84% crashes) |
| 28 Sep 00:46-08:30 | main (`previous-runs/run1`) | Run 1, pipeline v1 | clone (stage 1 only) + PPO | 1M / 2M / 2M | ~3 h (est.) | test 0.513 vs baseline 0.962; 138/160 ok; 38/80 recovered |
| 28 Sep 09:49-14:17 | main (`run2`) | Run 2, pipeline v2 | clone + DAgger every stage, imitation loss in PPO | 1M / 2M / 2M | unknown | test 0.815; 148/160 ok; 66/80 recovered |
| 28 Sep | sumit, main (`run3`) | Run 3, pipeline v3 (cautious teacher 0.6/0.25) | same + slalom removed | 700,416 chosen | ~5.5-6 h | test 0.936 vs 0.970; 138/140 ok; 70/80 recovered |
| 28-30 Sep | dheeraj-v2 | pipeline v4 stage 1 seed 0 | started, not finished | 0-1M | unknown | only `config.json` + 1 log row; no result |
| 27 Nov | main (`models/showcase`, commit 858ef95) | pipeline v5, seed 0, 7 scenarios | clone + DAgger + PPO | 1M / 1M / 1M (chain chosen at 1,601,536) | training time 9371 + 12119 + 12928 s = 34,418 s (9.6 h) | validation 0.9273; test 0.945 vs baseline 0.970; 140/140 ok; 77/80 recovered |
| 1 Dec (before 18:21) | nishant, swarmv2-phase0 | pipeline v11, seed 0, 18 scenarios | clone + DAgger + PPO, imitation fade | 1M / 1M / 1.4M (chosen 700,416) | 1357 + 1690 + 3340 s = 6386 s (1.8 h) | validation 0.8764; test 0.890 vs 0.951; 351/360 ok |
| 1 Dec 18:21-21:58 | nishant | pipeline v11, seeds 0-2 (seed 0 reused) | same, 10.2M PPO steps in total | per seed 3.4M | 3.6 h wall | stage-3 validation: seed 0 0.876, seed 1 0.870, seed 2 0.871; showcase still seed 0 |
| 2-3 Dec | sumit | Swarm-V2 seed 0 | BPTT 200 iterations + ego-PPO 500 updates, then 960 swarm-PPO updates in 4 stages | unknown | unknown | flies terrain courses, fails traffic (section 4) |
| 3 Dec 17:49-17:54 | training-run-20261203 | trial-new (practice, slot features) | SHAC, 1M steps, 128 envs | 1,003,520 | 290 s | validation 0.9146 (plain 0.920) |
| 3 Dec 17:54-18:00 | training-run-20261203 | trial-old (practice, no slot features) | SHAC, 1M steps | 1,003,520 | 325 s | validation 0.9196 (plain 0.927); full-day run skipped (0.944 rule) |
| 3 Dec 18:00-23:16 | training-run-20261203 | pipeline-20261203, pipeline v12, seed 0 | clone + DAgger + PPO, imitation fades to 0 | 4M + 12M + 16M PPO; chain to 21.0M | 1963 + 6142 + 10416 s = 18,521 s (5.1 h) | validation 0.9187; test 0.951 vs 0.949; 359/360 ok; filter 360/360 |
| 3 Dec, ended before 22:07 (commit time); start unknown | swarmv2-phase0 | practice-close | SHAC `--close`, resumed from `no-push/trial13/best.pt` (not in repo), seed 2, lr 4e-4 -> 5e-5 | 13,312,000 (1300 updates) | 4289 s (71.5 min) | validation 0.9719; test 0.9729, 0/360 crashes |


## 3a. Exploratory experiments on 3 Dec (local, at least 1M steps)

Source: `no-push/` (git-ignored, local only). Their checkpoints and logs are **not in the repo**; numbers come from each folder's `best.json`, `finished.json`, `evaluations.jsonl`, `config.json`, `training.jsonl`, the matching `<name>.log` and the `no-push/exp*.py` launch scripts. Times are file times on 3 Dec 2026 (start = `config.json` or log time minus training time).
Only runs with at least 1,000,000 logged environment steps are listed: 22 runs (plus 1 duplicate). 35 run folders under 1M steps (exp, exp2, exp3/stagger16, exp5/fresh, exp6, exp8, exp9/b, exp9/c, exp15-17, final/fresh-1, speed, trial11, smoke and tiny test runs) are left out on purpose.

Score = same `selection_score` as the rest of the report (`best.json` `score`). Best = highest validation score, taken at the step shown.

### 3a.1 PPO with clone start (11 scenarios, 64 staggered envs)

All start from `models/stage2-seed0/best.pt` (score 0.9344 at 700,416 steps) or a copy of it with different exploration noise, and add 330,000 new steps (counter ends at 1,030,464). Validation here uses only seeds 5000-5004 (5 seeds, 11 scenarios), so it is noisy (single checks swing by 0.04) and not comparable with the 18-scenario SHAC scores below. Control: the pipeline stage-2 defaults (`final/stage2-1`, `stage2-2`: seeds 1 and 2, lr 1e-4, start noise 0.08).

| Run | Time (train s) | What changed | Best (step) | Last check |
| --- | --- | --- | --- | --- |
| `exp3/stagger64` | 07:25-07:48 (1381) | 64 staggered envs, nothing else | 0.9344 (700,416) = no gain | 0.840 |
| `exp3/stagger64pen10` | 07:25-07:48 (1382) | + failure penalty 10 (default 100; value from name and `exp3.py`) | 0.9344 (700,416) = no gain | 0.905 |
| `exp4/low` | 07:49-08:15 (1597) | start with low action noise (`start-low.pt`, std 0.08, floor e^-4) | 0.9344 (700,416) = no gain | 0.548 (0/53 recovered) |
| `exp4/track` | 07:49-08:15 (1597) | linear tracking cost added to reward (weight not stored) | 0.9344 (700,416) = no gain | 0.873 |
| `exp4/lowtrack` | 07:49-08:14 (1502) | low noise + tracking cost | 0.9344 (700,416) = no gain | 0.932 |
| `exp5/k3` | 08:16-08:42 (1578) | low noise + tracking weight k (name suggests 3; not stored) | 0.9396 (954,368) | 0.935 |
| `exp5/k3slow` | 08:16-08:42 (1563) | same, lr 3e-5 instead of 1e-4 | 0.9371 (1,030,464) | 0.937 |
| `final/stage2-1` | 08:55-09:21 (1535) | control, seed 1 | 0.9384 (856,064) | 0.937 |
| `final/stage2-2` | 08:55-09:21 (1540) | control, seed 2 | 0.9395 (905,216) | 0.895 |
| `exp7/w03` | 12:29-12:54 (1524) | noise floor e^-5 (`start-lowfloor.pt`), start std 0.03, seed 1 | 0.9379 (1,003,520) | 0.932 |
| `exp7/w03slow` | 12:29-12:55 (unknown) | same, lr 3e-5; stopped early at 1,003,520 steps, no `finished.json` | 0.9344 (905,216) = no gain | 0.933 (at 954,368) |
| `exp7/w08slow` | 12:29-12:55 (unknown) | start std 0.08, lr 3e-5; stopped early at 1,003,520 steps | 0.9366 (954,368) | 0.897 |

Learned: all 12 variants end between 0.9344 and 0.9396 at best, which is within seed noise (the two control seeds give 0.9384 and 0.9395). Penalty, staggering, tracking cost, lower noise and slower lr did not move the ceiling; some only made late checks worse (`low` collapsed to 0.548). Result: PPO from the cloned start is stuck near 0.934-0.940, so work moved to SHAC practice.

### 3a.2 SHAC practice (teacher-free, batched simulator)

Seeds 5000-5019 (20 per scenario, 18 scenarios) except `exp9`, which used its own quick check (5-8 seeds, 11 scenarios, seeds not stored) and is only a rough guide.

| Run | Time (train) | What changed | Steps | Best (step) | Notes |
| --- | --- | --- | --- | --- | --- |
| `exp9/a` | 13:26-13:38 (12 min) | first SHAC test, 128 envs, crash weight 60, room 0.12, seed 0 | 1,541,120 | 0.9156 (332,800) | falls to 0.850 by 1.5M |
| `exp9/d` | 13:59-14:19 (20 min) | 96 envs, crash weight 150, room 0.25, seed 1 | 1,159,680 | 0.9509 (322,560) | 0.901 at the end |
| `exp9/e` | 13:59-14:19 (20 min) | same, room 0.15, seed 0 | 1,159,680 | 0.9573 (622,080) | 0.9505 at the end |
| `exp10` | 14:35-15:18 (43.1 min) | 18 scenarios, 96 envs, plain SHAC | 2,649,600 (target 3M, no `finished.json`) | 0.9199 (1,002,240) | 0.6051 at 2.0M |
| `exp11` | 15:34-16:01 (1828 s) | + GRU memory 32, clean critic, weight average 0.98, crash replay 0.25, focus 0.5 | 3,002,880 | 0.9323 (2,004,480) | 0.8875 at 3.0M |
| `exp12` | 16:18-16:50 (2096 s) | + blame limit 30, guard | 3,002,880 | 0.9397 (1,002,240) | 0.9246 at 2.0M, 0.9236 at 3.0M |
| `trial10` | to 18:28 (16.9 min) | + slot features, extra scenarios steep_crossing, hill_crossing | 1,113,600 (stopped, target 3M) | 0.9059 (1,002,240) | success 98.6% |
| `trial12` | 18:44-19:10 (1519 s) | 256 envs, same options as trial10, 8.19M steps | 8,192,000 | **0.9612 (8,192,000)** | curve 0.937, 0.958, 0.960, 0.961 at 2.05 / 4.10 / 6.14 / 8.19M; `trial12-25min` is an identical copy |
| `trial13` | 19:11-19:43 (56.9 min total) | trial12 continued (same first 8.19M checks; target 17.92M, no `finished.json`) | 15,155,200 | 0.9612 (8,192,000) | later checks 0.9607, 0.9598, 0.9612 (10.2 / 12.3 / 14.3M): no gain after 8.19M. Parent that `practice-close` was resumed from |
| `trial14` | about 20:36-21:48 (4289 s) | resumed from `trial13/best.pt`: lr 4e-4 -> 5e-5, `--close` (crash room 0.12, care 0.3, precise 6.0, quiet 0.12), seed 2 | 13,312,000 | **0.9719 (8,192,000)** | same `best.json` score/step and `config.json` as `models/practice-close`; start was 0.9649 |

Learned:

- `exp9`: SHAC reaches 0.95-0.96 on the easier 11-scenario set in 10 minutes, far above PPO's 0.934-0.940, but later checks dip (`exp9/a` 0.916 -> 0.850; `exp9/d` 0.951 -> 0.901) and only `exp9/e` ends near its best.
- `exp10` to `exp12`: on all 18 scenarios, plain SHAC peaks at 1.0M and then collapses (0.9199 -> 0.6051). Memory, clean critic, averaging and crash replay (`exp11`) lifted the peak to 0.9323; blame limit and guard (`exp12`) to 0.9397 and kept later checks above 0.92.
- `trial12`/`trial13`: with slot features and 256 envs the score rises steadily to 0.9612 at 8.19M and then plateaus (no gain to 14.3M).
- `trial14`: the close fine-tune adds 0.0107 (0.9612 -> 0.9719) and cuts slot RMSE from 0.155 to 0.112 m; this is the best model of the report.

---

## 4. Results across all branches and models

Two incomparable test sets:

- 7-scenario set (hold, follow, crossing, head_on, double_crossing, turn, gust) x 20 seeds = **140 episodes**. Easier. Used by runs 1-3 (8 scenarios incl. slalom for runs 1-2 = 160 episodes) and by the old `main` showcase.
- 18-scenario set x 20 seeds = **360 episodes**. Adds agile_leader, multi/recover crossing, popup, manoeuvring, drone_failure, slalom, dense, pillar_field, canyon_run, terrain_follow. Harder (static obstacles, terrain, failed drone).

Do not compare numbers across the two sets. Within the 360 set, also note: seeds differ (100000+ vs 700000+), the evaluator differs (official `SwarmEnv` vs quick batched test), and the baseline score moved 0.949-0.951 as the environment changed.

| Branch | Model path | Set | Validation | Held-out test: learned vs baseline | Collisions (policy alone) | Recovered <=5 s | With safety filter | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| swarmv2-phase0 | `models/practice-close/best.pt` | 360 | 0.9719 | **0.9729** (perfect sensors, seeds 700000+, quick batched test) | **0/360** | 277/277 | not run | noisy sensors: 0.9328, 7/360 crashes, 274/277 |
| training-run-20261203 | `models/pipeline-20261203/showcase/best.pt` | 360 | 0.9187 | 0.951 vs 0.949 | 1/360 (multi_crossing) | 263/266 | 360/360 ok, 266/266 (teacher on 2.679% of decisions), test score 0.954 | overlap test: 293/300 ok |
| training-run-20261203 | `models/trial-old/best.pt` | 360 | 0.9196 (plain 0.927) | not run | validation 1/360 | 276/278 (validation) | not run | 1M steps, no slot features |
| training-run-20261203 | `models/trial-new/best.pt` | 360 | 0.9146 (plain 0.920) | not run | validation 5/360 (success 98.6%) | 270/277 (validation) | not run | 1M steps, slot features |
| swarmv2-phase0, nishant | `models/showcase/best.pt` (= `stage3-seed0`) | 360 | 0.8764 | 0.890 vs 0.951 | 9/360 (6 terrain_follow) | 263/266 | 354/360 ok, 265/266, test 0.901 | filter used on 0.023% of decisions |
| nishant | `models/stage3-seed1`, `stage3-seed2` | 360 | seed 1 0.870, seed 2 0.871 | not run | validation 4/360 and 6/360 | validation 268/277, 274/278 | not run | seed 0 validation 7/360, 270/277 |
| main | `models/showcase/best.pt` (commit 858ef95) | 140 | 0.9273 | 0.945 vs 0.970 | 0/140 | 77/80 | 140/140, test 0.945 | pipeline v5; 7 scenarios only |
| sumit | `models/showcase/best.pt` (= run 3) | 140 | 0.957 | 0.936 vs 0.970 | 2/140 (head_on 0.90) | 70/80 | not run | 7 scenarios only |
| main, dheeraj-v2, nishant, sumit | `models/previous-runs/run1..run3` | 160 / 160 / 140 | 0.496 / 0.861 / 0.957 | 0.513 / 0.815 / 0.936 vs 0.962 / 0.962 / 0.970 | 22/160, 12/160, 2/140 failures | 38/80, 66/80, 70/80 | not run | old pipelines v1-v3 |
| sumit | `models/v2/seed-0/{bptt,ppo}.pt` | Swarm-V2 | none | none | 0/36 traffic flights completed | n/a | n/a | different simulator and metrics (section 4.1) |
| Tarun, dheeraj, main-backup | none | n/a | n/a | n/a | n/a | n/a | n/a | no trained model |
| dheeraj-v2 | `models/stage1-seed0/` | n/a | none | none | none | none | none | one config + 1 log row; also old `previous-runs` |

Hand-coded baseline on the 360 set: 360/360 ok in both pipeline showcases (test score 0.9505 in swarmv2-phase0 showcase, 0.9489 in pipeline-20261203).

Remarks:

- On development seeds 1000-1019 the pipeline-20261203 model fails more (7/360: dense 4, recover_crossing 2, pillar_field 1) than on held-out test (1/360). The swarmv2-phase0 showcase shows the reverse (3/360 dev vs 9/360 test). One seed of 360 episodes swings by several failures; do not read 359/360 as a stable rate.
- Validation scores are measured on the same seeds (5000-5019) that choose `best.pt`, so they are slightly optimistic.

### 4.1 Swarm-V2 results (sumit branch, from `PROGRESS.md`; the JSON reports it names are not in the branch)

| Check | Result |
| --- | --- |
| Geometric baseline, 70 eight-drone runs, seeds 1000-1009 | all pass; worst rolling-hills tracking RMSE 0.1214 m; worst 8-drone crosswind hover RMSE 0.0299 m |
| Single-drone crosswind hover (8 m/s, 10 seeds) | RMSE 0.017-0.036 m (limit 0.20 m) |
| Learned seed-0 checkpoint (960 PPO updates, 4 stages) | 12/12 flights on hills, pillars, canyon, gates (seeds 1000-1002); **0/36** head-on, crossing, mixed flights (seeds 1000-1011); lead drone hits the first sphere 0.10-0.24 s before intercept |
| Geometric baseline on the same 36 traffic flights | 36/36; 192/192 gate crossings; 48/48 recoveries; min course clearance 0.256 m, min peer clearance 1.021 m |
| Two imitation trials on traffic | 0/9 flights each |
| Learned slot-offset planner (30,551 labels) | 36/36 regression flights and 30/30 fresh flights (seeds 1012-1021); 88/88 recoveries; 352/352 gate crossings; min course clearance 0.292 m (baseline 0.215 m); longest recovery 1.32 s (baseline 1.22 s). Uses idealized traffic tracks within 12 m and wind. |
| Live-injection pilot | 3/3 replays on seeds 1022-1024, 9/9 encounters recovered |
| `train.log` | BPTT 200 iterations, loss 0.311 -> 0.171; ego-PPO 500 updates, loss 1957 -> about 350 (mean of last 50: 349) |

`swarmv2-phase0` holds the Swarm-V2 code for phases 0-5 and run book (`make v2-*`) but no committed trained results (`models/v2`, `runs/phase5` are gitignored).

### 4.2 Multi-seed spread (nishant, pipeline v11, 18 scenarios, validation seeds 5000-5019)

| Stage | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| Stage 1 best score (steps chosen) | 0.9895 (700,416) | 0.9891 (600,064) | 0.9890 (1,000,000) |
| Stage 2 best score | 0.9232 | 0.9178 | 0.9144 |
| Stage 3 best score | 0.8764 | 0.8700 | 0.8707 |
| Stage 3 failures / episodes | 7/360 | 4/360 | 6/360 |
| Stage 3 recovered | 270/277 | 268/277 | 274/278 |
| Stage 3 slot RMSE | 0.333 m | 0.344 m | 0.322 m |
| Stage 3 wall time | 3321 s | 3371 s | 3336 s |

Only seed 0 got a held-out test. In every seed the chosen stage-3 model is the cloned start or an early PPO step (700k / 600k / 1M steps), so 1.4M PPO steps did not improve it.

---

## 5. Per-scenario breakdown

### 5.1 Best model: `practice-close` (validation seeds 5000-5019, 20 episodes per scenario)

Source: `models/practice-close/best.json` (step 8,192,000, averaged score 0.9721). All 360 episodes: 0 failures, 0 collisions, 278/278 events recovered, mean slot RMSE 0.1115 m.
The held-out test (seeds 700000-700019) is only stored as totals in `test.txt`; no per-scenario test table exists.

| Scenario | Failures | Slot RMSE (m) | Min surface clearance (m) | Recovered events | Mean recovery (s) |
| --- | --- | --- | --- | --- | --- |
| hold | 0/20 | 0.020 | 0.764 | 0/0 | - |
| follow | 0/20 | 0.020 | 0.764 | 0/0 | - |
| crossing | 0/20 | 0.110 | 0.166 | 20/20 | 1.03 |
| head_on | 0/20 | 0.126 | 0.176 | 20/20 | 1.03 |
| double_crossing | 0/20 | 0.154 | 0.166 | 40/40 | 1.02 |
| multi_crossing | 0/20 | 0.189 | 0.058 | 63/63 | 1.03 |
| recover_crossing | 0/20 | 0.157 | 0.056 | 40/40 | 1.02 |
| popup | 0/20 | 0.147 | 0.150 | 43/43 | 1.03 |
| manoeuvring | 0/20 | 0.141 | 0.047 | 32/32 | 1.03 |
| drone_failure | 0/20 | 0.041 | 0.182 | 20/20 | 1.00 |
| turn | 0/20 | 0.026 | 0.764 | 0/0 | - |
| agile_leader | 0/20 | 0.038 | 0.764 | 0/0 | - |
| gust | 0/20 | 0.023 | 0.764 | 0/0 | - |
| slalom | 0/20 | 0.244 | 0.178 | 0/0 | - |
| dense | 0/20 | 0.301 | 0.134 | 0/0 | - |
| pillar_field | 0/20 | 0.186 | 0.130 | 0/0 | - |
| canyon_run | 0/20 | 0.013 | 0.627 | 0/0 | - |
| terrain_follow | 0/20 | 0.071 | 0.241 | 0/0 | - |

Noisy-sensor test (`test.txt`, realistic sensing): 7/360 crashes: pillar_field 2, terrain_follow 2, recover_crossing 1, manoeuvring 1, dense 1.

Learning curve (validation, seeds 5000-5019; start is the parent trial13 model):

| Env steps (M) | 0 (start) | 2.05 | 4.10 | 6.14 | 8.19 (best) | 10.24 | 12.29 | 13.31 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Score | 0.9649 | 0.9689 | 0.9705 | 0.9709 | **0.9719** | 0.9716 | 0.9706 | 0.9712 |
| Slot RMSE (m) | 0.140 | 0.114 | 0.113 | 0.113 | 0.112 | 0.111 | 0.111 | 0.112 |

All validation points: 278/278 events recovered, success 100%.

### 5.2 `pipeline-20261203` (held-out test, seeds 100000-100019, official `SwarmEnv`)

Source: `models/pipeline-20261203/showcase/SUMMARY.md`. Min clearance in m.

| Scenario | Success baseline / learned / with filter | Slot RMSE (m) baseline / learned | Recovered baseline / learned | Min clearance learned / filtered |
| --- | --- | --- | --- | --- |
| hold | 1.00 / 1.00 / 1.00 | 0.014 / 0.048 | 0/0 / 0/0 | 0.764 / 0.764 |
| follow | 1.00 / 1.00 / 1.00 | 0.014 / 0.035 | 0/0 / 0/0 | 0.764 / 0.764 |
| crossing | 1.00 / 1.00 / 1.00 | 0.195 / 0.177 | 20/20 / 20/20 | 0.156 / 0.159 |
| head_on | 1.00 / 1.00 / 1.00 | 0.182 / 0.176 | 20/20 / 20/20 | 0.162 / 0.093 |
| double_crossing | 1.00 / 1.00 / 1.00 | 0.272 / 0.244 | 40/40 / 40/40 | 0.079 / 0.108 |
| multi_crossing | 1.00 / **0.95** / 1.00 | 0.287 / 0.281 | 58/58 / 55/58 | -0.023 / 0.083 |
| recover_crossing | 1.00 / 1.00 / 1.00 | 0.253 / 0.231 | 40/40 / 40/40 | 0.146 / 0.114 |
| popup | 1.00 / 1.00 / 1.00 | 0.220 / 0.210 | 38/38 / 38/38 | 0.062 / 0.119 |
| manoeuvring | 1.00 / 1.00 / 1.00 | 0.234 / 0.195 | 30/30 / 30/30 | 0.070 / 0.069 |
| drone_failure | 1.00 / 1.00 / 1.00 | 0.055 / 0.068 | 20/20 / 20/20 | 0.150 / 0.147 |
| turn | 1.00 / 1.00 / 1.00 | 0.033 / 0.059 | 0/0 / 0/0 | 0.764 / 0.764 |
| agile_leader | 1.00 / 1.00 / 1.00 | 0.150 / 0.072 | 0/0 / 0/0 | 0.764 / 0.764 |
| gust | 1.00 / 1.00 / 1.00 | 0.128 / 0.041 | 0/0 / 0/0 | 0.764 / 0.764 |
| slalom | 1.00 / 1.00 / 1.00 | 0.393 / 0.360 | 0/0 / 0/0 | 0.066 / 0.121 |
| dense | 1.00 / 1.00 / 1.00 | 0.521 / 0.421 | 0/0 / 0/0 | 0.015 / 0.120 |
| pillar_field | 1.00 / 1.00 / 1.00 | 0.285 / 0.274 | 0/0 / 0/0 | 0.052 / 0.129 |
| canyon_run | 1.00 / 1.00 / 1.00 | 0.019 / 0.068 | 0/0 / 0/0 | 0.729 / 0.729 |
| terrain_follow | 1.00 / 1.00 / 1.00 | 0.421 / 0.154 | 0/0 / 0/0 | 0.754 / 0.666 |

Acceptance checks (policy alone): no failures FAIL (359/360); recovered >= 95% within 5 s PASS (263/266); slot RMSE < 0.35 m PASS (hold 0.048, follow 0.035, turn 0.059, agile_leader 0.072 m); no failures with overlapping objects FAIL (293/300); "RL alone improved on its cloned start" PASS (start 0.883 -> 0.919).
Overlap test (seeds 110000-110099, 100 per scenario): double_crossing 99/100, multi_crossing 98/100, recover_crossing 96/100.

Stage results: stage 1 0.993 (4.0M), stage 2 0.928 (best at 5.0M, i.e. 1M into stage 2), stage 3 0.919 (best at 18.5M). Stage-2 and stage-3 validation curves swing +-0.04 between checks (stage 3: 0.78-0.92).

### 5.3 `swarmv2-phase0` / `nishant` showcase (pipeline v11, held-out test) - failures only

Learned 351/360. Failed episodes: terrain_follow 6 (seeds 100003, 100004, 100005, 100013, 100014, 100016, all terrain hits), head_on 1 (100012), manoeuvring 1 (100001), pillar_field 1 (100007). Success rates: terrain_follow 0.70, head_on / manoeuvring / pillar_field 0.95, all others 1.00. With the safety filter only the 3 object collisions disappear (terrain_follow stays 0.70). Slot RMSE learned vs baseline: hold 0.090 vs 0.014, follow 0.092 vs 0.014, agile_leader 0.250 vs 0.150, dense 0.860 vs 0.521, slalom 0.656 vs 0.393.

### 5.4 `main` showcase (7 scenarios, held-out test)

All 1.00 success; recovered 20/20 crossing, 20/20 head_on, 37/40 double_crossing. Slot RMSE learned vs baseline: hold 0.030/0.014, follow 0.029/0.014, crossing 0.278/0.195, head_on 0.294/0.182, double_crossing 0.415/0.272, turn 0.043/0.033, gust 0.185/0.128 m.

---

## 6. Quantization results

Only the pipeline showcases have quantization. `practice-close` has none (unknown size of an actor-only copy). Flight check on development seeds 1000-1019; latency is one 8-drone team step, 4 PyTorch threads.

### 6.1 `pipeline-20261203` (360 episodes, 18 scenarios)

| Precision | Size | % of checkpoint | Max action error | ms/step | Failures | Recovered <=5 s | Slot RMSE (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original (checkpoint) | 9860 KB | 100% | 0 | 1.90 | 7/360 | 263/267 | 0.172 |
| fp32 (actor only) | 1643 KB | 16.7% | 0 | 2.10 | 7/360 | 263/267 | 0.172 |
| fp16 | 828 KB | 8.4% | 0.0016 | 2.04 | 2/360 | 264/266 | 0.172 |
| int8 | 443 KB | 4.5% | 0.0431 | 1.92 | 5/360 | 265/267 | 0.173 |
| int8-dynamic (oneDNN kernels) | 443 KB | 4.5% | 0.3559 | 3.04 | 3/360 | 265/267 | 0.173 |

### 6.2 `swarmv2-phase0` / `nishant` showcase (360 episodes)

| Precision | Size | Max action error | ms/step | Failures | Recovered <=5 s | Slot RMSE (m) |
| --- | --- | --- | --- | --- | --- | --- |
| original | 9856 KB | 0 | 2.35 | 3/360 | 263/266 | 0.326 |
| fp32 | 1643 KB | 0 | 2.16 | 3/360 | 263/266 | 0.326 |
| fp16 | 828 KB | 0.0007 | 2.11 | 4/360 | 262/266 | 0.327 |
| int8 | 442 KB | 0.0226 | 2.00 | 4/360 | 259/267 | 0.321 |
| int8-dynamic | 442 KB | 0.2038 | 3.09 | 5/360 | 262/266 | 0.325 |

### 6.3 `main` showcase (140 episodes, 7 scenarios)

| Precision | Size | Max action error | ms/step | Failures | Recovered <=5 s | Slot RMSE (m) |
| --- | --- | --- | --- | --- | --- | --- |
| original | 6728 KB | 0 | 2.13 | 1/140 | 74/80 | 0.184 |
| fp32 | 1122 KB | 0 | 2.12 | 1/140 | 74/80 | 0.184 |
| fp16 | 567 KB | 0.0003 | 2.11 | 1/140 | 74/80 | 0.184 |
| int8 | 306 KB | 0.0098 | 2.17 | 1/140 | 76/80 | 0.187 |
| int8-dynamic | 306 KB | 0.0586 | 3.30 | 3/140 | 71/80 | 0.186 |

Takeaways: fp16 is free (half the size of fp32 and about the same flights). int8 is 4.5% of the checkpoint (about 0.44 MB) with max action error 0.02-0.04, and failure counts differ by only 1-4 episodes, which is within seed noise. int8-dynamic is slower (3.0-3.3 vs 1.9-2.4 ms) and less exact (max action error 0.2-0.36). No quantized variant passes all 3 verdict checks on dev seeds (2/3 or 1/3). In `previous-runs` (run 3, training.md section 42): fp16 566 KB, int8 306 KB. Swarm-V2 has its own int8 actor report (`make v2-quantize`) but no committed result.

---

## 7. Known weaknesses and next steps

Weaknesses (with evidence):

| Weakness | Evidence |
| --- | --- |
| Best model is not yet tested on the official evaluator | `practice-close` has only `test.txt` (quick batched score, seeds 700000+). No `showcase/`, no overlap test, no quantization, no safety-filter run |
| Noisy sensors cost safety | practice-close: 7/360 crashes (pillar_field 2, terrain_follow 2, dense, recover_crossing, manoeuvring 1 each), slot distance 0.180 vs 0.109 m |
| Clearance is thin in multi-object scenarios | practice-close validation min clearance: manoeuvring 0.047 m, recover_crossing 0.056, multi_crossing 0.058 (target margin 0.15 m); pipeline-20261203 multi_crossing -0.023 m |
| Overlapping objects | pipeline-20261203: 293/300 on overlap test (recover_crossing 4 failures) |
| Terrain following | swarmv2-phase0 showcase: terrain_follow 0.70 (6 terrain hits); the safety filter does not change it. pipeline-20261203 and practice-close do not show it |
| Results vary by seed and by seed set | pipeline-20261203 dev 7/360 vs test 1/360; showcase dev 3/360 vs test 9/360; stage-3 validation 0.870-0.876 across seeds |
| Safety filter leans on the teacher more in v12 | 2.679% of decisions (pipeline-20261203) vs 0.023% (v11) |
| Policy-alone check never passed on the 360 set | all three 360-set showcases fail "no failures" (351, 354 with filter, 359/360) |
| Single seed for practice | practice-close seed 2 only; parent `trial13` is in `no-push/` and not in the repo, so the run cannot be rebuilt from git |
| Swarm-V2 learned policy does not avoid traffic | 0/36 traffic flights; only the geometric baseline and the learned slot-offset planner pass |
| Docs are stale | `sofar.md`, `knowledge.md` end at pipeline v4 (28 Sep); `training.md` ends at v11 and has no practice/SHAC section; practice is documented in `README.md`, code docstrings and commit titles |
| Simulation limits | reduced-order velocity-level flight model, 8 drones, no rotor physics, scripted target; no hardware validation |

Suggested next steps (short):

1. Run `python -m swarmflow showcase models/practice-close` (official `SwarmEnv`, seeds 100000+) and the overlap test; compare with pipeline-20261203 (0.951; 359/360).
2. Run `swarmflow.stress` with and without `--safety-filter`, and noisy-sensing eval (`make eval-robust`) on practice-close.
3. Quantize practice-close (`make quantize`, fp16 first) and check the flight result; the ESP32 target needs the actor-only size.
4. Train more practice seeds (README full-day steps: 4,000 updates; keep only if score > 0.944 in the 1M-step trial) and report all seeds.
5. Add the parent `trial13` (or its recipe) to the repo so the run is reproducible.
6. Fix terrain_follow for the cloned-start models, or retire them in favour of practice-based ones.
7. Test other swarm sizes (4, 12, 16, 32), faster/larger objects, then gym-pybullet-drones before any hardware.
8. Swarm-V2: keep the slot-offset planner route; the direct-control policy needs traffic avoidance before it can be compared.

---

## 8. Where every artifact lives

"In main" = state after this consolidation. All models marked yes can be picked in the viewer's Controller list (`make run`). Branch tips: `swarmv2-phase0` d84dcd6 (66 commits), `training-run-20261203` 21ecef8 (60), `nishant` 1c71b0c (39), `sumit` 520443e (28), `main` a37db40 (13), `dheeraj-v2` f1fe03c (8), `dheeraj` af37a86 (2), `main-backup` 5edb4d0 (2), `Tarun` 25972a8 (1).

| Artifact | Branch : path | Size | In main |
| --- | --- | --- | --- |
| Best model: practice-close (`best.pt`, `best.json`, `config.json`, `finished.json`, `test.txt`, `evaluations.jsonl`, `training.jsonl`) | swarmv2-phase0 : `models/practice-close/` | best.pt 3.3 MB | **yes** |
| Showcase, pipeline v11, 18 scenarios (`best.pt`, SUMMARY.md, summary.json, test_*.json, validation.json, history/, quantized/) | swarmv2-phase0 : `models/showcase/` (same files on nishant) | best.pt about 9.6 MB | **yes** (swarmv2-phase0 version replaces the old 7-scenario `main` showcase; the old one is kept at `models/previous-runs/run0-main-showcase-20261127/`) |
| Stage models, seed 0 (pipeline v11) | swarmv2-phase0 : `models/stage{1,2,3}-seed0/` | about 10 MB each | stays (same as nishant seed 0) |
| Pipeline run 2026-12-03 (stages, showcase, checkpoints, history, quantized fp32/fp16/int8/int8-dynamic, test_overlap.json) | training-run-20261203 : `models/pipeline-20261203/` | showcase best.pt 10.1 MB; fp32 1.68 MB; fp16 0.85 MB; int8 0.45 MB | **yes**, except `checkpoints/` and `latest.pt` (about 226 MB; stay on training-run-20261203) |
| trial-old (no slot features) | training-run-20261203 : `models/trial-old/` | best.pt 3.4 MB | **yes** |
| trial-new (slot features) | training-run-20261203 : `models/trial-new/` | best.pt 3.4 MB | **yes** |
| Overnight run log and status | training-run-20261203 : `runs/overnight/{STATUS.md,overnight.log,overnight.ps1}` | small | **yes** |
| Multi-seed v11 run (seeds 1, 2 stages; preflight; logs `runs/training-multi.log`, `runs/training.log`, `runs/preflight.log`) | nishant : `models/stage{1,2,3}-seed{1,2}/`, `runs/` | about 10 MB per stage | stays on nishant |
| Seed-0-only showcase archive | nishant : `models/showcase-archive/20261201-215133/` | - | stays |
| Swarm-V2 seed-0 checkpoints and log (`bptt.pt` 1.16 MB, `ppo.pt` 0.94 MB, `train.log`) | sumit : `models/v2/seed-0/` | 2.1 MB | stays on sumit |
| Swarm-V2 code (phases 0-5, gates, benchmark) | swarmv2-phase0 : `src/swarmv2/` | - | per code merge |
| Swarm-V2 code with traffic planner, mission sim, `PROGRESS.md`, baseline results | sumit : `src/swarmv2/`, `PROGRESS.md`, `results/v2/{baseline_suite,crosswind_hover}.json` | - | stays on sumit |
| Old runs 1-3 (pipelines v1-v3) with README | main, nishant, sumit, dheeraj-v2, training-run : `models/previous-runs/run{1,2,3}-*` | - | already in main |
| Old 7-scenario showcase (pipeline v5, 140 episodes) | main : `models/showcase/` (commit 858ef95) | - | **yes**, moved to `models/previous-runs/run0-main-showcase-20261127/showcase/`; `models/showcase/` is now the swarmv2-phase0 version |
| Run 3 as `models/showcase` | sumit : `models/showcase/` | - | stays |
| Pipeline v4 stage-1 config only | dheeraj-v2 : `models/stage1-seed0/`, `models/stage1-seed0-old-20260929-113725/` | - | stays |
| BTP1_v1 results (earlier project) | main : `results/archive/`, `results/submit/` | - | in main |
| Legacy `models/best.pt`, `models/latest.pt` (about 220 KB, not produced by the current pipeline per `knowledge.md`) | dheeraj, training-run-20261203, dheeraj-v2 : `models/` | 0.2 MB | do not present |
| Docs: `guide.md`, `training.md`, `knowledge.md`, `sofar.md`, `README.md` | swarmv2-phase0 | - | see section 7 on staleness |
| No trained model | Tarun, main-backup (scaffold only); dheeraj (code only) | - | - |
