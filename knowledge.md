# SwarmFlow knowledge base

Updated 10 December 2026 for the `sumit` branch. Cross-branch training results are identified where they appear.

SwarmFlow is a simulation benchmark for decentralized drone formation flight. Each drone follows a moving reference, yields when an object crosses its path, and returns to its assigned place. The project compares learned control with a hand-coded predictive controller under the same conditions. It also includes Swarm-V2, a separate simulator that adds quadrotor attitude, motors, wind, and terrain sensing.

Start with one flight in the viewer, then follow the simulator, policy, and training sections. The saved reports contain the exact conditions and outcomes for each model. [Run the viewer](#2-run-the-viewer-and-follow-one-flight) · [Read the results](#8-model-results-and-project-history) · [Find the code](#12-file-map).

## Contents

1. [Goal and research question](#1-goal-and-research-question)
2. [Run the viewer and follow one flight](#2-run-the-viewer-and-follow-one-flight)
3. [How the repository fits together](#3-how-the-repository-fits-together)
4. [Flight model, observations and controllers](#4-flight-model-observations-and-controllers)
5. [Research papers and design decisions](#5-research-papers-what-we-took-from-each)
6. [How training works](#6-how-training-works)
7. [How evaluation works](#7-how-evaluation-works)
8. [Model results and project history](#8-model-results-and-project-history)
9. [Checkpoints, logs and viewer data](#9-checkpoints-logs-and-viewer-data)
10. [Swarm-V2](#10-swarm-v2)
11. [Reproduce an experiment](#11-reproduce-an-experiment)
12. [File map](#12-file-map)
13. [Limits and open questions](#13-limits-and-open-questions)
14. [Glossary](#14-glossary)

## 1. Goal and research question

Imagine eight drones following a gold reference marker. Each drone owns a slot, a fixed offset from the reference. When an object passes through the formation, the drones can leave those slots to avoid contact with the object and with each other. After it clears, they must settle into their original slots. The reference gives the team a common trajectory and normally follows a script. The pilot scenario lets the viewer operator steer it.

The research question is whether one shared policy, running separately on each drone's local observations, can keep the formation tighter and recover faster while matching the collision performance of a predictive classical controller. The experiment also asks how performance changes on unseen trajectories, under sensing errors, and with different swarm sizes. Earlier work demonstrates related tasks, and SwarmFlow provides its own reproducible benchmark and comparisons. [Research plan](docs/research-plan.md).

Persistent slots matter because a swarm can look well formed while individual drones have swapped places. Slot error measures whether each drone reaches its own assignment. Timing recovery after the object leaves measures whether the swarm can resume the task after yielding. A slot-only control makes it possible to check whether the disturbance actually forces an avoidance decision.

## 2. Run the viewer and follow one flight

Install uv and run these commands from the repository root. The Makefile sets up a Python 3.12 virtual environment with the project and its development dependencies. [uv installation](https://docs.astral.sh/uv/).

```sh
make install
make view
```

Open <http://127.0.0.1:8765>. On macOS, the repository also includes `Launch SwarmFlow.command`. On Windows, use `.venv\Scripts\python` for the Python commands. On `sumit`, `make run` opens the Swarm-V2 lab on port 8770. [README setup](README.md#setup-and-run).

1. Pick **Current best** under **Controller**, choose **Crossing object**, and set eight drones and seed 7. **Run** starts the continuous scene. **Reset** rebuilds the scene from the selected settings.
2. Watch the assigned slots and the drones as an object crosses. You can inject a new object with **Send a crossing object** and set its speed and radius. **Pilot reference** lets you steer the reference with the keyboard or on-screen controls.
3. Read **Live slot error** for the drones' distance from their slots and **Minimum clearance** for the smallest surface gap reached so far. **Recovered events** counts completed recoveries among encountered events.
4. Reset with the same settings and choose **Predictive baseline** to see the hand-coded strategy. Choose **Slot-only** to see what happens when the controller follows its slot without obstacle avoidance. For an exact comparison, use the seeded evaluator with the same controller settings and fixed scenario duration.
5. Below the simulator, open **Last trained** and expand **Training and validation logs**. Open a stage to see the saved log files. The panel also shows the training curves, per-check results, and scenario comparisons when a showcase report exists.

To compare an archived model in a second SwarmFlow viewer, specify its checkpoint and a different port.

```sh
.venv/bin/python -m swarmflow view --checkpoint models/previous-runs/run2-pipeline-v2/showcase/best.pt --port 8766
```

## 3. How the repository fits together

- **SwarmFlow** is the main lab in `src/swarmflow/`. A NumPy/PettingZoo simulator advances stabilized 3D velocity-controlled drones. PyTorch implements the learned policy. The same simulation contract is used by the viewer and the official-style evaluator.
- **SwarmFlow training.** This branch runs the behavior cloning and PPO curriculum. The consolidated `main` branch also includes differentiable practice, which learns through a batched flight simulator and produces SwarmFlow checkpoints.
- **Swarm-V2** is a separate Python package in `src/swarmv2/` with its own simulator, viewer, training commands, checkpoints, and evaluation gates. It simulates rigid-body flight and commands thrust and body rates. [Swarm-V2 overview](#10-swarm-v2).

The project name, training version, and checkpoint format track different things. For example, the SwarmFlow viewer on `sumit` loads the archived **pipeline v3** showcase, new curriculum runs on this branch use **pipeline v11**, and the current full SwarmFlow checkpoint format is `swarmflow-v4`. The format identifies the serialized model layout. The pipeline version identifies the training recipe. [Curriculum settings](src/swarmflow/curriculum.py) · [Checkpoint formats](src/swarmflow/policy.py).

```mermaid
flowchart LR
    Scenario["Seeded world, target and slot assignments"] --> Env["SwarmEnv state"]
    Env --> Obs["One local observation per drone"]
    Obs --> Controller["Selected controller"]
    Controller --> Action["One velocity command per drone"]
    Action --> Env
    Env --> Metrics["Failures, clearance, slot error and recovery"]
    Env --> Viewer["Browser snapshots"]
    Metrics --> Report["Evaluation reports and checkpoint selection"]
```

This loop runs once per simulation tick. The simulator owns the world and detects what happened. A controller sees observations and proposes simultaneous actions. The browser renders snapshots, so the core simulation also runs headlessly in training and tests.

## 4. Flight model, observations and controllers

### 4.1 Flight and scenarios

- **Time and motion.** The default task is 24 simulated seconds at 20 Hz, five physics substeps per command. A drone supplies three normalized velocity components. The environment caps desired speed at 3 m/s, uses a 0.28 s response time, and limits commanded acceleration to 5 m/s². Defaults are eight drones, 0.18 m drone radius, 1.25 m slot spacing, and a 3 m stand-off from the reference. These settings isolate coordination and avoidance above a stabilized flight model. [Configuration](src/swarmflow/config.py) · [Simulation loop](src/swarmflow/env.py).
- **Worlds and geometry.** Formation offsets can use grid, circle, square or triangle geometry. Worlds include flat ground, hills, canyon, and pillars. The scenario specifies what the reference and obstacles do. For example, `turn` tests reference following, `multi_crossing` tests overlapping traffic, and `terrain_follow` uses hills. Seeds reproduce procedural starts, paths and disturbances for a fixed configuration. [Scenario generator](src/swarmflow/scenarios.py).
- **Collisions.** The environment computes the closest approach between bodies along each integration segment and subtracts their radii. Checking motion between sample points catches contact that a snapshot would miss. A collision, terrain contact or world-boundary violation ends the episode. In `drone_failure`, the disabled drone continues drifting, is sensed as an object, and leaves its slot empty. The healthy drones keep their original assignments. [Environment](src/swarmflow/env.py).
- **Recovery.** Healthy drones must all be within 0.35 m of their own slots and within 0.35 m/s of the reference velocity for one continuous second. The timer starts after the disturbance clears and accounts for overlapping disturbances. The evaluation check counts recoveries within five seconds. [Recovery rules](src/swarmflow/env.py) · [Acceptance checks](src/swarmflow/evaluate.py).

### 4.2 What each drone observes

- **Own state, 17 values.** Relative slot error, own velocity, desired slot velocity, previous command, assigned slot offset, altitude, and remaining episode fraction.
- **Neighbour and object rows.** By default each set holds up to six nearby entries within 7 m. Each entry includes relative position and velocity, radius, and a validity mask. The mask separates real detections from padding, out-of-range entries, and stale packets.
- **Sensing errors.** The simulator can add position noise, row dropout, drifting GPS bias, and delayed or dropped neighbour broadcasts. Optional rays fill obstacle observations. The state used for contact and metrics comes from the simulator. The controller acts on its local measurements. [Observation code](src/swarmflow/env.py) · [Sensing settings](src/swarmflow/config.py).

### 4.3 The controllers and why each exists

- **Predictive baseline.** Samples candidate velocities, projects movement up to two seconds ahead using the flight response, and trades off tracking error, command change and predicted clearance. It provides a strong same-task reference. The demonstration teacher uses this controller with wider clearance margins so small imitation errors have room. [Predictive controller](src/swarmflow/baseline.py).
- **Slot-only baseline.** Combines reference velocity with a correction toward the slot. It provides a control experiment for obstacle scenarios. [Slot controller](src/swarmflow/baseline.py).
- **Learned policy.** One network with shared weights maps each drone's local observation to a velocity command. A self-state MLP and separate masked attention encoders summarize the neighbourhood and obstacle sets. Set pooling lets the same network handle variable detections without depending on their row order. The current curriculum adds features for gap, closing speed and closest approach, and uses multiple attention queries for overlapping objects. During evaluation it uses the deterministic squashed mean action. Some practice checkpoints also have a GRU and learn a correction on top of the slot-following command. [Policy](src/swarmflow/policy.py).
- **Learned policy with safety filter.** This opt-in mode projects a drone's command over a short horizon. By default a predicted gap below 0.1 m in the next second triggers the baseline command for at least 0.5 s. Reports label this mode separately and count the fraction of decisions it overrides. [Safety filter](src/swarmflow/shield.py).

### 4.4 What the reward teaches

The per-drone reward trades off staying alive, keeping the slot, matching velocity, maintaining clearance, and flying smoothly. In the current CPU simulator, the per-step reward is `dt * (1 - bounded_costs)`. Tracking cost is quadratic near the slot, grows linearly farther out, with a cap on the maximum slot error used by the reward. Pipeline v12 on `main` adds an extra linear penalty near the slot to discourage steady drift. Proximity costs grow as the gap shrinks and can start earlier when two bodies are closing quickly. The episode ends for the team on failure, and the failing drones receive a penalty of 100; a disabled drone in the failure scenario earns zero.

The alive term and capped costs address an early training problem. With a large negative reward every step, ending a bad episode early could be attractive to the optimizer. The bounded costs and failure penalty are designed so survival is worth more. The formal evaluation uses flight measurements rather than training return. [Reward implementation](src/swarmflow/env.py) · [Training diagnosis](training.md#3-root-causes-and-fixes).

## 5. Research papers: what we took from each

### 5.1 Flight and multi-agent benchmarks

- **Batra et al., Decentralized Control of Quadrotor Swarms with End-to-end Deep RL.** Shared local control, set-based neighbour encoding, moving spherical obstacles and formation re-establishment shaped the task and policy. Report formation error and collision outcomes separately. [Paper](https://arxiv.org/abs/2109.07735).
- **Huang et al., Collision Avoidance and Navigation for a Quadrotor Swarm Using End-to-end Deep RL.** Masked local obstacle observations and revisiting pre-collision states informed sensing and failure replay. [Paper](https://arxiv.org/abs/2309.13285).
- **Huang et al., QuadSwarm.** Seeded scenarios, variable numbers of drones, and a renderer separate from simulation informed the benchmark's organization. [Paper](https://arxiv.org/abs/2306.09537).
- **Yu et al., The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.** Cooperative PPO, parameter sharing and the local-versus-central critic comparison inform the training baseline. [Paper](https://arxiv.org/abs/2103.01955).
- **Panerati et al., Learning to Fly.** The separation between task logic and lower-level flight dynamics informed the simulation interface and the path to higher-fidelity validation. [Paper](https://arxiv.org/abs/2103.02142).
- **van den Berg et al., Reciprocal n-body Collision Avoidance.** Reasoning about relative motion inspired the baseline's geometric predictions. SwarmFlow implements sampled velocity planning, with clearance penalties applied to those predicted paths. [ORCA project](https://gamma-web.iacs.umd.edu/ORCA/).

### 5.2 Learning methods

- **Schulman et al., PPO and generalized advantage estimation.** Clipped probability ratios control the size of policy updates. GAE combines temporal-difference errors to estimate how much better an action was than expected. [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438).
- **Ross et al., DAgger, and Laskey et al., DART.** DAgger labels states visited by the student's own actions. DART perturbs demonstrations to show the student states beyond a perfect teacher flight. Both address the mismatch between demonstrations and errors the student will encounter on its own. [DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [DART](https://arxiv.org/abs/1703.09327).
- **Zaheer et al., Deep Sets, and Lee et al., Set Transformer.** Encode entities with shared weights and combine them in an order-insensitive way. [Deep Sets](https://arxiv.org/abs/1703.06114) · [Set Transformer](https://arxiv.org/abs/1810.00825).
- **PPO implementation studies and time-limit work.** Separate actor and critic, reward scaling, clipping and KL monitoring stabilize training. Bootstrapping at a time-limit truncation preserves the estimate of value at the final observed state. The source notes connect these choices to Andrychowicz, Engstrom, Huang and Pardo. [Training literature map](training.md#7-what-was-used-from-which-paper).
- **Curriculum and evaluation studies.** Bengio and Narvekar motivate introducing more difficult tasks in stages. Procgen motivates disjoint procedural seeds. Henderson and Agarwal motivate reporting variation across training seeds. [Paper notes and code map](Report/kb/reference_context/README.md) · [Reading list](training.md#17-reading-list-in-a-sensible-order).

### 5.3 Papers added in later versions

Schmitt et al. (*Kickstarting Deep RL*) informed retaining a teacher loss during early PPO updates. Mayne, Seron and Raković's work on constraint tightening motivated wider teacher margins. An MPPI-style temperature blend inspired by Williams et al. was tested and gave slower recovery in the development experiments. Wołczyk et al.'s work on forgetting during RL fine-tuning helps explain why early runs often chose a cloned checkpoint after a full PPO stage. Opt-in shielding follows the idea of checking a proposed action and substituting a controller when a risk threshold is reached. [Later experiments](training.md#34-the-experiments-that-decided-the-fix-no-full-training-needed) · [Shield implementation and reference](src/swarmflow/shield.py).

## 6. How training works

### 6.1 Imitation followed by PPO

```mermaid
flowchart TD
    Start["Start from random weights or the prior stage's best checkpoint"] --> Clone["Clone the predictive teacher"]
    Clone --> DAgger["Student flies and teacher labels its observations"]
    DAgger --> Select["Validate the cloned start and save best.pt"]
    Select --> Warm["Collect rollouts to warm up the value network"]
    Warm --> Collect["Collect fresh simulated rollouts"]
    Collect --> PPO["Estimate advantages and update with PPO"]
    PPO --> Check["Validate periodically and save checkpoints"]
    Check -->|Budget remains| Collect
    Check -->|Stage complete| Next["Start next stage or build showcase"]
```

1. **Collect demonstrations.** In the first round the teacher flies with noise applied to its actions while the supervised labels stay clean. In the DAgger rounds, the student flies and the teacher provides labels for the states it visits. Sensing randomization can corrupt the student's input while the teacher obtains clean observations of the same state.
2. **Fit the actor and warm the critic.** Behavior cloning regresses the actor toward the teacher commands. The critic estimates the future discounted reward. Training its value estimate before joint updates reduces the chance that a noisy early PPO step erases the cloned behavior.
3. **Run PPO on fresh experience.** The actor samples tanh-squashed velocity actions. Parallel environments collect the consequences, and GAE estimates how good each action was relative to the critic's prediction. PPO reuses that batch for a few epochs with clipped probability ratios. A KL threshold can stop the batch early when the policy moves too far. The training loop treats a crash as terminal and can bootstrap at a normal time limit.
4. **Fade imitation and practise difficult states.** In v11 the demonstration weight starts at 1 and reaches zero by 60% of each stage's PPO budget. Later updates use the RL objective alone. Stages 2 and 3 can restore pre-failure states and sample new rollouts there, giving the optimizer more opportunities to learn from rare failures.
5. **Validate and select.** The deterministic actor runs on the reserved selection seeds at the start, periodically, and at stage end. The checkpoint with the highest selection score is saved as `best.pt`. Each subsequent stage starts from the previous stage's `best.pt`. The separate `latest.pt` contains the state needed to continue the interrupted update sequence.

One actor is shared across drones. By default the critic uses each drone's local observation, which makes this parameter-sharing **IPPO**. The optional `--critic central` uses joint information for the value estimate, a MAPPO-style training option. Execution still uses the per-drone actor. [Training implementation](src/swarmflow/train.py) · [PPO walkthrough](training.md#11-background-concepts-with-our-drones-as-the-example).

### 6.2 Current curriculum defaults

The curriculum retains earlier scenarios as it adds complexity. The definitions below describe new runs with the current recipe. Look in the saved `config.json` for the settings that actually produced a given model.

1. **Formation, 1 million PPO environment steps.** `hold`, `follow`, `turn` and `agile_leader` teach keeping a slot as the reference moves and manoeuvres.
2. **Moving objects, 1 million steps.** Adds `crossing`, `head_on`, `multi_crossing`, `recover_crossing`, `popup`, `manoeuvring` and `drone_failure`. These exercises add timing, overlapping obstacles, and an empty slot after a drone fails.
3. **Full benchmark, 1.4 million steps.** Adds `double_crossing`, `gust`, `slalom`, `dense`, `pillar_field`, `canyon_run` and `terrain_follow`, for 18 scenarios. This adds static clutter, terrain and disturbances to the moving-object tasks.

V11 uses 16 environments × 128 ticks per update. At eight drones that is **2,048 environment steps** and **16,384 drone transitions** per full batch. The defaults include width 128, five PPO epochs, 2,048-transition minibatches, 20 selection seeds per scenario, validation every 100,000 PPO steps, and three DAgger rounds after the initial clone in each stage. Base learning rates are 0.0003, 0.0001 and 0.0001. V12 on `main` uses staggered 64-environment batches and budgets of 4, 12 and 16 million steps. [V11 defaults](src/swarmflow/curriculum.py) · [Training history](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md).

The PPO trainer discounts future rewards by 0.99 per tick and uses a GAE decay parameter of 0.95. It normalizes advantages within the collected batch, clips the policy probability ratio with a 0.2 margin, and can stop the batch early at an approximate KL above 0.03. These limits help a batch improve the policy without taking a large step away from the policy that gathered it. [PPO defaults and update](src/swarmflow/train.py).

An **environment step** advances one world regardless of the number of drones. A **transition** is one drone's contribution to that step. An **update** collects and optimizes a batch, and an **epoch** is one pass through that batch. A checkpoint inherits the counter of the previous stage's chosen weights, which can be lower than the prior stage's final training counter. Run budgets count all work and can therefore exceed the counter in the final checkpoint.

### 6.3 Training without a teacher

- **Pure PPO curriculum.** The `pipeline --no-teacher` comparison starts from scratch with PPO and uses the curriculum without demonstration collection or imitation loss. Its default output is `models/noteacher/`.
- **Differentiable practice on `main`.** The `swarmflow practice` path uses short-horizon actor-critic learning (SHAC) on `GpuSwarm`. A differentiable rollout lets reward gradients propagate through the flight response to the actions that caused it. A smooth cost grows with how far and how long the bodies overlap. The actor flies with sensor-like inputs, and the practice critic uses clean state features. A crash bank gives the learner additional practice near difficult states. The `--close` variant tightens tracking and adjusts the clearance cost so deviations can be smaller. [Practice trainer](https://github.com/GreatNerve/Drone-Swarm/blob/main/src/swarmflow/gradtrain.py) · [Batched simulator](https://github.com/GreatNerve/Drone-Swarm/blob/main/src/swarmflow/gpusim.py) · [Practice run book](https://github.com/GreatNerve/Drone-Swarm/blob/main/README.md#full-day-run-without-a-teacher-nvidia-gpu).

## 7. How evaluation works

### 7.1 Keep training, selection, development and test separate

- **Training episodes** for the SwarmFlow curriculum use scenario seeds 0–999, independent of the seed that initializes a training run.
- **Selection** uses seeds starting at 5000 to choose weights. With 20 samples the range is 5000–5019 per scenario. A better selection score is evidence on the set used to choose the model.
- **Development** checks normally start at 1000. Use these experiments to decide on reward, margins, sensing settings and noise sensitivity.
- **Held-out showcase** normally uses seeds 100000–100019 per scenario, with extra overlap checks starting at 110000 in newer reports. Practice's quick GPU report uses a separate held-out set starting at 700000. Compare controllers on the same scenario list, seed list, sensor settings and simulator. [Evaluation and scoring](src/swarmflow/evaluate.py) · [Showcase construction](src/swarmflow/curriculum.py).

### 7.2 Read each metric for what it measures

- **Success rate** is the fraction of episodes completed without failure. **Minimum surface clearance** is the tightest measured gap, with a negative value indicating overlap.
- **Slot RMSE** is root-mean-square distance from each drone to its own assigned place, aggregated over the episode. **Centroid RMSE** measures team position, which can look good when individual slots are wrong.
- **Recovery** counts disturbances and records how quickly the healthy swarm resettled. The main check needs at least 95% within five seconds. Some report tables show all eventually recovered events, so use the check's count when discussing the five-second target.
- **Undisturbed precision** requires mean slot RMSE below 0.35 m on the applicable formation scenarios. The standard listed scenarios are `hold`, `follow`, `turn` and `agile_leader`. Report safety, precision and recovery together.
- **Extra checks in newer showcases** include the separate overlapping-object stress set and whether a validation checkpoint after imitation ended beat the cloned start. The latter is computed from selection logs.

The plain reporting score is `mean_success - 0.25 * mean_capped_slot_RMSE - 0.25 * (1 - recovered_fraction)`. The first two terms average across scenarios, capping each scenario's mean slot RMSE at 2 m. The last term uses event counts across the suite and contributes no penalty when events are absent. A score of 1 is ideal. Checkpoint selection can further subtract half the mean shortfall below 0.15 m for the minimum gaps in scenarios with recovery events. Check `score` or `plain_score` in `best.json` and the matching evaluator before comparing numbers. [Score implementation](src/swarmflow/evaluate.py).

### 7.3 What each test level establishes

1. **Regression tests** exercise seeded simulation, collision detection, observations, learning math, checkpoint continuation, and the viewer API. Swarm-V2 has a separate test group.
2. **Baseline and slot-only experiments** check whether the task discriminates between controllers. The early eight-drone baseline completed 24/24 tested flights and recovered 12/12 disturbances, while all 9 slot-only obstacle flights collided. That is evidence for the small early benchmark. [Baseline validation](docs/validation.md).
3. **Smoke training** proves the collect, update, save, reload and report path runs on a small budget.
4. **Showcase tests** evaluate the selected model against the baseline and optionally its filtered variant. **Stress and robustness** checks vary scenario, sensing or drone count to expose differences a nominal suite can miss. Save the per-episode reports so that rare failures can be traced. [Numbered suite](src/swarmflow/suite.py) · [Stress cases](https://github.com/GreatNerve/Drone-Swarm/blob/main/src/swarmflow/stress.py) · [Benchmark](src/swarmflow/benchmark.py).

## 8. Model results and project history

### 8.1 Models on `sumit` and `main`

- **Default for SwarmFlow on `sumit`, pipeline v3.** `models/showcase/best.pt` completed **138/140** episodes on seven scenarios, recovered **70/80** disturbances within five seconds using that run's rule, and scored **0.936** against **0.970** for the baseline. [Branch showcase](models/showcase/SUMMARY.md).
- **Default on `main`, pipeline v11.** The consolidated `main` branch uses its own checkpoint at `models/showcase/best.pt`. On 18 scenarios × 20 CPU `SwarmEnv` test seeds, it completed **351/360** episodes, recovered **263/266** disturbances within five seconds, and scored **0.890** against the baseline's **0.951**. The filtered variant completed **354/360**. Six of the policy's nine failures occurred in `terrain_follow`. [Main showcase](https://github.com/GreatNerve/Drone-Swarm/blob/main/models/showcase/SUMMARY.md).
- **December 3 curriculum model, pipeline v12.** `models/pipeline-20261203/showcase/best.pt` completed **359/360** episodes on the held-out CPU evaluator and scored **0.951** against the baseline's **0.949**. It recovered **263/266** disturbances within five seconds and completed **293/300** on the separate overlap test. With the filter it completed **360/360** and recovered **266/266**, with overrides on **2.679%** of drone decisions. The post-imitation validation did beat the cloned start in its final stage. [December 3 showcase](https://github.com/GreatNerve/Drone-Swarm/blob/main/models/pipeline-20261203/showcase/SUMMARY.md).
- **Practice-close, GPU evaluation.** `models/practice-close/best.pt` scored **0.9729**, with **0/360** crashes, **0.109 m** slot distance and **277/277** recovered events in the quick perfect-sensing GPU test. With sensing errors it scored **0.9328**, with **7/360** crashes, **0.180 m** slot distance and **274/277** recovered. A matched CPU showcase and overlap report remain open for this model. The saved run started from a parent checkpoint outside this checkout. [Practice test](https://github.com/GreatNerve/Drone-Swarm/blob/main/models/practice-close/test.txt) · [Run provenance](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md).
- **Archived November showcase, pipeline v5.** This model completed **140/140** on the earlier seven-scenario benchmark and scored **0.945** against **0.970**. It recovered **77/80** disturbances within five seconds. This smaller scenario set has its own conditions. [November showcase](https://github.com/GreatNerve/Drone-Swarm/blob/main/models/previous-runs/run0-main-showcase-20261127/showcase/SUMMARY.md).
- **Practice trials.** The short `trial-old` and `trial-new` experiments compared variants without and with extra slot features. Their best clearance-aware validation scores were **0.9196** and **0.9146**. Both were short runs and the recorded figures are selection scores. [Training results](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md#4-results-across-all-branches-and-models).

The December model has the strongest **stored CPU showcase score** among the 18-scenario learned models in the consolidated results. The default viewer choice comes from the `models/showcase/` location. The practice score was measured on different seeds and a different simulator. A matched test is needed to rank it against those CPU results.

### 8.2 Why the design changed

- **BTP1, September 18–21.** The earlier attitude-level project combined stabilization, coordination and avoidance. Its archived gates failed and made it hard to isolate what the policy had learned. SwarmFlow began with a stabilized velocity-level task and an interpretable baseline. [Earlier run archive](results/archive/) · [Submitted result](results/submit/result.md).
- **Early SwarmFlow smoke runs, September 27.** Very short runs showed that training and reload worked, but the policy often crashed or drifted. The rebuild added larger batches, a separate critic, capped rewards, DART/DAgger, learning-rate schedules and selection checkpoints. [Smoke experiment](docs/training-demo.md) · [Early diagnosis](training.md#2-what-the-old-training-actually-did-evidence-from-the-saved-runs).
- **Runs 1–3, September 27–28.** The successive held-out scores were **0.513**, **0.815** and **0.936**, on the scenario sets saved with each run. Run 1 collapsed when it entered obstacle stages after cloning on formation tasks only. Later runs cloned per stage and used a demonstration loss during early PPO. Grazing failures exposed how little spare clearance the teacher left, leading to wider demonstration margins. Overlapping crossings also motivated the revised recovery timer. [Previous runs](models/previous-runs/README.md).
- **Pipelines v4–v5.** Wider teacher margins, overlap-aware recovery, clearance-aware checkpoint selection, robust resume and separate filtered results made longer runs easier to interpret. The November seven-scenario showcase used v5. [Training notes on resume and filtering](training.md#part-f-training-version-5-robust-runs-exact-resume-safety-filter-quantization--current).
- **Pipelines v6–v11.** Added multi-object attention, harder scenarios, sensing randomization, terrain, and imitation that fades to zero. V11 increased parallel environments and separated their random streams. The recorded three-seed v11 comparison showed stage-3 validation around 0.870–0.876; one of those seeds received a held-out showcase. [Recipe history](src/swarmflow/curriculum.py) · [Multi-seed results](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md#42-multi-seed-spread-nishant-pipeline-v11-18-scenarios-validation-seeds-5000-5019).
- **Pipeline v12 and practice, December 3.** Staggered 64-environment batches, reduced exploration in the harder stages, extra pressure to stay close to the slot and longer budgets produced the December PPO result. The practice experiments explored learning directly through simulated dynamics. The consolidated `main` branch keeps these checkpoints and the earlier showcases available for comparison. [Training results and artifact locations](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md).

## 9. Checkpoints, logs and viewer data

### 9.1 Find the evidence for a run

A SwarmFlow curriculum run normally writes `models/stageN-seedS/`. Use the same output and invocation to continue it after a clean stop.

- `config.json` records the run recipe, scenario list, initial checkpoint and target step count.
- `training.jsonl` contains behavior-cloning rounds, PPO updates, or practice updates when using the `main` practice trainer. Check recent failure rate, slot error, reward, and throughput together.
- `evaluations.jsonl` contains validation records. These show the cloned start, later deterministic evaluations, the checkpoint score and the reason for each evaluation.
- `best.pt` is the highest-scoring actor checkpoint for viewing, evaluation or initializing a later run. `best.json` records when it was selected and how it scored.
- `latest.pt` is the resumable checkpoint. The curriculum can store optimizer, RNG, rollout and progress state alongside the weights. `checkpoints/` can hold periodic snapshots, and `finished.json` marks a completed stage. Some archives only ship the selected weights and evidence.
- `showcase/` copies the chosen `best.pt`, the stage chain under `history/`, the evaluation reports, and `summary.json` / `SUMMARY.md`. Use this bundle to trace a viewer result to its training and held-out evidence. [File I/O](src/swarmflow/files.py) · [Guide to stored results](guide.md#3-where-the-results-are-stored).

An actor-only export keeps inference weights and omits the optimizer and critic. The quantization commands compare fp32, fp16, int8 weight storage, and dynamic int8 variants against the original. File size, latency, action error and flight performance answer different questions. Check the report for the backend, seeds, and whether the controller was filtered. [Quantization code](src/swarmflow/quantize.py) · [December 3 quantization report](https://github.com/GreatNerve/Drone-Swarm/blob/main/models/pipeline-20261203/showcase/quantized/QUANTIZATION.md).

### 9.2 What the viewer reads

The local Python HTTP server serves a plain JavaScript and Canvas interface. `/api/models` tells it which trained checkpoints can be selected, `/api/state` supplies the current flight state, and endpoints such as `/api/reset` and `/api/step` run the simulation. A custom `--checkpoint` opens another saved model. The default chooser prefers the showcase; when it is absent, the chooser can use a best stage checkpoint. [Viewer server](src/swarmflow/server.py) · [Browser application](src/swarmflow/web/app.js).

**Last trained** follows the loaded checkpoint. A recorded training timestamp takes precedence. Legacy showcases with recorded commit information can show the date by which the model existed. The **Model trained successfully** badge appears when the readable checkpoint records a training timestamp or a positive step count. Judge performance using the individual acceptance checks, metrics and recorded seed sets.

`/api/model` supplies the chart series and showcase comparison. The charts sample long PPO series for display. Expanding **Training and validation logs** requests `/api/model/logs`, which returns the recorded `training.jsonl` and `evaluations.jsonl` for the selected checkpoint's stages. The log view includes the complete saved entries; the newest stage opens first. **Refresh** rereads the report and any open logs. Without the stage history files, a checkpoint can still supply a policy for viewing. [History resolution and report](src/swarmflow/curriculum.py) · [Panel markup](src/swarmflow/web/index.html).

## 10. Swarm-V2

Swarm-V2 addresses the flight-control question introduced by rigid-body physics, motor lag, wind, downwash and terrain. Its state includes position, attitude, linear and angular velocity, and motor thrust. An action specifies collective thrust and body rates (CTBR). The geometry and physics packages make it possible to test formation flight, route completion and obstacle handling under the same mission conditions. [Dynamics](src/swarmv2/sim/torch_physics.py) · [Missions](src/swarmv2/sim/mission.py).

- **Single-drone warm start.** Differentiable training through simulated flight first trains an ego policy and wind estimator. Single-drone Beta-PPO then improves the bounded command policy. `make train-ego` runs both and saves `bptt.pt` and `ppo.pt` under `models/v2/seed-0/` with the default seed. [BPTT trainer](src/swarmv2/train/train_bptt.py) · [Ego PPO](src/swarmv2/train/train_ego_ppo.py).
- **Eight-drone swarm PPO.** `make train` initializes the swarm from the ego checkpoint and trains with shared policy weights. The curriculum progresses from hills to pillars and gates, then canyon and traffic, and finally a mixed mission. The default budgets are eight parallel worlds and 240 updates per stage. `swarm.pt` saves optimizer and active mission state for resuming. [Swarm trainer](src/swarmv2/train/train_ppo.py) · [Curriculum](src/swarmv2/train/curriculum.py).
- **Geometric baseline.** A hand-coded controller provides a reference. On scripted traffic courses it can plan offsets from the course trajectory using the simulator's traffic paths. The same mission and evaluation rules apply to learned flight. [Baseline controller](src/swarmv2/controllers/mission_baseline.py) · [Evaluator](src/swarmv2/eval/swarm.py).
- **Learned slot-offset planner.** The planner learns how far to shift slots sideways or vertically from geometric demonstrations. The geometric controller follows the adjusted slots. This path uses idealized simulated traffic tracks within 12 m, with wind supplied to the geometric controller. The viewer records injected encounters and their times for replay through training and validation. [Planner](src/swarmv2/policy/traffic_planner.py) · [Training](src/swarmv2/train/train_traffic.py) · [Recording format](src/swarmv2/sim/traffic_recording.py).
- **Results.** The recorded direct-control swarm completed 12/12 terrain-course trials and 0/36 traffic trials. The geometric baseline completed 36/36 on the same traffic set. The learned slot-offset planner completed 36/36 regression and 30/30 fresh flights, with 88/88 recoveries across both groups. These are V2 simulation results with their own seed sets and controller modes. [Branch progress and evidence](PROGRESS.md).

Use `make run` for the V2 viewer, `make eval-swarm` for validation, or `make v2-train-smoke` to check training and resume. `make train-traffic`, `make eval-traffic` and `make view-traffic` exercise the slot-offset planner. Use `make view` for the separate SwarmFlow velocity-level lab. [V2 quick start](README.md#swarm-v2-quick-start) · [Traffic planner](README.md#learned-traffic-planner).

## 11. Reproduce an experiment

**Sanity-check the code and training path.** The numbered tests have descriptive names and write their outputs under `runs/tests/`. A smoke pipeline uses tiny budgets and a separate output location.

```sh
make test
make test-list
make test-3
.venv/bin/python -m swarmflow pipeline --smoke --models runs/knowledge-smoke --device cpu
```

**Start and resume a curriculum run.** A full curriculum run can take hours. `make preflight` runs small checks and estimates timing for your machine. `--device auto` chooses CUDA, MPS or CPU as available. Use the same command and output folder after Ctrl+C to continue from saved state. For an NVIDIA run, confirm your PyTorch installation supports CUDA.

```sh
make preflight
.venv/bin/python -m swarmflow pipeline --models runs/curriculum-seed0 --seeds 0
.venv/bin/python -m swarmflow status --models runs/curriculum-seed0
```

Use `make run-train` to watch the SwarmFlow pipeline in the viewer. `make train-session HOURS=2` bounds the run to a training session, and `make train-full-multi` runs several independent training seeds. These Make targets use the project's normal model locations. [Training run book](guide.md).

**Evaluate a checkpoint and save the conditions.** Use a named output so you can compare results later. The first command builds a showcase from a saved stage into its own folder. The second checks the branch's default checkpoint with simulated sensing errors on development seeds.

```sh
.venv/bin/python -m swarmflow showcase models/stage3-seed0 --output runs/seed0-showcase
.venv/bin/python -m swarmflow eval --policy learned \
  --checkpoint models/showcase/best.pt \
  --scenarios crossing multi_crossing terrain_follow \
  --realistic-sensing --seed-start 1000 --seeds 20 --output runs/sumit-robust.json
```

Use `--safety-filter` for a labeled filtered evaluation or `--trace` for flight snapshots. `python -m swarmflow compare` accepts two evaluation JSON files. A repeatable comparison records the exact checkpoint, controller/filter mode, simulator, scenario, seed range, formation size, sensing flags and evaluator version. [CLI options](src/swarmflow/cli.py).

## 12. File map

- **Entry points and setup.** `pyproject.toml` declares packages and dependencies. `Makefile` provides common tasks. [Project configuration](pyproject.toml) · [Commands](Makefile).
- **SwarmFlow simulation.** `config.py` sets the contract, `scenarios.py` builds worlds and trajectories, `env.py` owns dynamics, sensors, reward and recovery, and `geometry.py` contains the vector and swept-distance helpers. [Simulator package](src/swarmflow/).
- **Control and learning.** `baseline.py` and `policy.py` map observations to commands. `train.py` implements cloning and PPO, `parallel.py` handles rollout/evaluation work, and `curriculum.py` coordinates stages and builds the showcase. On `main`, `gpusim.py` and `gradtrain.py` implement practice. [Training code](src/swarmflow/train.py) · [Curriculum](src/swarmflow/curriculum.py).
- **Measurement and tooling.** `evaluate.py` aggregates episodes and compares controllers. `suite.py` defines the numbered tests, `stress.py` on `main` probes harder cases, `benchmark.py` builds report figures and summaries, `preflight.py` checks the run path, and `quantize.py` exports and evaluates actor variants. [Evaluator](src/swarmflow/evaluate.py) · [Tests](tests/).
- **Viewer.** `server.py` owns the live state and HTTP routes. `web/` contains the markup, styles and browser code. V2 has its own viewer in `src/swarmv2/viewer/`. [SwarmFlow assets](src/swarmflow/web/) · [V2 viewer](src/swarmv2/viewer/).
- **Evidence.** `models/` holds checkpoints and saved summaries, `runs/` holds experiment outputs, and `results/` holds the BTP1 archive. `Report/` contains the LaTeX report, figures and research notes. [Training inventory](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md#8-where-every-artifact-lives) · [Report files](Report/Final_Submission/README.md).
- **Further reading.** The setup and run book are in `README.md` and `guide.md`. `training.md` explains the algorithm and previous recipe changes. `TRAINING_RESULTS.md` gives the branch-level, per-scenario, and quantization evidence. [Setup](README.md) · [Guide](guide.md) · [Training walkthrough](training.md) · [Training results](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md).

## 13. Limits and open questions

- **Flight fidelity.** SwarmFlow studies coordination at the velocity level. Its displayed drone tilt is illustrative. V2 adds rigid-body physics, but both sets of reported experiments are simulated. Hardware performance requires separate validation.
- **Perception and communication.** The policies use modeled measurements, bounded detection sets, and a shared reference. Noisy sensing has already reduced completion on the practice checkpoint. Different sensor delays, terrain measurements, or swarm sizes need their own repeatable tests.
- **Rare failures and comparisons.** Even 360 successful episodes cover a finite distribution. Keep overlapping-object and noisy-sensing tests separate from nominal marks, and report score, failure counts, recovery and clearance together. A filter changes the controller being evaluated.
- **Reproducibility.** The archived runs span multiple pipeline versions and branches. Use each run's stored config and reports. Some archives omit intermediate optimizer state, and the practice-close parent checkpoint is absent from the checkout.
- **Open comparisons.** The main gaps are a matched CPU showcase for practice-close, broader practice seed coverage, and learned V2 traffic performance. The reports also identify close clearances around overlapping objects and terrain-sensitive failures. [Evidence and open comparisons](https://github.com/GreatNerve/Drone-Swarm/blob/main/TRAINING_RESULTS.md#7-known-weaknesses-and-next-steps).

## 14. Glossary

- **Actor** is the network that chooses a command. **Critic** is a training network that estimates future reward.
- **Baseline** is a hand-coded comparator. **Teacher** is the controller supplying imitation labels.
- **Behavior cloning** fits the actor to demonstrated actions. **DAgger** adds labels on states the learner visits. **DART** uses perturbations during demonstrations.
- **PPO** means Proximal Policy Optimization. **IPPO** uses local value estimates, and a **central critic** can use joint swarm information during training.
- **GAE** means generalized advantage estimation. It estimates how an action compares with the expected return from the state.
- **SHAC** means short-horizon actor-critic. Here it differentiates return through a short simulated flight.
- **BPTT** means backpropagation through time. V2 uses it to train through an unrolled dynamics sequence.
- **Slot** is a drone's assigned target-relative position. **Slot RMSE** measures tracking error in metres. **Recovery** requires a continuous period within both position and velocity tolerances.
- **Clearance** is the gap between surfaces. **Shield** or **safety filter** is a controller wrapper that can intervene based on predicted risk.
- **Selection seeds** choose a checkpoint. **Held-out seeds** are reserved for measuring the resulting policy. **Showcase** is the checkpoint bundle with that measured comparison.
- **6-DoF** means three translational and three rotational degrees of freedom. **AGL** means above ground level. **CTBR** means collective thrust and body rates.
