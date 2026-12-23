# Reinforcement Learning for Drone Swarms: Limitations of Recent Work and How We Can Improve Them

**Project:** SwarmFlow (B.Tech Project), formation flight of 8 drones with obstacle avoidance and recovery
**Date:** 23 December 2026
**Purpose:** Explain what recent papers could not do, what they leave as future work, and what our project can improve.

---

## 1. Summary

**What was reviewed.** 35 papers, published or revised between 2024 and December 2026. Older papers (2021 to 2023) are listed only as background. Full notes on every paper, with the authors' exact words and page numbers, are in [paper_notes.md](research%20paper/paper_notes.md).

**Main limitations found**

| # | Limitation of recent work | Clearest evidence |
| --- | --- | --- |
| 1 | Formation recovery is not measured properly | The one paper that focuses on recovery time [4] never defines it |
| 2 | Communication is assumed perfect, or tested only mildly | Xie [1] and Li [2] both leave delay as future work |
| 3 | Performance falls quickly as the team grows | Success falls from 98.6% with 2 drones to 63.2% with 3 in [13] |
| 4 | Moving obstacles are often promised but not tested | PanoDP [10] mentions them in the abstract, but tests only static ones |
| 5 | Learned policies have no safety guarantee | GCBF+ [16] says its network cannot be formally verified |
| 6 | Simulation is far ahead of real flight | RL-trained swarms have flown with at most 8 real drones [21] |

**Where our project stands.** Our best model had no crash in 360 flights with perfect sensors. In a new test made for this report it also flew safely with 4, 12 and 16 drones, although it was trained only with 8. The same test showed two weaknesses:

- **GPS error is the main danger.** With twice our normal GPS error, 34 of 180 flights crashed; with three times, 77 of 180. The cause is slow drift that differs from drone to drone.
- **Our recovery-time measure starts too late,** so it cannot show how fast the swarm recovers (Section 5.2).

All of these results come from a simplified simulator.

**What we propose**

1. **Correct our recovery measure** and use it as a benchmark for return to the same slot.
2. Make the swarm safe under **GPS drift**, using a position reference shared by all drones. A first test cut crashes between drones sharply (Section 6.2).
3. Replace the present safety switch with a **smallest-change safety filter**.
4. Test **larger and denser teams** than 16 drones.
5. Move the policy to **full drone physics with realistic downwash** (air pushed down by a drone above).

**Important for our thesis.** Flying in formation, avoiding moving obstacles, returning to a fixed slot, and training through differentiable physics have each been published already. Our contribution must be stated more narrowly (Section 5.4).

---

## 2. How the review was done

- **Selection.** Papers had to be recent and related to at least one part of our project: formation, avoidance, safety, communication, drone failure, or transfer to real drones.
- **Reading.** The full text of each paper was read from beginning to end with AI assistance. Quoted sentences were checked automatically against the paper text.
- **Marking.**
  - **Stated** means the authors say it themselves.
  - **Observed** means we concluded it from their setup or results.
- **Sources.** Papers came from web search, arXiv and journal sites. Google Scholar blocked automated access, so the searches in Appendix B should be repeated by hand.

---

## 3. Paper-by-paper limitations, future work and improvements

Sections 3.1 to 3.4 cover the papers closest to our work in detail. Section 3.5 covers the rest briefly. The improvement ideas in this section are **ours** and have not been tested.

### 3.1 Formation flight and recovery

#### [1] Xie et al., formation with static and dynamic obstacles (2025)

Three drones fly as a triangle and avoid columns and thrown balls. Trained with MAPPO, tested on real Crazyflies.

- **Stated limitations:** assumes perfect communication; no vision; the policy runs on a ground computer.
- **Observed limitations:**
  - Only 3 drones, and they have no fixed slots, so return to the same slot is never tested.
  - Collision-free rate falls from about 0.89 to about 0.51 as balls increase from 1 to 5. The paper calls this "only a slight degradation".
  - Real tests used 10 trials per case, too few to separate 0.7 from 0.6.
- **Future work:** vision-based policy; robustness to communication delay.
- **How to improve:** give the policy the *age* of each neighbour's message, train with random delay and loss, and add a small memory.

#### [2] Li et al., narrow passages (November 2026)

A leader and 2 to 4 followers squeeze through gaps and widen again. **This is the closest paper to our behaviour**, because each follower has a fixed position.

- **Stated limitations:** 2D motion model; ideal LiDAR and communication; same maps for training and testing; at most 4 followers; leader is a single point of failure; recovery is not guaranteed.
- **Observed limitations:**
  - Recovery is shown in example paths but never counted or timed.
  - Slot error is measured only in successful flights, and only when the slot is free of obstacles. The hardest moments are left out.
  - Success on the hardest moving-obstacle map falls from 90% with 2 followers to 73% with 4.
- **Future work:** noise, delay, packet loss, wind, 3D models, larger teams, hardware.
- **How to improve:** start a clock when the slot becomes free, report recovery rate and time, and remove the single leader.

#### [3] RSC, rigid formation flocking (June 2026)

25 drones follow a moving target, pass static obstacles and rebuild the formation. Trained by imitation (DAgger).

- **Stated limitations:** performance drops with team size; long predictions drift.
- **Observed limitations:**
  - Collisions cause most of the remaining failures: 14.5% of runs with 25 drones.
  - Drones may swap roles, so it does not test return to the same slot.
  - Its "formation time" mixes first assembly with recovery.
- **Future work:** moving obstacles; high packet loss and latency.
- **How to improve:** fine-tune with RL using a clearance penalty, and re-plan at every step.
- **Warning for us:** without role swapping, success fell from 83% to 49.5%, mainly through deadlock. Our slots are fixed, so larger teams may show the same problem.

#### [4] IVYA-Nash, formation recovery strategy (2025)

An optimisation method, not learning. It reports a recovery time of 6.4 s, against 7.1 to 7.8 s for other methods, and flies 20 real drones indoors.

- **Stated limitations:** indoor tests only; moving external objects not modelled; larger swarms need more computing.
- **Observed limitations:**
  - **Recovery time is never defined:** no start, end or tolerance.
  - No recovery rate, number of trials or spread is given.
  - The 6.4 s comes from MATLAB, not from flight.
- **Future work:** dynamic obstacles, outdoor tests, and **adding reinforcement learning**.
- **How to improve:** define recovery by events, count failures, and report the median and the slowest 5%.

#### [6] Resilient formation with graph attention (2024)

Keeps formation when communication is jammed; 5 real Tello drones.

- **Limitations:** none stated as a section. We observed no obstacles, only on/off jamming (no random loss or delay), a central computer, and 10 test episodes.
- **Future work:** none stated.
- **How to improve:** replace its "under attack" switch with message age and memory.

### 3.2 Swarm navigation

#### [9] LEARN, onboard navigation on tiny drones (November 2025)

6 real Crazyflies, with all computing on board.

- **Stated limitations:** no memory or map; assumes mostly static surroundings; fast objects and wind may defeat it; more collisions than its main rival at 16 drones.
- **Observed limitations:**
  - The success gain (44 against 39 of 50 flights) is not statistically significant.
  - Whole-team success is only 16% at 24 drones.
  - The conclusion claims formation tracking, but **the paper contains no formation test**.
- **Future work:** larger teams, more sensors, memory for moving surroundings.
- **How to improve:** add a small memory and train with crossing obstacles.

#### [10] PanoDP, 360° depth and differentiable physics (March 2026)

Trained through a differentiable flight model with 4 to 8 drones, tested with up to 512 in simulation.

- **Stated limitations:** only round, static obstacles; speeds up to 3.25 m/s.
- **Observed limitations:**
  - The abstract promises "dynamic" obstacles, but no result includes one.
  - "Success" does not check that the drone reached its goal.
- **Future work:** moving obstacles, higher speed, real drones with noise and latency.
- **How to improve:** give obstacles a velocity in the training loss and penalise the predicted closest approach.

#### [11] Communication-free LiDAR swarm (January 2026)

Followers use only LiDAR, with no radio.

- **Stated limitations:** in narrow gaps success falls from 97% with 4 followers to 46% with 10; detection only to about 10 m.
- **Observed limitations:** no moving obstacles; each real scene was flown once.
- **Future work:** larger swarms; changing roles.
- **How to improve:** let drones stack at different heights in gaps.

#### [12] Back to Newton's Laws (2024)

Trains vision policies through a simple point-mass model; 6 real drones cross a gate.

- **Stated limitations:** ordinary back-propagation fails because gradients explode; the swarm test needs motion capture.
- **Observed limitations:** no formation task; number of real swarm runs not given; no noise or delay test.
- **Future work:** new applications only.
- **How to improve:** combine its gradient decay with a learned value function, and randomise the delay.

#### [13] Golden Snitch (2025) and [14] Superhuman Racing (June 2026)

Fast multi-drone flight.

- **Limitations:**
  - In [13], success falls from 98.6% (2 drones) to 63.2% (3 drones) on the hardest track. Input size is fixed by team size.
  - In [14], race completion falls to 56% with 8 drones after training with 4. Its "50% fewer collisions" is against a policy that cannot see other drones.
  - Both need motion capture.
- **Future work:** [13] names **formation flight** as open work. [14] names camera-based sensing.
- **How to improve:** train with a random number of drones and an attention encoder.

### 3.3 Safety

#### [16] GCBF+ (2025)

Learns a safety function on a graph; trained with 8 agents, tested on up to 1024; 8 real drones.

- **Stated limitations:** cautious behaviour; deadlocks; the network cannot be formally verified; identical agents only.
- **Observed limitations:** no noise, delay or packet-loss test. In 2D cases with over 1000 agents, safety is about 55 to 66%, below the 80% given in the conclusion.
- **Future work:** a planner that resolves deadlocks; verification; mixed teams.
- **How to improve:** detect a deadlock and add a small sideways motion.
- **Warning for us:** the paper notes that an earlier design that *switched* between controllers "led to undesirable behavior and deadlocks in certain situations". Our present filter also switches.

#### [17] Payload transport with safe RL (July 2026)

- **Stated limitations:** flat 2D motion; decentralized control imitated on one computer.
- **Observed limitations:** safety falls from 76.2% to 61.4% when only 5% of messages are dropped.
- **Future work:** other cables and loads; full 3D.
- **How to improve:** enlarge the safety distance using tracking error, sensing error, and speed multiplied by delay.

#### [18] SCOPE, [19] AttentionSwarm and [20] SafeSwarm

- **[18] SCOPE:** with moving obstacles about 39% of episodes fail, and its gain over the next method is within one standard deviation. One central optimisation controls all 4 drones.
- **[19] AttentionSwarm:** the abstract says safety is "formally" guaranteed, but the method applies it only as a "soft constraint" during training. The main trials use 4 drones and static obstacles.
- **[20] SafeSwarm:** the crowd is treated as static, and the safety network is not described.
- **How to improve:** use a real run-time safety filter on each drone, and compare it with simple penalties over several seeds.

### 3.4 Physics, communication and failure

#### [21] Simulator-to-simulator gap (21 December 2026)

Moves a point-mass policy into gym-pybullet-drones. **This is the closest paper to our next step.** It is a new preprint by a single author and has not been peer reviewed.

- **Stated limitations:** no real drone flown; airflow model tested at only two points; no radio delay.
- **Observed limitations:** slow task (at most 1 m/s per axis); no moving obstacles.
- **Future work:** fly one policy on 2, 4, 8 and 12 real drones.
- **Lessons for us:**
  - The simulator's built-in downwash is far too strong: it cost 35.6 points at 8 drones, against 0.1 with a corrected formula.
  - Its standard controller fails when the velocity command jumps by more than about 1.2 m/s. Ours can reach 3 m/s.

#### [26] Downwash measurements (2025) and [27] ProxFly (2025)

- **[26]** measures real downwash. A Crazyflie about 13 cm below another loses about 35% of its thrust. **Limitation:** one small drone type, and it gives an air-speed model, not a force model.
- **[27]** learns a correction for flying close together. **Limitation:** only two drones, and its average position error is about 10% worse than a classical controller.
- **How to improve:** fit a simple force formula to the data in [26] and add it to our simulator.

#### [28] IB-CEMARL, communication-efficient swarm RL (2026)

- **Stated limitations:** 2D point model; simple radio.
- **Observed limitations:** each message is lost independently, with no bursts and no delay. At 50% loss, three of its baselines do worse than using no communication at all.
- **Future work:** 3D, obstacles, latency, hardware.
- **How to improve:** test *burst* loss, where the radio is dead for a full second or more.

#### [29] TAG-MAPPO, recovery after drone failure (2026)

- **Stated limitations:** none.
- **Observed limitations:** "over 90% recovery within 15 steps" is claimed only in the abstract, without a definition or a table. Its rural coverage curve keeps falling after the failure.
- **Future work:** satellite links; secure communication.
- **How to improve:** compare matched flights with and without the failure.

### 3.5 Other papers, in brief

| Paper | Main limitation | Future work |
| --- | --- | --- |
| [5] DMPC + MAPPO, 2025 | 2D; claims "almost 100%" success, but the result is 86% | 3D; faster reconfiguration |
| [7] 3D swarm avoidance, 2024 | Central formation controller; one run per case; no noise | Learning-based version |
| [8] Barrier affine formation, 2026 | One simulation with no outside obstacles | Directed networks |
| [15] ND-MARL consensus, 2026 | The 250-agent result is for particles; no collision term | None stated |
| [22] SimpleFlight, 2025 | Single drone; motion capture | Visual randomisation |
| [23] DiffAero, 2025 | Multi-drone support advertised, but tests use one drone | Multi-agent coordination |
| [24] Real-world learning, 2026 | One drone; no obstacles; accurate state assumed | Safe exploration; sensing limits |
| [25] MuJoCo-Drones-Gym, 2026 | GPU version has no aerodynamics; no trained policy shown | Add these; real transfer |
| [30] Survey, MDPI 2025 | Does not discuss formation recovery; some tables disagree with the text | Scalability; energy; adaptation |
| [31] Formation review, 2026 | Says there is "no consensus" on how to measure resilience | Shared benchmark and metrics |
| [32] CrazyMARL, 2025 | Mostly fails with 6 drones; depends on teammate order | Attention; history; safety |
| [33] RALLY, 2025 | Language model needs about 15 s per decision | Faster models |
| [34] Visual swarm, 2026 | Ground robots; no hardware | Hardware; safe fine-tuning |
| [35] Herding, 2026 | Central sensing; success falls to 43% at 80% packet loss | Fully distributed version |

---

## 4. What these limitations have in common

### L1. Recovery is not measured properly

| Paper | What it reports about recovery | What is missing |
| --- | --- | --- |
| [2] Li | Example paths; theoretical bound | Count and time |
| [3] RSC | Whole swarm rebuilt, per flight | Same slot; time after each obstacle |
| [4] IVYA-Nash | 6.4 s | Definition, trials, success rate |
| [29] TAG-MAPPO | "Over 90% within 15 steps" | Definition and table |
| [32] CrazyMARL | 79.7% recovery from harsh starts | Not related to obstacles or formation slots |

The 2026 review [31] confirms that the field has no agreed way to measure it.

### L2. Communication tests are too gentle

- [1], [2] and [3] leave delay or packet loss as future work.
- [9] only lowers the update rate. [17] tests up to 5% loss.
- [28] and [35] test heavy loss, but not delay or bursts.
- We found no paper among the 35 that varies delay step by step.

### L3. Performance falls as the team grows

| Paper | Small team | Larger team |
| --- | --- | --- |
| [2] Li, hardest moving map | 90% with 2 followers | 73% with 4 followers |
| [3] RSC | 90.5% with 6 drones | 76% with 36 drones |
| [11] LiDAR swarm, narrow gaps | 97% with 4 followers | 46% with 10 followers |
| [13] Golden Snitch, hardest track | 98.6% with 2 drones | 63.2% with 3 drones |

These percentages use different definitions of success, so they can be compared only within a row.

### L4. Moving obstacles are under-tested

- [3], [9], [10], [11] and [20] do not evaluate them.
- [1] and [2] do, but with only 3 to 5 drones.
- [17] and [18] also include them, but for carrying a load and for surrounding a target, not for formation flight.

### L5. Safety is claimed more than it is proved

- [16] cannot verify its network. [19] uses only a training penalty.
- [17] and [18] still have many unsafe or failed cases.

### L6. Simulation is ahead of reality

- RL-trained swarms have flown with at most 8 real drones [21].
- Most real tests use motion capture, which is not available outdoors.

### L7. Evidence is often weak

- Most papers do not report how many times training was repeated.
- Several conclusions are stronger than their results, as shown in Section 3 for [1], [5], [9], [10], [19] and [29].
- **We have some of the same weaknesses:** our best model has only one training seed, and our own recovery time was misleading until we checked it.

---

## 5. Our work compared with these papers

### 5.1 What we have

- 8 drones follow a moving target. Each has a fixed slot, avoids obstacles and returns to that slot.
- One shared network. Each drone uses only local information.
- 18 test scenarios, including crossing objects, sudden obstacles, wind, a failed drone and terrain.
- A recovery check: after the object leaves, **every** drone must be within 0.35 m of its own slot and within 0.35 m/s of the target's velocity, for 1 full second. Section 5.2 explains a problem with its timing.
- Two simulators: **v1**, a simple flight model used for all results here, and **v2**, with full 6-degree-of-freedom physics, wind and downwash.

| Model | Condition | Flights without failure | Disturbances recovered | Slot error |
| --- | --- | --- | --- | --- |
| Best model (`practice-close`) | Perfect sensors | 360/360 | 277/277 | 0.109 m |
| Best model (`practice-close`) | Realistic noise | 353/360 | 274/277 | 0.180 m |
| Teacher-based model | Perfect sensors | 359/360 | 263/266 | per scenario only |

*These rows come from saved result files. The two models were tested with different evaluators, so they are not a direct comparison.*

### 5.2 New robustness test done for this report

We flew the best model through the project's own batched simulator with one condition changed at a time. All 18 scenarios were used, with 10 or 20 flights each. The model was **not retrained**.

| Condition | Crashes | Likely range of true crash rate (95%) | Recovered within 5 s | Average slot error |
| --- | --- | --- | --- | --- |
| Perfect sensors, 8 drones | 0/360 | 0.0 to 1.1% | 277/277 | 0.108 m |
| Realistic noise (all sensors) | 2/360 | 0.2 to 2.0% | 277/277 | 0.180 m |
| All sensors twice as bad | **31/180** | 12.4 to 23.4% | 35/129 | 0.285 m |
| 4 drones | 0/180 | 0.0 to 2.1% | 137/137 | 0.105 m |
| 12 drones | 0/180 | 0.0 to 2.1% | 132/132 | 0.099 m |
| 16 drones | 0/180 | 0.0 to 2.1% | 142/142 | 0.090 m |
| 90% of radio messages lost | 2/180 | 0.3 to 4.0% | 131/132 | 0.108 m |
| Radio dead for 2 s in every 4 s | 3/180 | 0.6 to 4.8% | 129/132 | 0.105 m |
| Radio delay of 0.4 s | 0/180 | 0.0 to 2.1% | 132/132 | 0.114 m |
| GPS error twice as large | **34/180** | 13.8 to 25.2% | 34/127 | 0.281 m |
| GPS error three times as large | **77/180** | 35.8 to 50.1% | 0/116 | 0.398 m |

**What this shows**

1. **The saved result was reproduced:** 0 crashes in 360 flights and 277 of 277 recoveries. With realistic noise we saw 2 crashes, while the saved run had 7. Together that is 9 in 720 flights, or about 1.3%.
2. **Team size is a strength.** The policy worked with 4 to 16 drones without retraining. Several published methods lose performance when the team grows (L3), but their tasks and physics differ from ours.
3. **Radio faults matter little.** Losing 90% of messages, or all radio for 2 s in every 4 s, caused at most 3 crashes in 180 flights. That is too few to prove any difference from perfect sensors.
4. **GPS error matters most.** Crashes rise to 34 of 180 at twice the normal error and 77 of 180 at three times.
   - **The cause is slow drift, not fast jitter.** Drift alone caused 84 crashes in 180 flights; jitter alone caused 1.
   - **Most of these crashes are between drones.** Each drone drifts in its own direction, so two drones can both believe they are in the right place while they move towards each other. Section 6.2 gives the breakdown and a first test of a solution.
   - Our "normal" level assumes a high-precision GPS (bias of about 0.1 m). Ordinary GPS is usually much worse.
5. **The safety margin is thin.** In one flight with perfect sensors the closest gap was only 1 mm, in the scenario with a manoeuvring object. "Zero crashes" therefore does not mean "comfortably safe".

**A problem with our recovery measure**

All 277 recovery times lie between 1.00 and 1.05 s. This is almost exactly the 1 s waiting period built into the definition. The clock starts only when the object is already about 5 m away, and by then the drones are back. The number therefore says *whether* the swarm recovered, but not *how fast*.

We measured it again, starting the clock when the first drone is pushed more than 0.35 m from its slot and stopping it when all drones are back and stay back for 1 s:

| Scenario (20 flights each) | Median time out of formation | Slowest 5% take longer than | Typical largest slot error |
| --- | --- | --- | --- |
| One crossing object | 2.85 s | 3.16 s | 1.08 m |
| One head-on object | 2.57 s | 2.80 s | 1.21 m |
| Sudden objects | 3.00 s | 6.02 s | 1.02 m |
| Several crossing objects | 5.82 s | 9.64 s | 1.14 m |

*The 1 s confirmation is not included in these times. When a new object arrives before the swarm has settled, both are counted as one longer disturbance. All disturbances ended with the swarm back in formation.*

This new measure separates easy from hard cases, so we propose to use it from now on.

### 5.3 Limitations of our work

| # | Limitation | Evidence |
| --- | --- | --- |
| O1 | **GPS error causes crashes** | 34 of 180 flights at twice the normal error, 77 of 180 at three times |
| O2 | **Recovery time was measured too late** | All 277 values are 1.00 to 1.05 s |
| O3 | **Thin safety margin** | Closest gap of 1 mm with perfect sensors |
| O4 | **Simple physics** in all results so far | v1 has no rotors, tilt or downwash |
| O5 | **v2 has no working obstacle avoidance yet** | Its learned policy completed 0 of 36 flights with traffic; no trained v2 model is saved in the project |
| O6 | **One training seed** for the best model | Its parent model is also missing from the project |
| O7 | **No published method compared** | Only our own hand-coded controller |
| O8 | **No real flight** | None done |

### 5.4 What is still new in our work

| Idea | Already published by | Can we claim it? |
| --- | --- | --- |
| Formation with static and moving obstacles | [1] | No |
| Fixed slot, leave it, then return | [2]; similar behaviour in [9] | No |
| Training drones through differentiable physics | [10], [12] | No |
| Imitation learning followed by improvement | [3] uses DAgger | No |
| Reporting a recovery time | [4] | No |
| Packet-loss test | [17], [28], [35] | No |
| **Recovery of each drone to its own slot, counted and timed after every disturbance, under moving obstacles and communication faults** | Not found in the 35 papers | **Yes, with care, using the corrected measure** |

**Suggested statement for the thesis:**

> *We define and measure same-slot formation recovery after each disturbance for a decentralized learned swarm, and show how recovery changes with moving obstacles, sensor error, communication faults and team size.*

**Before claiming this,** four related works should be checked in the original, because we have not read them: Hu et al. 2025 (resilience metric), Quan et al. 2023, Guo et al. 2023 and Sui et al. 2020. All are cited in the review [31].

**Correction needed in our BTP report.** It says earlier work did not require drones to return to their own slot. Li et al. [2] now does this. The report also still shows results from an older model (140 flights, 98.6%).

### 5.5 Side-by-side comparison

| | Xie [1] | Li [2] | RSC [3] | IVYA-Nash [4] | **Ours** |
| --- | --- | --- | --- | --- | --- |
| Method | RL | RL | Imitation | Optimisation | Imitation and RL; differentiable physics |
| Drones | 3 | 3 to 5 | 6 to 36 | 20 in real flight | 8 in training; 4 to 16 tested |
| Moving obstacles tested | Yes | Yes | No | No | **Yes** |
| Fixed slot for each drone | No | Yes | No | Yes | **Yes** |
| Recovery rate | No | No | Per flight | No | **Per disturbance** |
| Recovery time | No | Theory only | Mixed with assembly | Yes, not defined | **Yes, corrected in this report** |
| Noise, delay, packet loss tested | No | No | No | No | **Yes, in simulation** |
| Full drone physics | Yes | No | No | Real flight only | **Not yet** |
| Real flight | Yes | No | Yes, no figures given | Yes | **No** |
| Published methods compared | Yes | Yes | Yes | Yes | **No** |

---

## 6. How we can improve: technical plan

Each idea answers a limitation in the papers **and** a weakness in our own work.

### 6.1 A proper recovery benchmark *(L1, L7)*

- **Problem:** our present clock starts too late (Section 5.2), and the papers either give no definition or no time.
- **Idea:** start the clock when a drone leaves its slot, and publish the exact definition with the results so others can reuse it.
- **Method:** for every disturbance, report
  - recovery rate, with crashed flights counted as not recovered;
  - median recovery time and the slowest 5%;
  - largest slot error and total error during recovery.
- **Test:** repeat with tolerances of 0.2, 0.35 and 0.5 m, to show that conclusions do not depend on one choice.
- **Risk:** low. A first version was already run for this report, and tolerances of 0.2, 0.35 and 0.5 m gave the same order of difficulty.

### 6.2 Safety under GPS and communication faults *(L2)*

- **Problem:** GPS drift is our largest weakness, while radio faults matter little (Section 5.2).
- **First tests.** We flew 180 flights per row at three times the normal GPS error, without retraining:

| GPS error | Crashes | First hit: another drone | First hit: object | First hit: ground |
| --- | --- | --- | --- | --- |
| Jitter and drift, separate for each drone | 84/180 | 64 | 10 | 10 |
| Jitter only | 1/180 | 0 | 1 | 0 |
| Drift only | 84/180 | 66 | 8 | 10 |
| Jitter and drift; most of the drift shared by all drones | 16/180 | 4 | 7 | 5 |
| Jitter and drift; all drift shared | 19/180 | 1 | 13 | 5 |

*The first row repeats the test in Section 5.2 (77 crashes there). Repeats differ a little because the random errors differ. "Most of the drift shared" means the same total drift, of which only about 0.1 m per axis differs between drones.*

- **What helps: a shared position reference.** When the drones share most of their drift, crashes between drones fall from 64 to 4. The formation keeps its shape, although the whole group is still shifted from its true place.
- **What does not help alone:** measuring the distance to neighbours directly on board (75 crashes in 180 flights, almost no change). A likely reason, not yet proved, is that each drone still flies towards a wrongly placed slot.
- **Next ideas, not yet tested:**
  1. Let the drones estimate their positions *relative to each other*, by combining GPS with measured distances between drones.
  2. Retrain with GPS error up to three times normal. Present training went only up to 1.5 times.
  3. Add a height sensor, because a shared reference does not prevent hitting the ground or an object.
- **Radio faults:** also test loss that comes in long bursts together with GPS drift. We tested them only separately.
- **Target:** at three times the normal GPS error, fewer than 5% of flights crash, with no loss of performance under perfect sensors.
- **Risk:** a real shared reference is never perfect. Its accuracy on real drones must be measured first.

### 6.3 A smallest-change safety filter *(L5)*

- **Problem:** our present filter discards the network's command for at least 0.5 s and uses a hand-coded controller instead. It never checks that the replacement is itself safe, and its 0.1 m margin ignores noise and delay.
- **Idea:** each drone solves one small optimisation: change the command *as little as possible* while keeping enough distance to brake.
  - Safety rule: closing speed must stay below `sqrt(2 × a × (distance − safe distance))`, where `a` is the available braking.
  - Safe distance = base margin + position error + relative speed × delay, based on [17].
- **Why it matters:** at 3 m/s relative speed, a delay of 0.1 s alone needs 0.3 m of extra margin.
- **Test:** compare no filter, the present switch, and the new filter under noise. GPS error at two and three times the normal level is the best test, because perfect sensors already give zero crashes.
- **Limit:** the filter needs correct distances between drones, so it should be combined with the shared position reference in Section 6.2.
- **Risk:** in tight spaces no safe command may exist. Keep the present switch for those cases.

### 6.4 Larger and denser teams *(L3)*

- **Present state:** the policy already works with 4 to 16 drones in the simple simulator.
- **Open question:** RSC [3] found that fixed roles cause deadlock in crowded scenes. We have not seen this up to 16 drones, but our spacing stayed the same (1.25 m).
- **Idea:** test 24 and 32 drones, and also closer spacing. Compare fixed slots with swapped slots.
- **Report separately:** crashes and deadlocks, as RSC does.
- **Risk:** larger teams are slower to simulate, so use a selected set of scenarios.

### 6.5 Full physics with realistic downwash *(L6)*

- **Step 1:** use our own v2 simulator, which already has full physics. Its downwash looks too weak compared with [26]: about 8% of weight at 1 m below, against about 35% if the measurements are scaled to our drone size. This scaling must be checked first.
- **Step 2:** repeat in **gym-pybullet-drones**, following the method in [21], so our results can be compared with a published study.
- **Settings to get right:**
  - Send the controller a smooth reference velocity, not the raw command, because jumps above about 1.2 m/s make it fail.
  - Run the controller at 40 or 60 Hz, since our policy runs at 20 Hz.
  - Use the corrected downwash as the main result and the built-in formula as the worst case.
- **Risk:** the policy may need retraining. That would still be a useful result.

### 6.6 Fair comparison and repeated training *(L7)*

- Train at least 3, preferably 5, seeds and report all of them.
- Compare with one classical method (a decentralized safety filter, as used in [16]) and one learned method (the attention network from [1], retrained in our simulator).
- Test one training choice: gradient decay on and off. [12] found it necessary, but our best model was trained with it switched off.
- Use enough flights. The same model gave 7 crashes in one noisy test and 2 in another, so 360 flights cannot separate two good methods. About 1,800 flights per method would be safer.

### 6.7 Priority and order of work

| Order | Work | Why this order | Output |
| --- | --- | --- | --- |
| 1 | Corrected recovery measure (6.1) | Needed to judge everything else | Definition and baseline table |
| 2 | Safety under GPS error (6.2) | Our largest weakness | Crash rate before and after |
| 3 | Safety filter (6.3) | Directly reduces crashes under noise | Three-way comparison |
| 4 | Larger, denser teams (6.4) | Shows whether fixed slots cause deadlock | Success against team size and spacing |
| 5 | Full physics (6.5) | Needs a stable policy first | Gap between simple and full physics |
| 6 | Seeds and published baselines (6.6) | Run alongside steps 2 to 4 | Final results with spread |

**If time is short,** steps 1, 2 and 6 alone would support the thesis statement in Section 5.4.

### 6.8 Decisions needed from the supervisor

1. Is the narrower contribution in Section 5.4 acceptable?
2. Is simulation enough, or is a real flight with 2 or 3 drones expected?
3. Should slots stay fixed, or should we also study slot swapping?
4. Which published method should be our main comparison?

---

## 7. References

Links open the PDF in the project folder, or the online article. The public GitHub repository holds only the PDFs whose licence allows sharing; for the others, use the online link.

**Formation flight and recovery**

1. Xie et al. *Multi-UAV Formation Control with Static and Dynamic Obstacle Avoidance via Reinforcement Learning.* 2024, revised 2025. [arXiv](https://arxiv.org/abs/2410.18495) · [PDF](research%20paper/2410.18495_Xie_MultiUAV_Formation_Static_Dynamic_Obstacles.pdf)
2. Li et al. *Adaptive Multi-UAV Formation Navigation in Narrow Passages via Reinforcement Learning with Task-Decomposed Hierarchical Training.* Sensors 26(22), 7294, 2026. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13808528/)
3. Zou et al. *RSC: Decentralized Rigid Formation Flocking for Large-Scale Swarms via Hybrid Predictive Control and Online Reconfiguration.* 2026. [arXiv](https://arxiv.org/abs/2606.04248) · [PDF](research%20paper/2606.04248_RSC_Rigid_Formation_Flocking.pdf)
4. Li et al. *Research on Formation Recovery Strategy for UAV Swarms Based on IVYA-Nash Algorithm.* Electronics 14, 3653, 2025. [Article](https://www.mdpi.com/2079-9292/14/18/3653) · [PDF](research%20paper/2025_Electronics_IVYA_Nash_Formation_Recovery.pdf)
5. Kang et al. *Path Navigation for Multi-Agent Flight System Based on Distributed Model Predictive Control and Reinforcement Learning.* Applied Sciences 15(4), 2234, 2025. [Article](https://www.mdpi.com/2076-3417/15/4/2234) · [PDF](research%20paper/2025_ApplSci_DMPC_MAPPO_Formation.pdf)
6. Xiao et al. *Learning Resilient Formation Control of Drones with Graph Attention Network.* 2024. [arXiv](https://arxiv.org/abs/2409.01953) · [PDF](research%20paper/2409.01953_Resilient_Formation_GAT.pdf)
7. Ahmadvand et al. *Swarm Intelligence in Collision-free Formation Control for Multi-UAV Systems with 3D Obstacle Avoidance Maneuvers.* 2024. [arXiv](https://arxiv.org/abs/2412.12437) · [PDF](research%20paper/2412.12437_Swarm_Intelligence_Formation_3D_Avoidance.pdf)
8. Naeem and Haque. *A Barrier-Modulated Architecture for Safe Affine Formation Control in Second-Order Multi-Agent Systems.* 2026. [arXiv](https://arxiv.org/abs/2606.08137) · [PDF](research%20paper/2606.08137_Barrier_Affine_Formation.pdf)

**Swarm navigation**

9. Chiu et al. *LEARN: Learning End-to-End Aerial Resource-Constrained Multi-Robot Navigation.* 2025. [arXiv](https://arxiv.org/abs/2511.17765) · [PDF](research%20paper/2511.17765_LEARN.pdf)
10. Zhong et al. *PanoDP: Learning Collision-Free Navigation with Panoramic Depth and Differentiable Physics.* 2026. [arXiv](https://arxiv.org/abs/2603.07644) · [PDF](research%20paper/2603.07644_PanoDP.pdf)
11. Choi et al. *Communication-Free Collective Navigation for a Swarm of UAVs via LiDAR-Based Deep Reinforcement Learning.* 2026. [arXiv](https://arxiv.org/abs/2601.13657) · [PDF](research%20paper/2601.13657_CommFree_LiDAR_Swarm_DRL.pdf)
12. Zhang et al. *Back to Newton's Laws: Learning Vision-based Agile Flight via Differentiable Physics.* 2024. [arXiv](https://arxiv.org/abs/2407.10648) · [PDF](research%20paper/2407.10648_Back_to_Newtons_Laws.pdf)
13. Wang et al. *Dashing for the Golden Snitch: Multi-Drone Time-Optimal Motion Planning with Multi-Agent Reinforcement Learning.* 2024, revised 2025. [arXiv](https://arxiv.org/abs/2409.16720) · [PDF](research%20paper/2409.16720_Golden_Snitch_MultiDrone_TimeOptimal.pdf)
14. Geles et al. *Superhuman Safe and Agile Racing through Multi-Agent Reinforcement Learning.* 2026. [arXiv](https://arxiv.org/abs/2605.22748) · [PDF](research%20paper/2605.22748_Superhuman_Safe_Agile_Racing_MARL.pdf)
15. Mahran et al. *Network Distributed Multi-Agent Reinforcement Learning for Consensus Control of Quadcopters.* 2026. [arXiv](https://arxiv.org/abs/2606.02107) · [PDF](research%20paper/2606.02107_Network_Distributed_MARL_Consensus_Quadcopters.pdf)

**Safety**

16. Zhang et al. *GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe Multi-Agent Control.* IEEE Transactions on Robotics, 2025. [arXiv](https://arxiv.org/abs/2401.14554) · [PDF](research%20paper/2401.14554_GCBFplus.pdf)
17. Choi et al. *Safe and Scalable Multi-Drone Payload Transport via CBF-based Reinforcement Learning with Zero-Shot Sim-to-Real Transfer.* IEEE Robotics and Automation Letters, accepted 2026. [arXiv](https://arxiv.org/abs/2607.20665) · [PDF](research%20paper/2607.20665_CBF_MultiDrone_Payload_Transport.pdf)
18. Chen et al. *SCOPE: Safety-Constrained Online Preview Enforcement for Efficient Encirclement in Multi-UAV Pursuit-Evasion.* IJCAI 2026. [Article](https://www.ijcai.org/proceedings/2026/0007.pdf) · [PDF](research%20paper/2026_IJCAI_SCOPE_Safe_MultiUAV_Encirclement.pdf)
19. Tadevosyan et al. *AttentionSwarm: Reinforcement Learning with Attention Control Barrier Function for Crazyflie Drones in Dynamic Environments.* 2025. [arXiv](https://arxiv.org/abs/2503.07376) · [PDF](research%20paper/2503.07376_AttentionSwarm.pdf)
20. Tadevosyan et al. *SafeSwarm: Decentralized Safe RL for the Swarm of Drones Landing in Dense Crowds.* 2025. [arXiv](https://arxiv.org/abs/2501.07566) · [PDF](research%20paper/2501.07566_SafeSwarm.pdf)

**Physics and simulation-to-reality**

21. Singh. *Simulator-to-Simulator Gap of Learned Quadrotor Swarms.* Preprint, 21 December 2026. [arXiv](https://arxiv.org/abs/2612.34739) · [PDF](research%20paper/2612.34739_Sim_to_Sim_Gap_Learned_Quadrotor_Swarms.pdf)
22. *What Matters in Learning A Zero-Shot Sim-to-Real RL Policy for Quadrotor Control? A Comprehensive Study* (SimpleFlight). IEEE Robotics and Automation Letters, 2025. [arXiv](https://arxiv.org/abs/2412.11764) · [PDF](research%20paper/2412.11764_What_Matters_ZeroShot_Sim2Real.pdf)
23. Zhang et al. *DiffAero: A GPU-Accelerated Differentiable Simulation Framework for Efficient Quadrotor Policy Learning.* 2025. [arXiv](https://arxiv.org/abs/2509.10247) · [PDF](research%20paper/2509.10247_DiffAero.pdf)
24. Ren et al. *Learning Agile Quadrotor Flight in the Real World.* RSS 2026. [arXiv](https://arxiv.org/abs/2602.10111) · [PDF](research%20paper/2602.10111_Learning_Agile_Flight_Real_World.pdf)
25. Tayal. *MuJoCo-Drones-Gym: A GPU-Accelerated Multi-Drone Simulator for Control and Reinforcement Learning.* 2026. [arXiv](https://arxiv.org/abs/2606.08039) · [PDF](research%20paper/2606.08039_MuJoCo_Drones_Gym.pdf)
26. Kiran et al. *Influence of Static and Dynamic Downwash Interactions on Multi-Quadrotor Systems.* 2025. [arXiv](https://arxiv.org/abs/2507.09463) · [PDF](research%20paper/2507.09463_Downwash_MultiQuadrotor.pdf)
27. Zhang et al. *ProxFly: Robust Control for Close Proximity Quadcopter Flight via Residual Reinforcement Learning.* 2024, revised 2025. [arXiv](https://arxiv.org/abs/2409.13193) · [PDF](research%20paper/2409.13193_ProxFly.pdf)

**Communication and drone failure**

28. Yang et al. *Information Bottleneck for Communication-Efficient Multi-Agent Reinforcement Learning in UAV Swarms.* Entropy 28(8), 919, 2026. [Article](https://www.mdpi.com/1099-4300/28/8/919) · [PDF](research%20paper/2026_Entropy_IB_CEMARL_Communication.pdf)
29. Lai. *Resilient Topology-Aware Coordination for Dynamic 3D UAV Networks under Node Failure.* 2026. [arXiv](https://arxiv.org/abs/2602.10029) · [PDF](research%20paper/2602.10029_TAG_MAPPO_Node_Failure.pdf)

**Reviews**

30. Ekechi et al. *A Survey on UAV Control with Multi-Agent Reinforcement Learning.* Drones 9(7), 484, 2025. [Article](https://www.mdpi.com/2504-446X/9/7/484) · [PDF](research%20paper/2025_MDPI_Survey_UAV_Control_MARL.pdf)
31. Yu et al. *A Comprehensive Review of UAV Formation Control from a Mission-Driven Perspective.* Drones 10(4), 278, 2026. [Article](https://www.mdpi.com/2504-446X/10/4/278) · [PDF](research%20paper/2026_Drones_Review_UAV_Formation_Control.pdf)

**Other swarm tasks**

32. Lorentz et al. *CrazyMARL: Decentralized Direct Motor Control Policies for Cooperative Aerial Transport of Cable-Suspended Payloads.* 2025. [arXiv](https://arxiv.org/abs/2509.14126) · [PDF](research%20paper/2509.14126_CrazyMARL.pdf)
33. Wang et al. *RALLY: Role-Adaptive LLM-Driven Yoked Navigation for Agentic UAV Swarms.* 2025. [arXiv](https://arxiv.org/abs/2507.01378) · [PDF](research%20paper/2507.01378_RALLY.pdf)
34. Díez and Aznar. *Visual Swarm Navigation via Deep Reinforcement Learning and Evolutionary Hybrid Design.* 2026. [arXiv](https://arxiv.org/abs/2610.06400) · [PDF](research%20paper/2610.06400_Visual_Swarm_Navigation_DRL_Evolutionary.pdf)
35. *Task-Oriented Formation Decision via Reinforcement Learning: Herding an Attacking Swarm.* 2026. [arXiv](https://arxiv.org/abs/2608.09258) · [PDF](research%20paper/2608.09258_Task_Oriented_Formation_Decision_Herding.pdf)

**Background papers (older, not reviewed again here)**

- Batra et al. *Decentralized Control of Quadrotor Swarms with End-to-end Deep Reinforcement Learning.* CoRL 2021. [arXiv](https://arxiv.org/abs/2109.07735) · [PDF](research%20paper/2109.07735_Batra_Decentralized_Quadrotor_Swarms.pdf)
- Huang et al. *Collision Avoidance and Navigation for a Quadrotor Swarm Using End-to-end Deep Reinforcement Learning.* ICRA 2024. [arXiv](https://arxiv.org/abs/2309.13285) · [PDF](research%20paper/2309.13285_Huang_Collision_Avoidance_Quadrotor_Swarm.pdf)
- Huang et al. *QuadSwarm: A Modular Multi-Quadrotor Simulator for Deep Reinforcement Learning with Direct Thrust Control.* 2023. [arXiv](https://arxiv.org/abs/2306.09537) · [PDF](research%20paper/2306.09537_QuadSwarm_Simulator.pdf)

---

## Appendix A. How the papers are connected

We built [Connected Papers](https://www.connectedpapers.com/) graphs around our two background papers, Batra 2021 and Huang 2024. The tool groups papers by similarity; it is not a direct citation tree.

![Connected Papers graph for Huang et al. 2024](research%20paper/connected_papers_huang2024.png)

- Each graph has 41 papers, and 25 appear in both, so the two belong to one research cluster.
- Most neighbours are **classical trajectory planners**, so we should also compare with a classical method.
- **LEARN [9]** appears in both graphs and is the direct successor of the background papers.
- No graph was available for Xie et al. [1], because the site found too few linked papers.

## Appendix B. Searches to repeat on Google Scholar

Set the date filter to "Since 2024":

- `multi-UAV formation reinforcement learning dynamic obstacle avoidance`
- `UAV formation recovery time reinforcement learning`
- `quadrotor swarm reinforcement learning communication delay packet loss`
- `quadrotor swarm reinforcement learning sim-to-real downwash`
- `safe multi-agent reinforcement learning drone control barrier function`

## Appendix C. Sources for our own results

| Result | File |
| --- | --- |
| Best model, clean and noisy sensors | [models/practice-close/test.txt](models/practice-close/test.txt) |
| Teacher-based model | [SUMMARY.md](models/pipeline-20261203/showcase/SUMMARY.md) |
| All training runs and known weaknesses | [TRAINING_RESULTS.md](TRAINING_RESULTS.md) |
| Robustness test in Section 5.2 | [robustness_test/](research%20paper/robustness_test/) (script and raw results) |
