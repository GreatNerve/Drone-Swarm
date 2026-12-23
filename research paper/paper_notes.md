# Detailed notes on 35 research papers

Companion to [report.md](../report.md). Paper numbers match the reference numbers in the report.

**How to read these notes**

- Quoted lines are the authors' own words, with the page number in brackets.
- "Limitations we observed" and "How it could be improved" are **our** analysis, not the authors' claims.
- Values marked "about" were read from a plot.
- "SwarmFlow" is our project. "v1" is its main simulator and "v2" is the newer one in `src/swarmv2`.
- The notes were written **before** the robustness test in Section 5.2 of the report. Where they say that our team-size test is missing, or praise our recovery measurement, the report is the up-to-date source.
- These notes were prepared with AI assistance. Check a paper directly before quoting it in a thesis or publication.

## Contents

**A. Formation flight and recovery**

- [[1] Multi-UAV Formation Control with Static and Dynamic Obstacle Avoidance via Reinforcement Learning](#p1)
- [[2] Adaptive Multi-UAV Formation Navigation in Narrow Passages via Reinforcement Learning with Task-Decomposed Hierarchical Training](#p2)
- [[3] RSC: Decentralized Rigid Formation Flocking for Large-Scale Swarms via Hybrid Predictive Control and Online Reconfiguration](#p3)
- [[4] Research on Formation Recovery Strategy for UAV Swarms Based on IVYA-Nash Algorithm](#p4)
- [[5] Path Navigation for Multi-Agent Flight System Based on Distributed Model Predictive Control and Reinforcement Learning](#p5)
- [[6] Learning Resilient Formation Control of Drones with Graph Attention Network](#p6)
- [[7] Swarm Intelligence in Collision-free Formation Control for Multi-UAV Systems with 3D Obstacle Avoidance Maneuvers](#p7)
- [[8] A Barrier-Modulated Architecture for Safe Affine Formation Control in Second-Order Multi-Agent Systems](#p8)

**B. Swarm navigation and collision avoidance**

- [[9] LEARN: Learning End-to-End Aerial Resource-Constrained Multi-Robot Navigation](#p9)
- [[10] PanoDP: Learning Collision-Free Navigation with Panoramic Depth and Differentiable Physics](#p10)
- [[11] Communication-Free Collective Navigation for a Swarm of UAVs via LiDAR-Based Deep Reinforcement Learning](#p11)
- [[12] Back to Newton’s Laws: Learning Vision-based Agile Flight via Differentiable Physics](#p12)
- [[13] Dashing for the Golden Snitch: Multi-Drone Time-Optimal Motion Planning with Multi-Agent Reinforcement Learning](#p13)
- [[14] Superhuman Safe and Agile Racing through Multi-Agent Reinforcement Learning](#p14)
- [[15] Network Distributed Multi-Agent Reinforcement Learning for Consensus Control of Quadcopters](#p15)

**C. Safety**

- [[16] GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe Multi-Agent Control](#p16)
- [[17] Safe and Scalable Multi-Drone Payload Transport via CBF-based Reinforcement Learning with Zero-Shot Sim-to-Real Transfer](#p17)
- [[18] SCOPE: Safety-Constrained Online Preview Enforcement for Efficient Encirclement in Multi-UAV Pursuit–Evasion](#p18)
- [[19] AttentionSwarm: Reinforcement Learning with Attention Control Barrier Function for Crazyflie Drones in Dynamic Environments](#p19)
- [[20] SafeSwarm: Decentralized Safe RL for the Swarm of Drones Landing in Dense Crowds](#p20)

**D. Physics and simulation-to-reality**

- [[21] Simulator-to-Simulator Gap of Learned Quadrotor Swarms](#p21)
- [[22] What Matters in Learning A Zero-Shot Sim-to-Real RL Policy for Quadrotor Control? A Comprehensive Study](#p22)
- [[23] DiffAero: A GPU-Accelerated Differentiable Simulation Framework for Efficient Quadrotor Policy Learning](#p23)
- [[24] Learning Agile Quadrotor Flight in the Real World](#p24)
- [[25] MuJoCo-Drones-Gym: A GPU-Accelerated Multi-Drone Simulator for Control and Reinforcement Learning](#p25)
- [[26] Influence of Static and Dynamic Downwash Interactions on Multi-Quadrotor Systems](#p26)
- [[27] ProxFly: Robust Control for Close Proximity Quadcopter Flight via Residual Reinforcement Learning](#p27)

**E. Communication and drone failure**

- [[28] Information Bottleneck for Communication-Efficient Multi-Agent Reinforcement Learning in UAV Swarms](#p28)
- [[29] Resilient Topology-Aware Coordination for Dynamic 3D UAV Networks under Node Failure](#p29)

**F. Reviews**

- [[30] A Survey on UAV Control with Multi-Agent Reinforcement Learning](#p30)
- [[31] A Comprehensive Review of UAV Formation Control from a Mission-Driven Perspective](#p31)

**G. Other swarm tasks**

- [[32] CrazyMARL: Decentralized Direct Motor Control Policies for Cooperative Aerial Transport of Cable-Suspended Payloads](#p32)
- [[33] RALLY: Role-Adaptive LLM-Driven Yoked Navigation for Agentic UAV Swarms](#p33)
- [[34] Visual Swarm Navigation via Deep Reinforcement Learning and Evolutionary Hybrid Design](#p34)
- [[35] Task-Oriented Formation Decision via Reinforcement Learning: Herding an Attacking Swarm](#p35)

---

# A. Formation flight and recovery

<a id="p1"></a>

## [1] Multi-UAV Formation Control with Static and Dynamic Obstacle Avoidance via Reinforcement Learning

[PDF](2410.18495_Xie_MultiUAV_Formation_Static_Dynamic_Obstacles.pdf)

- Authors / year / venue as printed: Yuqing Xie, Chao Yu, Hongzhi Zang and others (Tsinghua University). arXiv:2410.18495v2, 1 Mar 2025, preprint. (Li et al. 2026, reference 23, cites it as IROS 2025, pp. 20410-20417.)
- Read: pages 1-8, complete (bibliography skimmed). Tables I-II and Figs. 3, 4, 7 were also checked on the PDF images; values marked "about" are our readings from plots.

### Problem and method
Three drones fly in a set direction as a near-equilateral triangle while avoiding columns and balls thrown at them. The team may rotate, and drones get no assigned positions [p.2]. Each drone observes its own state, the relative position and velocity of the other drones, a 3x3 grid of distances to static obstacles, and the relative state of dynamic obstacles [p.3]. The action is collective thrust and body rates [p.3]. The algorithm is MAPPO with self- and cross-attention encoders. Stage 1 tries random reward weights on an easier task (triangle plus 3 dynamic obstacles) and keeps the best; stage 2 uses a curriculum: no obstacles, static only, then mixed [p.4]. The reward has flight, formation, obstacle and action-smoothness parts. The simulator is OmniDrones, with rigid-body dynamics. Budget: 100 million steps per stage-1 trial, then 15 + 150 + 150 million steps [p.5].

### Test setup and key results
- Simulation, 2 balls + 10 columns: collision-free rate (CFR) 0.89, against Swarm-RL 0.83, R-Mader 0.20, Swarm-Formation 0.08. Formation error FM 0.278, against 0.959, 4.052, 1.353 [p.5].
- 100 trials for RL methods, but only 25 for the planners [p.5].
- Real Crazyflie 2.0, ten trials per case: ours 0.7 static, 0.7 dynamic, 0.8 mixed; R-Mader 0.6, 0.8, 0.5; Swarm-Formation 0.5, 0.3, 0.3 [p.7].
- Motion capture gives drone and obstacle positions; the policy runs on a ground computer at 50 Hz [p.7].
- Training seeds: not reported.

### Limitations stated by the authors
1. Perfect communication and no vision.
> "Currently, our approach assumes perfect communication between drones and is limited to a structured environment without vision-based sensing." [p.7]
2. The policy does not run on board.
> "Due to the limited processing power of Crazyflie’s onboard processors, we execute the RL policy and planning baselines on a computer, and send commands to the drones via Crazyradio." [p.7]
3. The reward search is costly.
> "finding the appropriate weight vector requires multiple trials, which is computationally expensive" [p.4]
4. Smoothness is not measured.
> "Note that we do not quantify the performance of action smoothing, since this term facilitates sim2real transfer, which will be verified in real-world experiments." [p.5]

### Limitations we observed
- **Recovery is never measured.** Fig. 5(b) only describes drones slowing and then resuming flight [p.6]. FM is averaged over successful episodes only, so failures are hidden [p.5].
- **No fixed slot.** FM is rotation-invariant [p.5]. In an equilateral triangle a position swap would be almost invisible to it (our inference).
- **Weak with many moving obstacles.** CFR falls from about 0.89 (1 ball) to about 0.51 (5 balls), and R-Mader is slightly better at 2 and 5 balls (Fig. 4). The text calls this "only a slight degradation" [p.5].
- **Inconsistent results.** Swarm-RL has CFR 0 for every ball-only test in Fig. 4, but 0.83 with 2 balls + 10 columns in Table I [p.5]. The full method's satisfaction rate is about 0.5 in Fig. 7(a) and about 0.9 in Fig. 7(b), although both are described as the same scenario [p.7].
- **Visible sim-to-real gap.** With 2 real columns CFR is 0.7; in simulation it is about 1.0 with 5-20 columns [p.5, p.7]. Ten trials cannot separate 0.7 from 0.6.
- Only three drones are tested. The number of stage-1 weight trials is not reported.

### Future work stated by the authors
> "Future improvements could involve developing a vision-based policy to handle obstacles and making the system robust to communication delays." [p.7]

### How it could be improved
(Our ideas, not the authors'.)
1. **Delay robustness.** Limitation: perfect communication. Add the age of each neighbour message to the observation, randomize delay and packet loss in training, and use a small GRU. Test: CFR and FM for 0-300 ms delay and 0-50% loss. Risk: over-cautious flight.
2. **Recovery term and metric.** Limitation: recovery unmeasured. Start a timer when an obstacle leaves the danger radius and reward the drop in shape error; report recovery rate and time. Test: same maps with and without the term. Risk: rushing back into a second obstacle.
3. **Cheaper reward search.** Limitation: 100 million steps per weight vector. Train one policy conditioned on the weight vector, then search weights at test time. Test: compare its satisfaction rate with separately trained policies. Risk: lower peak performance.

### Use for SwarmFlow
- Must cite: closest RL work on formation with static and moving obstacles. It claims to be first on this combination [p.1], so **we cannot claim that combination as new**.
- Recovery rate: not reported. Recovery time: not reported. Same-slot return: not reported, and not required by the task [p.2]. Noise, delay or packet-loss sweeps: not reported.
- It is stronger than us on physics (thrust and body rates), published baselines and real flights. We are stronger on team size (8 against 3), fixed slots, measured recovery and communication faults.
- Good comparison candidate: retrain its attention encoder inside our simulator.

<a id="p2"></a>

## [2] Adaptive Multi-UAV Formation Navigation in Narrow Passages via Reinforcement Learning with Task-Decomposed Hierarchical Training

[Online article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13808528/)

- Authors / year / venue as printed: Jian Li, Huiliao Yang, Dawei Wu, Liangdong Wen. Sensors (Basel), 18 Nov 2026; 26(22):7294.
- Read: full web text, Sections 1-7, complete (bibliography skimmed). No page numbers, so sections are cited; figure images were not available.

### Problem and method
One leader and two followers (up to four in one test) pass through narrow gaps, squeeze the formation, and widen it again. The algorithm is SAC in two stages: the leader is trained first and frozen, then the followers are trained [Sec. 4]. Each follower has a **fixed ideal position** relative to the leader [Sec. 3.2]. Inputs are goal distance and bearing, speed, slot error, nearest teammate distance and 60 LiDAR rays, over three time steps [Sec. 4.1]. A GRU reads motion data; a CNN reads LiDAR. Actions are linear acceleration and angular velocity. The formation reward fades linearly as an obstacle comes closer, from full weight at 1.5 m to zero at 0.5 m [Sec. 4.4.2, Table 3]. The simulator is a 2D kinematic model at 0.1 s. Budget: 500 leader and 3000 follower episodes on an RTX 3090 PC [Sec. 5.1].

### Test setup and key results
- Four maps, static and with obstacles moving back and forth at 2 m/s; 3 training seeds x 10 episodes = 30 per map [Sec. 5.1, 5.2].
- Static: 100% success, slot error 0.2734-0.4263 m. Dynamic: 100, 100, 100 and 90% success, error 0.3838-0.5374 m [Table 6].
- Dynamic baselines: MASAC 100, 100, 100, 86.67%; MAPPO 60, 53.33, 53.33, 30%; HPPO 0% on all four [Table 6].
- Dynamic Map (d): fixed formation weight 60%, fading weight 90% [Table 7]; four followers 73.33% [Table 9].
- Hardware: none.

### Limitations stated by the authors
1. Simple 2D model with perfect information.
> "The experiments use a two-dimensional kinematic model with accurate state observations and reliable local information exchange." [Sec. 6]
2. No unseen maps.
> "the present experiments assess robustness across heterogeneous trained environments rather than generalization to completely unseen topologies" [Sec. 6]
3. Ideal LiDAR.
> "The LiDAR observations used in the present simulation are also idealized and do not include ranging noise, occlusion, missed detections, or motion distortion." [Sec. 6]
4. Perfect communication.
> "the current simulation assumes synchronous, low-latency, and lossless information exchange among formation members" [Sec. 6]
5. Recovery is not guaranteed.
> "the training process does not establish that the learned policies satisfy Assumption 3" [Sec. 3.3]
6. The leader is a single point of failure.
> "leader sensing degradation, actuator failure, or communication loss may therefore disrupt the geometric reference used by the followers" [Sec. 6]
7. Small teams.
> "the scalability evaluation is currently limited to formations containing up to four followers" [Sec. 6]
They also mention regular obstacle motion and missing 3D effects (our paraphrase) [Sec. 6].

### Limitations we observed
- **Recovery is claimed but never measured.** Evidence is example trajectories (Figs. 9, 10, 17); Tables 4-9 have no recovery rate or time.
- **The error metric leaves out hard moments.** It covers successful episodes only, and only times when the ideal slot is clear of obstacles [Sec. 5.1].
- **Same starts for training and testing.** The ten initial positions are reused in evaluation [Sec. 5.1]. The authors admit only the map reuse.
- **Small margin on success.** HSAC and MASAC differ by one episode in 30 on dynamic Map (d) (27 against 26).
- **The recovery theorem is loose.** With their values, B = 2x4 + 4x2 = 16 m/s, so one second allows 16 m of deviation against 4 m spacing (our arithmetic, Eq. 10 and Table 3).

### Future work stated by the authors
> "Localization errors, sensor noise, observation loss, communication delay and packet loss, wind disturbances, and model-parameter perturbations will first be introduced into the existing simulation to quantify performance degradation under different uncertainty levels." [Sec. 6]
They also plan larger and mixed-type teams, 3D models, leader replacement and hardware tests (our paraphrase) [Sec. 6].

### How it could be improved
(Our ideas, not the authors'.)
1. **Measure and train recovery.** Start a clock when the slot becomes free again; report the share of drones back within 0.3 m and the time taken; reward closing speed (their Assumption 3). Test: with and without it. Risk: rushing into a second obstacle.
2. **Fade by time-to-collision, not distance.** The weight now ignores whether the obstacle is approaching or leaving. Closing speed would release and restore the slot earlier. Test: obstacles at 1-6 m/s. Risk: noisy speed estimates.
3. **Remove the single leader.** Followers estimate the slot frame from the shared target path and fall back to a short prediction when leader messages stop. Test: leader loss at random times. Risk: estimates drift apart.

### Use for SwarmFlow
- Must cite: the closest match to "leave the slot, avoid, return to the same slot". Slots are fixed by design [Sec. 3.2], so **the behaviour itself is not our novelty**.
- Recovery rate: not reported. Recovery time: no measured value, only a conditional bound (Eq. 18). Same-slot return: built into the task and described, but not counted. Noise, delay or packet-loss sweeps: not reported (future work).
- Our lead: 8 drones, no single leader, 277/277 counted recoveries, and tests with noise, latency and packet loss (their future work). They have three training seeds; we do not.
- Worth copying: the fading formation weight as an ablation, and confidence intervals. Do not compare slot errors directly; tasks and metrics differ.

<a id="p3"></a>

## [3] RSC: Decentralized Rigid Formation Flocking for Large-Scale Swarms via Hybrid Predictive Control and Online Reconfiguration

[PDF](2606.04248_RSC_Rigid_Formation_Flocking.pdf)

- Authors / year / venue as printed: Ganyu Zou, Linhan Wang, Chen Dai, Siji Chen, Chang-Tien Lu. arXiv:2606.04248v1, 2 Jun 2026, preprint.
- Read: pages 1-8, complete (bibliography skimmed). Tables I-II were checked on the PDF image.

### Problem and method
A swarm follows a moving virtual target, passes static obstacles and must rebuild a formation with fixed spacing. This is imitation learning, not RL: a graph network with a small Transformer copies a centralized potential-field expert, using DAgger [p.2, p.5]. Each drone sees relative positions and velocities of neighbours, obstacles and the virtual leader, plus multi-hop messages [p.3]. The network outputs a short 2D trajectory (best horizon H = 20 steps), which is blended with a local potential-field safety controller as risk rises [p.3]. A leader and its follower may **swap roles** online when each is closer to the other's target [p.4]. The simulator is a 2D point model with speed and acceleration limits of 10 m/s and 10 m/s2 [p.3, p.5]. Training: 500 maps, 4000 epochs, N = 25, one NVIDIA A30 [p.5].

### Test setup and key results
- 25 drones, 3-6 static obstacles of radius 1-2 m, target speed 3 m/s, start positions perturbed within 5 m, limit 21 s [p.5].
- Success = no collision, obstacle region left, and formation rebuilt with maximum error below 10% [p.5].
- 200 new maps x 3 evaluation seeds = 600 runs [p.5].
- N = 25: RSC-H20 success 83.0%, formation time 13.17 s, non-collision failures 2.5%. Expert 96.0%; Saber 5.0%; STGNN 0% [p.6].
- RSC-H20 on other sizes without retraining: 90.5% (N = 6), 90.0% (N = 12), 76.0% (N = 36) [p.6].
- Without role swapping: success drops to 49.5% and non-collision failures rise to 34.0% [p.7].
- Hardware: six Crazyflie 2.1 with Lighthouse positioning; no numbers given [p.7].

### Limitations stated by the authors
There is no limitations section. These are admitted in the results:
1. Performance drops with size.
> "indicating that larger-scale decentralized formation control poses greater coordination and stability challenges" [p.6]
2. No closely matching baseline was found, so flocking methods were adapted.
> "To the best of our knowledge, we cannot find any paper that is highly related to our integrated setting." [p.5]
3. Long predictions drift.
> "longer-horizon predictions lack intermediate observationbased corrections, making errors more likely to accumulate over time" [p.6]
4. Time figures cover successes only.
> "such models typically succeed only on easier maps, and failed episodes are not included in the mean statistics" [p.7]

### Limitations we observed
- **Most remaining failures are collisions.** For RSC-H20, 100 - 83.0 - 2.5 = 14.5% of runs at N = 25, and 22% at N = 36 (our arithmetic from p.6). The paper discusses deadlock much more.
- **The success metric is weak for a "rigid" formation.** Eq. 16 checks only the distance of each drone to its own leader, not direction [p.5]. A tree of N-1 distances cannot fix a 2D shape (that needs at least 2N-3), so a folded shape could pass.
- **"Formation time" is not recovery time.** It is the time needed to reach success [p.5], and drones start scattered, so first assembly and recovery are mixed.
- **Slow re-planning.** The network is queried again only after all H updates [p.5]. That suits static obstacles, not sudden ones.
- One trained model per setting [p.5]; training-seed variance is not reported.

### Future work stated by the authors
> "Future research will extend the RSC framework to highly dynamic environments with moving obstacles." [p.7]
> "we plan to investigate the system’s robustness under severely degraded communication channels (e.g., high packet loss and latency) and explore alternative formation paradigms that offer greater flexibility and efficiency than the traditional leader-follower topology" [p.7]

### How it could be improved
(Our ideas, not the authors'.)
1. **Reduce collisions.** Fine-tune the imitated policy with PPO or differentiable simulation using a clearance penalty, and re-plan every step instead of every H steps. Test: same 200 maps, reporting collision and deadlock failures separately. Risk: more caution brings deadlock back.
2. **Moving obstacles.** Add obstacle velocity to the input and compute the blending weight from predicted closest approach instead of current distance. Test: crossing obstacles at 1-5 m/s. Risk: poor velocity estimates from noisy sensing.
3. **Safe swaps under packet loss.** Require an acknowledgement from both drones before a swap becomes active. Test: 0-50% loss, counting two drones claiming one slot. Risk: slower swaps.

### Use for SwarmFlow
- Must cite. **It weakens any claim that nobody measures recovery**: success requires reassembly after obstacles [p.5], and a time is reported.
- Recovery rate: yes, but as whole-swarm reassembly per episode, not per avoidance manoeuvre. Recovery time after a manoeuvre: not reported. Same-slot return: **no**, because swapping changes who fills which place [p.4]. Noise, delay or packet-loss sweeps: not reported (named as future work).
- Safe novelty wording: "per-manoeuvre return of each drone to its own fixed slot, with moving obstacles and communication faults".
- Warning: removing swaps cost RSC 33.5 points at N = 25. Our fixed slots may deadlock in larger or denser teams, so test 16 and 25 drones before claiming scalability.
- Worth copying: separate collision and deadlock rates, unseen maps, and zero-shot size tests. Our DAgger stage is not new.

<a id="p4"></a>

## [4] Research on Formation Recovery Strategy for UAV Swarms Based on IVYA-Nash Algorithm

[PDF](2025_Electronics_IVYA_Nash_Formation_Recovery.pdf)

- Authors / year / venue as printed: Junfang Li, Zexin Gu, Lei Zhang, Junchi Wang; 2025; Electronics (MDPI) 14, 3653
- Read: pages 1-25, complete, with Appendix A (figures on pages 13, 14 and 16-19 also viewed)

### Problem and method
A UAV formation passes obstacles and then returns to its original shape. It is **not learned**: at each step an optimiser called IVYA-C (a plant-inspired random search with 20 candidates and 100 iterations) picks velocities that approximate a Nash equilibrium, where no UAV gains by changing alone [p.6-8, p.11]. Each UAV's cost adds the change of action and the distance to its target point [p.6]. Target points are fixed offsets from a virtual centre [p.5]. Obstacles are handled by an improved artificial potential field (APF). The final command is a weighted sum of the formation and avoidance velocities [p.10-11].

### Test setup and key results
- **MATLAB comparison (Table 2)** [p.13]:

| | This paper | APF | IPSO | ACO | GA |
|---|---|---|---|---|---|
| Recovery time (s) | 6.4 | 7.6 | 7.2 | 7.8 | 7.1 |
| Formation accuracy (%) | 95.63 | 96.51 | 92.91 | 94.51 | 92.42 |
| Path length (m) | 27.05 | 25.70 | 25.91 | 29.21 | 26.10 |
| Total time (s) | 15.42 | 17.89 | 17.51 | 16.80 | 17.22 |

- **Real flight**: 20 small quadrotors, indoors, 0.3 m/s, communication delay within 15 ms [p.15]. Mean final error 5.39 cm vs 99.1 cm for APF [p.18]. UAVs within 0.1 / 0.15 / 0.3 m: 85 / 95 / 100% vs 45 / 60 / 75% [p.19].
- Number of trials, seeds and spread: **not reported**.

### Limitations stated by the authors
- Indoor tests only:
> "the current tests were conducted in controlled indoor environments, and largescale outdoor experiments have not yet been implemented" [p.20]
- Moving outside objects are not modelled:
> "potential collisions with dynamic external entities such as other UAVs or birds were not modeled" [p.20]
- Larger swarms need more computing:
> "deployment on larger swarms would likely require more powerful onboard processors or edge computing resources" [p.20]
- Parameter sensitivity was not studied:
> "A detailed sensitivity analysis of these parameters is a valuable direction for future work" [p.12]

### Limitations we observed
- **Recovery time is never defined.** No start event, end event or tolerance is given [p.12-14].
- **Fig. 9(a) contradicts the text.** The text claims the fastest convergence and "lowest steady-state error" [p.13]. In the plot IVYA-C ends highest (about 0.866 vs 0.863), and GA and IPSO fall faster.
- **Accuracy claim contradicts Table 2.** The conclusion says it beats APF on accuracy [p.20], but APF scores higher in simulation [p.13].
- **One drone dominates the APF average.** In Fig. 14 APF drone 20 is off by about 1,630 cm; without it the APF mean is roughly 18-19 cm (our estimate) [p.19].
- **Not every drone may have succeeded**: "more than ten UAVs successfully avoided obstacles" out of 20 [p.15].
- **Obstacle type is unclear.** Page 15 mentions static and dynamic obstacles, but page 20 lists dynamic obstacle modelling as future work.
- **"Accuracy" is lenient.** Eq. 21 uses the minimum approach distance, so briefly passing the target counts [p.19].
- **Inconsistent setting**: chaos probability is 0.3 in Table 1 but 0.03 in the text [p.11-12].

### Future work stated by the authors
> "(i) optimizing the computational efficiency of IVYA, (ii) conducting large-scale outdoor swarm experiments, (iii) incorporating dynamic obstacle modeling, and (iv) integrating reinforcement learning methods to enhance adaptability" [p.20]

### How it could be improved
(Our ideas, not the authors'.)
1. **Define recovery by events.** Start when the obstacle is cleared; stop when slot error stays under a tolerance for a hold time; count failures. Test: 100 random scenes, reporting rate, median and 95th percentile. Risk: results depend on the tolerance, so report several.
2. **Learn the optimiser's answer.** Train a small network to imitate the IVYA-C output, then fine-tune it with PPO. This addresses computing cost and their item (iv). Test: decision time and recovery for 5-50 UAVs. Risk: it copies the optimiser's mistakes.
3. **Predict moving obstacles.** Put time to closest approach into the potential field. Test: crossing objects at 0.5-5 m/s. Risk: noisy velocity gives false alarms.

### Use for SwarmFlow
**What it says about recovery**
- Definition of recovery: UAVs return "to their initial formation" [p.5]. Definition of recovery **time**: none.
- Figures: 6.4 s vs 7.1-7.8 s, **MATLAB only**. Real-flight recovery time and any recovery **rate**: not reported.
- UAVs: 20 in real flight; the number behind Table 2 is not stated (about 15 are visible in Fig. 10) [p.14-15].
- Obstacles: spheres in Fig. 10, no motion described; dynamic modelling is future work [p.14, p.20].
- Noise: none reported for Table 2. Appendix A only analyses position and velocity noise (0.05 standard deviation) and a 20 ms delay on paper [p.23-24].
- Same slot: each UAV has its own target by design [p.5], but same-slot return is not measured separately.

**Effect on our claims**
- It **does weaken** any statement that nobody measures recovery time. We must cite it.
- Safe wording: "Recovery time has been reported for an optimisation-based method [this paper], but without a definition, trial count or recovery rate, and with moving obstacles left to future work."
- Do not compare our times with 6.4 s; the scenes differ.

<a id="p5"></a>

## [5] Path Navigation for Multi-Agent Flight System Based on Distributed Model Predictive Control and Reinforcement Learning

[PDF](2025_ApplSci_DMPC_MAPPO_Formation.pdf)

- Authors / year / venue as printed: Chao Kang, Jihui Xu, Yuan Bian, Wenjie Tian. Applied Sciences 2025, 15, 2234 (published 19 February 2025).
- Read: pages 1-25, complete (bibliography skimmed). Much of the extracted text is doubled or garbled, so pages 17-21 were re-read as PDF images.

### Problem and method
A group of 4-7 agents crosses an area with moving obstacles by **changing** its shape. An affine planner makes a global path from known obstacle positions and shapes [p.6]. A distributed model predictive controller (DMPC) turns it into a local reference [p.7]. A modified MAPPO ("I-MAPPO", with recurrent networks) learns on top: linear velocity comes from a potential-field formula and only angular velocity comes from the policy gradient [p.12]. Agents observe their own and neighbours' position, velocity and angular velocity [p.14]. The reward is the negative of a four-part cost: reference error, collision distance, velocity mismatch and turning penalty [p.15]. The advantage is replaced by a "state error metric" against the DMPC reference [p.9]. The simulator is a 2D double-integrator model in Pygame [p.5, p.17]. Reward plots run to about 1.5 million learning steps [p.19-21].

### Test setup and key results
- 4-7 agents; 4, 6 or 8 obstacles moving at 5 m/s and 3 m/s; agent desired speed 45 m/s; one RTX 3090 [p.17].
- Success: I-MAPPO 86 ± 5.8%, MADDPG 45 ± 5.8%, AMCOFS (the authors' earlier method) 39 ± 5.8% [p.23].
- Average collision rate: 21.2%, 42.5%, 53.3% in the same order [p.23].
- With the ordinary baseline success is 33%; with an ordinary reward 36% [p.22].
- Seeds and number of evaluation episodes: not reported. Hardware: none.

### Limitations stated by the authors
There is no limitations section; these appear in remarks.
1. Obstacle detection is not modelled.
> "note that the system does not include the specific obstacle detection law" [p.2]
2. Stability, noise and model error are only partly handled.
> "issues of asymptotic stability, robustness against model uncertainty, noise and coupling constraints could only be solved in this paper to some extent" [p.8]
3. Acceleration and turning-rate effects are not analysed.
> "Although the paper does not specifically analyze the impact of acceleration and turning rate as inputs" [p.13]
4. The cost-based reward leaves nonlinear problems unsolved.
> "approach would not resolve the nonlinear problems associated with the multi-agent system" [p.17]
5. They also say dense environments limit fully autonomous formation flight [p.20] (our paraphrase; the extracted text is garbled there).

### Limitations we observed
- **Conclusions contradict the tables.** The text says collisions are "approximately 1/500 of AMCOFS and MADDPG" [p.23], but Table 5 gives 21.2% against 53.3% and 42.5%, and Fig. 16 ends near 165 against 415 and 300 [p.21]. Success is called "almost 100%" [p.22] but is 86%.
- **"Smoother" is not supported.** The smooth rate sums angle changes (Eq. 34), so lower should be smoother. I-MAPPO has the highest value: 1.0301 against 0.2237 for AMCOFS [p.22-23].
- **"Reconstruct in a very short time" is not flight recovery.** It is read from a reward curve over learning steps (Fig. 13c) [p.19-20].
- Results are described as being from the learning phase [p.23], and episodes do not stop at a collision [p.17].
- The same ± 5.8 appears for every method [p.22-23] with no explanation.
- There is no test without the DMPC part, so its benefit is unknown.
- Obstacle sensing range equals the 20 m obstacle safety distance [p.17], and at 45 m/s that is about 0.44 s of warning.
- Eq. 11 estimates the advantage only from state error [p.9], so reward does not enter it directly (our reading).

### Future work stated by the authors
> "In future work, we will extend this approach to the three-dimensional environment to enhance practical applicability." [p.23]
> "there are several important interests that require attention, which include variable topology structures and reconstruction response mechanisms to fit unknown environments" [p.23]

### How it could be improved
(Our ideas, not the authors'.)
1. **Clean evaluation.** Freeze the policy, end episodes at a collision, and run at least 5 training seeds x 300 unseen episodes. Report recovery time in seconds. Risk: the 86% may fall.
2. **Use DMPC as a teacher.** Limitation: the planner needs known obstacles. Train a local-sensing policy to imitate DMPC with DAgger, then fine-tune with PPO. Test: DMPC only, imitation only, and both. Risk: the student copies DMPC mistakes.
3. **Repair the advantage.** Keep normal advantage estimation and add the DMPC error as potential-based reward shaping, which keeps the optimal policy unchanged. Test: against Eq. 11 with equal steps. Risk: slower early learning.

### Use for SwarmFlow
- Weak evidence and low threat. Cite it as an example of planner plus RL for formation, not as a performance benchmark.
- Recovery rate: not reported. Recovery time: not reported. Same-slot return: not reported; the method aims for a new non-rigid shape. Noise, delay or packet-loss sweeps: not reported.
- Useful contrast: it changes the shape to avoid obstacles, while we return to fixed slots.
- Lesson: check that our own text matches our tables.

<a id="p6"></a>

## [6] Learning Resilient Formation Control of Drones with Graph Attention Network

[PDF](2409.01953_Resilient_Formation_GAT.pdf)

- Authors / year / venue as printed: Jiaping Xiao, Xu Fang, Qianlei Jia, Mir Feroskhan; 3 Sep 2024; arXiv preprint ("submitted to the IEEE for possible publication")
- Read: pages 1-10, complete (figures on pages 7 and 9 also viewed)

### Problem and method
One leader follows a path and the followers keep fixed offsets from it. A ground attacker at a fixed point blocks a follower's link to the leader when that follower is within 3.0 m (a denial-of-service, DoS, attack); the blocked relative position is set to zero [p.4, p.7]. A graph attention network (GAT) then estimates the missing leader information from neighbours within 0.8 m. The policy sees its own velocity, its position relative to the leader, and neighbours' relative positions and velocities; it outputs a velocity command [p.5]. The reward penalises squared formation error, control effort and a collision flag (weights 0.1 and 0.5) [p.5, p.7]. The actor and critic have two layers of 256 units and are trained with PPO in Unity ML-Agents for 3 million steps on an RTX 3090Ti [p.6-7].

### Test setup and key results
- Simulation: 1 leader and 6 followers; no obstacles are described. Baselines: distance, displacement and angle controllers, plain PPO, SAC [p.7-8].
- 10 test episodes per mission; training curves use three sessions [p.7-8].
- Formation error, GAT vs plain PPO: Circle without attack 0.1529 vs 0.4797; Circle with attack 0.1977 vs 0.2143; X-direction 0.2495 vs 2.9269; unseen Lemniscate 0.6018 vs 1.5977 [p.9].
- Hardware: five Tello drones, OptiTrack at 120 Hz, zero-shot transfer, a formation not seen in training, leader moving 2.0 m back and forth [p.8-9].

### Limitations stated by the authors
There is no limitations section. Three points are admitted in passing.
- Slower response, because the reward includes control effort:
> "leads to a longer response time for the GAT-based controller compared to the displacement-based method, resulting in a slightly higher formation error at the beginning" [p.8]
- Narrow attack and leader model (leader acceleration near zero, attacker fixed):
> "the DoS attack is launched from a ground attacker at a fixed position" [p.4]
- Unstable motion capture in the real flights:
> "Note that the data outliers are caused by the unstable positioning of MCS." [p.9]

### Limitations we observed
- **Slow start is understated.** In Fig. 9-10 the GAT error stays around 4-5 m for about 200 steps and settles only after about 300-400; the displacement controller settles in about 100 [p.7].
- **More collisions than plain PPO under attack.** X-direction 0.0230 vs 0.0000, Square 0.0143 vs 0.0000, Circle 0.0061 vs 0.0001. The text discusses only formation error [p.8-9].
- **Collisions are cheap in the reward.** A collision step costs 0.5, the same as a slot error of about 0.71 m (our calculation) [p.5, p.7].
- **Only one follower is learned in simulation**: "the attacked follower is driven by the policy" [p.7]. Many followers blocked at once is not measured in simulation.
- **It still needs to know it is under attack.** Algorithm 1 switches inputs with an "if under attack" test, although removing attack detection is claimed as a contribution [p.2, p.6].
- **Clean on/off loss only.** No random packet loss, delay or sensor-noise sweep.
- **Central computer and motion capture.** All policies run on one computer; the attack is simulated by zeroing a value [p.8-9].
- **Weak statistics.** 10 episodes and no spread in Table II. PPO does better with the attack (0.2143) than without (0.4797), which suggests large variation [p.8-9].

### Future work stated by the authors
None stated.

### How it could be improved
(Our ideas, not the authors'.)
1. **Message age instead of an attack flag.** Keep each neighbour's last message with its age, and let a small GRU predict forward. This removes the attack test and covers delay and random loss. Test: sweep loss 0-50% and delay 0-300 ms against zero-masking. Risk: the memory drifts when the leader turns during a long blackout.
2. **Block random groups of followers.** Train one shared policy on all followers and mask a random subset each episode. Test: error against number blocked (1 to 6). Risk: with a 0.8 m range, no path to leader information may remain.
3. **Treat collision as a constraint.** End the episode on collision, or tune the penalty with a Lagrange multiplier to a target rate. Test: compare collision rate at equal formation error. Risk: a timid policy with larger error.

### Use for SwarmFlow
- Cite as learned formation control with fixed offsets under communication loss, with real flights. Attention over neighbours with message age is worth copying.
- Not a direct competitor: no obstacle avoidance, so no avoidance-then-return behaviour.
- Recovery rate or recovery time after avoidance: **not reported**. Same-slot return: slots are fixed, but return after an avoidance manoeuvre is not tested. Noise, delay or packet-loss sweeps: **not reported**; only the on/off DoS case [p.4, p.9].
- Threat to novelty: low. We must not claim to be first to learn formation keeping under communication loss.
- Do not compare its 0.15-0.30 error directly with our 0.109 m: it averages over the whole episode, including the slow start [p.8].

<a id="p7"></a>

## [7] Swarm Intelligence in Collision-free Formation Control for Multi-UAV Systems with 3D Obstacle Avoidance Maneuvers

[PDF](2412.12437_Swarm_Intelligence_Formation_3D_Avoidance.pdf)

- Authors / year / venue as printed: Reza Ahmadvand, Sarah Safura Sharif, Yaser Mike Banad (University of Oklahoma); no year or venue printed; preprint (arXiv number 2412.12437)
- Read: pages 1-13, complete (figures on pages 9-11 also viewed)

### Problem and method
A group of UAVs crosses a gap between two buildings, squeezes its formation, avoids obstacles and spreads out again. Nothing is learned; it is a hand-designed controller. A central part places the UAVs inside a moving "barrier area" using Lloyd's algorithm, which spreads points evenly [p.3-5]. Each UAV then adds a spring-damper force to avoid neighbours and a pigeon-inspired force to avoid obstacles [p.4-7]. The obstacle force has a rotating part so that a UAV does not stop in front of an obstacle; the new step is extending this rotation to 3D [p.6-8]. An obstacle is noticed inside a detection range and a 60 degree field of view [p.5, p.7, p.9]. UAVs are point particles with acceleration control [p.2].

### Test setup and key results
- Three simulated cases: 8 UAVs without obstacles (145 s), 8 UAVs with three static and one moving obstacle, 12 UAVs in 3D (140 s); time step 0.1 s [p.8-11].
- Detection range 2 m, safety range 1 m; the formation moves at 1 m/s [p.4, p.9].
- Results are trajectory plots and distances from UAV1. The authors report that no UAV comes closer than 2 m to UAV1 [p.9, p.11].
- Baselines, repeated trials, success rate, sensor noise, hardware: **not reported**.

### Limitations stated by the authors
There is no limitations section. The text gives these restrictions.
- Simplified dynamics:
> "we model the UAVs as particles" [p.2]
- Formation control depends on a central controller:
> "uses a centralized controller for the optimal formation control/recovery" [p.1]
- The method needs enough free space:
> "provided the barrier is large enough to enclose the UAVs with predefined safety areas" [p.4]
- The planar version can get stuck; this is their reason for the 3D version:
> "they might get stuck for a while between their neighbor UAV and the detected obstacle" [p.7]

### Limitations we observed
- **One run per case.** No random trials, so "safe and reliable" [p.9-10] has no statistical support.
- **No numbers for recovery.** Recovery is shown only as a picture. Reading the plots ourselves, distances spread from about t = 100 s and settle about 20-30 s later [p.9-11].
- **Safety is checked only for UAV1.** Distances between other pairs, and to obstacles or walls, are not plotted [p.9-11].
- **The 2 m claim does not hold at the start.** In Fig. 5(B) several distances begin below 2 m [p.9].
- **Easy moving obstacle.** There is one, slower than the 1 m/s formation and moving mostly the same way. Its speed is also inconsistent: [0.2, 0.05, 0] in Table 2 but [0.1, 0.025, 0] in the text [p.9-10].
- **Walls are not in the control law.** The three terms cover formation, neighbours and obstacles [p.8]. The gap is handled by shrinking the barrier area; who decides its size is not explained.
- **Scalability is claimed from 8 to 12 UAVs only**: "deploying any number of UAVs" [p.11]. No computing time is given.
- **No baseline**, although it claims to avoid the complexity of consensus methods [p.9-10].

### Future work stated by the authors
> "Future work could extend this framework to develop a learning-based neuromorphic digital-twin network for improved energy efficiency." [p.12]

This does not address the gaps above.

### How it could be improved
(Our ideas, not the authors'.)
1. **Use closing speed, not only distance.** Scale the avoidance force by time to closest approach, computed from relative velocity. Limitation: slow obstacle and 2 m range. Test: crossing and head-on obstacles from 0.5 to 5 m/s, 100 random runs each. Risk: noisy velocity estimates cause false reactions.
2. **Remove the central planner.** Each UAV estimates the free gap width locally, agrees on the smallest value with neighbours, and scales fixed slot offsets by it. Test: compare with the central version under packet loss. Risk: disagreement squeezes only part of the group.
3. **Measure recovery properly.** Fix each UAV's slot; start timing when the obstacle is cleared and stop when error stays below a tolerance for a hold time. Test: recovery rate and time over random scenes. Risk: the result depends on the tolerance, so report several.

### Use for SwarmFlow
- Cite as a classical method that covers static and moving obstacles plus formation recovery. The rotating-force avoidance is simple enough to be a hand-coded baseline.
- Recovery rate and recovery time: **not reported**; recovery is described in words and plots only [p.9-11].
- Same-slot return: **not claimed**. In Figs. 5-7 the distances from UAV1 return to about their earlier values, which suggests the same places, but the authors do not check it [p.9-11].
- Noise, delay and packet-loss sweeps: **not reported**.
- Threat to novelty: low. It does mean "formation recovery after static and dynamic obstacles" is not a new task; our difference is learning, local control, fixed slots and measured recovery.
- The evidence is weak, so do not use it as a performance benchmark.

<a id="p8"></a>

## [8] A Barrier-Modulated Architecture for Safe Affine Formation Control in Second-Order Multi-Agent Systems

[PDF](2606.08137_Barrier_Affine_Formation.pdf)

- Authors / year / venue as printed: Ashik Abrar Naeem, Mohammad Ariful Haque; 6 Jun 2026; arXiv preprint
- Read: pages 1-11, complete (figures on page 10 also viewed). Page numbers are the printed ones.

### Problem and method
Leaders move freely and followers keep a formation that may stretch, rotate or shear (an affine formation). The paper adds collision avoidance between agents. The command is the normal formation command multiplied by a factor between 0 and 1, plus a safety command [p.3]. The factor falls smoothly to 0 as the nearest agent approaches the safe distance. Two safety commands are offered: (1) a repulsive formula built from a control barrier function, a condition that keeps the state in a safe set; (2) a small actor-critic that learns **online** by adaptive dynamic programming (ADP) [p.4-7]. The learned part sees relative positions and velocities of nearby agents, weighted by danger. The dynamics are double integrators with unknown drag [p.3, p.9]. It is not deep RL trained over many episodes.

### Test setup and key results
- One 3D simulation: 4 leaders and 5 followers. The leaders "intentionally collapse to a single point" and then spread out again [p.9-10].
- Safe distance 0.5 m. Without safety the minimum distance falls to almost 0 m; with either safety controller it stays at or above 0.5 m (read from Fig. 4) [p.10].
- Peak mean formation error, read from Fig. 5: about 19 m (repulsive) and 10.5 m (ADP), vs about 2.6 m without safety over the same period (after t = 60 s). All return near zero by about 140 s [p.10].
- Results table, trials, seeds, noise, delay, hardware, outside baselines: **not reported**.

### Limitations stated by the authors
There is no limitations section. These are restrictions written in the method.
- Two-way communication only:
> "This paper only considers undirected graphs" [p.2]
- The learned part needs a safe starting policy:
> "The actor network requires an initially stabilizing (admissible) control policy to guarantee convergence." [p.6]
- Exploration noise harms tracking, so it must fade:
> "would permanently degrade the formation tracking accuracy and introduce steadystate chattering" [p.7]

### Limitations we observed
- **No outside obstacles.** The abstract claims "dynamic obstacle avoidance scenarios" [p.1], but the only test is agents avoiding each other [p.9].
- **Very little margin.** The ADP minimum distance touches about 0.5 m near t = 62 s, exactly the limit [p.10]. Any sensing error could break it.
- **Large detours.** The repulsive controller's error reaches about 19 m and its command spikes to about 19, against roughly 3 or less for ADP [p.10]. Neither is discussed.
- **The guarantee is conditional.** It needs agents to start safe, bounded forces from other neighbours and large enough gains [p.4]. Raising the gain also raises those neighbour forces, so the condition is partly circular (our reading).
- **Leader-follower pairs are not clearly covered.** The proofs use a safety push from both agents [p.4, p.8], but leaders follow an external path [p.3].
- **Proof and implementation differ.** The proof lets the barrier cost go to infinity at the boundary [p.8]; the actual cost is capped and the weights are clamped [p.3, p.9].
- **Perfect sensing** of neighbours' position and velocity is assumed.

### Future work stated by the authors
> "Future work will focus on extending this framework to directed communication topologies and the generalized nonlinear control affine system." [p.10]

### How it could be improved
(Our ideas, not the authors'.)
1. **Noise-aware safe distance.** Enlarge the safe distance by position error plus closing speed times message delay. Addresses the zero margin. Test: 0-0.2 m noise and 0-200 ms delay, 100 runs each, counting violations. Risk: slots become too tight to reach.
2. **Sideways push.** Add a force perpendicular to the line between agents, so they slide past instead of backing away. Addresses the 10-19 m detours. Test: peak error and recovery time at equal minimum distance. Risk: two agents choose the same side.
3. **Correct for agents that do not cooperate.** For leaders and outside objects, let the follower supply the whole avoidance push. Test: head-on objects at 1-5 m/s. Risk: acceleration limits make some cases impossible.

### Use for SwarmFlow
- **Useful idea:** the smooth factor 1 - exp(-beta x margin) [p.3] could replace our hard switch to the hand-coded controller with a gradual blend of learned and safe commands. For our velocity-command model a simpler first-order version should be enough.
- Cite as recent safe formation work, not as an RL competitor.
- Recovery rate or recovery time after avoidance: **not reported**. Fig. 5 only shows error returning near zero after the leaders spread out again [p.10].
- Same-slot return: each follower has one fixed target in the formation [p.3], but return is not measured.
- Noise, delay and packet-loss sweeps: **not reported**.
- Threat to novelty: low. Its formal proof is something we do not have, so we must not call our safety filter "guaranteed".

---

# B. Swarm navigation and collision avoidance

<a id="p9"></a>

## [9] LEARN: Learning End-to-End Aerial Resource-Constrained Multi-Robot Navigation

[PDF](2511.17765_LEARN.pdf)

- Authors / year / venue as printed: Darren Chiu, Zhehui Huang, Ruohai Ge, Gaurav S. Sukhatme (USC); arXiv v1, 21 Nov 2025; preprint
- Read: pages 1-20, complete (bibliography skimmed; Tables III-V and key figures also checked in the PDF)

### Problem and method
Each tiny Crazyflie must follow its own straight reference path through static pillars without collisions. PPO trains one shared policy. The actor sees its state error to the current path point, the relative position and velocity of the 2 closest neighbours (by radio), and 4x8 time-of-flight distances up to 2 m. It outputs four rotor thrusts. The reward is trajectory tracking + safety + efficiency. A control-barrier filter is used only in training, as a penalty, and only in the later stage. The actor is a small attention network without memory; the critic is recurrent and sees a true distance field. The simulator models rigid-body quadrotor dynamics. Fig. 5 shows about 1.5 billion training steps [p.9].

### Test setup and key results
- Simulation: 8 drones, 50 trials per case, static cylinders, against EGO-Swarm2 (ES2) and HDSM [p.11].
- Success of the whole team: straight line 0.880 (ES2 0.780, HDSM 0.300); swap goal 0.480 (ES2 0.440, HDSM 0.340) [p.11].
- Success per drone: 0.975 straight, 0.843 swap (ES2 0.950, 0.860) [p.11].
- No barrier penalty: swap team success falls from 0.48 to 0.14 [p.10-11].
- 24 drones: team success 0.16 straight and 0.06 swap [p.14].
- Hardware: up to 6 Crazyflies, all computing onboard, 6 obstacle layouts, single-drone gaps down to 0.2 m [p.16].
- **Reduced communication:** state exchange cut from 50 Hz to 5 Hz. Per-drone success stays 0.961-0.977 (straight) and 0.859-0.885 (swap). Team success is 0.837-0.880 and 0.408-0.530, with no clear trend [p.16].
- **Sensor noise:** noise is added in training, but there is no noise test or noise level [p.10].
- **Formation tracking:** claimed in the conclusion [p.19]; no formation test, metric or number exists in the paper.

### Limitations stated by the authors
1. Short-sighted; can fail in dead ends or mazes because the actor has no map or memory.
> "Without global map information or memory mechanisms, the system must rely on reactive adjustments, which may not suffice in adversarial or partially observable settings." [p.18]

2. Assumes static surroundings; moving objects and wind are open.
> "Rapidly moving obstacles, strong wind disturbances, or unpredictable third-party agents (e.g., humans or other robots) may challenge the policy’s reactivity." [p.18]

3. More collisions than ES2 in larger teams.
> "Our method, LEARN, becomes subject to higher collision rates in comparison to ES2 when 16 quadrotors are deployed." [p.14]

4. Range sensing of neighbours is not simulated.
> "It is important to note that we do not simulate ray tracing of neighboring quadrotors in training." [p.10]

### Limitations we observed
- The "10%" gain is only the straight-line case against ES2. In swap it is 4 points. With 50 trials (44 vs 39, and 24 vs 22 successes) neither gap is statistically significant (our Fisher test: p = 0.29 and 0.84) [p.11].
- The "communication delay" test only lowers the update rate. No latency, packet loss or radio failure is tested [p.14, 16].
- The text says straight-line collisions stay below 4%, but the 50 Hz row of Table V shows 0.080 and 0.120. Table IV gives 0.020 for the same case [p.11, 14, 16].
- Fig. 8 shows about 0.12 (LEARN) against 0.26 (ES2) team success at 24 drones, straight line. So ES2 wins there, and the text (0.16) disagrees with the plot [p.13-14].
- A mean position error below 0.1 m is claimed [p.3], but no table reports it. Fig. 12 shows deviations and some end errors of several tenths of a metre [p.17].
- Hardware: "near zero collision rates", with no flight count or collision count [p.16].
- The number of training seeds is not reported [p.9].

### Future work stated by the authors
> "Future work will explore scaling to larger teams, incorporating more diverse sensor modalities, and integrating memory for long-horizon reasoning in dynamic environments." [p.19]

> "One can include disturbances and faster moving objects within training to improve the controller." [p.18]

### How it could be improved
(All ideas are ours.)
1. **Memory for moving obstacles** (limits 1, 2). Give the actor a 16-32 unit GRU over range readings and train with crossing cylinders at 0.5-2 m/s. Test: with and without GRU, 50+ paired layouts per speed. Risk: little microcontroller time is free.
2. **Real communication stress** (observed). Add message age to each neighbour input and train with random delay and burst loss. Test: delay 0-300 ms by loss 0-50%, plus total loss. Risk: over-cautious flight.
3. **Runtime safety only when needed** (limit 3). Turn on the barrier filter only when closest-approach time is under a threshold. Test at 16 and 24 drones, reporting collisions, intervention rate and time. Risk: infeasible optimisation in crowds.

### Use for SwarmFlow
- Closest idea to ours: each drone has its own reference, leaves it for an obstacle, and then tracks it again. We must cite it and not claim that this pattern is new.
- Still different: no moving target, no formation error, no moving obstacles.
- Recovery rate or recovery time after avoidance: not reported. Same-slot return: not measured; success only means reaching the goal within 0.1 m [p.10].
- Sweeps: update rate only [p.16]; no noise, delay or packet-loss sweep.
- Copy: the training-only barrier penalty and the 50 to 5 Hz sweep. Our missing rotor physics is a clear weakness beside this paper.

<a id="p10"></a>

## [10] PanoDP: Learning Collision-Free Navigation with Panoramic Depth and Differentiable Physics

[PDF](2603.07644_PanoDP.pdf)

- Authors / year / venue as printed: Hao Zhong, Pei Chi, Jiang Zhao, Shenghai Yuan, Xuyang Gao, Thien-Minh Nguyen, Lihua Xie; arXiv v1, 8 Mar 2026; preprint
- Read: pages 1-8, complete (references skimmed; Table II and Figs. 3-8 also checked in the PDF)

### Problem and method
Each drone must fly to its own goal without collisions and without any radio. It sees four depth images joined into a 360-degree panorama, plus 10 numbers about its own motion, goal direction and safety margin. A small CNN with wrap-around padding and a GRU memory output an acceleration command and a velocity estimate. Training is not RL: the loss (speed tracking, collision, obstacle, acceleration, jerk) is back-propagated through a simple differentiable flight model with drag and random disturbance. The integrator is second-order point motion [p.3]; rotor dynamics and downwash are not described. Training uses 4-8 drones, batch 1024, 165 steps and 50 K iterations on one RTX 4090 [p.4-5].

### Test setup and key results
- Circle swap: all drones cross the centre. 64-512 drones, 12 configurations, 3 random maps each, simulation only [p.6-7].
- Success (no safety-margin violation): 84.4, 80.7, 80.6, 87.2% for 64, 128, 256, 512 drones. Forward camera only: 50.0-62.2% [p.7].
- Best classical method (D-CBF, given exact neighbour states): 82.8, 78.1, 78.6, 84.4% [p.7].
- At 3.0 m/s: 76.6%, against 73.3% (D-CBF) and 44.5% (forward camera) [p.7].
- Without GRU: jerk +74.6%, training success 0.966 to 0.938 [p.5].
- Camera failure (10 seeds x 1024 drones): front camera loss 96.7 to 36.9%, right -24.3 points, left -1.8 points [p.6-7].
- **Moving obstacles: not evaluated.** The abstract promises both "dynamic obstacles" and sweeps over "dynamic behaviors" [p.1]. Table II(c) is labelled static obstacles, no table or figure reports a moving obstacle, and the conclusion says obstacles were static [p.7-8]. The only moving hazards are the other drones.

### Limitations stated by the authors
1. Only round, static obstacles and moderate speed.
> "The current evaluation considers spherical static obstacles and speeds up to 3.25 m/s." [p.8]

2. Larger teams or sharper images need more hardware.
> "Scaling beyond 512 agents and higher panoramic resolution likely requires multi-GPU training, while a fused CUDA stitching kernel can reduce per-frame overhead for onboard inference." [p.8]

### Limitations we observed
- The abstract and contributions oversell: "dynamic behaviors" are announced but never tested (see above).
- Success does not check goal arrival. It only needs positive clearance for the whole episode [p.4], so a slow or stuck drone can count as a success. The abstract's "completion rates" are not reported.
- Only 3 maps per case and no spread in Table II. Leads over D-CBF of 2-3 points are weak evidence [p.7]. Training seeds are not reported.
- PanoDP is not always best: RAMFT wins at N=64 and at 2.25 m/s, D-CBF at density 0.5 [p.7].
- The text claims the longest time to first collision at all speeds [p.6]. Table II(c) shows 15.7 s at 0.75 m/s, against 47.6 s for CBF-AF [p.7].
- No PPO or other RL baseline was run; the authors rely on an earlier paper [p.6]. The abstract's "non-physics-guided" learned baseline is therefore missing.
- The camera-failure numbers in the text match the curve *without* rotation augmentation. The full method loses more with the right camera blocked: 97.9 to 66.8% [p.7].
- AirSim forest: pictures only, 8 drones in the image, no success rate [p.7-8].
- 13-19% of drones still violate the margin in the scaling test. No hardware, onboard timing or noise sweep.

### Future work stated by the authors
> "Extending to dynamic obstacles and higher speeds will further stress-test the panoramic encoder." [p.8]

> "Future work targets transfer to physical multi-drone platforms under sensor noise, latency, and regulatory constraints." [p.8]

### How it could be improved
(All ideas are ours.)
1. **Moving obstacles in the differentiable loss** (limit 1). Give each sphere a velocity and penalise predicted closest approach over 1-2 s, not only present distance. Test: crossing, head-on and sudden objects at 1-6 m/s; GRU against no GRU. Risk: gradients vanish when the object is not yet visible, so add a value function (SHAC style).
2. **Honest success metric** (observed). Success = safe AND at the goal within a time limit; also report deadlocks. Use 50+ maps with confidence intervals. Risk: headline numbers fall.
3. **Camera dropout in training** (observed). Blank one random view for part of an episode and feed a validity mask. Test: repeat Fig. 6 with the full method. Risk: slightly worse normal flight.

### Use for SwarmFlow
- **Affects our novelty:** gradients through a differentiable flight model, a GRU, and one shared decentralized drone policy already exist here. We cannot claim this combination as new; we must cite it. Our SHAC version adds a learned critic.
- Not covered here: formation, fixed slots, a moving target, moving obstacles and return after avoidance. Our crossing and head-on scenarios fill the gap the authors admit.
- Recovery rate, recovery time and same-slot return: not reported. Noise, delay and packet-loss sweeps: not reported; Gaussian depth noise is only a training aid [p.3], and there is no radio.
- Copy: train with 4-8 drones, then test our policy at 16-64 without retraining; the single-sensor failure test; D-CBF as a published baseline.
- Do not compare success rates directly: tasks and definitions differ.

<a id="p11"></a>

## [11] Communication-Free Collective Navigation for a Swarm of UAVs via LiDAR-Based Deep Reinforcement Learning

[PDF](2601.13657_CommFree_LiDAR_Swarm_DRL.pdf)

- Authors / year / venue as printed: Myong-Yol Choi, Hankyoul Ko, Hanse Cho, Changseung Kim, Seunghwan Kim, Jaemin Seo, Hyondong Oh; arXiv v1, 20 Jan 2026; preprint
- Read: pages 1-16, complete (bibliography skimmed; Table III and Figs. 7, 9-11 also checked in the PDF)

### Problem and method
One leader knows the goal; the followers do not know the goal or who leads. They stay near their neighbours and so follow the leader, with no radio and no GPS. Neighbours carry reflective tape, are found in the LiDAR cloud by clustering, and are tracked by a Kalman filter. The follower policy (PPO) sees its own velocity and attitude, up to 6 neighbours, and a 72x12 obstacle grid. It outputs a 3-D velocity command. The reward covers flocking, obstacles, stable flight, neighbour visibility and collision. The network is a CNN plus MLP without memory. Training: Isaac Sim (OmniDrones), 5 UAVs, 512 environments, 500 million steps, RTX 4090 [p.8].

### Test setup and key results
- 100 trials per scenario [p.9]. Baselines: PACNav, VPF, and the expert behind a DAgger method [p.9-10].
- Success, 5 UAVs: pillars with 5 m gaps 97% (PACNav 82, DAgger expert 69, VPF 27); realistic forest 72% (31, 22, 5) [p.10].
- Pillars with 5 m gaps by number of followers (2, 4, 6, 8, 10): 93, 97, 88, 56, 46% [p.11].
- Without the visibility reward, dense success falls from 97 to 67% [p.12].
- Hardware: five 250 mm quadrotors, Livox Mid-360, Jetson Orin NX; 2 indoor and 3 outdoor scenes, no collisions [p.12-14].
- Neighbour detection rate 100%, precision 99.2%, excluding drones outside the field of view [p.13].

### Limitations stated by the authors
1. Large teams fail in narrow gaps, because drones stay at similar height to see each other.
> "The policy demonstrates moderate scalability but degrades due to geometric constraints, suggesting that robust large-scale application requires policies that better utilize three-dimensional space." [p.11]

2. Large teams without radio do not agree well on direction.
> "decreased alignment reveals a key limitation of decentralized control: difficulty achieving directional consensus in large swarms" [p.11]

3. Neighbour detection works only to about 10 m.
> "beyond approximately 10 m the low point density prevented reliable detection for our UAV size" [p.12]

4. Tracking cost grows quickly with point count.
> "the computational load of the object tracker, which scales quadratically (O(n2)) with the number of points n, becomes a significant bottleneck on onboard embedded systems" [p.12]

(No separate limitations section.)

### Limitations we observed
- Each real environment was flown once for the reported results; the ± values are variation over time, not over trials [p.13-14].
- Real flights are looser than simulation: flock radius 2.30-2.86 m against 1.39-1.61 m, alignment 0.48-0.81 against 0.88-0.94 [p.10, 15].
- Moving obstacles are never mentioned in any test. All obstacles are pillars, trees, rocks, blocks and walls [p.10, 13-14].
- In simulation neighbours are identified from ground truth; false or swapped detections are not modelled [p.8].
- Noise and delay are fixed (0.02 m, 0.05 m/s; 0.1 s and 0.2 s), with no sweep [p.8].
- The learning baseline was not trained; its expert replaced it [p.10]. No communication-based method shows the price of having no radio.
- One leader is a single point of failure; leader failure is not tested. Losing the leader ends the trial [p.9].
- Flight speeds are not reported. From the figure scales we estimate roughly 0.4-0.6 m/s outdoors [p.14].
- Training seeds are not reported.

### Future work stated by the authors
> "Future work will focus on enhancing scalability to larger swarms and exploring more complex collective behaviors like adaptive role-switching." [p.15]

### How it could be improved
(All ideas are ours.)
1. **Use height in gaps** (limit 1). Replace the "match leader height" reward by a band, for example ±1.5 m, plus a penalty only when a neighbour leaves the LiDAR view. Test: 8 and 10 followers, 5 m gaps, 100 trials against 56% and 46%. Risk: the view reaches only 7 degrees downward, so upper drones lose lower ones; downwash also matters.
2. **Memory for hidden neighbours** (observed). Add a GRU and keep a lost neighbour as a prediction with its age. Test: forced occlusions of 0.5-3 s; measure leader loss and time to regroup. Risk: following a wrong prediction.
3. **Moving obstacles and tracker faults** (observed). Train with crossing objects, missed detections and false tracks. Test: sweep object speed and miss rate. Risk: confusing reflective objects with neighbours.

### Use for SwarmFlow
- Low threat to our novelty: this is flocking. There are no fixed slots, no slot error and no same-slot return.
- Recovery rate or time after avoidance: not reported. "Recovery" here means descending to see neighbours again [p.7]. Fig. 11(b) shows the flock radius going 1.98, 3.10, 2.16 m around pillars: regrouping in one flight, not measured as recovery [p.14].
- Noise, delay and packet-loss sweeps: none. Its measured 0.1-0.2 s perception delay is a realistic value for our tests.
- Our design uses neighbour broadcasts. We should test total radio loss and state this dependence openly.
- Its 10 Hz velocity command sent to a PX4 autopilot [p.13] supports our velocity-command level as a deployable interface. It does not validate our point mass.
- Copy: 100 trials per case and flock-size tests.

<a id="p12"></a>

## [12] Back to Newton’s Laws: Learning Vision-based Agile Flight via Differentiable Physics

[PDF](2407.10648_Back_to_Newtons_Laws.pdf)

- Yuang Zhang, Yu Hu, Yunlong Song, Danping Zou, Weiyao Lin / 16 Jul 2024 (arXiv v2) / preprint
- Read: pages 1-16, complete (figures on p.4, 6, 8, 10, 12 also checked in the PDF)

### Problem and method
Drones fly to a goal through clutter using a depth camera. The loss gradient flows back through a differentiable simulator; there is no critic and no teacher. The simulator is a point mass with thrust-acceleration commands, control delay and air drag [p.4]. Input: 16x12 depth map, target velocity, attitude, optional velocity. Network: CNN + GRU [p.6]. The loss has velocity tracking, obstacle avoidance, acceleration and jerk terms [p.4-5]. For swarms, every other drone is simply a spherical obstacle [p.7].

**Training details we could copy**

| Item | Value |
|---|---|
| Gradient decay | State gradient x e^(-α∆t) per step, α = 0.92, ∆t = 1/15 s [p.5, 15]: 0.94 per step, half-life 0.75 s (our arithmetic) |
| What is decayed | "position and velocity gradient" [p.5]; decay of the GRU state is not mentioned |
| Delay | Fixed delay τ = 1/15 s, then exponential smoothing with λ = 12 (about 83 ms) [p.4, 13] |
| Randomised | Obstacle sizes and positions [p.4]; drag around the calibrated value [p.13]; small change of ∆t [p.15]. Amounts not given |
| Velocity loss | Uses the 2 s average velocity, so short dodges are cheap; no gradient through the target velocity [p.4] |
| Obstacle loss | Multiplied by approach speed; β1 = 2.5, β2 = 32 [p.4-5] |
| Weights | velocity 1, obstacle 2, acceleration 0.01, jerk 0.001 [p.5] |
| Optimiser | AdamW, lr 0.001 with cosine decay, weight decay 0.01, 64 envs x 150 steps (10 s), 50000 iterations [p.15] |

Warning: the printed barrier ln(1+e^(β2(dk−rq))) grows with distance [p.4]. The sign must be negative. The position update also lacks a ∆t on the velocity term.

### Test setup and key results
- Real single drone: 10/10 in most cells, but 5/7 in the forest at 23 m/s commanded [p.8, Fig. 5K].
- Real swarm: 6 drones swap sides through a narrow gate at the same time [p.9].
- Simulated gate swap: 100% at 2.0 m/s and 80% at 2.5 m/s, equal to Ego v2 [p.10, Fig. 6F].
- Simulated forest: about 90% against 60% for Agile near 10 m/s [p.12, Fig. 8A]; 10 repeats per experiment [p.11].
- Needs 10% of PPO's samples [p.11]. Without decay (BPTT), the final reward is much worse, even below PPO [p.12, Fig. 8E].

### Limitations stated by the authors
There is no limitations section. These are admissions inside the text.

Plain backpropagation fails:
> "directly applying the vanilla differentiable physics method did not work properly, primarily due to gradient explosion, as pointed out in [23]" [p.11]

The swarm test needs motion capture:
> "we employ a motion capture system to obtain reference directions. We use velocity estimation from the motion capture system as input to each neural network policy." [p.9]

The physics is simplified on purpose:
> "Instead of seeking to accurately model the real-world quadrotor dynamics, we opt for using a simple point mass model" [p.4]

Some speeds were not tested:
> "The lack of higherspeed data in environments D, G, and H is attributed to the site’s size limitations" [p.7]

### Limitations we observed
- The number of real swarm runs is not reported; the text only says all six passed [p.9].
- The headline 90% is from simulation at 10 repeats. The hardest real case is 5/7 = 71% [p.8].
- Odometry-free flight was shown for one drone; the gate swarm used mocap velocity [p.9].
- Real swarm size is only 6; no team-size sweep and no formation task.
- Moving-obstacle tests are three simple cases (door, box, swinging ring) [p.8].
- PPO comparison is unclear: the text says the number of environments is identical, but the tables give 64 and 256 [p.15].
- No sensor-noise, delay or drag sweep. Seed count not reported.
- Downwash is not modelled or discussed.

### Future work stated by the authors
Only wider applications; no technical plan.
> "Such versatility paves the way for a broader range of applications in fields such as search and rescue, logistics, inspection, entertainment, and agriculture." [p.13]

### How it could be improved
All ideas are ours.
1. **Critic at the end of a short window** (limitation: decay hides long-term effects such as returning to a slot). Combine decay with a SHAC value function. Test keep = 1.0, 0.98, 0.955 with 3+ seeds. Risk: critic error.
2. **Randomise τ and λ per flight** (fixed delay). Test on delays outside the training range. Risk: slower, more cautious flight.

### Use for SwarmFlow
- **Must cite.** Closest precedent for our SHAC route: point mass, analytic gradients, GRU, decentralised policy, real transfer. We cannot claim that training drone swarms through a differentiable point mass is new.
- Our code already has this decay. `--blame-recent` sets `grad_keep` = 0.955, which equals e^(-0.92 x 0.05) at our time step. But `models/practice-close/config.json` shows `grad_keep` = 1.0, so our best model did **not** use it. An on/off ablation is cheap, but expect a smaller effect: our window is 2 s with a critic, theirs 10 s without.
- Still missing in our simulator: command delay, randomised response time, drag, ∆t jitter.
- Its real transfer needed delay and drag calibration, so it does not prove our model would transfer.
- Recovery rate, recovery time, same-slot return: not reported. Noise, delay or packet-loss sweeps: not reported. Our formation-recovery novelty is safe from this paper.

<a id="p13"></a>

## [13] Dashing for the Golden Snitch: Multi-Drone Time-Optimal Motion Planning with Multi-Agent Reinforcement Learning

[PDF](2409.16720_Golden_Snitch_MultiDrone_TimeOptimal.pdf)

- Xian Wang, Jin Zhou, Yuanli Feng, Jiahao Mei, Jiming Chen, Shuo Li / 5 Mar 2025 (arXiv v2) / preprint
- Read: pages 1-7, complete (tables and figures on p.5 also checked in the PDF)

### Problem and method
Several drones fly through the same waypoints as fast as possible without hitting each other. Training uses independent PPO with one shared policy, value normalisation and masking of data from crashed drones [p.3-4]. Each drone sees its next 2 waypoints, its velocity and rotation, and the relative position, velocity and distance of **every** other drone [p.2]. It outputs total thrust and body rates. The reward has progress, smoothness, a safety term and a crash term [p.2-3]. The safety term grows when two drones are close **and** closing. A collision does not end the episode; it only adds a penalty (soft collision-free mechanism) [p.3]. Networks are 2-layer MLPs with 128 units; there are 72 parallel environments at 100 Hz [p.4]. The simulator is a simplified quadrotor with linear drag and 0.05 s actuator lag [p.4]. Training takes 21 min to 1 h 52 min on an RTX 4090 D [p.5].

### Test setup and key results
- Simulation: 1, 2 and 3 drones on five tracks, and 5 drones on one larger track; "thousands" of trials with waypoint noise [p.5].

| Drones | Success (all drones finish 3 laps) | Collision rate |
|---|---|---|
| 2 | 98.6-100% | 0-1.4% |
| 3 | 63.2-89.2% | 7.2-24.5% |
| 5 (other track) | 83.8% | 5.9% |

(Table III [p.5], five-drone text [p.6].)
- Hardware: **two** 305 g drones, onboard inference, OptiTrack, 5.5 x 5.5 x 2.0 m; 13.65 m/s top speed, 0.35 m minimum distance [p.6].
- Baselines: a single-drone policy and the single-drone CPC optimiser [p.6].
- Number of training seeds and of real flights: not reported.

### Limitations stated by the authors
No limitations section. Small admissions:

Multi-drone flight is slower than single-drone flight:
> "Despite a slight reduction in performance, the multi-drone approach achieves competitive results with low collision rates" [p.4]

The dynamics are simplified:
> "we adopt a simplified nonlinear quadrotor dynamic model based on [2], which reduces computational complexity compared to high-fidelity 3D simulations" [p.4]

The safety distance is re-tuned for each team size:
> "we adjust the safe radius based on the number of quadrotors" [p.4]

### Limitations we observed
- **Safety falls quickly with team size.** On the Candy track, success drops from 98.6% (2 drones) to 63.2% (3 drones), with a 24.5% collision rate [p.5]. The text still says multi-drone policies "consistently maintain low collision rates" [p.5].
- The slowdown is not slight: on Arrow, 5.668 s for three drones against 3.510 s for one, about 61% slower [p.5].
- Input size is 7(N-1), so it is fixed by the number of drones [p.2]. A trained network cannot fly with another team size.
- Hardware used only 2 drones, the easy case; 3 and 5 drones were simulation only.
- Neighbour states come from motion capture. Radio delay, packet loss and missing neighbours are not tested.
- No obstacles other than drones.
- No multi-drone baseline, although EGO-Swarm, MADER and others are cited [p.1].
- The text says the critic uses the global state, but Algorithm 1 feeds it the local observation [p.3-4].
- No ablation of the soft collision mechanism, the masking or the value normalisation.

### Future work stated by the authors
> "enhancing temporal reasoning through LSTM-based trajectory prediction for dynamic obstacle handling" [p.6]

> "incorporating LiDAR/event camera observations to enable GPSdenied navigation" [p.6]

> "developing team reward mechanisms for coordinated tasks like formation flight" [p.6]

### How it could be improved
All ideas are ours.
1. **Attention or pooling over neighbours** (fixed team size). Encode each neighbour with the same small network, then combine. Train on random N = 2-5, test on N = 6-8. Risk: pooling may hide the one most dangerous neighbour, so keep the nearest one separate.
2. **Raise the collision price automatically** (hand-tuned safe radius and weights). Use a Lagrange multiplier that grows while the collision rate is above a target such as 1%. Compare lap time at an equal collision rate. Risk: oscillation, or very slow flight.
3. **Train with delayed and lost neighbour states** (perfect mocap). Keep the last message and give its age as input. Sweep delay 0-200 ms and loss 0-30%. Risk: at 26 m/s relative speed, even 50 ms means 1.3 m, so the task may become impossible without slowing down.

### Use for SwarmFlow
- **Cite as motivation:** in 2025 the authors named formation flight with team rewards as future work. Our project works on formation flight, but in a much simpler simulator.
- **Copy:** the idea of penalising closeness only when closing. Our reward already has a similar closing-risk term, so this is supporting evidence and not a new part.
- **Copy:** report success against team size. Their sharp fall from 2 to 3 drones shows why our single result at N = 8 is not enough.
- **Do not compare numbers directly:** they race at up to 27 m/s with attitude dynamics; we fly at up to 3 m/s as a velocity-controlled point mass. Our 0/360 crashes does not mean we are safer.
- Recovery rate, recovery time, same-slot return: not reported. Noise, delay or packet-loss sweeps: not reported (only waypoint noise). No threat to our novelty.

<a id="p14"></a>

## [14] Superhuman Safe and Agile Racing through Multi-Agent Reinforcement Learning

[PDF](2605.22748_Superhuman_Safe_Agile_Racing_MARL.pdf)

- Ismail Geles, Leonard Bauersfeld, Markus Wulfmeier, Davide Scaramuzza / June 2026 (arXiv v2) / preprint
- Read: pages 1-16, complete, supplement included (figures on p.3-5 also checked in the PDF)

### Problem and method
Up to four drones race through seven gates without crashing into each other, including against a human champion. Training is recurrent PPO with **league-play**: the learner flies against its own old checkpoints (75%) or a fixed league of 20 other policies (25%) [p.9]. Each drone sees its own state, gate corners, and the relative position and velocity of each opponent. A Perceiver attention encoder accepts any number of opponents in any order; an LSTM adds memory [p.9]. Actions are thrust and body rates at 50 Hz. The reward has progress, body rate, proximity and rank terms, plus terminal crash penalties [p.10]. The simulator is Flightmare/Agilicious with a particle-based downwash model [p.8-9]. Training uses 200 million steps, about 27 h on one RTX 4090 [p.9], not counting the league opponents [p.13].

### Test setup and key results
- Hardware: 220 g drones, 42-camera motion capture, one 75 m track, one human pilot [p.2, 10].
- Real race completion: 100% with 2 and 3 agents, 90.87% with 4; against the human 100% (1v1) and 91.67% (3v1) [p.3].
- Simulation: 64,000 four-player races, five training methods, four checkpoints each [p.3].
- Average crash rate over 1-8 identical agents: 23.30% league-play, 77.99% single-agent [p.6].
- Trained with 4 agents, tested up to 8: completion falls to 56% at 8 [p.6].
- Randomised: thrust, torque, drag and inertia ±10%, mass ±5%, action delay up to 40 ms [p.10].

### Limitations stated by the authors
It depends on motion capture:
> "Our policies currently act on full state estimates from motion capture, with position and velocity measurements of every agent" [p.8]

A camera would not see all opponents:
> "a limited field of view leaves opponents only partially observable" [p.8]

The downwash model is rough:
> "the airflow model is only a very coarse approximation" [p.9]

Safety falls above the training team size:
> "gradually decreasing to 56% at eight competing agents" [p.6]

Pure speed may still win when only first place counts:
> "the higher win rate of time-optimal (single-agent) policies may outweigh their higher crash rate" [p.6]

Responsibility is unclear:
> "learned policies that reason about future collisions through training rather than explicit rules present challenges for accountability" [p.8]

### Limitations we observed
- **Few real races.** Each race gives one trial per pilot [p.3], so 12 trials with 4 agents means only 3 races, and the 3v1 result comes from 4 races.
- One track, one human pilot. The human's best running lap was close: 5.19 s against 5.10 s [p.11].
- **The 50% headline uses a weak baseline.** The single-agent policy cannot see opponents [p.3]. Against ordinary self-play the gain is much smaller: about 28% down to 23% crashes (read from Fig. 2B), and the spread bands overlap in Fig. 2A [p.5].
- Crash rate is still about 20% in simulation (Fig. 1C) [p.4].
- The paper says safety comes "without explicit safety constraints" [p.6], yet the reward has a proximity penalty and crash penalties [p.10].
- All policies run on one desktop computer, not onboard [p.10].
- Noise and opponent dropout are used in training [p.8], but their size is not given and no sweep is shown.
- Downwash is tested only with two drones flying circles [p.15], not in races.

### Future work stated by the authors
> "Moving to vision-based perception, as demonstrated for single-agent racing [6], would remove this dependence and enable deployment outside instrumented spaces" [p.8]

> "League-based training could incorporate not only autonomous opponents but also models of human behavior" [p.8]

> "Developing such interpretability tools will be essential for responsible deployment of interaction-aware autonomous systems in multi-agent environments." [p.8]

### How it could be improved
All ideas are ours.
1. **Random team size in training** (56% at 8 agents). Draw 2-8 agents per episode, with the same attention encoder. Compare with fixed-4 training at an equal number of steps. Risk: slower learning and weaker results at 4.
2. **Add a safety filter only when prediction shows contact** (about 20% crashes). Roll commands forward and make the smallest change that keeps distance. Report crashes and lap time with and without it. Risk: at 22 m/s the filter may have no feasible command, or may cause gate crashes.
3. **Limited-view training with track memory** (full mocap state). Hide opponents outside a camera cone and let the LSTM remember them. Sweep view angle and dropout. Risk: an overtaking drone from behind stays invisible.

### Use for SwarmFlow
- **Copy: mixed teammates.** We train one shared policy, so all neighbours behave alike. In 25% of flights, let some neighbours fly an older checkpoint, the hand-coded controller, or a stuck command. The paper shows why: jointly trained agents fell to about 60% completion once their partners changed [p.6].
- **Copy: attention encoder and the 1-8 agent sweep** for our missing team-size test. The ablation without attention was very poor [p.4-5].
- **Copy: randomisation ranges** above, once we use fuller physics. For downwash, a simple downward-force cone would be cheaper than their particles.
- **Must cite** as strong 2026 evidence for multi-agent RL on real drones.
- It is racing: no formation, slots or moving obstacles other than drones. Recovery rate, recovery time and same-slot return after avoidance: not reported. Noise, delay or packet-loss sweeps: not reported. Our specific novelty is not threatened.

<a id="p15"></a>

## [15] Network Distributed Multi-Agent Reinforcement Learning for Consensus Control of Quadcopters

[PDF](2606.02107_Network_Distributed_MARL_Consensus_Quadcopters.pdf)

- Youssef Mahran, Zeyad Gamal, Aamir Ahmad, Ayman A. El-Badawy / 2026 / accepted at IEEE MELECON 2026
- Read: pages 1-7, complete (p.5 also checked in the PDF)

### Problem and method
All drones must meet at one common position ("consensus"). Each drone talks to exactly two neighbours, so the communication graph is fixed [p.2]. Training is Multi-Agent Soft Actor-Critic (MASAC) with three separate policies for three agents [p.3, 6]. Each agent sees its own velocity and the relative position and velocity of its two neighbours, and outputs a 2D acceleration [p.3]. The reward is closeness to neighbours, low speed after consensus, and a penalty for losing consensus [p.3]. Networks have two hidden layers of 256 units [p.4]. The policy is trained on massless particles, then used as a planner above a low-level RL controller and attitude PID in gym-pybullet-drones [p.4]. Total training steps: not reported.

### Test setup and key results
- Three agents, 10 runs: distributed 3.7 s and 0.001 m error; centralised RL 3.6 s and 0.007 m [p.5].
- The three trained policies are copied in turn to larger teams, 10 rollouts per size [p.6]:

| Agents | Time to consensus (min) | Final error (m) |
|---|---|---|
| 3 | 0.06 | 0.0013 |
| 20 | 0.94 | 0.0121 |
| 50 | 4.23 | 0.0530 |
| 100 | 12.52 | 0.1603 |
| 250 | 32.17 ± 10.44 | 0.6440 |

- Obstacles, sensor noise, hardware: none.

### Limitations stated by the authors
No limitations section. The paper admits these points:

Convergence becomes slower in large teams:
> "As expected, the time to consensus increases with N due to slower information propagation in sparser graphs." [p.6]

The final spread grows in large teams:
> "achieving consistent convergence with increasing steady-state spread at large team sizes due to sparse information propagation" [p.1]

Agents may agree locally but not as a whole team:
> "This is due to the fact that with a fixed 2-Neighbor communication local neighborhoods may reach a cluster that is tight" [p.6]

(The sentence continues in the next column: "locally but not globally".)

### Limitations we observed
- **The goal is unsafe for real drones.** Agents are rewarded for zero distance [p.3], and Fig. 5 shows all three reaching the same x and y [p.5]. The reward has no collision term, and collisions are never reported.
- **Scaling is shown only for particles.** The section is titled "Consensus Particle Planner Scalability Test" [p.6]. The quadcopter simulation is one plotted case with three drones and no error figures [p.5]. The abstract's "swarms of up to 250 agents" should be read this way.
- 32 minutes to converge is not practical for small battery drones (our judgement). Training episodes last only 800 x 0.05 = 40 s [p.4].
- The conclusion says low error up to N = 250 [p.6], but 0.644 m is 4 times the value at 100 and is above the paper's own 0.2 m consensus threshold [p.3].
- In the scaling test, "time to consensus" means the spread stopped changing [p.6], not that agents came together.
- No classical consensus controller as baseline, although this is a standard linear control problem.
- Communication is ideal: no delay, packet loss or link failure, despite the "communication-aware" claim. In a ring, one failed drone breaks a link.
- Training seeds not reported; 2D planning only.

### Future work stated by the authors
None stated.

### How it could be improved
All ideas are ours.
1. **Add a few long-range links** (slow spreading). A ring of N agents has connectivity 2(1-cos(2π/N)): 0.59 for 8 agents but only 0.0006 for 250. Adding one or two random distant links per agent raises this strongly. Test time and final spread at N = 20-250. Risk: distant radio links may not exist in practice.
2. **Agree on a formation centre, not on one point** (collision by design). Subtract each drone's slot offset before the consensus calculation, and add a separation penalty. Report minimum distance. Risk: drones may block each other while swapping sides.
3. **Compare with the standard linear consensus law** under delay 0-300 ms and packet loss 0-30%. This shows whether RL adds anything. Risk: the simple law may win.

### Use for SwarmFlow
- **Low relevance.** It has no fixed slots, target tracking or obstacles, so it cannot serve as our main comparison.
- **Copy the test format:** train at one team size, test at many without retraining, and report mean ± standard deviation. Our configuration accepts 2-32 drones, so N = 4, 8, 12, 16, 24 is cheap to run.
- **Useful contrast:** each of our drones is given its own slot position directly, so global agreement does not depend on messages passing from drone to drone. This helps scaling, but it is also an assumption we must state: every drone knows the target.
- Cite as one example of zero-shot scaling, with the note that it was shown on particles. Like us, it uses a simplified planner model, but it at least connects that planner to a quadcopter simulation for three drones; we have not done this step.
- Recovery rate, recovery time and same-slot return after avoidance: not reported. Noise, delay or packet-loss sweeps: not reported. No threat to our novelty.

---

# C. Safety

<a id="p16"></a>

## [16] GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe Multi-Agent Control

[PDF](2401.14554_GCBFplus.pdf)

- Authors / year / venue: Songyuan Zhang, Oswin So, Kunal Garg, Chuchu Fan (MIT); arXiv v4, 7 Feb 2025; no venue printed, so preprint. (Later papers cite it as IEEE T-RO vol. 41, 2025.)
- Read: pages 1-20, complete (bibliography skimmed; Figs. 6, 7, 12, 13, 15 checked in the PDF)

### Problem and method
Each of N agents must reach its own goal without hitting agents or obstacles, using local information. A control barrier function (CBF) is a safety score h: it stays non-negative if every action obeys h_dot + alpha*h >= 0. GCBF+ learns one h and one shared policy with graph attention networks, so the neighbour count may change. It is not reward-based RL: a QP takes a simple goal-reaching controller (LQR/PID), changes it as little as possible to satisfy the CBF, and the policy imitates that QP action. Inputs are relative states and LiDAR hit points. Five dynamics are tested, up to a 6-DOF Crazyflie. Training is 1000 steps, about 3 hours on an RTX 3090 [p.9].

### Test setup and key results
- Trained with 8 agents and 8 obstacles; tested with up to 1024 agents and 128 static obstacles [p.10, p.12]. 3 training seeds x 32 instances [p.9].
- Baselines: GCBFv0, InforMARL, distributed MPC, centralized and decentralized hand-made CBF-QPs [p.9-10].
- At 8 agents, the hand-made decentralized CBF with alpha=1.0 is already about 100% successful in the single-integrator, double-integrator, Dubins and linear-drone cases (about 91% for Crazyflie). With alpha=0.1 it is too cautious (about 65%, single integrator; our reading of Fig. 6 [p.11]).
- Hardware: up to 8 Crazyflies; 32 position-swap trials with 6 drones, no collision; 8/8 with static obstacles; one hand-moved obstacle; landing on 4 moving robots [p.14-15].

### Limitations stated by the authors
No cooperation, so cautious behaviour:
> "In the current framework, there is no cooperation among the controlled agents, which leads to conservative behaviors." [p.15]

Deadlocks, because the goal-reaching part cannot escape them:
> "GCBF+ focuses on safety and delegates the liveness (i.e., goal-reaching) requirements to the nominal controller which is unable to resolve deadlocks." [p.12]

No proof that the trained network is safe:
> "it is difficult, if not impossible, to verify that the proposed algorithm can always keep the system safe via formal verification of the learned neural networks" [p.15]

Identical agents only:
> "we assumed that all the agents have the same underlying dynamics for simplicity" [p.15]

LiDAR was not real on hardware:
> "Since the CF drones do not have lidar sensors, the lidar observations are simulated using the current position of the drones." [p.14]

### Limitations we observed
- The conclusion says "over 80% safety rate" above 1000 agents [p.15]. In Fig. 6 this holds only for the two 3D cases (about 85% and 92%). The 2D cases are about 55%, 60% and 66% [p.11].
- The text claims >98% success with 128 obstacles [p.12]; Fig. 7 shows about 96% for 256 agents in 2D [p.13].
- The theorem needs a valid h everywhere; the learned h is only a candidate.
- No sensor noise, delay or packet-loss test. Simulated obstacles are static; the moving-obstacle flight has no trial count [p.14].
- Slow: about 90% of agents arrive within 10x the nominal time [p.18]. On hardware, one off-board node computes everything [p.14].

### Future work stated by the authors
> "We are currently investigating methods of designing a high-level planner that can resolve such deadlocks and lead to improved performance." [p.15]
> "This informs our future line of work on looking into methods of verification of the correctness of the control policy." [p.15]
> "We leave the extension of our method for heterogeneous systems as future work." [p.15]

### How it could be improved
(All ours, not the authors'.)
1. **Deadlock:** detect low speed + large slot error + active constraint for 1 s, then add a small sideways velocity, with a side fixed by drone index. Test: block a slot, measure recovery time. Risk: oscillation.
2. **No noise handling:** tighten h by a margin from GPS noise, bias and delay. Test: noise sweep. Risk: no feasible action in tight formation.
3. **No guarantee:** for a small team use an explicit braking-distance h instead of a neural one; it can be checked by hand. Test: explicit against learned h, 8 drones. Risk: more cautious.

### Use for SwarmFlow
**Safety mechanism that suits us: the hand-made decentralized CBF-QP (Eqs. 35-37, 54), not the neural GCBF.**
Our flight model is dv/dt = (u - v)/0.28, limited to 5 m/s2, so the velocity command acts through a lag. A plain single-integrator CBF ignores braking distance. Use h = sqrt(2a(d - d_safe)) + n.(v_i - v_j) for objects (4a for two cooperating drones). The rule is linear in u, so each drone solves a 3-variable QP: smallest change to the policy command. Neighbours share the correction half each; objects and a failed drone get the full share. Also limit |u - v| to 1.4 m/s (0.28 x 5) to respect the acceleration limit. Keep our switch only for infeasible cases.

The authors dropped a switching design like ours:
> "This led to undesirable behavior and deadlocks in certain situations." [p.2]

Must cite. Decentralized 8-drone flight, moving obstacles and moving targets are therefore not new by themselves. It does **not** report recovery rate, recovery time, return to the same slot after avoidance, or any noise/delay/packet-loss sweep.

<a id="p17"></a>

## [17] Safe and Scalable Multi-Drone Payload Transport via CBF-based Reinforcement Learning with Zero-Shot Sim-to-Real Transfer

[PDF](2607.20665_CBF_MultiDrone_Payload_Transport.pdf)

- Authors / year / venue: Jaeyoun Choi, Oswin So, Songyuan Zhang, Cooper Taylor, Chuchu Fan (MIT); 2026; IEEE Robotics and Automation Letters, preprint version, accepted July 2026
- Read: pages 1-8, complete (bibliography skimmed; Fig. 2 checked in the PDF)

### Problem and method
Several drones carry one payload on cables to a goal position and angle, avoiding obstacles. The algorithm is DGPPO: PPO plus a learned discrete-time graph CBF that filters unsafe policy updates. One shared policy with a GRU memory uses local observations: own state, neighbours within 0.25 m, payload, goal and 8 LiDAR returns. The action is planar acceleration at 10 Hz. The simulator is a 2D point-mass model with virtual springs for cables. Reward covers payload pose error, effort and smoothness. Training randomizes team size (3-5) and cable stiffness, and adds 5% position and 30% velocity noise [p.3-4]. It took about 12 hours on an RTX 5090 [p.5].

### Test setup and key results
- Simulation: 3, 4, 5, 6 and 8 drones; 25 scenarios x 5 evaluation seeds per size [p.5]. Baselines: InforMARL with penalties, MAPPO-Lagrangian.
- With a strict 0.1 m goal, DGPPO reaches 84% against 59% for the 0.5-penalty version [p.6].
- Robustness, 5 drones, 100 episodes per condition: safety 76.2% normally; 72.4% with 2% dropout; 61.4% with 5% dropout; 71.4% and 52.6% with LiDAR noise of 0.03 m and 0.045 m [p.6].
- Hardware: Crazyflie 2.1, 3 drones in 5 easy and 5 hard scenarios, all successful; two scenarios repeated with 4-6 drones; one flight of a 5-drone and a 3-drone team sharing the space [p.7].

### Limitations stated by the authors
Flat motion and even cable spacing only:
> "This work is currently limited to planar payload transport with evenly distributed cable attachment points." [p.7]

One 6-drone flight stopped 0.5 m from the goal:
> "This suggests a terminal poserefinement limitation from reward shaping, not a safety failure." [p.7]

The 6-drone hard test was made easier:
> "the obstacle density is intentionally reduced to accommodate the larger formation footprint" [p.7]

Decentralization was imitated on one computer:
> "a centralized computer is used for state estimation and logging, while decentralized execution is emulated by providing local observation to each agent’s policy" [p.6]

### Limitations we observed
- "Safe" means about 65-78% of agents in simulation (Fig. 2 [p.5]); 76.2% in the nominal robustness test [p.6].
- A plain penalty of 0.5 is safer than DGPPO for 3, 4 and 5 drones in Fig. 2 (about 84/92/84% against 75/78/75%). DGPPO is clearly safer only at 8.
- The continuous-time proof needs a hard maximum tracking error. Only a mean error is reported (below 5.8 cm [p.6]), and the constants needed for tightening are never given.
- The proof treats the reference observation as constant during each 0.1 s step [p.4]. Neighbours and obstacles move in that time; their motion and tracking errors are not covered.
- "Zero-shot" still used a hand-chosen factor of 15 on accelerations [p.6] and a larger communication radius (0.30 m) in the two-team flight [p.7].
- One flight for the moving-team result. No physical LiDAR is described. No communication-delay test. Seeds are evaluation seeds; the number of training seeds is not reported.

### Future work stated by the authors
> "Future work will investigate broader attachment configurations, cable properties, and payload variations, as well as extend the framework to fully three-dimensional transportation." [p.7]

### How it could be improved
(All ours, not the authors'.)
1. **Incomplete margin:** use margin = tracking error + sensing error + relative speed x (step + delay), taken from logged 99th-percentile errors, not means. Test: safety with and without the added terms under dropout and delay. Risk: with 0.20 m spacing and 0.18 m contact distance, almost no margin is available.
2. **Dropout collapse:** predict a silent neighbour at constant velocity and grow its safety radius with message age. Test: 0-20% loss. Risk: over-cautious after long silence.
3. **Terminal error:** add a finer reward near the goal (they use one flat 'outside threshold' term). Test: final error at 0.05 and 0.1 m thresholds. Risk: pushing towards obstacles near the goal.

### Use for SwarmFlow
**Safety mechanism that suits us: the margin-tightening rule (Eq. 10), placed inside a per-drone CBF-QP.** Our filter uses a fixed 0.1 m margin and ignores noise. Make it margin = 0.1 m + sensing/GPS error + relative speed x delay. At 3 m/s relative speed and our 0.1 s delay, delay alone adds 0.3 m, which could explain part of the 7/360 noisy crashes (to be tested). DGPPO itself is a costly change: it is on-policy PPO, while our best model uses SHAC. It is better used as a published comparison.

**This is the closest threat in this group.** It already has a shared decentralized policy with GRU, moving obstacles, a noise and packet-loss test, and each drone tied to an assigned payload vertex as a constraint [p.5]. So "fixed slot", "GRU memory" or "noise sweep" alone are not new.

It does **not** report recovery rate, recovery time or same-slot return after avoidance. It has a small dropout/LiDAR-noise sweep [p.6], but no delay or GPS-bias sweep. Our combination, with recovery measured, remains different.

<a id="p18"></a>

## [18] SCOPE: Safety-Constrained Online Preview Enforcement for Efficient Encirclement in Multi-UAV Pursuit–Evasion

[PDF](2026_IJCAI_SCOPE_Safe_MultiUAV_Encirclement.pdf)

- Authors / year / venue: Cheng Chen, Weiwei Yuan, Xiaozhen Lu, Yicong Li, Jiale Zhang; 2026; Proceedings of IJCAI-26
- Read: pages 1-9, complete (bibliography skimmed; Figs. 4-7 and Tables 1-2 checked in the PDF). Appendices A-C are not in our PDF, so they were not read.

### Problem and method
Four drones must surround a fleeing drone without hitting each other, obstacles or the boundary. SCOPE is off-policy actor-critic RL built on MADDPG, with three additions. First, a learned model predicts the next K observations, and these are given to the policy. Second, the actor has a gating layer and the critic has attention. Third, a CBF-based QP changes the joint action as little as possible before execution. If a one-step look-ahead finds no safe next action, a stricter margin delta is used. The CBF value is also added to the actor loss, so the policy learns to need fewer corrections. The state, reward and flight model are left to the supplement.

### Test setup and key results
- 4 pursuers, 400 steps, 200 test episodes, static and moving obstacles; simulation only [p.5].
- Static: 83.10% success, 218.77 steps, cost 12.667. Moving: 61.40%, 279.38 steps, cost 16.07 [p.6].
- Best rival with moving obstacles, MAP3O: 60.20% and 274.00 steps, but cost 67.93 [p.6].
- Without the safety layer, success falls to 1.88% [p.7].
- The abstract's 65.6% cost reduction is against MSMAR with moving obstacles (46.66 to 16.07).

### Limitations stated by the authors
No limitations section. Two weaknesses are admitted in the results.

Too large a margin stops the task:
> "overly strict tightening restricts the feasible action set and hinders coordinated pursuit" [p.7]

A better predictor does not mean better control:
> "minimizing the regression loss does not necessarily lead to optimal control performance" [p.7]

### Limitations we observed
- With moving obstacles, about 39% of episodes fail. The success gain over MAP3O (61.40 ± 5.61 against 60.20 ± 4.56) is within one standard deviation [p.6].
- Collision rate is never given. The cost mixes violations with filter use, so it is hard to interpret:
> "an additional cost for shield activation when a shielding or safety enforcement intervenes" [p.5]
- The preview model does not lower cost in the ablation table: removing it gives 19.908, against 21.523 for full SCOPE [p.7]. Fig. 5 shows the opposite order during training.
- Full SCOPE's cost is 16.07 in Table 1 but 21.523 in Table 2 for the same moving-obstacle setting [p.6-7].
- The QP solves all drones' actions together (Eq. 6 [p.4]), so execution is centralized. This is not discussed.
- When no safe action exists, the method makes the constraint **stricter** (Eq. 8). That shrinks the feasible set; no proof shows how feasibility returns.
- "Multiple random seeds" with no number [p.5]. One team size, no sensing noise or delay test, no hardware.

### Future work stated by the authors
> "Future work will focus on scaling SCOPE to larger swarms and more diverse team sizes, where coordination and safety constraints become increasingly complex." [p.7]
> "We also plan to incorporate richer physical constraints and more realistic onboard limitations, and to study adaptive safety margins that adjust online to the environment dynamics and risk level." [p.7]

### How it could be improved
(All ours, not the authors'.)
1. **Centralized QP:** give each drone its own QP and half of each pair's constraint. Test: same task, cost and success against the joint QP for 4, 8 and 16 drones. Risk: worse when a neighbour does not cooperate.
2. **Infeasible case:** use slack variables with a large penalty, relaxing the least urgent constraint first; tighten early, not after failure. Test: count infeasible steps and collisions. Risk: slack hides real violations, so log it.
3. **Adaptive margin:** delta = base + k x (closing speed x delay + sensing error). Test: against fixed delta = 0.03, 0.06 and 0.09. Risk: margin jitter causing jerky flight; smooth it.

### Use for SwarmFlow
**Safety mechanism that suits us: smallest-change correction, one-step feasibility check, and the CBF training loss.**
- Our filter discards the whole policy command and holds the hand-coded controller for 0.5 s. SCOPE's rule changes only the unsafe part, so motion towards the slot can continue.
- We need no learned predictor. We know our flight model, and the filter already rolls it out for 1 s. Use that rollout for the feasibility check.
- The loss log(1 + exp(-l)) fits SHAC well, because l can be differentiated through our flight model. We already penalize small gaps; this would also penalize **approaching too fast**. Test it as one extra term.
- Solve per drone, not jointly, to stay decentralized.

Threat: low. It surrounds an evader; there are no fixed slots. It does **not** report recovery rate, recovery time, same-slot return, or noise/delay/packet-loss sweeps. Its low rates must not be compared directly with ours; the task is harder and different.

<a id="p19"></a>

## [19] AttentionSwarm: Reinforcement Learning with Attention Control Barrier Function for Crazyflie Drones in Dynamic Environments

[PDF](2503.07376_AttentionSwarm.pdf)

- Authors / year / venue: Grik Tadevosyan, Valerii Serpiva, Aleksey Fedoseev, Roohan Ahmed Khan, Demetros Aschu, Faryal Batool, Nickolay Efanov, Artem Mikhaylov, Dzmitry Tsetserukou; arXiv v2, 22 Oct 2025; preprint
- Read: pages 1-6, complete (bibliography skimmed; Algorithm 1, Figs. 3-5 and tables checked in the PDF)

### Problem and method
A small Crazyflie swarm flies through gates while avoiding obstacles. The algorithm is centralized MAPPO. A small attention network looks at obstacle features and outputs a weight. This weight replaces the usual Lagrange multiplier: it decides how strongly safety cost is punished during training. Observations are drone position relative to the gate, orientation, velocity, angular velocity and obstacle positions. The action is a 3D velocity command, as in our project. The reward is 1/(distance to gate), or -100 for a collision. Training uses gym-pybullet-drones on an RTX 4090; the figure shows about 17,000 epochs [p.3-5].

### Test setup and key results
- 4 drones and 8 static obstacles in simulation; "20 simulation trials under two distinct scenarios" [p.4].
- Case 1 (cross an obstacle field): 100% success, 0.3 m minimum obstacle clearance. Case 2 (race track, 4 gates): 95%, about 20 s, about 1.5 m/s [p.4].
- Baselines in cases 1/2: MAPPO 50/40%, A2C 40/30%, MPC 60/50% [p.5].
- Hardware: 2 drones, 2 gates, 3 obstacles, Vicon tracking; described as successful with no trial count [p.4].

### Limitations stated by the authors
None stated. The final section is called "Conclusion and Future Work" but contains neither limitations nor future work.

### Limitations we observed
- **It is not a run-time safety filter.** The abstract says CBFs "formally guarantee safety" [p.1], but the method section says:
> "These weights are applied to the cost advantage functions, effectively enforcing the safety constraints as a soft constraint." [p.4]
- No barrier function h, no CBF inequality and no QP is written. The training target for the CBF network is called "the desired optimal CBF parameter" [p.3], but its source is not explained.
- The title says dynamic environments, but the main trials use static obstacles:
> "Each trial involved a swarm of four drones operating in a shared 3D environment containing eight static obstacles." [p.4]
- Obstacle counts disagree: eight in the text [p.4]; one and three in the discussion of Table I, which also calls the simulation dynamic [p.5].
- The memory claim is unsupported. The paper says attention recalls past obstacle information [p.2], but Algorithm 1 attends over current obstacles, not over time. Obstacle velocity is not in the observation [p.3].
- Policy and value are centralized [p.3]; no scaling test.
- 20 trials, no seeds or error bars. Baseline tuning is not described.
- Text says training starts to converge after about 3,000 epochs [p.5]; Fig. 5 shows reward near zero there, rising until about 16,000.
- No comparison with fixed-weight MAPPO-Lagrangian, so the value of attention is not isolated.

### Future work stated by the authors
None stated.

### How it could be improved
(All ours, not the authors'.)
1. **No hard safety:** keep the attention network, but let it set the CBF gain alpha inside a real per-drone QP, clipped to a range tested as safe. Test: fixed alpha against learned alpha, same seeds. Risk: the network learns the largest alpha to gain speed.
2. **Unproven attention:** compare fixed penalty, Lagrangian multiplier and attention weight, 5 seeds each, 100 episodes per seed. Risk: no difference, which is still useful.
3. **No motion information:** add relative obstacle velocity or a short history. Test: crossing objects at 0.5-3 m/s. Risk: velocity noise needs filtering.

### Use for SwarmFlow
**Safety mechanism that suits us: very little.** It is a training penalty with a learned weight, so it cannot replace our filter. One idea is worth taking: weights that differ by obstacle, used to choose the CBF gain (idea 1). First try a fixed gain; learn it only if a fixed gain clearly fails. Our velocity command matches their action type, but their training is centralized-policy PPO and ours is a shared decentralized policy.

Cite it as related work, with care. Comparison is weak: 4 drones, static obstacles, 20 trials. It does not threaten our novelty. It does **not** report recovery rate, recovery time, same-slot return, or noise/delay/packet-loss sweeps.

<a id="p20"></a>

## [20] SafeSwarm: Decentralized Safe RL for the Swarm of Drones Landing in Dense Crowds

[PDF](2501.07566_SafeSwarm.pdf)

- Authors / year / venue: Grik Tadevosyan, Maksim Osipenko, Demetros Aschu, Aleksey Fedoseev, Valerii Serpiva, Oleg Sautenkov, Sausar Karaf, Dzmitry Tsetserukou (Skoltech); arXiv v1, 13 Jan 2025; preprint as printed. (AttentionSwarm cites it as ACM/IEEE HRI 2025, pp. 1665-1669.)
- Read: pages 1-5, complete (bibliography skimmed; figures and tables checked in the PDF)

### Problem and method
Drones must land on static or moving pads among obstacles that stand for a crowd. The method is MAPPO with an MLP policy, plus a "Control Barrier Net" for safety. The reward has four parts: closeness to the pad, a collision penalty, a penalty for being below the pad, and a penalty for speed near obstacles or the pad. The simulator is gym-pybullet-drones; training ran about 6 million steps on an RTX 4090 [p.3]. The exact observation, action, number of drones and design of the barrier network are not reported.

### Test setup and key results
- Simulation: 30 landings in total, 3 obstacles [p.3].
- Static pad: 95% success, 2.25 cm, 17 s, against MARLander 91.67%, 2.26 cm, 12 s [p.3].
- Moving pad: 80%, 3.04 cm, 21 s, against MARLander 75%, 3.93 cm, 17 s [p.4].
- Hardware: Crazyflie 2.1 with Vicon, 3 obstacles, five flights: 80%, 2.25 cm, 17 s [p.4].

### Limitations stated by the authors
There is no limitations section; these are scope limits and one cost they state.

The "crowd" does not move:
> "even if we approximate the dynamics of the crowd as negligible and consider all obstacles as static" [p.2]
> "to achieve a collision-free landing in environments with static obstacles" [p.4]

It is slower than the baseline:
> "however, the performance time was higher by 23%" [p.4]

### Limitations we observed
- **The safety part is not explained.** No barrier equation, network, loss or run-time correction appears. The text says PPO and TD3 were tested with and without it [p.2-3], but those results are not shown.
- The hardware test appears to use one drone, not a swarm:
> "The drone was initially located a 3 meter distance from the target with three obstacles on its path." [p.4]
- Five flights at 80% means one failed. The abstract still says "collisionfree landings" [p.1]; the cause of the failure is not given.
- The 23% slowdown is only for the moving pad (21 against 17 s). For the static pad it is 42% (17 against 12 s).
- 95% against 91.67% on so few runs is too small a difference to prove anything; no seeds or error bars.
- The 0.01 cm precision gain on the static pad has no practical meaning.
- The training reward still oscillates near -2000 at the end (Fig. 2 [p.3]).
- Collision rate, minimum clearance and team size are not reported, although safety is the main claim.

### Future work stated by the authors
> "our future work will include the incorporation of moving obstacles, the handling of complex obstacle patterns, and the addition of attention models to avoid collisions by incorporating attention mechanisms into the framework" [p.4]

(AttentionSwarm, from the same group, adds attention but its main trials still use static obstacles.)

### How it could be improved
(All ours, not the authors'.)
1. **Unproven safety layer:** four-way test: MAPPO, MAPPO + speed penalty, MAPPO + CBF-QP, and all together; report collisions and minimum clearance over 5 seeds x 100 landings. Risk: the speed penalty may explain most of the gain.
2. **Slow landing:** the penalty depends on total speed, even when moving away from an obstacle. Penalize only closing speed above what can be braked in the free distance. Test: landing time at equal clearance. Risk: less margin under wind.
3. **Static crowd:** use obstacle velocity in the braking rule and test people-like objects at 0.5-1.5 m/s. Risk: sudden direction changes break the constant-velocity assumption.

### Use for SwarmFlow
**Safety mechanism that suits us: not the barrier net, because it is not described well enough to copy.** The useful idea is the speed penalty near obstacles (Eqs. 3-6 [p.3]), changed to **closing** speed. As a small SHAC training term it could reduce how often our filter is needed. It is training help only; it cannot replace a run-time filter. For that, use the per-drone CBF-QP described in our GCBF+ notes.

Must cite only as background. The evidence is weak and the task (landing) is different. It does not threaten our novelty. It does **not** report recovery rate, recovery time, same-slot return, or noise/delay/packet-loss sweeps.

---

# D. Physics and simulation-to-reality

<a id="p21"></a>

## [21] Simulator-to-Simulator Gap of Learned Quadrotor Swarms

[PDF](2612.34739_Sim_to_Sim_Gap_Learned_Quadrotor_Swarms.pdf)

- Joyjeet Singh (independent researcher), 21 Dec 2026, preprint (arXiv:2612.34739v1)
- Read: pages 1-12, complete (bibliography skimmed). Tables 1-9 and Eq. 1 were checked against the PDF pages.

### Problem and method
The paper asks if the loss when a swarm policy moves to another simulator grows with the number of drones. A shared PPO policy is trained in a NumPy point-mass simulator and tested in gym-pybullet-drones. The task is an antipodal swap on a circle. Each drone sees its goal offset (capped at 2 m), its velocity, its last command, and the relative position and velocity of its 2 nearest neighbours (deep-sets encoder). The action is a velocity command of at most 1 m/s per axis. The reward pays progress and penalises contact, closeness under 0.3 m, command size and command change. The network has 17,859 parameters. One run takes about 10 minutes on one CPU core.

### Protocol, for repeating it
- **Task [p.2]:** circle radius 0.75 m, mean height 1 m; random offsets of ±0.15 m in height, ±0.05 m in radius, small angle. Episode 8 s. Success: ends within 0.2 m of goal and no crash. Collision: centres within 0.15 m. Crash: below 0.1 m height or tilt over 1.2 rad. N = 2, 4, 6, 8, 12, 16.
- **Training simulator [p.2]:** horizontal delayed second-order response (7.0 rad/s, damping 0.5, gain 0.975, two-step delay); 0.08 s first-order lag in height. Fitted to one drone flown in the test simulator; velocity error 0.14 m/s horizontal, 0.07 m/s vertical (RMS). No contact, no downwash.
- **PPO [p.3]:** 256 learning drones per update, 300 updates, 14.7 million drone-steps, learning rate 3e-4, γ 0.99, λ 0.95, clip 0.2, 4 epochs, minibatch 4096.
- **Test simulator [p.2]:** commit `a997b05`, Crazyflie 2.x, 27 g, thrust-to-weight 2.25, ground effect and drag on. Physics 240 Hz, library PID position controller 48 Hz, policy 24 Hz. The policy's velocity command goes to the PID. Versions: PyTorch 2.2.2, pybullet 3.2.7 [p.12].
- **Downwash [p.2]:** F = s·C1·(rp / (4·max(Δz, z0)))² · exp(−½·(Δr / (C2·max(Δz, z0) + C3))²), with C1 = 2267.18, C2 = 0.16, C3 = −0.11, rp = 2.31 cm, applied if the other drone is higher and within 10 m horizontally.
- **Versions [p.2-3]:** none; library (s = 1, z0 = 0); capped (at most 1 drone weight per drone above); measured (s = 0.105, z0 = 10 cm); fitted (measured, capped at 0.35 weight); spreading wake (0.35 weight up to 13 cm, 0.088 N at 30 cm, zero from 62 cm, straight lines between; Gaussian width 4 cm + 0.1·Δz).
- **Motor rule [p.5]:** the library clips each motor alone. "Attitude first" lowers all four motors equally, as the Crazyflie firmware now does.
- **Density rule [p.5]:** (a) fixed start spacing: radius = 0.75·N/8 m; (b) constant crowding: blocks of 4 drones, each a diagonal swap on a 0.6 m square, blocks 1.2 m apart. Also count close encounters (within 0.3 m) per drone.
- **Scoring [p.3]:** 5 seeds × 20 identical layouts in both simulators; gap = test minus training success; 95% bootstrap over seeds, then layouts.
- **Not given in the text:** reward weights, critic details, exact randomisation ranges, how the velocity command enters the PID, and the formation and obstacle setups. Code is promised, no link printed.

### Test setup and key results
| gap in points [p.4, 7] | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| no downwash | 0.0 | 0.0 | 0.0 | −0.1 | −4.2 | −2.8 |
| measured | 0.0 | 0.0 | 0.0 | −0.1 | −2.3 | −1.2 |
| capped | 0.0 | 0.0 | −0.7 | −0.9 | −4.7 | −9.9 |
| library | −1.0 | −3.5 | −17.5 | −35.6 | −41.8 | −41.2 |
| thrust 1.4, no downwash | 0.0 | 0.0 | 0.0 | −2.3 | −13.9 | −12.0 |
| same, attitude first | 0.0 | 0.0 | 0.0 | −1.4 | −3.8 | −3.4 |

- Library slope is −5.89 points per drone from 2 to 8 drones; with z0 = 10 cm at full strength it is only −0.59 [p.5].
- Blocks, 4 to 32 drones: no downwash −0.1 to −0.4; library −17.2 to −24.7 [p.5].
- At 16 drones under the library formula, 317 of 547 crashes follow a push from a near-level neighbour [p.7-8].
- Formation, 8 drones: 99.8% (measured), 97.3% (library). Three pillars, 8 drones: 100.0% and 88.7% [p.12].
- The stock controller fails on command jumps above about 1.2 m/s. A 2 m/s task lost 82.5 points even with 2 drones [p.6].

### Limitations stated by the authors
No hardware, and the wake models are rescaled guesses:
> "No drone was flown. The test simulator stands in for the real world, and our downwash versions are rescalings of the library’s formula to two published measurements [9, 15]" [p.9]
> "their shape away from those points, and their behaviour when drones cross at speed, are the library’s and are untested" [p.9]

Pairwise pushes are simply added:
> "summing pairwise pushes can misjudge the total in a dense group. Real downwash also varies with airspeed and thrust." [p.9]

Communication and battery effects are missing:
> "that grows with size through effects neither simulator has, such as radio delays, motion-capture dropouts or battery sag." [p.9]

Velocity commands let a pushed drone sink:
> "with velocity commands a steady push makes a drone drift" [p.9]

A point mass cannot show loss of attitude control:
> "A harder task needs a training simulator that models the controller’s limits, or a smoother command rule." [p.7]

The crowding measure is rough:
> "so encounters within 0.3 m are only a rough measure of the crowding that matters" [p.6]

### Limitations we observed
- Easy, slow task: 100% training success at every size [p.6], at most 1 m/s per axis. The harder version failed and was dropped [p.6-7].
- "32 drones" is only the blocks layout. Blocks are 1.2 m apart and each drone sees 2 neighbours, so this is close to eight separate 4-drone tests [p.5]. A flat gap there is almost expected.
- Formation, pillars and chase use 3 seeds and have no setup details [p.8, 12]. No moving obstacles.
- No method comparison (no planner, no other RL method). It is a measurement study.
- "None of them helps under the shipped formula" is argued at 16 drones [p.6]; at 8 drones randomisation raises success from 64.4% to 74.5% [p.7].
- Clean neighbour states: only 1 cm noise, and only in randomised training [p.2].

### Future work stated by the authors
These are fragments of one paragraph:
> "Next steps. The direct test is a real one: the same" [p.9]
> "policy flown at 2, 4, 8 and 12 real drones with crowding" [p.9]
> "things first, the push on a drone hovering 5 to 20 cm under" [p.9]

In plain words: fly the same policy on 2, 4, 8 and 12 real drones with crowding held fixed, after measuring close-range downwash and spare thrust.

### How it could be improved
Our ideas, not the authors'.
1. **Reference-model command (controller limits).** Do not send the raw command to the PID. Send the velocity of our acceleration-limited point mass, plus its acceleration as feed-forward. Test: replay on a lone drone at 1, 2 and 3 m/s, then the swarm. Risk: extra lag in sudden-obstacle cases.
2. **Height hold (sinking).** Integrate the commanded vertical speed into a height target for the PID. Test: the 30 cm hover-under check (measured version sinks from 1.0 to 0.75 m [p.11]). Risk: integral wind-up.
3. **Delay × size test (missing radio effects).** Sweep our latency and packet loss at 4, 8, 16 drones with fixed spacing. Risk: 18 scenarios × sizes × seeds is slow; use a subset.

### Use for SwarmFlow
- **Copy:** the identical-layout gap, downwash versions, lone-drone replay of each crash, bootstrap over seeds, close encounters per drone. Our 1.25 m fixed spacing already follows rule (a).
- **Must change:** our commands reach 3 m/s with a 5 m/s² limit, far over the 1.2 m/s jump limit. Without idea 1 or a stronger drone model we would measure PID failure, not policy quality. Our policy runs at 20 Hz, so use a 40 or 60 Hz PID, not 48.
- **Trap (our calculation from Eq. 1):** at 0.36 m sideways (our contact distance) and 1 cm height difference, the library formula pushes with about 11 Crazyflie weights; the measured version gives about 0.002. Our formation is level, so report "measured" as the main result and "library" as a worst case.
- **Novelty:** it weakens any claim that moving a point-mass swarm policy to full physics is new, even for formation and pillars. It does **not** report recovery rate, recovery time or same-slot return, moving obstacles, a failed drone, or latency and packet-loss sweeps. Those remain ours. Must cite.

<a id="p22"></a>

## [22] What Matters in Learning A Zero-Shot Sim-to-Real RL Policy for Quadrotor Control? A Comprehensive Study

[PDF](2412.11764_What_Matters_ZeroShot_Sim2Real.pdf)

- Jiayu Chen, Chao Yu, Yuqing Xie, Feng Gao, Yinuo Chen, Shu'ang Yu, Wenhao Tang, Shilong Ji, Mo Mu, Yi Wu, Huazhong Yang, Yu Wang; IEEE Robotics and Automation Letters, preprint version, accepted May 2025 (arXiv:2412.11764v4)
- Read: pages 1-8, complete (bibliography skimmed). Tables II and III checked on the PDF page.

### Problem and method
One quadrotor must track a given path, trained only in simulation and flown without fine-tuning. The method, SimpleFlight, is PPO plus five choices: velocity and rotation matrix in the actor input, a time value in the critic input, a penalty on action change, system identification with selective randomisation, and large batches. The actor sees the next 10 path points (0.05 s apart), velocity and rotation matrix. The action is collective thrust and body rates (CTBR). The reward is a task term plus λ = 0.4 times a smoothness term. Both networks are 3-layer MLPs of width 256 [p.4]. Training uses OmniDrones at 100 Hz for 15,000 epochs, with one policy for all paths [p.5].

### Test setup and key results
- Hardware: Crazyflie 2.1 and a custom drone "Air" (250 mm arm). OptiTrack at 100 Hz, policy run off-board for the Crazyflie [p.5, 7]. Baselines: DATT, Fly, PAMPC.
- Metric: mean x-y distance error (MED). Figure-eight: 3 trials of 10 laps; pentagram: 3 runs; polynomial and zigzag: 10 trials [p.5].
- Crazyflie at 100 Hz: 0.016 / 0.028 / 0.051 m on slow / normal / fast figure-eight, 0.052 m on zigzag. DATT: 0.050 m on slow, failed on normal and fast [p.7].
- Action-change penalty: 0.051 m on the fast figure-eight, against 0.110 m for an action-size penalty. The low-pass filter failed at all three speeds [p.6]. Real error stops improving at about 8,192 parallel environments [p.6].
- Calibrated model 0.028 m; adding ±30% mass randomisation 0.066 m. A 30% error in thrust coefficient gives 0.107 m; randomisation repairs it to 0.035 m [p.7].

### Limitations stated by the authors
There is no limitations section. Two admissions appear in the text.

The baseline comparison is not like for like:
> "We remark that the comparison in Tab. III may not be entirely fair, as the policies are trained using different simulators, modeling approaches, and inputs/outputs." [p.7]

Visual randomisation and domain adaptation are outside the study:
> "leaving visual randomization and domain adaptation for future exploration" [p.2]

### Limitations we observed
- One drone, no obstacles, no neighbours, no wind test. The advice is not tested for swarms.
- Motion capture gives clean position, velocity and orientation [p.5]. No sensor noise or delay sweep.
- One policy, picked at random from three training seeds, was flown [p.5], so real-world spread between seeds is unknown.
- The randomisation study uses a single path at one speed and changes one parameter at a time [p.6]. "Randomisation is harmful" is therefore a narrow result.
- MED ignores height error [p.5].
- "Outperforming finely-tuned PAMPC" is only partly true: PAMPC is better on slow figure-eight (0.011 against 0.014 m) and slow pentagram (0.017 against 0.019 m), and equal on polynomial [p.7].
- The Table III note says 4 of 10 DATT zigzag attempts failed, yet the score uses "the 4 successful trials" [p.7]. The numbers do not agree.
- The authors only guess why large batches help ("possibly arises") [p.4].

### Future work stated by the authors
No future-work section. The only statement is:
> "leaving visual randomization and domain adaptation for future exploration" [p.2]

### How it could be improved
Our ideas, not the authors'.
1. **Joint sensitivity study (one-at-a-time limitation).** Sample mass, thrust, lag and delay errors together, and rank them by their effect on tracking error in full physics. Then randomise only the top two. Test: the same policy under narrow, wide and selected randomisation, 5 seeds each. Risk: the ranking may change with the task.
2. **Extend the factor study to swarms (single-drone limitation).** Repeat three factors (action-change penalty, calibrated response, batch size) on 8-drone formation with obstacles, scoring crashes and same-slot return. Risk: more smoothness may slow the reaction to sudden obstacles, so report both.
3. **State-dependent smoothness.** Lower λ when time-to-collision is short and raise it during the return to the slot. Test against fixed λ. Risk: a jump in λ can cause a jerk; change it smoothly.

### Use for SwarmFlow
- **Copy:** first fit our point-mass response to one drone in full physics, then randomise narrowly. Check that our reward penalises action change. This also reduces the command jumps that make a PID-controlled drone tip over.
- **Warning:** do not bolt a low-pass filter on after training; here it failed at every speed [p.6]. Any filter should be inside the training model.
- **Careful:** adding the last action to the actor input gave "a slight performance drop" here [p.5].
- **Novelty:** no threat. Single-drone tracking only. It does **not** report recovery rate or time after avoidance, same-slot return, or noise, delay and packet-loss sweeps. Cite as support for calibration before randomisation.

<a id="p23"></a>

## [23] DiffAero: A GPU-Accelerated Differentiable Simulation Framework for Efficient Quadrotor Policy Learning

[PDF](2509.10247_DiffAero.pdf)

- Xinhong Zhang, Runqing Wang, Yunfan Ren, Jian Sun, Hao Fang, Jie Chen, Gang Wang; 12 Sep 2025; preprint (arXiv:2509.10247v1, calls itself a "letter")
- Read: pages 1-8, complete (bibliography skimmed). Table I and Figs. 6-10 checked on the PDF pages. Values marked "about" are our readings from plots.

### Problem and method
DiffAero is a PyTorch simulator in which physics and depth/LiDAR rendering run on the GPU and gradients pass through the flight model. It offers full quadrotor, simplified quadrotor, and continuous and discrete point-mass dynamics [p.3-4]. Tasks are position control, obstacle avoidance and racing. Algorithms include PPO, MAPPO, BPTT, SHAC, multi-agent SHAC and DreamerV3 [p.5]. The authors also propose SHA2C, a SHAC variant. Its actor is trained by gradients through a dense differentiable reward. Its critic sees the full state and learns a sparse success/failure reward, which is added as the terminal value [p.5]. The point-mass action is a desired acceleration, turned into attitude and thrust for PX4 [p.7].

### Test setup and key results
- Speed: 3.4 million physics steps/s and 96,000 depth images/s, which is 1.8× and 9.6× Aerial Gym [p.1-2], on an RTX 4090 [p.6].
- Obstacle avoidance success (Fig. 7, about): SHA2C 0.92, PPO 0.85, BPTT 0.68, SHAC 0.65 [p.6].
- Same task by flight model (Fig. 8, about): point mass 0.95, full quadrotor 0.48 after 300 million steps [p.7].
- Racing: PPO works, all gradient methods fail [p.6-7].
- Real flight: one drone, OptiTrack state, RealSense depth reduced to 16 × 9 pixels, training in 1,024 parallel environments. Peak speed is 4 m/s in Gazebo [p.7]. Number of real flights and success rate: not reported.

### Limitations stated by the authors
There is no limitations section. These are admitted in the text.

Gradient training failed for racing:
> "Since we’ve failed to design an effective differentiable reward signal to guide the agent smoothly through the gates, all differentiable learning algorithms exhibited poor performance in this task." [p.7]

Full dynamics are slower and harder to train:
> "full quadrotor dynamics provides higher fidelity by retaining detailed attitude information but incurs substantial training overhead and higher difficulty, leading to slower convergence" [p.7]

The point-mass yaw rule always faces the direction of motion:
> "this approach might be less effective in highly cluttered or indoor environments, where rotational maneuvers in place are crucial for gathering detailed environmental information" [p.4]

### Limitations we observed
- Multi-agent support is advertised, but all benchmarks use "single-agent versions of flight tasks" [p.6]. No formation, team size or inter-drone collision result is given.
- No downwash or other force between drones appears in Eqs. 1-4 [p.3-4].
- "Slower convergence" is too mild: obstacle avoidance with full dynamics stays about half as successful at the end of the plot [p.7].
- "All algorithms successfully converged to a 100% success rate" in position control [p.6] does not match Fig. 7: DreamerV3 stays near 0.6 and PPO ends slightly below 1.
- "Orders-of-magnitude" speed-up is claimed [p.1], but the gain over the best rival is 1.8× and 9.6×.
- Transfer evidence is one velocity plot and example paths; no trial count, crash count or baseline [p.7-8]. The Gazebo course shows about nine obstacles in 40 m, all apparently static.
- Seed count is not stated, although the plots show bands.
- The model count is inconsistent: "four" [p.2] and "three quadrotor dynamics" [p.3].

### Future work stated by the authors
> "Looking forward, we expect DiffAero to serve as an enabling tool for addressing fundamental research questions, such as how the choice of dynamics models affects the" [p.7]
> "learning process, the role of non-differentiable reward signals in hybrid learning algorithms, sim-to-real transfer, and multiagent coordination." [p.8]

### How it could be improved
Our ideas, not the authors'.
1. **Sparse recovery critic (role of non-differentiable rewards).** Keep our differentiable tracking and clearance loss for the actor. Train the critic on a yes/no event: "back in the same slot within T seconds, no collision". Test: SHAC against this version, equal steps, 5 seeds; score recovery time and crashes. Risk: the critic gets few positive events early, so start from our current policy.
2. **Full physics forward, simple gradient backward (hard full-dynamics training).** Roll out with attitude and motor lag, but pass gradients through the fitted point mass. Test: success against pure point-mass and pure full-dynamics training. Risk: wrong gradients when the drone is strongly tilted. Similar mixed-gradient ideas may exist; check before claiming novelty.
3. **Pairwise force layer (no drone interaction).** Add a bounded, smooth downwash term to the batched model and run formation at 4, 8, 16 drones. Risk: steep wake edges give large gradients; use a softened, capped form.

### Use for SwarmFlow
- **Supports our design:** gradient training on a point mass, then transfer. It is a public tool close to our simulator, so we cannot claim a differentiable multi-drone point-mass simulator, or multi-agent SHAC, as new.
- **Warning:** plain SHAC was below PPO on obstacle avoidance here, and the authors blame local optima. We should test the sparse critic and report PPO against SHAC fairly.
- It does **not** report recovery rate or time, same-slot return, moving obstacles, or noise, delay and packet-loss sweeps. It randomises drag and control lag in training [p.7] but gives no sweep.

<a id="p24"></a>

## [24] Learning Agile Quadrotor Flight in the Real World

[PDF](2602.10111_Learning_Agile_Flight_Real_World.pdf)

- Yunfan Ren, Zhiyuan Zhu, Jiaxu Xing, Davide Scaramuzza (University of Zurich); accepted at Robotics: Science and Systems 2026 (arXiv:2602.10111v2)
- Read: pages 1-10, complete (bibliography skimmed). Figs. 6-8 checked on the PDF page. Values marked "about" are our readings from plots.

### Problem and method
One quadrotor improves its own policy while flying, starting slow and becoming fast. Three parts work in a loop. First, a small network learns the error (acceleration and body rate) of a simple flight model from recent flight data. Second, the policy is updated by short-horizon backpropagation through this corrected model, starting from real measured states (RASH-BPTT). Third, Adaptive Temporal Scaling (ATS) speeds up the path when the predicted tracking error is under a limit and slows it down when it is over. The policy is an MLP (2 × 256) that sees state, reference and past actions, and outputs thrust and body rates (CTBR) at 50 Hz [p.4, 6]. Each update takes about 9 s on an RTX 4090 workstation on the ground [p.6].

### Test setup and key results
- Hardware: one 192 g Agilicious-based drone, motion capture at 100 Hz [p.6].
- Peak speed rises from 2.0 to 7.3 m/s (shuttle) and 2.2 to 7.2 m/s (figure-eight) in about 100 s of flight [p.6].
- Lap time 2.60 s on figure-eight against a CTBR bound of 2.24 s; 2.30 s against 1.49 s on the shuttle [p.7].
- Adapts to a 60 g payload, clipped propellers, and both [p.7]. Inspection with a fan: 12 s to 7 s [p.7].
- Simulation, 5 m/s wind: error falls from 0.23 to 0.06 m after one update; speed reaches 6.8 m/s against 4.7 m/s for the baseline [p.8].

### Limitations stated by the authors
The command interface, not the motors, sets the limit:
> "the saturation observed in our experiments is imposed by the CTBR command interface, not by the rotors themselves" [p.9]

Only path timing is adapted, and obstacles are not handled:
> "ATS currently optimizes only the temporal scaling of fixed path geometries; extending it to joint spatial– temporal optimization [37], in the spirit of MPCC [38], would enable more flexible adaptation and direct incorporation of obstacle-avoidance constraints." [p.9]

The error model does not know rarely visited states:
> "the residual model is learned passively during stable task execution, leaving boundary regions of the state–action space under-modeled" [p.9]

Good state estimation is assumed:
> "this work assumes accurate, low-latency state estimation, whereas aggressive flight can induce perception noise and latency" [p.9]

### Limitations we observed
- One drone, fixed paths, motion capture and a ground RTX 4090 [p.6].
- Speed is bought with error. The error grows from about 0.15 m to about 0.38 m on the intact drone (Fig. 6), just over the 0.35 m limit [p.7]. That is much looser than a formation needs.
- The claim that error "dropped precipitously" after one update [p.7] fits only the combined-damage case in Fig. 6. With added weight it stays about 0.31 m; with the broken propeller it rises at first.
- "The baseline fails to accelerate meaningfully" [p.8], yet Fig. 9 shows it going from 2.6 to 4.7 m/s.
- Component ablations are simulation only, and every baseline was given the authors' own ATS [p.7-8]. No independent method is compared in real flight.
- Number of repeats, seeds and crashes during learning: not reported.

### Future work stated by the authors
> "Operating at the individual-rotor-thrust level could expose this headroom, at the cost of a more challenging sim-to-real transfer and safety problem." [p.9]
> "safe active exploration could enable the controller to probe highuncertainty regions while preserving stability" [p.9]
> "integrating perception-aware constraints into the ATS barrier would keep optimized trajectories within the sensing limits of the platform" [p.9]

### How it could be improved
Our ideas, not the authors'.
1. **Residual model from full physics, with neighbours (passive, single-drone residual).** Fly our policy in gym-pybullet-drones, log velocity errors, and fit a small network on own state, command and neighbour offsets. Then fine-tune by SHAC through point mass plus residual. Test: transfer gap before and after, on layouts not used for fitting. Risk: the policy exploits errors in the residual; keep it small and start rollouts from logged states, as here.
2. **ATS for the return phase (timing only, no obstacles).** Scale the return-to-slot speed online: faster when tracking error and neighbour clearance are safe, slower otherwise. Test: recovery time and slot error against fixed speed. Risk: drones returning at different speeds may cross; include neighbour clearance in the barrier.
3. **Noise-aware residual learning (perfect-state assumption).** Fit over several steps with a delayed, noisy state instead of one-step error. Test with our GPS noise, bias and latency levels. Risk: bias may be learned as a false force.

### Use for SwarmFlow
- **Copy:** acceleration residual plus short-horizon gradients is a direct bridge from our SHAC training to full physics. It can be done offline on one PC; the online flight part is outside our reach.
- **Novelty:** no direct threat, as there is no swarm, obstacle or formation. But "SHAC with a learned residual" is not new by itself; this paper and its reference [17] must be cited.
- It does **not** report recovery rate or time after an avoidance manoeuvre, same-slot return, or noise, delay and packet-loss sweeps.

<a id="p25"></a>

## [25] MuJoCo-Drones-Gym: A GPU-Accelerated Multi-Drone Simulator for Control and Reinforcement Learning

[PDF](2606.08039_MuJoCo_Drones_Gym.pdf)

- Manan Tayal (TAU-Intelligence), 6 Jun 2026, preprint (arXiv:2606.08039v1)
- Read: pages 1-18, complete (bibliography skimmed). Tables 1, 2, 4, 6 and Fig. 7 checked on the PDF pages.

### Problem and method
This is a software paper, not a learning method. It moves the design of gym-pybullet-drones to the MuJoCo physics engine. It supports many Crazyflie 2.x drones (27 g, thrust-to-weight 2.25) and a 250 g racing drone [p.7]. Users can switch ground effect, drag and downwash on or off. Actions can be motor speeds, one common thrust, velocity, waypoint or attitude; the last three go through a PID controller [p.8]. There are seven tasks, including hover, waypoints, formation and racing, plus a PettingZoo multi-agent wrapper. Wrappers add wind, obstacles, curriculum and domain randomisation. A second back end (MJX) runs thousands of environments on a GPU [p.10].

### Test setup and key results
- Default rates: physics 240 Hz, control 48 Hz [p.14].
- Downwash uses the same formula and constants as gym-pybullet-drones: (2267.18, 0.16, −0.11) [p.5].
- Wind demo (0.9 m/s steady plus turbulence): the PID drone drifts at about 0.1 m/s [p.8].
- SE(3) controller on a 0.3 m circle with an 8 s period: mean error 0.7 cm, peak 3.5 cm [p.14].
- A picture of 12 drones swapping places on a circle [p.14], with no success or collision numbers.
- Suggested randomisation: mass ×0.8-1.2, thrust ×0.85-1.15, motor lag 5-50 ms, action delay 0-50 ms, position noise 1 cm [p.10].
- Learning curves, seeds, simulation speed, baselines and hardware: not reported.

### Limitations stated by the authors
There is no limitations section. The GPU back end is admitted to be incomplete.

It has no aerodynamics and few tasks:
> "The MJX back end currently supports the hover, stabilize, and track tasks with the 12-dim per-drone observation and the normalized 4-D RPM action" [p.11]
> "aerodynamic effects are intentionally omitted in this back end to preserve XLA compilability and constant-shape requirements" [p.11]

The default PID cannot follow curved paths well:
> "The default PIDControl cannot match this on the same loop because a pure position PID cannot supply the v2/R centripetal acceleration without acceleration feed-forward." [p.14]

### Limitations we observed
- The title says "GPU-Accelerated Multi-Drone", but multi-drone observations on the GPU are listed as future work [p.16]. For swarms with downwash, only the CPU version applies.
- PyBullet is called "both slower and less accurate than MuJoCo" [p.2], but no speed or accuracy test is shown.
- No trained policy is evaluated. The paper gives commands to start PPO, not results [p.15].
- The downwash is the formula that arXiv:2612.34739 found far too strong at small height gaps. No cap or minimum height gap is mentioned [p.5].
- Randomisation ranges "we have found to work well in practice" [p.9] have no supporting experiment, and real-drone transfer is future work [p.16].
- The "aggressive" circle is flown at only about 0.24 m/s (our calculation) [p.14].
- Table 2 gives the thrust constant 3.16e-10 per (rad/s)² [p.7]. With that unit the hover speed would be about 14,500 rad/s, which is impossible; it fits RPM. Likely a unit error.
- The formation task has joint observations (18N) and joint actions (4N) [p.11], so it is centralised. The multi-agent wrapper gives each drone 13 values: own state and target height [p.11-12]. No neighbour data are listed, although the abstract promises adjacency information.

### Future work stated by the authors
> "extending it with XLA-compilable versions of the ground-effect, drag, and downwash models, as well as with multidrone and vision-based observations, would close the feature gap with the CPU BaseAviary" [p.16]
> "form a natural starting point for sim-to-real transfer experiments on real Crazyflie 2.x hardware, ideally accompanied by a flight-log dataset to identify residual model error" [p.16]
> "Finally, we plan to release a set of reference policies and pretrained checkpoints, together with reproducible Colab notebooks" [p.16]

### How it could be improved
Our ideas, not the authors'.
1. **Corrected downwash option (over-strong formula).** Add a 10 cm minimum height gap, the 0.105 scale and a 0.35-weight cap from arXiv:2612.34739. Test: hover one drone 30 cm under another and compare with the published 9 g. Risk: these values are for Crazyflies only.
2. **Fixed-size pairwise downwash for MJX (missing GPU aerodynamics).** Compute all N × N pairs every step and hide inactive pairs with a mask. Test: match CPU forces on random states, then measure steps/s at 1, 8, 32 drones. Risk: contacts may be the real bottleneck.
3. **Cross-engine check (no validation).** Fly one fixed policy on identical layouts in PyBullet and MuJoCo and report the gap. Risk: PID gains differ, so match the lone-drone response first.

### Use for SwarmFlow
- **Role:** a possible second test simulator, useful for wind and obstacles. gym-pybullet-drones should stay first, because 2612.34739 gives reference numbers there.
- **Practical limits:** `DSLPIDControl` limits the position setpoint rate to 2.0 m/s [p.14], below our 3 m/s. The velocity action is in the body frame [p.8], while ours is in the world frame. Our 20 Hz policy needs a control rate that is a multiple of 20 and divides 240, such as 60 Hz.
- **Novelty:** no threat. It does **not** report recovery rate or time, same-slot return, or noise, delay and packet-loss sweeps; it only offers wrappers for noise and delay.

<a id="p26"></a>

## [26] Influence of Static and Dynamic Downwash Interactions on Multi-Quadrotor Systems

[PDF](2507.09463_Downwash_MultiQuadrotor.pdf)

- Authors / year / venue as printed: Anoop Kiran, Nora Ayanian, Kenneth Breuer (Brown University); arXiv 2507.09463v1, 13 Jul 2025; preprint
- Read: pages 1-12, complete (figures on p.5, 6, 7, 10 viewed as images)

### Problem and method
This is a wind-lab measurement paper. There is no RL, policy, reward or training. Two Crazyflie drones are bolted to a moving frame, one above the other. Force sensors measure thrust and pitch moment on both; laser imaging (PIV) measures the air speed. Distances are divided by the arm length l = 32.5 mm and forces by the weight W = 0.265 N [p.4]. A second rig (CrazyRail) moves the upper drone up and down quickly to test changing distance [p.9]. The authors fit a turbulent-jet formula to the wake far below one drone.

### Test setup and key results
Two drones, 4 V constant motor supply. Static tests: 30 s per position, three repeats [p.3]. Dynamic tests: 40 useful cycles, speed up to 0.565 m/s [p.9].

**Lower drone**
- Stacked at dz/l = 4: thrust falls to 65% of hover [p.4].
- Thrust is normal again at about dx/l = 3 or dz/l = 19; for dz/l > 19 it is 95-98% [p.4].
- Shaking (unsteady force) is negligible beyond dz/l = 17 or dx/l = 4.5 [p.4].
- Pitch moment is largest at dx/l = 2 [p.4], about 0.18 W·l at dz/l = 4 (Fig. 6c) [p.5].
- Upper drone keeps at least 90% of its thrust [p.4].

**Dynamic rig, stacked (our readings of Fig. 15a)** [p.10]: static thrust/W about 0.40 below dz/l = 1, 0.50 at 3, 0.56 at 4.6, 0.62 at 7.7. Approaching is worse than retreating; the lowest approach value is about 0.34.

**Thrust/W of lower drone (we read the colours of Fig. 6a against its colour bar)** [p.5]

| dz/l | dx/l=0 | 1 | 2 | 3 | 3.7 |
|---|---|---|---|---|---|
| 4.3 | 0.66 | 0.69 | 0.76 | 0.90 | 0.95 |
| 8 | 0.71 | 0.75 | 0.82 | 0.92 | 0.97 |
| 12 | 0.79 | 0.83 | 0.87 | 0.94 | 0.97 |
| 16 | 0.86 | 0.89 | 0.92 | 0.95 | 0.98 |
| 20 | 0.93 | 0.94 | 0.96 | 0.97 | 0.99 |

**Air-speed model (valid only for z/l > 6.5)** [p.6-7]: half-width r = 0.0667(z + 6.0585); centre speed uc = 9.508/(z + 6.0585); profile u = uc/(1 + 0.414 s²)², s = x/r. Lengths are in l, speeds in Ui.

### Limitations stated by the authors
Only one small drone type; mixed sizes and rotor layouts can behave differently close to the rotors.
> "Notably, near-field wake interactions and merging behavior can differ in asymmetric configurations, such as heterogeneous multi-rotor systems with differing numbers of rotors and layouts." [p.11]

The moving test covers only short distances.
> "Our experiments on dynamic quadrotor interactions were constrained by the length of traverse (Fig. 1 right), restricting it to a range of separations (0.15 ≤ ∆z/l ≤ 7.5)." [p.11]

### Limitations we observed
- **The two rigs disagree.** At dz/l about 4.5 the static map gives 0.66 but the dynamic rig gives about 0.56, although the text says they align [p.5, p.10].
- **Loss is worded two ways.** Results say thrust drops *to* 65%; the conclusion says a reduction *of* 65-70% [p.4, p.10]. The figures support the first (a 35% loss).
- **Table I does not reproduce Fig. 9.** The formula gives 0.76 at z/l = 6.5; the plot shows about 0.52-0.55. They agree only near z/l = 20 (0.36 against 0.38) [p.7].
- **Ui is unclear.** The text implies Ui = 8.5 m/s [p.8]. Eq. (1) gives about 4.1 m/s if rotor radius is 23 mm (our assumption; the paper prints no radius).
- **No force formula.** The "reduced-order model" predicts air speed, not force.
- Drones are clamped, at hover thrust, in still air. No free flight, forward speed, controller, or more than two drones.

### Future work stated by the authors
> "Future work will explore these near-field variations and their implications for aerodynamic interaction in heterogeneous multi-rotor systems." [p.11]
> "Future work will consider the exploration of larger separations and varying configurations [18] for dynamic interactions between quadrotors for a full range of thrust recovery" [p.11]

### How it could be improved
All ideas are ours.
1. **Force formula (fixes: no force model).** Our fit to Fig. 6a: T/W = 1 − 0.018·max(0, 24 − dz/l)·exp(−(dx/(2.7 l))²). RMS error 0.009, worst 0.025, for dz/l from 4.3 to 29 and dx/l up to 5.4. Limit the loss to 0.60 for closer range. Test on the authors' open dataset. Risk: it was fitted to a printed picture.
2. **Approach/retreat memory (fixes: static-only map).** Add a first-order lag or a term in vertical closing speed and fit it to the Fig. 15 loops. Risk: tested speeds are low.
3. **More than two drones.** Compare adding losses with taking the largest loss, using a third drone. Risk: wakes may not add linearly.

### Use for SwarmFlow
- **Copy:** the fit above. In the v1 point mass, add vertical acceleration −k·9.81·(1 − T/W) with k swept from 0.2 to 1, because a real autopilot cancels part of it. k is our assumption, not a measured value.
- **Scale:** l must be the real arm length. Slots 1.25 m apart at equal height are outside the wake for arms up to about 0.28 m (dx/l > 4.5). Risk appears when a drone climbs over or dives under another.
- Does not threaten our novelty: no formation, obstacles or learning. Recovery rate, recovery time, same-slot return, and noise, delay or packet-loss sweeps are not reported.
- Must cite if we add downwash.

<a id="p27"></a>

## [27] ProxFly: Robust Control for Close Proximity Quadcopter Flight via Residual Reinforcement Learning

[PDF](2409.13193_ProxFly.pdf)

- Authors / year / venue as printed: Ruiqi Zhang, Dingqi Zhang, Mark W. Mueller (UC Berkeley); arXiv 2409.13193v2, 30 Apr 2025; preprint (no venue printed)
- Read: pages 1-7, complete (figures on p.4 and p.5 viewed as images)

### Problem and method
A drone flying below another is pushed down and loses thrust. ProxFly keeps a normal cascaded controller and adds a small learned correction (residual RL, trained with PPO). The network sees 20 numbers: state error (12), the controller's command (4) and its own last action (4) [p.3]. It outputs extra thrust (±10 m/s²) and body rates (±1 rad/s) at 50 Hz. It does not see the other drone and needs no communication. The reward penalises position error, attitude error, large commands and command changes, plus a survival bonus. Network: three-layer MLP, 128 units. Training: 500 epochs of 10 episodes, 20 s each, 15 minutes on a laptop CPU [p.3]. Downwash is not modelled in training: it is replaced by random triangular forces, random torque noise and a random thrust factor of 0.6-1.2 per propeller [p.4].

### Test setup and key results
- Two real drones: small (0.28 kg) above, large (0.85 kg) below, with motion capture at 200 Hz [p.2-4].
- Baselines: the basic controller, and FB-AeroComp, which uses an aerodynamic model and the relative position.
- Tasks: hover 50 cm apart for 10 s; circles in the same and opposite directions [p.5].

| Position error (m) [p.5] | Basic | FB-AeroComp | ProxFly |
|---|---|---|---|
| Hover | 0.1199 | 0.1113 | 0.0882 |
| Circle, same way | 0.1867 | 0.0832 | 0.1385 |
| Circle, opposite | 0.1451 | 0.0983 | 0.0940 |
| Average | 0.1506 | 0.0976 | 0.1069 |

- Against the basic controller: position error −29.0%, attitude error −43.7% [p.5].
- Mid-air docking and undocking is shown on hardware [p.6].
- Simulation (our readings of Fig. 3): downward force on the large drone is about 1.75, 0.8 and 0.2 N at 0.25, 0.5 and 0.75 m. The basic controller sinks by about 27, 13 and 3 cm [p.4].

### Limitations stated by the authors
The learned correction can shake the motors.
> "However, ProxFly’s residual module can potentially cause oscillations, which might lead to motor overheating." [p.7]

It does not work for any drone; parameters must stay near the training range.
> "it still needs to keep the system parameters in a reasonable range" [p.7]

Only two drones of ordinary size were tested.
> "Finally, due to hardware limitations, we only validated the performance on two regular-sized quadcopters." [p.7]

It was trained for hovering, so tracking is more aggressive.
> "Note that ProxFly is mainly trained for hovering rather than trajectory tracking." [p.6]

### Limitations we observed
- **Average position error is worse than the model-based baseline**: 0.1069 against 0.0976 m, about 10% worse; same-direction circling is 66% worse [p.5]. The text calls this comparable.
- **No trial counts, spread or training seeds** are reported in the results table [p.5]. Docking is one plotted run with no success rate [p.6].
- **Easy mass ratio.** The upper drone weighs one third of the lower. Equal drones, or a heavy one above, are the harder case and were not tested.
- Motion capture supplies the state. No sensor noise, delay or onboard-localisation test.
- Oscillation is admitted but not measured.
- No ablation of the random forces, torque or thrust factor.
- Small inconsistencies: low-level loop 200 Hz in Fig. 2 but 500 Hz in the text [p.2-3]; docking drop height 5 cm in the caption but 10 cm in the text [p.6].

### Future work stated by the authors
No section or plan. The nearest statement is:
> "More types of quadcopters and experiments are needed to verify the generality of the conclusions in this paper." [p.7]

### How it could be improved
All ideas are ours.
1. **Add a wake hint (fixes: weak tracking result).** Give the residual the relative position when available and hide it at random in training, so it still works without communication. Test: circling error with and without the hint. Risk: it may depend on the hint and fail on wrong data.
2. **Reduce shaking.** Make the action a *change* in residual with a rate limit, and add a small filter. Report command power above 5 Hz. Risk: slower response to sudden wakes.
3. **Use measured wake shape.** Mix the random triangular forces with a force map from the Brown University downwash paper (2507.09463). Compare both training sets on the same held-out map. Risk: that map is for small, equal drones.

### Use for SwarmFlow
- **Copy:** random force pulses (period 2-8 s, vertical force several times the sideways force) as a cheap downwash substitute for v1. Scale by weight: the vertical cap was 1.0 N for 0.28 kg and 4.0 N for 0.85 kg [p.4], about 0.36 and 0.48 of weight.
- **Copy:** the residual design, with a learned correction over our hand-coded controller, as a comparison run.
- **Useful warning:** a stabilised controller without integral action settles at a constant height error under downwash, so slot error would grow.
- Not a threat to our novelty: two drones, no obstacles, no formation, no swarm policy.
- Recovery rate is not reported. It says the drone recovers "more quickly" after a downward push but gives no time [p.5]. Same-slot return after avoidance and noise, delay or packet-loss sweeps are not reported.

---

# E. Communication and drone failure

<a id="p28"></a>

## [28] Information Bottleneck for Communication-Efficient Multi-Agent Reinforcement Learning in UAV Swarms

[PDF](2026_Entropy_IB_CEMARL_Communication.pdf)

- Authors / year / venue as printed: Zheng Yang, Guohao Li, Yali Xue; Entropy 2026, 28, 919 (MDPI), published 17 August 2026
- Read: pages 1-24, complete including Appendix A (Figure 2 viewed as an image)

### Problem and method
UAVs must cover ground targets and share short messages. Each UAV turns its observation into a small random message vector (default 16 numbers). Extra loss terms make the message (1) short on information, (2) useful for the task and (3) different from neighbours' messages. The dependence measure is Cauchy-Schwarz information. The optimiser is MAPPO with a central critic in training and local execution. The observation is own position and velocity, nearby targets and nearby UAVs. The action is a 2D movement command. The reward is coverage minus movement and collision penalties. Networks have two layers of 128 units; training is 2 million steps [p.12-13]. Physics is a 2D moving point.

### Test setup and key results
- Default: 5 UAVs, 20 targets, 500 × 500 area, sensing radius 50, communication radius 100, five seeds [p.13].
- Main result: return 180.3 ± 5.9 and coverage 82.6%, against 171.9 and 79.2% for KL-IB-MARL and 128.4 and 62.1% with no communication [p.15].

**Packet-loss test design** [p.17]: at test time each message is dropped independently with probability p. Loss is not described as part of training.

| Return | p=0 | 0.1 | 0.2 | 0.3 | 0.5 | Drop at 0.5 (ours) |
|---|---|---|---|---|---|---|
| DistComm | 165.2 | 154.7 | 143.5 | 131.8 | 108.6 | 34% |
| TarMAC | 166.8 | 157.3 | 147.1 | 136.4 | 113.9 | 32% |
| GraphComm | 169.1 | 160.2 | 151.6 | 140.5 | 119.4 | 29% |
| KL-IB | 171.9 | 164.8 | 156.9 | 148.2 | 128.7 | 25% |
| IB-CEMARL | 180.3 | 174.1 | 166.8 | 158.9 | 139.5 | 23% |

**Range test** [p.17]: communication radius 50, 100, 150, 200 gives 151.5, 171.6, 180.3, 181.1 for IB-CEMARL. **Team size** [p.18]: 3, 5, 7, 10 UAVs give 137.9, 180.3, 196.7, 205.4.

### Limitations stated by the authors
The world is a flat 2D point model with simple distance-based radio.
> "The present study is limited to a simplified two-dimensional coordination environment with distance-based communication and point-level UAV motion." [p.21]

So the results show an idea, not real flight or real radio performance.
> "rather than as a complete validation under realistic aerial dynamics and wireless channels" [p.22]

The method costs more to train.
> "the additional CS information estimation introduces extra computational cost during training" [p.18]

### Limitations we observed
- **Default radius is inconsistent.** Setup says 100 [p.13], but the headline 180.3 matches radius 150 in Table 5; radius 100 gives 171.6 [p.17].
- **Table 8 and Figure 2 disagree.** At 4 numbers per message the table gives 166.4, the figure about 160 [p.19-20].
- **The closest rival is missing.** KL-IB-Red scores 177.1 ± 6.1, overlapping 180.3 ± 5.9 [p.15], but is absent from the loss, range and team-size tables.
- **No error bars** in Tables 4, 5, 6 and 8.
- **No-communication line is missing from the loss test.** At 50% loss, three baselines fall below its 128.4, so bad communication is worse than none.
- **Loss is too kind:** independent drops only, no bursts, no delay, no stale data.
- "Efficient" does not mean fewer bits: at equal message size all methods send the same bits (Eq. 29) [p.19].
- Return rises with more UAVs because more area is covered; there is no policy trained at that size for comparison.
- No obstacles; collision counts are not reported.

### Future work stated by the authors
> "Future work will incorporate three-dimensional UAV dynamics, obstacles, communication latency, channel interference, quantization, and energy-aware transmission in high-fidelity simulation and real-world robotic platforms." [p.22]

### How it could be improved
All ideas are ours.
1. **Burst loss (fixes: kind loss).** Use a two-state good/bad link (Gilbert-Elliott). Keep average loss fixed at 10-50% and change burst length to 0.1, 0.5, 1 and 2 s. Risk: burst values need a real radio source.
2. **Message age.** Keep the last message, add its age as an input and train with random loss and delay. Compare hold, hold plus age, and drop. Risk: more inputs, slower training.
3. **Fair floor.** Always plot a no-communication policy; report the loss rate where communication stops helping. Risk: none technical, only extra training.

### Use for SwarmFlow
- **Copy the sweep:** loss 0, 0.1, 0.2, 0.3, 0.5 and four radio ranges, with one factor changed at a time. Add error bars, crashes and recovery, which this paper lacks.
- **Important for us:** our simulator keeps the last packet and hides a neighbour only after 0.5 s of silence. With 20 broadcasts per second, 50% independent loss adds only about 0.05 s average age. An independent-loss sweep would look easy; burst loss is needed.
- We already model latency, which they leave for future work.
- No threat to novelty: no formation, slots or obstacles. Recovery rate, recovery time, same-slot return and noise or delay sweeps are not reported. A packet-loss sweep **is** reported [p.17], so we cannot claim to be first on that.

<a id="p29"></a>

## [29] Resilient Topology-Aware Coordination for Dynamic 3D UAV Networks under Node Failure

[PDF](2602.10029_TAG_MAPPO_Node_Failure.pdf)

- Authors / year / venue as printed: Chuan-Chi Lai; arXiv 2602.10029v2, 12 Mar 2026; "Manuscript submitted to IEEE journal for possible publication" (preprint)
- Read: pages 1-14, complete (Figures 3, 4 and 5 viewed as images)

### Problem and method
Four UAVs act as flying mobile-phone towers beside one ground station and serve 140 moving users. One UAV fails and the other three must cover the gap. The method, TAG-MAPPO, is MAPPO with a graph-attention critic. Neighbour order is shuffled in the critic during training (Random Observation Shuffling). The actor that flies the UAV is a plain MLP [p.6-7]. The observation holds own height and velocity, position relative to the ground station, neighbours' relative positions and velocities, and local user density. Actions are discrete target velocities. The shared reward mixes coverage, energy efficiency, fairness and minimum rate, minus user handoffs. Motion is a point mass with velocity smoothing. Training is 5000 episodes [p.10].

### Test setup and key results
- Area 1 × 1 km, UAV speed up to 30 m/s, three radio settings (urban, suburban, rural), five runs [p.9-13].
- Baselines: G-MAPPO (MLP), QMIX, K-Means. Only G-MAPPO is in the failure test [p.12-13].

**How recovery after failure is measured** [p.9, p.12-13]
- One random UAV is switched off at step 100 of a 200-step run.
- Coverage ratio and Jain's fairness index are plotted against time.
- Claim: over 90% of pre-failure coverage within 15 steps [p.1]. The number appears only in the abstract. No formula, threshold rule, hold time, table or step length in seconds is given.

**Our readings of Fig. 5, TAG-MAPPO coverage** [p.13]

| Setting | Just before | Just after | Step 200 | G-MAPPO at step 200 |
|---|---|---|---|---|
| Urban | 0.34 | 0.49 | 0.35 | 0.31 |
| Suburban | 0.32 | 0.46 | 0.45 | 0.33 |
| Rural | 0.44 | 0.40 | 0.28 | 0.35 |

### Limitations stated by the authors
None stated.

### Limitations we observed
- **The curves do not show a fall and a recovery.** In urban and suburban, coverage *jumps up* in the same step as the failure, too fast for UAV movement. Less interference, or a change in test conditions, may explain it; the paper does not isolate the cause [p.12-13].
- **Rural contradicts self-healing.** Coverage keeps falling to about 64% of its earlier value, below the simple baseline [p.13].
- **Text and figure differ.** Text says rural baseline fairness collapses towards 0.25; the plot ends near 0.41. In suburban, baseline fairness is higher (about 0.61 against 0.46) [p.13].
- **The baseline often earns more reward.** Final suburban reward is about 1.65 for G-MAPPO and 1.35 for TAG-MAPPO; urban is nearly equal [p.11].
- **The explanation does not fit the design.** Attention and shuffling exist only in the critic, which is not used in flight [p.6-8], yet recovery is credited to agents using attention after the failure [p.12]. How the MLP actor handles a missing neighbour is not explained.
- **No ablation** of attention, shuffling, skip connection or failure training.
- One failure, always at step 100, one team size. No detection delay, collision count, obstacles, sensor noise or hardware.

### Future work stated by the authors
> "Future work will extend this framework to multi-tier architectures involving satellite-UAV coordination." [p.13]
> "Additionally, integrating secure communication protocols within the topology-aware learning process remains a valuable direction to ensure the integrity of the Internet of UAVs against adversarial interference." [p.13]

### How it could be improved
All ideas are ours.
1. **Proper recovery metric (fixes: undefined 90% claim).** Run the same seed with and without the failure. Report depth of loss, time to re-enter a band and stay for 1 s, final level and percentage of runs recovered. Risk: some runs never recover, so report them separately, not as an average time.
2. **Put attention in the actor (fixes: critic-only attention).** Use a masked set encoder over neighbours in flight. Compare critic-only, actor-only and both, with equal parameters. Risk: more onboard computing.
3. **Silent failure.** Do not remove the failed UAV at once; its last message stays until a timeout of 0.2-2 s. Vary failure time and number of failures. Risk: harder training.

### Use for SwarmFlow
- **Copy:** the idea of a scheduled failure with before/after curves, but with our stricter rule (within 0.35 m and 0.35 m/s for 1 s).
- **Difference:** they move survivors to fill the gap. Our drones keep fixed slots, so "recovery" means something else. We should say this clearly.
- **Claims:** node-failure recovery with MARL is already published, so do not claim it as new. Return to the same slot after avoidance is not covered here.
- A recovery *time* is claimed (15 steps, abstract only [p.1]); recovery *rate* over trials is not reported. Same-slot return, avoidance manoeuvres and sensor-noise, delay or packet-loss sweeps are not reported.
- Weak evidence overall; cite as related work, not as a strong baseline.

---

# F. Reviews

<a id="p30"></a>

## [30] A Survey on UAV Control with Multi-Agent Reinforcement Learning

[PDF](2025_MDPI_Survey_UAV_Control_MARL.pdf)

- Authors / year / venue as printed: Chijioke C. Ekechi, Tarek Elfouly, Ali Alouani, Tamer Khattab; Drones 2025, 9, 484 (published 9 July 2025)
- Read: pages 1-39, complete (Tables 4 and 7 checked on the PDF pages)

### Scope and taxonomy
The survey covers drone control from manual to fully autonomous, then groups multi-agent RL (MARL) into three families: value-based (QMIX, DQN), policy-based (MADDPG, MATRPO, MAPPO) and federated [p.10-29]. Papers are compared by environment, training style, swarm size, success rate, scalability, fault tolerance and convergence [p.3]. It concludes that policy-based methods suit continuous tasks such as formation and tracking [p.30]. Imitation learning followed by RL, and learning through a differentiable simulator (our two training routes), are not covered.

### Test setup and key results
No experiments. Swarm sizes in its tables are mostly 1-20 drones [p.15, p.27, p.29]. MAPPO is rated high in scalability, limited in fault tolerance, and suited to "stable formation control" [p.31]. These are qualitative ratings, not measurements on a common test.

### Limitations stated by the authors
About the survey itself: only that some values are approximate.
> "quantitative values such as swarm size and success rate were extracted directly from experimental results or approximated when reported in graphical form" [p.3]

About the field (Section 8, all six open problems):
1. **Large swarms.**
> "scaling these techniques to larger networks remains a challenge" [p.32]
2. **Adapting during flight.** Many simulations leave out real uncertainty.
> "Real-world UAV operations often involve uncertainties (e.g., GPS noise and wind) and constrained communication bandwidth, which are not modeled or discussed." [p.32] (said of one cited paper, [131])
3. **Turbulence.**
> "Research on the control of a swarm of UAVs in areas of high turbulence is scarce." [p.33]
4. **Energy.**
> "UAVs typically have limited energy resources." [p.33]
5. **Generalisation.** Policies are not tried on new sizes or dynamics.
> "This absence of generalization testing makes it hard to trust the method’s robustness." [p.33]
6. **Convergence and the simulation-to-reality gap.**
> "policies trained in a simulation may not converge effectively in the real world due to discrepancies between simulated and physical dynamics" [p.33]

### Limitations we observed
- **It contradicts itself on speed.** The text says TRPO has the longest training times [p.22]; Table 3 says MADDPG is the slowest of the three [p.26].
- **Some citations do not match the claims.** Ref. [67] is credited with training quadrotors to hold formation in AirSim or Gazebo [p.19] and is listed in Table 4 as a four-drone Q-learning experiment [p.27]. Its title in the reference list is "Multi-Agent Reinforcement Learning: A selective overview of theories and algorithms" [p.36]. Ref. [109] is a 50-drone surveillance paper in the text [p.24] but an urban intersection for road vehicles in Table 4 [p.27]. Ref. [92], used for urban air mobility [p.19], is titled as edge-computing resource allocation [p.37].
- **No reproducible search.** No databases, keywords, dates or paper counts are given [p.3].
- **Ratings partly rest on the original authors' own claims** [p.3], and success rates from different tasks share one column [p.27].
- **No discussion of formation recovery, recovery time or a resilience metric.**

### Future work stated by the authors
> "Research is needed to develop algorithms that can efficiently manage a large number of UAVs without compromising performance or increasing computational complexity." [p.32]
> "Developing MARL algorithms that can quickly respond to changes and learn from new experiences without extensive retraining is a critical area for future research." [p.32]
> "Future research should focus on integrating energy-aware strategies into MARL frameworks to optimize the use of power and computational resources." [p.33]
> "Transfer Learning techniques, which allow knowledge gained in one context to be applied in another, could significantly enhance the flexibility and applicability of MARL for UAV control." [p.33]

### How it could be improved (our ideas, not the authors')
1. **A fixed generalisation test (problem 5).** Freeze one policy. Change one thing at a time: team size 4/8/12, obstacle speed ×1.5, gust ×1.5, unseen formation. Report the drop from the training condition. Risk: a network with fixed neighbour inputs cannot accept other sizes without a masked or pooled neighbour encoder.
2. **Turbulence rather than single gusts (problem 3).** Add time-correlated wind (Dryden model) that varies across the formation. Compare the GRU policy with a no-memory policy at equal intensity. Risk: a velocity-command point mass hides attitude effects, so results are only indicative until full physics is used.
3. **Convergence evidence (problem 6).** Train at least five seeds; plot mean and spread of crash rate and slot error against simulated steps, for PPO and SHAC. Risk: seeds multiply PC time, so use the shorter SHAC route first.

### Use for SwarmFlow
- **Cite** for motivation: noise, wind, generalisation and convergence are named as open problems. We already model GPS noise, delay, packet loss and gusts; we have **not** answered scalability, generalisation or convergence (one size, one seed).
- **Do not cite its tables for numbers.** Go to the original papers.
- **Recovery:** it reports no recovery rate, recovery time, same-slot return, or noise/delay/packet-loss sweeps. The nearest item is ref. [78] (2024), a fault-tolerant drone-ground coverage planner, not a formation [p.14].
- **Threat to novelty:** none directly. Its silence is not proof that nobody has done it: the survey is broad and its citations are unreliable.

<a id="p31"></a>

## [31] A Comprehensive Review of UAV Formation Control from a Mission-Driven Perspective

[PDF](2026_Drones_Review_UAV_Formation_Control.pdf)

- Authors / year / venue as printed: Chong Yu, Jiaqi Liu, Peng Xie, Wenjun Xie; Drones 2026, 10, 278 (published 13 April 2026)
- Read: pages 1-57, complete (Table 6 and Fig. 9 checked on the PDF pages)

### Scope and taxonomy
The review follows a mission in three stages: assembly, maintenance, reconfiguration. It adds evaluation in four dimensions: reliability (before), robustness (during), resilience (after), vulnerability (throughout) [p.38]. Reconfiguration covers member changes, dense obstacles, topology switching and time/energy optimisation [p.26]. 246 core papers were kept from 9606 [p.5].

### Test setup and key results
No experiments and no pooled numbers. On our topic:
- Obstacle passage is described as deform, then "quickly return to its original configuration afterward" [p.28].
- Three recovery families: affine deformation, formation library, and disperse-then-regroup [p.28-29].
- Resilience measures: performance-time curve, area under it, recovery rate, coverage ratio [p.34]; Fig. 9 adds recovery degree and "Time to Mission Baseline Recovery" [p.39].

### Limitations stated by the authors
About their own review: None stated. About the field:
1. **Speed and scale.**
> "Existing formation control methods generally face the problems of high computational complexity and slow convergence when dealing with large-scale heterogeneous swarms." [p.39]
2. **Disturbances are studied one at a time.**
> "existing research has not yet fully developed coordinated handling mechanisms for composite disturbances and composite failures" [p.40]
3. **No shared benchmark.**
> "Significant differences exist across studies in terms of datasets, simulation platforms, and performance metrics used, making it difficult to compare results across different studies." [p.40]
4. **No agreed recovery measure.**
> "In resilience assessment, there is no consensus on methods for quantifying performance trajectories or establishing mission baselines." [p.40]
5. **Little human-machine and system-level work** (shared control, high-altitude platforms, mixed vehicles) [p.40].
6. **Little real flight.**
> "physical validation in real-world complex environments is extremely limited" [p.40]

Stage-level gaps:
- Unknown or moving obstacles defeat affine methods.
> "When faced with unknown or dynamic obstacles, it becomes difficult to guarantee the safety of the formation" [p.28]
- Dispersing loses the formation for a while.
> "during the transient phase, the formation structure becomes loose, which may lead to a temporary loss of overall functionality" [p.29]
- Learned wind controllers are unreliable outside training data [p.19]; RL is sample-hungry [p.21]; formation libraries need prior knowledge [p.29].

### Limitations we observed
- **"Time to Mission Baseline Recovery" appears only in Fig. 9** [p.39]; the text never defines it, its tolerance or its holding time.
- **Resilience is mostly about lost nodes and broken links** [p.34], not geometric return to a slot after a detour.
- **No recovery time or rate is quoted for any cited paper.**
- **Search was limited to IEEE, ScienceDirect and Springer** [p.5]. Known learned-swarm papers in our folder (Batra, Huang, GCBF+) are absent from its references.
- Tables 2, 5 and 6 give ratings without a scoring method [p.8, p.25, p.33].

### Future work stated by the authors
> "a standardized benchmark testing platform should be established, featuring open datasets, a repository of typical mission scenarios, and a unified evaluation metric system" [p.41]
> "a resilient control architecture that integrates mechanism-based modeling with data-driven online learning should be established" [p.40]
> "The verification phase should extend from numerical simulation to real-world complex environments" [p.41]

### How it could be improved (our ideas, not the authors')
1. **An exact recovery measure (gaps 3-4).** Start the clock when slot error leaves a tolerance; stop when it stays inside for a hold time. Report recovery rate, median and 95th-percentile time, and area under the error curve; count non-recovered and crashed cases as such. Repeat at tolerances 0.2/0.3/0.5 m. Risk: gentle avoidance may never trigger the clock.
2. **Combined-disturbance grid (gap 2).** Cross sensor noise, packet loss, gust and one failed drone at two levels (16 cells). Compare joint damage with the sum of single effects. Risk: many runs for rare crashes; give confidence intervals.
3. **Obstacle-aware return (transient gap).** Delay slot return until predicted closest approach is safe, using the policy's memory or a short prediction. Compare second-conflict rate and recovery time with immediate return. Risk: slow return.

### Use for SwarmFlow
**Must cite and compare in text:**
- Ref. [208], Quan 2023: maintain, adjust, then "rapidly reorganizing the formation after an emergency" [p.28]; global remapping, so slots may be exchanged (check original).
- Ref. [214], Sui 2020: imitation learning + RL + LSTM for formation with dynamic obstacles [p.21]. **Closest to our training recipe**; imitation-then-RL with memory is not new.
- Ref. [313], Guo 2023: split-and-merge with static and dynamic obstacles [p.29].

**2024-2026 cited papers to check for recovery time/rate** (the review gives no figures; relevance judged from its description and the title):
- Direct resilience/recovery: [322] Hu 2025, "Dynamic recovery and a resilience metric" (highest priority); [368] Sheng 2025 (area ratio); [370] Dui 2025; [360] Chen 2024; [329] Feng 2025 (self-healing, "rapid recovery").
- Reconfiguration, time possibly reported: [300] Li 2025; [309] DEFORM 2025; [310] Bahaidarah 2025; [311] Bui 2024; [315] Li 2025; [332] CAT-ORA 2025; [292] Tian 2024; [286] Meng 2025; [318] Lan 2025.

**Threat to novelty:** moderate. "Recovery after obstacles" and "recovery metrics" are not new ideas. A narrower claim remains possible: one shared local-observation policy, fixed-slot return after static and moving obstacles, with measured recovery rate and time under noise, delay and packet loss. The review neither confirms nor disproves it. It reports no such sweep.

---

# G. Other swarm tasks

<a id="p32"></a>

## [32] CrazyMARL: Decentralized Direct Motor Control Policies for Cooperative Aerial Transport of Cable-Suspended Payloads

[PDF](2509.14126_CrazyMARL.pdf)

- Authors / year / venue as printed: Viktor Lorentz, Khaled Wahba, Sayantan Auddy, Marc Toussaint, Wolfgang Hönig; arXiv:2509.14126v2, 31 May 2026; preprint (no venue printed)
- Read: pages 1-8, complete (appendix included; Fig. 4 also checked on the PDF page)

### Problem and method
Two or more Crazyflies carry one payload on cables that may be slack or tight. Algorithm: IPPO with one shared policy. Each drone observes payload position error and velocity, its own position relative to the payload, attitude, velocity, body rates, last action, and teammates' positions relative to the payload. The action is four motor commands (PWM) at 250 Hz, with no lower-level controller. Reward = tracking × stability + safety (collision, spacing, smoothness, energy). Actor: MLP 64-64-64; critic: 128-128-128; no memory. Physics: MuJoCo MJX with cables as tendons, motor lag, randomised thrust, noise and pushes. Budget: 2 billion steps, 16,384 environments, 70 minutes on one RTX 4000 Ada (20 GB) [p.1, p.5].

### Test setup and key results
- Success means recovering within 10 s from a harsh start; no obstacles anywhere. The distance tolerance for "recovered" is not given [p.5].
- 2 drones, 1000 simulated trials: 79.7% recovery against 43.5% for the baseline; mean speed 0.58 against 0.27 m/s [p.5].
- Team size: Q=1 99% in about 2 s; Q=2 81%, similar settling time; Q=3 60%; Q=6 mostly fails. A separate policy is trained per size [p.6].
- Hardware: 1 and 2 drones, wind 3.5 m/s, position error 0.077 m with wind and 0.064 m without [p.6].

### Limitations stated by the authors
1. It does not work with six drones.
> "For Q=6 with a 40 g payload, most runs terminate early, which exposes a coordination limit." [p.6]
2. The order in which teammates are listed matters to the network.
> "The main bottleneck seems to be permutation sensitivity in peer observations." [p.6]
3. The training method is only enough for small teams.
> "In our experiments IPPO is sufficient for up to three quadrotors." [p.5]
4. Early collisions from extreme starts cause most two-drone failures.
> "failures occur mainly at the beginning under extreme initial states that cause collisions" [p.6]
5. Noise beyond the training scale breaks it.
> "the policy is tolerant up to a scale of about 1, with a steep decline beyond that" [p.5]

### Limitations we observed
- **Text and Fig. 4 disagree.** The text says lighter payloads show a slight drop; the plot shows them improving to about 90%. "Robust across a broad range" is also generous: success is about 48% at 15 g and about 4% at 20 g (trained at 10 g). At noise scale 1 it is already about 62%, not 80% (our readings from the plot) [p.5-6].
- **Baseline description is inconsistent.** The abstract says "classical decentralized controllers" [p.1]; the experiment uses one baseline with centralized trajectory optimization and a rigid-rod cable model [p.5]. No other RL method is compared.
- **Motion capture supplies payload and teammate positions** [p.6], so "no need for inter-robot communication" [p.2] depends on external infrastructure.
- **Training seeds unclear.** Table I lists seed 0 [p.5]. The Fig. 4 caption says only the environment differs, so the "seed" sweep looks like evaluation seeds, not retraining [p.6].
- Number of hardware trials and hardware success rate: not reported. Hardware stops at two drones. Delay and packet loss: not tested.
- No recovery-time distribution; mean speed stands in for it [p.5].

### Future work stated by the authors
> "Sorting peers by distance or adding attention-based aggregation and a richer payload representation are promising next steps." [p.6]
> "Future work could explore randomizing payload weight, shape, and cable length to further expand the operational range." [p.6]
> "integrating observation history to address partial observability and improve action smoothness, along with safety and obstacle-avoidance mechanisms, would support scalable deployment in cluttered environments" [p.7]

### How it could be improved (our ideas, not the authors')
1. **Order-free teammate encoder (limits 1-3).** Pass each teammate through the same small network, then pool with attention; train one policy with Q drawn from 1-6. Test: shuffle teammate order at evaluation (success must not change), then compare Q=3 and Q=6 with the plain MLP at equal steps. Risk: the Q=6 failure may be downwash or cable tangling, not ordering; the authors only say "seems to be".
2. **Small GRU plus delay training (observed gap).** Feed noisy, delayed, sometimes missing teammate positions and let memory fill gaps. Test: success against delay (0-100 ms) and loss (0-50%). Risk: extra computation at 250 Hz on the microcontroller.
3. **Failure-weighted starts (limit 4).** Sample more starts from states that recently failed, after removing physically impossible ones. Risk: worse performance on ordinary starts.

### Use for SwarmFlow
- **Copy:** 1000 trials per condition; sweeps plotted as success against disturbance size; the attention fix before we test other swarm sizes.
- **Recovery:** yes, it reports recovery rate [p.5-6] and an approximate settling time ("about 2 s") [p.6]. But recovery is from a bad start or push to a payload target, **not** after obstacle avoidance and **not** to a formation slot. Noise sweep: yes. Delay or packet-loss sweep: no.
- **Threat to novelty:** low for same-slot return. It does rule out a broad claim such as "first multi-drone RL work to report recovery rate". Not a fair numerical baseline.

<a id="p33"></a>

## [33] RALLY: Role-Adaptive LLM-Driven Yoked Navigation for Agentic UAV Swarms

[PDF](2507.01378_RALLY.pdf)

- Authors / year / venue as printed: Ziyao Wang, Rongpeng Li, Sizhao Li, Yuming Xiang, Haiping Wang, Zhifeng Zhao, Honggang Zhang / 2025 / printed "Invited Paper", "Received 2 July, 2025", "VOLUME 00"; no journal name printed (arXiv:2507.01378v2)
- Read: pages 1-17, complete (appendix prompts included). Values marked "read from figure" are approximate.

### Problem and method
At least 3 UAVs must group together to cover target regions while an enemy chases the nearest group. The paper learns only the top layer: which target each UAV should go to. A language model proposes a target, a small Q-network (RMIX, a QMIX-style mixer) gives the UAV a role (Commander, Coordinator or Executor), and the language model then picks a final target after reading neighbours' messages. The observation is 2D positions and velocities, plus target urgency. The reward mixes formation, navigation, task completion, enemy interference and collision. Obstacle avoidance and formation flying come from an earlier policy plus PID control [p.4]. GPT-4o generates data, and Qwen2.5 is fine-tuned on 8,231 filtered samples [p.9]. "Formation" here means a cluster of 3-8 UAVs, not fixed slots.

### Test setup and key results
- Simulators: MPE (2D point world) and Gazebo-ROS-PX4 at fixed altitude [p.9, p.12]. No real flight.
- 8 UAVs, plus tests with 9, 10 and 11; one enemy; 3 m observation range; 8 RTX 4090 GPUs [p.9-11].
- Baselines: CIHRL, CoNavGPT, DITTO; 30 test episodes [p.9-10].
- Mean reward, read from Fig. 6: RALLY about -2200, CoNavGPT -2900, DITTO -3100, CIHRL -3200 [p.9].
- Average inference time on an RTX 4090: 15.39 s (7B), 14.48 s (1.5B) [p.12, Table 3].
- Training seeds: not reported. Packet loss, delay and sensor noise tests: not reported.

### Limitations stated by the authors
There is no limitations section. These are admissions made in the text.

1. LLM inference is slow, so collecting training samples is costly.
> "we consider the significant inference latency of LLM, which results in higher costs for acquiring training samples" [p.7]

2. The LLM has no memory of earlier steps.
> "Notably, the LLM reasoning currently does not rely on historical memory and solely on the given context." [p.5]

3. The two-stage decision is not guaranteed to be the best one.
> "while it may not guarantee the optimal goal decision, the two-stage consensus process provides a more comprehensive evaluation than the initial decision" [p.7]

4. Flight is restricted to one altitude.
> "we assume fixed-altitude flight that" [p.12]

### Limitations we observed
- **Size generalisation is overstated.** The text says CIHRL "degrades substantially" while RALLY holds up [p.11]. Read from Fig. 9, going from 8 to 11 UAVs CIHRL falls by about 330 points (-3180 to -3510) and RALLY by about 600 (-2460 to -3060). RALLY is better at every size but loses more [p.9].
- **Decision time is very long.** About 14-17 s per inference on a desktop GPU [p.12]. How this fits the 50-step decision interval is not explained.
- **Only reward is reported.** The abstract claims better task coverage, but there is no table of coverage, collision rate or capture rate.
- **PX4 validation is one described episode** (Fig. 16), with no success rate or baseline [p.13]. Mid- and low-level control run on a ground server, although the setup is called fully distributed [p.12].
- **Conflicting settings.** The text says the pursuer has twice the evader's speed, but Table 2 gives the enemy ±0.75 m/s and UAVs ±1 m/s. RMIX hidden size is 128 in the table, 16 in the text [p.9].
- **Theorem 1 is weak.** Assumption 2 already says extra reasoning gives higher Q-values, which is nearly the conclusion [p.6].

### Future work stated by the authors
> "we plan to optimize the lightweight LLM for faster inference and reduced communication latency, and enhance system robustness through more largescale settings and advanced communication strategies" [p.14]

> "we will address the possible local optima issue in CoT reasoning by exploring test-time training strategies and diversifying reasoning paths" [p.14]

> "We also aim to investigate multimodal fusion and theoretical guarantees for rapid semantic consensus in larger UAV swarms." [p.14]

### How it could be improved
All ideas are ours, not the authors'.
1. **Distil the LLM into a small network (latency).** The prompt offers only 8 candidate points, so a small GRU classifier can be trained on the logged LLM decisions, then fine-tuned with RL. Test: reward, coverage and decision time against the 1.5B model on the same episodes. Risk: it may fail on tasks outside the logged data.
2. **Train and test with late decisions.** Keep flying to the last target while the LLM thinks, and give the policy the age of that decision. Test: sweep the delay from 0 to 15 s and plot coverage and captures. Risk: against a fast enemy, no 15 s old target may be useful.
3. **Message-loss training.** Randomly hide neighbour messages while training RMIX, and fall back to the UAV's own intention. Test: 0-80% loss. Risk: over-cautious roles.

### Use for SwarmFlow
**Relevance: low.** It decides where groups go; we decide how each drone avoids an object and returns to its slot. It has no moving-target formation, fixed slot or same-slot return. It reports no recovery rate or time and no noise, delay or packet-loss sweep. It does not threaten our novelty. It is not a usable baseline. One related-work citation, as an example of LLM-based high-level planning, is enough.

<a id="p34"></a>

## [34] Visual Swarm Navigation via Deep Reinforcement Learning and Evolutionary Hybrid Design

[PDF](2610.06400_Visual_Swarm_Navigation_DRL_Evolutionary.pdf)

- Authors / year / venue as printed: Álvaro Díez, Fidel Aznar (University of Alicante) / 2026 / preprint (arXiv:2610.06400v1, 5 Oct 2026)
- Read: pages 1-46, complete (bibliography skimmed). Heatmap images were not viewed; captions and tables were read.

### Problem and method
Small two-wheeled **ground robots** wander through a corridor and avoid walls and each other using one camera each, with no communication. A variational autoencoder (VAE) turns a 64x64 image into 32 numbers. A network with one hidden layer and 3,704 weights chooses forward, right, left or stop [p.6]. It is first trained with labels, then its weights are evolved with a cross-entropy method (CEM) or CMA-ES. The reward is +5 forward, +0.5 turn, -1 stop, -10 collision [p.6]. Training uses 4 robots, 32 candidates and up to 2,000 generations, with episodes growing from 500 to 4,500 steps [p.15-17]. The simulator is the authors' own, on the Planck.js 2D engine [p.15].

### Test setup and key results
- 100 trials per condition. The only outside baseline is a reactive LiDAR controller [p.14, p.22].
- Training corridor, 22 sectors: LiDAR 20.91, CEM 20.38, CMA-ES 19.44 sectors; time in robot-robot collision 4.68, 2.69, 2.41% [p.24, Table 6].
- Image noise 5/10/15%: CEM 20.61, 20.66, 19.97 sectors; CMA-ES 18.65, 15.58, 9.81 [p.30, Table 10].
- 2, 8, 16 robots: CEM collision time 0.13, 4.35, 15.95% [p.37, Table 12].
- If a crash stops the robot, CEM falls from 20.38 to 11.48 sectors [p.25, Table 7].
- No hardware. Repeated training seeds: not reported.

### Limitations stated by the authors
1. No ablation of reward terms or of the vision module.
> "comprehensive ablation studies isolating the exact marginal contributions of specific architectural components, such as the individual terms of the reward function or the substitution of the perception module, were not performed" [p.42]

2. Test corridors were not extreme (heavy occlusion, very narrow passages, dead ends).
> "these test environments did not encompass extreme navigational challenges" [p.42]

3. Simulation training only, with no online adaptation.
> "The lack of online adaptation or incremental continual learning mechanisms constitutes a significant constraint." [p.42]

4. Each candidate is scored on one episode, so training is noisy.
> "This single-episode evaluation methodology inherently introduces a degree of training instability and high variance across generations" [p.18]

5. The energy figure leaves out the neural network's computing cost.
> "the computational overhead of the VAE inference is intentionally excluded at this simulation stage" [p.22]

### Limitations we observed
- **"Comparable to LiDAR" holds only in part.** Across the ten distinct test conditions, CEM is significantly worse in five (corridors 1 and 3; 2, 8 and 16 robots), not different in four and better in one [p.27, p.41-42].
- **The 31.40% energy saving is not a full system saving.** It uses datasheet sensor power (2 W against 0.3 W) and excludes VAE computing [p.22]. Also, by our arithmetic, 4 LiDARs x 2 W x 5,000 steps x 1/3 s is about 13,300 Ws, but the reported LiDAR share is about 1,320 Ws, roughly ten times less. The absolute values do not match the stated formula.
- **Gradient RL is dismissed without a test.** The paper says its method outperforms gradient-based alternatives [p.10], yet declines to compare with PPO or TRPO [p.14-15]. It blames sparse rewards, but its own reward is given at every step.
- **Same trials for choosing and reporting.** The best configuration was picked on 100 validation trials, and the same 20.38 is the final result [p.17, p.24].
- **Training curves show only best-so-far values**, which hides instability [p.19].
- **The small size excludes the encoder.** From Fig. 1, its two dense layers alone have about 2.1 million weights (our count). On-board speed is claimed but not measured [p.30].
- **Crashes are common at high density:** 15.95% of the time with 16 robots.

### Future work stated by the authors
> "The immediate priority is the deployment of the synthesized controllers on physical multi-robot systems." [p.43]

> "we intend to explore safe reinforcement learning paradigms to enable lightweight, incremental finetuning" [p.43]

> "future iterations of the framework will explore hybridizing the current evolutionary approach with modern deep reinforcement learning algorithms" [p.43]

### How it could be improved
All ideas are ours, not the authors'.
1. **Re-score only the elite (limitation 4).** Score all 32 candidates once, then the best 9 on three more episodes: 59 episodes instead of 32 per generation. Test: 5 seeds, same total episodes, compare final spread. Risk: fewer generations for the same budget.
2. **Fair PPO test.** Train PPO on the same 32 numbers, same reward and same simulation steps, with shared weights. Risk: high-variance training needs several seeds.
3. **Small memory for dead ends and occlusion (limitation 2).** Add an 8-16 unit GRU to the controller and test in dead-end corridors against the memoryless one. Risk: more weights slow CMA-ES.

### Use for SwarmFlow
**Relevance: very low.** Ground robots, 2D, exploration, no formation, no target, no slot. "Collision recovery" here means continuing **after a crash**, not returning to a slot after avoiding one, so it must not be compared with our 277/277. Avoidance-recovery rate or time: not reported. It has a sensor-noise sweep (5/10/15%) but no delay or packet-loss test. It does not threaten our novelty and is not a baseline. We can copy the reporting style: 100 trials per condition, noise and team-size sweeps without retraining, and Tukey significance tests.

<a id="p35"></a>

## [35] Task-Oriented Formation Decision via Reinforcement Learning: Herding an Attacking Swarm

[PDF](2608.09258_Task_Oriented_Formation_Decision_Herding.pdf)

- Authors / year / venue as printed: Zhaozong Wang, Guibin Sun, Jinyong Chen, Rui Zhou / 2026 / header "IEEE Transactions on Automation Science and Engineering"; arXiv:2608.09258v1, 10 Aug 2026 (no volume or DOI printed)
- Read: pages 1-19, complete (appendices A-E included). Fig. 9(e) was not viewed as an image, only its text.

### Problem and method
Slower defenders must surround faster attackers and move them to a safe area. The formation is described by five numbers: centre (x, y), direction, spacing and opening. A DDPG policy outputs the rate of change of these five numbers from a 12-value state that includes the attackers' mean velocity. It does not control individual robots: a hand-written controller moves each robot to its assigned point, avoids collisions and keeps the network connected [p.15]. Neighbours average their formation parameters through a negotiation rule [p.5]. Robots are 2D double-integrator points [p.4]. Training uses 8 defenders against 3 attackers, with learning curves to 10,000 episodes [p.8-9]. After closing, a velocity-obstacle method moves the ring [p.5].

### Test setup and key results
- Scaling, 100 trials each: 15 vs 10, 30 vs 15, 40 vs 15, 50 vs 20 robots; success 99, 97, 99, 97% [p.13, Table V].
- Packet loss from 20% to 80%: success falls 73 to 43% at 4 m radio range, 86 to 56% at 5 m, 99 to 61% at 6 m [p.10, Table III].
- Baselines: Voronoi, satellite and MPC methods, 30 trials (15 with slow attackers) [p.10-11].
- Hardware: 10 TurtleBot3 ground robots with motion capture, 4 m x 5 m; 6 vs 2 finished in 68 s, 7 vs 3 in 67 s [p.13-15].
- Training seeds: not reported. Communication delay: not tested.

### Limitations stated by the authors
1. Weak communication breaks agreement and bends the formation.
> "sparse communication may still lead to inconsistent parameter estimates and local formation distortion" [p.15]

2. The policy does not transfer directly to very different team sizes; hand-made scaling is needed.
> "Its direct application to scenarios with substantially different group sizes is therefore inherently limited." [p.8]

3. If attackers can pass through smaller gaps than assumed, the correction is not enough and more defenders are needed.
> "the correction mechanism cannot fully compensate for severe violations of the barrier-threshold assumption" [p.17]

4. In large groups one attacker may stay outside the ring.
> "the outermost attacker may stay slightly outside the closed formation, although the formation geometry has already indicated a successful encirclement" [p.12]

5. Sensing is central: one navigation system sees all attackers and broadcasts to all defenders (Assumption 2).
> "reduce dependence on centralized sensing" [p.15]

### Limitations we observed
- **"Unknown strategies" is narrow.** All attackers use one potential-field formula with varied constants [p.5].
- **A strong assumption helps the defenders.** Attackers cannot cross a gap under 3 m [p.4, p.8]. Without correction, success falls from 100% to 72% when the true value is only 10% smaller [p.10, Table IV].
- **The correction can hurt.** At 60% of the assumed gap, success is 22% with correction and 55% without [p.10].
- **Baselines are mismatched.** All three need faster defenders [p.10] but are tested against faster attackers. There is no learning baseline, and no success percentage is printed.
- **Manual steps in the robustness tests.** Defenders are split into subgroups, and the opening is set to π/3, outside the policy; each attack pattern is shown as one example [p.13].
- **Hardware evidence is small.** Two described runs and four more in a video, with no success rate [p.14-15]. The text says other parameters match simulation [p.14], but two 2 m-radius zones cannot fit side by side in a 4 m x 5 m arena, so some scaling is unreported.
- **Theorem 1 assumes a well-trained policy** that already points towards the optimum [p.5].

### Future work stated by the authors
> "In future work, we will develop a fully distributed formation-decision and herding method to reduce dependence on centralized sensing." [p.15]

### How it could be improved
All ideas are ours, not the authors'.
1. **Loss-aware negotiation (limitation 1).** Each robot sends its five parameters and their rates. A receiver predicts missing values and trusts old messages less. Test: repeat Table III, especially 4 m / 80% (43% now), and add 0% loss and delay. Risk: prediction is wrong while the opening closes quickly.
2. **Distributed attacker tracking (limitation 5).** Give each defender a limited sensing radius and fuse attacker estimates with a consensus Kalman filter. Test: success against sensing radius. Risk: double counting and late estimates.
3. **Learned attackers.** Train attackers against the defenders and keep some unseen for testing. Risk: unstable training, or attackers that cannot be beaten.

### Use for SwarmFlow
**Relevance: low to medium.** The task is different (ground robots, 2D, enclosure), but one passage is close to us. The hand-written controller moves away from an obstacle and then back to the assigned point:
> "The first term ensures rapid convergence back to the desired configuration after the avoidance maneuvers." [p.15]

This is stated, not measured: **no recovery rate or recovery time is reported**. Points are assigned by robot index, so the return is to the same assigned point, but by hand-coded control and not by learning. Cite it, and do not claim that "return after avoidance" is new in itself; our claim is learned avoidance with measured same-slot recovery. Its packet-loss and radio-range table is worth copying. It has no noise sweep or delay test, and is not a suitable baseline.
