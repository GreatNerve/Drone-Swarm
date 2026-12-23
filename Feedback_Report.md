# Response to Supervisor Feedback

**Project:** Reinforcement Learning for Swarm Technologies of Drone (SwarmFlow)
**To:** Prof. Jyotsna Singh, Department of Electronics and Communication Engineering, NSUT
**From:** Nishant Raj, Sumit Kumar, Dheeraj Sharma, Tarun Kumar
**Date:** 23 December 2026

## 1. The feedback and our short answer

We were asked to review the recent research papers, check our own work so far, and explain the limitations, the future work and what we can improve.

- **Recent papers:** the main gap is that almost nobody properly measures how a swarm *returns to formation* after avoiding an obstacle.
- **Our work:** our best model is reliable in simulation with good sensors, but it becomes unsafe when GPS error grows.
- **Next step:** correct our recovery measure, make the swarm safe under GPS error, and then move to realistic drone physics.

## 2. What we did

- Reviewed 35 papers, published or revised between 2024 and December 2026. The full texts were read with AI assistance, and quoted sentences were checked against the papers.
- Tested our best model again with different team sizes, radio faults and GPS errors.
- Compared our claims with what is already published.

## 3. Limitations and future work in recent papers

| Limitation | Example | Future work named by the authors | What we can do |
| --- | --- | --- | --- |
| Formation recovery is not measured properly | Li et al. 2026 show recovery only as example paths; the IVYA-Nash paper (2025) reports 6.4 s without defining it | Dynamic obstacles, outdoor tests, adding RL (IVYA-Nash) | Count and time every recovery, with a clear definition |
| Communication faults are rarely tested | Xie et al. and Li et al. assume perfect communication | Delay and packet loss | Test delay, loss and radio blackout |
| Performance falls as the team grows | Li et al.: success falls from 90% with 2 followers to 73% with 4 on the hardest map | Larger teams | Test one model on many team sizes |
| Moving obstacles are under-tested | PanoDP (2026) mentions them but tests only static ones | Moving obstacles, real drones | Keep moving obstacles in all main tests |
| Safety is not guaranteed | GCBF+ (2025) cannot formally verify its network | Verification, resolving deadlocks | Add a safety filter that runs during flight |
| Simulation is ahead of real flight | RL-trained swarms have flown with at most 8 real drones | Tests with 2 to 12 real drones | Move to full physics first |

## 4. Check of our own work

Eight drones follow a moving target, avoid obstacles, and each returns to its own fixed place. The results below come from our simplified simulator, over 18 scenarios.

| Condition | Flights with a crash |
| --- | --- |
| Perfect sensors | 0 of 360 |
| Realistic sensor noise | 7 of 360 (earlier test); 2 of 360 (new test) |
| 4, 12 or 16 drones (trained with 8) | 0 of 180 for each size |
| 90% of radio messages lost | 2 of 180 |
| Radio dead for 2 s in every 4 s | 3 of 180 |
| GPS error twice our normal level | **34 of 180** |
| GPS error three times our normal level | **77 of 180** |

**Strength:** the model works with 4 to 16 drones without retraining, and radio faults have little effect.

**Problems we found**

1. **GPS error is our largest weakness.** The cause is slow drift that is different for each drone, so drones collide with each other. In a first simulation test, sharing most of the drift between all drones reduced crashes from 84 to 16 in 180 flights. (The 84 comes from repeating the last row of the table, so it differs a little from 77.)
2. **Our earlier recovery time was misleading.** The clock started too late, so it always showed about 1 s. Measured from the moment a drone leaves its place, the typical time is 2.6 to 5.8 s, depending on the scenario.
3. **The safety margin is thin.** In one flight without a crash, the closest gap was only 1 mm.
4. **Our tests are still limited.** We have used simple physics, trained the best model only once, compared it with no published method, and made no real flight.

## 5. What we will improve, in order

| Order | Improvement | How we will judge it |
| --- | --- | --- |
| 1 | Corrected recovery measure | Recovery rate and time after every disturbance |
| 2 | Safety under GPS error: shared position reference and retraining | Fewer than 5% of flights crash at three times the normal error |
| 3 | Safety filter that changes the command as little as possible | Crash rate against our present filter and no filter |
| 4 | Larger and more closely spaced teams | Success with 24 and 32 drones |
| 5 | Full drone physics, including air pushed down by drones above | Loss of performance compared with the simple simulator |
| 6 | At least 3 training runs, and comparison with published methods | Average result and spread |

Step 6 will run alongside steps 2 to 4.

## 6. What is new in our work

Flying in formation, avoiding moving obstacles and returning to a fixed place have each been published already. We therefore propose a narrower contribution:

> *We define and measure how each drone returns to its own place after every disturbance, and show how this changes with moving obstacles, sensor error, communication faults and team size.*

We did not find this combination in the 35 papers. Four related works still have to be checked before we claim it: Hu et al. 2025, Quan et al. 2023, Guo et al. 2023 and Sui et al. 2020. Google Scholar must also be searched by hand, because it blocked our automated search.

**Correction to our BTP report:** it says that earlier work did not require drones to return to their own place. This is no longer correct (Li et al. 2026). It also shows results of an older model. We will correct both.

## 7. Guidance requested

1. Is the narrower contribution in Section 6 acceptable?
2. Is simulation enough, or is a real flight with 2 or 3 drones expected?
3. Should each drone keep a fixed place, or should we also study drones exchanging places?
4. Which published method should be our main comparison?

## 8. Main papers mentioned

- Xie et al., *Multi-UAV Formation Control with Static and Dynamic Obstacle Avoidance via Reinforcement Learning*, 2024, revised 2025. [arXiv:2410.18495](https://arxiv.org/abs/2410.18495)
- Li et al., *Adaptive Multi-UAV Formation Navigation in Narrow Passages*, Sensors, 2026. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13808528/)
- Li et al., *Formation Recovery Strategy for UAV Swarms Based on IVYA-Nash Algorithm*, Electronics, 2025. [Article](https://www.mdpi.com/2079-9292/14/18/3653)
- Zhong et al., *PanoDP*, 2026. [arXiv:2603.07644](https://arxiv.org/abs/2603.07644)
- Zhang et al., *GCBF+*, IEEE Transactions on Robotics, 2025. [arXiv:2401.14554](https://arxiv.org/abs/2401.14554)
- Singh, *Simulator-to-Simulator Gap of Learned Quadrotor Swarms*, preprint, 2026 (source for the 8-drone limit). [arXiv:2612.34739](https://arxiv.org/abs/2612.34739)

The detailed review of all 35 papers, with full references and the technical plan, is in `report.md` in our [project repository](https://github.com/GreatNerve/Drone-Swarm).
