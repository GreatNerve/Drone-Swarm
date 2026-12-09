# Showcase model

- Model: `best.pt`, copied from `models/pipeline-20261203/stage3-seed0/best.pt`
- Trained through: stage1-seed0 -> stage2-seed0 -> stage3-seed0
- Chosen at 18,508,032 environment steps with validation score 0.919 (selection seeds 5000+)
- Held-out test seeds: 100000..100019; test score learned 0.951 vs baseline 0.949
- **Learned correctly (policy alone): NOT YET**
- With the opt-in safety filter (the teacher takes over a drone predicted within 0.1 m of contact in the next 1 s; active on 2.679% of drone decisions): **YES**. This is the policy plus a safety layer, not the policy alone.

| Stage | Scenarios | Steps at end | Best validation score | Best at step |
| --- | --- | --- | --- | --- |
| Stage 1 | hold, follow, turn, agile_leader | 4,000,000 | 0.993 | 4,000,000 |
| Stage 2 | hold, follow, turn, agile_leader, crossing, head_on, multi_crossing, recover_crossing, popup, manoeuvring, drone_failure | 16,000,000 | 0.928 | 5,007,616 |
| Stage 3 | hold, follow, crossing, head_on, double_crossing, multi_crossing, recover_crossing, popup, manoeuvring, drone_failure, turn, agile_leader, gust, slalom, dense, pillar_field, canyon_run, terrain_follow | 21,007,616 | 0.919 | 18,508,032 |

| Check (policy alone) | Result | Detail |
| --- | --- | --- |
| No collisions or other failures | FAIL | 359/360 episodes completed |
| >= 95% of disturbances recovered within 5 s | PASS | 263/266 events |
| Slot RMSE below 0.35 m when undisturbed | PASS | hold 0.048 m, follow 0.035 m, turn 0.059 m, agile_leader 0.072 m |
| No failures with overlapping objects | FAIL | 293/300 episodes completed |
| RL alone improved on its cloned start | PASS | start 0.883, best without imitation 0.919 |

| Check (with safety filter) | Result | Detail |
| --- | --- | --- |
| No collisions or other failures | PASS | 360/360 episodes completed |
| >= 95% of disturbances recovered within 5 s | PASS | 266/266 events |
| Slot RMSE below 0.35 m when undisturbed | PASS | hold 0.048 m, follow 0.035 m, turn 0.059 m, agile_leader 0.072 m |

| Scenario | Success (baseline / learned / filtered) | Slot RMSE m (baseline / learned) | Recovered events (baseline / learned) | Min clearance m (learned / filtered) |
| --- | --- | --- | --- | --- |
| hold | 1.000 / 1.000 / 1.000 | 0.014 / 0.048 | 0/0 / 0/0 | 0.764 / 0.764 |
| follow | 1.000 / 1.000 / 1.000 | 0.014 / 0.035 | 0/0 / 0/0 | 0.764 / 0.764 |
| crossing | 1.000 / 1.000 / 1.000 | 0.195 / 0.177 | 20/20 / 20/20 | 0.156 / 0.159 |
| head_on | 1.000 / 1.000 / 1.000 | 0.182 / 0.176 | 20/20 / 20/20 | 0.162 / 0.093 |
| double_crossing | 1.000 / 1.000 / 1.000 | 0.272 / 0.244 | 40/40 / 40/40 | 0.079 / 0.108 |
| multi_crossing | 1.000 / 0.950 / 1.000 | 0.287 / 0.281 | 58/58 / 55/58 | -0.023 / 0.083 |
| recover_crossing | 1.000 / 1.000 / 1.000 | 0.253 / 0.231 | 40/40 / 40/40 | 0.146 / 0.114 |
| popup | 1.000 / 1.000 / 1.000 | 0.220 / 0.210 | 38/38 / 38/38 | 0.062 / 0.119 |
| manoeuvring | 1.000 / 1.000 / 1.000 | 0.234 / 0.195 | 30/30 / 30/30 | 0.070 / 0.069 |
| drone_failure | 1.000 / 1.000 / 1.000 | 0.055 / 0.068 | 20/20 / 20/20 | 0.150 / 0.147 |
| turn | 1.000 / 1.000 / 1.000 | 0.033 / 0.059 | 0/0 / 0/0 | 0.764 / 0.764 |
| agile_leader | 1.000 / 1.000 / 1.000 | 0.150 / 0.072 | 0/0 / 0/0 | 0.764 / 0.764 |
| gust | 1.000 / 1.000 / 1.000 | 0.128 / 0.041 | 0/0 / 0/0 | 0.764 / 0.764 |
| slalom | 1.000 / 1.000 / 1.000 | 0.393 / 0.360 | 0/0 / 0/0 | 0.066 / 0.121 |
| dense | 1.000 / 1.000 / 1.000 | 0.521 / 0.421 | 0/0 / 0/0 | 0.015 / 0.120 |
| pillar_field | 1.000 / 1.000 / 1.000 | 0.285 / 0.274 | 0/0 / 0/0 | 0.052 / 0.129 |
| canyon_run | 1.000 / 1.000 / 1.000 | 0.019 / 0.068 | 0/0 / 0/0 | 0.729 / 0.729 |
| terrain_follow | 1.000 / 1.000 / 1.000 | 0.421 / 0.154 | 0/0 / 0/0 | 0.754 / 0.666 |

View it: `python -m swarmflow view` (loads this model automatically).
