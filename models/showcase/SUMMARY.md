# Showcase model

- Model: `best.pt`, copied from `models/stage3-seed0/best.pt`
- Trained through: stage1-seed0 -> stage2-seed0 -> stage3-seed0
- Chosen at 700,416 environment steps with validation score 0.876 (selection seeds 5000+)
- Held-out test seeds: 100000..100019; test score learned 0.890 vs baseline 0.951
- **Learned correctly (policy alone): NOT YET**
- With the opt-in safety filter (the teacher takes over a drone predicted within 0.1 m of contact in the next 1 s; active on 0.023% of drone decisions): **NOT YET**. This is the policy plus a safety layer, not the policy alone.

| Stage | Scenarios | Steps at end | Best validation score | Best at step |
| --- | --- | --- | --- | --- |
| Stage 1 | hold, follow, turn, agile_leader | 1,000,000 | 0.989 | 700,416 |
| Stage 2 | hold, follow, turn, agile_leader, crossing, head_on, multi_crossing, recover_crossing, popup, manoeuvring, drone_failure | 1,700,416 | 0.923 | 700,416 |
| Stage 3 | hold, follow, crossing, head_on, double_crossing, multi_crossing, recover_crossing, popup, manoeuvring, drone_failure, turn, agile_leader, gust, slalom, dense, pillar_field, canyon_run, terrain_follow | 2,100,416 | 0.876 | 700,416 |

| Check (policy alone) | Result | Detail |
| --- | --- | --- |
| No collisions or other failures | FAIL | 351/360 episodes completed |
| >= 95% of disturbances recovered within 5 s | PASS | 263/266 events |
| Slot RMSE below 0.35 m when undisturbed | PASS | hold 0.090 m, follow 0.092 m, turn 0.095 m, agile_leader 0.250 m |

| Check (with safety filter) | Result | Detail |
| --- | --- | --- |
| No collisions or other failures | FAIL | 354/360 episodes completed |
| >= 95% of disturbances recovered within 5 s | PASS | 265/266 events |
| Slot RMSE below 0.35 m when undisturbed | PASS | hold 0.090 m, follow 0.092 m, turn 0.095 m, agile_leader 0.250 m |

| Scenario | Success (baseline / learned / filtered) | Slot RMSE m (baseline / learned) | Recovered events (baseline / learned) | Min clearance m (learned / filtered) |
| --- | --- | --- | --- | --- |
| hold | 1.000 / 1.000 / 1.000 | 0.014 / 0.090 | 0/0 / 0/0 | 0.756 / 0.756 |
| follow | 1.000 / 1.000 / 1.000 | 0.014 / 0.092 | 0/0 / 0/0 | 0.761 / 0.761 |
| crossing | 1.000 / 1.000 / 1.000 | 0.195 / 0.282 | 20/20 / 20/20 | 0.189 / 0.198 |
| head_on | 1.000 / 0.950 / 1.000 | 0.182 / 0.310 | 20/20 / 19/20 | -0.071 / 0.156 |
| double_crossing | 1.000 / 1.000 / 1.000 | 0.272 / 0.395 | 40/40 / 39/40 | 0.189 / 0.197 |
| multi_crossing | 1.000 / 1.000 / 1.000 | 0.287 / 0.444 | 58/58 / 58/58 | 0.115 / 0.084 |
| recover_crossing | 1.000 / 1.000 / 1.000 | 0.253 / 0.395 | 40/40 / 40/40 | 0.189 / 0.202 |
| popup | 1.000 / 1.000 / 1.000 | 0.220 / 0.356 | 38/38 / 38/38 | 0.143 / 0.151 |
| manoeuvring | 1.000 / 0.950 / 1.000 | 0.234 / 0.336 | 30/30 / 29/30 | -0.012 / 0.071 |
| drone_failure | 1.000 / 1.000 / 1.000 | 0.055 / 0.161 | 20/20 / 20/20 | 0.231 / 0.231 |
| turn | 1.000 / 1.000 / 1.000 | 0.033 / 0.095 | 0/0 / 0/0 | 0.764 / 0.764 |
| agile_leader | 1.000 / 1.000 / 1.000 | 0.150 / 0.250 | 0/0 / 0/0 | 0.717 / 0.717 |
| gust | 1.000 / 1.000 / 1.000 | 0.128 / 0.214 | 0/0 / 0/0 | 0.761 / 0.761 |
| slalom | 1.000 / 1.000 / 1.000 | 0.393 / 0.656 | 0/0 / 0/0 | 0.216 / 0.216 |
| dense | 1.000 / 1.000 / 1.000 | 0.521 / 0.860 | 0/0 / 0/0 | 0.164 / 0.164 |
| pillar_field | 1.000 / 0.950 / 1.000 | 0.285 / 0.524 | 0/0 / 0/0 | -0.030 / 0.196 |
| canyon_run | 1.000 / 1.000 / 1.000 | 0.019 / 0.079 | 0/0 / 0/0 | 0.611 / 0.611 |
| terrain_follow | 1.000 / 0.700 / 0.700 | 0.307 / 0.344 | 0/0 / 0/0 | 0.754 / 0.754 |

View it: `python -m swarmflow view` (loads this model automatically).
