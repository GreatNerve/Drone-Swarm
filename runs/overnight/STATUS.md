# Overnight training status

- [2026-12-03 17:49:10] Overnight run started on GM0TQ7BC
- [2026-12-03 17:49:10] START trial-new (1M steps, slot features) (attempt 1): python -m swarmflow practice --device cuda --steps 1000000 --output models/trial-new
- [2026-12-03 17:54:20] DONE  trial-new (1M steps, slot features)
- [2026-12-03 17:54:20] START trial-old (1M steps, no slot features) (attempt 1): python -m swarmflow practice --device cuda --steps 1000000 --no-slot-features --output models/trial-old
- [2026-12-03 18:00:09] DONE  trial-old (1M steps, no slot features)
- [2026-12-03 18:00:09] Trial scores: trial-new 0.920, trial-old 0.927
- [2026-12-03 18:00:09] trial-old won: full run uses --no-slot-features
- [2026-12-03 18:00:09] SKIPPED full-day run: best trial score 0.927 is not above 0.944 (README stop rule)
- [2026-12-03 18:00:09] START pipeline seed 0 -> models/pipeline-20261203 (attempt 1): python -m swarmflow pipeline --seeds 0 --models models/pipeline-20261203
- [2026-12-03 23:16:11] DONE  pipeline seed 0 -> models/pipeline-20261203
stage1-seed0: finished; PPO steps 4,000,000/4,000,000; best validation score 0.993
    test it:  python -m swarmflow eval --policy learned --checkpoint models/pipeline-20261203/stage1-seed0/best.pt --scenarios hold follow turn agile_leader --seeds 20 --output models/pipeline-20261203/stage1-seed0/dev-evaluation.json
    watch it: python -m swarmflow view --checkpoint models/pipeline-20261203/stage1-seed0/best.pt --port 8766
stage2-seed0: finished; PPO steps 12,000,000/12,000,000; best validation score 0.928
    test it:  python -m swarmflow eval --policy learned --checkpoint models/pipeline-20261203/stage2-seed0/best.pt --scenarios hold follow turn agile_leader crossing head_on multi_crossing recover_crossing popup manoeuvring drone_failure --seeds 20 --output models/pipeline-20261203/stage2-seed0/dev-evaluation.json
    watch it: python -m swarmflow view --checkpoint models/pipeline-20261203/stage2-seed0/best.pt --port 8766
stage3-seed0: finished; PPO steps 16,000,000/16,000,000; best validation score 0.919
    test it:  python -m swarmflow eval --policy learned --checkpoint models/pipeline-20261203/stage3-seed0/best.pt --scenarios hold follow crossing head_on double_crossing multi_crossing recover_crossing popup manoeuvring drone_failure turn agile_leader gust slalom dense pillar_field canyon_run terrain_follow --seeds 20 --output models/pipeline-20261203/stage3-seed0/dev-evaluation.json
    watch it: python -m swarmflow view --checkpoint models/pipeline-20261203/stage3-seed0/best.pt --port 8766
showcase: learned correctly (policy alone) NOT YET; with safety filter YES
- [2026-12-03 23:16:12] Overnight run finished
