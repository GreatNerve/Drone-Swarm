# Robustness test of the best model (23 December 2026)

Raw data and scripts behind Section 5.2 of [report.md](../../report.md).

- **Model:** `models/practice-close/best.pt`, not retrained.
- **Simulator:** the project's own batched simulator (`src/swarmflow/gpusim.py`), run on a CPU. No project code was changed.
- **Flights:** all 18 scenarios, seeds 700000 onwards. 20 seeds for perfect sensors and realistic noise, 10 seeds for the other conditions.
- **Not tested:** the official evaluator, the safety filter, full drone physics.

| File | Content |
| --- | --- |
| `robustness.py` | Flies one or more conditions |
| `recovery_time.py` | Records slot error over time |
| `summarise_robustness.py`, `summarise_recovery.py` | Print the tables; run them inside this folder |
| `b_*.jsonl` | One line per flight: crash, slot error, closest gap, recovery times |
| `diag_*.jsonl` | Extra flights that separate the parts of GPS error. `hit` says what was struck first: drone, object or ground |
| `t_*.jsonl` | Slot error at every step of 80 flights |

Example, with Python 3.11 to 3.13 and the project's packages installed:

    python robustness.py ../../src ../../models/practice-close/best.pt b_new.jsonl 10 1 "gps x2"
    python recovery_time.py ../../src ../../models/practice-close/best.pt t_new.jsonl 20 0 crossing head_on

GPS conditions in `robustness.py`:

- `gps x3`: jitter 0.09 m and drift 0.3 m per axis, separate for each drone
- `gps x3 jitter only`, `gps x3 drift only`: one part at a time
- `gps x3 direct`: distance to neighbours measured on board with 5 cm noise
- `gps x3 shared drift`: the drift is identical for all drones
- `gps x3 mostly shared drift`: same total drift, but only 0.1 m of it differs between drones

Flights are drawn with a random generator that depends on how the runs are split, so a repeat can differ by a few crashes.

The numbers after the output file are flights per scenario and CPU threads (`robustness.py`), or flights per scenario and noise level (`recovery_time.py`).
