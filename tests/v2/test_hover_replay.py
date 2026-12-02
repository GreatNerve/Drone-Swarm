import numpy as np

from swarmv2.eval.hover import run
from swarmv2.io.files import write_json_atomic
from swarmv2.viewer.replay import HoverReplay
from swarmv2.viewer.scene import quat_rotate
from swarmv2.viewer.server import Clock


def test_crosswind_hover_records_applied_thrust_and_replays_the_recorded_pose(tmp_path):
    flight = run((1000, 1001))
    assert flight["passed"]
    assert all(case["hover_rmse_m"] < 0.20 for case in flight["validation"])
    samples = flight["samples"]
    assert len(samples) == 501 and samples[-1]["time_s"] == 10.0
    assert samples[0]["ctbr"] is not None and samples[-1]["ctbr"] is None
    assert np.all(np.asarray([row["wind_world_mps"] for row in samples]) == (0.0, 8.0, 0.0))
    assert quat_rotate(samples[-1]["quaternion_wxyz"], [0.0, 0.0, 1.0])[1] < 0.0
    thrusts = np.asarray([row["motor_thrust_n"] for row in samples])
    assert np.all((0.0 <= thrusts) & (thrusts <= flight["max_motor_thrust_n"]))

    path = tmp_path / "hover.json"
    write_json_atomic(path, flight, indent=None)
    replay = HoverReplay(path)
    sample = samples[100]
    frame = replay.frame(2.01)
    assert frame["time"] == sample["time_s"]
    np.testing.assert_allclose(frame["drones"][0]["q"], sample["quaternion_wxyz"], atol=1e-6)
    assert frame["metrics"]["motor_thrust_n"] == sample["motor_thrust_n"]
    assert frame["metrics"]["ctbr"] == sample["ctbr"]
    assert replay.frame(100.0)["metrics"]["finished"]


def test_replay_clock_begins_with_the_first_frame(monkeypatch):
    time_s = 100.0
    monkeypatch.setattr("swarmv2.viewer.server.time.monotonic", lambda: time_s)
    clock = Clock(start_on_frame=True)
    time_s += 60
    assert clock.now() == 0.0
    time_s += 2
    assert clock.now() == 2.0
    clock.reset()
    time_s += 60
    assert clock.now() == 0.0
