import json

import pytest

from swarmv2.eval.benchmark_suite import VARIANTS, real_runners
from swarmv2.gates.phase5 import main


def test_smoke_is_reproducible_and_resumes(tmp_path):
    main(["--smoke", "--out", str(tmp_path / "a")])
    main(["--smoke", "--out", str(tmp_path / "a")])
    main(["--smoke", "--out", str(tmp_path / "b")])
    a = (tmp_path / "a" / "benchmark.json").read_text()
    assert a == (tmp_path / "b" / "benchmark.json").read_text()
    report = json.loads(a)
    assert set(report["summary"]) == set(VARIANTS)
    assert "95%" in (tmp_path / "a" / "benchmark.md").read_text()
    assert len(list((tmp_path / "a" / "cache" / "full").glob("*.json"))) == 8


def test_real_runners(tmp_path):
    episode = real_runners(["classical"], episode_s=0.2)["classical"](100000)
    assert episode["scenario"] == "classical" and episode["duration_s"] <= 0.2 and "slot_rmse_m" in episode
    with pytest.raises(RuntimeError, match="checkpoint"):
        real_runners(["full"], checkpoint=tmp_path / "missing.pt")["full"](100000)
