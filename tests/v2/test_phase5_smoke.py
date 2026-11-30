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


def test_missing_modules_fail_clearly():
    with pytest.raises(RuntimeError, match="run_episode"):
        real_runners(["classical"])["classical"](100000)
