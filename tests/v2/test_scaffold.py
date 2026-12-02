import re
from pathlib import Path

import numpy as np
import pytest

import swarmv2
from swarmv2 import seeds
from swarmv2.cli import main
from swarmv2.config import DemoConfig, VehicleConfig

PACKAGE = Path(swarmv2.__file__).parent


def test_v2_never_imports_v1():
    pattern = re.compile(r"^\s*(from|import)\s+swarmflow", re.MULTILINE)
    offenders = [path for path in PACKAGE.rglob("*.py") if pattern.search(path.read_text(encoding="utf-8"))]
    assert offenders == []


def test_seed_ranges_are_disjoint_and_training_stays_in_its_split():
    assert seeds.split_of(0) == "train" and seeds.split_of(999) == "train"
    assert seeds.split_of(1000) == "validation" and seeds.split_of(1999) == "validation"
    assert seeds.split_of(2000) == "scaling" and seeds.split_of(2999) == "scaling"
    assert seeds.split_of(100_000) == "test" and seeds.split_of(100_099) == "test"
    with pytest.raises(ValueError):
        seeds.check(1500, "train")
    for bad_seed in (-1, True, 0.5, 3000, 99_999, 100_100):
        with pytest.raises(ValueError):
            seeds.split_of(bad_seed)
    drawn = seeds.training_seeds(np.random.default_rng(0), 20_000)
    assert np.unique(drawn).tolist() == list(seeds.TRAIN)


def test_vehicle_parameters_are_locked_for_phase_1():
    vehicle = VehicleConfig()
    assert vehicle.complete() and vehicle.mass_kg > 0 and vehicle.max_motor_thrust_n > 0
    assert vehicle.inertia_kg_m2[2] >= vehicle.inertia_kg_m2[0]
    with pytest.raises(ValueError):
        DemoConfig(formation="CIRCLE")


def test_info_command_reports_the_device(capsys):
    pytest.importorskip("torch")
    main(["info"])
    out = capsys.readouterr().out
    assert "swarmv2" in out and "torch" in out and "auto device:" in out


def test_view_without_a_scene_source_is_refused():
    with pytest.raises(SystemExit):
        main(["view"])
