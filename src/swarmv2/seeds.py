"""Disjoint seed ranges for training, checkpoint selection, scaling and the frozen benchmark."""
from operator import index

import numpy as np

TRAIN = range(0, 1000)
VALIDATION = range(1000, 2000)
SCALING = range(2000, 3000)
TEST = range(100_000, 100_100)
TEST_START = TEST.start
_RANGES = {"train": TRAIN, "validation": VALIDATION, "scaling": SCALING, "test": TEST}
SPLITS = tuple(_RANGES)


def split_of(seed):
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError("Seed must be an integer")
    try:
        seed = index(seed)
    except TypeError as error:
        raise ValueError("Seed must be an integer") from error
    for split, allowed in _RANGES.items():
        if seed in allowed:
            return split
    raise ValueError(f"Seed {seed} is outside the four reserved ranges")


def check(seed, split):
    """Raise if `seed` does not belong to `split` (catches evaluating on training seeds and similar mistakes)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    actual = split_of(seed)
    if actual != split:
        raise ValueError(f"Seed {seed} is a {actual} seed, not a {split} seed")
    return int(seed)


def training_seeds(rng, count):
    """Draw `count` training seeds uniformly, with replacement."""
    return rng.integers(TRAIN.start, TRAIN.stop, size=count, dtype=np.int64)
