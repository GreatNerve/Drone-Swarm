import torch

from swarmflow.tracker import ObjectTracker, Trackers


def _view(x, seen=True):
    rows = torch.zeros(1, 3, 8)
    if seen:
        rows[0, 0] = torch.tensor([x, 0., 0., -2., 0., 0., 0.5, 1.])
    return rows


def test_a_vanished_object_moves_on_and_is_dropped_after_a_while():
    tracker, own = ObjectTracker(3, 0.05), torch.zeros(1, 17)
    assert torch.equal(tracker(_view(2.0), own), _view(2.0))
    for step in (1, 2, 3):
        rows = tracker(_view(0, seen=False), own)
        assert rows[0, 0, 7] == 1 and abs(rows[0, 0, 0] - (2.0 - 0.1 * step)) < 1e-5
    assert tracker(_view(0, seen=False), own)[..., 7].sum() == 0


def test_a_seen_object_is_never_doubled():
    tracker, own = ObjectTracker(3, 0.05), torch.zeros(1, 17)
    tracker(_view(2.0), own)
    assert torch.equal(tracker(_view(1.9), own), _view(1.9))


def test_zero_hold_changes_nothing():
    batch = {"self": torch.zeros(1, 17), "obstacles": _view(2.0), "neighbors": _view(1.0)}
    assert all(Trackers(0, 0.05)(batch)[k] is batch[k] for k in batch)
