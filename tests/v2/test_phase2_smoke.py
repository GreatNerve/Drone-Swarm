import torch

from swarmv2.gates import phase2
from swarmv2.train import train_bptt


def test_bptt_and_gate_smoke(tmp_path):
    ckpt = tmp_path / "bptt.pt"
    assert train_bptt.main(["--smoke", "--checkpoint", str(ckpt)]) == 0
    policy, estimator = train_bptt.load_checkpoint(ckpt)
    assert torch.isfinite(next(policy.parameters())).all()
    out = tmp_path / "phase2.json"
    assert phase2.main(["--smoke", "--checkpoint", str(ckpt), "--out", str(out)]) == 0
    assert out.exists()
