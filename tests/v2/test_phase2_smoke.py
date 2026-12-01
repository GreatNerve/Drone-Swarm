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


def test_bptt_resume_is_exact(tmp_path):
    from dataclasses import replace
    cfg = replace(train_bptt.BPTTConfig(), **train_bptt.SMOKE)
    full, _, _ = train_bptt.train(replace(cfg, iterations=4, checkpoint=str(tmp_path / "a.pt")), fresh=True)
    part = replace(cfg, iterations=2, checkpoint=str(tmp_path / "b.pt"))
    train_bptt.train(part, fresh=True)
    resumed, _, _ = train_bptt.train(replace(part, iterations=4))
    for a, b in zip(full.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)
