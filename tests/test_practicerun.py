from swarmflow.gradtrain import grad_train
from swarmflow.practicerun import report


def test_report_covers_perfect_and_noisy_sensors(tmp_path):
    best = grad_train(output=tmp_path / "run", scenarios=["crossing"], total_steps=32, envs=4, horizon=8, device="cpu",
                      width=32, training_seeds=2, eval_every=10_000, eval_seeds=1, workers=0)
    lines = report(best, "cpu", range(2), ["crossing"])
    assert "perfect sensors" in lines[0] and "noisy sensors" in lines[1]
