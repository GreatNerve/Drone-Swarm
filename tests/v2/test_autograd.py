import pytest


torch = pytest.importorskip("torch")

from swarmv2.sim.torch_physics import TorchSwarmState, torch_step


def test_bptt_gradients_through_twenty_physics_steps_are_finite_and_nonzero():
    state = TorchSwarmState.hover(2, 3, altitude=5.0)
    action = torch.tensor([0.42, 0.10, -0.12, 0.05]).expand(2, 3, 4).clone().requires_grad_()
    current = state
    for _ in range(20):
        current = torch_step(current, action, downwash=False)
    target = torch.tensor([0.3, -0.3, 5.2])
    loss = (current.position - target).square().mean() + current.quaternion[..., 3].mean()
    loss.backward()
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert (action.grad.abs().sum(dim=(0, 1)) > 0).all()
    assert all(torch.isfinite(value).all() for value in
               (current.position, current.velocity, current.quaternion, current.angular_velocity))
