import torch

from swarmv2.config import AeroConfig, SimConfig, VehicleConfig
from swarmv2.sim import aerodynamics as aero
from swarmv2.sim import physics

VEHICLE = VehicleConfig()
HOVER_C = VEHICLE.mass_kg * 9.81
AERO = AeroConfig()


def state_with(v, q=None):
    state = physics.hover_state(1, 1, dtype=torch.float64)
    state.v = torch.as_tensor(v, dtype=torch.float64).expand(1, 1, 3).clone()
    if q is not None:
        state.q = torch.as_tensor(q, dtype=torch.float64).expand(1, 1, 4).clone()
    return state


def drag(state, wind=(0.0, 0.0, 0.0), kd1=(0.0, 0.0, 0.0), kd2=(1.0, 1.0, 1.0)):
    return aero.drag_force_body(state, torch.tensor(wind, dtype=torch.float64), kd1, kd2)


def test_quadratic_drag_scales_with_speed_squared():
    f1 = drag(state_with((1.0, 0.0, 0.0)))
    f2 = drag(state_with((2.0, 0.0, 0.0)))
    assert torch.allclose(f2, 4 * f1)


def test_drag_opposes_relative_velocity_including_wind_and_tilt():
    q = torch.tensor([0.9, 0.2, -0.3, 0.1], dtype=torch.float64)
    q = q / q.norm()
    state = state_with((1.0, -2.0, 0.5), q=q)
    wind = (0.5, 0.5, -0.2)
    f = drag(state, wind, kd1=(0.3, 0.3, 0.15), kd2=(0.02, 0.02, 0.05))
    v_rel = physics.quat_to_matrix(q).T @ (torch.tensor((1.0, -2.0, 0.5)).double() - torch.tensor(wind).double())
    assert torch.all(f[0, 0] * v_rel < 0)
    still = drag(state_with(wind), wind)
    assert torch.allclose(still, torch.zeros_like(still))


def test_ou_stationary_std_and_seed_reproducibility():
    field = aero.WindField(256, 1, aero=AERO, seed=3, dtype=torch.float64)
    samples = []
    for _ in range(2000):
        field.step(0.1)
        samples.append(field.gust.clone())
    x = torch.stack(samples)
    assert abs(x.std().item() - AERO.sigma_g_mps) < 0.05 * AERO.sigma_g_mps
    other = aero.WindField(256, 1, aero=AERO, seed=3, dtype=torch.float64)
    for expected in samples[:5]:
        other.step(0.1)
        assert torch.equal(other.gust, expected)
    other.reset(4)
    other.step(0.1)
    assert not torch.equal(other.gust, samples[0])


def test_ou_autocorrelation_matches_tau():
    field = aero.WindField(512, 1, aero=AERO, seed=1, dtype=torch.float64)
    before = field.gust.clone()
    field.step(AERO.tau_g_s)
    corr = (before * field.gust).mean() / (before * before).mean()
    assert abs(corr.item() - torch.exp(torch.tensor(-1.0)).item()) < 0.06


def test_terrain_turbulence_only_near_ground():
    flat = lambda p: torch.zeros_like(p[..., 2])
    field = aero.WindField(2, 2, aero=AERO, terrain_height=flat, seed=0)
    p = torch.tensor([[[0.0, 0.0, 0.5], [0.0, 0.0, 10.0]]] * 2)
    wind = field.sample(p)
    assert torch.allclose(wind[:, 1], field.gust[:, 0])
    assert not torch.allclose(wind[:, 0], field.gust[:, 0])


def pair(positions):
    return torch.tensor([positions], dtype=torch.float64)


def downwash(p, **kw):
    return aero.downwash_force_world(p, AERO.k_dw_n, AERO.r_dw_m, AERO.h_dw_m, AERO.sigma_r_m, **kw)


def test_downwash_zero_outside_radius_and_for_drone_below():
    outside = downwash(pair([[0, 0, 0], [AERO.r_dw_m + 0.01, 0, 0.5]]))
    assert torch.all(outside == 0)
    too_high = downwash(pair([[0, 0, 0], [0, 0, AERO.h_dw_m + 0.1]]))
    assert torch.all(too_high == 0)
    f = downwash(pair([[0, 0, 0], [0, 0, 0.5]]))
    assert f[0, 0, 2] < 0
    assert torch.all(f[0, 1] == 0)


def test_downwash_max_when_directly_above_and_only_z():
    dz = 0.3
    on_axis = downwash(pair([[0, 0, 0], [0, 0, dz]]))[0, 0]
    offset = downwash(pair([[0, 0, 0], [0.2, 0, dz]]))[0, 0]
    assert torch.isclose(on_axis[2], torch.tensor(-AERO.k_dw_n * (1 - dz / AERO.h_dw_m), dtype=torch.float64))
    assert on_axis[2] < offset[2] < 0
    assert on_axis[0] == on_axis[1] == 0


def test_downwash_mask_and_self_exclusion():
    p = pair([[0, 0, 0], [0, 0, 0.5], [0, 0, 1.0]])
    f = downwash(p)
    assert f[0, 2, 2] == 0 and f[0, 0, 2] < f[0, 1, 2] < 0
    masked = downwash(p, mask=torch.tensor([[True, True, False]]))
    assert masked[0, 0, 2] == f[0, 1, 2] and masked[0, 2, 2] == 0


def test_downwash_world_frame_independent_of_tilt():
    upright = physics.hover_state(1, 2, dtype=torch.float64)
    upright.p = pair([[0, 0, 0], [0, 0, 0.5]])
    tilted = physics.hover_state(1, 2, dtype=torch.float64)
    tilted.p = upright.p.clone()
    q = torch.tensor([[[0.8, 0.5, 0.2, 0.1]] * 2], dtype=torch.float64)
    tilted.q = q / q.norm(dim=-1, keepdim=True)
    hook = aero.make_hooks(downwash=True)["external_world"]
    assert torch.equal(hook(upright), hook(tilted))


def test_batched_shapes():
    p = torch.randn(4, 8, 3)
    assert downwash(p).shape == (4, 8, 3)
    state = physics.hover_state(4, 8)
    assert aero.drag_force_body(state, torch.zeros(4, 8, 3), (0.3,) * 3, (0.02,) * 3).shape == (4, 8, 3)
    field = aero.WindField(4, 8, mean=(3.0, 1.0, 0.0), terrain_height=lambda q: torch.zeros_like(q[..., 2]))
    assert field.sample(p).shape == (4, 8, 3)
    field.step(0.02)


def test_drone_in_steady_wind_drifts_downwind():
    state = physics.hover_state(2, 3, dtype=torch.float64)
    wind = torch.tensor((4.0, 0.0, 0.0), dtype=torch.float64).expand(2, 3, 3)
    hooks = aero.make_hooks(VEHICLE, AERO, wind=wind, downwash=False)
    action = torch.tensor((HOVER_C, 0, 0, 0), dtype=torch.float64).expand(2, 3, 4).clone()
    sim = SimConfig()
    for _ in range(100):
        state = physics.step(state, action, VEHICLE, sim, **hooks)
    assert torch.all(state.v[..., 0] > 0.5) and torch.all(state.p[..., 0] > 0.1)
    still = physics.hover_state(2, 3, dtype=torch.float64)
    for _ in range(10):
        still = physics.step(still, action, VEHICLE, sim, **aero.make_hooks(VEHICLE, AERO, downwash=False))
    assert torch.allclose(still.v, torch.zeros_like(still.v), atol=1e-9)
