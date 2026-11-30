"""Configuration dataclasses. Vehicle parameters (decision D3) are fixed from cited sources."""
from dataclasses import asdict, dataclass, field

FORMATIONS = ("DIAMOND", "COLUMN", "V_SHAPE", "LINE")
FLIGHT_MODES = ("STEADY", "AGILE")
GRAVITY_MPS2 = 9.81


@dataclass(frozen=True)
class VehicleConfig:
    """D3: a generic 0.9 kg 450-class quad-X with thrust-to-weight 3 (body frame x forward, y left, z up).

    Values without a measured public source are marked as assumptions in their comment.
    """
    radius_m: float = 0.18  # viewer drawing scale and Phase 0 formation verifier only
    # Collision sphere: arm 0.225 m + 10-inch prop radius 0.127 m = 0.352 m centre to prop tip.
    collision_radius_m: float = 0.35
    # Inside the 800-1600 g take-off weight DJI lists for the Flame Wheel F450; also within the
    # 0.768 kg +-30% randomisation of Kaufmann et al., ICRA 2022, Table II.
    mass_kg: float = 0.9
    # Centre to motor: half the 450 mm diagonal wheelbase of the DJI Flame Wheel F450 (DJI spec sheet).
    arm_m: float = 0.225
    # Flightmare's inertia scaling J = m l^2 / 12 * diag(4.5, 4.5, 7) (Song et al., CoRL 2020,
    # flightlib/src/dynamics/quadrotor_dynamics.cpp) evaluated at m = 0.9 kg, l = 0.225 m.
    inertia_kg_m2: tuple = (0.01709, 0.01709, 0.02658)
    # Design value: 4 * f_max = 3 m g (thrust-to-weight 3 required by the plan, D3); not a motor datasheet.
    max_motor_thrust_n: float = 6.62
    # Yaw reaction torque per newton of rotor thrust (m): Flightmare's kappa = 0.016 (same source as J).
    # Kaufmann et al. 2022, Table II gives cd/cl = 1.909e-8 / 1.563e-6 = 0.0122 for a 5-inch quad.
    yaw_torque_ratio_m: float = 0.016
    # Plan band 20-35 ms. Measured references: 39.1 ms (Agilicious 5.1-inch props, Foehn et al., Sci. Robot.
    # 2022, Fig. 3); Flightmare default 50 ms. 30 ms is a choice inside the plan band, not a measurement.
    motor_lag_s: float = 0.030
    # Assumption, no public measurement found: small rotational damping (N m s/rad); J/D is about 17-27 s,
    # so the rate loop, not this term, dominates.
    angular_damping: tuple = (1e-3, 1e-3, 1e-3)
    # Linear body drag (N s/m): Kaufmann et al., ICRA 2022, Table II, kv = (0.3, 0.3, 0.15).
    drag_linear: tuple = (0.3, 0.3, 0.15)
    # Assumption, no measured source: 0.5 * rho * Cd * A with rho = 1.225, Cd = 1, A = 0.04 m^2 side-on
    # and 0.10 m^2 top-down (N s^2/m^2).
    drag_quadratic: tuple = (0.0245, 0.0245, 0.0613)
    source: str = ("Kaufmann et al. ICRA 2022 (mass, linear drag); Flightmare (Song et al. CoRL 2020; J, kappa); "
                   "DJI F450 spec (arm); Foehn et al. Sci. Robot. 2022 (motor lag reference); rest stated assumptions")

    def complete(self):
        return all(value is not None for value in asdict(self).values())

    @property
    def thrust_to_weight(self):
        return 4 * self.max_motor_thrust_n / (self.mass_kg * GRAVITY_MPS2)


@dataclass(frozen=True)
class SimConfig:
    physics_hz: float = 400.0
    control_hz: float = 50.0
    # Inner P rate loop on (omega_cmd - omega), 1/s, scaled by J; about 0.7 damping with the 30 ms motor lag.
    rate_gain: tuple = (17.0, 17.0, 8.0)

    @property
    def substeps(self):
        return int(round(self.physics_hz / self.control_hz))


@dataclass(frozen=True)
class TerrainConfig:
    size_m: float = 80.0
    resolution_m: float = 1.0
    max_height_m: float = 6.0
    canyon_depth_m: float = 5.0
    canyon_width_m: float = 7.0
    pillars: int = 14
    pillar_radius_m: tuple = (0.4, 0.9)
    city_x_m: tuple = (-37.0, -13.0)
    city_half_depth_m: float = 30.0
    street_half_width_m: float = 7.5
    building_height_m: tuple = (6.0, 24.0)
    building_footprint_m: tuple = (4.5, 8.0)
    gate_clearance_m: float = 9.0
    trees: int = 70

    @property
    def cells(self):
        return int(round(self.size_m / self.resolution_m)) + 1


@dataclass(frozen=True)
class WindConfig:
    mean_mps: tuple = (3.0, 1.0, 0.0)
    gust_sigma_mps: float = 1.5
    gust_tau_s: float = 2.0


@dataclass(frozen=True)
class AeroConfig:
    """Wind gusts, terrain turbulence and the analytical inter-drone downwash (Layer 1). All values are design choices."""
    sigma_g_mps: float = 1.5     # OU gust intensity (stationary std per axis)
    tau_g_s: float = 2.0         # OU gust correlation time
    sigma_turb_mps: float = 1.0  # extra OU turbulence near the ground
    tau_turb_s: float = 0.5
    h_turb_m: float = 3.0        # turbulence fades linearly to zero at this height above ground
    k_dw_n: float = 2.0          # peak downwash force on a drone directly below another (about 0.23 m g)
    r_dw_m: float = 0.6          # horizontal cut-off radius
    h_dw_m: float = 1.5          # vertical reach below the source drone
    sigma_r_m: float = 0.25      # Gaussian horizontal spread


@dataclass(frozen=True)
class DemoConfig:
    drones: int = 8
    formation: str = "DIAMOND"
    formation_scale_m: float = 1.6
    target_agl_m: float = 3.0
    cruise_speed_mps: float = 1.2
    frame_hz: float = 30.0
    reasoning_period_s: float = 1.5
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    wind: WindConfig = field(default_factory=WindConfig)

    def __post_init__(self):
        if not 2 <= self.drones <= 64:
            raise ValueError("drones must be between 2 and 64")
        if self.formation not in FORMATIONS:
            raise ValueError(f"formation must be one of {FORMATIONS}")


@dataclass(frozen=True)
class ViewerConfig:
    host: str = "127.0.0.1"
    port: int = 8770


@dataclass(frozen=True)
class SensorConfig:
    """Egocentric sensors. Noise hooks are off by default; ray noise and dropout act on normalised readings."""
    patch_size: int = 9
    patch_spacing_m: float = 1.0
    rays_h: int = 16
    rays_v: int = 5
    vertical_fov_deg: tuple = (-30.0, 30.0)
    max_range_m: float = 10.0
    ground_march_step_m: float = 1.0  # heightfield resolution; a secant step refines each hit
    patch_noise_std_m: float = 0.0
    ray_noise_std: float = 0.0
    ray_dropout_prob: float = 0.0
