import math
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy.special import lpmv

import propagator.forces as force_module
from propagator import ForceSettings, OrekitSpacecraft, Spacecraft
from propagator.constants import J2_EARTH, MU_EARTH, R_EARTH
from propagator.forces import drag_acceleration, nrlmsise_density_kg_m3
from propagator.frames import co_rotating_atmosphere_velocity_gcrs, gcrs_to_itrs_rotation
from propagator.gravity import (
    GravityHarmonics,
    harmonic_perturbing_acceleration_itrs,
    normalized_legendre_and_derivative,
)
from propagator.plots import rtn_residuals


def _j2_coefficients() -> GravityHarmonics:
    c = np.zeros((3, 3), dtype=float)
    s = np.zeros_like(c)
    c[2, 0] = -J2_EARTH / np.sqrt(5.0)
    return GravityHarmonics(mu_m3_s2=MU_EARTH, radius_m=R_EARTH, c=c, s=s)


def _analytic_j2_perturbation(r: np.ndarray) -> np.ndarray:
    radius = np.linalg.norm(r)
    x, y, z = r
    r2 = radius * radius
    factor = 1.5 * J2_EARTH * MU_EARTH * R_EARTH**2 / radius**5
    common = 5.0 * z * z / r2
    return np.array(
        [
            factor * x * (common - 1.0),
            factor * y * (common - 1.0),
            factor * z * (common - 3.0),
        ]
    )


def test_analytic_egm_degree2_order0_matches_j2() -> None:
    r_itrs = np.array([6_900_000.0, 1_100_000.0, 1_700_000.0])

    harmonic = harmonic_perturbing_acceleration_itrs(
        r_itrs,
        _j2_coefficients(),
        max_degree=2,
        max_order=0,
    )

    np.testing.assert_allclose(harmonic, _analytic_j2_perturbation(r_itrs), rtol=1e-10, atol=1e-13)


def test_normalized_legendre_uses_icgem_without_condon_shortley_phase() -> None:
    x = 0.3

    p, dp_dx = normalized_legendre_and_derivative(2, x)

    expected_p11 = np.sqrt(3.0) * np.sqrt(1.0 - x * x)
    expected_dp11_dx = -np.sqrt(3.0) * x / np.sqrt(1.0 - x * x)
    np.testing.assert_allclose(p[1, 1], expected_p11, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(dp_dx[1, 1], expected_dp11_dx, rtol=1e-14, atol=1e-14)


def test_normalized_legendre_recursion_remains_finite_at_high_degree() -> None:
    p, dp_dx = normalized_legendre_and_derivative(180, 0.3)

    assert np.all(np.isfinite(p))
    assert np.all(np.isfinite(dp_dx))


def test_normalized_legendre_recursion_matches_icgem_definition() -> None:
    x = -0.37
    degree = 12
    p, _ = normalized_legendre_and_derivative(degree, x)

    expected = np.zeros_like(p)
    for n in range(degree + 1):
        for m in range(n + 1):
            delta = 1.0 if m == 0 else 0.0
            normalization = math.sqrt(
                (2.0 - delta)
                * (2.0 * n + 1.0)
                * math.factorial(n - m)
                / math.factorial(n + m)
            )
            expected[n, m] = (-1.0 if m % 2 else 1.0) * normalization * lpmv(m, n, x)

    np.testing.assert_allclose(p, expected, rtol=2e-13, atol=2e-13)


def test_harmonic_acceleration_matches_finite_difference_of_potential() -> None:
    rng = np.random.default_rng(20260810)
    degree = 5
    c = np.zeros((degree + 1, degree + 1), dtype=float)
    s = np.zeros_like(c)
    for n in range(2, degree + 1):
        c[n, : n + 1] = rng.normal(scale=1e-6, size=n + 1)
        s[n, : n + 1] = rng.normal(scale=1e-6, size=n + 1)
    coefficients = GravityHarmonics(MU_EARTH, R_EARTH, c, s)
    position = np.array([6_800_000.0, 1_700_000.0, 2_100_000.0])

    def perturbing_potential(r: np.ndarray) -> float:
        radius = np.linalg.norm(r)
        longitude = np.arctan2(r[1], r[0])
        p, _ = normalized_legendre_and_derivative(degree, r[2] / radius)
        series = 0.0
        for n in range(2, degree + 1):
            for m in range(n + 1):
                trig = c[n, m] * np.cos(m * longitude) + s[n, m] * np.sin(m * longitude)
                series += (R_EARTH / radius) ** n * p[n, m] * trig
        return MU_EARTH * series / radius

    analytic = harmonic_perturbing_acceleration_itrs(position, coefficients)
    step_m = 1.0
    basis = np.eye(3)
    finite_difference = np.array(
        [
            (perturbing_potential(position + step_m * axis) - perturbing_potential(position - step_m * axis))
            / (2.0 * step_m)
            for axis in basis
        ]
    )

    np.testing.assert_allclose(analytic, finite_difference, rtol=2e-8, atol=2e-12)


def test_atmosphere_rotation_axis_is_transformed_from_itrs_to_gcrs() -> None:
    epoch_seconds = 1_704_067_200.0
    position = np.array([7_000_000.0, 200_000.0, 100_000.0])
    rotation = gcrs_to_itrs_rotation(epoch_seconds, 0.0)

    velocity = co_rotating_atmosphere_velocity_gcrs(epoch_seconds, 0.0, position)
    omega_itrs = np.array([0.0, 0.0, 7.2921150e-5])
    expected = rotation.T @ np.cross(omega_itrs, rotation @ position)

    np.testing.assert_allclose(velocity, expected, rtol=0.0, atol=1e-12)


def test_rtn_residuals_preserve_direction_signs() -> None:
    reference = np.array([[7_000_000.0, 0.0, 0.0, 0.0, 7_500.0, 0.0]])
    model = reference + np.array([[1.0, -2.0, 3.0, 0.1, 0.2, 0.3]])

    residuals = rtn_residuals(reference, model)

    np.testing.assert_allclose(residuals["radial_m"], [1.0])
    np.testing.assert_allclose(residuals["along_track_m"], [-2.0])
    np.testing.assert_allclose(residuals["cross_track_m"], [3.0])
    np.testing.assert_allclose(residuals["velocity_norm_m_s"], [np.sqrt(0.14)])


def test_spacecraft_propagate_shape_with_no_drag() -> None:
    spacecraft = Spacecraft(
        forces=ForceSettings(
            gravity_degree=2,
            gravity_order=0,
            density_model=None,
            third_body_sun=False,
            third_body_moon=False,
        ),
        gravity_coefficients_file=Path("data") / "cache" / "egm2008.gfc",
    )
    r0 = np.array([7_000_000.0, 0.0, 0.0])
    v0 = np.array([0.0, np.sqrt(MU_EARTH / np.linalg.norm(r0)), 0.0])

    times, states = spacecraft.propagate(
        np.hstack((r0, v0)),
        epoch_seconds=1_704_067_200.0,
        duration_seconds=60.0,
        step_seconds=30.0,
    )

    np.testing.assert_allclose(times, [0.0, 30.0, 60.0])
    assert states.shape == (3, 6)
    components = spacecraft.acceleration_components(np.hstack((r0, v0)), 1_704_067_200.0, 0.0)
    assert set(components) == {"earth_gravity"}
    np.testing.assert_allclose(
        spacecraft.acceleration(np.hstack((r0, v0)), 1_704_067_200.0, 0.0),
        components["earth_gravity"],
    )


def test_density_model_none_disables_drag() -> None:
    state = np.array([7_000_000.0, 0.0, 0.0, 0.0, 7_500.0, 0.0])
    spacecraft = Spacecraft(forces=ForceSettings(density_model=None))

    acceleration = drag_acceleration(
        state,
        epoch_seconds=0.0,
        t_seconds=0.0,
        parameters=spacecraft.parameters,
        density_model=None,
        space_weather_file=None,
    )

    np.testing.assert_allclose(acceleration, np.zeros(3))


def test_nrlmsise_failure_does_not_silently_switch_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(force_module, "_nrlmsise_model", None)

    with pytest.raises(RuntimeError, match="nrlmsise00 package is not installed"):
        nrlmsise_density_kg_m3(
            epoch_seconds=1_704_067_200.0,
            t_seconds=0.0,
            r_gcrs_m=np.array([7_000_000.0, 0.0, 0.0]),
            space_weather_file=None,
        )


def test_orekit_spacecraft_smoke_propagates() -> None:
    # JVM запускается отдельно: JPype на Windows иногда печатает access violation
    # во время завершения процесса уже после успешного теста.
    script = textwrap.dedent(
        """
        import numpy as np
        from propagator import ForceSettings, OrekitSpacecraft
        from propagator.constants import MU_EARTH

        spacecraft = OrekitSpacecraft(
            forces=ForceSettings(
                density_model=None,
                third_body_sun=False,
                third_body_moon=False,
            )
        )
        r0 = np.array([7_000_000.0, 0.0, 0.0])
        v0 = np.array([0.0, np.sqrt(MU_EARTH / np.linalg.norm(r0)), 0.0])
        times, states = spacecraft.propagate(
            np.hstack((r0, v0)),
            epoch_seconds=1_704_067_200.0,
            duration_seconds=60.0,
            step_seconds=30.0,
        )
        np.testing.assert_allclose(times, [0.0, 30.0, 60.0])
        assert states.shape == (3, 6)
        assert np.all(np.isfinite(states))
        print("OREKIT_SMOKE_OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OREKIT_SMOKE_OK" in result.stdout
