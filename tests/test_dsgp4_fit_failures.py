"""A diverging TLE fit is local; unknown runtime/formatter errors stay fatal."""
import numpy as np
import pytest

from orekit_vcm.dsgp4_backend import fit_and_propagate, _newton_tle_domain_failure, _state_transition
from orekit_vcm.sgp4_errors import Sgp4FitFailure


STATE = np.array([7e6, 1e5, 2e5, -100., 7500., 300.])


def test_real_upstream_out_of_range_tle_is_a_fit_failure(monkeypatch):
    import dsgp4
    import orekit_vcm.dsgp4_backend as backend
    monkeypatch.setattr(backend, '_frame_transform', lambda state, *args: state)
    def diverging_newton(tle, *args, **kwargs):
        data = dict(tle._data)
        data.update(eccentricity=1.00000002, mean_motion=140363293.26995108)
        return dsgp4.TLE(data)
    monkeypatch.setattr(dsgp4, 'newton_method', diverging_newton)
    with pytest.raises(Sgp4FitFailure) as caught:
        fit_and_propagate(STATE, np.eye(6), 1700000000., 60., 32263, bstar=.00019067, fit_method='newton')
    failure = caught.value
    assert failure.reason_code == 'newton_tle_out_of_range'
    assert failure.diagnostics['tle_line2_length'] > 69
    assert failure.diagnostics['newton_elements']['eccentricity'] > 1
    assert failure.diagnostics['mean_motion_rev_day'] > 99.99999999
    assert failure.diagnostics['element_units']['mean_motion'] == 'rad/s'


@pytest.mark.parametrize('message', [
    'Unexpected tensor/worker failure',
    'TLE line 1 has unexpected length (81)',
    'TLE line 2 has unexpected length (81)',
])
def test_unknown_runtime_error_is_not_swallowed(monkeypatch, message):
    import dsgp4
    import orekit_vcm.dsgp4_backend as backend
    monkeypatch.setattr(backend, '_frame_transform', lambda state, *args: state)
    def failed_newton(*args, **kwargs):
        raise RuntimeError(message)
    monkeypatch.setattr(dsgp4, 'newton_method', failed_newton)
    with pytest.raises(RuntimeError, match='TLE|Unexpected'):
        fit_and_propagate(STATE, np.eye(6), 1700000000., 60., 32263, bstar=.00019067, fit_method='newton')


def test_valid_elements_with_formatter_error_remain_fatal():
    scope = {'__name__': 'dsgp4.tle'}
    exec("def load_from_data():\n"
         "    data = dict(eccentricity=.01, inclination=1., mean_motion=.001,\n"
         "                raan=1., argument_of_perigee=1., mean_anomaly=1.)\n"
         "    raise RuntimeError('TLE line 2 has unexpected length (81)')\n", scope)
    try:
        scope['load_from_data']()
    except RuntimeError as exc:
        assert _newton_tle_domain_failure(exc) is None


def test_scaled_solve_preserves_full_rank_transition():
    rng = np.random.default_rng(2431)
    # Strongly different state units and element sensitivities must not imply
    # rank loss by themselves; audit the dimensionless normalized matrix.
    q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    scales = np.repeat([8000., 7.], 3)
    columns = np.geomspace(1e-10, 1e8, 6)
    j0 = scales[:, None]*q*columns
    phi = rng.normal(size=(6, 6))
    info = {}
    actual = _state_transition(j0, phi@j0, scales, info)
    assert info['initial_jacobian_numerical_rank'] == 6
    np.testing.assert_allclose(actual, phi, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('last_column', [0., 1e-20])
def test_rank_deficient_finite_initial_map_is_local_failure(last_column):
    j0 = np.eye(6)
    j0[:, -1] = j0[:, 0]
    j0[-1, -1] = last_column
    # With 1e-20 numpy.solve returns a finite huge inverse, but the map has
    # only five numerically independent directions. No pseudoinverse allowed.
    with pytest.raises(Sgp4FitFailure) as caught:
        _state_transition(j0, np.eye(6), np.ones(6), {})
    assert caught.value.reason_code == 'sgp4_initial_jacobian_rank_deficient'
    info = caught.value.diagnostics
    assert info['initial_jacobian_numerical_rank'] == 5
    assert info['initial_jacobian_scaled_singular_values'][-1] <= info['initial_jacobian_rank_tolerance']


@pytest.mark.parametrize('covariance', [np.zeros((6, 6)), np.eye(5), np.full((6, 6), np.nan)])
def test_invalid_input_covariance_is_not_a_local_failure(covariance):
    with pytest.raises((ValueError, np.linalg.LinAlgError)) as caught:
        fit_and_propagate(STATE, covariance, 1700000000., 60., 32263, bstar=.00019067)
    assert not isinstance(caught.value, Sgp4FitFailure)
