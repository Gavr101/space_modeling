"""ESA dSGP4: fit шести mean elements к одному VCM и перенос ковариации.

VCM J2K трактуется как Orekit EME2000; dSGP4 работает в TEME, км и км/с.
Исторический B* [1/радиус Земли] удерживается постоянным при fit и прогнозе.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re

import numpy as np

from propagator.constants import MU_EARTH
from propagator.orekit_baseline import OrekitSpacecraft, _absolute_date_from_unix, _ensure_orekit_vm
from .sgp4_errors import Sgp4FitFailure
from .sqrt_ekf import predict_root, covariance_from_root

DSGP4_FIT_POLICY = {
    'version': 2, 'default_method': 'lm', 'methods': ['lm', 'newton'],
    'lm': {'algorithm': 'scipy least_squares method=lm', 'max_nfev': 300,
           'ftol': 1e-12, 'xtol': 1e-12, 'gtol': 1e-12, 'x_scale': 'jac',
           'residual_scaling': 'r/norm(r0), v/norm(v0); initial VCM only',
           'parameters': ['logit(e)', 'argp', 'logit(i/pi)', 'M', 'log(n_rad_min)', 'RAAN'],
           'initializer': 'dsgp4 initial_guess_tle, identical to upstream Newton'},
    'newton': {'max_iter': 12, 'new_tol': 1e-9},
    'acceptance': {'maximum_position_residual_m': 1000.0,
                   'velocity_residual': 'recorded; no additional threshold',
                   'sgp4_model_error_code': 0},
    'initial_jacobian': {
        'row_scaling': 'initial TEME position/velocity norms',
        'column_scaling': 'unit Euclidean column norm after row scaling',
        'rank_tolerance': 'max(shape) * float64 eps * largest singular value',
        'required_rank': 6, 'inverse': 'scaled solve; no pseudoinverse'},
    'covariance': {'representation': 'lower triangular QR root, P=L@L.T',
                   'prediction': 'QR of (Phi@Cholesky(P0)).T',
                   'dense_export': 'derived rounded export; root is authoritative',
                   'jitter': 'none', 'eigenvalue_clipping': 'none'},
    'bstar': 'fixed historical source value; no optimization',
}


def _state_transition(j0: np.ndarray, j1: np.ndarray,
                      state_scales: np.ndarray, diagnostics: dict) -> np.ndarray:
    """Invert only a full-rank initial map, scaling units and parameters first.

    Let A=D^-1 J0 C^-1, B=D^-1 J1 C^-1, where D contains initial
    position/velocity norms and C the column norms of D^-1 J0. Then
    Phi=D (B A^-1) D^-1. The SVD rank threshold is the standard float64
    max(shape)*eps*s_max, not a fitted scientific uncertainty or damping.
    A finite solve of an effectively singular matrix is still unusable.
    """
    if j0.shape != (6, 6) or j1.shape != (6, 6) or state_scales.shape != (6,):
        raise ValueError('Invalid dSGP4 Jacobian/scaling shape')
    if not np.isfinite(state_scales).all() or np.any(state_scales <= 0):
        raise ValueError('Invalid dSGP4 state scales')
    if not np.isfinite(j0).all() or not np.isfinite(j1).all():
        raise Sgp4FitFailure('Nonfinite fitted dSGP4 state Jacobian',
                             reason_code='sgp4_nonfinite_jacobian')
    a, b = j0/state_scales[:, None], j1/state_scales[:, None]
    columns = np.linalg.norm(a, axis=0)
    # Zero columns must stay zero in the rank audit; never invent sensitivity.
    column_scale = np.where(columns > 0, columns, 1.0)
    a, b = a/column_scale, b/column_scale
    singular = np.linalg.svd(a, compute_uv=False)
    tolerance = max(a.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    diagnostics.update(initial_jacobian_scaled_singular_values=singular.tolist(),
        initial_jacobian_rank_tolerance=float(tolerance), initial_jacobian_numerical_rank=rank,
        initial_jacobian_scaled_condition=float(singular[0]/singular[-1]) if singular[-1] > 0 else float('inf'),
        initial_jacobian_state_scales_km_km_s=state_scales.tolist(),
        initial_jacobian_column_scales=columns.tolist())
    if rank != DSGP4_FIT_POLICY['initial_jacobian']['required_rank']:
        raise Sgp4FitFailure(f'Initial dSGP4 state Jacobian has numerical rank {rank}/6',
                             reason_code='sgp4_initial_jacobian_rank_deficient', diagnostics=diagnostics)
    try:
        scaled_transition = np.linalg.solve(a.T, b.T).T
    except np.linalg.LinAlgError as exc:
        raise Sgp4FitFailure(f'Singular fitted initial-state Jacobian: {exc}',
                             reason_code='sgp4_initial_jacobian_singular', diagnostics=diagnostics) from exc
    transition = scaled_transition * state_scales[:, None] / state_scales[None, :]
    if not np.isfinite(transition).all():
        raise Sgp4FitFailure('Nonfinite dSGP4 state transition',
                             reason_code='sgp4_nonfinite_transition', diagnostics=diagnostics)
    return transition


def _lm_elements(parameters: "torch.Tensor") -> "torch.Tensor":
    """Decode six LM variables into SGP4 elements (angles rad, n rad/min).

    Sigmoid/log transforms enforce 0<e<1, 0<i<pi and n>0 smoothly; no clipping
    of fitted elements. Classical angle singularities at e=0/i=0 still limit
    the method. The same map is differentiated for covariance propagation.
    """
    import torch
    return torch.stack([torch.sigmoid(parameters[0]), parameters[1],
                        np.pi * torch.sigmoid(parameters[2]), parameters[3],
                        torch.exp(parameters[4]), parameters[5]])


def _fit_lm(tle: "dsgp4.TLE", mjd: float, target: "torch.Tensor") -> tuple:
    """Fit only the epoch state with fixed B*, using MINPACK LM and autodiff.

    Residuals are dimensionless: position/velocity errors divided by the norms
    of the respective initial VCM vectors (km and km/s). These are numerical
    scales, not uncertainty estimates. Never serialize trial elements to TLE.
    """
    import dsgp4
    import torch
    from scipy.optimize import least_squares
    from dsgp4.newton_method import _propagate, initial_guess_tle
    try:
        seed = initial_guess_tle(mjd, tle)
    except ValueError as exc:
        if str(exc) != 'cannot convert float NaN to integer':
            raise
        raise Sgp4FitFailure('Nonfinite dSGP4 LM element initializer',
                             reason_code='lm_invalid_initializer') from exc
    initial = np.array([float(getattr(seed, name).detach()) for name in
                        ('_ecco', '_argpo', '_inclo', '_mo', '_no_kozai', '_nodeo')])
    if (not np.isfinite(initial).all() or not 0 < initial[0] < 1
            or not 0 < initial[2] < np.pi or initial[4] <= 0):
        raise Sgp4FitFailure('LM initializer outside smooth elliptic parameter domain',
                             reason_code='lm_invalid_initializer')
    z0 = np.array([np.log(initial[0]/(1-initial[0])), initial[1],
                   np.log(initial[2]/(np.pi-initial[2])), initial[3],
                   np.log(initial[4]), initial[5]])
    scales = torch.repeat_interleave(torch.linalg.vector_norm(target, dim=1), 3)
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError('Invalid LM initial-state residual scales')
    minutes = (mjd - dsgp4.util.from_datetime_to_mjd(seed._epoch)) * 1440.0

    def residual(z: "torch.Tensor") -> "torch.Tensor":
        elements = _lm_elements(z)
        if (not torch.isfinite(elements).all() or not 0 < float(elements[0].detach()) < 1
                or not 0 < float(elements[2].detach()) < np.pi or float(elements[4].detach()) <= 0):
            raise Sgp4FitFailure('LM trial outside finite elliptic parameter domain',
                                 reason_code='lm_invalid_trial')
        value = (_propagate(elements, seed, minutes).reshape(6) - target.reshape(6)) / scales
        if not torch.isfinite(value).all():
            raise Sgp4FitFailure('Nonfinite LM trial state', reason_code='lm_nonfinite_trial')
        return value

    def fun(z: np.ndarray) -> np.ndarray:
        return residual(torch.as_tensor(z, dtype=torch.float64)).detach().numpy()

    def jac(z: np.ndarray) -> np.ndarray:
        value = torch.autograd.functional.jacobian(
            residual, torch.as_tensor(z, dtype=torch.float64)).detach().numpy()
        if not np.isfinite(value).all():
            raise Sgp4FitFailure('Nonfinite LM fit Jacobian', reason_code='lm_nonfinite_jacobian')
        return value

    policy = DSGP4_FIT_POLICY['lm']
    result = least_squares(fun, z0, jac=jac, method='lm', loss='linear',
                           x_scale=policy['x_scale'], max_nfev=policy['max_nfev'],
                           ftol=policy['ftol'], xtol=policy['xtol'], gtol=policy['gtol'])
    diagnostics = {'method': 'lm', 'success': bool(result.success), 'status': int(result.status),
        'message': result.message, 'nfev': int(result.nfev), 'njev': int(result.njev),
        'scaled_cost': float(result.cost), 'optimality': float(result.optimality),
        'position_residual_scale_km': float(scales[0]),
        'velocity_residual_scale_km_s': float(scales[3]),
        'initial_elements': initial.tolist(), 'fitted_parameters': result.x.tolist(),
        'fitted_elements': _lm_elements(torch.as_tensor(result.x)).tolist(),
        'scaled_fit_jacobian_condition': float(np.linalg.cond(result.jac))}
    if not result.success:
        raise Sgp4FitFailure(f'LM fit did not converge: {result.message}',
                             reason_code='lm_not_converged', diagnostics=diagnostics)
    return seed, torch.as_tensor(result.x, dtype=torch.float64), diagnostics


def _newton_tle_domain_failure(exc: RuntimeError) -> dict | None:
    """Recognize an out-of-domain Newton iterate in the dSGP4 TLE writer.

    Only the exact upstream line-2 length error with an invalid finite elliptic
    element domain is recoverable. A changed formatter, arbitrary RuntimeError
    or a line-1/B* problem remains fatal. Values are diagnostic, never repaired.
    Mean motion is rad/s; its TLE field has room for at most 99.99999999 rev/day.
    """
    match = re.fullmatch(r'TLE line 2 has unexpected length \((\d+)\)', str(exc))
    if match is None:
        return None
    trace = exc.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        if (frame.f_globals.get('__name__') == 'dsgp4.tle'
                and frame.f_code.co_name == 'load_from_data'):
            data = frame.f_locals.get('data', {})
            names = ('eccentricity', 'inclination', 'mean_motion', 'raan',
                     'argument_of_perigee', 'mean_anomaly')
            if not all(name in data for name in names):
                return None
            values = {name: float(data[name]) for name in names}
            motion_rev_day = values['mean_motion'] * 43200.0 / np.pi
            valid = (np.isfinite(list(values.values())).all()
                     and 0 <= values['eccentricity'] < 1
                     and 0 <= values['inclination'] <= np.pi
                     and 0 < motion_rev_day <= 99.99999999)
            if valid:
                return None
            return {'tle_line2_length': int(match.group(1)),
                    'newton_elements': values, 'mean_motion_rev_day': motion_rev_day,
                    'element_units': {'angles': 'rad', 'mean_motion': 'rad/s',
                                      'eccentricity': 'dimensionless'},
                    'upstream_error': str(exc)}
        trace = trace.tb_next
    return None


def _frame_transform(state_si: np.ndarray, epoch_seconds: float, source: str, target: str) -> np.ndarray:
    """Преобразовать положение и скорость между EME2000 и TEME в эпохе UTC."""
    _ensure_orekit_vm()
    OrekitSpacecraft()._configure_data()
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import PVCoordinates

    frames = {"EME2000": FramesFactory.getEME2000(), "TEME": FramesFactory.getTEME()}
    vector = np.asarray(state_si, dtype=float).reshape(6)
    pv = PVCoordinates(Vector3D(*map(float, vector[:3])), Vector3D(*map(float, vector[3:])))
    transformed = frames[source].getTransformTo(frames[target], _absolute_date_from_unix(epoch_seconds)).transformPVCoordinates(pv)
    r, v = transformed.getPosition(), transformed.getVelocity()
    return np.array([r.getX(), r.getY(), r.getZ(), v.getX(), v.getY(), v.getZ()], dtype=float)


def _frame_jacobian(epoch_seconds: float, source: str, target: str) -> np.ndarray:
    """Точный линейный 6×6 оператор Orekit frame transform из образов базиса."""
    origin = _frame_transform(np.zeros(6), epoch_seconds, source, target)
    return np.column_stack([
        _frame_transform(np.eye(6)[index], epoch_seconds, source, target) - origin
        for index in range(6)
    ])


def fit_and_propagate(
    initial_state_eme2000_si: np.ndarray,
    initial_covariance_eme2000_si: np.ndarray,
    epoch_seconds: float,
    horizon_seconds: float,
    norad_id: int,
    *,
    bstar: float,
    fit_method: str = 'lm',
    diagnostics: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Вернуть dSGP4-прогноз, ковариацию и ошибки fit положения [м], скорости [м/с].

    Якобианы dSGP4 считаются PyTorch autodiff по шести mean elements. По
    теореме об обратной функции J(t) @ inv(J(0)) даёт локальную карту
    осцулирующего TEME-состояния; затем применяется frame transform.
    """
    import dsgp4
    import torch
    from dsgp4.newton_method import _propagate

    if not np.isfinite(bstar):
        raise ValueError('dSGP4 requires a finite source B* [earth_radii^-1]')
    if fit_method not in DSGP4_FIT_POLICY['methods']:
        raise ValueError(f'Unknown dSGP4 fit method: {fit_method}')
    p0 = np.asarray(initial_covariance_eme2000_si, dtype=float)
    if (p0.shape != (6, 6) or not np.isfinite(p0).all()
            or np.linalg.norm(p0-p0.T) > 64*np.finfo(float).eps*np.linalg.norm(p0)):
        raise ValueError('Invalid initial dSGP4 covariance')
    # An invalid source covariance is fatal, never a local model refusal.
    initial_root = np.linalg.cholesky(p0)

    epoch = datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc).replace(tzinfo=None)
    mjd = dsgp4.util.from_datetime_to_mjd(epoch)
    teme_si = _frame_transform(initial_state_eme2000_si, epoch_seconds, "EME2000", "TEME")
    a, e, inclination, raan, argp, mean_anomaly = dsgp4.util.from_cartesian_to_keplerian(
        teme_si[:3], teme_si[3:], MU_EARTH,
    )
    if not np.all(np.isfinite([a, e, inclination, raan, argp, mean_anomaly])):
        raise Sgp4FitFailure('Nonfinite classical-element initializer (dSGP4 singular/turning-point orbit)')
    if a <= 0 or not 0 <= e < 1:
        raise Sgp4FitFailure("dSGP4 requires a bound elliptic initial orbit.")
    tle = dsgp4.TLE({
        "satellite_catalog_number": int(norad_id), "classification": "U",
        "international_designator": "00000A", "epoch_year": epoch.year,
        "epoch_days": dsgp4.util.from_datetime_to_fractional_day(epoch),
        "ephemeris_type": 0, "element_number": 1, "revolution_number_at_epoch": 0,
        "mean_motion": float(np.sqrt(MU_EARTH / a**3)),
        "mean_motion_first_derivative": 0.0, "mean_motion_second_derivative": 0.0,
        "eccentricity": float(e), "inclination": float(inclination),
        "argument_of_perigee": float(argp), "raan": float(raan),
        "mean_anomaly": float(mean_anomaly), "b_star": float(bstar),
    })
    target = torch.as_tensor(teme_si.reshape(2, 3) / 1_000.0, dtype=torch.float64)
    if fit_method == 'lm':
        fitted, elements, fit_info = _fit_lm(tle, mjd, target)
    else:
        try:
            fitted, elements = dsgp4.newton_method(
                tle, mjd, **DSGP4_FIT_POLICY['newton'], target_state=target,
            )
        except np.linalg.LinAlgError as exc:
            raise Sgp4FitFailure(f'Singular Newton element-fit Jacobian: {exc}') from exc
        except ValueError as exc:
            if str(exc) != 'cannot convert float NaN to integer':
                raise
            raise Sgp4FitFailure('Nonfinite Newton element initializer in dSGP4') from exc
        except RuntimeError as exc:
            failure_info = _newton_tle_domain_failure(exc)
            if failure_info is None:
                raise
            raise Sgp4FitFailure(
                f'Newton fit left the elliptic/TLE element domain: {exc}',
                reason_code='newton_tle_out_of_range', diagnostics=failure_info,
            ) from exc
        fit_info = {'method': 'newton'}
    if diagnostics is not None:
        diagnostics.update(fit_info)
    x = elements.detach().clone().to(dtype=torch.float64).requires_grad_(True)
    if float(fitted._bstar.detach()) != float(bstar):
        raise RuntimeError('Element fit changed the fixed historical B*')
    t0 = (mjd - dsgp4.util.from_datetime_to_mjd(fitted._epoch)) * 1440.0
    t1 = t0 + float(horizon_seconds) / 60.0

    def state_at(minutes: float, y: "torch.Tensor") -> "torch.Tensor":
        value = _propagate(_lm_elements(y) if fit_method == 'lm' else y, fitted, minutes).reshape(6)
        code = int(fitted._error.detach())
        if code != DSGP4_FIT_POLICY['acceptance']['sgp4_model_error_code']:
            raise Sgp4FitFailure(f'dSGP4 model error {code} at t={minutes:.9g} min',
                                 reason_code='sgp4_model_error',
                                 diagnostics={'sgp4_error_code': code, 'minutes_since_tle': minutes})
        return value

    initial_km = state_at(t0, x).detach().numpy()
    final_km = state_at(t1, x).detach().numpy()
    initial_fit_error_m = float(np.linalg.norm(initial_km[:3] - teme_si[:3] / 1_000.0) * 1_000.0)
    initial_fit_error_m_s = float(np.linalg.norm(initial_km[3:] - teme_si[3:] / 1_000.0) * 1_000.0)
    fit_info.update(position_residual_m=initial_fit_error_m, velocity_residual_m_s=initial_fit_error_m_s)
    if diagnostics is not None:
        diagnostics.update(fit_info)
    if not np.all(np.isfinite(initial_km)) or not np.all(np.isfinite(final_km)) or initial_fit_error_m > DSGP4_FIT_POLICY['acceptance']['maximum_position_residual_m']:
        raise Sgp4FitFailure(f"dSGP4 fit failed: initial residual {initial_fit_error_m:.3f} m")
    j0 = torch.autograd.functional.jacobian(lambda y: state_at(t0, y), x).detach().numpy()
    j1 = torch.autograd.functional.jacobian(lambda y: state_at(t1, y), x).detach().numpy()
    # SGP4 outputs km, km/s. Scale both states by the same initial norms.
    jacobian_info = {}
    transition_teme = _state_transition(j0, j1,
        np.repeat(np.linalg.norm(teme_si.reshape(2, 3)/1000., axis=1), 3), jacobian_info)
    if diagnostics is not None:
        diagnostics.update(jacobian_info)
    frame_in = _frame_jacobian(epoch_seconds, "EME2000", "TEME")
    frame_out = _frame_jacobian(epoch_seconds + horizon_seconds, "TEME", "EME2000")
    transition = frame_out @ transition_teme @ frame_in
    if diagnostics is not None:
        diagnostics.update(initial_state_jacobian_condition=float(np.linalg.cond(j0)),
                           forecast_state_jacobian_condition=float(np.linalg.cond(j1)),
                           state_transition_eme2000_si=transition.tolist())
    # Invalid input covariance is a data/configuration error, outside the local
    # dSGP4 propagation failure scope. Keep the factor authoritative afterward.
    try:
        covariance_root = predict_root(initial_root, transition)
        covariance = covariance_from_root(covariance_root)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise Sgp4FitFailure(f'Unusable dSGP4 covariance factor: {exc}',
                             reason_code='sgp4_covariance_factor_failure', diagnostics=jacobian_info) from exc
    if diagnostics is not None:
        diagnostics.update(covariance_root_eme2000_si=covariance_root.tolist(),
                           covariance_root_condition=float(np.linalg.cond(covariance_root)))
    forecast_si = _frame_transform(final_km * 1_000.0, epoch_seconds + horizon_seconds, "TEME", "EME2000")
    return forecast_si, covariance, initial_fit_error_m, initial_fit_error_m_s
