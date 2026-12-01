"""Inverse SGP4 in nonsingular equinoctial coordinates, without TLE formatting.

The module name is retained as part of the dSGP4 scientific fingerprint.
Orekit supplies seeds; all final refinement uses dSGP4/WGS-84. Equinoctial
definitions are standard celestial mechanics, also used by TLE Tailor.
No external fitting code is vendored.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable
import numpy as np
from .errors import Sgp4FitFailure

SCENARIO = 'fit_lm'  # Historical checkpoint name; the public launch stays unchanged.
FIT_PROTOCOL = 'full-precision-equinoctial-trf-v1'
ELEMENT_UNITS = {'angles': 'rad', 'mean_motion': 'rad/min', 'bstar': '1/earth_radius',
                 'eccentricity': '1', 'mean_motion_first_derivative': 'rad/min^2',
                 'mean_motion_second_derivative': 'rad/min^3',
                 'epoch': 'UTC Julian date, day + fraction'}


def utc_jd(epoch_seconds: float) -> tuple[float, float]:
    """Split calendar UTC JD at the public API's microsecond resolution."""
    dt = datetime.fromtimestamp(float(epoch_seconds), timezone.utc)
    day = float(dt.toordinal() + 1721424.5)
    fraction = ((dt.hour * 3600 + dt.minute * 60 + dt.second)
                + dt.microsecond / 1e6) / 86400.
    return day, fraction


@dataclass(frozen=True)
class MeanElements:
    """Lossless numerical interchange, not a formatted two-line TLE."""
    elements: tuple[float, float, float, float, float, float]  # e, omega, i, M, n, Omega
    epoch_jd_day: float
    epoch_jd_fraction: float
    epoch_utc: str
    bstar: float
    norad_id: int
    ndot: float = 0.
    nddot: float = 0.
    gravity_constants: str = 'wgs-84'

    @property
    def sgp4_epoch(self) -> float:
        # Only the kernel requires a single double: days since 1949-12-31.
        # Never recover calendar times or tsince from this reduced precision.
        return (self.epoch_jd_day - 2433281.5) + self.epoch_jd_fraction

    def to_dict(self) -> dict:
        return {'format': FIT_PROTOCOL, 'frame': 'TEME', **asdict(self), 'units': dict(ELEMENT_UNITS)}

    @classmethod
    def from_dict(cls, value: dict) -> 'MeanElements':
        if (value.get('format') != FIT_PROTOCOL or value.get('units') != ELEMENT_UNITS
                or value.get('frame') != 'TEME'):
            raise ValueError('Incompatible full-precision SGP4 record')
        args = {name: value[name] for name in cls.__dataclass_fields__}
        args['elements'] = tuple(args['elements'])
        record = cls(**args)
        if (record.gravity_constants != 'wgs-84' or record.ndot != 0. or record.nddot != 0.
                or not np.isfinite([*record.elements, record.epoch_jd_day,
                                   record.epoch_jd_fraction, record.bstar]).all()
                or not 0 <= record.epoch_jd_fraction < 1):
            raise ValueError('Invalid full-precision SGP4 record')
        _validate_elements(record.elements)
        return record


def _validate_elements(elements) -> None:
    e, _, inc, _, motion, _ = elements
    if (not np.isfinite(elements).all() or not 0 <= e < 1
            or not 0 <= inc <= np.pi or motion <= 0):
        raise Sgp4FitFailure('Outside elliptic SGP4 domain', reason_code='invalid_trial')


def initialize(record: MeanElements):
    """Direct doubles -> sgp4init, bypassing TLE(dict)'s text roundtrip.

    The kernel requires isinstance(TLE). Allocate that type without its text
    constructor and let sgp4init populate all kernel fields. Independent tests
    cover this deliberately small bridge to the pinned dSGP4 implementation.
    """
    import torch
    from dsgp4 import TLE
    from dsgp4.sgp4init import sgp4init
    from dsgp4.util import get_gravity_constants
    _validate_elements(record.elements)
    torch.set_default_dtype(torch.float64)
    satellite = TLE.__new__(TLE)
    satellite._data = {'satellite_catalog_number': record.norad_id}
    e, argp, inc, mean, motion, node = record.elements
    values = [torch.tensor(v, dtype=torch.float64) for v in
              (record.bstar, record.ndot, record.nddot, e, argp, inc, mean, motion, node)]
    with torch.no_grad():
        sgp4init(get_gravity_constants(record.gravity_constants), 'i', record.norad_id,
                 torch.tensor(record.sgp4_epoch, dtype=torch.float64), *values, satellite)
    return satellite


def propagate_raw(satellite, minutes: float) -> np.ndarray:
    """One TEME kernel evaluation, km and km/s."""
    import torch
    from dsgp4.sgp4 import sgp4
    with torch.no_grad():
        value = sgp4(satellite, torch.tensor([[minutes]], dtype=torch.float64))
        value = value.detach().numpy().reshape(6)
    code = int(satellite._error)
    if code or not np.isfinite(value).all():
        raise Sgp4FitFailure(f'SGP4 error {code} at {minutes} min',
            reason_code='sgp4_model_error', diagnostics={'sgp4_error_code': code, 'tsince_minutes': minutes})
    return value


def independent_state(record: MeanElements, epoch_seconds: float, elapsed_seconds: float = 0.) -> np.ndarray:
    """Independent SGP4 + calendar conversion, TEME km and km/s.

    Offset uses the saved split epoch, never Satrec's single-double epoch.
    elapsed_seconds is SI elapsed time, also across a UTC leap second.
    """
    from sgp4.api import Satrec, WGS84, jday
    dt = datetime.fromtimestamp(float(epoch_seconds), timezone.utc)
    jd, fraction = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                        dt.second + dt.microsecond / 1e6)
    minutes = (((jd - record.epoch_jd_day) + (fraction - record.epoch_jd_fraction))
               * 1440. + elapsed_seconds / 60.)
    e, argp, inc, mean, motion, node = record.elements
    sat = Satrec()
    sat.sgp4init(WGS84, 'i', record.norad_id, record.sgp4_epoch,
                record.bstar, record.ndot, record.nddot, e, argp, inc, mean, motion, node)
    code, r, v = sat.sgp4_tsince(minutes)
    state = np.r_[r, v]
    if code or not np.isfinite(state).all():
        raise Sgp4FitFailure(f'Independent SGP4 error {code}', reason_code='independent_sgp4_error',
                             diagnostics={'independent_error_code': code})
    return state


def encode(elements, chart: int) -> np.ndarray:
    e, omega, inc, mean, motion, node = elements
    varpi = omega + chart * node
    rho = np.tan(inc / 2.) if chart == 1 else np.tan((np.pi - inc) / 2.)
    return np.array([np.log(motion), e * np.cos(varpi), e * np.sin(varpi),
                     rho * np.cos(node), rho * np.sin(node), mean + varpi])


def decode(z: np.ndarray, chart: int) -> tuple:
    log_motion, k, h, q, p, longitude = z
    e = np.hypot(k, h)
    # atan2(0,0)=0 chooses an angle convention, never an eccentricity floor.
    varpi, node = np.arctan2(h, k), np.arctan2(p, q)
    angle = 2. * np.arctan(np.hypot(p, q))
    inc = angle if chart == 1 else np.pi - angle
    with np.errstate(over='ignore', invalid='ignore'):
        motion = np.exp(log_motion)
    values = (float(e), float(varpi - chart * node), float(inc),
              float(longitude - varpi), float(motion), float(node))
    _validate_elements(values)
    return values


def _seeds(target_si: np.ndarray, date, bstar: float, norad: int, max_iterations: int):
    """Lazy deterministic seeds; WGS-72 output is always refined in WGS-84."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.utils import PVCoordinates
    from org.orekit.orbits import CartesianOrbit, KeplerianOrbit
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
    from org.orekit.propagation.analytical.tle.generation import (
        FixedPointTleGenerationAlgorithm, LeastSquaresTleGenerationAlgorithm)
    from .runtime import get_frame
    from dsgp4.util import get_gravity_constants
    pv = PVCoordinates(Vector3D(*map(float, target_si[:3])), Vector3D(*map(float, target_si[3:])))
    orbit = CartesianOrbit(pv, get_frame('TEME'), date, TLEPropagator.getMU())
    if not np.isfinite(orbit.getA()) or orbit.getA() <= 0 or orbit.getE() >= 1:
        raise Sgp4FitFailure('Nonelliptic initial state', reason_code='invalid_initializer')
    template = TLE(norad, 'U', 2000, 1, 'A', 0, 1, date, orbit.getKeplerianMeanMotion(),
                   0., 0., .001, 1., 0., 0., 0., 0, bstar)
    for name, factory in [('orekit_fixed_point', FixedPointTleGenerationAlgorithm),
                          ('orekit_least_squares', lambda: LeastSquaresTleGenerationAlgorithm(max_iterations))]:
        try:
            tle = factory().generate(SpacecraftState(orbit), template)
            yield name, (tle.getE(), tle.getPerigeeArgument(), tle.getI(), tle.getMeanAnomaly(),
                         tle.getMeanMotion() * 60., tle.getRaan()), None
        except Exception as exc:
            yield name, None, str(exc)
    mu = float(get_gravity_constants('wgs-84')[1]) * 1e9
    kepler = KeplerianOrbit(pv, get_frame('TEME'), date, mu)
    yield 'osculating_wgs84', (kepler.getE(), kepler.getPerigeeArgument(), kepler.getI(),
        kepler.getMeanAnomaly(), kepler.getKeplerianMeanMotion() * 60.,
        kepler.getRightAscensionOfAscendingNode()), None


def numerical_jacobian(fun: Callable, z: np.ndarray) -> np.ndarray:
    """Three-point differences with bounded step reductions at model boundaries."""
    center = fun(z)
    if not np.isfinite(center).all():
        raise Sgp4FitFailure('Invalid Jacobian center', reason_code='invalid_jacobian')
    jac = np.empty((6, 6))
    for j in range(6):
        # Small plane components need a small absolute step: a unit-scaled
        # difference can cross the pole or a deep-space inclination branch.
        scale = max(1e-3, np.hypot(z[3], z[4])) if j in (3, 4) else max(1., abs(z[j]))
        step = np.cbrt(np.finfo(float).eps) * scale
        for _ in range(20):
            delta = np.zeros(6); delta[j] = step
            plus, minus = fun(z + delta), fun(z - delta)
            if np.isfinite(plus).all() and np.isfinite(minus).all():
                jac[:, j] = (plus - minus) / (2. * step)
                break
            step *= .5
        else:
            raise Sgp4FitFailure('No valid finite difference', reason_code='invalid_jacobian',
                                 diagnostics={'jacobian_column': j})
    if not np.isfinite(jac).all():
        raise Sgp4FitFailure('Nonfinite Jacobian', reason_code='invalid_jacobian')
    return jac


def fit_state(target_si: np.ndarray, *, epoch_seconds: float, date, policy) -> tuple[MeanElements, dict]:
    """One initial state, fixed B*, independent strict acceptance, full audit."""
    from scipy.optimize import least_squares
    day, fraction = utc_jd(epoch_seconds)
    utc = datetime.fromtimestamp(float(epoch_seconds), timezone.utc).isoformat(timespec='microseconds')
    target = np.asarray(target_si, dtype=float) / 1000.
    scales = np.repeat([np.linalg.norm(target[:3]), np.linalg.norm(target[3:])], 3)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise Sgp4FitFailure('Invalid state scales', reason_code='invalid_initializer')
    chart = 1 if np.cross(target[:3], target[3:])[2] >= 0 else -1
    attempts = []; total_calls = 0; best = None

    def record_for(elements):
        return MeanElements(tuple(map(float, elements)), day, fraction, utc,
                            float(policy.bstar), int(policy.norad_id))

    for seed_name, initial, seed_error in _seeds(target_si, date, policy.bstar, policy.norad_id, policy.max_nfev):
        attempt = {'seed': seed_name, 'success': False, 'sgp4_calls': 0, 'model_evaluations': 0,
                   'invalid_trials': 0, 'iterations': 0}
        attempts.append(attempt)
        if seed_error:
            attempt.update(reason_code='invalid_initializer', message=seed_error)
            continue
        try:
            # JPype's JDouble can be pickled in a JVM-enabled process, but
            # cannot be unpickled by our JVM-free parent. Normalize at the
            # Orekit boundary so diagnostics contain ordinary Python doubles.
            initial = tuple(map(float, initial))
            _validate_elements(initial)
            z0 = encode(initial, chart)
            attempt['initial_elements'] = list(initial)

            def residual(z):
                nonlocal total_calls, best
                try:
                    record = record_for(decode(z, chart))
                    # sgp4init evaluates the kernel at zero once; the explicit
                    # call returns the Cartesian state. Count both, including
                    # every finite-difference probe.
                    total_calls += 2; attempt['sgp4_calls'] += 2
                    attempt['model_evaluations'] += 1
                    actual = propagate_raw(initialize(record), 0.)
                    difference = actual - target
                    dr, dv = np.linalg.norm(difference[:3]) * 1000., np.linalg.norm(difference[3:]) * 1000.
                    score = max(dr / policy.position_threshold_m, dv / policy.velocity_threshold_m_s)
                    if best is None or score < best['score']:
                        best = dict(position_residual_m=float(dr), velocity_residual_m_s=float(dv),
                            score=float(score), elements=list(record.elements), seed=seed_name)
                    return difference / scales
                except Sgp4FitFailure as exc:
                    attempt['invalid_trials'] += 1
                    attempt['last_invalid_trial'] = {'reason_code': exc.reason_code, **exc.diagnostics}
                    # TRF rejects nonfinite trial residuals and reduces its
                    # trust region. Unlike the old LM, do not abort the fit.
                    return np.full(6, np.nan)

            def callback(x):
                attempt['iterations'] += 1

            result = least_squares(residual, z0, jac=lambda z: numerical_jacobian(residual, z),
                method='trf', tr_solver='exact', loss='linear', x_scale='jac',
                max_nfev=policy.max_nfev, ftol=policy.ftol, xtol=policy.xtol, gtol=policy.gtol,
                callback=callback)
            # Accept the optimizer point, never a finite-difference probe.
            final_record = record_for(decode(result.x, chart))
            final = propagate_raw(initialize(final_record), 0.)
            total_calls += 2; attempt['sgp4_calls'] += 2
            attempt['model_evaluations'] += 1
            independent = independent_state(final_record, epoch_seconds)
            dr, dv = [float(np.linalg.norm((final - target)[sl]) * 1000.)
                      for sl in (slice(0, 3), slice(3, 6))]
            ir, iv = [float(np.linalg.norm((independent - target)[sl]) * 1000.)
                      for sl in (slice(0, 3), slice(3, 6))]
            singular = np.linalg.svd(result.jac, compute_uv=False)
            rank = int(np.sum(singular > singular[0] * 6 * np.finfo(float).eps))
            attempt.update(nfev=int(result.nfev), njev=int(result.njev), optimizer_success=bool(result.success),
                optimizer_status=int(result.status), message=result.message, rank=rank,
                singular_values=singular.tolist(), scaled_fit_jacobian_condition=float(np.linalg.cond(result.jac)),
                position_residual_m=dr, velocity_residual_m_s=dv,
                independent_position_residual_m=ir, independent_velocity_residual_m_s=iv)
            if (max(dr, ir) <= policy.position_threshold_m
                    and max(dv, iv) <= policy.velocity_threshold_m_s):
                attempt['success'] = True
                info = dict(method='equinoctial_trf', scenario=SCENARIO, success=True,
                    protocol=FIT_PROTOCOL, chart=chart, seed=seed_name, attempts=attempts,
                    sgp4_calls=total_calls, fit_sgp4_calls=total_calls,
                    model_evaluations=sum(a['model_evaluations'] for a in attempts),
                    nfev=sum(a.get('nfev', 0) for a in attempts),
                    iterations=sum(a['iterations'] for a in attempts),
                    position_residual_m=dr, velocity_residual_m_s=dv,
                    independent_position_residual_m=ir, independent_velocity_residual_m_s=iv,
                    scaled_fit_jacobian_condition=attempt['scaled_fit_jacobian_condition'],
                    rank=rank, full_precision_tle=final_record.to_dict(), elements=list(final_record.elements),
                    independent_initial_checks=1,
                    bstar=float(policy.bstar), ndot=0., nddot=0., gravity_constants='wgs-84')
                print(f'  dSGP4 NORAD={policy.norad_id}: {seed_name}; iterations={info["iterations"]}; '
                      f'dr={dr:.3g} m; dv={dv:.3g} m/s; SGP4={total_calls}', flush=True)
                return final_record, info
            attempt['reason_code'] = 'initial_residual_exceeds_threshold'
        except (Sgp4FitFailure, ValueError, np.linalg.LinAlgError) as exc:
            attempt.update(reason_code=getattr(exc, 'reason_code', 'optimizer_failure'), message=str(exc))
        print(f'  dSGP4 NORAD={policy.norad_id}: {seed_name}; '
              f'rejected={attempt.get("reason_code")}', flush=True)
    info = dict(method='equinoctial_trf', scenario=SCENARIO, protocol=FIT_PROTOCOL, success=False, chart=chart,
                attempts=attempts, sgp4_calls=total_calls, best_candidate=best)
    raise Sgp4FitFailure('No seed met both independent initial-state thresholds',
                         reason_code='initial_fit_failed', diagnostics=info)


