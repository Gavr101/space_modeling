"""Полноточный подбор SGP4 к одному VCM, с фиксированным историческим B*."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .settings import DataPaths, Sgp4FitSettings
from .propagation import time_grid, validate_state
from .runtime import absolute_date, configure_data, transform_state
from ._lm import fit_state, initialize, propagate_raw, independent_state
from .errors import Sgp4FitFailure


@dataclass
class Sgp4Spacecraft:
    fit: Sgp4FitSettings
    paths: DataPaths = field(default_factory=DataPaths)
    inertial_frame: str = 'EME2000'
    diagnostics: dict = field(default_factory=dict, init=False)

    def propagate(self, initial_state: np.ndarray, *, epoch_seconds: float,
                  duration_seconds: float, step_seconds: float = 60.,
                  output_times_seconds: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Orekit seed + equinoctial TRF, then full-precision dSGP4/WGS-84.

        SI input/output; only the initial state enters the fit. The element
        epoch is the initial VCM epoch, tsince is relative elapsed SI time.
        Both initial thresholds are checked before any future propagation.
        """
        self.diagnostics = {}
        state = validate_state(initial_state, epoch_seconds)
        times = time_grid(duration_seconds, step_seconds, output_times_seconds)
        configure_data(self.paths)
        date = absolute_date(epoch_seconds)
        teme = transform_state(state, date, self.inertial_frame, 'TEME')
        record, info = fit_state(teme, epoch_seconds=epoch_seconds, date=date, policy=self.fit)
        self.diagnostics = info
        satellite = initialize(record)
        initial = transform_state(propagate_raw(satellite, 0.) * 1000., date, 'TEME', self.inertial_frame)
        independent = transform_state(independent_state(record, epoch_seconds) * 1000., date,
                                      'TEME', self.inertial_frame)
        dr = float(np.linalg.norm(initial[:3] - state[:3]))
        dv = float(np.linalg.norm(initial[3:] - state[3:]))
        ir = float(np.linalg.norm(independent[:3] - state[:3]))
        iv = float(np.linalg.norm(independent[3:] - state[3:]))
        self.diagnostics.update(position_residual_m=dr, velocity_residual_m_s=dv,
                                independent_position_residual_m=ir, independent_velocity_residual_m_s=iv,
                                independent_initial_checks=2)
        self.diagnostics['sgp4_calls'] += 2  # initialization + explicit initial state
        self.diagnostics['forecast_kernel_calls'] = 2
        if (max(dr, ir) > self.fit.position_threshold_m
                or max(dv, iv) > self.fit.velocity_threshold_m_s):
            raise Sgp4FitFailure('Initial inertial-frame residual exceeds threshold',
                reason_code='initial_residual_exceeds_threshold', diagnostics=self.diagnostics)
        if record.bstar != self.fit.bstar or float(satellite._bstar) != self.fit.bstar:
            raise RuntimeError('SGP4 changed fixed historical B*')
        result = np.empty((len(times), 6))
        result[0] = initial
        for j, elapsed in enumerate(times[1:], 1):
            self.diagnostics['sgp4_calls'] += 1
            self.diagnostics['forecast_kernel_calls'] += 1
            try:
                value = propagate_raw(satellite, float(elapsed) / 60.) * 1000.
            except Sgp4FitFailure as exc:
                raise Sgp4FitFailure(str(exc), reason_code=exc.reason_code,
                    diagnostics={**self.diagnostics, **exc.diagnostics, 'time_seconds': float(elapsed)}) from exc
            result[j] = transform_state(value, date.shiftedBy(float(elapsed)), 'TEME', self.inertial_frame)
        return times, result
