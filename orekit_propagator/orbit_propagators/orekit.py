"""Численный Orekit с проверкой сил до единственного интегрирования старта."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np
from .settings import (DataPaths, ForceSettings, IntegratorSettings, MU_EARTH,
                       R_EARTH, SpacecraftParameters, SpaceWeather)
from .propagation import time_grid, validate_state
from .runtime import absolute_date, configure_data, get_frame
from ._orekit_forces import ForceBuilder


@dataclass
class OrekitSpacecraft(ForceBuilder):
    parameters: SpacecraftParameters = field(default_factory=SpacecraftParameters)
    forces: ForceSettings = field(default_factory=ForceSettings)
    integrator: IntegratorSettings = field(default_factory=IntegratorSettings)
    paths: DataPaths = field(default_factory=DataPaths)
    space_weather: SpaceWeather | None = None
    inertial_frame: str = 'EME2000'
    capability_warnings: list[str] = field(default_factory=list, init=False)
    active_force_models: list[str] = field(default_factory=list, init=False)
    diagnostics: dict = field(default_factory=dict, init=False)

    @property
    def vcm_space_weather(self) -> tuple[float, float, float] | None:
        w = self.space_weather
        return None if w is None else (w.f10, w.average_f10, w.average_ap)

    def _verify_forces(self, propagator) -> None:
        models = list(propagator.getAllForceModels())
        self.active_force_models = [str(m.getClass().getSimpleName()) for m in models]
        expected = Counter(HolmesFeatherstoneAttractionModel=1, NewtonianAttraction=1)
        expected['ThirdBodyAttraction'] = int(self.forces.third_body_sun) + int(self.forces.third_body_moon)
        for flag, name in [('density_model','DragForce'), ('solar_radiation_pressure','SolarRadiationPressure'),
                           ('earth_radiation_model','KnockeRediffusedForceModel'), ('tide_model','SolidTides'),
                           ('ocean_tides','OceanTides'), ('relativity','Relativity')]:
            expected[name] = int(bool(getattr(self.forces, flag)))
        if Counter(self.active_force_models) != +expected or self.capability_warnings:
            raise RuntimeError(f'Invalid forces: actual={self.active_force_models}, expected={dict(+expected)}, warnings={self.capability_warnings}')
        from org.orekit.forces.gravity.potential import GravityFieldFactory
        p = GravityFieldFactory.getNormalizedProvider(self.forces.gravity_degree, self.forces.gravity_order)
        if (p.getMaxDegree(), p.getMaxOrder()) != (self.forces.gravity_degree, self.forces.gravity_order):
            raise RuntimeError('Gravity truncation mismatch')
        # Audit body identities in addition to number of third-body models.
        bodies = sorted(str(m.getBodyName()) for m in models
                        if str(m.getClass().getSimpleName()) == 'ThirdBodyAttraction')
        expected_bodies = sorted((['Sun'] if self.forces.third_body_sun else [])
                                 + (['Moon'] if self.forces.third_body_moon else []))
        if bodies != expected_bodies:
            raise RuntimeError(f'Third-body mismatch: {bodies}')
        self.diagnostics = dict(active_force_models=self.active_force_models, third_bodies=bodies,
            gravity_degree=int(p.getMaxDegree()), gravity_order=int(p.getMaxOrder()),
            ocean_tides_degree_order=[6,6] if self.forces.ocean_tides else None,
            knocke_resolution_degrees=15 if self.forces.earth_radiation_model else None,
            iers='IERS_2010', simple_eop=True, atmosphere=self.forces.density_model,
            atmosphere_parameters={'rho0_kg_m3':1.225,'h0_m':0.,'scale_height_m':8500.}
                if self.forces.density_model == 'exp' else None)

    def propagate(self, initial_state: np.ndarray, *, epoch_seconds: float,
                  duration_seconds: float, step_seconds: float = 60.,
                  output_times_seconds: np.ndarray | None = None,
                  record_segment_timing: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Прогноз r [м], v [м/с]; времена — физические секунды от UTC эпохи.

        Один Dormand–Prince 8(5,3) до последней эпохи с плотным выводом.
        Допуск положения задаёт локальный контроль, не гарантированную ошибку орбиты.
        """
        state = validate_state(initial_state, epoch_seconds)
        times = time_grid(duration_seconds, step_seconds, output_times_seconds)
        if self.inertial_frame not in ('EME2000', 'GCRF'):
            raise ValueError('Numerical integration requires EME2000 or GCRF')
        if self.forces.density_model == 'nrlmsise00' and self.space_weather is None:
            raise ValueError('Explicit frozen initial VCM weather required for NRLMSISE00')
        configure_data(self.paths)
        from org.hipparchus.geometry.euclidean.threed import Vector3D
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.bodies import OneAxisEllipsoid
        from org.orekit.frames import FramesFactory
        from org.orekit.orbits import CartesianOrbit
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.numerical import NumericalPropagator
        from org.orekit.utils import PVCoordinates, IERSConventions
        frame = get_frame(self.inertial_frame)
        body = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        earth = OneAxisEllipsoid(R_EARTH, 1/298.257223563, body)
        date = absolute_date(epoch_seconds)
        orbit = CartesianOrbit(PVCoordinates(Vector3D(*map(float,state[:3])),
                               Vector3D(*map(float,state[3:]))), frame, date, MU_EARTH)
        tol = NumericalPropagator.tolerances(self.integrator.position_tolerance_m, orbit, orbit.getType())
        integrator = DormandPrince853Integrator(self.integrator.min_step_seconds,
                         self.integrator.max_step_seconds, tol[0], tol[1])
        prop = NumericalPropagator(integrator)
        prop.setOrbitType(orbit.getType())
        prop.setInitialState(SpacecraftState(orbit, self.parameters.mass_kg))
        self.capability_warnings.clear()
        self._add_force_models(prop, body, earth)
        self._verify_forces(prop)
        states = np.empty((len(times),6))
        states[0] = state
        if duration_seconds:
            generator = prop.getEphemerisGenerator()
            integration_times = []
            if record_segment_timing:
                from jpype import JProxy
                from org.orekit.propagation.sampling import OrekitStepHandler

                endpoints = [date.shiftedBy(float(t)) for t in times[1:]]

                def handle_step(interpolator):
                    if len(integration_times) == len(endpoints):
                        return
                    current = interpolator.getCurrentState().getDate()
                    elapsed = perf_counter() - integration_started
                    while (len(integration_times) < len(endpoints)
                           and current.compareTo(endpoints[len(integration_times)]) >= 0):
                        integration_times.append(elapsed)

                prop.getMultiplexer().add(JProxy(OrekitStepHandler, dict(
                    init=lambda state, target: None, handleStep=handle_step, finish=lambda state: None)))
                integration_started = perf_counter()
            prop.propagate(date.shiftedBy(float(duration_seconds)))
            ephemeris = generator.getGeneratedEphemeris()
            if record_segment_timing and len(integration_times) != len(times) - 1:
                raise RuntimeError('Missing Orekit timings for requested epochs')
            segments = []
            for j,t in enumerate(times[1:],1):
                if record_segment_timing:
                    sample_started = perf_counter()
                pv = ephemeris.propagate(date.shiftedBy(float(t))).getPVCoordinates(frame)
                r,v = pv.getPosition(),pv.getVelocity()
                states[j] = [r.getX(),r.getY(),r.getZ(),v.getX(),v.getY(),v.getZ()]
                if record_segment_timing:
                    elapsed = integration_times[j-1]
                    previous = integration_times[j-2] if j > 1 else 0.
                    segments.append(dict(start_horizon_s=float(times[j-1]), end_horizon_s=float(t),
                        integration_elapsed_seconds=elapsed - previous,
                        cumulative_integration_seconds=elapsed,
                        sampling_elapsed_seconds=perf_counter() - sample_started))
            if record_segment_timing:
                self.diagnostics['segment_timings'] = segments
        if not np.isfinite(states).all():
            raise FloatingPointError('Nonfinite Orekit forecast')
        self.diagnostics['integrator_evaluations'] = int(integrator.getEvaluations())
        return times,states
