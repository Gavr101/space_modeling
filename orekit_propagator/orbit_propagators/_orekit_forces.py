"""Сборка сил из propagator/orekit_baseline.py, зафиксированный независимый срез.

Изменения: без сброса диагностик; строгая проверка вызывается до интегрирования.
Экспонента исходного ноутбука: rho0=1.225 kg/m3, h0=0 m, H=8500 m.
"""
from __future__ import annotations
import numpy as np
from .settings import MU_EARTH, R_EARTH
KNOCKE_ANGULAR_RESOLUTION_RAD = float(np.deg2rad(15.))

class ForceBuilder:
    def _add_central_gravity(self, propagator) -> None:
        raise RuntimeError('EGM2008 unavailable; central-gravity fallback forbidden')

    def _add_force_models(self, propagator, body_frame, earth_shape) -> None:
        """Добавить выбранные модели сил Orekit."""
        from jpype import JArray, JDouble, JProxy
        from org.orekit.bodies import CelestialBodyFactory
        from org.orekit.forces.drag import DragForce, IsotropicDrag
        from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel, OceanTides, Relativity, SolidTides, ThirdBodyAttraction
        from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
        from org.orekit.forces.radiation import (
            IsotropicRadiationSingleCoefficient,
            KnockeRediffusedForceModel,
            SolarRadiationPressure,
        )
        from org.orekit.models.earth.atmosphere import NRLMSISE00, NRLMSISE00InputParameters, SimpleExponentialAtmosphere
        from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
        from org.orekit.time import AbsoluteDate
        from org.orekit.time import TimeScalesFactory
        from org.orekit.utils import IERSConventions

        provider = None
        try:
            provider = GravityFieldFactory.getNormalizedProvider(
                int(self.forces.gravity_degree),
                int(self.forces.gravity_order),
            )
            propagator.addForceModel(HolmesFeatherstoneAttractionModel(body_frame, provider))
        except Exception as exc:
            self._add_central_gravity(propagator)
            self.capability_warnings.append(f"EGM2008 gravity was not enabled in Orekit: {exc}")

        try:
            sun = CelestialBodyFactory.getSun()
            moon = CelestialBodyFactory.getMoon()
        except Exception as exc:
            sun = None
            moon = None
            self.capability_warnings.append(f"Sun/Moon ephemerides were not loaded in Orekit: {exc}")

        if self.forces.third_body_sun and sun is not None:
            try:
                propagator.addForceModel(ThirdBodyAttraction(sun))
            except Exception as exc:
                self.capability_warnings.append(f"Sun third-body force was not enabled in Orekit: {exc}")
        if self.forces.third_body_moon and moon is not None:
            try:
                propagator.addForceModel(ThirdBodyAttraction(moon))
            except Exception as exc:
                self.capability_warnings.append(f"Moon third-body force was not enabled in Orekit: {exc}")

        if self.forces.density_model is not None:
            try:
                if self.forces.density_model == "nrlmsise00":
                    if sun is None:
                        raise RuntimeError("Sun ephemerides are required for NRLMSISE-00.")
                    if self.vcm_space_weather is None:
                        space_weather = CssiSpaceWeatherData("SpaceWeather-All-v1.2.txt")
                    else:
                        f10, average_f10, average_ap = self.vcm_space_weather
                        if not (np.isfinite(f10) and f10 > 0 and np.isfinite(average_f10) and average_f10 > 0
                                and np.isfinite(average_ap) and 0 <= average_ap <= 400):
                            raise ValueError("VCM F10/F10A must be positive; Ap must be finite in [0,400].")
                        self._space_weather_proxy = JProxy(NRLMSISE00InputParameters, dict={
                            "getMinDate": lambda: AbsoluteDate.PAST_INFINITY,
                            "getMaxDate": lambda: AbsoluteDate.FUTURE_INFINITY,
                            "getDailyFlux": lambda date: float(f10),
                            "getAverageFlux": lambda date: float(average_f10),
                            "getAp": lambda date: JArray(JDouble)([float(average_ap), 0., 0., 0., 0., 0., 0.]),
                        })
                        space_weather = self._space_weather_proxy
                    atmosphere = NRLMSISE00(space_weather, sun, earth_shape)
                    if self.vcm_space_weather is not None:
                        # Switch 9=1 uses daily Ap (element 0); -1 would require
                        # a measured three-hour history, absent from VCM.
                        atmosphere = atmosphere.withSwitch(9, 1)
                else:
                    atmosphere = SimpleExponentialAtmosphere(earth_shape, 1.225, 0.0, 8500.0)
                drag = IsotropicDrag(
                    float(self.parameters.area_m2),
                    float(self.parameters.drag_coefficient),
                )
                propagator.addForceModel(DragForce(atmosphere, drag))
            except Exception as exc:
                self.capability_warnings.append(f"Drag was not enabled in Orekit: {exc}")

        radiation = IsotropicRadiationSingleCoefficient(
            float(self.parameters.area_m2),
            float(self.parameters.reflectivity_coefficient),
        )
        if self.forces.solar_radiation_pressure:
            try:
                if sun is None:
                    raise RuntimeError("Sun ephemerides are required for SRP.")
                propagator.addForceModel(SolarRadiationPressure(sun, earth_shape, radiation))
            except Exception as exc:
                self.capability_warnings.append(f"SRP was not enabled in Orekit: {exc}")

        if self.forces.earth_radiation_model:
            try:
                if sun is None:
                    raise RuntimeError("Sun ephemerides are required for the Knocke rediffused model.")
                propagator.addForceModel(
                    KnockeRediffusedForceModel(sun, radiation, float(R_EARTH), KNOCKE_ANGULAR_RESOLUTION_RAD)
                )
            except Exception as exc:
                self.capability_warnings.append(f"Earth radiation was not enabled in Orekit: {exc}")

        if self.forces.tide_model:
            try:
                if provider is None or sun is None or moon is None:
                    raise RuntimeError("Gravity field and Sun/Moon ephemerides are required for solid tides.")
                ut1 = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)
                tide_system = provider.getTideSystem() if hasattr(provider, "getTideSystem") else TideSystem.ZERO_TIDE
                bodies = JArray(type(sun))([sun, moon])
                propagator.addForceModel(
                    SolidTides(
                        body_frame,
                        float(R_EARTH),
                        float(MU_EARTH),
                        tide_system,
                        IERSConventions.IERS_2010,
                        ut1,
                        bodies,
                    )
                )
            except Exception as exc:
                self.capability_warnings.append(f"Solid tides were not enabled in Orekit: {exc}")

        if self.forces.ocean_tides:
            try:
                ut1 = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)
                propagator.addForceModel(
                    OceanTides(
                        body_frame,
                        float(R_EARTH),
                        float(MU_EARTH),
                        6,
                        6,
                        IERSConventions.IERS_2010,
                        ut1,
                    )
                )
            except Exception as exc:
                self.capability_warnings.append(f"Ocean tides were not enabled in Orekit: {exc}")

        if self.forces.relativity:
            try:
                propagator.addForceModel(Relativity(float(MU_EARTH)))
            except Exception as exc:
                self.capability_warnings.append(f"Relativity was not enabled in Orekit: {exc}")

