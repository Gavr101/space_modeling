"""Строгий численный backend Orekit для VCM-экспериментов."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter

import numpy as np

from propagator.forces import ForceSettings, SpacecraftParameters
from propagator.orekit_baseline import OrekitSpacecraft

from .config import ForceScenario


@dataclass(frozen=True, slots=True)
class VcmPhysicalParameters:
    """Коэффициенты VCM, приведённые к параметрам штатных моделей Orekit."""

    ballistic_coefficient_m2_kg: float
    srp_coefficient_m2_kg: float
    f10: float | None = None
    average_f10: float | None = None
    average_ap: float | None = None

    def spacecraft_parameters(self) -> SpacecraftParameters:
        coefficients = (self.ballistic_coefficient_m2_kg, self.srp_coefficient_m2_kg)
        if not all(np.isfinite(value) and value > 0 for value in coefficients):
            raise ValueError("VCM drag/SRP coefficients must be finite and positive.")
        # A/m=1 m²/kg задаёт лишь параметризацию: Cd*A/m и Cr*A/m
        # точно равны эффективным коэффициентам из VCM.
        return SpacecraftParameters(
            mass_kg=1.0,
            area_m2=1.0,
            drag_coefficient=self.ballistic_coefficient_m2_kg,
            reflectivity_coefficient=self.srp_coefficient_m2_kg,
        )


class StrictOrekitBackend:
    """Orekit propagation и численный transition matrix без тихих fallbacks."""

    def __init__(self, scenario: ForceScenario, parameters: VcmPhysicalParameters) -> None:
        self.scenario = scenario
        self.parameters = parameters
        self.last_active_forces: list[str] = []

    def _spacecraft(self) -> OrekitSpacecraft:
        scenario = self.scenario
        return OrekitSpacecraft(
            parameters=self.parameters.spacecraft_parameters(),
            inertial_frame="EME2000",
            vcm_space_weather=(self.parameters.f10, self.parameters.average_f10, self.parameters.average_ap)
            if scenario.drag else None,
            forces=ForceSettings(
                gravity_degree=scenario.gravity_degree, gravity_order=scenario.gravity_order,
                density_model="nrlmsise00" if scenario.drag else None,
                third_body_sun=scenario.sun, third_body_moon=scenario.moon,
                solar_radiation_pressure=scenario.srp,
                earth_radiation_model=scenario.earth_radiation,
                tide_model=scenario.solid_tides, ocean_tides=scenario.ocean_tides, relativity=scenario.relativity,
            ),
        )

    def _verify_forces(self, spacecraft: OrekitSpacecraft) -> None:
        """Проверить реально зарегистрированные Java force models сценария."""
        actual = Counter(spacecraft.active_force_models)
        required = {"HolmesFeatherstoneAttractionModel": 1}
        flags = {
            "drag": "DragForce", "srp": "SolarRadiationPressure",
            "earth_radiation": "KnockeRediffusedForceModel", "solid_tides": "SolidTides",
            "ocean_tides": "OceanTides", "relativity": "Relativity",
        }
        for field, java_name in flags.items():
            if getattr(self.scenario, field):
                required[java_name] = 1
        required["ThirdBodyAttraction"] = int(self.scenario.sun) + int(self.scenario.moon)
        missing = {name: count for name, count in required.items() if actual[name] != count}
        for field, java_name in flags.items():
            if not getattr(self.scenario, field) and actual[java_name]:
                missing[java_name] = 0
        if missing or spacecraft.capability_warnings:
            raise RuntimeError(f"Orekit force configuration incomplete: missing={missing}; "
                               f"warnings={spacecraft.capability_warnings}; active={dict(actual)}")
        self.last_active_forces = list(spacecraft.active_force_models)
        from org.orekit.forces.gravity.potential import GravityFieldFactory
        provider = GravityFieldFactory.getNormalizedProvider(self.scenario.gravity_degree, self.scenario.gravity_order)
        if provider.getMaxDegree() != self.scenario.gravity_degree or provider.getMaxOrder() != self.scenario.gravity_order:
            raise RuntimeError('Actual gravity degree/order differs from scenario')

    def propagate_state(self, state_si: np.ndarray, epoch_seconds: float, duration_seconds: float) -> np.ndarray:
        spacecraft = self._spacecraft()
        _, states = spacecraft.propagate(np.asarray(state_si, dtype=float), epoch_seconds=epoch_seconds,
                                         duration_seconds=duration_seconds, output_times_seconds=np.array([0.0, duration_seconds]))
        self._verify_forces(spacecraft)
        return states[-1]

    def propagate_with_transition(self, state_si: np.ndarray, epoch_seconds: float, duration_seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть прогноз и 6×6 STM из вариационных уравнений Orekit."""
        spacecraft = self._spacecraft()
        _, states, transition = spacecraft.propagate(
            np.asarray(state_si, dtype=float).reshape(6), epoch_seconds=epoch_seconds,
            duration_seconds=duration_seconds,
            output_times_seconds=np.array([0.0, duration_seconds]), with_transition=True,
        )
        self._verify_forces(spacecraft)
        return states[-1], transition
