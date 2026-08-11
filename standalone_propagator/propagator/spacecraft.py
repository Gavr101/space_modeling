"""Объектная оболочка собственного пропагатора."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .constants import MU_MOON, MU_SUN
from .forces import (
    ForceSettings,
    SpacecraftParameters,
    drag_acceleration,
    earth_radiation_acceleration,
    solar_radiation_pressure_acceleration,
    solid_earth_tide_acceleration,
    third_body_acceleration,
)
from .frames import body_position_gcrs
from .gravity import egm2008_acceleration_gcrs
from .propagation import dop853_propagate

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class Spacecraft:
    """КА с параметрами сил и методом распространения орбиты.

    Класс хранит только физические параметры и настройки модели. Начальное состояние
    передаётся в `propagate`, поэтому один объект можно применять к разным эпохам и
    начальным орбитам.
    """

    parameters: SpacecraftParameters = field(default_factory=SpacecraftParameters)
    forces: ForceSettings = field(default_factory=ForceSettings)
    gravity_coefficients_file: str | Path = PROJECT_ROOT / "data" / "cache" / "egm2008.gfc"
    space_weather_file: str | Path | None = PROJECT_ROOT / "data" / "cache" / "SW-All.csv"
    rtol: float = 1e-10
    atol: np.ndarray = field(
        default_factory=lambda: np.array([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6], dtype=float)
    )

    def acceleration(self, state_gcrs: np.ndarray, epoch_seconds: float, t_seconds: float) -> np.ndarray:
        """Суммарное ускорение включённых сил [м/с^2]."""
        total = np.zeros(3, dtype=float)
        for component in self.acceleration_components(state_gcrs, epoch_seconds, t_seconds).values():
            total += component
        return total

    def acceleration_components(
        self,
        state_gcrs: np.ndarray,
        epoch_seconds: float,
        t_seconds: float,
    ) -> dict[str, np.ndarray]:
        """Вернуть ускорения отдельных моделей сил в GCRS [м/с^2].

        Словарь удобен для научной диагностики: сумма его значений в точности
        равна результату `acceleration`. Отключённые силы в словарь не входят.
        """
        state = np.asarray(state_gcrs, dtype=float).reshape(-1)
        if state.shape != (6,):
            raise ValueError("state_gcrs must have shape (6,).")
        r = state[:3]
        components = {
            "earth_gravity": egm2008_acceleration_gcrs(
                r,
                epoch_seconds=epoch_seconds,
                t_seconds=t_seconds,
                coefficients_file=self.gravity_coefficients_file,
                gravity_degree=self.forces.gravity_degree,
                gravity_order=self.forces.gravity_order,
            )
        }

        if self.forces.third_body_sun:
            r_sun = body_position_gcrs("sun", epoch_seconds, t_seconds)
            components["third_body_sun"] = third_body_acceleration(r, r_sun, MU_SUN)
        if self.forces.third_body_moon:
            r_moon = body_position_gcrs("moon", epoch_seconds, t_seconds)
            components["third_body_moon"] = third_body_acceleration(r, r_moon, MU_MOON)
        if self.forces.density_model is not None:
            components["atmospheric_drag"] = drag_acceleration(
                state,
                epoch_seconds=epoch_seconds,
                t_seconds=t_seconds,
                parameters=self.parameters,
                density_model=self.forces.density_model,
                space_weather_file=self.space_weather_file,
            )
        if self.forces.solar_radiation_pressure:
            components["solar_radiation_pressure"] = solar_radiation_pressure_acceleration(
                state,
                epoch_seconds=epoch_seconds,
                t_seconds=t_seconds,
                parameters=self.parameters,
            )
        if self.forces.earth_radiation_model:
            components["earth_radiation"] = earth_radiation_acceleration(state, self.parameters)
        if self.forces.tide_model:
            components["solid_earth_tides"] = solid_earth_tide_acceleration(
                state,
                epoch_seconds=epoch_seconds,
                t_seconds=t_seconds,
            )
        return components

    def propagate(
        self,
        initial_state: np.ndarray,
        *,
        epoch_seconds: float,
        duration_seconds: float,
        step_seconds: float = 60.0,
        output_times_seconds: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Распространить состояние `[x,y,z,vx,vy,vz]` в GCRS.

        Возвращает относительные времена от начальной эпохи [с] и состояния в SI.
        """
        return dop853_propagate(
            spacecraft=self,
            initial_state=initial_state,
            epoch_seconds=epoch_seconds,
            duration_seconds=duration_seconds,
            step_seconds=step_seconds,
            output_times_seconds=output_times_seconds,
            rtol=self.rtol,
            atol=self.atol,
        )
