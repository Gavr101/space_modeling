"""Оптимизация начального состояния и простых баллистических параметров."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from .forces import SpacecraftParameters
from .measurements import Measurement
from .spacecraft import Spacecraft


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Результат привязки траектории к измерениям."""

    spacecraft: Spacecraft
    initial_state: np.ndarray
    measurement_times_seconds: np.ndarray
    predicted_measurement_states: np.ndarray
    residuals: np.ndarray
    scipy_result: object


def _measurement_arrays(measurements: list[Measurement]) -> tuple[np.ndarray, np.ndarray]:
    if len(measurements) < 2:
        raise ValueError("At least two measurements are required.")
    epochs = np.array([m.epoch_seconds for m in measurements], dtype=float)
    states = np.vstack([np.asarray(m.state, dtype=float).reshape(6) for m in measurements])
    order = np.argsort(epochs)
    return epochs[order], states[order]


def optimize(
    spacecraft: Spacecraft,
    measurements: list[Measurement],
    *,
    optimize_ballistic: bool = True,
    position_sigma_m: float = 10.0,
    velocity_sigma_m_s: float = 0.01,
    max_nfev: int = 40,
) -> OptimizationResult:
    """Оценить начальное состояние по измерениям координат и скоростей.

    Первая точка измерения задаёт начальную эпоху. Оптимизация меняет начальное
    состояние, а при `optimize_ballistic=True` также Cd, Cr и площадь через
    логарифмические множители. Это сохраняет положительность параметров.
    """
    measurement_epochs, measurement_states = _measurement_arrays(measurements)
    epoch0 = float(measurement_epochs[0])
    relative_times = measurement_epochs - epoch0
    duration = float(relative_times[-1])
    initial_guess = measurement_states[0].copy()

    parameter_count = 3 if optimize_ballistic else 0
    x0 = np.zeros(6 + parameter_count, dtype=float)
    x0[:6] = initial_guess

    scales = np.array([position_sigma_m] * 3 + [velocity_sigma_m_s] * 3, dtype=float)

    def unpack(x: np.ndarray) -> tuple[np.ndarray, Spacecraft]:
        state0 = x[:6]
        if not optimize_ballistic:
            return state0, spacecraft
        cd = spacecraft.parameters.drag_coefficient * float(np.exp(x[6]))
        cr = spacecraft.parameters.reflectivity_coefficient * float(np.exp(x[7]))
        area = spacecraft.parameters.area_m2 * float(np.exp(x[8]))
        params = replace(
            spacecraft.parameters,
            drag_coefficient=cd,
            reflectivity_coefficient=cr,
            area_m2=area,
        )
        return state0, replace(spacecraft, parameters=params)

    def residual_vector(x: np.ndarray) -> np.ndarray:
        state0, trial_spacecraft = unpack(x)
        _, states = trial_spacecraft.propagate(
            state0,
            epoch_seconds=epoch0,
            duration_seconds=duration,
            output_times_seconds=relative_times,
        )
        residuals = (states - measurement_states) / scales
        if optimize_ballistic:
            priors = x[6:] / np.array([0.5, 0.5, 0.5], dtype=float)
            return np.hstack((residuals.reshape(-1), priors))
        return residuals.reshape(-1)

    lower = np.full_like(x0, -np.inf)
    upper = np.full_like(x0, np.inf)
    if optimize_ballistic:
        lower[6:] = np.log(0.2)
        upper[6:] = np.log(5.0)

    result = least_squares(
        residual_vector,
        x0,
        bounds=(lower, upper),
        loss="soft_l1",
        max_nfev=max_nfev,
    )
    state0, optimized_spacecraft = unpack(result.x)
    _, predicted_states = optimized_spacecraft.propagate(
        state0,
        epoch_seconds=epoch0,
        duration_seconds=duration,
        output_times_seconds=relative_times,
    )
    return OptimizationResult(
        spacecraft=optimized_spacecraft,
        initial_state=state0,
        measurement_times_seconds=relative_times,
        predicted_measurement_states=predicted_states,
        residuals=predicted_states - measurement_states,
        scipy_result=result,
    )
