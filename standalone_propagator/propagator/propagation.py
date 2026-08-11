"""Интегрирование уравнений движения методом DOP853."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.integrate import solve_ivp


class AcceleratingSpacecraft(Protocol):
    def acceleration(self, state_gcrs: np.ndarray, epoch_seconds: float, t_seconds: float) -> np.ndarray:
        ...


def output_times(duration_seconds: float, step_seconds: float) -> np.ndarray:
    """Построить сетку сохранения состояний в секундах от начальной эпохи."""
    if duration_seconds < 0.0:
        raise ValueError("duration_seconds must be non-negative.")
    if step_seconds <= 0.0:
        raise ValueError("step_seconds must be positive.")
    if duration_seconds == 0.0:
        return np.array([0.0], dtype=float)

    times = np.arange(0.0, duration_seconds + 0.5 * step_seconds, step_seconds, dtype=float)
    times = times[times <= duration_seconds]
    if times.size == 0 or times[0] != 0.0:
        times = np.insert(times, 0, 0.0)
    if not np.isclose(times[-1], duration_seconds):
        times = np.append(times, duration_seconds)
    else:
        times[-1] = duration_seconds
    return times


def normalize_output_times(output_times_seconds: np.ndarray, duration_seconds: float) -> np.ndarray:
    """Проверить пользовательскую сетку `t_eval`."""
    if duration_seconds < 0.0:
        raise ValueError("duration_seconds must be non-negative.")
    times = np.asarray(output_times_seconds, dtype=float).reshape(-1)
    if times.size == 0:
        raise ValueError("output_times_seconds must contain at least one value.")
    if np.any(~np.isfinite(times)):
        raise ValueError("output_times_seconds must be finite.")
    if np.any(times < -1e-9) or np.any(times > duration_seconds + 1e-9):
        raise ValueError("output_times_seconds must lie within [0, duration_seconds].")
    if np.any(np.diff(times) < 0.0):
        raise ValueError("output_times_seconds must be monotonically non-decreasing.")
    times = np.unique(np.round(np.clip(times, 0.0, duration_seconds), decimals=9))
    if times[0] != 0.0:
        times = np.insert(times, 0, 0.0)
    if not np.isclose(times[-1], duration_seconds):
        times = np.append(times, duration_seconds)
    return times


def dop853_propagate(
    *,
    spacecraft: AcceleratingSpacecraft,
    initial_state: np.ndarray,
    epoch_seconds: float,
    duration_seconds: float,
    step_seconds: float,
    output_times_seconds: np.ndarray | None,
    rtol: float,
    atol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Интегрировать состояние методом SciPy DOP853."""
    state0 = np.asarray(initial_state, dtype=float).reshape(-1)
    if state0.shape != (6,):
        raise ValueError("initial_state must have shape (6,).")
    if rtol <= 0.0:
        raise ValueError("rtol must be positive.")
    if duration_seconds < 0.0:
        raise ValueError("duration_seconds must be non-negative.")
    atol_arr = np.asarray(atol, dtype=float)
    if atol_arr.shape != (6,) or np.any(atol_arr <= 0.0):
        raise ValueError("atol must be a positive 6-vector.")

    times = (
        normalize_output_times(output_times_seconds, duration_seconds)
        if output_times_seconds is not None
        else output_times(duration_seconds, step_seconds)
    )
    if duration_seconds == 0.0:
        return times, state0.reshape(1, 6).copy()

    def rhs(t_seconds: float, state: np.ndarray) -> np.ndarray:
        return np.hstack((state[3:], spacecraft.acceleration(state, epoch_seconds, t_seconds)))

    solution = solve_ivp(
        rhs,
        (0.0, float(duration_seconds)),
        state0,
        method="DOP853",
        t_eval=times,
        rtol=float(rtol),
        atol=atol_arr,
    )
    if not solution.success:
        raise RuntimeError(f"DOP853 propagation failed: {solution.message}")
    return times, solution.y.T
