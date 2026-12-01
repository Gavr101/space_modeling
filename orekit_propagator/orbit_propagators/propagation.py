"""Общая проверка состояния и времени; запрошенные эпохи не округляются."""
from __future__ import annotations
import numpy as np


def time_grid(duration_seconds: float, step_seconds: float = 60.,
              output_times_seconds: np.ndarray | None = None) -> np.ndarray:
    """Вернуть точные относительные SI-секунды, включая 0 и duration."""
    if not np.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError('duration_seconds must be finite and nonnegative')
    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError('step_seconds must be finite and positive')
    if output_times_seconds is None:
        times = np.arange(0., duration_seconds, step_seconds)
    else:
        times = np.asarray(output_times_seconds, dtype=np.float64)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0) or times[0] < 0 or times[-1] > duration_seconds):
            raise ValueError('Output epochs must be finite, strictly increasing in [0,duration]')
    return np.unique(np.concatenate(([0.], times, [float(duration_seconds)])))


def validate_state(initial_state: np.ndarray, epoch_seconds: float) -> np.ndarray:
    state = np.asarray(initial_state, dtype=np.float64)
    if state.shape != (6,) or not np.isfinite(state).all() or not np.isfinite(epoch_seconds):
        raise ValueError('Finite (6,) state in m,m/s and UTC POSIX epoch required')
    if np.linalg.norm(state[:3]) == 0 or np.linalg.norm(np.cross(state[:3], state[3:])) == 0:
        raise ValueError('Degenerate orbital state')
    return state.copy()
