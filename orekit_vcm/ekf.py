"""Линейные шаги EKF для состояния [r, v] в SI."""

from __future__ import annotations

import numpy as np


def predict(state: np.ndarray, covariance: np.ndarray, transition: np.ndarray, process_noise: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Выполнить EKF prediction; state уже получен нелинейным пропагатором."""
    x = np.asarray(state, dtype=float).reshape(6)
    p = np.asarray(covariance, dtype=float).reshape(6, 6)
    phi = np.asarray(transition, dtype=float).reshape(6, 6)
    q = np.zeros((6, 6)) if process_noise is None else np.asarray(process_noise, dtype=float).reshape(6, 6)
    predicted = phi @ p @ phi.T + q
    return x, (predicted + predicted.T) * 0.5


def update(predicted_state: np.ndarray, predicted_covariance: np.ndarray, measurement: np.ndarray, measurement_covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Обновить EKF непосредственным шестимерным VCM-измерением."""
    x = np.asarray(predicted_state, dtype=float).reshape(6)
    p = np.asarray(predicted_covariance, dtype=float).reshape(6, 6)
    z = np.asarray(measurement, dtype=float).reshape(6)
    r = np.asarray(measurement_covariance, dtype=float).reshape(6, 6)
    innovation = z - x
    s = p + r
    gain = np.linalg.solve(s, p).T
    identity = np.eye(6)
    posterior = (identity - gain) @ p @ (identity - gain).T + gain @ r @ gain.T
    return x + gain @ innovation, (posterior + posterior.T) * 0.5, innovation
