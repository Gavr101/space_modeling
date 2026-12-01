"""RTN-метрики для сравнения прогноза с VCM-состоянием."""

from __future__ import annotations

import numpy as np


def rtn_rotation(reference_state_si: np.ndarray) -> np.ndarray:
    """Матрица с RTN-осями в строках; T направлена по движению."""
    r = np.asarray(reference_state_si, dtype=float).reshape(6)[:3]
    v = np.asarray(reference_state_si, dtype=float).reshape(6)[3:]
    radial = r / np.linalg.norm(r)
    normal = np.cross(r, v); normal /= np.linalg.norm(normal)
    transverse = np.cross(normal, radial)
    return np.vstack((radial, transverse, normal))


def position_error_rtn(predicted_state_si: np.ndarray, reference_state_si: np.ndarray) -> np.ndarray:
    rotation = rtn_rotation(reference_state_si)
    return rotation @ (np.asarray(predicted_state_si)[:3] - np.asarray(reference_state_si)[:3])


def rtn_position_sigmas(covariance_si: np.ndarray, reference_state_si: np.ndarray) -> np.ndarray:
    rotation = rtn_rotation(reference_state_si)
    transformed = rotation @ np.asarray(covariance_si, dtype=float)[:3, :3] @ rotation.T
    return np.sqrt(np.maximum(np.diag(transformed), 0.0))
