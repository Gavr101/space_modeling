"""Построение приближённой VCM-ковариации из компонентных UVW sigma."""

from __future__ import annotations

import numpy as np

from .metrics import rtn_rotation

SIGMA_POLICY = {'position_fallback_m': [11.7, 35.7, 12.7],
                'velocity_fallback_m_s': [0.1, 0.1, 0.1],
                'position_floor_m': 1.0, 'velocity_floor_m_s': 0.001,
                'correlations': 'zero', 'UVW_basis': 'RTN', 'Q': 0.0}


def sigma_policy(values: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Return SI sigmas and real/real_floored/fallback labels for (...,3) raw σ."""
    if kind not in ('position', 'velocity'):
        raise ValueError(kind)
    raw = np.asarray(values, dtype=float) * 1000.0
    fallback = np.array(SIGMA_POLICY['position_fallback_m' if kind == 'position' else 'velocity_fallback_m_s'])
    floor = SIGMA_POLICY['position_floor_m' if kind == 'position' else 'velocity_floor_m_s']
    valid = np.isfinite(raw) & (raw > 0)
    modes = np.where(~valid, 'fallback', np.where(raw < floor, 'real_floored', 'real'))
    return np.maximum(np.where(valid, raw, fallback), floor), modes


def covariance_from_uvw_sigmas(
    state_si: np.ndarray,
    position_sigma_uvw_km: np.ndarray,
    velocity_sigma_uvw_km_s: np.ndarray,
    *,
    position_fallback_m: tuple[float, float, float] = (11.7, 35.7, 12.7),
    velocity_fallback_m_s: tuple[float, float, float] = (0.1, 0.1, 0.1),
    position_floor_m: float = 1.0,
    velocity_floor_m_s: float = 1e-3,
) -> np.ndarray:
    """Вернуть 6x6 ковариацию SI, считая UVW эквивалентным RTN.

    Публичный VCM не содержит корреляций. Следовательно, это сознательно
    диагональное приближение, а не восстановленная полная covariance.
    """
    rotation = rtn_rotation(state_si)
    position_sigma_m = _valid_sigmas(position_sigma_uvw_km, 1_000.0, position_fallback_m, position_floor_m)
    velocity_sigma_m_s = _valid_sigmas(velocity_sigma_uvw_km_s, 1_000.0, velocity_fallback_m_s, velocity_floor_m_s)
    covariance = np.zeros((6, 6), dtype=float)
    covariance[:3, :3] = rotation.T @ np.diag(position_sigma_m**2) @ rotation
    covariance[3:, 3:] = rotation.T @ np.diag(velocity_sigma_m_s**2) @ rotation
    return covariance


def _valid_sigmas(values: np.ndarray, scale: float, fallback: tuple[float, float, float], floor: float) -> np.ndarray:
    """Заменить отсутствующие/нулевые σ явным fallback, затем применить нижний порог."""
    raw = np.asarray(values, dtype=float).reshape(3) * scale
    replacement = np.asarray(fallback, dtype=float)
    if not np.all(np.isfinite(replacement)) or np.any(replacement <= 0) or floor <= 0:
        raise ValueError("Covariance fallback and floor must be positive and finite.")
    return np.maximum(np.where(np.isfinite(raw) & (raw > 0), raw, replacement), floor)
