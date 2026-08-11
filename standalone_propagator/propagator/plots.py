"""Диагностические невязки для демонстрационных ноутбуков."""

from __future__ import annotations

import numpy as np


def rtn_residuals(reference_states: np.ndarray, model_states: np.ndarray) -> dict[str, np.ndarray]:
    """Разложить невязку состояний в орбитальном базисе RTN.

    Положение возвращается в метрах, скорость - в м/с. Направление R идёт от
    центра Земли, N совпадает с направлением `r x v`, T дополняет правую тройку.
    """
    reference = np.asarray(reference_states, dtype=float)
    model = np.asarray(model_states, dtype=float)
    if reference.shape != model.shape or reference.ndim != 2 or reference.shape[1] != 6:
        raise ValueError("reference_states and model_states must have equal shape (N, 6).")

    r_ref = reference[:, :3]
    v_ref = reference[:, 3:]
    radial_norm = np.linalg.norm(r_ref, axis=1)
    normal = np.cross(r_ref, v_ref)
    normal_norm = np.linalg.norm(normal, axis=1)
    if np.any(radial_norm <= 0.0) or np.any(normal_norm <= 0.0):
        raise ValueError("RTN basis is undefined for zero position or angular momentum.")

    e_r = r_ref / radial_norm[:, None]
    e_n = normal / normal_norm[:, None]
    e_t = np.cross(e_n, e_r)
    dr = model[:, :3] - r_ref
    dv = model[:, 3:] - v_ref
    return {
        "position_norm_m": np.linalg.norm(dr, axis=1),
        "radial_m": np.einsum("ij,ij->i", dr, e_r),
        "along_track_m": np.einsum("ij,ij->i", dr, e_t),
        "cross_track_m": np.einsum("ij,ij->i", dr, e_n),
        "velocity_norm_m_s": np.linalg.norm(dv, axis=1),
    }
