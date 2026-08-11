"""Графики для демонстрационного ноутбука."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from visualization.map_2d import build_groundtrack_figure
from visualization.orbit_3d import build_orbit_figure


def rtn_residuals(reference_states: np.ndarray, model_states: np.ndarray) -> dict[str, np.ndarray]:
    """Разложить невязку модели в орбитальном базисе RTN опорной траектории.

    `R` направлена от центра Земли, `N` — вдоль момента `r x v`, `T = N x R`.
    Положение измеряется в метрах, скорость — в м/с. Знаки направленных
    компонент сохраняются; нормы всегда неотрицательны.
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


def orbit_figure(states: list[np.ndarray] | np.ndarray, names: list[str] | None = None) -> go.Figure:
    """3D-график орбиты через существующую визуализацию проекта."""
    return build_orbit_figure(states, names=names)


def groundtrack_figure(
    states: list[np.ndarray] | np.ndarray,
    *,
    elapsed_seconds: list[np.ndarray] | np.ndarray | None = None,
    names: list[str] | None = None,
) -> go.Figure:
    """Карта трассы подспутниковой точки."""
    return build_groundtrack_figure(states, names=names, elapsed_seconds=elapsed_seconds)


def error_figure(times_seconds: np.ndarray, reference_states: np.ndarray, model_states: np.ndarray) -> go.Figure:
    """График нормы ошибки положения и скорости."""
    position_error_m = np.linalg.norm(model_states[:, :3] - reference_states[:, :3], axis=1)
    velocity_error_m_s = np.linalg.norm(model_states[:, 3:] - reference_states[:, 3:], axis=1)
    hours = np.asarray(times_seconds, dtype=float) / 3600.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=position_error_m / 1000.0, mode="lines", name="|dr|, km"))
    fig.add_trace(go.Scatter(x=hours, y=velocity_error_m_s, mode="lines", name="|dv|, m/s", yaxis="y2"))
    fig.update_layout(
        title="Ошибка прогноза",
        xaxis_title="Время от начальной эпохи, ч",
        yaxis={"title": "Ошибка положения, км"},
        yaxis2={"title": "Ошибка скорости, м/с", "overlaying": "y", "side": "right"},
    )
    return fig
