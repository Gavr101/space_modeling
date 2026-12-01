"""Графики RTN-ошибок и сопоставления моделей по горизонту прогноза."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .results import HORIZON_BINS_H


def _quantile_curve(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected = frame[["horizon_seconds", column]].dropna().copy()
    selected["bin"] = pd.cut(selected.horizon_seconds / 3600, HORIZON_BINS_H, include_lowest=True)
    rows = []
    for interval, group in selected.groupby("bin", observed=True):
        rows.append(((interval.left + interval.right) / 2, group[column].quantile(.16),
                     group[column].median(), group[column].quantile(.84)))
    if not rows:
        return (np.array([]),) * 4
    return tuple(np.asarray(value, dtype=float) for value in zip(*rows))


def plot_rtn_errors(results: pd.DataFrame, *, model: str = "orekit_ekf"):
    """RTN prior: для 10 КА — точки с ±1σ, для 100 — агрегированные кривые."""
    if model not in {"orekit_ekf", "dsgp4_direct"}:
        raise ValueError(f"Unknown model: {model}")
    prefix = "" if model == "orekit_ekf" else "sgp4_"
    label = "Orekit EKF prior" if model == "orekit_ekf" else "dSGP4"
    if model == "dsgp4_direct":
        results = results.loc[results.sgp4_status.eq("ok")]
    else:
        results = results.loc[results.position_error_norm_m.notna()]
    if results.empty:
        figure, axis = plt.subplots(figsize=(10, 5))
        exclusions = 'dsgp4_exclusions.csv' if model == 'dsgp4_direct' else 'ekf_unavailable_pairs.csv'
        axis.text(.5, .5, f"Нет рассчитанных прогнозов {label}; см. {exclusions}", ha='center', va='center', wrap=True)
        axis.set_axis_off()
        return figure
    figure, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 11), constrained_layout=True)
    horizon_h = results.horizon_seconds / 3600.0
    scatter = results.norad_id.nunique() <= 10
    for axis, component in zip(axes[:3], ("r", "t", "n")):
        column = f"{prefix}error_{component}_m"
        if scatter:
            axis.errorbar(horizon_h, results[column], yerr=results[f"{prefix}sigma_{component}_m"],
                          fmt=".", markersize=2, elinewidth=.4, alpha=.25, capsize=0)
        x, low, median, high = _quantile_curve(results, column)
        axis.plot(x, median, color="tab:blue", label=f"медиана {label}")
        axis.fill_between(x, low, high, color="tab:blue", alpha=.2, label="16–84%")
        axis.axhline(0.0, color="black", linewidth=.6)
        axis.set_ylabel(f"{component.upper()}, м")
        axis.legend(loc="best")
    if scatter:
        axes[3].scatter(horizon_h, results[f"{prefix}velocity_error_norm_m_s"], s=3, alpha=.25)
    x, low, median, high = _quantile_curve(results, f"{prefix}velocity_error_norm_m_s")
    axes[3].plot(x, median, color="tab:blue")
    axes[3].fill_between(x, low, high, color="tab:blue", alpha=.2)
    axes[3].set_ylabel("|Δv|, м/с")
    axes[3].set_xlabel("Горизонт прогноза, ч")
    return figure


def plot_model_comparison(results: pd.DataFrame):
    """В общих осях сравнить независимые прогнозы Orekit и dSGP4 из одного VCM."""
    matched = results.loc[results.sgp4_status.eq("ok")].copy()
    if matched.empty:
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.text(.5, .5, "Нет общих успешных пар Orekit/dSGP4; см. dsgp4_exclusions.csv",
                  ha='center', va='center', wrap=True)
        axis.set_axis_off()
        return figure
    figure, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 11), constrained_layout=True)
    for axis, component in zip(axes[:3], ("r", "t", "n")):
        for prefix, label, color in (("direct", "Orekit", "tab:blue"), ("sgp4", "dSGP4", "tab:orange")):
            x, low, median, high = _quantile_curve(matched, f"{prefix}_error_{component}_m")
            axis.plot(x, median, color=color, label=label)
            axis.fill_between(x, low, high, color=color, alpha=.15)
        axis.axhline(0.0, color="black", linewidth=.6)
        axis.set_ylabel(f"{component.upper()}, м")
        axis.legend(loc="best")
    for column, label, color in (("direct_velocity_error_norm_m_s", "Orekit", "tab:blue"),
                                 ("sgp4_velocity_error_norm_m_s", "dSGP4", "tab:orange")):
        x, low, median, high = _quantile_curve(matched, column)
        axes[3].plot(x, median, color=color, label=label)
        axes[3].fill_between(x, low, high, color=color, alpha=.15)
    axes[3].set_yscale("symlog", linthresh=1.0)
    axes[3].set_ylabel("|Δv|, м/с")
    axes[3].set_xlabel("Горизонт прогноза, ч")
    axes[3].legend(loc="best")
    return figure


def plot_covariance_innovation(results: pd.DataFrame):
    """Prior covariance size and pre-update innovations versus forecast horizon."""
    frame = results.copy()
    frame['position_sigma_norm_m'] = np.sqrt(sum(frame[f'predicted_covariance_{i}_{i}_si'] for i in range(3)))
    frame['velocity_sigma_norm_m_s'] = np.sqrt(sum(frame[f'predicted_covariance_{i}_{i}_si'] for i in range(3, 6)))
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 9), constrained_layout=True)
    for axis, column, label in zip(axes, ('position_sigma_norm_m', 'velocity_sigma_norm_m_s', 'normalized_innovation'),
                                   ('sqrt(trace Pᵣ), м', 'sqrt(trace Pᵥ), м/с', 'sqrt(NIS/6)')):
        for complete, title, color in ((True, 'Реальные σ', 'tab:green'), (False, 'С fallback σ', 'tab:orange')):
            group = frame.loc[frame.sigma_complete.eq(complete)]
            if not group.empty:
                axis.scatter(group.horizon_seconds / 3600, group[column], s=8, alpha=.4, color=color, label=title)
        axis.set_ylabel(label)
        axis.set_yscale('symlog', linthresh=1e-3)
        axis.legend()
    axes[-1].set_xlabel('Горизонт прогноза, ч')
    return figure


def plot_scenario_curves(named_results: dict[str, pd.DataFrame]):
    """Сравнить median и 16–84% прямого Orekit-прогноза во временных бинах."""
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for name, frame in named_results.items():
        x, low, median, high = _quantile_curve(frame, "direct_position_error_norm_m")
        axis.plot(x, median, marker="o", markersize=3, label=name)
        axis.fill_between(x, low, high, alpha=.08)
    axis.set_yscale("symlog", linthresh=1.0)
    axis.set_xlabel("Горизонт прогноза, ч")
    axis.set_ylabel("Медиана |Δr|, м")
    axis.legend(loc="best")
    return figure
