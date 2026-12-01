"""Сохранение сырых прогнозов и временных агрегатов без смешения моделей."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


HORIZON_BINS_H = (0.0, .25, .5, 1, 2, 4, 8, 16, 32, 72)
MODELS = {
    "orekit_ekf": ("position_error_norm_m", "velocity_error_norm_m_s"),
    "orekit_direct": ("direct_position_error_norm_m", "direct_velocity_error_norm_m_s"),
    "dsgp4_direct": ("sgp4_position_error_norm_m", "sgp4_velocity_error_norm_m_s"),
}
METRIC_COLUMNS = [f'{name}_{stat}' for name in ('position_error_m', 'velocity_error_m_s')
                  for stat in ('median', 'rmse', 'p95', 'p16', 'p84')]


def _statistics(values: pd.Series) -> dict[str, float]:
    vector = values.dropna().to_numpy(dtype=float)
    if len(vector) == 0:
        return {name: np.nan for name in ("median", "rmse", "p95", "p16", "p84")}
    return {
        "median": float(np.median(vector)),
        "rmse": float(np.sqrt(np.mean(vector**2))),
        "p95": float(np.quantile(vector, .95)),
        "p16": float(np.quantile(vector, .16)),
        "p84": float(np.quantile(vector, .84)),
    }


def horizon_summary(results: pd.DataFrame, bins_hours: tuple[float, ...] = HORIZON_BINS_H) -> pd.DataFrame:
    """Для каждого временного бина сохранить count, median, RMSE и квантили."""
    frame = results.copy()
    frame["horizon_bin_h"] = pd.cut(frame.horizon_seconds / 3600.0, bins=bins_hours, include_lowest=True)
    rows: list[dict[str, object]] = []
    for interval, group in frame.groupby("horizon_bin_h", observed=True):
        for model, (position_column, velocity_column) in MODELS.items():
            if position_column not in group.columns:
                continue
            valid = group[position_column].notna()
            if model == "dsgp4_direct":
                valid &= group.sgp4_status.eq("ok")
            subset = group.loc[valid]
            if subset.empty:
                continue
            row: dict[str, object] = {
                "horizon_bin_h": str(interval), "horizon_mid_h": float((interval.left + interval.right) / 2),
                "model": model, "pairs": len(subset),
            }
            for name, column in (("position_error_m", position_column), ("velocity_error_m_s", velocity_column)):
                row.update({f"{name}_{stat}": value for stat, value in _statistics(subset[column]).items()})
            rows.append(row)
    return pd.DataFrame(rows, columns=['horizon_bin_h', 'horizon_mid_h', 'model', 'pairs', *METRIC_COLUMNS])


def overall_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Общие метрики по каждому методу на его валидных парах."""
    rows: list[dict[str, object]] = []
    for model, (position_column, velocity_column) in MODELS.items():
        if position_column not in results.columns:
            continue
        valid = results[position_column].notna()
        if model == "dsgp4_direct":
            valid &= results.sgp4_status.eq("ok")
        subset = results.loc[valid]
        if subset.empty:
            continue
        row: dict[str, object] = {"model": model, "pairs": len(subset), "objects": subset.norad_id.nunique()}
        for name, column in (("position_error_m", position_column), ("velocity_error_m_s", velocity_column)):
            row.update({f"{name}_{stat}": value for stat, value in _statistics(subset[column]).items()})
        rows.append(row)
    return pd.DataFrame(rows, columns=['model', 'pairs', 'objects', *METRIC_COLUMNS])


def save_run(output_dir: str | Path, results: pd.DataFrame, metadata: dict[str, object]) -> None:
    """Сохранить результаты, временные и общие метрики одного сценария."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    results.to_parquet(target / "pairs.parquet", index=False)
    horizon_summary(results).to_csv(target / "horizon_summary.csv", index=False)
    overall_summary(results).to_csv(target / "overall_summary.csv", index=False)
    groups = {'real_unmodified': results.loc[results.sigma_unmodified],
              'real_floored': results.loc[results.sigma_complete & ~results.sigma_unmodified],
              'fallback': results.loc[~results.sigma_complete]}
    summaries = []
    counts = []
    for label, group in groups.items():
        counts.append({'sigma_group': label, 'pairs': len(group), 'objects': group.norad_id.nunique()})
        if not group.empty:
            table = overall_summary(group)
            table.insert(0, 'sigma_group', label)
            summaries.append(table)
    pd.DataFrame(counts).to_csv(target / 'sigma_group_counts.csv', index=False)
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(target / 'sigma_group_summary.csv', index=False)
    (target / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
