"""Сопоставление сценариев только на одинаковых успешно рассчитанных VCM-парах."""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plotting import plot_scenario_curves
from .results import horizon_summary


def save_scenario_comparison(scenarios: dict[str, Path], output_dir: Path) -> pd.DataFrame:
    """Построить matched-pair таблицы и график для gravity/force серии."""
    frames = {name: pd.read_parquet(path / "pairs.parquet") for name, path in scenarios.items()}
    provenance = {name: json.loads((path / 'run.json').read_text('utf-8')) for name, path in scenarios.items()}
    first = next(iter(provenance.values()))['fingerprint']
    for info in provenance.values():
        if info['status'] != 'complete':
            raise RuntimeError('Cannot compare an incomplete scenario')
        other = info['fingerprint']
        for key in ('input_manifest', 'code_sha256', 'runtime', 'sigma_policy', 'ekf_numerical_policy', 'ekf_chain_policy', 'model_data', 'selected_pair_ids', 'numerics'):
            if first[key] != other[key]:
                raise RuntimeError(f'Scenario provenance mismatch: {key}')
    keys = ("pair_id",)
    common = None
    for frame in frames.values():
        pairs = set(frame.pair_id)
        common = pairs if common is None else common & pairs
    if not common:
        raise RuntimeError("No common successful VCM pairs across scenarios.")
    matched: dict[str, pd.DataFrame] = {}
    for name, frame in frames.items():
        if frame.pair_id.duplicated().any():
            raise RuntimeError('Duplicate pair_id in results')
        mask = frame.pair_id.isin(common)
        matched[name] = frame.loc[mask].copy()
    columns = ['initial_observation_id', 'reference_observation_id', 'epoch_utc', 'horizon_seconds',
               *[f'raw_initial_state_{i}_si' for i in range(6)]]
    reference = next(iter(matched.values())).set_index('pair_id').sort_index()[columns]
    for frame in matched.values():
        if not reference.equals(frame.set_index('pair_id').sort_index()[columns]):
            raise RuntimeError('Scenario initial VCM/state mismatch')
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'pair_id': sorted(common)}).to_csv(output_dir / 'matched_pair_ids.csv', index=False)
    (output_dir / 'comparison.json').write_text(json.dumps({'config_keys': {name: info['config_key'] for name, info in provenance.items()},
         'matched_pairs': len(common), 'input_manifest': first['input_manifest']}, indent=2), encoding='utf-8')
    rows = []
    bins = []
    for name, frame in matched.items():
        position = frame.direct_position_error_norm_m.to_numpy(dtype=float)
        velocity = frame.direct_velocity_error_norm_m_s.to_numpy(dtype=float)
        rows.append({
            "scenario": name, "matched_pairs": len(frame), "objects": frame.norad_id.nunique(),
            "position_median_m": float(np.median(position)),
            "position_rmse_m": float(np.sqrt(np.mean(position**2))),
            "position_p95_m": float(np.quantile(position, .95)),
            "velocity_median_m_s": float(np.median(velocity)),
            "velocity_rmse_m_s": float(np.sqrt(np.mean(velocity**2))),
            "velocity_p95_m_s": float(np.quantile(velocity, .95)),
        })
        summary = horizon_summary(frame)
        summary = summary.loc[summary.model.eq("orekit_direct")].copy()
        summary.insert(0, "scenario", name)
        bins.append(summary)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "matched_summary.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(output_dir / "matched_horizon_summary.csv", index=False)
    figure = plot_scenario_curves(matched)
    figure.savefig(output_dir / "matched_position_errors.png", dpi=160)
    plt.close(figure)
    return summary
