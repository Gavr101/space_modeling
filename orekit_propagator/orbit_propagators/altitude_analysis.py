"""Парные ошибки прогноза и разрезы по высоте опорных VCM."""
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import METRICS, matched_models
from .plotting import COLORS, FORECAST_ERROR_PLOTS, STYLE, set_error_scale
from .runner import read_parts
from .settings import R_EARTH


ALTITUDE_LABELS = {
    'arc_mean': 'Средняя по времени высота участка VCM',
    'arc_median': 'Медиана высот отсчётов участка VCM',
    'satellite_median': 'Медиана высот всех VCM спутника',
}
DEFAULT_ALTITUDE_EDGES_KM = (0, 650, 1000, 2000, 5000, 15000, np.inf)
POSITION_COLUMNS = [f'position_{axis}_km' for axis in 'xyz']
OBSERVATION_COLUMNS = ['observation_id', 'segment_id', 'norad_id', 'epoch_utc', *POSITION_COLUMNS]
PAIR_COLUMNS = ['initial_observation_id', 'reference_observation_id', 'norad_id', 'horizon_s']


def pair_altitudes(pairs: pd.DataFrame, observations: pd.DataFrame, mode: str) -> np.ndarray:
    """Назначить общую для обеих моделей высоту каждой паре VCM."""
    if mode not in ALTITUDE_LABELS:
        raise ValueError(f'Unknown altitude mode: {mode}')
    obs = observations.sort_values(['segment_id', 'epoch_utc']).copy()
    height = np.linalg.norm(obs[POSITION_COLUMNS].to_numpy(float), axis=1) - R_EARTH / 1000
    if mode == 'satellite_median':
        medians = obs.assign(height_km=height).groupby('norad_id').height_km.median()
        return medians.loc[pairs.norad_id].to_numpy()

    ids = pd.Index(obs.observation_id)
    start = ids.get_indexer(pairs.initial_observation_id)
    end = ids.get_indexer(pairs.reference_observation_id)
    segments = obs.segment_id.to_numpy()
    if np.any(start < 0) or np.any(end < 0):
        raise ValueError('Missing VCM endpoint')
    if np.any(start >= end) or np.any(segments[start] != segments[end]):
        raise ValueError('Invalid VCM arc')
    if mode == 'arc_median':
        return np.fromiter((np.median(height[i:j+1]) for i, j in zip(start, end)),
                           dtype=float, count=len(pairs))

    epochs = pd.to_datetime(obs.epoch_utc, utc=True)
    dt = epochs.groupby(obs.segment_id, sort=False).diff().dt.total_seconds().fillna(0)
    obs['area'] = dt * (height + np.r_[height[0], height[:-1]]) / 2
    integral = obs.groupby('segment_id', sort=False).area.cumsum().to_numpy()
    duration = (epochs.iloc[end].array - epochs.iloc[start].array).total_seconds()
    if np.any(duration <= 0):
        raise ValueError('Nonpositive VCM arc duration')
    return (integral[end] - integral[start]) / duration


def load_comparison_errors(report: Path, metrics: tuple[str, ...],
                           pair_columns=('horizon_s',)) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Читать ошибки на том же пересечении успешных пар, что и основной отчёт."""
    ids = pd.read_csv(report / 'matched_pair_ids.csv', dtype={'pair_id': str}).pair_id
    if ids.empty:
        return pd.DataFrame(), {}
    orekit = pd.read_parquet(report / 'Orekit_residuals.parquet',
                            columns=['pair_id', *pair_columns, *metrics]).set_index('pair_id').loc[ids]
    dsgp4 = pd.read_parquet(report / 'dSGP4_residuals.parquet',
                           columns=['pair_id', *metrics]).set_index('pair_id').loc[ids]
    return orekit[list(pair_columns)], {'Orekit': orekit[list(metrics)], 'dSGP4': dsgp4}


def load_altitude_comparison(report: Path, vcm: Path, sample: str, mode: str,
                             metrics: tuple[str, ...]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    pairs, models = load_comparison_errors(report, metrics, PAIR_COLUMNS)
    if pairs.empty:
        return pairs, models
    obs = pd.read_parquet(vcm / f'validation_{sample}_observations.parquet', columns=OBSERVATION_COLUMNS)
    return pairs.assign(altitude_km=pair_altitudes(pairs, obs, mode)), models


def ablation_comparisons(root: Path, report: Path, vcm: Path, sample: str,
                         scenarios, mode: str, metrics: tuple[str, ...]):
    """Сопоставлять full с каждым сценарием по отдельному пересечению."""
    scenario_root = root / f'validation_{sample}' / 'orekit'

    def load(name):
        predictions = scenario_root / name / 'predictions.parquet'
        snapshot = report / f'{name}_residuals.parquet'
        if predictions.is_file():
            return pd.read_parquet(predictions)
        if (predictions.parent / 'parts').is_dir():
            frame, _ = read_parts(predictions.parent)
            if not frame.empty:
                return frame
        if snapshot.is_file():
            return pd.read_parquet(snapshot)
        return pd.DataFrame()

    full = load('full')
    if full.empty:
        return
    full_heights = None
    for name in scenarios:
        frame = load(name)
        if frame.empty:
            continue
        matched, ids = matched_models({'full': full, name: frame})
        if not ids:
            continue
        if full_heights is None:
            observations = pd.read_parquet(vcm / f'validation_{sample}_observations.parquet',
                                           columns=OBSERVATION_COLUMNS)
            full_pairs = full.loc[full.status.eq('ok')].set_index('pair_id')
            full_heights = pd.Series(pair_altitudes(full_pairs, observations, mode), index=full_pairs.index)
        pairs = matched['full'].set_index('pair_id')[PAIR_COLUMNS]
        models = {label: table.set_index('pair_id')[list(metrics)] for label, table in matched.items()}
        yield name, pairs.assign(altitude_km=full_heights.loc[ids]), models, len(frame) < len(full)


def plot_altitude_distributions(pairs, models, cfg, metric, mode, altitude_edges_km,
                                horizon_windows_hours=None):
    """Ящики по высоте с общей шкалой Y между интервалами горизонта."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    edges = np.asarray(altitude_edges_km, dtype=float)
    if edges.size < 2 or not np.all(edges[:-1] < edges[1:]):
        raise ValueError('Altitude bounds must be strictly increasing')
    heights = pairs.altitude_km.to_numpy()
    bands = np.searchsorted(edges, heights, side='right') - 1
    if not np.isfinite(heights).all() or np.any((bands < 0) | (bands >= len(edges)-1)):
        raise ValueError('Altitude bounds must cover all pairs')
    horizons = pairs.horizon_s.to_numpy() / 3600
    ticks = np.arange(len(edges)-1)
    labels = [f'≥{a:g}' if np.isposinf(b) else f'{a:g}–{b:g}'
              for a, b in zip(edges[:-1], edges[1:])]
    if horizon_windows_hours is None:
        limits = cfg['horizon_edges_hours']
        horizon_windows_hours = [(lo, hi) for lo, hi in zip(limits[:-1], limits[1:])
                                 if np.any((lo < horizons) & (horizons <= hi))]
    if len(horizon_windows_hours) == 0:
        raise ValueError('At least one horizon window is required')
    if any(not (np.isfinite([lo, hi]).all() and 0 <= lo < hi) for lo, hi in horizon_windows_hours):
        raise ValueError('Horizon windows must satisfy 0 <= lower < upper')
    horizon_windows_hours = sorted(horizon_windows_hours)
    panel_count = len(horizon_windows_hours)
    long_window = (32, 72)
    ordinary = [i for i, window in enumerate(horizon_windows_hours) if window != long_window]
    wide_row = len(ordinary) < panel_count
    columns = min(2, panel_count)
    column_rows = (len(ordinary) + columns - 1) // columns
    rows = column_rows + wide_row
    figure_height = 2.55*rows + 1
    values = {name: frame[metric].to_numpy(float) for name, frame in models.items()}
    selected_windows = [(lo < horizons) & (horizons <= hi) for lo, hi in horizon_windows_hours]
    shown = np.logical_or.reduce(selected_windows)
    all_values = np.concatenate([x[shown] for x in values.values()])
    norad = pairs.norad_id.to_numpy()
    title, ylabel = FORECAST_ERROR_PLOTS.get(metric, (METRICS[metric], METRICS[metric]))
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(5.9*columns, figure_height), layout='constrained')
        grid = fig.add_gridspec(rows, columns)
        fig.get_layout_engine().set(rect=(0, 0, 1, 1 - .77/figure_height))
        panels = {(i % column_rows, i // column_rows): panel
                  for i, panel in enumerate(ordinary)}
        if wide_row:
            panels[column_rows, 0] = horizon_windows_hours.index(long_window)
        shared = None
        for (row, col), panel in sorted(panels.items()):
            cell = grid[row, :] if wide_row and row == column_rows else grid[row, col]
            ax = fig.add_subplot(cell, sharey=shared)
            if shared is None:
                shared = ax
            scale = set_error_scale(ax, metric, all_values, cfg, signed_ticks=9)
            lo, hi = horizon_windows_hours[panel]
            in_window = selected_windows[panel]
            ax.set_title(f'Горизонт ({lo:g}, {hi:g}] ч', loc='left', fontweight='bold', pad=10)
            if not in_window.any():
                ax.text(.5, .5, 'Нет общих пар', transform=ax.transAxes, ha='center', va='center')
            counts = []
            for i in ticks:
                selected = (bands == i) & in_window
                count = int(selected.sum())
                counts.append(f'{labels[i]}\n{count}/{np.unique(norad[selected]).size}' if count else labels[i])
                if not count:
                    continue
                for (samples, offset, color) in zip(values.values(), (-.18, .18), COLORS):
                    x = samples[selected]
                    pos = i + offset
                    if count < cfg['small_group_points_below']:
                        ax.scatter(pos + np.linspace(-.06, .06, count) if count > 1 else [pos],
                                   x, color=color, s=13, alpha=.75)
                    else:
                        q = np.quantile(x, [.05, .25, .50, .75, .95])
                        box = dict(zip(['whislo', 'q1', 'med', 'q3', 'whishi'], q), fliers=[])
                        ax.bxp([box], positions=[pos], widths=.29, showfliers=False, patch_artist=True,
                               boxprops={'facecolor': color, 'edgecolor': color, 'alpha': .65},
                               whiskerprops={'color': color}, capprops={'color': color},
                               medianprops={'color': '#222222'})
            ax.set_xticks(ticks, counts)
            ax.set_xlim(-.5, len(ticks)-.5)
            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
        fig.suptitle(f'{title} по высоте', y=1 - .07/figure_height, fontweight='bold')
        fig.text(.5, 1 - .30/figure_height, f'{ALTITUDE_LABELS[mode]} · {scale}',
                 va='top', ha='center', fontsize=9, color='#505050')
        fig.legend([Patch(color=color, alpha=.65) for color in COLORS[:len(values)]],
                   list(values), loc='upper center', bbox_to_anchor=(.5, 1 - .49/figure_height),
                   ncol=len(values), borderaxespad=0)
        fig.supxlabel('Высота, км · Под интервалом указано число пар / число КА')
    return fig
