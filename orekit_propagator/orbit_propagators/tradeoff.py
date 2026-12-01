"""Точность и стоимость расчёта по интервалам горизонта прогноза."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ._lm import FIT_PROTOCOL
from .analysis import bin_indices, residuals
from .gravity_ablation import gravity_scenarios
from .planning import DSGP4_SCENARIO
from .plotting import COLORS, STYLE, rolling_error_quantiles
from .provenance import fingerprint
from .runner import read_parts


METRICS = {
    'position_error_m': ('Норма ошибки положения', '‖δr‖, м'),
    'velocity_error_m_s': ('Норма ошибки скорости', '‖δv‖, м/с'),
}
X_LABEL = 'Время расчёта / горизонт прогноза, с/с'
QUANTILES = (.25, .5, .75)
# Horizontal and vertical bands share the model color but differ in opacity.
BANDS = (('x', .13), ('y', .23))
# Index by configured horizon bin, including bins with no observations.
HORIZON_MARKERS = (
    ('.', 'circle'), ('o', 'circle-open'),
    ('^', 'triangle-up'), ('s', 'square'), ('p', 'pentagon'), ('h', 'hexagon'),
    ((8, 2, 0), 'asterisk'), ('*', 'star'), ((6, 1, 0), 'hexagram'),
)


def _timed_predictions(folder: Path, *, check_fit: bool = False) -> pd.DataFrame:
    path = folder / 'manifest.json'
    if not path.is_file():
        return pd.DataFrame()
    manifest = json.loads(path.read_text('utf-8'))
    config = manifest['configuration']
    if fingerprint(config) != manifest['fingerprint']:
        raise ValueError(f'Invalid result manifest: {path}')
    if check_fit and config.get('inputs', {}).get('dsgp4_model', {}).get('protocol') != FIT_PROTOCOL:
        return pd.DataFrame()

    combined = folder / 'predictions.parquet'
    if combined.is_file():
        frame = pd.read_parquet(combined, columns=[
            'pair_id', 'start_id', 'reference_observation_id', 'horizon_s', 'status',
            *[f'{side}_{i}_si' for side in ('predicted', 'reference') for i in range(6)],
        ])
        # Each forecast start has one committed run time, shared by its VCM pairs.
        def read_time(start_id):
            file = folder / 'parts' / f'{start_id}.json'
            meta = json.loads(file.read_text('utf-8'))
            if meta['start_id'] != start_id or meta['fingerprint'] != manifest['fingerprint']:
                raise ValueError(f'Incompatible timing record: {file}')
            return meta.get('elapsed_seconds')

        start_ids = frame.loc[frame.status.eq('ok'), 'start_id'].unique()
        with ThreadPoolExecutor(max_workers=8) as pool:
            durations = dict(zip(start_ids, pool.map(read_time, start_ids)))
    else:
        frame, diagnostics = read_parts(folder)
        if frame.empty:
            return frame
        if any(meta['fingerprint'] != manifest['fingerprint'] for meta in diagnostics):
            raise ValueError(f'Incompatible timing records: {folder}')
        durations = {meta['start_id']: meta.get('elapsed_seconds') for meta in diagnostics}

    errors = residuals(frame).set_index('pair_id')
    elapsed = pd.to_numeric(errors.start_id.map(durations))
    normalization = errors.horizon_s
    if config['model'] == 'orekit':
        # T covers all targets from this start, including targets outside the
        # matched cohort. With t(h) = T*h/H, the resulting ratio is T/H.
        normalization = errors.start_id.map(frame.groupby('start_id').horizon_s.max())
    timed = errors[['start_id', 'reference_observation_id', 'horizon_s', *METRICS]].assign(
        elapsed_seconds=elapsed, normalization_horizon_s=normalization)
    # Keep total coverage even when a historical start has no measured duration.
    timed.attrs['completed_pairs'] = len(frame)
    return timed


def _compute_ratio(frame):
    duration = frame.get('normalization_horizon_s', frame.horizon_s)
    return frame.elapsed_seconds.to_numpy(float) / duration.to_numpy(float)


def binned_tradeoff(frame: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    """Медианы и межквартильные интервалы по обеим осям."""
    horizon = frame.horizon_s.to_numpy(float)
    bins = bin_indices(horizon, edges)
    costs = _compute_ratio(frame)
    valid = np.isfinite(costs) & (costs > 0)
    rows = []
    for index in np.unique(bins[valid]):
        keep = valid & (bins == index)
        group = frame.loc[keep]
        x = np.quantile(costs[keep], QUANTILES)
        for metric in METRICS:
            values = group[metric].to_numpy(float)
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f'Invalid error norm: {metric}')
            y = np.quantile(values, QUANTILES)
            rows.append(dict(metric=metric, bin_index=index, lo_h=edges[index], hi_h=edges[index+1],
                             pairs=len(group), starts=group.start_id.nunique(),
                             x25=x[0], x50=x[1], x75=x[2],
                             y25=y[0], y50=y[1], y75=y[2]))
    return pd.DataFrame(rows)


def rolling_tradeoff(frame, edges, *, window_octaves=1., minimum_pairs=25):
    """Сгладить обе координаты в одном скользящем окне по горизонту."""
    costs = _compute_ratio(frame)
    keep = np.isfinite(costs) & (costs > 0)
    if not keep.any():
        return pd.DataFrame()
    hours = frame.horizon_s.to_numpy(float)[keep] / 3600
    centers = np.unique(np.geomspace(hours.min(), hours.max(), 180))
    values = np.column_stack((costs[keep], frame.loc[keep, list(METRICS)].to_numpy(float)))
    lower, median, upper = rolling_error_quantiles(
        hours, values, centers, window_octaves=window_octaves, minimum_pairs=minimum_pairs,
        percentiles=QUANTILES)
    indices = bin_indices(centers * 3600, edges)
    return pd.concat([
        pd.DataFrame(dict(metric=metric, horizon_h=centers, bin_index=indices,
                          lo_h=np.asarray(edges)[indices], hi_h=np.asarray(edges)[indices + 1],
                          x25=lower[:, 0], x50=median[:, 0], x75=upper[:, 0],
                          y25=lower[:, j], y50=median[:, j], y75=upper[:, j]))
        for j, metric in enumerate(METRICS, 1)
    ], ignore_index=True)


def load_timed_frames(cfg: dict, root: Path, study: str, sample: str):
    """Проверенные прогнозы с измеренным временем запуска."""
    folder = root / f'validation_{sample}'
    if study == 'comparison':
        specs = {'Orekit': folder / 'orekit' / 'full', 'dSGP4': folder / 'dsgp4' / DSGP4_SCENARIO}
    elif study == 'ablation':
        specs = {name: folder / 'orekit' / name for name in cfg['ablation']['scenarios']}
    else:
        raise ValueError(f'Unknown study: {study}')
    planned = pd.read_parquet(root / 'plans' / f'validation_{sample}' / 'pairs.parquet',
                              columns=['pair_id', 'start_id', 'reference_observation_id', 'horizon_s'])
    planned = planned.set_index('pair_id', verify_integrity=True)
    frames, incomplete = {}, set()
    identifiers = list(planned.columns)
    for model, path in specs.items():
        frame = _timed_predictions(path, check_fit=model == 'dSGP4')
        if frame.empty:
            continue
        if (frame.index.has_duplicates or not frame.index.isin(planned.index).all()
                or not frame[identifiers].equals(planned.loc[frame.index, identifiers])):
            raise ValueError(f'Invalid forecast pair identities: {path}')
        if frame.attrs['completed_pairs'] != len(planned):
            incomplete.add(model)
        timed = frame.loc[np.isfinite(frame.elapsed_seconds) & frame.elapsed_seconds.gt(0)]
        if not timed.empty:
            frames[model] = timed
    return frames, incomplete, planned.index, specs


def load_tradeoff(cfg: dict, root: Path, study: str, sample: str, *,
                  window_octaves=1., minimum_pairs=25):
    """Сводка из сохранённых прогнозов и диагностик по стартам."""
    frames, incomplete, planned_ids, specs = load_timed_frames(cfg, root, study, sample)

    # Mature ablations share a fixed cohort. Live runs use the available subset
    # of that cohort so they don't change the already completed curves.
    cohort = [model for model in frames if study == 'comparison' or model not in incomplete] or list(frames)
    common = planned_ids
    for model in cohort:
        common = common.intersection(frames[model].index, sort=False)
    binned, rolling = [], []
    for index, model in enumerate(specs):
        if model not in frames:
            continue
        frame = frames[model].loc[common.intersection(frames[model].index, sort=False)]
        metadata = dict(model=model, model_index=index, partial=model in incomplete)
        stats = binned_tradeoff(frame, cfg['horizon_edges_hours'])
        if not stats.empty:
            binned.append(stats.assign(**metadata))
            curves = rolling_tradeoff(frame, cfg['horizon_edges_hours'],
                                      window_octaves=window_octaves, minimum_pairs=minimum_pairs)
            if not curves.empty and curves.x50.notna().any():
                rolling.append(curves.assign(**metadata))
    summary = pd.concat(binned, ignore_index=True) if binned else pd.DataFrame()
    curves = pd.concat(rolling, ignore_index=True) if rolling else pd.DataFrame()
    present = set(summary.model) if not summary.empty else set()
    return summary, curves, [model for model in specs if model not in present]


def _curve_label(model, group):
    return f'{model} (частично)' if group.partial.iloc[0] else model


def tradeoff_plot_groups(summary, study):
    """Группы графиков с общей базовой кривой full для абляции."""
    if study != 'ablation':
        return [('', '', summary)]
    gravity = summary.model.isin(gravity_scenarios())
    baseline = summary.model.eq('full')
    return [
        ('force_models', 'Модели отдельных возмущений', summary.loc[~gravity]),
        ('gravity', 'Усечения поля EGM2008', summary.loc[baseline | gravity]),
    ]


def _spread_errors(table, axis):
    median = table[f'{axis}50'].to_numpy()
    return median-table[f'{axis}25'].to_numpy(), table[f'{axis}75'].to_numpy()-median


def _axis_scale(table, axis):
    return 'log' if table[f'{axis}25'].dropna().gt(0).all() else 'linear'


def _quartile_band(group, axis):
    """Полигоны смежных окон с общим направлением обхода при разворотах кривой."""
    transverse_axis = 'y' if axis == 'x' else 'x'
    base, lower, upper = group[[f'{transverse_axis}50', f'{axis}25', f'{axis}75']].to_numpy().T
    valid = np.isfinite(base) & np.isfinite(lower) & np.isfinite(upper)
    start = np.flatnonzero(valid[:-1] & valid[1:] & (base[:-1] != base[1:]))
    end = start + 1
    ascending = base[start] < base[end]
    left = np.where(ascending, start, end)
    right = np.where(ascending, end, start)
    corners = np.stack([
        np.column_stack((base[left], lower[left])),
        np.column_stack((base[right], lower[right])),
        np.column_stack((base[right], upper[right])),
        np.column_stack((base[left], upper[left])),
    ], axis=1)
    return corners[..., ::-1] if axis == 'x' else corners


def _horizons(table):
    return (table.loc[table.x50.notna(), ['bin_index', 'lo_h', 'hi_h']]
            .drop_duplicates().sort_values('bin_index'))


def _figure_title(metric, group_title, rolling, separator):
    title = METRICS[metric][0]
    subtitle = 'Скользящее окно · полосы P25–P75' if rolling else 'Интервалы горизонта · усы P25–P75'
    return separator.join(filter(None, [title, group_title, subtitle]))


def plot_tradeoff_interactive(summary, metric, *, group_title='', rolling=False):
    import plotly.graph_objects as go
    from plotly.colors import hex_to_rgb

    table = summary.loc[summary.metric.eq(metric)]
    fig = go.Figure()
    order = 'horizon_h' if rolling else 'bin_index'
    for model, group in table.groupby('model', sort=False):
        group = group.sort_values(order)
        style = int(group.model_index.iloc[0])
        color = COLORS[style % len(COLORS)]
        label = _curve_label(model, group)
        line = dict(color=color, width=2.2 if style == 0 else 1.5,
                    dash='dash' if group.partial.iloc[0] else 'solid')
        if rolling:
            for axis, opacity in BANDS:
                corners = _quartile_band(group, axis)
                if len(corners):
                    # Plotly closes each quadrilateral at its NaN separator.
                    paths = np.full((len(corners), 5, 2), np.nan)
                    paths[:, :4] = corners
                    x, y = paths.reshape(-1, 2).T
                    red, green, blue = hex_to_rgb(color)
                    fig.add_scatter(x=x, y=y, mode='lines', fill='toself',
                        fillcolor=f'rgba({red},{green},{blue},{opacity})', line=dict(width=0, simplify=False),
                        hoverinfo='skip', showlegend=False, legendgroup=model, name=label)
            fig.add_scatter(x=group.x50.to_numpy(), y=group.y50.to_numpy(), mode='lines',
                name=label, legendgroup=model, line=line, connectgaps=False,
                customdata=group[['horizon_h', 'x25', 'x75', 'y25', 'y75']].to_numpy(),
                hovertemplate=('Центр окна %{customdata[0]:.3g} ч'
                    '<br>Время %{x:.3g} [%{customdata[1]:.3g}, %{customdata[2]:.3g}]'
                    '<br>Ошибка %{y:.3g} [%{customdata[3]:.3g}, %{customdata[4]:.3g}]'))
            continue
        xlow, xhigh = _spread_errors(group, 'x')
        ylow, yhigh = _spread_errors(group, 'y')
        custom = group[['lo_h', 'hi_h', 'pairs', 'starts', 'x25', 'x75', 'y25', 'y75']].to_numpy()
        fig.add_scatter(x=group.x50.to_numpy(), y=group.y50.to_numpy(), name=label,
            mode='lines+markers', legendgroup=model, customdata=custom, connectgaps=False,
            marker=dict(color=color, symbol=[HORIZON_MARKERS[i][1] for i in group.bin_index],
                        size=9, line=dict(width=1.5)), line=line,
            error_x=dict(array=xhigh, arrayminus=xlow, symmetric=False, thickness=.8, width=2, color=color),
            error_y=dict(array=yhigh, arrayminus=ylow, symmetric=False, thickness=.8, width=2, color=color),
            hovertemplate=('Горизонт (%{customdata[0]:g}, %{customdata[1]:g}] ч'
                '<br>Пар %{customdata[2]:,.0f} · стартов %{customdata[3]:,.0f}'
                '<br>Время %{x:.3g} [%{customdata[4]:.3g}, %{customdata[5]:.3g}]'
                '<br>Ошибка %{y:.3g} [%{customdata[6]:.3g}, %{customdata[7]:.3g}]'))
    if rolling:
        # Keep every median above the bands, including bands of other models.
        fig.data = tuple(sorted(fig.data, key=lambda trace: trace.fill != 'toself'))
    else:
        for row in _horizons(table).itertuples():
            fig.add_scatter(x=[None], y=[None], mode='markers', legend='legend2',
                            name=f'{row.lo_h:g}–{row.hi_h:g}', hoverinfo='skip',
                            marker=dict(color='#333333', symbol=HORIZON_MARKERS[row.bin_index][1],
                                        size=9, line=dict(width=1.5)))
        fig.update_layout(legend2=dict(title_text='Горизонт, ч', orientation='h', x=0, y=1.02,
                                      yanchor='bottom', itemclick=False, itemdoubleclick=False))
    title = _figure_title(metric, group_title, rolling, '<br>')
    fig.update_layout(title=title, xaxis_title=X_LABEL, yaxis_title=METRICS[metric][1],
                      template='plotly_white', height=665 if table.model.nunique() > 5 else 550,
                      legend=dict(orientation='h', x=0, y=-.25, groupclick='togglegroup'),
                      margin=dict(t=(120 if group_title else 90) if rolling else
                                    (150 if group_title else 120), b=115), hovermode='closest')
    for axis in ('x', 'y'):
        scale = _axis_scale(table, axis)
        fig.layout[f'{axis}axis'].update(type=scale, rangemode='tozero' if scale == 'linear' else 'normal')
    return fig


def plot_tradeoff_static(summary, metric, *, group_title='', rolling=False):
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as PlotPath

    table = summary.loc[summary.metric.eq(metric)]
    count = table.model.nunique()
    order = 'horizon_h' if rolling else 'bin_index'
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.8, 5.85 if count > 5 else 5.0), layout='constrained')
        for model, group in table.groupby('model', sort=False):
            group = group.sort_values(order)
            style = int(group.model_index.iloc[0])
            color = COLORS[style % len(COLORS)]
            linestyle = '--' if group.partial.iloc[0] else '-'
            linewidth = 1.7 if style == 0 else 1.15
            label = _curve_label(model, group)
            if rolling:
                for axis, opacity in BANDS:
                    corners = _quartile_band(group, axis)
                    if len(corners):
                        ax.add_patch(PathPatch(PlotPath.make_compound_path_from_polys(corners),
                            facecolor=to_rgba(color, opacity), edgecolor='none', zorder=1))
                ax.plot(group.x50, group.y50, color=color, linestyle=linestyle,
                        linewidth=linewidth, label=label, zorder=3)
                continue
            ax.errorbar(group.x50.to_numpy(), group.y50.to_numpy(),
                        xerr=np.vstack(_spread_errors(group, 'x')),
                        yerr=np.vstack(_spread_errors(group, 'y')),
                        color=color, ecolor=to_rgba(color, .40), elinewidth=.8, capsize=2,
                        linestyle=linestyle, linewidth=linewidth, label=label)
            for row in group.itertuples():
                ax.plot(row.x50, row.y50, linestyle='none', marker=HORIZON_MARKERS[row.bin_index][0],
                        fillstyle='none' if row.bin_index == 1 else 'full', markersize=5.5,
                        color=color, zorder=4)
        ax.set_xscale(_axis_scale(table, 'x'))
        ax.set_yscale(_axis_scale(table, 'y'))
        if ax.get_xscale() == 'linear':
            ax.set_xlim(left=0)
        if ax.get_yscale() == 'linear':
            ax.set_ylim(bottom=0)
        ax.set(xlabel=X_LABEL, ylabel=METRICS[metric][1])
        ax.set_title(_figure_title(metric, group_title, rolling, chr(10)), loc='left', fontweight='bold')
        ax.grid(color='#D9E0E7', linewidth=.65, alpha=.8)
        ax.set_axisbelow(True)
        if not rolling:
            horizon_handles = [
                Line2D([], [], linestyle='none', marker=HORIZON_MARKERS[row.bin_index][0],
                       fillstyle='none' if row.bin_index == 1 else 'full', color='#333333', markersize=6,
                       label=f'{row.lo_h:g}–{row.hi_h:g}')
                for row in _horizons(table).itertuples()
            ]
            fig.legend(handles=horizon_handles, loc='outside upper center', title='Горизонт, ч',
                       ncol=min(9, max(1, len(horizon_handles))), fontsize=8,
                       columnspacing=1.05, handletextpad=.3)
        fig.legend(loc='outside lower center', ncol=min(4, max(1, count)), fontsize=8.5)
    return fig
