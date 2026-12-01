"""Статистики и парные версии графиков русских отчётов о прогнозе."""

import numpy as np
import pandas as pd

from .altitude_analysis import (
    ALTITUDE_LABELS, DEFAULT_ALTITUDE_EDGES_KM, ablation_comparisons, load_altitude_comparison,
)
from .force_analysis import FORCE_LABELS
from .gravity_ablation import gravity_scenarios
from .plotting import COLORS, FORECAST_ERROR_PLOTS, STYLE, rolling_error_quantiles
from .tradeoff import load_timed_frames


NORM_METRICS = ('position_error_m', 'velocity_error_m_s')
METRICS = {
    **{key: FORECAST_ERROR_PLOTS[key] for key in NORM_METRICS},
    'abs_radial_error_m': ('Модуль радиальной ошибки положения', '|Δr_R|, м'),
    'abs_along_track_error_m': ('Модуль продольной ошибки положения', '|Δr_T|, м'),
    'abs_cross_track_error_m': ('Модуль нормальной ошибки положения', '|Δr_N|, м'),
}
HORIZONS = ('[1, 6] ч', '[12, 24] ч', '(24, 72] ч')
HEIGHT_WINDOW_KM = 400
MINIMUM_PAIRS = 25
PAIRED_POINT_LIMIT = 700
HEIGHT_POINT_LIMIT = 720
ALTITUDE_CMAP = 'cividis'
NOTEBOOK_WIDTH_PX = 960
DETAIL_PANEL_HEIGHT_IN = 7.6
DETAIL_PLOTLY_AXES_PX = 400
GRAVITY = tuple(gravity_scenarios())
LABELS = {
    'Orekit': 'Orekit · полная модель',
    'dSGP4': 'dSGP4 · подгонка по начальному VCM',
    'full': 'Orekit · полная модель (EGM2008 70×70)',
    **{name: f'Отключено · {label.lower()}' for name, label in FORCE_LABELS.items()},
    'exponential_atmosphere': 'Экспоненциальная атмосфера',
    **{name: f'EGM2008 {name.removeprefix("gravity_").replace("x", "×")}' for name in GRAVITY},
}
MODEL_COLORS = dict(zip(('full', *FORCE_LABELS, 'exponential_atmosphere', *GRAVITY), COLORS))
MODEL_COLORS.update(Orekit=COLORS[0], dSGP4=COLORS[1])


def horizon_masks(hours):
    return ((1 <= hours) & (hours <= 6),
            (12 <= hours) & (hours <= 24),
            (24 < hours) & (hours <= 72))


def load_forecast_groups(cfg, root, report, vcm, study, sample, altitude_mode):
    """Группы имеют общие пары; попарные диаграммы используют свои пересечения."""
    metrics = tuple(METRICS)
    if study == 'comparison':
        pairs, models = load_altitude_comparison(report, vcm, sample, altitude_mode, metrics)
        if pairs.empty:
            return [], [], ['Orekit / dSGP4']
        return [('', pairs, models)], [(pairs, models)], []

    scenarios = [name for name in cfg['ablation']['scenarios'] if name != 'full']
    matched = {name: (pairs, models) for name, pairs, models, _ in ablation_comparisons(
        root, report, vcm, sample, scenarios, altitude_mode, metrics)}
    groups = []
    for title, names in (
        ('Усечения статического поля EGM2008', [name for name in GRAVITY if name in matched]),
        ('Другие абляции Orekit', [name for name in matched if name not in GRAVITY]),
    ):
        if not names:
            continue
        pairs, first = matched[names[0]]
        ids = pairs.index
        for name in names[1:]:
            ids = ids.intersection(matched[name][0].index, sort=False)
        if len(ids):
            models = {'full': first['full'].loc[ids]}
            models.update((name, matched[name][1][name].loc[ids]) for name in names)
            groups.append((title, pairs.loc[ids], models))
    return groups, list(matched.values()), [name for name in scenarios if name not in matched]


def height_quantiles(heights, values, minimum=MINIMUM_PAIRS, width=HEIGHT_WINDOW_KM):
    """P25, медиана и P75 в фиксированном окне, центрированном по высоте."""
    order = np.argsort(heights, kind='stable')
    heights, values = np.asarray(heights)[order], np.asarray(values)[order]
    if not len(heights):
        return np.empty(0), np.empty((3, 0, *values.shape[1:]))
    steps = max(2, int(np.ceil((heights[-1] - heights[0]) / (width / 8))) + 1)
    centers = np.unique(np.linspace(heights[0], heights[-1], steps))
    left = np.searchsorted(heights, centers - width / 2, side='left')
    right = np.searchsorted(heights, centers + width / 2, side='right')
    result = np.full((3, len(centers), *values.shape[1:]), np.nan)
    for index in np.flatnonzero(right - left >= minimum):
        result[:, index] = np.quantile(values[left[index]:right[index]], [.25, .5, .75], axis=0)
    return centers, result


def paired_quantiles(x, y):
    """Скользящее окно по рангу базовой ошибки, одинаковое для двух моделей."""
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    width = min(len(x), max(MINIMUM_PAIRS, int(np.ceil(.05 * len(x)))))
    starts = np.unique(np.linspace(0, len(x) - width, 121, dtype=int))
    centers = [np.median(x[i:i + width]) for i in starts]
    quartiles = [np.quantile(y[i:i + width], [.25, .5, .75]) for i in starts]
    return np.asarray(centers), np.asarray(quartiles).T


def _caption(title, group, detail):
    return ' · '.join(filter(None, (title, group))), detail


def _altitude_color_scale(altitude):
    from matplotlib.colors import LogNorm, Normalize

    lo, hi = altitude.min(), altitude.max()
    hi = hi if hi > lo else lo + 1.
    if lo > 0:
        norm = LogNorm(vmin=lo, vmax=hi, clip=True)
        ticks = np.geomspace(lo, hi, 6)
    else:
        norm = Normalize(vmin=lo, vmax=hi, clip=True)
        ticks = np.linspace(lo, hi, 6)
    return norm, np.unique(np.clip(np.round(ticks, 1), lo, hi))


class FigurePair:
    """Один набор панелей и одна легенда для двух способов отображения."""

    def __init__(self, panels, caption, *, columns, legend_rows=1, sharex=False, sharey=False,
                 panel_width=5.4, panel_height=3.55, min_plotly_axes_height=0):
        import matplotlib.pyplot as plt
        from plotly.subplots import make_subplots

        self.columns = columns
        self.legend_keys = set()
        rows = (len(panels) + columns - 1) // columns
        width, height = panel_width * columns, panel_height * rows + .9 + .32 * legend_rows
        margin = dict(t=70, b=48 + 18 * legend_rows, l=66, r=34)
        plotly_height = max(round(NOTEBOOK_WIDTH_PX * height / width),
                            min_plotly_axes_height + margin['t'] + margin['b'])
        with plt.rc_context(STYLE):
            self.static, axes = plt.subplots(
                rows, columns, squeeze=False, figsize=(width, height),
                sharex=sharex, sharey=sharey, layout='constrained')
        self.axes = axes.ravel()
        for ax in self.axes[len(panels):]:
            ax.set_visible(False)
        self.static.suptitle(caption[0] + '\n' + caption[1], fontsize=11, fontweight='bold')
        self.interactive = make_subplots(
            rows, columns, subplot_titles=[title for title, _, _ in panels],
            shared_xaxes='all' if sharex else False, shared_yaxes='all' if sharey else False,
            horizontal_spacing=.11, vertical_spacing=min(.15, .41 / rows))
        for index, (title, xlabel, ylabel) in enumerate(panels):
            ax = self.axes[index]
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.grid(alpha=.22)
            row, col = self.location(index)
            self.interactive.update_xaxes(title_text=xlabel.replace('\n', '<br>'), row=row, col=col)
            self.interactive.update_yaxes(title_text=ylabel.replace('\n', '<br>'), row=row, col=col)
        for index in range(len(panels), rows * columns):
            row, col = self.location(index)
            self.interactive.update_xaxes(visible=False, row=row, col=col)
            self.interactive.update_yaxes(visible=False, row=row, col=col)
        self.interactive.update_layout(
            template='plotly_white', title=dict(
                text=f'{caption[0]}<br><sup>{caption[1]}</sup>', x=.5, xanchor='center',
                y=.97, yanchor='top', font=dict(size=17)),
            autosize=True, height=plotly_height, margin=margin,
            legend=dict(orientation='h', yanchor='bottom', y=.01, yref='container',
                        x=.5, xanchor='center', xref='container', groupclick='togglegroup',
                        entrywidthmode='fraction', entrywidth=1 / 3),
        )
        self.interactive.update_annotations(font_size=14)
        self.interactive.update_xaxes(title_font_size=12, tickfont_size=11)
        self.interactive.update_yaxes(title_font_size=12, tickfont_size=11)

    def location(self, index):
        row, col = divmod(index, self.columns)
        return row + 1, col + 1

    def add(self, index, trace):
        row, col = self.location(index)
        self.interactive.add_trace(trace, row=row, col=col)

    def show_legend(self, name):
        show = name not in self.legend_keys
        self.legend_keys.add(name)
        return show

    def log_axis(self, axis):
        for ax in self.axes:
            ax.set(**{f'{axis}scale': 'log'})
        update = self.interactive.update_xaxes if axis == 'x' else self.interactive.update_yaxes
        update(type='log')

    def altitude_colorbar(self, color_norm, ticks):
        from matplotlib.cm import ScalarMappable
        from matplotlib.ticker import FormatStrFormatter

        self.static.colorbar(ScalarMappable(norm=color_norm, cmap=ALTITUDE_CMAP),
                             ax=self.axes.tolist(), label='Высота, км', ticks=ticks,
                             format=FormatStrFormatter('%g'), fraction=.035, pad=.025)
        self.interactive.update_layout(
            coloraxis=dict(colorscale=ALTITUDE_CMAP, cmin=0, cmax=1, colorbar=dict(
                title=dict(text='Высота, км', side='right'), tickvals=color_norm(ticks),
                ticktext=[f'{tick:g}' for tick in ticks], thickness=14)),
            margin_r=94,
        )

    def band(self, index, centers, quantiles, name, color, *, horizontal=False,
             markers=True, line_width=1.65, fill_alpha=.19):
        import plotly.graph_objects as go
        from plotly.colors import hex_to_rgb

        low, middle, high = quantiles
        ax = self.axes[index]
        value_scale = ax.get_xscale() if horizontal else ax.get_yscale()
        if value_scale == 'log':
            low, middle, high = np.where(quantiles > 0, quantiles, np.nan)
        if not np.isfinite(middle).any():
            return False
        fill = ax.fill_betweenx if horizontal else ax.fill_between
        fill(centers, low, high, color=color, alpha=fill_alpha, linewidth=0, zorder=2)
        x, y = (middle, centers) if horizontal else (centers, middle)
        ax.plot(x, y, color=color, linewidth=line_width, marker='.' if markers else None,
                markersize=2, label=name, zorder=3)
        valid = np.flatnonzero(np.isfinite(low) & np.isfinite(high))
        runs = np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
        edge, coords = [], []
        for run in runs:
            edge.extend([*low[run], *high[run[::-1]], None])
            coords.extend([*centers[run], *centers[run[::-1]], None])
        x_edge, y_edge = (edge, coords) if horizontal else (coords, edge)
        self.add(index, go.Scatter(x=x_edge, y=y_edge, mode='lines', line=dict(width=0),
                                   fill='toself', fillcolor=f'rgba{(*hex_to_rgb(color), fill_alpha)}',
                                   legendgroup=name, showlegend=False, hoverinfo='skip', zorder=2))
        self.add(index, go.Scatter(
            x=x, y=y, name=name, legendgroup=name, showlegend=self.show_legend(name),
            mode='lines+markers' if markers else 'lines',
            line=dict(color=color, width=line_width), marker=dict(size=3), zorder=3,
            customdata=np.column_stack((low, high)),
            hovertemplate='%{x:.4g} × %{y:.4g}<br>P25 %{customdata[0]:.4g} · P75 %{customdata[1]:.4g}<extra>%{fullData.name}</extra>',
        ))
        return True

    def empty_panel(self, index, message):
        ax = self.axes[index]
        ax.text(.5, .5, message, transform=ax.transAxes, ha='center', color='#555555')
        row, col = self.location(index)
        self.interactive.add_annotation(x=.5, y=.5, xref='x domain', yref='y domain',
                                        text=message, showarrow=False, row=row, col=col)

    def figures(self):
        handles = {}
        for ax in self.axes:
            artists, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, artists))
        if handles:
            self.static.legend(handles.values(), handles.keys(), loc='outside lower center',
                               ncols=min(3, len(handles)), fontsize=9, frameon=False)
        return self.static, self.interactive


def plot_horizon(group, pairs, models):
    hours = pairs.horizon_s.to_numpy() / 3600
    centers = np.unique(np.geomspace(hours.min(), hours.max(), 180))
    caption = _caption('Рост ошибок прогноза по горизонту', group,
                       'Линия — скользящая медиана · полоса — P25–P75')
    figure = FigurePair([(METRICS[key][0], 'Горизонт, ч', METRICS[key][1]) for key in NORM_METRICS],
                        caption, columns=2, legend_rows=4 if len(models) > 6 else 2, sharex=True)
    figure.log_axis('y')
    populated = set()
    for name, model in models.items():
        errors = model[list(NORM_METRICS)].to_numpy()
        quantiles = rolling_error_quantiles(
            hours, errors, centers, window_octaves=1., minimum_pairs=MINIMUM_PAIRS)
        color, label = MODEL_COLORS[name], LABELS[name]
        for panel, band in enumerate(quantiles.transpose(2, 0, 1)):
            if figure.band(panel, centers, band, label, color, markers=False):
                populated.add(panel)
    for panel in set(range(len(NORM_METRICS))) - populated:
        figure.empty_panel(panel, 'Нет положительных медиан в окнах с ≥25 парами')
    return figure.figures()


def plot_height(group, pairs, models, altitude_mode):
    import plotly.graph_objects as go

    hours = pairs.horizon_s.to_numpy() / 3600
    masks = horizon_masks(hours)
    altitude = pairs.altitude_km.to_numpy()
    rng = np.random.default_rng(42)
    samples = [np.sort(rng.choice(mask.sum(), min(mask.sum(), HEIGHT_POINT_LIMIT // len(models)), replace=False))
               for mask in masks]
    shown_height = altitude[np.logical_or.reduce(masks)]
    if not shown_height.size:
        shown_height = altitude
    color_norm, ticks = _altitude_color_scale(shown_height)

    for metric in NORM_METRICS:
        title, unit = METRICS[metric]
        caption = _caption(title + ' по высоте', group,
                           f'{ALTITUDE_LABELS[altitude_mode]} · медиана и полоса P25–P75 · окно {HEIGHT_WINDOW_KM} км')
        figure = FigurePair([(label, unit, 'Высота, км') for label in HORIZONS],
                            caption, columns=3, legend_rows=4 if len(models) > 6 else 2,
                            sharex=True, sharey=True, panel_height=DETAIL_PANEL_HEIGHT_IN,
                            min_plotly_axes_height=DETAIL_PLOTLY_AXES_PX)
        if pairs.altitude_km.gt(0).all():
            figure.log_axis('y')
        if all(model[metric].gt(0).all() for model in models.values()):
            figure.log_axis('x')
        for panel, (mask, sample) in enumerate(zip(masks, samples)):
            heights = altitude[mask]
            values = np.column_stack([model[metric].to_numpy()[mask] for model in models.values()])
            centers, quartiles = height_quantiles(heights, values)
            if not np.isfinite(quartiles).any():
                figure.empty_panel(panel, f'Меньше {MINIMUM_PAIRS} пар в каждом окне')
            alpha = float(np.clip(.24 * np.sqrt(2500 / max(1, values.size)), .045, .28))
            for name, errors, band in zip(models, values.T, quartiles.transpose(2, 0, 1)):
                label = LABELS[name]
                ax = figure.axes[panel]
                if heights.size:
                    ax.scatter(errors, heights, c=heights, norm=color_norm, cmap=ALTITUDE_CMAP, s=6,
                               alpha=alpha, linewidths=0, rasterized=True, zorder=1)
                    figure.add(panel, go.Scatter(
                        x=errors[sample], y=heights[sample], name=label, legendgroup=label,
                        showlegend=False, mode='markers', zorder=1,
                        marker=dict(color=color_norm(heights[sample]), coloraxis='coloraxis',
                                    size=4, opacity=.43),
                        hovertemplate='%{x:.4g}<br>Высота %{y:.1f} км<extra>%{fullData.name}</extra>',
                    ))
                figure.band(panel, centers, band, label, MODEL_COLORS[name], horizontal=True)
        figure.altitude_colorbar(color_norm, ticks)
        yield figure.figures()


def plot_paired(pairs, models, times):
    import plotly.graph_objects as go

    baseline, candidate = models
    names = {name: f'Orekit · {LABELS[name]}' for name in models}
    names.update(Orekit=LABELS['Orekit'], dSGP4='dSGP4', full='Orekit · полная модель (70×70)')
    hours = pairs.horizon_s.to_numpy() / 3600
    altitude = pairs.altitude_km.to_numpy()
    color_norm, ticks = _altitude_color_scale(altitude)
    rng = np.random.default_rng(42)
    selection = np.sort(rng.choice(len(hours), min(PAIRED_POINT_LIMIT, len(hours)), replace=False))
    point_text = f'{len(hours):,} общих пар'.replace(',', ' ')
    caption = _caption('Парные ошибки прогноза', '',
                       point_text + ' · окно 5% по ошибке базы (≥25 пар) · полоса — P25–P75')
    panels = [(title, f'{names[baseline]}\n{unit}', f'{names[candidate]}\n{unit}')
              for title, unit in (METRICS[key] for key in NORM_METRICS)]
    figure = FigurePair(panels, caption, columns=2, legend_rows=2)
    figure.log_axis('y')
    timing = [times.get(name, pd.DataFrame(columns=['elapsed_seconds'])).elapsed_seconds
              .reindex(pairs.index).to_numpy(float)[selection] for name in models]
    point_data = np.column_stack((altitude[selection], hours[selection], *timing))
    opacity = float(np.clip(.48 * np.sqrt(PAIRED_POINT_LIMIT / len(pairs)), .045, .48))
    for panel, metric in enumerate(NORM_METRICS):
        x, y = (model[metric].to_numpy() for model in models.values())
        ax = figure.axes[panel]
        row, col = figure.location(panel)
        log_x = x.min() > 0
        if log_x:
            ax.set_xscale('log')
            figure.interactive.update_xaxes(type='log', row=row, col=col)
        positive = np.r_[x[x > 0], y[y > 0]]
        if positive.size:
            low, high = positive.min(), positive.max()
            y_limits = [low / 1.15, high * 1.15]
            x_limits = y_limits if log_x else [min(0., x.min()), high * 1.15]
            ax.set(xlim=x_limits, ylim=y_limits)
            figure.interactive.update_xaxes(range=np.log10(x_limits) if log_x else x_limits,
                                            row=row, col=col)
            figure.interactive.update_yaxes(range=np.log10(y_limits), row=row, col=col)
            equality = np.geomspace(*y_limits, 2 if log_x else 100)
            ax.plot(equality, equality, color='#666666', linestyle='--',
                    label='Равная ошибка', zorder=0)
            figure.add(panel, go.Scatter(
                x=equality, y=equality, mode='lines', line=dict(color='#666666', dash='dash'),
                name='Равная ошибка', legendgroup='equality',
                showlegend=figure.show_legend('Равная ошибка'), hoverinfo='skip', zorder=0,
            ))
        valid = y > 0
        shown = valid[selection]
        point_ids = selection[shown]
        ax.scatter(x[valid], y[valid], c=altitude[valid], s=7,
                   cmap=ALTITUDE_CMAP, norm=color_norm, alpha=opacity,
                   linewidths=0, rasterized=True, zorder=1)
        figure.add(panel, go.Scatter(
            x=x[point_ids], y=y[point_ids], mode='markers', showlegend=False, name='Пара VCM',
            marker=dict(color=color_norm(altitude[point_ids]), coloraxis='coloraxis', size=4, opacity=.48),
            customdata=point_data[shown], zorder=1,
            hovertemplate=(f'{names[baseline]}: %{{x:.4g}}<br>{names[candidate]}: %{{y:.4g}}'
                           '<br>Высота: %{customdata[0]:.1f} км'
                           '<br>Горизонт: %{customdata[1]:.2f} ч'
                           '<br>Время по X: %{customdata[2]:.3g} с'
                           '<br>Время по Y: %{customdata[3]:.3g} с<extra></extra>'),
        ))
        centers, quartiles = paired_quantiles(x, y)
        figure.band(panel, centers, quartiles, 'Скользящая медиана и P25–P75',
                    '#E00026', markers=False, line_width=3., fill_alpha=.34)
        if not (y > 0).any():
            figure.empty_panel(panel, 'Нет положительных ошибок для логарифмической оси')
    figure.altitude_colorbar(color_norm, ticks)
    return figure.figures()


def load_forecast_times(cfg, root, study, sample):
    return {name: frame[['start_id', 'elapsed_seconds']]
            for name, frame in load_timed_frames(cfg, root, study, sample)[0].items()}


def tradeoff_statistics(pairs, models, times):
    """Время имеет один вес на дугу, ошибка — один вес на пару VCM."""
    eligible = [name for name in models if name in times and pairs.index.isin(times[name].index).any()]
    ids = pairs.index
    for name in eligible:
        ids = ids.intersection(times[name].index, sort=False)
    hours = pairs.loc[ids, 'horizon_s'].to_numpy() / 3600
    for panel, keep in enumerate(horizon_masks(hours)):
        selected = ids[keep]
        if not len(selected):
            continue
        for name in eligible:
            timed = times[name].loc[selected].drop_duplicates('start_id')
            time = timed.elapsed_seconds.quantile([.25, .5, .75]).to_numpy()
            for metric in NORM_METRICS:
                error = models[name].loc[selected, metric].quantile([.25, .5, .75]).to_numpy()
                yield panel, name, metric, time, error, len(timed), len(selected)


def plot_tradeoff(group, pairs, models, times):
    import plotly.graph_objects as go

    statistics = list(tradeoff_statistics(pairs, models, times))
    for metric in NORM_METRICS:
        title, unit = METRICS[metric]
        caption = _caption(title + ' и время расчёта', group,
                           'Точка — медианы · усы — P25–P75 · время одной дуги от старта')
        figure = FigurePair([(label, 'Время расчёта, с', unit) for label in HORIZONS],
                            caption, columns=3, legend_rows=4 if len(models) > 6 else 2,
                            sharex=True, sharey=True, panel_height=DETAIL_PANEL_HEIGHT_IN,
                            min_plotly_axes_height=DETAIL_PLOTLY_AXES_PX)
        if statistics:
            figure.log_axis('x')
            if all(error[0] > 0 for _, _, key, _, error, _, _ in statistics if key == metric):
                figure.log_axis('y')
        populated = set()
        for panel, name, key, time, error, arcs, count in statistics:
            if key != metric:
                continue
            populated.add(panel)
            color, label = MODEL_COLORS[name], LABELS[name]
            xerr = [[time[1] - time[0]], [time[2] - time[1]]]
            yerr = [[error[1] - error[0]], [error[2] - error[1]]]
            figure.axes[panel].errorbar(time[1], error[1], xerr=xerr, yerr=yerr, fmt='o',
                                        color=color, capsize=3, markersize=4.5, label=label)
            figure.add(panel, go.Scatter(
                x=[time[1]], y=[error[1]], mode='markers', name=label, legendgroup=label,
                showlegend=figure.show_legend(label), marker=dict(color=color, size=7),
                error_x=dict(array=xerr[1], arrayminus=xerr[0], symmetric=False, color=color),
                error_y=dict(array=yerr[1], arrayminus=yerr[0], symmetric=False, color=color),
                hovertemplate=f'%{{x:.4g}} с · %{{y:.4g}}<br>{arcs} дуг · {count} пар<extra>%{{fullData.name}}</extra>',
            ))
        for panel in set(range(len(HORIZONS))) - populated:
            figure.empty_panel(panel, 'Нет пар с измеренным временем')
        yield figure.figures()


def plot_appendix_height(group, pairs, models, altitude_mode, horizon_edges):
    """Дискретные разрезы по высоте для норм и модулей компонент RTN."""
    import plotly.graph_objects as go
    from plotly.colors import hex_to_rgb

    hours = pairs.horizon_s.to_numpy() / 3600
    windows = [(f'({lo:g}, {hi:g}] ч', (lo < hours) & (hours <= hi))
               for lo, hi in zip(horizon_edges[:-1], horizon_edges[1:]) if np.any((lo < hours) & (hours <= hi))]
    edges = DEFAULT_ALTITUDE_EDGES_KM
    bins = np.searchsorted(edges, pairs.altitude_km.to_numpy(), side='right') - 1
    occupied = np.unique(bins)
    labels = [f'{edges[i]:g}–{edges[i + 1]:g}' if np.isfinite(edges[i + 1]) else f'≥{edges[i]:g}'
              for i in occupied]
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * (.8 / len(models))
    for metric, (title, unit) in METRICS.items():
        caption = _caption(title + ' по интервалам высоты', group,
                           f'{ALTITUDE_LABELS[altitude_mode]} · чёрта: медиана · ящик: P25–P75 · усы: P5–P95')
        figure = FigurePair([(label, 'Высота, км', unit) for label, _ in windows],
                            caption, columns=min(3, len(windows)), sharey=True,
                            legend_rows=4 if len(models) > 6 else 2)
        if all(model[metric].gt(0).all() for model in models.values()):
            figure.log_axis('y')
        for panel, (_, window) in enumerate(windows):
            ax = figure.axes[panel]
            row, col = figure.location(panel)
            for (name, model), offset in zip(models.items(), offsets):
                stats, positions, counts = [], [], []
                values = model[metric].to_numpy()
                for pos, index in enumerate(occupied):
                    selected = values[window & (bins == index)]
                    if not len(selected):
                        continue
                    stats.append(dict(zip(('whislo', 'q1', 'med', 'q3', 'whishi'),
                                          np.quantile(selected, [.05, .25, .5, .75, .95]))))
                    positions.append(pos + offset)
                    counts.append(len(selected))
                if not stats:
                    continue
                label, color = LABELS[name], MODEL_COLORS[name]
                width = .70 / len(models)
                ax.bxp(stats, positions=positions, widths=width, showfliers=False, manage_ticks=False,
                       patch_artist=True, label=label,
                       boxprops=dict(facecolor=color, alpha=.61, edgecolor=color),
                       medianprops=dict(color='#202020'), whiskerprops=dict(color=color),
                       capprops=dict(color=color))
                figure.add(panel, go.Box(
                    x=positions, q1=[box['q1'] for box in stats], median=[box['med'] for box in stats],
                    q3=[box['q3'] for box in stats], lowerfence=[box['whislo'] for box in stats],
                    upperfence=[box['whishi'] for box in stats], boxpoints=False, width=width,
                    fillcolor=f'rgba{(*hex_to_rgb(color), .61)}', line=dict(color=color),
                    name=label, legendgroup=label, showlegend=figure.show_legend(label),
                    text=[f'{count} пар' for count in counts],
                ))
            tick_labels = [f'{label}\n{int(np.sum(window & (bins == i)))} пар'
                           for i, label in zip(occupied, labels)]
            ax.set_xticks(np.arange(len(labels)), tick_labels, rotation=20)
            ax.set_xlim(-.5, len(labels) - .5)
            figure.interactive.update_xaxes(tickvals=np.arange(len(labels)),
                                            ticktext=[label.replace('\n', '<br>') for label in tick_labels],
                                            range=[-.5, len(labels) - .5], tickangle=-20,
                                            row=row, col=col)
        yield figure.figures()


def plot_force_height(accelerations):
    perturbations = {**FORCE_LABELS, 'no_drag': 'Сопротивление · NRLMSISE-00'}
    for group, labels in (
        ('Все силы полной модели Orekit', {
            'central_gravity': 'Центральное притяжение Земли',
            'full': 'Нецентральное поле EGM2008 70×70',
            **perturbations,
        }),
        ('Нецентральная часть EGM2008', {name: LABELS[name] for name in ('full', *GRAVITY)
                                        if name in accelerations}),
        ('Отдельные возмущения', {**perturbations,
                                 'exponential_atmosphere': 'Сопротивление · экспоненциальная атмосфера'}),
    ):
        labels = {name: label for name, label in labels.items() if name in accelerations}
        if not labels or accelerations.empty:
            continue
        caption = _caption('Модули ускорений в начальных VCM', group,
                           f'Линия — медиана · полоса — P25–P75 · окно {HEIGHT_WINDOW_KM} км')
        figure = FigurePair([('', 'Высота над сферой Земли, км', 'Модуль ускорения, м/с²')],
                            caption, columns=1, legend_rows=4, panel_width=10.)
        if accelerations.altitude_km.gt(0).all():
            figure.log_axis('x')
        # A soft logarithm gives both backends the same scale and retains zeros.
        linthresh = 1e-14
        centers, quartiles = height_quantiles(accelerations.altitude_km.to_numpy(),
                                              accelerations[list(labels)].to_numpy(), minimum=8)
        if not np.isfinite(quartiles).any():
            figure.empty_panel(0, 'Меньше 8 стартов в каждом окне')
            yield figure.figures()
            continue
        max_order = int(np.ceil(np.log10(max(np.nanmax(quartiles), linthresh))))
        values = quartiles[np.isfinite(quartiles)]
        lower = max(linthresh, values.min())
        min_order = int(np.floor(np.log10(lower)))
        powers = np.arange(min_order, max_order + 1, max(1, (max_order - min_order) // 6))
        ticks = 10. ** powers
        show_zero = values.min() == 0
        if show_zero:
            ticks = np.r_[0., ticks]

        def transform(values):
            return np.log1p(values / linthresh) / np.log(10.)

        for name, band in zip(labels, quartiles.transpose(2, 0, 1)):
            color = '#202020' if name == 'central_gravity' else MODEL_COLORS[name]
            figure.band(0, centers, transform(band), labels[name], color)
            if np.isfinite(band).any():
                figure.interactive.data[-1].customdata = band.T
                figure.interactive.data[-1].hovertemplate = (
                    'Высота %{x:.1f} км<br>Медиана %{customdata[1]:.3g} м/с²'
                    '<br>P25 %{customdata[0]:.3g} · P75 %{customdata[2]:.3g}<extra>%{fullData.name}</extra>')
        prefix = ['0'] if show_zero else []
        figure.axes[0].set_yticks(transform(ticks), prefix + [rf'$10^{{{power}}}$' for power in powers])
        figure.interactive.update_yaxes(tickvals=transform(ticks),
                                        ticktext=prefix + [f'10<sup>{power}</sup>' for power in powers])
        yield figure.figures()


def force_ablation_statistics(pairs, models, acceleration):
    """Парное изменение ошибки, затем медианы по старту и интервалы ускорения."""
    metric = 'position_error_m'
    full = models['full'].loc[pairs.index, metric].to_numpy()
    ablated, = (model.loc[pairs.index, metric].to_numpy()
                for name, model in models.items() if name != 'full')
    errors = pd.DataFrame({
        'start_id': pairs.initial_observation_id,
        'full': full,
        'ablated': ablated,
        'change': ablated - full,
    }, index=pairs.index)
    masks = horizon_masks(pairs.horizon_s.to_numpy() / 3600.)
    acceleration = acceleration.loc[errors.loc[np.logical_or.reduce(masks), 'start_id'].unique()]
    positive = acceleration[acceleration > 0]
    cuts = np.unique(positive.quantile(np.arange(1, 6) / 6).dropna())
    raw_bins = np.where(acceleration > 0, 1 + np.searchsorted(cuts, acceleration), 0)
    bins = pd.Series(pd.Categorical(raw_bins, ordered=True).codes, index=acceleration.index)
    centers = acceleration.groupby(bins).median()
    rows = []
    for window, mask in enumerate(masks):
        by_start = errors.loc[mask].groupby('start_id', sort=False).median()
        for index, group in by_start.groupby(bins.loc[by_start.index]):
            if len(group) < 12:
                continue
            lower, median, upper = group.change.quantile([.25, .50, .75])
            magnitude = acceleration.loc[group.index]
            rows.append(dict(window=window, bin=index, lower=lower, median=median, upper=upper,
                             starts=len(group), acceleration_min=magnitude.min(),
                             acceleration_max=magnitude.max(), full=group.full.median(),
                             ablated=group.ablated.median()))
    return centers, pd.DataFrame(rows)


def plot_force_ablation(accelerations, matches):
    """Сравнение одиночных отключений сил на одинаковых парах VCM."""
    from matplotlib.scale import SymmetricalLogTransform
    from matplotlib.ticker import SymmetricalLogLocator
    import plotly.graph_objects as go

    scenarios = {name: (pairs, models) for pairs, models in matches
                 for name in models if name in FORCE_LABELS and name in accelerations}
    if not scenarios:
        return None

    panels = [(FORCE_LABELS[name], 'Модуль ускорения на старте, м/с²', 'Изменение ошибки, м')
              for name in scenarios]
    figure = FigurePair(panels, (
        'Как меняется ошибка положения при отключении силы',
        'Точка — медиана · усы — P25–P75 · значения по X — медианы ускорения в интервалах',
    ), columns=min(2, len(panels)), sharey=True, legend_rows=1)
    transform = SymmetricalLogTransform(10, 1., 1.)
    limits = [-1., 1.]
    for panel, (name, (pairs, models)) in enumerate(scenarios.items()):
        centers, summary = force_ablation_statistics(pairs, models, accelerations[name])
        if summary.empty:
            figure.empty_panel(panel, 'Меньше 12 стартов в каждом интервале')
            continue
        ax = figure.axes[panel]
        row, col = figure.location(panel)
        ticktext = [f'{value:.3g}' for value in centers]
        ax.set_xticks(centers.index, ticktext, rotation=20)
        ax.axhline(0., color='#606060', linestyle='--', linewidth=.8)
        figure.interactive.update_xaxes(tickvals=centers.index.to_numpy(), ticktext=ticktext,
                                        tickangle=-20, row=row, col=col)
        figure.interactive.add_hline(y=0., line_dash='dash', line_color='#606060',
                                    line_width=.8, row=row, col=col, exclude_empty_subplots=False)
        limits = [min(limits[0], summary.lower.min()), max(limits[1], summary.upper.max())]
        for window, group in summary.groupby('window'):
            label, color = HORIZONS[window], COLORS[window]
            x = group.bin.to_numpy() + (window - 1) * .17
            lower, y, upper = (transform.transform(group[key].to_numpy())
                               for key in ('lower', 'median', 'upper'))
            err = np.vstack((y - lower, upper - y))
            ax.errorbar(x, y, yerr=err, fmt='o', color=color, capsize=3, markersize=4, label=label)
            figure.add(panel, go.Scatter(
                x=x, y=y, mode='markers', name=label, legendgroup=label,
                showlegend=figure.show_legend(label), marker=dict(color=color, size=6),
                error_y=dict(array=err[1], arrayminus=err[0], symmetric=False, color=color),
                customdata=group[['median', 'lower', 'upper', 'full', 'ablated', 'starts',
                                  'acceleration_min', 'acceleration_max']].to_numpy(),
                hovertemplate=(
                    'Ускорение %{customdata[6]:.3g}–%{customdata[7]:.3g} м/с²'
                    '<br>Медиана изменения %{customdata[0]:.3g} м'
                    '<br>P25–P75 [%{customdata[1]:.3g}, %{customdata[2]:.3g}] м'
                    '<br>Медиана полной модели %{customdata[3]:.3g} м'
                    '<br>Медиана с отключением %{customdata[4]:.3g} м'
                    '<br>Стартов %{customdata[5]:.0f}<extra>%{fullData.name}</extra>'
                ),
            ))
    locator = SymmetricalLogLocator(transform=transform)
    locator.set_params(numticks=9)
    ticks = locator.tick_values(*limits)
    scaled_ticks = transform.transform(ticks)
    ticktext = [f'{tick:g}' for tick in ticks]
    ylim = transform.transform(np.asarray(limits))
    margin = .06 * np.ptp(ylim)
    ylim = [ylim[0] - margin, ylim[1] + margin]
    figure.axes[0].set_yticks(scaled_ticks, ticktext)
    figure.axes[0].set_ylim(ylim)
    figure.interactive.update_yaxes(tickvals=scaled_ticks, ticktext=ticktext, range=ylim)
    return figure.figures()
