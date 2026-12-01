"""Графики сохранённых невязок: центральные квантили и полный размах P5–P95."""
from __future__ import annotations

from pathlib import Path
import numpy as np


STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.labelsize': 11, 'axes.titlesize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#606060', 'axes.linewidth': .7,
    'legend.fontsize': 9, 'legend.frameon': False,
    'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none',
}
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00',
          '#56B4E9', '#332288', '#882255', '#44AA99', '#777777',
          '#A6761D', '#6A3D9A', '#E31A1C', '#5C7500', '#1D4E5F')
NORMS = {'abs_radial_error_m', 'abs_along_track_error_m', 'abs_cross_track_error_m',
         'position_error_m', 'velocity_error_m_s'}
VELOCITIES = {'velocity_error_m_s', 'speed_difference_m_s'}
FORECAST_ERROR_PLOTS = {
    'position_error_m': ('Норма ошибки положения', '‖Δr‖, м'),
    'velocity_error_m_s': ('Норма ошибки скорости', '‖Δv‖, м/с'),
    'radial_error_m': ('Радиальная компонента ошибки положения', r'$\delta r_R$, м'),
    'along_track_error_m': ('Продольная компонента ошибки положения', r'$\delta r_T$, м'),
    'cross_track_error_m': ('Нормальная компонента ошибки положения', r'$\delta r_N$, м'),
}


def set_error_scale(ax, metric: str, values, cfg: dict, *, changes: bool = False,
                    signed_ticks: int | None = None) -> str:
    """Один общий Y для моделей; symlog сохраняет знаки и нулевые значения."""
    options = cfg.get('plotting', {})
    norm = metric in NORMS and not changes
    scale = options.get('norm_scale', 'log') if norm else options.get('signed_scale', 'symlog')
    if scale not in ('linear', 'log', 'symlog') or not norm and scale == 'log':
        raise ValueError('Use linear/log/symlog for norms and linear/symlog for signed errors')
    values = np.asarray(values, dtype=float)
    if scale == 'log' and np.any(values[np.isfinite(values)] <= 0):
        scale = 'symlog'
    threshold = float(options.get('velocity_linthresh_m_s', .001) if metric in VELOCITIES
                      else options.get('position_linthresh_m', 1.))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Symlog thresholds must be positive and finite')
    if scale == 'symlog':
        ax.set_yscale(scale, linthresh=threshold, linscale=1., base=10)
        if signed_ticks is not None:
            ax.yaxis.get_major_locator().set_params(numticks=signed_ticks)
        unit = 'м/с' if metric in VELOCITIES else 'м'
        description = f'symlog; линейно при |y| ≤ {threshold:g} {unit}'
    else:
        ax.set_yscale(scale)
        description = 'логарифмическая шкала Y' if scale == 'log' else 'линейная шкала Y'
    ax.grid(axis='y', which='major', color='#D8DDE2', linewidth=.65)
    ax.set_axisbelow(True)
    if scale != 'log':
        ax.axhline(0, color='#8A8A8A', lw=.7, zorder=0)
    return description


def save_figure(fig, target: Path) -> None:
    """PNG для ноутбука, PDF/SVG с векторной геометрией и текстом для отчёта."""
    for extension in ('.png', '.pdf', '.svg'):
        fig.savefig(target.with_suffix(extension), dpi=300, bbox_inches='tight')


def plot_error_growth(summary, cfg: dict, target: Path) -> Path:
    """Общая шкала моделей, медианы и P25–P75 без влияния усов на границы Y."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    target.parent.mkdir(parents=True, exist_ok=True)
    edges = cfg['horizon_edges_hours']
    positions = np.arange(len(edges) - 1)
    labels = [f'{a:g}–{b:g}' for a, b in zip(edges[:-1], edges[1:])]
    names = list(summary.model.unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
        handles = []
        try:
            for ax, metric, title, ylabel in zip(axes,
                    ('position_error_m', 'velocity_error_m_s'),
                    ('(а) Ошибка положения', '(б) Ошибка скорости'),
                    ('‖Δr‖, м', '‖Δv‖, м/с')):
                values = []
                for index, name in enumerate(names):
                    color = COLORS[index % len(COLORS)]
                    table = summary.loc[summary.model.eq(name) & summary.metric.eq(metric)
                                        & summary.bin_index.ge(0)].set_index('bin_index').reindex(positions)
                    lower, middle, upper = (table[column].to_numpy(float) for column in ('p25', 'median', 'p75'))
                    values.extend(np.r_[lower, middle, upper])
                    ax.fill_between(positions, lower, upper, color=color, alpha=.17, linewidth=0)
                    ax.plot(positions, middle, color=color, linewidth=1.8, marker='o' if index == 0 else 's',
                            markersize=4.2, markeredgecolor='white', markeredgewidth=.5, label=name)
                    if ax is axes[0]:
                        handles.append(Line2D([], [], color=color, marker='o' if index == 0 else 's',
                                              linewidth=1.8, markersize=4.2, label=name))
                description = set_error_scale(ax, metric, values, cfg)
                ax.set_title(title, loc='left', pad=12, fontweight='bold')
                ax.text(1., 1.03, description, transform=ax.transAxes, ha='right', fontsize=8, color='#505050')
                ax.set_xticks(positions, labels, rotation=35, ha='right')
                ax.set_xlim(-.25, len(positions) - .75)
                ax.set_xlabel('Горизонт прогноза, ч')
                ax.set_ylabel(ylabel)
                ax.margins(y=.12)
            fig.legend(handles=handles, loc='upper center', ncol=min(4, len(handles)), bbox_to_anchor=(.5, 1.04))
            fig.text(.5, -.015, 'Линия — медиана; полоса — P25–P75. Одинаковые успешные пары для обеих моделей.',
                     ha='center', fontsize=9, color='#505050')
            fig.subplots_adjust(left=.075, right=.985, bottom=.22, top=.86, wspace=.3)
            save_figure(fig, target)
        finally:
            plt.close(fig)
    return target


def rolling_error_quantiles(horizon_hours, errors, centers, *, window_octaves, minimum_pairs,
                            percentiles=(.25, .5, .75)):
    """Квантили каждого столбца в симметричном окне по log₂ горизонта."""
    if not np.isfinite(window_octaves) or window_octaves <= 0 or minimum_pairs < 1:
        raise ValueError('A positive smoothing width and minimum count are required')
    order = np.argsort(horizon_hours, kind='stable')
    ordered_hours = np.asarray(horizon_hours)[order]
    ordered_errors = np.asarray(errors)[order]
    factor = 2. ** (window_octaves / 2)
    left = np.searchsorted(ordered_hours, centers / factor, side='left')
    right = np.searchsorted(ordered_hours, centers * factor, side='right')
    quantiles = np.full((len(percentiles), len(centers), *ordered_errors.shape[1:]), np.nan)
    for index in np.flatnonzero(right - left >= minimum_pairs):
        quantiles[:, index] = np.quantile(ordered_errors[left[index]:right[index]], percentiles, axis=0)
    return quantiles


def plot_continuous_error_growth(pairs, models, cfg, *, window_octaves=1., minimum_pairs=25,
                                 metrics=tuple(FORECAST_ERROR_PLOTS)):
    """Точки на фактических горизонтах, скользящая медиана и центральные 50%."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    hours = pairs.horizon_s.to_numpy(float) / 3600
    limits = (hours.min() / 1.06, hours.max() * 1.06)
    centers = np.unique(np.geomspace(hours.min(), hours.max(), 180))
    time_ticks = [h for h in cfg['horizon_edges_hours'] if limits[0] <= h <= limits[1]]
    if len(time_ticks) < 2:
        time_ticks = np.unique([hours.min(), hours.max()])
    opacity = float(np.clip(.020 * np.sqrt(12000 / len(hours)), .004, .030))
    line_styles = ('-', '--')
    columns = 1 if all(metric in NORMS for metric in metrics) else 2
    nrows = (len(metrics) + columns - 1) // columns
    figure_height = 2.7*nrows + 1
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrows, columns, sharex=True, squeeze=False,
                                 figsize=(9.2 if columns == 1 else 12.4, figure_height),
                                 layout='constrained')
        fig.get_layout_engine().set(rect=(0, 0, 1, 1 - .62/figure_height))
        fig.suptitle('Ошибки прогноза на исходных горизонтах',
                     y=1 - .09/figure_height, fontweight='bold')
        legend = [Line2D([], [], color=color, linestyle=style, linewidth=1.8, label=name)
                  for name, color, style in zip(models, COLORS, line_styles)]
        fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, 1 - .30/figure_height),
                   ncol=len(models), borderaxespad=0)
        for ax, metric in zip(axes.flat, metrics):
            title, ylabel = FORECAST_ERROR_PLOTS[metric]
            values = {name: frame[metric].to_numpy(float) for name, frame in models.items()}
            all_values = np.concatenate(list(values.values()))
            description = set_error_scale(ax, metric, all_values, cfg, signed_ticks=9)
            for y, color, style in zip(values.values(), COLORS, line_styles):
                lower, median, upper = rolling_error_quantiles(
                    hours, y, centers, window_octaves=window_octaves, minimum_pairs=minimum_pairs)
                ax.scatter(hours, y, s=4, color=color, edgecolors='none',
                           alpha=opacity, rasterized=True, zorder=1)
                ax.fill_between(centers, lower, upper, color=color, alpha=.20, linewidth=0, zorder=2)
                ax.plot(centers, median, color=color, linestyle=style, linewidth=1.7, zorder=3,
                        path_effects=[patheffects.withStroke(linewidth=2.7, foreground='white')])
            ax.set_xscale('log')
            ax.set_xticks(time_ticks, [f'{h:g}' for h in time_ticks])
            ax.tick_params(labelbottom=True)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(limits)
            ax.set_title(title, loc='left', fontweight='bold')
            ax.set_ylabel(ylabel)
            ax.text(.985, .96, description.split(';')[0], transform=ax.transAxes,
                    ha='right', va='top', fontsize=8, color='#505050')
        if len(metrics) % columns:
            axes.flat[-1].set_axis_off()
        fig.supxlabel('Горизонт прогноза, ч (log) · Линии — скользящие медианы · Полосы — P25–P75')
    return fig


def plot_continuous_error_growth_interactive(pairs, models, cfg, *, window_octaves=1.,
                                             minimum_pairs=25, metrics=tuple(FORECAST_ERROR_PLOTS)):
    from matplotlib.scale import SymmetricalLogTransform
    from matplotlib.ticker import SymmetricalLogLocator
    from plotly.colors import hex_to_rgb
    from plotly.subplots import make_subplots

    hours = pairs.horizon_s.to_numpy(float) / 3600
    centers = np.unique(np.geomspace(hours.min(), hours.max(), 180))
    limits = (hours.min() / 1.06, hours.max() * 1.06)
    ticks = [h for h in cfg['horizon_edges_hours'] if limits[0] <= h <= limits[1]]
    if len(ticks) < 2:
        ticks = np.unique([hours.min(), hours.max()]).tolist()
    # Keep notebook outputs compact. The curves use every pair.
    ordered = np.argsort(hours, kind='stable')
    sample = ordered[np.linspace(0, len(hours) - 1, min(len(hours), 1600), dtype=int)]
    columns = 1 if all(metric in NORMS for metric in metrics) else 2
    rows = (len(metrics) + columns - 1) // columns
    fig = make_subplots(rows=rows, cols=columns, shared_xaxes='all',
                       subplot_titles=[FORECAST_ERROR_PLOTS[m][0] for m in metrics],
                       vertical_spacing=.14 if rows > 1 else .08)
    labels = {'radial_error_m': 'δr<sub>R</sub>, м', 'along_track_error_m': 'δr<sub>T</sub>, м',
              'cross_track_error_m': 'δr<sub>N</sub>, м'}
    options = cfg.get('plotting', {})
    for index, metric in enumerate(metrics):
        row, col = index // columns + 1, index % columns + 1
        values = {name: frame[metric].to_numpy(float) for name, frame in models.items()}
        all_values = np.concatenate(list(values.values()))
        norm = metric in NORMS
        scale = options.get('norm_scale', 'log') if norm else options.get('signed_scale', 'symlog')
        if scale == 'log' and np.any(all_values <= 0):
            scale = 'symlog'
        axis = dict(title_text=labels.get(metric, FORECAST_ERROR_PLOTS[metric][1]), type='linear')
        transform = np.asarray
        if scale == 'symlog':
            threshold = float(options.get('position_linthresh_m', 1.) if metric not in VELOCITIES
                              else options.get('velocity_linthresh_m_s', .001))
            transform = SymmetricalLogTransform(10, threshold, 1.).transform
            locator = SymmetricalLogLocator(base=10, linthresh=threshold)
            locator.set_params(numticks=9)
            physical_ticks = locator.tick_values(all_values.min(), all_values.max())
            axis.update(tickmode='array', tickvals=transform(physical_ticks),
                        ticktext=[f'{value:g}' for value in physical_ticks])
        elif scale == 'log':
            axis['type'] = 'log'
        for model_index, (name, y) in enumerate(values.items()):
            color = COLORS[model_index % len(COLORS)]
            band = f'rgba({",".join(map(str, hex_to_rgb(color)))},0.16)'
            lower, median, upper = rolling_error_quantiles(
                hours, y, centers, window_octaves=window_octaves, minimum_pairs=minimum_pairs)
            fig.add_scattergl(x=hours[sample], y=transform(y[sample]), mode='markers',
                marker=dict(color=color, opacity=.075, size=3), legendgroup=name, name=name,
                showlegend=False, hoverinfo='skip', row=row, col=col)
            for bound, fill in ((lower, None), (upper, 'tonexty')):
                fig.add_scatter(x=centers, y=transform(bound), mode='lines', line=dict(width=0),
                    fill=fill, fillcolor=band, legendgroup=name, name=name, showlegend=False,
                    hoverinfo='skip', row=row, col=col)
            fig.add_scatter(x=centers, y=transform(median), mode='lines', name=name,
                legendgroup=name, showlegend=index == 0,
                line=dict(color=color, width=2, dash='solid' if model_index == 0 else 'dash'),
                customdata=np.column_stack((median, lower, upper)),
                hovertemplate=('Горизонт %{x:.3g} ч<br>Медиана %{customdata[0]:.4g}'
                               '<br>P25–P75 [%{customdata[1]:.4g}, %{customdata[2]:.4g}]'),
                row=row, col=col)
        fig.update_yaxes(**axis, row=row, col=col)
        fig.update_xaxes(type='log', range=np.log10(limits).tolist(), tickmode='array',
                         tickvals=ticks, ticktext=[f'{h:g}' for h in ticks],
                         showticklabels=True, row=row, col=col)
    fig.update_xaxes(title_text='Горизонт прогноза, ч', row=rows)
    fig.update_layout(title='Ошибки прогноза на исходных горизонтах',
                      template='plotly_white', height=290 * rows + 125,
                      legend=dict(orientation='h', y=1.09, groupclick='togglegroup'),
                      margin=dict(t=115, b=55))
    return fig
