"""Научные графики сохраняют нули/знаки и отделяют IQR от длинных хвостов."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
import numpy as np
import pandas as pd

from orbit_propagators.plotting import (
    FORECAST_ERROR_PLOTS, plot_continuous_error_growth, plot_continuous_error_growth_interactive,
    plot_error_growth,
    rolling_error_quantiles, set_error_scale,
)
from orbit_propagators.altitude_analysis import pair_altitudes, plot_altitude_distributions
from orbit_propagators.settings import R_EARTH


def test_growth_limits_use_iqr_and_preserve_full_summary_tails(tmp_path, monkeypatch):
    import orbit_propagators.plotting as plotting
    rows = []
    for name, magnitude in [('Orekit', 10.), ('dSGP4', 1000.)]:
        for metric in ('position_error_m', 'velocity_error_m_s'):
            for index in (0, 1):
                rows.append(dict(model=name, metric=metric, bin_index=index,
                                 p25=magnitude, median=2*magnitude, p75=3*magnitude, p95=1e15))
    summary = pd.DataFrame(rows)
    original = summary.copy(deep=True)
    snapshots = []
    def inspect(fig, target):
        for ax in fig.axes:
            assert ax.get_yscale() == 'log'
            assert 0 < ax.get_ylim()[0] < 10 and 3000 < ax.get_ylim()[1] < 1e6
            assert len(ax.lines) == 2  # both models share this physical axis
            for line in ax.lines:
                assert np.isfinite(line.get_ydata()).all()
        snapshots.append(True)
    monkeypatch.setattr(plotting, 'save_figure', inspect)
    plot_error_growth(summary, {'horizon_edges_hours': [0, 1, 2]}, tmp_path/'growth.png')
    assert snapshots == [True]
    pd.testing.assert_frame_equal(summary, original)
    assert not plt.get_fignums()


def test_zero_and_signed_errors_remain_finite_on_display_scale():
    fig, axes = plt.subplots(1, 2)
    try:
        for ax, metric, values in [(axes[0], 'position_error_m', [0., 1., 1e6]),
                                   (axes[1], 'radial_error_m', [-1e6, 0., 1e6])]:
            set_error_scale(ax, metric, values, {})
            ax.plot(values)
            assert ax.get_yscale() == 'symlog'
            coordinates = ax.yaxis.get_transform().transform(values)
            assert np.isfinite(coordinates).all()
            assert np.all(np.diff(coordinates) > 0)
            assert coordinates[values.index(0.)] == 0
    finally:
        plt.close(fig)


def test_absolute_component_uses_magnitude_scale_but_its_change_keeps_sign():
    fig, axes = plt.subplots(1, 2)
    try:
        set_error_scale(axes[0], 'abs_radial_error_m', [1., 100.], {})
        assert axes[0].get_yscale() == 'log'
        set_error_scale(axes[1], 'abs_radial_error_m', [-2., 0., 3.], {}, changes=True)
        assert axes[1].get_yscale() == 'symlog'
        assert np.isfinite(axes[1].yaxis.get_transform().transform([-2., 0., 3.])).all()
    finally:
        plt.close(fig)


def test_export_includes_vector_formats(tmp_path):
    from orbit_propagators.plotting import STYLE, save_figure
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3, 2))
        try:
            ax.plot([1., 2.], [1., 10.])
            ax.set_ylabel('Ошибка, м')
            save_figure(fig, tmp_path/'figure.png')
        finally:
            plt.close(fig)
    assert all((tmp_path/f'figure.{extension}').stat().st_size > 1000 for extension in ('png', 'pdf', 'svg'))
    assert '<text' in (tmp_path/'figure.svg').read_text('utf-8')


def test_vcm_arc_altitude_weights_irregular_epochs_and_uses_only_the_arc():
    observations = pd.DataFrame(dict(
        observation_id=['d', 'b', 'a', 'c'], segment_id='s', norad_id=1,
        epoch_utc=pd.Timestamp('2023-01-01', tz='UTC') + pd.to_timedelta([9, 1, 0, 4], unit='s'),
        position_x_km=R_EARTH / 1000 + np.array([900, 300, 100, 500]),
        position_y_km=0., position_z_km=0.))
    pairs = pd.DataFrame(dict(initial_observation_id=['b', 'a'],
                              reference_observation_id=['c', 'c'], norad_id=1))
    np.testing.assert_allclose(pair_altitudes(pairs, observations, 'arc_mean'), [400, 350])
    np.testing.assert_allclose(pair_altitudes(pairs, observations, 'arc_median'), [400, 300])
    np.testing.assert_allclose(pair_altitudes(pairs, observations, 'satellite_median'), [400, 400])


def test_altitude_panels_share_y_and_show_matched_pair_and_satellite_counts():
    pairs = pd.DataFrame(dict(altitude_km=[599., 600., 620.], horizon_s=[3600., 4500., 7200.],
                              norad_id=[1, 1, 2]))
    models = {'Orekit': pd.DataFrame({'position_error_m': [1., 2., 3.]}),
              'dSGP4': pd.DataFrame({'position_error_m': [100., 200., 300.]})}
    cfg = {'horizon_edges_hours': [0., 1., 2.], 'small_group_points_below': 10}
    fig = plot_altitude_distributions(pairs, models, cfg, 'position_error_m',
                                      'arc_mean', [0., 600., np.inf])
    try:
        low, high = fig.axes
        assert low.get_ylim() == high.get_ylim()
        assert low.get_yscale() == high.get_yscale() == 'log'
        assert low.get_title(loc='left') == 'Горизонт (0, 1] ч'
        assert high.get_title(loc='left') == 'Горизонт (1, 2] ч'
        assert low.get_xticklabels()[0].get_text() == '0–600\n1/1'
        assert high.get_xticklabels()[1].get_text() == '≥600\n2/2'
    finally:
        plt.close(fig)


def test_rolling_quantiles_use_local_horizons_and_leave_sparse_centers_empty():
    result = rolling_error_quantiles([2.2, 1., 2., .9, 1.1], [11., 2., 9., 1., 3.],
                                     np.array([1., 2., 8.]), window_octaves=1., minimum_pairs=2)
    np.testing.assert_allclose(result[:, :2], [[1.5, 9.5], [2., 10.], [2.5, 10.5]])
    assert np.isnan(result[:, 2]).all()


def test_altitude_horizons_are_sorted_down_each_column():
    pairs = pd.DataFrame(dict(altitude_km=[590.] * 4, horizon_s=np.arange(1, 5) * 3600., norad_id=1))
    models = {'full': pd.DataFrame({'radial_error_m': [-2., 1., 2., -3.]}),
              'scenario': pd.DataFrame({'radial_error_m': [-1., 0., 1., -2.]})}
    cfg = {'horizon_edges_hours': [0., 1., 2., 3., 4.], 'small_group_points_below': 10}
    fig = plot_altitude_distributions(pairs, models, cfg, 'radial_error_m', 'arc_mean', [0., np.inf],
                                      [(3, 4), (0, 1), (2, 3), (1, 2)])
    try:
        assert [ax.get_title(loc='left') for ax in fig.axes] == [
            'Горизонт (0, 1] ч', 'Горизонт (2, 3] ч', 'Горизонт (1, 2] ч', 'Горизонт (3, 4] ч']
        assert all(ax.get_yscale() == 'symlog' for ax in fig.axes)
    finally:
        plt.close(fig)


def test_continuous_growth_overlays_models_on_raw_horizons_with_signed_rtn():
    horizons = np.array([1.1, 1.4, 2.1, 4.2])
    pairs = pd.DataFrame({'horizon_s': 3600 * horizons})
    models = {name: pd.DataFrame({metric: factor*horizons - (4 if i >= 2 else 0)
                                  for i, metric in enumerate(FORECAST_ERROR_PLOTS)})
              for name, factor in [('Orekit', 1.), ('dSGP4', 10.)]}
    fig = plot_continuous_error_growth(pairs, models, {'horizon_edges_hours': [0, 1, 2, 4, 8]},
                                       minimum_pairs=1)
    try:
        assert len([ax for ax in fig.axes if ax.axison]) == 5
        for i, ax in enumerate(fig.axes[:-1]):
            assert ax.get_xscale() == 'log'
            assert ax.get_yscale() == ('log' if i < 2 else 'symlog')
            points = [artist for artist in ax.collections if isinstance(artist, PathCollection)]
            assert len(points) == 2
            for artist in points:
                assert artist.get_alpha() < .04
                np.testing.assert_array_equal(artist.get_offsets()[:, 0], horizons)
    finally:
        plt.close(fig)
    metrics = ('position_error_m', 'velocity_error_m_s')
    cfg = {'horizon_edges_hours': [0, 1, 2, 4, 8]}
    fig = plot_continuous_error_growth(pairs, models, cfg, minimum_pairs=1, metrics=metrics)
    try:
        assert all(ax.get_subplotspec().get_gridspec().ncols == 1 for ax in fig.axes)
        assert fig.axes[0].get_position().y0 > fig.axes[1].get_position().y0
    finally:
        plt.close(fig)
    interactive = plot_continuous_error_growth_interactive(pairs, models, cfg, minimum_pairs=1, metrics=metrics)
    assert interactive.layout.xaxis.domain == interactive.layout.xaxis2.domain
    assert interactive.layout.yaxis.domain[0] > interactive.layout.yaxis2.domain[1]
    assert len([trace for trace in interactive.data if trace.fill == 'tonexty']) == 4


def test_longest_altitude_horizon_spans_the_bottom_row():
    pairs = pd.DataFrame(dict(altitude_km=[590.] * 5,
                              horizon_s=np.array([1, 2, 4, 8, 72]) * 3600., norad_id=1))
    models = {name: pd.DataFrame({'position_error_m': np.arange(1, 6.)})
              for name in ('full', 'scenario')}
    cfg = {'horizon_edges_hours': [0, 1, 2, 4, 8, 32, 72], 'small_group_points_below': 10}
    fig = plot_altitude_distributions(pairs, models, cfg, 'position_error_m', 'arc_mean', [0., np.inf])
    try:
        bottom = fig.axes[-1]
        spec = bottom.get_subplotspec()
        assert bottom.get_title(loc='left') == 'Горизонт (32, 72] ч'
        assert list(spec.colspan) == [0, 1] and list(spec.rowspan) == [2]
        assert all(bottom.get_ylim() == ax.get_ylim() for ax in fig.axes)
    finally:
        plt.close(fig)


def test_tradeoff_bins_per_pair_runtime_and_plots_both_interquartile_ranges():
    from orbit_propagators.tradeoff import binned_tradeoff, plot_tradeoff_interactive, plot_tradeoff_static

    frame = pd.DataFrame(dict(
        start_id=['a', 'a', 'b', 'a'],
        horizon_s=[1800., 3600., 3600., 7200.],
        elapsed_seconds=[18., 18., 36., 18.],
        position_error_m=[5., 2., 9., 15.],
        velocity_error_m_s=[.5, .2, .9, 1.5],
    ))
    metric = 'position_error_m'
    summary = binned_tradeoff(frame, [0., 1., 2.]).assign(model='full', model_index=0, partial=False)
    position = summary.loc[summary.metric.eq(metric)]
    assert position.pairs.tolist() == [3, 1]
    assert position.starts.tolist() == [2, 1]
    np.testing.assert_allclose(position[['x25', 'x50', 'x75']], [[.0075, .01, .01], [.0025]*3])
    np.testing.assert_allclose(position[['y25', 'y50', 'y75']], [[3.5, 5., 7.], [15.]*3])
    interactive = plot_tradeoff_interactive(summary.iloc[::-1], metric)
    assert not interactive.layout.updatemenus
    traces = interactive.data
    trace, *horizon_keys = traces
    assert tuple(trace.marker.symbol) == ('circle', 'circle-open')
    assert [(key.name, key.marker.symbol) for key in horizon_keys] == [
        ('0–1', 'circle'), ('1–2', 'circle-open')]
    np.testing.assert_allclose(trace.x, [.01, .0025])
    np.testing.assert_allclose(trace.error_x.arrayminus, [.0025, 0.])
    np.testing.assert_allclose(trace.error_y.array, [2., 0.])
    fig = plot_tradeoff_static(summary.iloc[::-1], metric)
    try:
        axis, = fig.axes
        line = axis.containers[0].lines[0]
        np.testing.assert_allclose(line.get_xdata(), trace.x)
        np.testing.assert_allclose(line.get_ydata(), trace.y)
        assert [marker.get_marker() for marker in fig.legends[0].legend_handles] == ['.', 'o']
    finally:
        plt.close(fig)


def test_rolling_tradeoff_fills_both_axes_without_markers_or_bridging_empty_windows():
    from matplotlib.path import Path
    from orbit_propagators.tradeoff import plot_tradeoff_interactive, plot_tradeoff_static

    metric = 'position_error_m'
    med_x = np.array([4., 2., np.nan, 3., 6.])
    med_y = np.array([7., 8., np.nan, 9., 7.])
    summary = pd.DataFrame(dict(metric=metric, model='full', model_index=0, partial=False,
        horizon_h=np.arange(1., 6.), x25=med_x-1, x50=med_x, x75=med_x+1,
        y25=med_y-2, y50=med_y, y75=med_y+2))
    interactive = plot_tradeoff_interactive(summary, metric, rolling=True)
    horizontal, vertical, median = interactive.data
    for band in (horizontal, vertical):
        assert band.fill == 'toself'
        assert np.flatnonzero(np.isnan(band.x)).tolist() == [4, 9]
    np.testing.assert_allclose(horizontal.x[:4], [3, 1, 3, 5])
    np.testing.assert_allclose(vertical.y[:4], [6, 5, 9, 10])
    assert all(trace.mode == 'lines' for trace in interactive.data)
    np.testing.assert_allclose(median.x, med_x)
    np.testing.assert_allclose(median.y, med_y)

    fig = plot_tradeoff_static(summary, metric, rolling=True)
    try:
        axis, = fig.axes
        line, = axis.lines
        assert line.get_marker() in (None, 'None')
        assert not axis.containers
        assert len(axis.patches) == 2
        assert all(np.count_nonzero(patch.get_path().codes == Path.MOVETO) == 2
                   for patch in axis.patches)
    finally:
        plt.close(fig)


def test_orekit_timing_uses_full_arc_and_rolling_uses_the_same_ratio(tmp_path):
    from orbit_propagators.provenance import atomic_json, fingerprint
    from orbit_propagators.tradeoff import _timed_predictions, rolling_tradeoff

    frame = pd.DataFrame(dict(pair_id=['x', 'y', 'z'], start_id='a',
        reference_observation_id=['r', 's', 't'], horizon_s=[1800., 3600., 7200.], status='ok'))
    for i, value in enumerate([7e6, 0., 0., 0., 7500., 0.]):
        frame[f'reference_{i}_si'] = value
        frame[f'predicted_{i}_si'] = value + np.array([4., 8., 10.])
    (tmp_path / 'parts').mkdir()
    frame.to_parquet(tmp_path / 'predictions.parquet')
    for model, expected in [('orekit', [.01, .01]), ('dsgp4', [.04, .02])]:
        config = {'model': model}
        digest = fingerprint(config)
        atomic_json(tmp_path / 'manifest.json', dict(configuration=config, fingerprint=digest))
        atomic_json(tmp_path / 'parts' / 'a.json',
                    dict(start_id='a', fingerprint=digest, elapsed_seconds=72.))
        selected = _timed_predictions(tmp_path).loc[['x', 'y']]
        chart = rolling_tradeoff(selected, [0., .5, 1., 2.], minimum_pairs=1)
        position = chart.loc[chart.metric.eq('position_error_m')]
        np.testing.assert_allclose(position.x50.iloc[[0, -1]], expected)
        np.testing.assert_allclose(position.x25.iloc[[0, -1]], expected)


def test_tradeoff_groups_repeat_full_and_keep_only_their_ablation_series():
    from orbit_propagators.tradeoff import tradeoff_plot_groups

    summary = pd.DataFrame({'model': ['full', 'no_drag', 'exponential_atmosphere', 'gravity_50x50']})
    groups = {name: table.model.tolist() for name, _, table in tradeoff_plot_groups(summary, 'ablation')}
    assert groups == {
        'force_models': ['full', 'no_drag', 'exponential_atmosphere'],
        'gravity': ['full', 'gravity_50x50'],
    }


def test_notebook_tradeoff_keeps_one_time_per_arc_and_assigns_24h_once():
    from orbit_propagators.notebook_plots import NORM_METRICS, tradeoff_statistics

    pairs = pd.DataFrame({'horizon_s': 3600 * np.array([1., 2., 6., 8., 12., 24., 25., 72.])})
    errors = pd.DataFrame({metric: np.arange(8, dtype=float) for metric in NORM_METRICS})
    times = pd.DataFrame({'start_id': ['a', 'a', 'b', 'b', 'a', 'b', 'a', 'b'],
                          'elapsed_seconds': [10, 10, 30, 30, 10, 30, 10, 30]})
    stats = [(panel, elapsed, error, arcs, count)
             for panel, _, metric, elapsed, error, arcs, count in
             tradeoff_statistics(pairs, {'full': errors}, {'full': times})
             if metric == NORM_METRICS[0]]
    assert [(panel, arcs, count) for panel, _, _, arcs, count in stats] == [(0, 2, 3), (1, 2, 2), (2, 2, 2)]
    np.testing.assert_array_equal([row[1] for row in stats], [[15, 20, 25]] * 3)
    np.testing.assert_array_equal([row[2][1] for row in stats], [1, 4.5, 6.5])


def test_notebook_height_band_draws_no_polygons_between_supported_windows():
    from orbit_propagators.notebook_plots import FigurePair, height_quantiles

    height, quartiles = height_quantiles([0, 10, 1000, 1010], [1., 3., 11., 13.], minimum=2, width=100)
    gap = (height > 100) & (height < 900)
    assert np.isnan(quartiles[:, gap]).all()
    np.testing.assert_array_equal(quartiles[:, [0, -1]], [[1.5, 11.5], [2, 12], [2.5, 12.5]])
    figures = FigurePair([('', 'Ошибка', 'Высота')], ('', ''), columns=1)
    figures.band(0, height, quartiles, 'Модель', '#0072B2', horizontal=True)
    static, interactive = figures.figures()
    assert len(static.axes[0].collections[0].get_paths()) == 2
    assert list(interactive.data[0].x).count(None) == 2
    plt.close(static)


def test_notebook_horizon_and_paired_errors_match_scales_and_layers():
    from orbit_propagators.notebook_plots import (
        NOTEBOOK_WIDTH_PX, NORM_METRICS, PAIRED_POINT_LIMIT, paired_quantiles, plot_horizon, plot_paired,
    )

    size = 1000
    altitude = np.roll(np.geomspace(400., 40000., size), 351)
    pairs = pd.DataFrame({'horizon_s': 3600 * np.linspace(1., 72., size), 'altitude_km': altitude})
    x = np.geomspace(.01, 100., size)
    y = np.square(x)
    y[0] = 0.
    models = {
        'Orekit': pd.DataFrame(dict.fromkeys(NORM_METRICS, x)),
        'dSGP4': pd.DataFrame(dict.fromkeys(NORM_METRICS, y)),
    }

    static, interactive = plot_horizon('', pairs, models)
    try:
        assert all(ax.get_xscale() == 'linear' and ax.get_yscale() == 'log' for ax in static.axes)
        assert interactive.layout.xaxis.type in (None, 'linear')
        assert interactive.layout.yaxis.type == interactive.layout.yaxis2.type == 'log'
        assert all(trace.mode == 'lines' for trace in interactive.data)
        assert all(not isinstance(collection, PathCollection)
                   for ax in static.axes for collection in ax.collections)
        width, height = static.get_size_inches()
        assert interactive.layout.height == round(NOTEBOOK_WIDTH_PX * height / width)
    finally:
        plt.close(static)
    static, interactive = plot_paired(pairs, models, {})
    try:
        assert static.axes[0].get_yscale() == interactive.layout.yaxis.type == 'log'
        assert 'Orekit' in static.axes[0].get_xlabel() and 'dSGP4' in static.axes[0].get_ylabel()
        assert 'Orekit' in interactive.layout.xaxis.title.text
        assert 'dSGP4' in interactive.layout.yaxis.title.text
        _, dots, band, median = interactive.data[:4]
        assert dots.type == 'scatter' and dots.mode == 'markers'
        assert 0 < len(dots.x) <= PAIRED_POINT_LIMIT
        assert np.all(np.asarray(dots.y) > 0)
        assert interactive.layout.coloraxis.colorbar.title.text == static.axes[-1].get_ylabel() == 'Высота, км'
        selected = np.searchsorted(x, dots.x)
        np.testing.assert_array_equal(dots.customdata[:, 0], altitude[selected])
        np.testing.assert_allclose(dots.marker.color, np.log10(altitude[selected] / 400.) / 2)
        np.testing.assert_array_equal(static.axes[0].collections[0].get_array(), altitude[y > 0])
        assert dots.zorder < band.zorder < median.zorder
        assert static.axes[0].collections[0].get_zorder() < static.axes[0].collections[1].get_zorder()
        assert static.axes[0].collections[1].get_zorder() < static.axes[0].lines[-1].get_zorder()
        centers, quartiles = paired_quantiles(x, y)
        np.testing.assert_array_equal(median.x, centers)
        np.testing.assert_array_equal(median.y, quartiles[1])
    finally:
        plt.close(static)


def test_notebook_height_draws_all_static_pairs_and_limits_interactive_points():
    from orbit_propagators.notebook_plots import (
        DETAIL_PLOTLY_AXES_PX, HEIGHT_POINT_LIMIT, NORM_METRICS, plot_height,
    )

    size = 800
    altitude = np.linspace(400., 800., size)
    pairs = pd.DataFrame({'horizon_s': 3600 * np.repeat([2., 12., 48.], size),
                          'altitude_km': np.tile(altitude, 3)})
    models = {name: pd.DataFrame(dict.fromkeys(NORM_METRICS, pairs.altitude_km * factor))
              for name, factor in [('Orekit', .1), ('dSGP4', 1.)]}
    for static, interactive in plot_height('', pairs, models, 'arc_mean'):
        try:
            for ax in static.axes[:3]:
                clouds = [artist for artist in ax.collections if isinstance(artist, PathCollection)]
                assert len(clouds) == 2
                for cloud in clouds:
                    np.testing.assert_array_equal(cloud.get_array(), altitude)
                    np.testing.assert_array_equal(cloud.get_offsets()[:, 1], altitude)
            for axis in ('y', 'y2', 'y3'):
                traces = [t for t in interactive.data if t.yaxis == axis and t.mode == 'markers']
                assert sum(len(t.x) for t in traces) == HEIGHT_POINT_LIMIT
                for trace in traces:
                    expected = np.log(np.asarray(trace.y) / 400.) / np.log(800. / 400.)
                    np.testing.assert_allclose(trace.marker.color, expected)
            layout = interactive.layout
            assert layout.height - layout.margin.t - layout.margin.b >= DETAIL_PLOTLY_AXES_PX
        finally:
            plt.close(static)


def test_force_ablation_compares_matched_pairs_and_weights_each_start_once():
    from orbit_propagators.notebook_plots import force_ablation_statistics, plot_force_ablation

    starts = np.r_[np.arange(24), np.zeros(36, dtype=int), np.arange(12, 24)]
    hours = np.repeat([2., 24.], [60, 12])
    pairs = pd.DataFrame({'initial_observation_id': starts, 'horizon_s': hours * 3600.})
    change = np.where(starts == 0, 100., np.where(starts < 12, -3., hours / 2))
    models = {'no_srp': pd.DataFrame({'position_error_m': 10. + change}).iloc[::-1],
              'full': pd.DataFrame({'position_error_m': np.repeat(10., len(starts))})}
    accelerations = pd.DataFrame({'no_srp': np.repeat([0., 1e-6], 12)})
    centers, summary = force_ablation_statistics(pairs, models, accelerations.no_srp)
    np.testing.assert_array_equal(centers, [0., 1e-6])
    assert summary.starts.tolist() == [12, 12, 12]
    np.testing.assert_array_equal(summary[['window', 'median']], [[0, -3], [0, 1], [1, 12]])
    static, interactive = plot_force_ablation(accelerations, [(pairs, models)])
    try:
        assert interactive.layout.shapes[0].y0 == 0.
        assert interactive.layout.xaxis.ticktext[0] == '0'
        np.testing.assert_array_equal(interactive.data[0].customdata[:, 0], [-3., 1.])
    finally:
        plt.close(static)


def test_full_orekit_force_height_chart_shares_axes_for_all_accelerations():
    from orbit_propagators.force_analysis import FORCE_LABELS
    from orbit_propagators.notebook_plots import plot_force_height

    forces = {'central_gravity': 8., 'full': .01, **dict.fromkeys(FORCE_LABELS, 1e-6)}
    accelerations = pd.DataFrame(forces, index=range(16)).assign(altitude_km=np.linspace(400, 800, 16))
    figures = list(plot_force_height(accelerations))
    try:
        static, interactive = figures[0]
        assert len(static.axes) == 1
        assert len(static.axes[0].lines) == len(forces)
        lines = [trace for trace in interactive.data if trace.showlegend]
        assert len(lines) == len(forces)
        assert {trace.xaxis for trace in lines} == {'x'}
        assert {trace.yaxis for trace in lines} == {'y'}
        np.testing.assert_allclose(lines[0].customdata[:, 1], 8.)
        np.testing.assert_allclose(lines[1].customdata[:, 1], .01)
    finally:
        for static, _ in figures:
            plt.close(static)
