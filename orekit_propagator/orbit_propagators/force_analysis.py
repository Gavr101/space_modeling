"""Мгновенные ускорения моделей сил в начальных VCM."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .data import STATE_COLUMNS
from .gravity_ablation import gravity_scenarios
from .orekit import OrekitSpacecraft
from .plotting import COLORS, STYLE
from .runtime import absolute_date, configure_data, get_frame
from .settings import MU_EARTH, R_EARTH, ForceSettings, SpaceWeather, SpacecraftParameters


FORCE_LABELS = {
    'no_drag': 'Атмосферное сопротивление',
    'no_sun': 'Притяжение Солнца',
    'no_moon': 'Притяжение Луны',
    'no_srp': 'Давление солнечного света',
    'no_earth_radiation': 'Излучение Земли',
    'no_solid_tides': 'Твёрдые приливы',
    'no_ocean_tides': 'Океанические приливы',
    'no_relativity': 'Релятивистская поправка',
}
_MODEL_SCENARIOS = {
    'DragForce': 'no_drag',
    'Sun': 'no_sun',
    'Moon': 'no_moon',
    'SolarRadiationPressure': 'no_srp',
    'KnockeRediffusedForceModel': 'no_earth_radiation',
    'SolidTides': 'no_solid_tides',
    'OceanTides': 'no_ocean_tides',
    'Relativity': 'no_relativity',
}
_RADIATION_SCENARIOS = {'no_srp', 'no_earth_radiation'}


class _ForceModels(list):
    addForceModel = list.append

    def getAllForceModels(self):
        return self


def initial_force_accelerations(paths, starts: pd.DataFrame, sample: str, *, scenarios=()) -> pd.DataFrame:
    """Нормы ускорений Orekit в м/с². Каждое начальное состояние имеет один вес."""
    configure_data(paths)
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel, NewtonianAttraction
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit
    from org.orekit.propagation import SpacecraftState
    from org.orekit.utils import IERSConventions, PVCoordinates

    columns = ['observation_id', 'norad_id', 'epoch_utc', 'ballistic_coefficient_m2_kg',
               'srp_coefficient_m2_kg', 'f10', 'average_f10', 'average_ap', *STATE_COLUMNS]
    obs = pd.read_parquet(paths.vcm / f'validation_{sample}_observations.parquet', columns=columns)
    obs = obs.set_index('observation_id').loc[starts.start_id]
    gravity = {name: forces for name, forces in {'full': ForceSettings(), **gravity_scenarios()}.items()
               if name in scenarios}
    include_exponential = 'exponential_atmosphere' in scenarios
    keys = ['central_gravity', *FORCE_LABELS, *gravity]
    if include_exponential:
        keys.append('exponential_atmosphere')
    if obs.empty:
        return pd.DataFrame(columns=['norad_id', 'altitude_km', *keys], index=obs.index)

    inertial = get_frame('EME2000')
    body = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(R_EARTH, 1 / 298.257223563, body)
    # With Orekit's isotropic single-coefficient model the acceleration is
    # linear in reflectivity. Set it at construction for both radiation models.
    full = OrekitSpacecraft(paths=paths, forces=ForceSettings(density_model=None),
                           parameters=SpacecraftParameters(reflectivity_coefficient=1.))
    built = _ForceModels([NewtonianAttraction(MU_EARTH)])
    full._add_force_models(built, body, earth)
    full._verify_forces(built)
    models = {}
    for model in built:
        key = str(model.getClass().getSimpleName())
        if key == 'ThirdBodyAttraction':
            key = str(model.getBodyName())
        if key in _MODEL_SCENARIOS:
            models[_MODEL_SCENARIOS[key]] = model
    if set(models) != set(FORCE_LABELS) - {'no_drag'}:
        raise RuntimeError('Unexpected Orekit perturbation models')
    models['central_gravity'] = built[0]
    for name, forces in gravity.items():
        provider = GravityFieldFactory.getNormalizedProvider(forces.gravity_degree, forces.gravity_order)
        models[name] = HolmesFeatherstoneAttractionModel(body, provider)
    drag_only = ForceSettings(third_body_sun=False, third_body_moon=False,
                              solar_radiation_pressure=False, earth_radiation_model=False,
                              tide_model=False, ocean_tides=False, relativity=False)
    states = obs[list(STATE_COLUMNS)].to_numpy(float) * 1000
    altitude = (np.linalg.norm(states[:, :3], axis=1) - R_EARTH) / 1000
    drag_settings = {'no_drag': drag_only}
    if include_exponential:
        drag_settings['exponential_atmosphere'] = replace(drag_only, density_model='exp')
    values = np.empty((len(obs), len(keys)))
    for i, (row, pv) in enumerate(zip(obs.itertuples(), states)):
        date = absolute_date(row.epoch_utc.timestamp())
        orbit = CartesianOrbit(PVCoordinates(Vector3D(*pv[:3]), Vector3D(*pv[3:])),
                               inertial, date, MU_EARTH)
        state = SpacecraftState(orbit, 1.)
        for key, forces in drag_settings.items():
            drag = OrekitSpacecraft(
                paths=paths, forces=forces,
                parameters=SpacecraftParameters(drag_coefficient=row.ballistic_coefficient_m2_kg),
                space_weather=SpaceWeather(row.f10, row.average_f10, row.average_ap))
            built_drag = _ForceModels([NewtonianAttraction(MU_EARTH)])
            drag._add_force_models(built_drag, body, earth)
            drag._verify_forces(built_drag)
            models[key] = next(model for model in built_drag
                               if str(model.getClass().getSimpleName()) == 'DragForce')
        for j, key in enumerate(keys):
            model = models[key]
            norm = model.acceleration(state, model.getParameters(date)).getNorm()
            values[i, j] = norm * row.srp_coefficient_m2_kg if key in _RADIATION_SCENARIOS else norm
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite perturbation acceleration')
    return pd.DataFrame(values, columns=keys, index=obs.index).assign(
        norad_id=obs.norad_id, altitude_km=altitude)


def force_by_altitude(accelerations, altitude_edges_km):
    edges = np.asarray(altitude_edges_km, dtype=float)
    bins = pd.cut(accelerations.altitude_km, edges, right=False)
    labels = [f'{lo:g}–{hi:g}' if np.isfinite(hi) else f'≥{lo:g}'
              for lo, hi in zip(edges[:-1], edges[1:])]
    rows = []
    if bins.isna().any():
        raise ValueError('Altitude bounds must cover all starts')
    for i, (_, group) in enumerate(accelerations.groupby(bins, observed=False)):
        for key, label in FORCE_LABELS.items():
            low, median, high = group[key].quantile([.05, .50, .95])
            rows.append(dict(altitude_bin=i, altitude_km=labels[i], scenario=key, force=label,
                             starts=len(group), spacecraft=group.norad_id.nunique(),
                             p05_m_s2=low, median_m_s2=median, p95_m_s2=high))
    return pd.DataFrame(rows)


def plot_force_by_altitude(summary):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import SymmetricalLogLocator

    labels = summary.altitude_km.unique()
    x = np.arange(len(labels))
    positive = summary[['p05_m_s2', 'median_m_s2', 'p95_m_s2']].to_numpy(float)
    positive = positive[positive > 0]
    threshold = max(1e-14, 10. ** np.floor(np.log10(positive.min()))) if positive.size else 1e-14
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11.6, 5.8), layout='constrained')
        offsets = np.linspace(-.24, .24, len(FORCE_LABELS))
        markers = ('o', 's', '^', 'D', 'v', 'P', 'X', 'h')
        for (key, label), color, offset, marker in zip(FORCE_LABELS.items(), COLORS, offsets, markers):
            group = summary.loc[summary.scenario.eq(key)]
            p05, median, p95 = (group[column].to_numpy() for column in
                                ('p05_m_s2', 'median_m_s2', 'p95_m_s2'))
            ax.vlines(x + offset, p05, p95, color=color, alpha=.45, linewidth=1.1)
            ax.plot(x + offset, median, color=color, marker=marker, markersize=4.5,
                    linewidth=1.4, label=label, zorder=3)
        ax.set_xticks(x, labels)
        ax.grid(axis='y', alpha=.28)
        ax.set_yscale('symlog', linthresh=threshold)
        ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=threshold))
        ax.yaxis.get_major_locator().set_params(numticks=9)
        ax.set_ylim(0, 1.65 * positive.max() if positive.size else threshold)
        ax.set(xlabel='Геоцентрическая высота в начальном VCM, км', ylabel='Модуль ускорения, м/с²')
        ax.set_title('Ускорения возмущений по высоте', loc='left', fontweight='bold')
        fig.legend(loc='outside lower center', ncol=3, fontsize=9)
    return fig
