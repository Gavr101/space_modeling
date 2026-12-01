"""Summarize existing checkpoints; no fitting or orbital experiments."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from orbit_propagators.config import load_config
from orbit_propagators.data import load_sample
from orbit_propagators.runner import read_parts
from orbit_propagators.analysis import residuals, bin_indices


def describe(values):
    values = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(float)
    finite = values[np.isfinite(values)]
    return dict(count=len(values), finite=len(finite), **(
        dict(zip(('min', 'median', 'p95', 'max'), map(float, np.quantile(finite, [0, .5, .95, 1]))))
        if len(finite) else {}))


def main():
    folder = Path(__file__).resolve().parent
    cfg, paths, root = load_config(PROJECT/'experiment.json')
    obs, starts, pairs, _ = load_sample(paths.vcm, '10')
    output = root/'validation_10/dsgp4/fit_lm'
    frame, metas = read_parts(output, starts.start_id.tolist())
    assert set(frame.pair_id) == set(pairs.pair_id)
    manifest = json.loads((output/'manifest.json').read_text('utf-8'))
    assert all(m['fingerprint'] == manifest['fingerprint'] for m in metas)
    rows = []
    for m in metas:
        row = obs.loc[m['start_id']]
        d = m['diagnostics']
        rows.append(dict(start_id=m['start_id'], norad_id=int(row.norad_id), name=row.common_name,
            status=m['status'], reason=m.get('reason_code', ''), epoch=str(row.epoch_utc),
            vcm_eccentricity=float(row.eccentricity), perigee_km=float(row.perigee_altitude_km),
            apogee_km=float(row.apogee_altitude_km),
            fitted_eccentricity=d.get('elements', [np.nan])[0],
            mean_motion_rad_min=d.get('elements', [np.nan]*5)[4],
            initial_dr_m=d.get('position_residual_m', np.nan),
            initial_dv_m_s=d.get('velocity_residual_m_s', np.nan),
            lm_success=d.get('success', False), nfev=d.get('nfev', np.nan),
            jac_condition=d.get('scaled_fit_jacobian_condition', np.nan),
            elapsed_seconds=m['elapsed_seconds'], bstar=d.get('bstar', np.nan)))
    fits = pd.DataFrame(rows)
    fits.to_csv(folder/'start_diagnostics.csv', index=False)
    by_sat = []
    for norad, g in fits.groupby('norad_id'):
        by_sat.append(dict(norad_id=int(norad), name=g.name.iloc[0], starts=len(g),
            ok=int(g.status.eq('ok').sum()), initial_threshold_failed=int(g.reason.eq('initial_residual_exceeds_threshold').sum()),
            nonfinite_trial=int(g.reason.eq('lm_nonfinite_trial').sum()),
            success_percent=100*g.status.eq('ok').mean(), vcm_e_min=g.vcm_eccentricity.min(),
            vcm_e_max=g.vcm_eccentricity.max()))
    satellites = pd.DataFrame(by_sat)
    satellites.to_csv(folder/'fit_by_satellite.csv', index=False)
    accepted = fits.loc[fits.status.eq('ok')]
    refused = fits.loc[fits.reason.eq('initial_residual_exceeds_threshold')]
    diagnostic = dict(total=len(fits), accepted=len(accepted), accepted_percent=100*len(accepted)/len(fits),
        reasons=fits.reason.value_counts().to_dict(), lm_success=int(fits.lm_success.sum()),
        accepted_stats={c:describe(accepted[c]) for c in ('initial_dr_m','initial_dv_m_s','nfev','jac_condition','elapsed_seconds')},
        refused_stats={c:describe(refused[c]) for c in ('initial_dr_m','initial_dv_m_s','fitted_eccentricity','vcm_eccentricity','jac_condition')},
        refused_e_below_1e_8=int(refused.fitted_eccentricity.lt(1e-8).sum()),
        frame_status_counts=frame.status.value_counts().to_dict(),
        total_pairs=len(frame), successful_pairs=int(frame.status.eq('ok').sum()),
        checkpoint_fingerprint=manifest['fingerprint'])
    good = residuals(frame)
    horizon_rows = []
    good['bin_index'] = bin_indices(good.horizon_s.to_numpy(), cfg['horizon_edges_hours'])
    for index, g in good.groupby('bin_index'):
        edges = cfg['horizon_edges_hours']
        horizon_rows.append(dict(horizon=f'{edges[index]:g}–{edges[index+1]:g}', pairs=len(g),
            satellites=g.norad_id.nunique(), position_median_km=g.position_error_m.median()/1000,
            position_p95_km=g.position_error_m.quantile(.95)/1000,
            velocity_median_m_s=g.velocity_error_m_s.median(), velocity_p95_m_s=g.velocity_error_m_s.quantile(.95),
            radial_abs_median_km=g.abs_radial_error_m.median()/1000,
            along_abs_median_km=g.abs_along_track_error_m.median()/1000,
            cross_abs_median_km=g.abs_cross_track_error_m.median()/1000))
    horizons = pd.DataFrame(horizon_rows)
    horizons.to_csv(folder/'forecast_by_horizon.csv', index=False)
    long = []
    for norad, g in good.loc[good.horizon_s.gt(32*3600)].groupby('norad_id'):
        long.append(dict(norad_id=int(norad), pairs=len(g), median_km=g.position_error_m.median()/1000,
            p95_km=g.position_error_m.quantile(.95)/1000, max_km=g.position_error_m.max()/1000,
            median_dv_m_s=g.velocity_error_m_s.median()))
    long = pd.DataFrame(long)
    long.to_csv(folder/'forecast_32_72h_by_satellite.csv', index=False)
    diagnostic['fit_by_satellite'] = by_sat
    diagnostic['forecast_by_horizon'] = horizon_rows
    diagnostic['forecast_32_72h_by_satellite'] = long.to_dict('records')
    (folder/'summary.json').write_text(json.dumps(diagnostic, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in diagnostic.items() if not isinstance(v, list)}, ensure_ascii=False, indent=2))
    print(satellites.to_string(index=False))
    print(horizons.to_string(index=False))
    print(long.to_string(index=False))


if __name__ == '__main__':
    main()
