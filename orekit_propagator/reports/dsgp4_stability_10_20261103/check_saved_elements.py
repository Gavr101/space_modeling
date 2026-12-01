"""Fast independent checks at t=0 and last saved epoch; never refit an orbit."""
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sgp4.api import Satrec, WGS84, jday
from sgp4.exporter import export_tle

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from orbit_propagators.config import load_config
from orbit_propagators.data import load_sample, STATE_COLUMNS
from orbit_propagators.runtime import configure_data, absolute_date, transform_state
from analyze import describe


def satellite(meta, norad_id, wrap=False):
    d = meta['diagnostics']
    e, argp, inc, mean, motion, node = d['elements']
    if wrap:
        argp, mean, node = [value % (2*np.pi) for value in (argp, mean, node)]
    sat = Satrec()
    sat.sgp4init(WGS84, 'i', norad_id, d['tle_epoch_jd']-2433281.5,
                 d['bstar'], d['ndot'], d['nddot'], e, argp, inc, mean, motion, node)
    return sat


def main():
    import dsgp4
    folder = Path(__file__).resolve().parent
    _, paths, root = load_config(PROJECT/'experiment.json')
    obs, _, _, _ = load_sample(paths.vcm, '10')
    output = root/'validation_10/dsgp4/fit_lm'
    metas = [json.loads(p.read_text('utf-8')) for p in (output/'parts').glob('*.json')]
    metas = [m for m in metas if m['status']=='ok']
    frame = pd.read_parquet(output/'predictions.parquet')
    frame = frame.loc[frame.status.eq('ok')]
    last = frame.sort_values('horizon_s').groupby('start_id', sort=False).tail(1).set_index('start_id')
    configure_data(paths)
    records = []
    for index, meta in enumerate(metas, 1):
        key = meta['start_id']; row = obs.loc[key]; d = meta['diagnostics']
        epoch = row.epoch_utc.timestamp(); date = absolute_date(epoch)
        dt = datetime.fromtimestamp(epoch, timezone.utc).replace(tzinfo=None)
        mjd = dsgp4.util.from_datetime_to_mjd(dt)
        true_jd, true_fraction = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                                     dt.second+dt.microsecond/1e6)
        offset = (mjd-d['tle_epoch_mjd'])*1440.
        sat = satellite(meta, int(row.norad_id))
        error, r, v = sat.sgp4_tsince(offset)
        if error:
            raise RuntimeError((key, 'independent epoch error', error))
        actual = transform_state(np.r_[r,v]*1000., date, 'TEME', 'EME2000')
        initial = row[list(STATE_COLUMNS)].to_numpy(float)*1000.
        target = last.loc[key]; horizon = float(target.horizon_s)
        error, r, v = sat.sgp4_tsince(offset+horizon/60.)
        if error:
            raise RuntimeError((key, 'independent future error', error))
        forecast = transform_state(np.r_[r,v]*1000., date.shiftedBy(horizon), 'TEME', 'EME2000')
        saved = target[[f'predicted_{j}_si' for j in range(6)]].to_numpy(float)
        # The pipeline uses TLE._epoch for tsince, while SGP4 is initialized
        # with the Julian epoch. Check their consistency before attributing
        # the complete text roundtrip error to field quantization.
        native_epoch_mjd = (sat.jdsatepoch-2400000.5)+sat.jdsatepochF
        native_offset = ((true_jd-sat.jdsatepoch)+(true_fraction-sat.jdsatepochF))*1440.
        error, r, v = sat.sgp4_tsince(native_offset)
        if error:
            raise RuntimeError((key, 'canonical epoch error', error))
        canonical = transform_state(np.r_[r,v]*1000., date, 'TEME', 'EME2000')
        # Quantization check: standard two-line export then reparse, holding the
        # independent SGP4 implementation fixed on both sides of the comparison.
        normal = satellite(meta, int(row.norad_id), wrap=True)
        line1, line2 = export_tle(normal)
        rounded = Satrec.twoline2rv(line1, line2, WGS84)
        rounded_epoch_mjd = (rounded.jdsatepoch-2400000.5)+rounded.jdsatepochF
        rounded_offset = ((true_jd-rounded.jdsatepoch)+(true_fraction-rounded.jdsatepochF))*1440.
        error, r, v = rounded.sgp4_tsince(rounded_offset)
        if error:
            raise RuntimeError((key, 'text TLE error', error))
        text_state = transform_state(np.r_[r,v]*1000., date, 'TEME', 'EME2000')
        records.append(dict(start_id=key, norad_id=int(row.norad_id), method=sat.method,
            initial_independent_dr_m=float(np.linalg.norm(actual[:3]-initial[:3])),
            initial_independent_dv_m_s=float(np.linalg.norm(actual[3:]-initial[3:])),
            last_horizon_h=horizon/3600.,
            forecast_independent_vs_saved_dr_m=float(np.linalg.norm(forecast[:3]-saved[:3])),
            forecast_independent_vs_saved_dv_m_s=float(np.linalg.norm(forecast[3:]-saved[3:])),
            original_utc_mjd_error_seconds=float((mjd-((true_jd-2400000.5)+true_fraction))*86400.),
            effective_tsince_error_seconds=float((offset-native_offset)*60.),
            epoch_mismatch_seconds=float((native_epoch_mjd-d['tle_epoch_mjd'])*86400.),
            canonical_tle_vs_vcm_dr_m=float(np.linalg.norm(canonical[:3]-initial[:3])),
            canonical_tle_vs_vcm_dv_m_s=float(np.linalg.norm(canonical[3:]-initial[3:])),
            text_quantization_dr_m=float(np.linalg.norm(text_state[:3]-canonical[:3])),
            text_quantization_dv_m_s=float(np.linalg.norm(text_state[3:]-canonical[3:])),
            text_vs_vcm_dr_m=float(np.linalg.norm(text_state[:3]-initial[:3]))))
        if index % 200 == 0:
            print(f'Checked {index}/{len(metas)} saved element sets', flush=True)
    table = pd.DataFrame(records)
    table.to_csv(folder/'independent_and_tle_text_checks.csv', index=False)
    result = dict(starts=len(records), independent_comparisons=2*len(records),
        method_counts=table.method.value_counts().to_dict(),
        epoch_mismatch_over_1ms=int(table.epoch_mismatch_seconds.abs().gt(.001).sum()),
        original_utc_mjd_error_over_1ms=int(table.original_utc_mjd_error_seconds.abs().gt(.001).sum()),
        effective_tsince_error_over_1ms=int(table.effective_tsince_error_seconds.abs().gt(.001).sum()),
        stats={column:describe(table[column]) for column in table.columns if column not in ('start_id','norad_id','method')})
    result['by_satellite'] = [dict(norad_id=int(norad), starts=len(g), method=g.method.iloc[0],
        initial_dr_max_m=g.initial_independent_dr_m.max(),
        epoch_mismatch_over_1ms=int(g.epoch_mismatch_seconds.abs().gt(.001).sum()),
        effective_tsince_error_over_1ms=int(g.effective_tsince_error_seconds.abs().gt(.001).sum()),
        canonical_initial_dr_max_m=g.canonical_tle_vs_vcm_dr_m.max(),
        forecast_difference_max_m=g.forecast_independent_vs_saved_dr_m.max(),
        text_quantization_median_m=g.text_quantization_dr_m.median(),
        text_quantization_max_m=g.text_quantization_dr_m.max()) for norad, g in table.groupby('norad_id')]
    (folder/'independent_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
