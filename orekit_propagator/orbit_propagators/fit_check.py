"""Targeted inverse-SGP4 checks, never a full future-VCM experiment."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from ._lm import FIT_PROTOCOL, MeanElements, initialize, propagate_raw, independent_state
from .bstar import load_bstar
from .data import load_sample, STATE_COLUMNS
from .errors import Sgp4FitFailure
from .planning import dsgp4_model_provenance
from .provenance import atomic_json, finite_diagnostics, source_hashes, file_sha256, environment
from .settings import Sgp4FitSettings
from .sgp4 import Sgp4Spacecraft


def select_cases(starts: pd.DataFrame, *, all_starts: bool = False) -> tuple[pd.DataFrame, dict]:
    fixture = json.loads(Path(__file__).with_name('fit_regressions.json').read_text('utf-8'))
    first = set(starts.groupby('norad_id', sort=False).head(1).start_id)
    failed = set(fixture['previous_failures'])
    epochs = set(fixture['time_regressions'])
    chosen = starts.copy() if all_starts else starts.loc[starts.start_id.isin(first | failed | epochs)].copy()
    chosen['previous_failure'] = chosen.start_id.isin(failed)
    chosen['time_regression'] = chosen.start_id.isin(epochs)
    chosen['first_per_satellite'] = chosen.start_id.isin(first)
    return chosen, fixture


def run_fit_check(cfg: dict, paths, root: Path, *, sample: str, all_starts: bool = False) -> dict:
    """Fit selected epoch states, save every diagnostic, compare four short arcs.

    Only two near-earth and two deep-space models get kernel checks at four
    times. No future VCM values enter the fitter or these model comparisons.
    """
    import torch
    torch.set_num_threads(1)
    obs, starts, _, manifest = load_sample(paths.vcm, sample)
    chosen, fixture = select_cases(starts, all_starts=all_starts)
    bstar, bmanifest = load_bstar(paths.bstar, sample, obs.reset_index(), manifest)
    scope = root / 'fit_checks' / f'validation_{sample}'
    mode = 'all_starts' if all_starts else 'targeted'
    output = scope / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{mode}'
    output.mkdir(parents=True)
    atomic_json(output / 'manifest.json', dict(protocol=FIT_PROTOCOL, sample=sample,
        scope='initial-state conversion and bounded kernel checks; no full experiment',
        settings=cfg['fit'], vcm=manifest, bstar=bmanifest, environment=environment('dsgp4'),
        sources=source_hashes('dsgp4'), dsgp4_model=dsgp4_model_provenance(),
        verification_source_sha256=file_sha256(Path(__file__)),
        fixture_sha256=file_sha256(Path(__file__).with_name('fit_regressions.json'))))
    chosen.to_csv(output / 'selection.csv', index=False)
    atomic_json(scope / 'latest.json', dict(status='running', output=str(output), total=len(chosen)))
    records = []; arcs = []; checked = {'n': 0, 'd': 0}; started = time.perf_counter()
    print(f'fit-check {sample}: {len(chosen)} initial states; no full experiment', flush=True)
    for index, (_, selected) in enumerate(chosen.iterrows(), 1):
        key = selected.start_id; row = obs.loc[key]; history = bstar.loc[key]
        entry = dict(start_id=key, norad_id=int(row.norad_id),
            previous_failure=bool(selected.previous_failure), time_regression=bool(selected.time_regression),
            first_per_satellite=bool(selected.first_per_satellite))
        tick = time.perf_counter()
        try:
            if history.bstar_status != 'available':
                raise Sgp4FitFailure('Historical B* unavailable', reason_code='input_unavailable')
            policy = Sgp4FitSettings(bstar=float(history.bstar_per_earth_radius), norad_id=int(row.norad_id), **cfg['fit'])
            spacecraft = Sgp4Spacecraft(policy, paths=paths)
            state = row[list(STATE_COLUMNS)].to_numpy(float) * 1000.
            epoch = row.epoch_utc.timestamp()
            spacecraft.propagate(state, epoch_seconds=epoch, duration_seconds=0.)
            info = spacecraft.diagnostics
            original = MeanElements.from_dict(info['full_precision_tle'])
            restored = MeanElements.from_dict(json.loads(json.dumps(original.to_dict(), allow_nan=False)))
            if original != restored:
                raise AssertionError('Full-precision serialization changed elements or epoch')
            satellite = initialize(restored)
            before = propagate_raw(initialize(original), 0.)
            after = propagate_raw(satellite, 0.)
            if not np.array_equal(before, after) or restored.bstar != policy.bstar:
                raise AssertionError('Full-precision roundtrip changed initial state or B*')
            method = satellite._method
            if checked[method] < 2:
                for elapsed in (0., 6 * 3600., 24 * 3600., 72 * 3600.):
                    actual = propagate_raw(satellite, elapsed / 60.)
                    reference = independent_state(restored, epoch, elapsed)
                    dr = float(np.linalg.norm(actual[:3] - reference[:3]) * 1000.)
                    dv = float(np.linalg.norm(actual[3:] - reference[3:]) * 1000.)
                    arcs.append(dict(start_id=key, method=method, elapsed_seconds=elapsed, dr_m=dr, dv_m_s=dv))
                    if dr > .001 or dv > 1e-6:
                        raise AssertionError(f'Independent kernel discrepancy: {dr} m, {dv} m/s')
                checked[method] += 1
            entry.update(status='ok', seed=info['seed'], iterations=info['iterations'],
                sgp4_calls=info['sgp4_calls'], position_residual_m=info['position_residual_m'],
                velocity_residual_m_s=info['velocity_residual_m_s'],
                independent_position_residual_m=info['independent_position_residual_m'],
                independent_velocity_residual_m_s=info['independent_velocity_residual_m_s'],
                jacobian_condition=info['scaled_fit_jacobian_condition'], method=method,
                diagnostics=info, roundtrip_exact=True)
        except Exception as exc:
            entry.update(status='failed', reason_code=getattr(exc, 'reason_code', type(exc).__name__),
                message=str(exc), diagnostics=getattr(exc, 'diagnostics', {}), traceback=traceback.format_exc())
        entry['elapsed_seconds'] = time.perf_counter() - tick
        atomic_json(output / f'{key}.json', finite_diagnostics(entry))
        records.append({k: v for k, v in entry.items() if k not in ('diagnostics', 'traceback')})
        print(f'fit-check {sample}: {index}/{len(chosen)}; NORAD={row.norad_id}; {entry["status"]}; '
              f'{entry["elapsed_seconds"]:.2f} s; {entry.get("reason_code", "")}', flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(output / 'starts.csv', index=False)
    pd.DataFrame(arcs).to_csv(output / 'kernel_checks.csv', index=False)
    ok = frame.status.eq('ok')
    summary = dict(status='passed' if ok.all() else 'failed', sample=sample, protocol=FIT_PROTOCOL,
        output=str(output), total=len(frame), accepted=int(ok.sum()), failures=int((~ok).sum()),
        previous_failures_checked=int(frame.previous_failure.sum()),
        previous_failures_recovered=int((ok & frame.previous_failure).sum()),
        time_regressions_checked=int(frame.time_regression.sum()),
        time_regressions_passed=int((ok & frame.time_regression).sum()),
        first_satellites_checked=int(frame.first_per_satellite.sum()),
        kernel_arcs=checked, kernel_comparisons=len(arcs), elapsed_seconds=time.perf_counter() - started,
        maximum_position_residual_m=float(frame.loc[ok, 'position_residual_m'].max()) if ok.any() else None,
        maximum_velocity_residual_m_s=float(frame.loc[ok, 'velocity_residual_m_s'].max()) if ok.any() else None,
        fixture_counts={k: len(fixture[k]) for k in ('previous_failures', 'time_regressions')})
    atomic_json(output / 'summary.json', finite_diagnostics(summary))
    atomic_json(scope / 'latest.json', finite_diagnostics(summary))
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    return summary
