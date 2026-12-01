"""Regression checks for epoch accuracy, near-circular fits and safe migration."""
from datetime import datetime, timezone
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orbit_propagators._lm import (FIT_PROTOCOL, MeanElements, utc_jd, initialize,
    propagate_raw, independent_state, numerical_jacobian)
from orbit_propagators.settings import DataPaths, Sgp4FitSettings
from orbit_propagators.runtime import configure_data, absolute_date, transform_state
from orbit_propagators.sgp4 import Sgp4Spacecraft
from orbit_propagators.errors import Sgp4FitFailure


@pytest.mark.parametrize('microsecond', [0, 1, 9, 10, 95, 999, 10000, 99999, 100000, 999999])
@pytest.mark.parametrize('calendar', [(2023, 1, 1, 0, 0, 0), (2023, 12, 31, 23, 59, 59)])
def test_split_epoch_against_independent_calendar(calendar, microsecond):
    from sgp4.api import jday
    dt = datetime(*calendar, microsecond, tzinfo=timezone.utc)
    a, b = utc_jd(dt.timestamp())
    jd, fr = jday(*calendar[:-1], calendar[-1] + microsecond / 1e6)
    assert abs(((a-jd)+(b-fr))*86400.) < 1e-9
    assert 0 <= b < 1


def synthetic_record(e=.001, inc=.9, period_minutes=95., epoch=None, bstar=0.):
    epoch = epoch or datetime(2023, 1, 1, 23, 59, 59, 95, tzinfo=timezone.utc)
    jd, fr = utc_jd(epoch.timestamp())
    return MeanElements((e, .7, inc, 1.1, 2*np.pi/period_minutes, 2.3), jd, fr,
                        epoch.isoformat(timespec='microseconds'), bstar, 99999), epoch.timestamp()


@pytest.mark.parametrize('eccentricity,inclination,period', [
    (0., .9, 95.), (1e-8, .9, 95.), (1e-6, .9, 95.),
    (.0002, 1e-8, 95.), (.0002, np.pi-1e-6, 95.),
    (.001, np.radians(98.), 100.), (.0001, 1e-6, 1440.), (.6, 1.1, 720.),
])
def test_recover_synthetic_sgp4_states(eccentricity, inclination, period):
    configure_data(DataPaths())
    original, epoch = synthetic_record(eccentricity, inclination, period)
    target_teme = independent_state(original, epoch)*1000.
    target = transform_state(target_teme, absolute_date(epoch), 'TEME', 'EME2000')
    spacecraft = Sgp4Spacecraft(Sgp4FitSettings(bstar=original.bstar))
    _, states = spacecraft.propagate(target, epoch_seconds=epoch, duration_seconds=0.)
    assert np.linalg.norm(states[0,:3]-target[:3]) <= .001
    assert np.linalg.norm(states[0,3:]-target[3:]) <= 1e-6
    record = MeanElements.from_dict(spacecraft.diagnostics['full_precision_tle'])
    restored = MeanElements.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored == record and restored.bstar == original.bstar
    # Angles may be undefined at a circle/equator: compare physical states.
    np.testing.assert_array_equal(propagate_raw(initialize(record), 0.), propagate_raw(initialize(restored), 0.))


@pytest.mark.parametrize('period,eccentricity,inclination', [(95., .001, .9), (720., .6, 1.1), (1440., .0001, .01)])
def test_kernel_independent_at_four_horizons(period, eccentricity, inclination):
    record, epoch = synthetic_record(eccentricity, inclination, period, bstar=-1e-5)
    sat = initialize(record)
    for seconds in (0., 6*3600., 24*3600., 72*3600.):
        actual = propagate_raw(sat, seconds/60.)
        expected = independent_state(record, epoch, seconds)
        assert np.linalg.norm(actual[:3]-expected[:3])*1000 <= .001
        assert np.linalg.norm(actual[3:]-expected[3:])*1000 <= 1e-6
    assert float(sat._bstar) == record.bstar


def test_elapsed_si_time_across_utc_leap_second():
    configure_data(DataPaths())
    epoch = datetime(2016, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    record, posix = synthetic_record(epoch=epoch)
    assert absolute_date(posix+1).durationFrom(absolute_date(posix)) == 2.
    assert absolute_date(posix).shiftedBy(2.).durationFrom(absolute_date(posix+1)) == 0.
    expected = independent_state(record, posix, 2.)
    actual = propagate_raw(initialize(record), 2./60.)
    assert np.linalg.norm(actual[:3]-expected[:3])*1000 <= .001


def test_invalid_difference_probes_reduce_step_and_continue():
    rejected = []
    def fun(x):
        if np.max(np.abs(x)) > 1e-8:
            rejected.append(1)
            return np.full(6, np.nan)
        return 2*x
    jac = numerical_jacobian(fun, np.zeros(6))
    assert rejected
    np.testing.assert_allclose(jac, 2*np.eye(6), atol=1e-10)


def test_invalid_seed_falls_back_with_diagnostics(monkeypatch):
    import orbit_propagators._lm as fitter
    import dsgp4
    configure_data(DataPaths())
    record, epoch = synthetic_record()
    target = independent_state(record, epoch)*1000.
    invalid = (2., *record.elements[1:])
    # Neither the broken calendar helper nor the rounding text constructor
    # may appear anywhere in the numerical fit path.
    monkeypatch.setattr(dsgp4.util, 'from_datetime_to_mjd', lambda *args: pytest.fail('Legacy MJD helper used'))
    monkeypatch.setattr(dsgp4.TLE, '__init__', lambda *args, **kwargs: pytest.fail('Text TLE constructor used'))
    monkeypatch.setattr(fitter, '_seeds', lambda *args: iter([
        ('invalid_seed', invalid, None), ('valid_seed', record.elements, None)]))
    fitted, diagnostics = fitter.fit_state(target, epoch_seconds=epoch, date=absolute_date(epoch),
                                          policy=Sgp4FitSettings(bstar=record.bstar))
    assert diagnostics['seed'] == 'valid_seed'
    assert diagnostics['attempts'][0]['reason_code'] == 'invalid_trial'
    assert diagnostics['attempts'][1]['success']


def test_invalid_model_trial_is_rejected_without_aborting_fit(monkeypatch):
    import orbit_propagators._lm as fitter
    configure_data(DataPaths())
    record, epoch = synthetic_record()
    target = independent_state(record, epoch)*1000.
    initial = list(record.elements); initial[3] += .01
    monkeypatch.setattr(fitter, '_seeds', lambda *args: iter([('perturbed', initial, None)]))
    forward = fitter.propagate_raw
    rejected = []
    def with_bad_trial(sat, minutes):
        if not rejected and abs(float(sat._mo)-record.elements[3]) < 1e-4:
            rejected.append(1)
            raise Sgp4FitFailure('Synthetic invalid trial', reason_code='sgp4_model_error')
        return forward(sat, minutes)
    monkeypatch.setattr(fitter, 'propagate_raw', with_bad_trial)
    _, info = fitter.fit_state(target, epoch_seconds=epoch, date=absolute_date(epoch),
                              policy=Sgp4FitSettings(bstar=0.))
    assert rejected and info['attempts'][0]['invalid_trials'] >= 1
    assert info['success'] and info['independent_position_residual_m'] <= .001


def test_initial_acceptance_precedes_forecasts(monkeypatch):
    import orbit_propagators.sgp4 as wrapper
    configure_data(DataPaths())
    record, epoch = synthetic_record()
    target = independent_state(record, epoch)*1000.
    target[0] += 100.
    calls = []
    original = wrapper.propagate_raw
    def observe(sat, minutes):
        calls.append(minutes)
        return original(sat, minutes)
    monkeypatch.setattr(wrapper, 'fit_state', lambda *args, **kwargs: (record, {'sgp4_calls': 0}))
    monkeypatch.setattr(wrapper, 'propagate_raw', observe)
    sc = Sgp4Spacecraft(Sgp4FitSettings(bstar=record.bstar), inertial_frame='TEME')
    with pytest.raises(Sgp4FitFailure, match='Initial inertial-frame'):
        sc.propagate(target, epoch_seconds=epoch, duration_seconds=3600.)
    assert calls == [0.]


def test_old_checkpoint_is_preserved_then_current_launch_reuses_new_protocol(tmp_path):
    from orbit_propagators.planning import prepare_dsgp4_output
    output = tmp_path/'dsgp4/fit_lm'; output.mkdir(parents=True)
    payload = b'previous scientific result'
    (output/'part').write_bytes(payload)
    (output/'manifest.json').write_text(json.dumps({'configuration': {'model': 'dsgp4', 'inputs': {}}}))
    assert prepare_dsgp4_output(output) == output
    archives = list((output.parent/'archive').iterdir())
    assert len(archives) == 1 and (archives[0]/'part').read_bytes() == payload
    assert not output.exists()
    output.mkdir()
    (output/'manifest.json').write_text(json.dumps({'configuration': {
        'inputs': {'dsgp4_model': {'protocol': FIT_PROTOCOL}}}}))
    prepare_dsgp4_output(output)
    assert output.exists() and len(list((output.parent/'archive').iterdir())) == 1


def test_targeted_selection_contains_regression_sets_and_one_per_satellite():
    from orbit_propagators.fit_check import select_cases
    from orbit_propagators.data import load_sample
    _, starts, _, _ = load_sample(DataPaths().vcm, '10')
    selected, fixture = select_cases(starts)
    assert selected.previous_failure.sum() == 50
    assert selected.time_regression.sum() == 111
    assert selected.first_per_satellite.sum() == 10
    assert set(fixture['previous_failures']).issubset(set(selected.start_id))
    all_starts, _ = select_cases(starts, all_starts=True)
    assert len(all_starts) == 1186


def test_obsolete_comparison_is_archived_and_never_used_as_current_data(tmp_path):
    from orbit_propagators.analysis import build_reports
    from orbit_propagators.config import load_config
    from orbit_propagators.provenance import fingerprint
    cfg, _, _ = load_config(Path(__file__).resolve().parents[1]/'experiment.json')
    plan = tmp_path/'plans/validation_10'; plan.mkdir(parents=True)
    pd.DataFrame({'pair_id': ['p']}).to_parquet(plan/'pairs.parquet')
    report = tmp_path/'reports/validation_10/comparison'; report.mkdir(parents=True)
    (report/'summary.csv').write_text('obsolete results', encoding='utf-8')
    (report/'analysis_manifest.json').write_text('{}', encoding='utf-8')
    model = tmp_path/'validation_10/dsgp4/fit_lm'; model.mkdir(parents=True)
    configuration = {'model': 'dsgp4', 'inputs': {}}
    (model/'manifest.json').write_text(json.dumps(dict(configuration=configuration,
        fingerprint=fingerprint(configuration))), encoding='utf-8')
    build_reports(cfg, tmp_path, sample='10', studies=('comparison',))
    coverage = pd.read_csv(report/'coverage.csv').set_index('model')
    assert coverage.loc['dSGP4', 'status'] == 'requires_recalculation'
    assert not (report/'summary.csv').exists()
    assert (model/'manifest.json').is_file()  # report generation does not move raw data
    archives = list((report.parent/'archive').iterdir())
    assert (archives[0]/'summary.csv').read_text('utf-8') == 'obsolete results'
    assert json.loads((report/'analysis_manifest.json').read_text('utf-8'))['status'] == 'partial'


def test_live_dsgp4_checkpoint_is_not_moved(tmp_path):
    import os
    from orbit_propagators.planning import prepare_dsgp4_output
    (tmp_path/'manifest.json').write_text(json.dumps({'configuration': {'model': 'dsgp4', 'inputs': {}}}))
    (tmp_path/'running.lock').write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match='still running'):
        prepare_dsgp4_output(tmp_path)
    assert (tmp_path/'manifest.json').exists()
    assert not (tmp_path.parent/'archive').exists()


def test_empty_incompatible_current_checkpoint_is_preserved_for_restart(tmp_path):
    from orbit_propagators.planning import prepare_dsgp4_output
    output = tmp_path/'fit_lm'; output.mkdir()
    configuration = {'sources': {'_lm.py': 'previous-code'},
        'inputs': {'dsgp4_model': {'protocol': FIT_PROTOCOL}}}
    payload = json.dumps({'configuration': configuration})
    (output/'manifest.json').write_text(payload, encoding='utf-8')
    assert prepare_dsgp4_output(output) == output
    assert not output.exists()
    saved = list((tmp_path/'archive').glob('*/manifest.json'))
    assert len(saved) == 1 and saved[0].read_text('utf-8') == payload


def test_committed_current_checkpoint_is_not_archived_for_source_change(tmp_path):
    from orbit_propagators.planning import prepare_dsgp4_output
    output = tmp_path/'fit_lm'; (output/'parts').mkdir(parents=True)
    configuration = {'sources': {'_lm.py': 'previous-code'},
        'inputs': {'dsgp4_model': {'protocol': FIT_PROTOCOL}}}
    (output/'manifest.json').write_text(json.dumps({'configuration': configuration}))
    (output/'parts/saved.json').write_text('{}')
    prepare_dsgp4_output(output)
    assert (output/'parts/saved.json').exists() and not (tmp_path/'archive').exists()


def test_fit_check_cli_forwards_sample_and_all_starts_without_preparing_experiments(monkeypatch):
    import sys
    import orbit_propagators.__main__ as cli
    import orbit_propagators.fit_check as check
    seen = []
    monkeypatch.setattr(sys, 'argv', ['orbit_propagators', 'fit-check', '--sample', '100', '--all-starts'])
    monkeypatch.setattr(cli, 'prepare', lambda *args: pytest.fail('No experiment preparation'))
    monkeypatch.setattr(check, 'run_fit_check', lambda *args, **kwargs: seen.append(kwargs) or {'status': 'passed'})
    cli.main()
    assert seen == [{'sample': '100', 'all_starts': True}]
