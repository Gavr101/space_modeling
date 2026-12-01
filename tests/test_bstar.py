"""Historical B* contract: UTC, units, precedence, conflicts and provenance."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import pytest
from orekit_vcm.bstar import BSTAR_POLICY, load_bstar, select_bstar
from orekit_vcm.data import data_manifest, file_sha256

ROOT = Path('data/vcm/orekit_ekf_v2')

def observations(hours: list[float]) -> pd.DataFrame:
    return pd.DataFrame({'observation_id': [f'v{i}' for i in range(len(hours))],
        'norad_id': 20, 'epoch_utc': pd.Timestamp('2022-09-01', tz='UTC') + pd.to_timedelta(hours, unit='h')})

def history(hours: list[float], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({'norad_id': 20,
        'epoch': (pd.Timestamp('2022-09-01', tz='UTC') + pd.to_timedelta(hours, unit='h')).as_unit('us'),
        'bstar': values, 'record_id': [f'r{i}' for i in range(len(hours))],
        'source_file': 'tle_2022.parquet', 'source_file_sha256': 'a'*64})

def test_prior_epoch_conflict_equal_values_future_and_age():
    raw = history([0, 1, 1, 2, 2, 4], [-.0001, 0., 0., .1, .2, .3])
    selected, bad = select_bstar(observations([.5, 1, 3, 122, 124.0001]), raw)
    assert selected.bstar_status.tolist() == ['available']*4 + ['input_unavailable']
    assert selected.bstar_per_earth_radius.tolist() == [-.0001, 0., 0., .3, .3]
    assert selected.loc[2, 'bstar_record_id'] == 'r1'
    assert selected.loc[2, 'bstar_selection_reason'] == 'earlier_tle_after_epoch_rejection'
    assert selected.loc[4, 'bstar_reason_code'] == 'bstar_stale_tle'
    assert bad.reason_code.tolist() == ['bstar_conflicting_epoch']
    assert selected.bstar_units.eq('earth_radii^-1').all()
    assert selected.bstar_publication_check.eq('unavailable_in_mirror').all()
    reordered, _ = select_bstar(observations([.5, 1, 3, 122, 124.0001]), raw.iloc[::-1])
    pd.testing.assert_frame_equal(selected, reordered)

def test_exact_age_limit_and_no_future_input():
    selected, _ = select_bstar(observations([-1, 120, 120.0001]), history([0, 121], [0., .1]))
    assert selected.bstar_status.tolist() == ['input_unavailable', 'available', 'input_unavailable']
    assert selected.bstar_reason_code.tolist() == ['bstar_no_prior_eligible_tle', '', 'bstar_stale_tle']

def test_nonfinite_epoch_rejected_as_whole():
    selected, bad = select_bstar(observations([2]), history([0, 1, 1], [-.1, .1, np.nan]))
    assert selected.bstar_per_earth_radius.tolist() == [-.1]
    assert bad.reason_code.tolist() == ['bstar_nonfinite']

@pytest.mark.parametrize('problem', ['vcm_timezone', 'tle_timezone', 'duplicate_vcm', 'duplicate_record'])
def test_invalid_identifiers_and_utc(problem):
    obs, raw = observations([1, 2]), history([0, 1], [.1, .2])
    if problem == 'vcm_timezone': obs['epoch_utc'] = obs.epoch_utc.dt.tz_localize(None)
    if problem == 'tle_timezone': raw['epoch'] = raw.epoch.dt.tz_convert('Europe/Moscow')
    if problem == 'duplicate_vcm': obs.loc[1, 'observation_id'] = obs.loc[0, 'observation_id']
    if problem == 'duplicate_record': raw.loc[1, 'record_id'] = raw.loc[0, 'record_id']
    with pytest.raises(ValueError): select_bstar(obs, raw)

@pytest.mark.parametrize('sample,count,zeros', [('10', 4285, 0), ('100', 76843, 2939)])
def test_full_pair_coverage_and_causal_epoch(sample, count, zeros):
    obs = pd.read_parquet(ROOT/f'validation_{sample}_observations.parquet')
    mapping, manifest = load_bstar(ROOT/'bstar_history', sample, obs, data_manifest(ROOT, sample))
    plan = pd.read_parquet(ROOT/f'validation_{sample}_pairs.parquet')
    starts = mapping.loc[plan.start_observation_id]
    assert len(starts) == count and starts.bstar_status.eq('available').all()
    assert starts.bstar_age_seconds.between(0, 120*3600).all()
    assert (starts.bstar_epoch_utc <= starts.epoch_utc).all()
    assert starts.bstar_per_earth_radius.eq(0).sum() == zeros
    assert starts.bstar_per_earth_radius.lt(0).any()
    assert manifest['policy'] == BSTAR_POLICY

@pytest.mark.parametrize('problem', ['hash', 'units', 'source', 'mapping', 'policy'])
def test_corrupted_history_or_provenance_rejected(tmp_path, problem):
    source = ROOT/'bstar_history'
    target = tmp_path/'bstar'; shutil.copytree(source, target)
    manifest_path = target/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if problem == 'hash': (target/'history.parquet').write_bytes(b'corrupted')
    if problem == 'units': manifest['policy']['units'] = 'm^-1'
    if problem == 'policy': manifest['policy']['maximum_age_hours'] = 121
    if problem == 'source': manifest['upstream_files']['tle_2022.parquet']['sha256'] = '0'*64
    if problem == 'mapping':
        path = target/'validation_10_bstar.parquet'
        data = pd.read_parquet(path); data.loc[0, 'bstar_per_earth_radius'] += .1
        data.to_parquet(path, index=False)
        manifest['artifacts_sha256'][path.name] = file_sha256(path)
    manifest_path.write_text(json.dumps(manifest))
    obs = pd.read_parquet(ROOT/'validation_10_observations.parquet')
    with pytest.raises(ValueError): load_bstar(target, '10', obs, data_manifest(ROOT, '10'))
