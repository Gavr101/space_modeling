"""VCM input contract, sigma provenance and transactional resume checks."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from orekit_vcm.checkpoint import load_checkpoint, save_checkpoint
from orekit_vcm.config import ForceScenario
from orekit_vcm.covariance import covariance_from_uvw_sigmas, sigma_policy
from orekit_vcm.data import data_manifest, load_sample, validate_tables
from orekit_vcm.ekf import predict, update
from orekit_vcm.metrics import position_error_rtn, rtn_rotation
from orekit_vcm.orekit_backend import VcmPhysicalParameters
from experiments.run_orekit_full_baseline import fingerprint_key, _result_row

ROOT = Path('data/vcm/orekit_ekf_v2')
STATE = np.array([7e6, 0., 0., 0., 7500., 0.])

@pytest.fixture(scope='module')
def tables():
    return tuple(pd.read_parquet(ROOT / f'validation_10_{part}.parquet') for part in ('observations', 'pairs', 'segments'))

@pytest.fixture(scope='module')
def loaded():
    return load_sample(ROOT, '10')

@pytest.mark.parametrize('sample,expected', [('10', (10, 4321, 4285)), ('100', (100, 77252, 76843))])
def test_new_exports_and_si_states(sample, expected):
    pairs, metadata, manifest = load_sample(ROOT, sample)
    assert (metadata.norad_id.nunique(), len(metadata), len(pairs)) == expected
    pair = pairs[0]
    row = metadata.loc[pair.initial_observation_id]
    np.testing.assert_array_equal(pair.initial_state_si[:3], [row.position_x_km*1000, row.position_y_km*1000, row.position_z_km*1000])
    np.testing.assert_array_equal(pair.initial_state_si[3:], [row.velocity_x_km_s*1000, row.velocity_y_km_s*1000, row.velocity_z_km_s*1000])
    assert manifest['preflight']['passed']

@pytest.mark.parametrize('problem', ['duplicate_obs', 'duplicate_pair', 'units', 'force', 'weather', 'frame', 'boundary', 'gap', 'bridge', 'sigma'])
def test_rejects_invalid_input_contract(tables, problem):
    obs, plan, segments = (t.copy(deep=True) for t in tables)
    if problem == 'duplicate_obs': obs.loc[1, 'observation_id'] = obs.loc[0, 'observation_id']
    if problem == 'duplicate_pair': plan.loc[1, 'pair_id'] = plan.loc[0, 'pair_id']
    if problem == 'units': obs.loc[0, 'position_x_km'] *= 1000
    if problem == 'force': obs.loc[0, 'ballistic_coefficient_m2_kg'] = -1
    if problem == 'weather': obs.loc[0, 'average_ap'] = np.inf
    if problem == 'frame': obs.loc[0, 'coordinate_system'] = 'GCRF'
    if problem == 'boundary': plan.loc[0, 'segment_id'] = 'another_segment'
    if problem == 'gap': plan.loc[0, 'horizon_s'] = 73*3600
    if problem == 'bridge': obs = obs.loc[~obs.observation_id.eq(plan.loc[0, 'end_observation_id'])]
    if problem == 'sigma': obs.loc[0, 'velocity_sigma_u_source'] = 'real'
    with pytest.raises((ValueError, KeyError)):
        validate_tables(obs, plan, segments)

def test_zero_ap_is_valid(tables):
    obs, plan, segments = (t.copy(deep=True) for t in tables)
    obs['average_ap'] = 0.
    validate_tables(obs, plan, segments)

def test_sigma_modes_and_covariance_units():
    raw = np.array([0, 0.0005, .02])
    effective, modes = sigma_policy(raw, 'position')
    np.testing.assert_array_equal(effective, [11.7, 1., 20.])
    np.testing.assert_array_equal(modes, ['fallback', 'real_floored', 'real'])
    p = covariance_from_uvw_sigmas(STATE, raw, np.zeros(3))
    np.testing.assert_allclose(np.diag(p), [11.7**2, 1., 400., .01, .01, .01])
    np.linalg.cholesky(p)

def test_rtn_and_causal_ekf():
    r = rtn_rotation(STATE)
    np.testing.assert_allclose(r @ r.T, np.eye(3))
    np.testing.assert_array_equal(position_error_rtn(STATE, STATE), np.zeros(3))
    predicted, covariance = predict(STATE, np.eye(6), np.eye(6))
    posterior, p, innovation = update(predicted, covariance, STATE+1, np.eye(6))
    np.testing.assert_allclose(posterior, STATE+.5)
    np.testing.assert_allclose(p, np.eye(6)*.5)
    np.testing.assert_array_equal(innovation, np.ones(6))

def test_prior_error_is_saved_before_update(loaded):
    pairs, metadata, _ = loaded
    pair = pairs[0]
    predicted = pair.reference_state_si + 1
    row, posterior, _ = _result_row(pair, 1, pair.initial_state_si, np.eye(6),
        metadata.loc[pair.initial_observation_id], metadata.loc[pair.reference_observation_id],
        {'predicted': predicted, 'transition': np.eye(6), 'direct': predicted, 'active_forces': [],
         'bstar_input': {'bstar_per_earth_radius': 0.}}, True)
    assert row['position_error_norm_m'] == pytest.approx(np.sqrt(3))
    assert row['velocity_error_norm_m_s'] == pytest.approx(np.sqrt(3))
    for side, observation in (('initial', pair.initial_observation_id), ('reference', pair.reference_observation_id)):
        for flag in ('sigma_complete', 'sigma_unmodified'):
            assert row[f'{side}_{flag}'] == bool(metadata.loc[observation, flag])
    assert np.linalg.norm(posterior-pair.reference_state_si) < np.sqrt(6)

def test_changed_manifest_units_and_artifact_hash(tmp_path):
    data = tmp_path / 'data'; data.mkdir()
    artifact = data / 'x'; artifact.write_text('modified')
    m = {'format': 'orekit-ekf-v2-local-1', 'units': {'position': 'm'}, 'state_frame': 'J2000/EME2000', 'artifacts_sha256': {}}
    path = data / 'validation_10_manifest.json'; path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='units'):
        data_manifest(data, '10')
    from orekit_vcm.data import UNITS
    m.update(units=UNITS, artifacts_sha256={'x': '0'*64, **{f'validation_10_{part}.parquet': '0'*64 for part in ('objects','segments','observations','pairs')}})
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='hash'):
        data_manifest(data, '10')

def checkpoint_state():
    return {'next_index': 1, 'current_key': [1, 's'], 'previous_reference_id': 'b',
            'posterior_state_si': STATE.tolist(), 'posterior_covariance_si': np.eye(6).tolist()}

def test_checkpoint_generation_and_interrupted_commit(tmp_path):
    state = checkpoint_state()
    save_checkpoint(tmp_path, [{'pair_id': 'p'}], [], state, 'config')
    pointer = (tmp_path/'checkpoint.json').read_text()
    incomplete = tmp_path / 'checkpoints' / 'incomplete'; incomplete.mkdir()
    (incomplete/'pairs.parquet').write_text('incomplete')
    rows, skipped, actual = load_checkpoint(tmp_path, 'config')
    assert rows == [{'pair_id': 'p'}] and not skipped and actual['next_index'] == 1
    assert (tmp_path/'checkpoint.json').read_text() == pointer
    save_checkpoint(tmp_path, [{'pair_id': 'p'}, {'pair_id': 'q'}], [], {**state, 'next_index': 2}, 'config')
    assert load_checkpoint(tmp_path, 'config')[2]['next_index'] == 2
    assert len(list((tmp_path/'checkpoints').iterdir())) == 2

@pytest.mark.parametrize('field', ['data', 'code', 'forces', 'sigma', 'models', 'runtime', 'selection', 'bstar', 'bstar_source', 'bstar_policy'])
def test_resume_refuses_changed_provenance(tmp_path, field):
    config = {key: 'v1' for key in ('data', 'code', 'forces', 'sigma', 'models', 'runtime', 'selection', 'bstar', 'bstar_source', 'bstar_policy')}
    save_checkpoint(tmp_path, [{'pair_id': 'p'}], [], checkpoint_state(), fingerprint_key(config))
    changed = copy.deepcopy(config); changed[field] = 'v2'
    with pytest.raises(RuntimeError, match='Incompatible'):
        load_checkpoint(tmp_path, fingerprint_key(changed))

def test_checkpoint_corrupted_table_is_rejected(tmp_path):
    save_checkpoint(tmp_path, [{'pair_id': 'p'}], [], checkpoint_state(), 'config')
    pointer = json.loads((tmp_path/'checkpoint.json').read_text())
    table = tmp_path/'checkpoints'/pointer['generation']/'pairs.parquet'
    table.write_bytes(b'broken')
    with pytest.raises(RuntimeError, match='table hash'):
        load_checkpoint(tmp_path, 'config')

def test_zero_force_coefficient_is_not_imputed():
    with pytest.raises(ValueError):
        VcmPhysicalParameters(0., .01, 120, 120, 0).spacecraft_parameters()
