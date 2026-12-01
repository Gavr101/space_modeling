"""Independent model lifetimes and strict read-only matched comparisons."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from orekit_vcm.checkpoint import atomic_json, save_checkpoint
from orekit_vcm.comparison import compare_runs
from orekit_vcm.data import load_sample, file_sha256
from orekit_vcm.provenance import fingerprint_key
from orekit_vcm.config import ForceScenario
from experiments.run_dsgp4_vcm import _result_row as sgp4_row
from experiments.run_orekit_full_baseline import _result_row as orekit_row

@pytest.fixture(scope='module')
def inputs():
    return load_sample(Path('data/vcm/orekit_ekf_v2'), '10')

def saved_run(path, engine, inputs, *, status='complete', changed=None, legacy=False):
    pairs, metadata, manifest = inputs
    selected = pairs[:2]
    rows = []
    for index, pair in enumerate(selected):
        initial, reference = metadata.loc[pair.initial_observation_id], metadata.loc[pair.reference_observation_id]
        if engine == 'orekit_ekf':
            row, _, _ = orekit_row(pair, index+1, pair.initial_state_si, np.eye(6), initial, reference,
                {'predicted': pair.reference_state_si+.1, 'transition': np.eye(6),
                 'direct': pair.reference_state_si+.2, 'active_forces': []}, True)
            if legacy:
                row.update(sgp4_state_0_si=-999., sgp4_status='fit_failed')
        else:
            result = {'sgp4_fit_method': 'lm', 'bstar_input': {'bstar_per_earth_radius': .0001},
                'sgp4': (pair.reference_state_si+.3, np.eye(6), 0., 0.), 'sgp4_covariance_root': np.eye(6)}
            row = sgp4_row(pair, index+1, initial, reference, result)
        rows.append(row)
    identity = {'engine': engine, 'sample': '10', 'input_manifest': manifest, 'sigma_policy': 'same',
        'selected_pair_ids': [p.pair_id for p in selected], 'code_sha256': {'model': engine},
        'model_data': {'orekit_files_sha256': {}, 'jars_sha256': {}, 'java_release_sha256': 'jdk'}}
    if legacy:
        identity.pop('engine'); identity['ekf_numerical_policy'] = {}
    if changed:
        changed(rows, identity)
    key = fingerprint_key(identity)
    path.mkdir(parents=True)
    committed = rows if status == 'complete' else rows[:1]
    save_checkpoint(path, committed, [], {'next_index': len(committed)}, key)
    info = {'fingerprint': identity, 'config_key': key, 'status': status,
            'state_frame': 'EME2000 (VCM J2000)'}
    if not legacy:
        info['engine'] = engine
    atomic_json(path/'run.json', info)
    return path

def test_orekit_import_and_fingerprint_exclude_sgp4():
    result = subprocess.run([sys.executable, '-c',
        "import sys; import experiments.run_orekit_full_baseline; "
        "assert 'torch' not in sys.modules and 'dsgp4' not in sys.modules; "
        "assert 'orekit_vcm.bstar' not in sys.modules and 'orekit_vcm.dsgp4_backend' not in sys.modules"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    from orekit_vcm.provenance import code_hashes, environment
    keys = code_hashes('orekit')
    assert not any('dsgp4' in name or 'sgp4_' in name or 'bstar' in name for name in keys)
    assert not {'torch', 'dsgp4'} & environment('orekit')['packages'].keys()
    assert 'orekit_vcm/dsgp4_backend.py' in {Path(n).as_posix() for n in code_hashes('dsgp4')}

def test_legacy_orekit_reuse_and_matched_only(tmp_path, inputs):
    orekit = saved_run(tmp_path/'orekit', 'orekit_ekf', inputs, legacy=True)
    def refusal(rows, identity):
        rows[0]['sgp4_status'] = 'fit_failed'
        rows[0]['sgp4_reason_code'] = 'test_refusal'
    sgp4 = saved_run(tmp_path/'sgp4', 'dsgp4', inputs, changed=refusal)
    before = file_sha256(orekit/'checkpoint.json')
    target = compare_runs(orekit, sgp4, tmp_path/'comparison')
    frame = pd.read_parquet(target/'pairs.parquet')
    assert frame.pair_id.tolist() == [inputs[0][1].pair_id]
    assert frame.sgp4_state_0_si.iloc[0] != -999.
    assert pd.read_csv(target/'matched_model_summary.csv').pairs.eq(1).all()
    assert pd.read_csv(target/'dsgp4_exclusions.csv').pair_id.tolist() == [inputs[0][0].pair_id]
    assert file_sha256(orekit/'checkpoint.json') == before
    info = json.loads((target/'comparison.json').read_text())
    assert info['orekit']['fingerprint']['code_sha256'] != info['dsgp4']['fingerprint']['code_sha256']
    assert not info['partial']

@pytest.mark.parametrize('problem', ['raw_state', 'reference', 'id', 'units', 'sigma', 'frames', 'duplicate', 'corrupt'])
def test_comparison_refuses_mismatched_inputs(tmp_path, inputs, problem):
    orekit = saved_run(tmp_path/'orekit', 'orekit_ekf', inputs)
    def change(rows, identity):
        if problem == 'raw_state': rows[0]['raw_initial_state_0_si'] += 1
        if problem == 'reference': rows[0]['reference_state_0_si'] += 1
        if problem == 'id': rows[0]['initial_observation_id'] = 'wrong'
        if problem == 'units': identity['input_manifest'] = {'units': 'wrong'}
        if problem == 'sigma': identity['sigma_policy'] = 'other'
        if problem == 'frames': identity['model_data']['java_release_sha256'] = 'other'
        if problem == 'duplicate': rows[1]['pair_id'] = rows[0]['pair_id']
    sgp4 = saved_run(tmp_path/'sgp4', 'dsgp4', inputs, changed=change)
    if problem == 'corrupt':
        pointer = json.loads((sgp4/'checkpoint.json').read_text())
        (sgp4/'checkpoints'/pointer['generation']/'pairs.parquet').write_bytes(b'broken')
    with pytest.raises(RuntimeError):
        compare_runs(orekit, sgp4, tmp_path/'comparison')

def test_partial_and_empty_comparison_are_explicit(tmp_path, inputs):
    orekit = saved_run(tmp_path/'orekit', 'orekit_ekf', inputs, status='failed', legacy=True)
    def refusal(rows, identity):
        rows[0]['sgp4_status'] = 'fit_failed'
    sgp4 = saved_run(tmp_path/'sgp4', 'dsgp4', inputs, changed=refusal)
    with pytest.raises(RuntimeError, match='incomplete'):
        compare_runs(orekit, sgp4, tmp_path/'comparison')
    target = compare_runs(orekit, sgp4, tmp_path/'comparison', allow_partial=True)
    assert json.loads((target/'comparison.json').read_text())['partial']
    assert pd.read_parquet(target/'pairs.parquet').empty
    assert pd.read_csv(target/'matched_model_summary.csv').empty
    assert (target/'model_comparison.png').stat().st_size > 1000

def test_comparison_does_not_overwrite_source_or_mix_generations(tmp_path, inputs):
    orekit = saved_run(tmp_path/'orekit', 'orekit_ekf', inputs)
    sgp4 = saved_run(tmp_path/'sgp4', 'dsgp4', inputs)
    with pytest.raises(ValueError, match='overwrite'):
        compare_runs(orekit, sgp4, orekit/'comparison')
    target = compare_runs(orekit, sgp4, tmp_path/'comparison')
    previous = (target/'comparison.json').read_bytes()
    pointer = json.loads((sgp4/'checkpoint.json').read_text())
    rows = pd.read_parquet(sgp4/'checkpoints'/pointer['generation']/'pairs.parquet').to_dict('records')
    rows[0]['sgp4_state_0_si'] += 1
    key = json.loads((sgp4/'run.json').read_text())['config_key']
    save_checkpoint(sgp4, rows, [], {'next_index': 2}, key)
    with pytest.raises(RuntimeError, match='changed'):
        compare_runs(orekit, sgp4, target)
    assert (target/'comparison.json').read_bytes() == previous

def test_sgp4_dense_export_uses_its_root(inputs):
    pair = inputs[0][0]
    meta = inputs[1]
    root = np.eye(6); root[0, 0] = root[1, 0] = 1e8
    covariance = root@root.T
    with pytest.raises(np.linalg.LinAlgError): np.linalg.cholesky(covariance)
    row = sgp4_row(pair, 1, meta.loc[pair.initial_observation_id], meta.loc[pair.reference_observation_id],
        {'sgp4_fit_method': 'lm', 'bstar_input': {'bstar_per_earth_radius': .001},
         'sgp4': (pair.reference_state_si, covariance, 0., 0.), 'sgp4_covariance_root': root})
    assert row['sgp4_status'] == 'ok'
    assert np.isfinite([row[f'sgp4_sigma_{a}_m'] for a in 'rtn']).all()
