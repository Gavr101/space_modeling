"""Local chain failure, model populations and resume without hidden EKF resets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import experiments.run_orekit_full_baseline as runner
from orekit_vcm.config import ForceScenario
from orekit_vcm.data import load_sample
from orekit_vcm.worker import WorkerFailure


@pytest.fixture(scope='module')
def inputs():
    pairs, metadata, manifest = load_sample(Path('data/vcm/orekit_ekf_v2'), '10')
    first = pairs[0]
    next_segment = next(p for p in pairs if p.norad_id == first.norad_id and p.segment_id != first.segment_id)
    next_object = next(p for p in pairs if p.norad_id != first.norad_id)
    return pairs[:3] + [next_segment, next_object], metadata, manifest


def read_state(output: Path) -> dict:
    pointer = json.loads((output/'checkpoint.json').read_text())
    return json.loads((output/'checkpoints'/pointer['generation']/'state.json').read_text())


def install_worker(monkeypatch, inputs, failure='prior'):
    selected, metadata, manifest = inputs
    monkeypatch.setattr(runner, 'load_sample', lambda *_: (selected, metadata, manifest))
    # Runtime resources are exercised by the native integration suite.
    monkeypatch.setattr(runner, 'runtime_fingerprint', lambda *args: {'test': 'chain', 'policy': runner.CHAIN_POLICY})
    calls = []
    references = {p.pair_id: p.reference_state_si for p in selected}
    class Worker:
        def __init__(self, *args): pass
        def close(self, **kwargs): pass
        def forecast(self, request):
            calls.append((request['pair_id'], request['ekf_enabled'], request['reset']))
            if request['pair_id'] == selected[1].pair_id and failure == 'system':
                raise WorkerFailure('Injected unknown/system failure')
            direct = references[request['pair_id']] + .1
            result = {'direct': direct, 'active_forces': []}
            if request['ekf_enabled']:
                if request['pair_id'] == selected[1].pair_id and failure == 'prior':
                    result['ekf_failure'] = {'reason_code': 'ekf_inside_ellipsoid', 'reason': 'Test local prior failure', 'stage': 'ekf_prior_propagation'}
                else:
                    result.update(predicted=direct.copy(), transition=np.eye(6))
            return result
    monkeypatch.setattr(runner, 'ForecastWorker', Worker)
    return calls


@pytest.mark.parametrize('failure', ['prior', 'covariance'])
def test_chain_continues_direct_and_resets_only_at_boundary(tmp_path, monkeypatch, inputs, failure):
    calls = install_worker(monkeypatch, inputs, failure)
    if failure == 'covariance':
        original = runner.update_root
        count = 0
        def failing_update(*args):
            nonlocal count
            count += 1
            if count == 2:
                raise np.linalg.LinAlgError('Injected singular factor')
            return original(*args)
        monkeypatch.setattr(runner, 'update_root', failing_update)
    output = runner.run_experiment('10', ForceScenario(), results_root=tmp_path)
    frame = pd.read_parquet(output/'pairs.parquet')
    assert frame.ekf_status.tolist() == ['ok', 'chain_failed', 'not_run_chain_broken', 'ok', 'ok']
    assert [c[1:] for c in calls] == [(True, True), (True, False), (False, False), (True, True), (True, True)]
    assert not any(c.startswith(('sgp4_', 'bstar_')) for c in frame)
    assert np.isfinite(frame.direct_position_error_norm_m).all()
    assert frame.loc[2, 'position_error_norm_m'] != frame.loc[2, 'position_error_norm_m']
    assert frame.loc[2, 'posterior_state_0_si'] != frame.loc[2, 'posterior_state_0_si']
    if failure == 'covariance':
        assert np.isfinite(frame.loc[1, 'position_error_norm_m'])  # valid prior retained before failed update
    assert frame.loc[1:2, 'ekf_chain_failure_pair_id'].eq(frame.loc[1, 'pair_id']).all()
    assert pd.read_csv(output/'skipped_pairs.csv').empty
    assert len(pd.read_csv(output/'ekf_unavailable_pairs.csv')) == 2
    info = json.loads((output/'run.json').read_text())
    assert (info['ekf_broken_chains'], info['ekf_successful_updates'], info['ekf_not_run_pairs']) == (1, 3, 1)
    summary = pd.read_csv(output/'overall_summary.csv')
    assert summary.loc[summary.model.eq('orekit_direct'), 'pairs'].iloc[0] == 5
    assert summary.loc[summary.model.eq('orekit_ekf'), 'pairs'].iloc[0] == (4 if failure == 'covariance' else 3)
    chain = json.loads((output/'ekf_chain_failures.json').read_text())['chains'][0]
    assert chain['completed_pairs_before_failure'] == 1 and chain['initial_covariance_root_si']
    assert not (output/'failure.json').exists()


def test_broken_chain_checkpoint_resume_and_policy_guard(tmp_path, monkeypatch, inputs):
    calls = install_worker(monkeypatch, inputs)
    continuous = runner.run_experiment('10', ForceScenario(), results_root=tmp_path/'continuous')
    output = runner.run_experiment('10', ForceScenario(), results_root=tmp_path/'resume', stop_after_pairs=2)
    state = read_state(output)
    assert state['next_index'] == 2 and state['posterior_state_si'] is None and len(state['broken_chains']) == 1
    calls.clear()
    runner.run_experiment('10', ForceScenario(), results_root=tmp_path/'resume')
    assert calls[0][1:] == (False, False)
    pd.testing.assert_frame_equal(pd.read_parquet(continuous/'pairs.parquet'), pd.read_parquet(output/'pairs.parquet'))
    pointer = (output/'checkpoint.json').read_bytes()
    monkeypatch.setattr(runner, 'CHAIN_POLICY', {**runner.CHAIN_POLICY, 'version': 999})
    with pytest.raises(RuntimeError, match='Incompatible checkpoint'):
        runner.run_experiment('10', ForceScenario(), results_root=tmp_path/'resume')
    assert (output/'checkpoint.json').read_bytes() == pointer


def test_unknown_worker_error_remains_fatal(tmp_path, monkeypatch, inputs):
    install_worker(monkeypatch, inputs, 'system')
    with pytest.raises(WorkerFailure):
        runner.run_experiment('10', ForceScenario(), results_root=tmp_path)
    output = tmp_path/'validation_10/full_70x70'
    state = read_state(output)
    assert state['next_index'] == 1 and not state['broken_chains']
    assert json.loads((output/'run.json').read_text())['status'] == 'failed'


def test_unknown_parent_error_is_not_chain_failure(tmp_path, monkeypatch, inputs):
    install_worker(monkeypatch, inputs, 'none')
    def unexpected(*args): raise RuntimeError('Unexpected implementation error')
    monkeypatch.setattr(runner, 'update_root', unexpected)
    with pytest.raises(RuntimeError, match='Unexpected implementation'):
        runner.run_experiment('10', ForceScenario(), results_root=tmp_path)
    state = read_state(tmp_path/'validation_10/full_70x70')
    assert state['next_index'] == 0 and not state['broken_chains']



def test_no_valid_ekf_prior_still_saves_direct_outputs(tmp_path, monkeypatch, inputs):
    calls = install_worker(monkeypatch, inputs)
    original_worker = runner.ForecastWorker
    class FailFirst(original_worker):
        def forecast(self, request):
            result = super().forecast(request)
            result.pop('predicted', None); result.pop('transition', None)
            result['ekf_failure'] = {'reason_code': 'ekf_inside_ellipsoid', 'reason': 'Test', 'stage': 'ekf_prior_propagation'}
            return result
    monkeypatch.setattr(runner, 'ForecastWorker', FailFirst)
    output = runner.run_experiment('10', ForceScenario(), max_pairs=3, results_root=tmp_path)
    frame = pd.read_parquet(output/'pairs.parquet')
    assert frame.ekf_status.tolist() == ['chain_failed', 'not_run_chain_broken', 'not_run_chain_broken']
    assert json.loads((output/'run.json').read_text())['status'] == 'complete'
    assert set(pd.read_csv(output/'overall_summary.csv').model) == {'orekit_direct'}
    assert (output/'rtn_errors.png').stat().st_size > 1000
