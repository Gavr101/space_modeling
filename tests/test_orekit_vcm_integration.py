"""Actual Java models, STM, transforms and isolated-process resume tests."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from orekit_vcm.config import ForceScenario
from orekit_vcm.orekit_backend import StrictOrekitBackend, VcmPhysicalParameters
from orekit_vcm.worker import WorkerFailure
from experiments.run_orekit_full_baseline import run_experiment

STATE = np.array([7e6, 0., 0., 0., 7500., 100.])

def test_full_models_and_independent_stm():
    backend = StrictOrekitBackend(ForceScenario(), VcmPhysicalParameters(.01, .01, 120, 120, 0))
    epoch = 1700000000.
    predicted, transition = backend.propagate_with_transition(STATE, epoch, 60.)
    assert predicted.shape == (6,) and transition.shape == (6, 6)
    assert np.isfinite(transition).all()
    assert set(backend.last_active_forces) >= {'HolmesFeatherstoneAttractionModel', 'DragForce',
        'ThirdBodyAttraction', 'SolarRadiationPressure', 'KnockeRediffusedForceModel',
        'SolidTides', 'OceanTides', 'Relativity'}
    # Central differences only validate the integrated STM, never replace it.
    finite_difference = np.zeros((6, 6))
    for i in range(6):
        delta = np.zeros(6); delta[i] = 1. if i < 3 else .001
        finite_difference[:, i] = (backend.propagate_state(STATE+delta, epoch, 60.) -
                                   backend.propagate_state(STATE-delta, epoch, 60.)) / (2*delta[i])
    np.testing.assert_allclose(transition, finite_difference, rtol=2e-4, atol=2e-4)
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.time import AbsoluteDate
    provider = GravityFieldFactory.getNormalizedProvider(70, 70)
    assert (provider.getMaxDegree(), provider.getMaxOrder()) == (70, 70)
    assert abs(provider.onDate(AbsoluteDate.J2000_EPOCH).getNormalizedCnm(2, 0) + .000484165143790815) < 1e-15

def test_frame_roundtrip_and_dsgp4_covariance(monkeypatch):
    from orekit_vcm.dsgp4_backend import _frame_transform, fit_and_propagate
    epoch = 1700000000.
    teme = _frame_transform(STATE, epoch, 'EME2000', 'TEME')
    actual = _frame_transform(teme, epoch, 'TEME', 'EME2000')
    np.testing.assert_allclose(actual, STATE, rtol=0, atol=1e-8)
    # Use a non-singular actual VCM, rather than a synthetic state exactly at
    # apsis, where dSGP4's arccos initializer has a documented numerical failure.
    from orekit_vcm.data import load_sample
    from orekit_vcm.bstar import load_bstar
    root = Path('data/vcm/orekit_ekf_v2')
    pairs, metadata, manifest = load_sample(root, '10')
    pair = pairs[0]
    values, _ = load_bstar(root/'bstar_history', '10', metadata.reset_index(), manifest)
    bstar = float(values.loc[pair.initial_observation_id, 'bstar_per_earth_radius'])
    assert bstar != 0
    import importlib
    newton = importlib.import_module('dsgp4.newton_method')
    propagate = newton._propagate
    seen = []
    def audited_propagate(elements, tle, minutes, **kwargs):
        seen.append(float(tle._bstar.detach()))
        return propagate(elements, tle, minutes, **kwargs)
    monkeypatch.setattr(newton, '_propagate', audited_propagate)
    predicted, covariance, fit_r, fit_v = fit_and_propagate(pair.initial_state_si, np.eye(6), pair.epoch_utc.timestamp(), pair.horizon_seconds, pair.norad_id, bstar=bstar)
    assert fit_r < .01 and fit_v < 1e-4
    assert np.isfinite(predicted).all()
    np.linalg.cholesky(covariance)
    assert len(seen) > 4 and all(value == bstar for value in seen)
    zero_state = fit_and_propagate(pair.initial_state_si, np.eye(6), pair.epoch_utc.timestamp(), pair.horizon_seconds, pair.norad_id, bstar=0.)[0]
    assert np.linalg.norm(predicted[:3] - zero_state[:3]) > .001
    negative = fit_and_propagate(pair.initial_state_si, np.eye(6), pair.epoch_utc.timestamp(), 60., pair.norad_id, bstar=-abs(bstar))
    assert np.isfinite(negative[0]).all()
    np.linalg.cholesky(negative[1])

def read_result(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path/'pairs.parquet').drop(columns=['active_force_models'], errors='ignore')

def test_actual_resume_matches_uninterrupted(tmp_path):
    scenario = ForceScenario()
    continuous = run_experiment('10', scenario, max_pairs=3, results_root=tmp_path/'continuous', include_sgp4=False)
    resumed = run_experiment('10', scenario, max_pairs=3, results_root=tmp_path/'resume',
                             include_sgp4=False, stop_after_pairs=1)
    assert json.loads((resumed/'run.json').read_text())['status'] == 'paused'
    pointer = json.loads((resumed/'checkpoint.json').read_text())
    state = json.loads((resumed/'checkpoints'/pointer['generation']/'state.json').read_text())
    from orekit_vcm.sqrt_ekf import check_root
    check_root(np.array(state['posterior_covariance_root_si']))
    resumed = run_experiment('10', scenario, max_pairs=3, results_root=tmp_path/'resume', include_sgp4=False)
    a, b = read_result(continuous), read_result(resumed)
    pd.testing.assert_frame_equal(a.select_dtypes(exclude='number'), b.select_dtypes(exclude='number'))
    for name in ('raw_initial', 'initial', 'predicted', 'direct', 'reference', 'posterior', 'innovation'):
        for i in range(6):
            np.testing.assert_allclose(a[f'{name}_state_{i}_si'], b[f'{name}_state_{i}_si'], rtol=0, atol=.001 if i < 3 else 1e-6)
    for prefix in ('predicted_covariance', 'innovation_covariance'):
        columns = [f'{prefix}_{i}_{j}_si' for i in range(6) for j in range(6)]
        x, y = a[columns].to_numpy(), b[columns].to_numpy()
        assert np.max(np.linalg.norm(x-y, axis=1) / np.linalg.norm(x, axis=1)) < 1e-3
    np.testing.assert_allclose(a.innovation_nis, b.innovation_nis, rtol=1e-3, atol=1e-6)


def test_lm_problem_vcm_transition_and_resume(tmp_path):
    """LM must solve the original failing VCM and differentiate its complete map."""
    from orekit_vcm.data import load_sample
    from orekit_vcm.bstar import load_bstar
    from orekit_vcm.dsgp4_backend import fit_and_propagate
    from orekit_vcm.sgp4_errors import Sgp4FitFailure
    import experiments.run_orekit_full_baseline as runner
    root = Path('data/vcm/orekit_ekf_v2')
    pairs, metadata, manifest = load_sample(root, '10')
    index = next(i for i, p in enumerate(pairs) if p.pair_id == 'ec59eabbd78b2dff3f7c4d07')
    pair = pairs[index]
    mapping, _ = load_bstar(root/'bstar_history', '10', metadata.reset_index(), manifest)
    bstar = float(mapping.loc[pair.initial_observation_id, 'bstar_per_earth_radius'])
    covariance = runner._covariance(metadata.loc[pair.initial_observation_id], pair.initial_state_si)
    args = (pair.initial_state_si, covariance, pair.epoch_utc.timestamp(), pair.horizon_seconds, pair.norad_id)
    with pytest.raises(Sgp4FitFailure, match='Newton fit left'):
        fit_and_propagate(*args, bstar=bstar, fit_method='newton')
    diagnostics = {}
    predicted, p, fit_r, fit_v = fit_and_propagate(*args, bstar=bstar, fit_method='lm', diagnostics=diagnostics)
    assert diagnostics['success'] and diagnostics['method'] == 'lm'
    assert fit_r < 1e-5 and fit_v < 1e-8
    assert 0 < diagnostics['fitted_elements'][0] < 1
    assert np.isfinite(predicted).all()
    np.linalg.cholesky(p)
    transition = np.array(diagnostics['state_transition_eme2000_si'])
    independent = np.empty((6, 6))
    for i in range(6):
        delta = np.zeros(6); delta[i] = 1. if i < 3 else .001
        forecasts = [fit_and_propagate(pair.initial_state_si+sign*delta, *args[1:],
                                      bstar=bstar, fit_method='lm')[0] for sign in (1, -1)]
        independent[:, i] = (forecasts[0]-forecasts[1])/(2*delta[i])
    # Compare dimensionless columns after scaling state output/input to orbital
    # length and speed. This avoids comparing mixed-unit STM entries directly.
    scales = np.repeat([np.linalg.norm(pair.initial_state_si[:3]), np.linalg.norm(pair.initial_state_si[3:])], 3)
    actual = transition * scales[None, :] / scales[:, None]
    numerical = independent * scales[None, :] / scales[:, None]
    assert np.linalg.norm(actual-numerical)/np.linalg.norm(numerical) < 1e-5
    np.testing.assert_allclose(p, transition@covariance@transition.T, rtol=1e-10, atol=1e-7)
    (tmp_path/'lm_transition_check.json').write_text(json.dumps({
        'dimensionless_relative_error': float(np.linalg.norm(actual-numerical)/np.linalg.norm(numerical)),
        'fit_position_m': fit_r, 'fit_velocity_m_s': fit_v, 'diagnostics': diagnostics}), encoding='utf-8')
def test_missing_bstar_keeps_orekit_and_is_not_skipped(tmp_path, monkeypatch):
    import experiments.run_dsgp4_vcm as runner
    original = runner.load_bstar
    def unavailable(*args, **kwargs):
        mapping, manifest = original(*args, **kwargs)
        mapping['bstar_status'] = 'input_unavailable'
        mapping['bstar_reason_code'] = 'bstar_no_prior_eligible_tle'
        mapping['bstar_per_earth_radius'] = np.nan
        return mapping, {**manifest, 'test_fixture': 'no_prior_eligible_tle'}
    monkeypatch.setattr(runner, 'load_bstar', unavailable)
    output = runner.run_experiment('10', max_pairs=1, results_root=tmp_path)
    frame = read_result(output)
    assert frame.sgp4_status.tolist() == ['input_unavailable']
    assert frame.bstar_used_per_earth_radius.isna().all()
    assert not any(c.startswith('direct_') for c in frame)
    assert pd.read_csv(output/'skipped_pairs.csv').empty
    excluded = pd.read_csv(output/'dsgp4_exclusions.csv')
    assert excluded.sgp4_reason_code.tolist() == ['bstar_no_prior_eligible_tle']
    assert json.loads((output/'run.json').read_text())['status'] == 'complete'

def test_actual_resume_rejects_bstar_changes(tmp_path):
    from experiments.run_dsgp4_vcm import run_experiment
    import shutil
    from orekit_vcm.bstar import record_identity, select_bstar
    from orekit_vcm.data import file_sha256
    source = Path('data/vcm/orekit_ekf_v2/bstar_history')
    local = tmp_path/'bstar'; shutil.copytree(source, local)
    output = run_experiment('10', max_pairs=1, results_root=tmp_path/'run', bstar_root=local)
    pointer = (output/'checkpoint.json').read_bytes()
    for problem in ('value', 'source', 'policy'):
        shutil.copytree(source, local, dirs_exist_ok=True)
        manifest_path = local/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if problem == 'policy': manifest['policy']['maximum_age_hours'] = 121
        if problem == 'source': manifest['upstream_manifest_sha256'] = 'f'*64
        if problem == 'value':
            path = local/'history.parquet'
            history = pd.read_parquet(path)
            history.loc[0, 'bstar'] += .000001
            raw = history.loc[0, manifest['history_raw_columns']].to_dict()
            history.loc[0, 'record_id'] = record_identity(raw, history.loc[0, 'source_file_sha256'])
            history.to_parquet(path, index=False)
            for sample in ('10', '100'):
                obs = pd.read_parquet(Path('data/vcm/orekit_ekf_v2')/f'validation_{sample}_observations.parquet')
                mapping, rejected = select_bstar(obs, history)
                mapping.to_parquet(local/f'validation_{sample}_bstar.parquet', index=False)
            rejected.to_csv(local/'rejected_epochs.csv', index=False)
            manifest['artifacts_sha256'] = {name: file_sha256(local/name) for name in manifest['artifacts_sha256']}
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises((RuntimeError, ValueError), match='Incompatible|policy'):
            run_experiment('10', max_pairs=1, results_root=tmp_path/'run', bstar_root=local)
        assert (output/'checkpoint.json').read_bytes() == pointer

@pytest.mark.parametrize('mode', ['error', 'crash'])
def test_worker_fault_stops_and_preserves_next_pair(tmp_path, mode):
    root = tmp_path/mode
    with pytest.raises(WorkerFailure):
        run_experiment('10', ForceScenario(), max_pairs=3, results_root=root, include_sgp4=False,
                       checkpoint_every=20, _inject_worker_failure_at=1, _inject_mode=mode)
    output = root/'validation_10/full_70x70/debug_from_1_count_3'
    pointer = json.loads((output/'checkpoint.json').read_text())
    generation = output/'checkpoints'/pointer['generation']
    state = json.loads((generation/'state.json').read_text())
    assert state['next_index'] == 1
    assert len(pd.read_parquet(generation/'pairs.parquet')) == 1
    assert pd.read_parquet(generation/'skipped.parquet').empty
    failure = json.loads((output/'failure.json').read_text())
    assert failure['phase'] == 'worker_forecast'
    assert failure['pair_context']['pair_id']
    assert json.loads((output/'run.json').read_text())['status'] == 'failed'
    recovered = run_experiment('10', ForceScenario(), max_pairs=3, results_root=root, include_sgp4=False)
    assert len(read_result(recovered)) == 3
    assert pd.read_csv(recovered/'skipped_pairs.csv').empty

@pytest.mark.parametrize('stage', ['shutdown', 'finalization'])
def test_late_failure_does_not_mark_run_complete(tmp_path, monkeypatch, stage):
    import experiments.run_orekit_full_baseline as runner
    if stage == 'shutdown':
        from orekit_vcm.worker import ForecastWorker
        class InterruptedShutdown(ForecastWorker):
            def close(self, *, check_exit=True):
                if check_exit and not self._closed:
                    self.process.terminate()
                    self.process.join(5)
                super().close(check_exit=check_exit)
        monkeypatch.setattr(runner, 'ForecastWorker', InterruptedShutdown)
    else:
        def failed_save(*args, **kwargs):
            raise OSError('Injected finalization write failure')
        monkeypatch.setattr(runner, 'save_run', failed_save)
    with pytest.raises((WorkerFailure, OSError)):
        runner.run_experiment('10', ForceScenario(), max_pairs=1,
                              results_root=tmp_path, include_sgp4=False)
    output = tmp_path/'validation_10/full_70x70/debug_from_1_count_1'
    pointer = json.loads((output/'checkpoint.json').read_text())
    generation = output/'checkpoints'/pointer['generation']
    assert json.loads((generation/'state.json').read_text())['next_index'] == 1
    assert len(pd.read_parquet(generation/'pairs.parquet')) == 1
    assert pd.read_parquet(generation/'skipped.parquet').empty
    assert json.loads((output/'run.json').read_text())['status'] == 'failed'
    assert (output/'failure.json').is_file()


@pytest.mark.parametrize('sample', ['10', '100'])
def test_real_local_orekit_failure_preserves_direct_resume_and_next_chains(tmp_path, monkeypatch, sample):
    """A real Java domain exception breaks one segment, never the worker JVM."""
    import experiments.run_orekit_full_baseline as runner
    from orekit_vcm.data import load_sample
    from orekit_vcm.worker import ForecastWorker
    pairs, _, _ = load_sample(Path('data/vcm/orekit_ekf_v2'), sample)
    from collections import Counter, defaultdict
    segments = defaultdict(set)
    counts = Counter((p.norad_id, p.segment_id) for p in pairs)
    for p in pairs:
        segments[p.norad_id].add(p.segment_id)
    first = next(p for p in pairs if len(segments[p.norad_id]) > 1 and counts[p.norad_id, p.segment_id] >= 3)
    next_segment = next(p for p in pairs if p.norad_id == first.norad_id and p.segment_id != first.segment_id)
    next_object = next(p for p in pairs if p.norad_id > first.norad_id)
    selected = [p for p in pairs if p.norad_id == first.norad_id and p.segment_id == first.segment_id][:3] + [next_segment, next_object]
    calls = []
    class InvalidEkfPrior(ForecastWorker):
        def forecast(self, request):
            calls.append((request['pair_id'], request['ekf_enabled'], request['reset']))
            if request['pair_id'] == selected[1].pair_id:
                request = {**request, 'state': np.array([1e6, 0., 0., 0., 7500., 100.])}
            return super().forecast(request)
    monkeypatch.setattr(runner, 'ForecastWorker', InvalidEkfPrior)
    args = {'pair_ids': [p.pair_id for p in selected], 'include_sgp4': False}
    continuous = runner.run_experiment(sample, ForceScenario(), results_root=tmp_path/'continuous', **args)
    output = runner.run_experiment(sample, ForceScenario(), results_root=tmp_path/'resume', stop_after_pairs=2, **args)
    commit = json.loads((output/'checkpoint.json').read_text())
    state = json.loads((output/'checkpoints'/commit['generation']/'state.json').read_text())
    assert len(state['broken_chains']) == 1 and state['posterior_state_si'] is None
    # A genuine process crash after the local failure must still be fatal.
    with pytest.raises(WorkerFailure):
        runner.run_experiment(sample, ForceScenario(), results_root=tmp_path/'resume',
                              _inject_worker_failure_at=2, _inject_mode='crash', **args)
    commit = json.loads((output/'checkpoint.json').read_text())
    state = json.loads((output/'checkpoints'/commit['generation']/'state.json').read_text())
    assert state['next_index'] == 2 and len(state['broken_chains']) == 1
    assert pd.read_parquet(output/'checkpoints'/commit['generation']/'skipped.parquet').empty
    calls.clear()
    runner.run_experiment(sample, ForceScenario(), results_root=tmp_path/'resume', **args)
    assert [c[1:] for c in calls] == [(False, False), (True, True), (True, True)]
    a, b = read_result(continuous), read_result(output)
    assert b.ekf_status.tolist() == ['ok', 'chain_failed', 'not_run_chain_broken', 'ok', 'ok']
    assert b.loc[1, 'ekf_reason_code'] == 'ekf_inside_ellipsoid'
    assert not any(c.startswith('sgp4_') for c in b)
    assert b.loc[1:2, 'position_error_norm_m'].isna().all()
    for name in ('direct', 'predicted', 'posterior'):
        for i in range(6):
            np.testing.assert_allclose(a[f'{name}_state_{i}_si'], b[f'{name}_state_{i}_si'],
                                       # Across JVMs, millimetres of variation are well below the 1 m integration tolerance.
                                       atol=.01 if i < 3 else 1e-5, rtol=0, equal_nan=True)
    info = json.loads((output/'run.json').read_text())
    assert (info['status'], info['ekf_broken_chains'], info['ekf_successful_updates']) == ('complete', 1, 3)
    assert not (output/'failure.json').exists()
