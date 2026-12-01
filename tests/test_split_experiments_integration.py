"""Real independent processes, resume and dSGP4 failures that cannot affect Orekit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from orekit_vcm.config import ForceScenario
from orekit_vcm.data import file_sha256, load_sample
from orekit_vcm.comparison import compare_runs
from orekit_vcm.process_worker import WorkerFailure
from experiments.run_orekit_full_baseline import run_experiment as run_orekit
import experiments.run_dsgp4_vcm as sgp4

def test_real_rank_refusal_and_resume_do_not_touch_orekit(tmp_path, monkeypatch):
    pairs, _, _ = load_sample(Path('data/vcm/orekit_ekf_v2'), '10')
    selected = [p.pair_id for p in pairs[2272:2274]]
    assert selected[0] == 'ae909c40e859eb9a5fb800b9'
    orekit = run_orekit('10', ForceScenario(), pair_ids=selected, results_root=tmp_path/'orekit')
    snapshot = {str(p): file_sha256(p) for p in orekit.rglob('*') if p.is_file()}
    pids = []
    original = sgp4.Sgp4Worker
    class AuditedWorker(original):
        def forecast(self, request):
            pids.append(self.process.pid)
            return super().forecast(request)
    monkeypatch.setattr(sgp4, 'Sgp4Worker', AuditedWorker)
    continuous = sgp4.run_experiment('10', pair_ids=selected, results_root=tmp_path/'sgp4')
    assert len(pids) == 2 and len(set(pids)) == 1
    frame = pd.read_parquet(continuous/'pairs.parquet')
    assert frame.sgp4_status.tolist() == ['fit_failed', 'ok']
    assert frame.sgp4_reason_code.iloc[0] == 'sgp4_initial_jacobian_rank_deficient'
    assert not any(c.startswith('direct_') for c in frame)
    paused = sgp4.run_experiment('10', pair_ids=selected, results_root=tmp_path/'resume', stop_after_pairs=1)
    pointer = (paused/'checkpoint.json').read_bytes()
    policy = sgp4.DSGP4_FIT_POLICY
    monkeypatch.setattr(sgp4, 'DSGP4_FIT_POLICY', {**policy, 'version': 999})
    with pytest.raises(RuntimeError, match='Incompatible'):
        sgp4.run_experiment('10', pair_ids=selected, results_root=tmp_path/'resume')
    assert (paused/'checkpoint.json').read_bytes() == pointer
    monkeypatch.setattr(sgp4, 'DSGP4_FIT_POLICY', policy)
    sgp4.run_experiment('10', pair_ids=selected, results_root=tmp_path/'resume')
    resumed = pd.read_parquet(paused/'pairs.parquet')
    assert resumed.sgp4_status.tolist() == frame.sgp4_status.tolist()
    for i in range(6):
        # Across worker processes this VCM varies by <0.4 mm / 4e-7 m/s.
        # Use the same state tolerances as the existing resume validation.
        np.testing.assert_allclose(resumed[f'sgp4_state_{i}_si'], frame[f'sgp4_state_{i}_si'],
                                   rtol=0, atol=.001 if i < 3 else 1e-6, equal_nan=True)
    assert all(file_sha256(p) == h for p,h in snapshot.items())
    target = compare_runs(orekit, continuous, tmp_path/'comparison')
    assert pd.read_csv(target/'matched_pair_ids.csv').pair_id.tolist() == selected[1:]
    assert pd.read_parquet(orekit/'pairs.parquet').ekf_status.eq('ok').all()
    assert pd.read_csv(continuous/'skipped_pairs.csv').empty

@pytest.mark.parametrize('mode', ['error', 'crash'])
def test_sgp4_system_fault_preserves_orekit_and_next_pair(tmp_path, mode, monkeypatch):
    orekit = run_orekit('10', ForceScenario(), max_pairs=3, results_root=tmp_path/'orekit', stop_after_pairs=1)
    pointer = (orekit/'checkpoint.json').read_bytes()
    with pytest.raises(WorkerFailure):
        sgp4.run_experiment('10', max_pairs=3, results_root=tmp_path/'sgp4',
                            checkpoint_every=20, _inject_worker_failure_at=1, _inject_mode=mode)
    output = tmp_path/'sgp4/validation_10/fit_lm/debug_from_1_count_3'
    commit = json.loads((output/'checkpoint.json').read_text())
    generation = output/'checkpoints'/commit['generation']
    assert json.loads((generation/'state.json').read_text())['next_index'] == 1
    assert len(pd.read_parquet(generation/'pairs.parquet')) == 1
    assert pd.read_parquet(generation/'skipped.parquet').empty
    assert (orekit/'checkpoint.json').read_bytes() == pointer
    sgp4.run_experiment('10', max_pairs=3, results_root=tmp_path/'sgp4')
    # A fit-policy change only affects dSGP4; Orekit resumes without TLE inputs.
    monkeypatch.setattr(sgp4, 'DSGP4_FIT_POLICY', {**sgp4.DSGP4_FIT_POLICY, 'version': 999})
    orekit = run_orekit('10', ForceScenario(), max_pairs=3, results_root=tmp_path/'orekit')
    assert pd.read_parquet(orekit/'pairs.parquet').ekf_status.eq('ok').all()
    target = compare_runs(orekit, output, tmp_path/'comparison')
    assert len(pd.read_csv(target/'matched_pair_ids.csv')) == 3

def test_newton_local_failure_in_independent_worker(tmp_path):
    output = sgp4.run_experiment('10', start_pair=1930, max_pairs=2,
                                sgp4_fit_method='newton', results_root=tmp_path)
    frame = pd.read_parquet(output/'pairs.parquet')
    assert frame.sgp4_status.iloc[0] == 'fit_failed'
    assert frame.sgp4_reason_code.iloc[0] == 'newton_tle_out_of_range'
    assert len(frame) == 2 and pd.read_csv(output/'skipped_pairs.csv').empty
