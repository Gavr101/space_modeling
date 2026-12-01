"""Independent dSGP4 calculation on the explicit VCM pair plan."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orekit_vcm.bstar import BSTAR_POLICY, bstar_request, load_bstar
from orekit_vcm.checkpoint import atomic_json, load_checkpoint, save_checkpoint
from orekit_vcm.covariance import SIGMA_POLICY, covariance_from_uvw_sigmas
from orekit_vcm.data import VcmPair, load_sample
from orekit_vcm.dsgp4_backend import DSGP4_FIT_POLICY
from orekit_vcm.metrics import position_error_rtn, rtn_rotation
from orekit_vcm.plotting import plot_rtn_errors
from orekit_vcm.provenance import code_hashes, environment, fingerprint_key, model_data
from orekit_vcm.results import save_run
from orekit_vcm.selection import add_selection_arguments, select_pairs, selection_output
from orekit_vcm.sgp4_worker import Sgp4Worker
from orekit_vcm.sqrt_ekf import check_root, covariance_from_root

DEFAULT_RESULTS_ROOT = Path('results/orekit_vcm/orekit_ekf_v2_split/dsgp4')

def runtime_fingerprint(manifest: dict, sample: str, selected: list[VcmPair],
                        bstar_manifest: dict, fit_method: str, timeout_seconds: float) -> dict:
    """Pin this fit independently of Orekit forces, EKF and scenario code."""
    return {'engine': 'dsgp4', 'sample': sample, 'input_manifest': manifest,
        'selected_pair_ids': [p.pair_id for p in selected], 'bstar_inputs': bstar_manifest,
        'sigma_policy': SIGMA_POLICY, 'dsgp4_fit_method': fit_method, 'dsgp4_fit_policy': DSGP4_FIT_POLICY,
        'code_sha256': code_hashes('dsgp4'), 'runtime': environment('dsgp4'), 'model_data': model_data('dsgp4'),
        'numerics': {'torch_dtype': 'float64', 'torch_threads': 1, 'worker_timeout_seconds': timeout_seconds}}

def _result_row(pair: VcmPair, index: int, initial: pd.Series, reference: pd.Series, result: dict) -> dict:
    """Record both sigma sources and fixed B*, without any Orekit/EKF forecast."""
    row = dict(pair_id=pair.pair_id, pair_index=index, norad_id=pair.norad_id, segment_id=pair.segment_id,
        epoch_utc=pair.epoch_utc, horizon_seconds=pair.horizon_seconds,
        initial_observation_id=pair.initial_observation_id, reference_observation_id=pair.reference_observation_id,
        sigma_complete=bool(initial.sigma_complete and reference.sigma_complete),
        sigma_unmodified=bool(initial.sigma_unmodified and reference.sigma_unmodified),
        sgp4_status='input_unavailable', sgp4_reason_code='', sgp4_failure_reason='',
        sgp4_fit_method=result['sgp4_fit_method'],
        sgp4_fit_diagnostics_json=json.dumps(result.get('sgp4_fit_diagnostics', {}), sort_keys=True))
    for prefix, vector in (('raw_initial', pair.initial_state_si), ('reference', pair.reference_state_si)):
        row.update({f'{prefix}_state_{i}_si': float(v) for i, v in enumerate(vector)})
    for side, meta in (('initial', initial), ('reference', reference)):
        for flag in ('sigma_complete', 'sigma_unmodified'):
            row[f'{side}_{flag}'] = bool(meta[flag])
        for kind, unit in (('position', 'km'), ('velocity', 'km_s')):
            for raw_axis, uvw in zip('xyz', 'uvw'):
                row[f'{side}_{kind}_sigma_{uvw}_raw_{unit}'] = float(meta[f'{kind}_sigma_uvw_{unit}_{raw_axis}'])
                row[f'{side}_{kind}_sigma_{uvw}_effective_si'] = float(meta[f'{kind}_sigma_{uvw}_effective_si'])
                row[f'{side}_{kind}_sigma_{uvw}_source'] = meta[f'{kind}_sigma_{uvw}_source']
    row.update(result['bstar_input'])
    row['bstar_used_per_earth_radius'] = row['bstar_per_earth_radius'] if 'sgp4' in result or 'sgp4_failure' in result else None
    for name in ('initial_fit_error_m', 'initial_fit_velocity_error_m_s', 'position_error_norm_m',
                 'velocity_error_norm_m_s', 'covariance_root_condition'):
        row[f'sgp4_{name}'] = np.nan
    for axis in 'rtn':
        row.update({f'sgp4_error_{axis}_m': np.nan, f'sgp4_sigma_{axis}_m': np.nan})
    row.update({f'sgp4_state_{i}_si': np.nan for i in range(6)})
    for block in ('covariance', 'covariance_root'):
        row.update({f'sgp4_{block}_{i}_{j}_si': np.nan for i in range(6) for j in range(6)})
    if 'sgp4' in result:
        state, covariance, fit_r, fit_v = result['sgp4']
        root = np.asarray(result['sgp4_covariance_root'])
        check_root(root)
        if np.shape(state) != (6,) or not np.isfinite(state).all():
            raise RuntimeError('Invalid dSGP4 worker state')
        reconstructed = covariance_from_root(root)
        if (np.shape(covariance) != (6, 6) or not np.isfinite(covariance).all()
                or np.linalg.norm(covariance-reconstructed) > 64*np.finfo(float).eps*np.linalg.norm(covariance)):
            raise RuntimeError('dSGP4 covariance/root mismatch')
        row.update(sgp4_status='ok', sgp4_covariance_representation='qr_square_root',
            sgp4_covariance_root_condition=float(np.linalg.cond(root)), sgp4_initial_fit_error_m=fit_r,
            sgp4_initial_fit_velocity_error_m_s=fit_v,
            sgp4_position_error_norm_m=float(np.linalg.norm(state[:3]-pair.reference_state_si[:3])),
            sgp4_velocity_error_norm_m_s=float(np.linalg.norm(state[3:]-pair.reference_state_si[3:])))
        error = position_error_rtn(state, pair.reference_state_si)
        sigmas = np.linalg.norm(rtn_rotation(pair.reference_state_si)@root[:3], axis=1)
        for i, axis in enumerate('rtn'):
            row.update({f'sgp4_error_{axis}_m': float(error[i]), f'sgp4_sigma_{axis}_m': float(sigmas[i])})
        row.update({f'sgp4_state_{i}_si': float(v) for i, v in enumerate(state)})
        for name, value in (('covariance', covariance), ('covariance_root', root)):
            row.update({f'sgp4_{name}_{i}_{j}_si': float(value[i,j]) for i in range(6) for j in range(6)})
    elif 'sgp4_failure' in result:
        row.update(sgp4_status='fit_failed', sgp4_reason_code=result['sgp4_failure_code'],
                   sgp4_failure_reason=result['sgp4_failure'])
    else:
        row['sgp4_reason_code'] = result['sgp4_unavailable']
    return row

def run_experiment(sample: str, *, data_root: Path = Path('data/vcm/orekit_ekf_v2'),
                   results_root: Path = DEFAULT_RESULTS_ROOT, bstar_root: Path | None = None,
                   sgp4_fit_method: str = 'lm', start_pair: int = 1, max_pairs: int | None = None,
                   pair_ids: list[str] | None = None, checkpoint_every: int = 20,
                   worker_timeout_seconds: float = 3600., stop_after_pairs: int | None = None,
                   resume: bool = True, _inject_worker_failure_at: int | None = None,
                   _inject_mode: str = 'error') -> Path:
    """Commit local refusals too; a fatal error leaves its pair next for resume."""
    if checkpoint_every < 1 or worker_timeout_seconds <= 0 or (stop_after_pairs is not None and stop_after_pairs < 1):
        raise ValueError('Checkpoint/timeout/stop parameters must be positive')
    if sgp4_fit_method not in DSGP4_FIT_POLICY['methods']:
        raise ValueError('Unknown dSGP4 fit method')
    pairs, metadata, manifest = load_sample(data_root, sample)
    selected = select_pairs(pairs, start_pair, max_pairs, pair_ids)
    mapping, bstar_manifest = load_bstar(bstar_root or Path(data_root)/'bstar_history',
        sample, metadata.reset_index(), manifest)
    output = selection_output(Path(results_root)/f'validation_{sample}'/f'fit_{sgp4_fit_method}',
                              selected, start_pair, max_pairs, pair_ids)
    output.mkdir(parents=True, exist_ok=True)
    identity = runtime_fingerprint(manifest, sample, selected, bstar_manifest, sgp4_fit_method, worker_timeout_seconds)
    key = fingerprint_key(identity)
    if not resume and (output/'checkpoint.json').exists():
        raise RuntimeError('Checkpoint exists; resume or choose another results root')
    rows, skipped, state = load_checkpoint(output, key)
    index = int(state['next_index'])
    if index > len(selected) or [r['pair_id'] for r in rows] != [p.pair_id for p in selected[:index]]:
        raise RuntimeError('Checkpoint pair ordering/count mismatch')
    info = {'engine': 'dsgp4', 'fingerprint': identity, 'config_key': key, 'input_manifest': manifest,
        'selection_kind': 'full' if len(selected) == len(pairs) else 'short_check',
        'state_frame': 'EME2000 (VCM J2000)', 'sgp4_frame': 'TEME', 'bstar_inputs': bstar_manifest,
        'sgp4_fit_method': sgp4_fit_method, 'sgp4_fit_policy': DSGP4_FIT_POLICY,
        'sgp4_bstar': BSTAR_POLICY, 'status': 'running', 'processed_pairs': len(rows)}
    atomic_json(output/'run.json', info)
    worker = None
    started = time.monotonic()
    elapsed = float(state.get('elapsed_seconds', 0))
    phase, request = 'worker_initialization', None
    try:
        if index < len(selected):
            worker = Sgp4Worker(output, worker_timeout_seconds)
        for index in range(index, len(selected)):
            pair = selected[index]
            initial, reference = metadata.loc[pair.initial_observation_id], metadata.loc[pair.reference_observation_id]
            covariance = covariance_from_uvw_sigmas(pair.initial_state_si,
                initial.position_sigma_uvw_km, initial.velocity_sigma_uvw_km_s)
            request = {'pair_id': pair.pair_id, 'raw_state': pair.initial_state_si, 'raw_covariance': covariance,
                'epoch': pair.epoch_utc.timestamp(), 'horizon': pair.horizon_seconds, 'norad_id': pair.norad_id,
                'bstar_input': bstar_request(mapping.loc[pair.initial_observation_id]), 'sgp4_fit_method': sgp4_fit_method}
            if index == _inject_worker_failure_at:
                request['_inject'] = _inject_mode
            print(f'dSGP4 pair {index+1}/{len(selected)} NORAD {pair.norad_id}', flush=True)
            phase = 'worker_forecast'
            result = worker.forecast(request)
            phase = 'result_validation'
            rows.append(_result_row(pair, index+1, initial, reference, result))
            state = {'next_index': index+1, 'elapsed_seconds': elapsed+time.monotonic()-started}
            executed = index+1-int(info['processed_pairs'])
            if executed % checkpoint_every == 0 or index+1 == len(selected) or executed == stop_after_pairs:
                save_checkpoint(output, rows, skipped, state, key)
            if executed == stop_after_pairs and index+1 < len(selected):
                worker.close(); worker = None
                atomic_json(output/'run.json', {**info, 'status': 'paused', 'processed_pairs': len(rows)})
                return output
        phase = 'finalization'
        if worker is not None:
            worker.close(); worker = None
        frame = pd.DataFrame(rows)
        info.update(status='finalizing', processed_pairs=len(rows),
            sgp4_successful_pairs=int(frame.sgp4_status.eq('ok').sum()),
            successful_pairs=int(frame.sgp4_status.eq('ok').sum()), elapsed_seconds=state.get('elapsed_seconds', 0))
        save_run(output, frame, info)
        frame.loc[frame.sgp4_status.ne('ok')].to_csv(output/'dsgp4_exclusions.csv', index=False)
        pd.DataFrame(skipped, columns=['pair_id', 'reason_code', 'reason']).to_csv(output/'skipped_pairs.csv', index=False)
        plot = plot_rtn_errors(frame, model='dsgp4_direct')
        plot.savefig(output/'sgp4_rtn_errors.png', dpi=160); plt.close(plot)
        if (output/'failure.json').exists():
            (output/'failure.json').unlink()
        atomic_json(output/'run.json', {**info, 'status': 'complete'})
    except BaseException as exc:
        state['elapsed_seconds'] = elapsed+time.monotonic()-started
        save_checkpoint(output, rows, skipped, state, key)
        atomic_json(output/'failure.json', {'kind': 'system_or_computation', 'phase': phase,
            'next_index': state['next_index'], 'pair_id': None if request is None else request['pair_id'],
            'reason': f'{type(exc).__name__}: {exc}', 'diagnostics': getattr(exc, 'diagnostics', {}), 'config_key': key})
        atomic_json(output/'run.json', {**info, 'status': 'failed', 'processed_pairs': len(rows)})
        raise
    finally:
        if worker is not None:
            worker.close(check_exit=False)
    print(json.dumps({'output': str(output), 'processed_pairs': len(rows), 'sgp4_successful_pairs': info['sgp4_successful_pairs']}), flush=True)
    return output

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser, DEFAULT_RESULTS_ROOT)
    parser.add_argument('--bstar-root', type=Path)
    parser.add_argument('--sgp4-fit-method', choices=('lm', 'newton'), default='lm')
    run_experiment(**vars(parser.parse_args()))

if __name__ == '__main__':
    main()
