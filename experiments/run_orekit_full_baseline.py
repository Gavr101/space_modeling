"""Causal Orekit/EKF supervisor with isolated worker and immutable v2 inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orekit_vcm.checkpoint import atomic_json, load_checkpoint, save_checkpoint
from orekit_vcm.config import ExperimentConfig, ForceScenario
from orekit_vcm.covariance import SIGMA_POLICY, covariance_from_uvw_sigmas
from orekit_vcm.data import VcmPair, file_sha256, load_sample
from orekit_vcm.sqrt_ekf import SQRT_POLICY, check_root, covariance_from_root, predict_root, update_root
from orekit_vcm.metrics import position_error_rtn, rtn_rotation
from orekit_vcm.provenance import code_hashes, environment, model_data, fingerprint_key
from orekit_vcm.selection import select_pairs, selection_output, add_selection_arguments
from orekit_vcm.plotting import plot_covariance_innovation, plot_rtn_errors
from orekit_vcm.results import horizon_summary, overall_summary, save_run
from orekit_vcm.worker import CHAIN_POLICY, ForecastWorker
from propagator.orekit_baseline import DEFAULT_EGM2008_FILE, DEFAULT_OREKIT_DATA_PATH, KNOCKE_ANGULAR_RESOLUTION_RAD

DEFAULT_DATA_ROOT = Path('data/vcm/orekit_ekf_v2')
DEFAULT_RESULTS_ROOT = Path('results/orekit_vcm/orekit_ekf_v2_split/orekit')
PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _covariance(row: pd.Series, state: np.ndarray) -> np.ndarray:
    covariance = covariance_from_uvw_sigmas(state, row.position_sigma_uvw_km, row.velocity_sigma_uvw_km_s)
    _check_covariance(covariance)
    return covariance

def _check_covariance(covariance: np.ndarray, root: np.ndarray | None = None) -> None:
    """Validate a dense input, or its authoritative nonsingular square root.

    Re-Cholesky of L L.T is not valid for long Q=0 chains: reconstruction can
    lose the smallest positive eigenvalues. It is an export, never filter state.
    """
    if covariance.shape != (6, 6) or not np.isfinite(covariance).all():
        raise RuntimeError('Nonfinite/incorrect covariance')
    if root is None:
        np.linalg.cholesky(covariance)
    else:
        check_root(root)
        reconstructed = covariance_from_root(root)
        if np.linalg.norm(covariance - reconstructed) > 64 * np.finfo(float).eps * np.linalg.norm(covariance):
            raise RuntimeError('Covariance/root mismatch')

def runtime_fingerprint(manifest: dict, sample: str, scenario: ForceScenario,
                        selected: list[VcmPair], timeout_seconds: float) -> dict:
    """Orekit identity excludes dSGP4 code, TLE history and Torch versions."""
    return {'engine': 'orekit_ekf', 'sample': sample, 'input_manifest': manifest,
        'scenario': scenario.as_dict(), 'selected_pair_ids': [p.pair_id for p in selected],
        'code_sha256': code_hashes('orekit'), 'sigma_policy': SIGMA_POLICY,
        'ekf_numerical_policy': SQRT_POLICY, 'ekf_chain_policy': CHAIN_POLICY,
        'runtime': environment('orekit'), 'model_data': model_data('orekit'),
        'numerics': {'min_step_s': 1.0, 'max_step_s': 300.0, 'position_tolerance_m': 1.0,
            'NRLMSISE_switch_9': 1, 'weather': 'initial VCM constant; daily Ap',
            'knocke_angular_resolution_rad': KNOCKE_ANGULAR_RESOLUTION_RAD,
            'worker_timeout_seconds': timeout_seconds}}

def _progress_counts(rows: list[dict], state: dict) -> dict:
    """Separate successful direct forecasts, prior metrics and completed EKF updates."""
    return {'processed_pairs': len(rows), 'orekit_direct_successful_pairs': len(rows),
            'ekf_successful_updates': sum(r['ekf_status'] == 'ok' for r in rows),
            'ekf_successful_priors': sum(bool(np.isfinite(r['position_error_norm_m'])) for r in rows),
            'ekf_broken_chains': len(state['broken_chains']),
            'ekf_failed_pairs': sum(r['ekf_status'] == 'chain_failed' for r in rows),
            'ekf_not_run_pairs': sum(r['ekf_status'] == 'not_run_chain_broken' for r in rows)}

def _ekf_row(pair: VcmPair, initial_state: np.ndarray, initial_covariance: np.ndarray,
             reference_covariance: np.ndarray, result: dict,
             initial_root: np.ndarray | None) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """Keep valid prior metrics even if the QR update fails; no hidden resets."""
    predicted, transition = np.asarray(result['predicted']), np.asarray(result['transition'])
    if predicted.shape != (6,) or transition.shape != (6, 6) or not all(np.isfinite(x).all() for x in (predicted, transition)):
        raise RuntimeError('Invalid worker state or STM')
    error = position_error_rtn(predicted, pair.reference_state_si)
    row = {'position_error_norm_m': float(np.linalg.norm(predicted[:3] - pair.reference_state_si[:3])),
           'velocity_error_norm_m_s': float(np.linalg.norm(predicted[3:] - pair.reference_state_si[3:]))}
    row.update({f'error_{axis}_m': float(error[i]) for i, axis in enumerate('rtn')})
    for name, vector in (('initial', initial_state), ('predicted', predicted)):
        row.update({f'{name}_state_{i}_si': float(v) for i, v in enumerate(vector)})
    row.update({f'transition_{i}_{j}_si': float(transition[i, j]) for i in range(6) for j in range(6)})
    stage = 'ekf_covariance_prediction'
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            root = np.linalg.cholesky(initial_covariance) if initial_root is None else initial_root
            _check_covariance(initial_covariance, root)
            predicted_root = predict_root(root, transition)
            covariance = covariance_from_root(predicted_root)
            _check_covariance(covariance, predicted_root)
            row.update(initial_covariance_root_condition=float(np.linalg.cond(root)),
                       predicted_covariance_root_condition=float(np.linalg.cond(predicted_root)))
            sigmas = np.linalg.norm(rtn_rotation(pair.reference_state_si) @ predicted_root[:3, :], axis=1)
            row.update({f'sigma_{axis}_m': float(sigmas[i]) for i, axis in enumerate('rtn')})
            for name, matrix in (('predicted_covariance', covariance), ('predicted_covariance_root', predicted_root)):
                row.update({f'{name}_{i}_{j}_si': float(matrix[i, j]) for i in range(6) for j in range(6)})
            innovation = pair.reference_state_si - predicted
            row.update({f'innovation_state_{i}_si': float(v) for i, v in enumerate(innovation)})
            row.update(innovation_position_norm_m=float(np.linalg.norm(innovation[:3])),
                       innovation_velocity_norm_m_s=float(np.linalg.norm(innovation[3:])))
            stage = 'ekf_measurement_update'
            posterior, posterior_root, _, innovation_root, nis = update_root(
                predicted, predicted_root, pair.reference_state_si, np.linalg.cholesky(reference_covariance))
            posterior_covariance = covariance_from_root(posterior_root)
            _check_covariance(posterior_covariance, posterior_root)
            row.update(innovation_nis=nis, normalized_innovation=float(np.sqrt(nis / 6)),
                       posterior_covariance_root_condition=float(np.linalg.cond(posterior_root)))
            for name, matrix in (('innovation_covariance', covariance_from_root(innovation_root)),
                                 ('posterior_covariance', posterior_covariance),
                                 ('innovation_covariance_root', innovation_root),
                                 ('posterior_covariance_root', posterior_root)):
                row.update({f'{name}_{i}_{j}_si': float(matrix[i, j]) for i in range(6) for j in range(6)})
            row.update({f'posterior_state_{i}_si': float(v) for i, v in enumerate(posterior)})
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        row.update(ekf_status='chain_failed', ekf_failure={'reason_code':
            'ekf_covariance_failure' if isinstance(exc, np.linalg.LinAlgError) else 'ekf_nonfinite_arithmetic',
            'reason': f'{type(exc).__name__}: {exc}', 'stage': stage, 'traceback': traceback.format_exc()})
        return row, None, None
    return row, posterior, posterior_covariance


def _result_row(pair: VcmPair, pair_index: int, initial_state: np.ndarray,
                initial_covariance: np.ndarray | None, initial_meta: pd.Series,
                reference_meta: pd.Series, result: dict, reset: bool, *,
                initial_covariance_root: np.ndarray | None = None,
                broken_chain: dict | None = None) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """Retain independent forecasts on broken chains; missing EKF values are NaN."""
    direct = np.asarray(result['direct'], dtype=float)
    if direct.shape != (6,) or not np.isfinite(direct).all():
        raise RuntimeError('Invalid direct worker state')
    direct_error = position_error_rtn(direct, pair.reference_state_si)
    # Missing fields have an explicit schema even when every selected EKF chain fails.
    row = {name: np.nan for name in ('innovation_nis', 'normalized_innovation',
        'position_error_norm_m', 'velocity_error_norm_m_s', 'innovation_position_norm_m',
        'innovation_velocity_norm_m_s', 'initial_covariance_root_condition',
        'predicted_covariance_root_condition', 'posterior_covariance_root_condition')}
    for axis in 'rtn':
        row.update({f'error_{axis}_m': np.nan, f'sigma_{axis}_m': np.nan})
    for name in ('initial', 'predicted', 'posterior', 'innovation'):
        row.update({f'{name}_state_{i}_si': np.nan for i in range(6)})
    for name in ('predicted_covariance', 'innovation_covariance', 'posterior_covariance', 'transition',
                 'predicted_covariance_root', 'innovation_covariance_root', 'posterior_covariance_root'):
        row.update({f'{name}_{i}_{j}_si': np.nan for i in range(6) for j in range(6)})
    row.update(pair_id=pair.pair_id, pair_index=pair_index, norad_id=pair.norad_id,
        segment_id=pair.segment_id, epoch_utc=pair.epoch_utc, horizon_seconds=pair.horizon_seconds,
        initial_observation_id=pair.initial_observation_id, reference_observation_id=pair.reference_observation_id,
        ekf_reset=reset, ekf_status='ok', ekf_reason_code='', ekf_failure_reason='', ekf_chain_failure_pair_id='',
        ekf_covariance_representation='qr_square_root',
        initial_vcm_position_discrepancy_m=float(np.linalg.norm(initial_state[:3] - pair.initial_state_si[:3])) if broken_chain is None else np.nan,
        initial_vcm_velocity_discrepancy_m_s=float(np.linalg.norm(initial_state[3:] - pair.initial_state_si[3:])) if broken_chain is None else np.nan,
        direct_position_error_norm_m=float(np.linalg.norm(direct[:3] - pair.reference_state_si[:3])),
        direct_velocity_error_norm_m_s=float(np.linalg.norm(direct[3:] - pair.reference_state_si[3:])),
        active_force_models=list(result['active_forces']),
        sigma_complete=bool(initial_meta.sigma_complete and reference_meta.sigma_complete),
        sigma_unmodified=bool(initial_meta.sigma_unmodified and reference_meta.sigma_unmodified))
    posterior, posterior_covariance = None, None
    if broken_chain is not None:
        row.update(ekf_status='not_run_chain_broken', ekf_reason_code='ekf_chain_interrupted',
                   ekf_failure_reason=broken_chain['reason'], ekf_chain_failure_pair_id=broken_chain['pair_id'])
    elif 'ekf_failure' in result:
        row.update(ekf_status='chain_failed', ekf_failure=result['ekf_failure'])
        row.update({f'initial_state_{i}_si': float(v) for i, v in enumerate(initial_state)})
    else:
        # Validate the observation covariance outside the recoverable arithmetic scope.
        measurement_covariance = _covariance(reference_meta, pair.reference_state_si)
        ekf, posterior, posterior_covariance = _ekf_row(pair, initial_state, initial_covariance,
            measurement_covariance, result, initial_covariance_root)
        row.update(ekf)
    if row['ekf_status'] == 'chain_failed':
        failure = row['ekf_failure']
        row.update(ekf_reason_code=failure['reason_code'], ekf_failure_reason=failure['reason'],
                   ekf_chain_failure_pair_id=pair.pair_id)
    for axis, i in zip('rtn', range(3)):
        row[f'direct_error_{axis}_m'] = float(direct_error[i])
    for name in ('ballistic_coefficient_m2_kg', 'srp_coefficient_m2_kg', 'f10', 'average_f10', 'average_ap',
                 'vcm_srp_on', 'vcm_solid_tides_on', 'bdot_m2_kg_s', 'edr_w_kg', 'thrust_acceleration_m_s2', 'center_of_mass_offset_m',
                 'geopotential_model', 'geopotential_degree', 'geopotential_order',
                 'drag_model', 'lunar_solar_mode', 'in_track_thrust'):
        row[name] = initial_meta[name]
    for side, meta in (('initial', initial_meta), ('reference', reference_meta)):
        row[f'{side}_sigma_complete'] = bool(meta.sigma_complete)
        row[f'{side}_sigma_unmodified'] = bool(meta.sigma_unmodified)
        for kind, unit in (('position', 'km'), ('velocity', 'km_s')):
            for raw_axis, uvw in zip('xyz', 'uvw'):
                row[f'{side}_{kind}_sigma_{uvw}_raw_{unit}'] = float(meta[f'{kind}_sigma_uvw_{unit}_{raw_axis}'])
                row[f'{side}_{kind}_sigma_{uvw}_effective_si'] = float(meta[f'{kind}_sigma_{uvw}_effective_si'])
                row[f'{side}_{kind}_sigma_{uvw}_source'] = meta[f'{kind}_sigma_{uvw}_source']
    for block, vector in (('raw_initial', pair.initial_state_si), ('direct', direct), ('reference', pair.reference_state_si)):
        row.update({f'{block}_state_{i}_si': float(v) for i, v in enumerate(vector)})
    row.update(ekf_prior_available=bool(np.isfinite(row['position_error_norm_m'])),
               ekf_update_available=row['ekf_status'] == 'ok')
    return row, posterior, posterior_covariance

def run_experiment(sample: str, scenario: ForceScenario, *, max_pairs: int | None = None,
                   start_pair: int = 1, checkpoint_every: int = 20, resume: bool = True,
                   include_sgp4: bool | None = None, data_root: Path = DEFAULT_DATA_ROOT,
                   results_root: Path = DEFAULT_RESULTS_ROOT, pair_ids: list[str] | None = None,
                   worker_timeout_seconds: float = 3600.0, stop_after_pairs: int | None = None,
                   _inject_worker_failure_at: int | None = None, _inject_mode: str = 'error') -> Path:
    """Break only documented local EKF failures; system errors stop the run.

    stop_after_pairs pauses a fixed selection for reproducible resume testing;
    unlike max_pairs it does not change the selection or fingerprint.
    """
    if start_pair < 1 or (max_pairs is not None and max_pairs < 1) or checkpoint_every < 1 or worker_timeout_seconds <= 0 or (stop_after_pairs is not None and stop_after_pairs < 1):
        raise ValueError('Selection/checkpoint/timeout parameters must be positive')
    if include_sgp4:
        raise ValueError('Orekit is independent; use experiments.run_dsgp4_vcm and compare_orekit_dsgp4')
    config = ExperimentConfig(sample=sample, scenario=scenario, data_root=Path(data_root), results_root=Path(results_root))
    all_pairs, metadata, manifest = load_sample(config.data_root, sample)
    selected = select_pairs(all_pairs, start_pair, max_pairs, pair_ids)
    output = selection_output(config.output_dir, selected, start_pair, max_pairs, pair_ids)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = runtime_fingerprint(manifest, sample, scenario, selected, worker_timeout_seconds)
    config_key = fingerprint_key(fingerprint)
    if not resume and (output / 'checkpoint.json').exists():
        raise RuntimeError('Checkpoint exists; resume or choose another results root')
    rows, skipped, state = load_checkpoint(output, config_key)
    state.setdefault('broken_chains', [])
    next_index = int(state['next_index'])
    if next_index > len(selected) or [r['pair_id'] for r in rows] != [p.pair_id for p in selected[:next_index]]:
        raise RuntimeError('Checkpoint pair ordering/count mismatch')
    started = time.monotonic()
    elapsed_before = float(state.get('elapsed_seconds', 0))
    run_info = {'scenario': scenario.as_dict(), 'fingerprint': fingerprint, 'config_key': config_key,
                'input_manifest': manifest, 'selection_kind': 'short_check' if len(selected) != len(all_pairs) else 'full',
                'successful_pairs': len(rows), 'skipped_pairs': len(skipped), 'status': 'running',
                'ekf': 'causal prior/error, then measurement update; Orekit variational STM',
                'covariance_assumption': 'component-wise disclosed sigma policy; Q=0', 'ekf_numerical_policy': SQRT_POLICY,
                'ekf_chain_policy': CHAIN_POLICY,
                'engine': 'orekit_ekf', 'state_frame': 'EME2000 (VCM J2000)',
                'nrlmsise_weather': 'initial VCM constants; switch9=1 daily Ap'}
    run_info.update(_progress_counts(rows, state))
    atomic_json(output / 'run.json', run_info)
    worker = None
    executed = 0
    request, result = None, None
    phase = 'worker_initialization'
    try:
        if next_index < len(selected):
            worker = ForecastWorker(scenario, output, worker_timeout_seconds)
        for index in range(next_index, len(selected)):
            pair = selected[index]
            key = [pair.norad_id, pair.segment_id]
            broken_chain = next((c for c in state['broken_chains']
                if [c['norad_id'], c['segment_id']] == key), None)
            initial_meta = metadata.loc[pair.initial_observation_id]
            reference_meta = metadata.loc[pair.reference_observation_id]
            reset = broken_chain is None and (key != state['current_key'] or state['previous_reference_id'] != pair.initial_observation_id or state['posterior_state_si'] is None)
            initial = pair.initial_state_si if reset or broken_chain is not None else np.asarray(state['posterior_state_si'])
            if broken_chain is not None:
                initial, covariance, covariance_root = pair.initial_state_si, None, None
            elif reset:
                covariance = _covariance(initial_meta, initial)
                covariance_root = np.linalg.cholesky(covariance)
            else:
                covariance_root = np.asarray(state['posterior_covariance_root_si'])
                covariance = covariance_from_root(covariance_root)
            request = {'state': initial, 'raw_state': pair.initial_state_si,
                       'raw_covariance': _covariance(initial_meta, pair.initial_state_si), 'reset': reset,
                       'ekf_enabled': broken_chain is None,
                       'epoch': pair.epoch_utc.timestamp(), 'horizon': pair.horizon_seconds, 'norad_id': pair.norad_id,
                       'pair_id': pair.pair_id, 'initial_observation_id': pair.initial_observation_id,
                       'reference_observation_id': pair.reference_observation_id,
                       'parameters': {n: float(initial_meta[n]) for n in ('ballistic_coefficient_m2_kg', 'srp_coefficient_m2_kg', 'f10', 'average_f10', 'average_ap')}}
            if _inject_worker_failure_at == index:
                request['_inject'] = _inject_mode
            print(f'Pair {index+1}/{len(selected)} NORAD {pair.norad_id}, horizon {pair.horizon_seconds/3600:.3f}h', flush=True)
            result = None
            phase = 'worker_forecast'
            result = worker.forecast(request)
            phase = 'ekf_update'
            row, posterior, posterior_covariance = _result_row(pair, index + 1, initial, covariance, initial_meta, reference_meta,
                result, reset, initial_covariance_root=covariance_root, broken_chain=broken_chain)
            if row['ekf_status'] == 'chain_failed':
                failure = row.pop('ekf_failure')
                state['broken_chains'].append({**failure, 'norad_id': pair.norad_id,
                    'segment_id': pair.segment_id, 'pair_id': pair.pair_id, 'pair_index': index + 1,
                    'epoch_utc': pair.epoch_utc.isoformat(), 'horizon_seconds': pair.horizon_seconds,
                    'initial_observation_id': pair.initial_observation_id,
                    'reference_observation_id': pair.reference_observation_id,
                    'parameters': request['parameters'],
                    'completed_pairs_before_failure': sum(r['norad_id'] == pair.norad_id and
                        r['segment_id'] == pair.segment_id and r['ekf_status'] == 'ok' for r in rows),
                    'completed_horizon_seconds_before_failure': sum(r['horizon_seconds'] for r in rows
                        if r['norad_id'] == pair.norad_id and r['segment_id'] == pair.segment_id and r['ekf_status'] == 'ok'),
                    'initial_state_si': initial.tolist(),
                    'initial_covariance_root_si': covariance_root.tolist(),
                    'raw_initial_state_si': pair.initial_state_si.tolist()})
                print(f"EKF chain interrupted at {pair.pair_id}: {row['ekf_reason_code']}; direct forecasts continue", flush=True)
            posterior_root = None if posterior is None else np.array([
                [row[f'posterior_covariance_root_{i}_{j}_si'] for j in range(6)] for i in range(6)])
            rows.append(row)
            state = {'next_index': index + 1, 'current_key': key, 'previous_reference_id': pair.reference_observation_id,
                     'posterior_state_si': None if posterior is None else posterior.tolist(),
                     'posterior_covariance_si': None if posterior_covariance is None else posterior_covariance.tolist(),
                     'posterior_covariance_root_si': None if posterior_root is None else posterior_root.tolist(),
                     'broken_chains': state['broken_chains'],
                     'elapsed_seconds': elapsed_before + time.monotonic() - started}
            executed += 1
            if row['ekf_status'] == 'chain_failed' or executed % checkpoint_every == 0 or index + 1 == len(selected) or executed == stop_after_pairs:
                save_checkpoint(output, rows, skipped, state, config_key)
            if executed == stop_after_pairs and index + 1 < len(selected):
                worker.close()
                worker = None
                atomic_json(output / 'run.json', {**run_info, **_progress_counts(rows, state), 'status': 'paused', 'successful_pairs': len(rows)})
                return output
        if not rows:
            raise RuntimeError('No successful pairs')
        phase = 'finalization'
        if worker is not None:
            worker.close()
            worker = None
        results = pd.DataFrame(rows)
        run_info.update(**_progress_counts(rows, state), status='finalizing', successful_pairs=len(rows), skipped_pairs=len(skipped),
                        elapsed_seconds=state.get('elapsed_seconds', 0))
        save_run(output, results, run_info)
        atomic_json(output / 'ekf_chain_failures.json', {'policy': CHAIN_POLICY, 'chains': state['broken_chains']})
        results.loc[results.ekf_status.ne('ok')].to_csv(output / 'ekf_unavailable_pairs.csv', index=False)
        pd.DataFrame(skipped, columns=['pair_id', 'reason_code', 'reason']).to_csv(output / 'skipped_pairs.csv', index=False)
        plot = plot_rtn_errors(results)
        plot.savefig(output / 'rtn_errors.png', dpi=160); plt.close(plot)
        plot = plot_covariance_innovation(results)
        plot.savefig(output / 'covariance_innovation.png', dpi=160); plt.close(plot)
        if (output / 'failure.json').exists():
            (output / 'failure.json').unlink()
        atomic_json(output / 'run.json', {**run_info, 'status': 'complete'})
    except BaseException as exc:
        state['elapsed_seconds'] = elapsed_before + time.monotonic() - started
        save_checkpoint(output, rows, skipped, state, config_key)
        context = {} if request is None else {
            k: request[k] for k in ('pair_id', 'norad_id', 'initial_observation_id', 'reference_observation_id', 'epoch', 'horizon', 'reset')}
        if request is not None:
            context.update(initial_state_si=np.asarray(request['state']).tolist(),
                           raw_initial_state_si=np.asarray(request['raw_state']).tolist(), parameters=request['parameters'])
        if result is not None:
            context['worker_result'] = {k: np.asarray(result[k]).tolist() for k in ('predicted', 'direct', 'transition') if k in result}
        atomic_json(output / 'failure.json', {'kind': 'system_or_computation', 'next_index': state['next_index'],
                    'phase': phase, 'pair_context': context, 'worker_diagnostics': getattr(exc, 'diagnostics', {}),
                    'reason': f'{type(exc).__name__}: {exc}', 'config_key': config_key})
        atomic_json(output / 'run.json', {**run_info, **_progress_counts(rows, state), 'status': 'failed', 'successful_pairs': len(rows), 'skipped_pairs': len(skipped)})
        raise
    finally:
        if worker is not None:
            worker.close(check_exit=False)
    print(json.dumps({'output': str(output), 'successful_pairs': len(rows), 'skipped_pairs': len(skipped)}), flush=True)
    return output

def add_run_arguments(parser: argparse.ArgumentParser, sample: str = '10') -> None:
    add_selection_arguments(parser, DEFAULT_RESULTS_ROOT, sample)

def run_arguments(args: argparse.Namespace) -> dict:
    return {n: getattr(args, n) for n in ('data_root', 'results_root', 'max_pairs', 'start_pair', 'pair_ids',
            'checkpoint_every', 'worker_timeout_seconds', 'stop_after_pairs')}

def main(sample: str = '10', scenario: ForceScenario | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser, sample)
    args = parser.parse_args()
    run_experiment(args.sample, scenario or ForceScenario(), **run_arguments(args))

if __name__ == '__main__':
    main()
