"""Read-only matching of independently checkpointed models, including legacy Orekit."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .checkpoint import atomic_json, load_checkpoint
from .data import file_sha256
from .plotting import plot_model_comparison
from .provenance import fingerprint_key, environment
from .results import overall_summary, horizon_summary

def read_committed_run(path: Path, engine: str, allow_partial: bool) -> tuple[pd.DataFrame, dict, dict]:
    """Read a hash-checked committed generation; never modify source results.

    A failed/running legacy coupled scenario may provide only its committed
    Orekit prefix, explicitly labeled partial. An old fingerprint is provenance,
    never rewritten to match currently installed code.
    """
    info = json.loads((path/'run.json').read_text('utf-8'))
    if fingerprint_key(info['fingerprint']) != info['config_key']:
        raise RuntimeError('Source configuration hash mismatch')
    actual = info.get('engine', info['fingerprint'].get('engine'))
    if actual is None and 'ekf_numerical_policy' in info['fingerprint']:
        actual = 'orekit_ekf'  # Historical coupled scenario; only its Orekit columns are read.
    if actual != engine:
        raise ValueError(f'Expected {engine} results, got {actual}')
    if info['status'] != 'complete' and not allow_partial:
        raise RuntimeError('Source scenario incomplete; use --allow-partial for its committed prefix')
    pointer = json.loads((path/'checkpoint.json').read_text('utf-8'))
    # Load this exact generation even if a running process switches its pointer.
    generation = (path/'checkpoints'/pointer['generation']).resolve()
    if generation.parent != (path/'checkpoints').resolve() or pointer.get('format') != 4:
        raise RuntimeError('Invalid source checkpoint pointer')
    if file_sha256(generation/'state.json') != pointer['state_sha256']:
        raise RuntimeError('Source checkpoint state hash mismatch')
    state = json.loads((generation/'state.json').read_text())
    if state.get('fingerprint') != info['config_key'] or state.get('format') != 4:
        raise RuntimeError('Source checkpoint identity mismatch')
    for name, digest in state['tables_sha256'].items():
        if file_sha256(generation/name) != digest:
            raise RuntimeError('Source checkpoint table hash mismatch')
    frame = pd.read_parquet(generation/'pairs.parquet')
    expected = info['fingerprint']['selected_pair_ids'][:state['next_index']]
    if frame.pair_id.duplicated().any() or frame.pair_id.tolist() != expected:
        raise RuntimeError('Source checkpoint pair ordering mismatch')
    if info['status'] == 'complete' and state['next_index'] != len(info['fingerprint']['selected_pair_ids']):
        raise RuntimeError('Complete source has a truncated checkpoint')
    identity = {'path': str(path.resolve()), 'config_key': info['config_key'], 'engine': engine,
        'status': info['status'], 'committed_pairs': len(frame), 'selected_pairs': len(info['fingerprint']['selected_pair_ids']),
        'partial': info['status'] != 'complete', 'generation': pointer['generation'],
        'state_sha256': pointer['state_sha256'], 'tables_sha256': state['tables_sha256'],
        'fingerprint': info['fingerprint']}
    return frame, info, identity

def compare_runs(orekit_dir: Path, sgp4_dir: Path, output_dir: Path | None = None,
                 *, allow_partial: bool = False) -> Path:
    """Compare successful direct predictions from the identical initial VCM.

    Code identities are model-specific and both are retained. Shared input,
    sigma and frame-model identities must match; no current-code migration.
    """
    orekit, orekit_info, o_id = read_committed_run(Path(orekit_dir), 'orekit_ekf', allow_partial)
    sgp4, sgp4_info, s_id = read_committed_run(Path(sgp4_dir), 'dsgp4', allow_partial)
    a, b = orekit_info['fingerprint'], sgp4_info['fingerprint']
    for key in ('sample', 'input_manifest', 'sigma_policy'):
        if a[key] != b[key]:
            raise RuntimeError(f'Comparison provenance mismatch: {key}')
    for key in ('orekit_files_sha256', 'jars_sha256', 'java_release_sha256'):
        if a['model_data'][key] != b['model_data'][key]:
            raise RuntimeError(f'Comparison frame model mismatch: {key}')
    if orekit_info['state_frame'] != sgp4_info['state_frame']:
        raise RuntimeError('Comparison frame mismatch')
    common = orekit.set_index('pair_id').index.intersection(sgp4.set_index('pair_id').index)
    columns = ['norad_id', 'segment_id', 'initial_observation_id', 'reference_observation_id',
               'epoch_utc', 'horizon_seconds', 'sigma_complete', 'sigma_unmodified',
               *[f'{prefix}_state_{i}_si' for prefix in ('raw_initial', 'reference') for i in range(6)]]
    columns += [c for c in sgp4 if c.startswith(('initial_', 'reference_'))
        and '_sigma_' in c and c not in columns]
    first = orekit.set_index('pair_id').loc[common, columns]
    second = sgp4.set_index('pair_id').loc[common, columns]
    if not first.equals(second):
        raise RuntimeError('Comparison initial VCM/reference state or pair identity mismatch')
    if not np.isfinite(orekit[[f'direct_state_{i}_si' for i in range(6)]]).all().all():
        raise RuntimeError('Invalid committed direct Orekit states')
    kept = sgp4.loc[sgp4.sgp4_status.eq('ok') & sgp4.pair_id.isin(common)]
    if not np.isfinite(kept[[f'sgp4_state_{i}_si' for i in range(6)]]).all().all():
        raise RuntimeError('Invalid committed dSGP4 states')
    orekit_columns = [c for c in orekit if not c.startswith(('sgp4_', 'bstar_'))]
    sgp4_columns = ['pair_id', *[c for c in sgp4 if c.startswith(('sgp4_', 'bstar_'))]]
    matched = orekit.loc[orekit.pair_id.isin(kept.pair_id), orekit_columns].merge(
        kept[sgp4_columns], on='pair_id', how='inner', validate='one_to_one')
    identity = {'kind': 'independent_model_comparison', 'orekit': o_id, 'dsgp4': s_id,
        'comparison_code_sha256': {str(p): file_sha256(p) for p in [
            *[Path(__file__).with_name(f'{name}.py') for name in
                ('comparison', 'checkpoint', 'provenance', 'results', 'plotting', 'metrics')],
            Path(__file__).resolve().parents[1]/'experiments/compare_orekit_dsgp4.py']},
        'comparison_runtime': environment('orekit'),
        'matching': 'same pair_id, initial/reference IDs and SI states, shared input/sigma/frame hashes',
        'matched_pairs': len(matched), 'partial': o_id['partial'] or s_id['partial']}
    key = fingerprint_key(identity)
    target = Path(output_dir) if output_dir else Path('results/orekit_vcm/orekit_ekf_v2_split/comparisons')/f"validation_{a['sample']}"/key[:16]
    if any(target.resolve().is_relative_to(p.resolve()) for p in (Path(orekit_dir), Path(sgp4_dir))):
        raise ValueError('Comparison output cannot overwrite a source run')
    target.mkdir(parents=True, exist_ok=True)
    config_path = target/'comparison.json'
    if config_path.exists() and json.loads(config_path.read_text())['config_key'] != key:
        raise RuntimeError('Comparison inputs/code changed; choose another output directory')
    # Distinct prefixes/versions are preserved in the manifest, never combined
    # into a supposedly homogeneous propagation run or resumable EKF chain.
    atomic_json(config_path, {**identity, 'config_key': key, 'status': 'writing'})
    matched.to_parquet(target/'pairs.parquet', index=False)
    matched[['pair_id']].to_csv(target/'matched_pair_ids.csv', index=False)
    summary = overall_summary(matched)
    summary.loc[summary.model.ne('orekit_ekf')].to_csv(target/'matched_model_summary.csv', index=False)
    summary = horizon_summary(matched)
    summary.loc[summary.model.ne('orekit_ekf')].to_csv(target/'matched_model_horizon_summary.csv', index=False)
    ekf = matched.loc[matched.ekf_status.eq('ok')]
    ekf[['pair_id']].to_csv(target/'matched_ekf_pair_ids.csv', index=False)
    overall_summary(ekf).to_csv(target/'matched_ekf_model_summary.csv', index=False)
    sgp4.loc[sgp4.sgp4_status.ne('ok')].to_csv(target/'dsgp4_exclusions.csv', index=False)
    all_ids = sorted(set(orekit.pair_id) | set(sgp4.pair_id))
    status = sgp4.set_index('pair_id').sgp4_status.to_dict()
    orekit_ids, matched_ids = set(orekit.pair_id), set(kept.pair_id)
    pd.DataFrame([{'pair_id': pid, 'orekit_committed': pid in orekit_ids,
        'dsgp4_status': status.get(pid, 'not_computed'), 'matched': pid in matched_ids}
        for pid in all_ids]).to_csv(target/'coverage.csv', index=False)
    plot = plot_model_comparison(matched)
    plot.savefig(target/'model_comparison.png', dpi=160); plt.close(plot)
    atomic_json(config_path, {**identity, 'config_key': key, 'status': 'complete'})
    return target
