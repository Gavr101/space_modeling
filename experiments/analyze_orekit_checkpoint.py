"""Read-only analysis of a committed partial Orekit/EKF experiment (no propagation).

Error means disagreement with the end VCM, not independently known truth.
RTN uses the end VCM; horizon aggregates use identical successful pair IDs.
NIS/3-sigma diagnostics are conditional on the assumed Gaussian covariance model;
they are descriptive, not independent hypothesis tests of correlated VCMs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2, spearmanr

from orekit_vcm.data import STATE_COLUMNS, data_manifest, file_sha256

BINS_H = (0, .25, .5, 1, 2, 4, 8, 16, 32, 72)
LABELS = [f'{a:g}–{b:g}' for a, b in zip(BINS_H[:-1], BINS_H[1:])]
METRICS = ['position', 'r', 't', 'n', 'velocity']
MODEL_COLUMNS = {
    'direct': ['direct_position_error_norm_m', 'direct_error_r_m', 'direct_error_t_m',
               'direct_error_n_m', 'direct_velocity_error_norm_m_s'],
    'ekf_prior': ['position_error_norm_m', 'error_r_m', 'error_t_m', 'error_n_m', 'velocity_error_norm_m_s'],
    'dsgp4': ['sgp4_position_error_norm_m', 'sgp4_error_r_m', 'sgp4_error_t_m', 'sgp4_error_n_m',
              'sgp4_velocity_error_norm_m_s'],
}
COLORS = {'direct': '#1678b6', 'ekf_prior': '#dc6231', 'dsgp4': '#389554'}
# This limit applies only to a redundant dense-solve audit, never to the filter.
DENSE_AUDIT_CONDITION_LIMIT = 1e8


def vectors(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[[f'{name}_state_{i}_si' for i in range(6)]].to_numpy(float)


def matrices(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[[f'{name}_{i}_{j}_si' for i in range(6) for j in range(6)]].to_numpy(float).reshape(-1, 6, 6)


def rotations(states: np.ndarray) -> np.ndarray:
    """Return batch rotations with reference RTN axes in rows."""
    radial = states[:, :3] / np.linalg.norm(states[:, :3], axis=1)[:, None]
    normal = np.cross(states[:, :3], states[:, 3:])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return np.stack([radial, np.cross(normal, radial), normal], axis=1)


def statistics(values: np.ndarray) -> dict:
    """Signed bias and absolute error quantiles; SI units retained."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'n': 0}
    return {'n': len(values), 'median_abs': float(np.median(np.abs(values))),
            'p95_abs': float(np.quantile(np.abs(values), .95)),
            'rmse': float(np.sqrt(np.mean(values**2))), 'mean_signed': float(np.mean(values)),
            'median_signed': float(np.median(values)), 'max_abs': float(np.max(np.abs(values)))}


def aggregate(frame: pd.DataFrame, models: tuple[str, ...], by: str | None = None) -> pd.DataFrame:
    rows = []
    groups = frame.groupby(by, observed=True) if by else [('all', frame)]
    for group_id, group in groups:
        for model in models:
            for metric, column in zip(METRICS, MODEL_COLUMNS[model]):
                row = {'group': str(group_id), 'model': model, 'metric': metric,
                       'objects': group.norad_id.nunique(), 'segments': group.segment_id.nunique(),
                       'unit': 'm/s' if metric == 'velocity' else 'm', **statistics(group[column])}
                if by == 'horizon_bin':
                    row['horizon_median_h'] = float(group.horizon_seconds.median()/3600)
                rows.append(row)
    return pd.DataFrame(rows)


def plot_horizons(summary: pd.DataFrame, target: Path, models: tuple[str, ...], title: str) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
    titles = ['Position norm', 'Radial |R|', 'Transverse |T|', 'Normal |N|', 'Velocity norm']
    for ax, metric, label in zip(axes.flat, METRICS, titles):
        for model in models:
            table = summary.loc[(summary.model == model) & (summary.metric == metric)]
            ax.plot(table.horizon_median_h, table.median_abs, 'o-', color=COLORS[model], label=f'{model}: median')
            ax.plot(table.horizon_median_h, table.p95_abs, '--', color=COLORS[model], alpha=.75, label=f'{model}: P95')
        ax.set(xscale='log', yscale='log', xlabel='Forecast horizon [h]',
               ylabel='Error [m/s]' if metric == 'velocity' else 'Error [m]', title=label)
        ax.grid(True, which='both', alpha=.2)
    axes.flat[0].legend(fontsize=8)
    counts = summary.loc[(summary.model == models[0]) & (summary.metric == 'position')]
    axes.flat[5].bar(np.arange(len(counts)), counts.n, color='#666666')
    axes.flat[5].set_xticks(np.arange(len(counts)), counts.group, rotation=45)
    axes.flat[5].set(xlabel='Horizon bin [h]', ylabel='Identical pairs', title='Coverage (partial run)')
    fig.suptitle(title)
    fig.savefig(target, dpi=160)
    plt.close(fig)


def audit_update(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Independently reconstruct H=I QR update, gains and measurement covariance.

    R is reconstructed from stored effective endpoint sigmas in the reference
    RTN frame. No dense covariance inverse/pseudoinverse, jitter or fitting.
    """
    data = frame.loc[frame.ekf_status.eq('ok')].copy()
    x, z, actual = vectors(data, 'predicted'), vectors(data, 'reference'), vectors(data, 'posterior')
    rotation = rotations(z)
    prior_root = matrices(data, 'predicted_covariance_root')
    measurement = np.zeros_like(prior_root)
    for offset, kind in ((0, 'position'), (3, 'velocity')):
        sigmas = data[[f'reference_{kind}_sigma_{a}_effective_si' for a in 'uvw']].to_numpy(float)
        measurement[:, offset:offset+3, offset:offset+3] = np.einsum('nki,nk,nkj->nij', rotation, sigmas**2, rotation)
    lr = np.linalg.cholesky(measurement)
    joint = np.concatenate([np.concatenate([lr, prior_root], axis=2),
                            np.concatenate([np.zeros_like(lr), prior_root], axis=2)], axis=1)
    _, upper = np.linalg.qr(joint.transpose(0, 2, 1))
    signs = np.where(np.diagonal(upper, axis1=1, axis2=2) < 0, -1., 1.)
    lower = (upper * signs[:, :, None]).transpose(0, 2, 1)
    innovation = z - x
    white = np.linalg.solve(lower[:, :6, :6], innovation[..., None])[..., 0]
    reconstructed = x + np.einsum('nij,nj->ni', lower[:, 6:, :6], white)
    gain = np.linalg.solve(lower[:, :6, :6].transpose(0, 2, 1),
                           lower[:, 6:, :6].transpose(0, 2, 1)).transpose(0, 2, 1)
    post_difference = actual - z
    for part, columns in (('position', slice(0, 3)), ('velocity', slice(3, 6))):
        data[f'posterior_{part}_error'] = np.linalg.norm(post_difference[:, columns], axis=1)
        data[f'correction_{part}_norm'] = np.linalg.norm(actual[:, columns] - x[:, columns], axis=1)
        prior_error = np.linalg.norm(innovation[:, columns], axis=1)
        data[f'posterior_to_prior_{part}_ratio'] = data[f'posterior_{part}_error']/prior_error
        data[f'correction_to_innovation_{part}_ratio'] = data[f'correction_{part}_norm']/prior_error
        block = gain[:, columns, columns]
        krtn = rotation @ block @ rotation.transpose(0, 2, 1)
        for i, axis in enumerate('rtn'):
            data[f'gain_{part}_{axis}_diagonal'] = krtn[:, i, i]
    data['gain_trace'] = np.trace(gain, axis1=1, axis2=2)
    data['nis_recomputed'] = np.sum(white**2, axis=1)
    # Position error / predicted component sigma, not innovation sigma (different tests).
    for axis in 'rtn':
        data[f'prior_abs_error_over_sigma_{axis}'] = np.abs(data[f'error_{axis}_m'])/data[f'sigma_{axis}_m']
        index = 'rtn'.index(axis)
        innovation_sigma = np.linalg.norm(rotation @ lower[:, :3, :6], axis=2)[:, index]
        data[f'innovation_sigma_{axis}_m'] = innovation_sigma
        data[f'innovation_abs_over_sigma_{axis}'] = np.abs(data[f'error_{axis}_m'])/innovation_sigma
    data['position_improvement_vs_direct'] = data.position_error_norm_m < data.direct_position_error_norm_m
    data['velocity_improvement_vs_direct'] = data.velocity_error_norm_m_s < data.direct_velocity_error_norm_m_s
    data['posterior_position_improved'] = data.posterior_position_error < data.position_error_norm_m
    data['posterior_velocity_improved'] = data.posterior_velocity_error < data.velocity_error_norm_m_s
    # Check gain application and NIS against committed data, not propagation/STM correctness.
    checks = {
        'posterior_reconstruction_position_max_m': float(np.max(np.linalg.norm(reconstructed[:, :3]-actual[:, :3], axis=1))),
        'posterior_reconstruction_velocity_max_m_s': float(np.max(np.linalg.norm(reconstructed[:, 3:]-actual[:, 3:], axis=1))),
        'nis_relative_error_max': float(np.max(np.abs(data.nis_recomputed-data.innovation_nis)/(1+data.innovation_nis))),
        'innovation_export_max_abs_si': float(np.max(np.abs(innovation-vectors(data, 'innovation')))),
        'prior_roots_positive_diagonal': bool((np.diagonal(prior_root, axis1=1, axis2=2)>0).all()),
    }
    for stored, calc in [('innovation_covariance_root', lower[:, :6, :6]), ('posterior_covariance_root', lower[:, 6:, 6:])]:
        ref = matrices(data, stored)
        checks[stored+'_relative_error_max'] = float(np.max(np.linalg.norm(calc-ref, axis=(1,2))/np.linalg.norm(ref, axis=(1,2))))
    # A distinct calculation of K=P(P+R)^-1 checks the QR block formula.
    # Normalize each state component by its measurement standard deviation;
    # restrict the audit to systems that a dense solve can resolve safely.
    prior = prior_root @ prior_root.transpose(0,2,1)
    scale = np.sqrt(np.diagonal(measurement,axis1=1,axis2=2))
    units = scale[:,:,None]*scale[:,None,:]
    pn, sn = prior/units, (prior+measurement)/units
    eligible = np.linalg.cond(sn) < DENSE_AUDIT_CONDITION_LIMIT
    kg = np.linalg.solve(sn[eligible],pn[eligible].transpose(0,2,1)).transpose(0,2,1)
    conventional = x[eligible] + scale[eligible]*np.einsum('nij,nj->ni',kg,innovation[eligible]/scale[eligible])
    checks.update(dense_kalman_audit_pairs=int(eligible.sum()),
        dense_audit_dimensionless_condition_limit=DENSE_AUDIT_CONDITION_LIMIT,
        dense_posterior_position_difference_max_m=float(np.max(np.linalg.norm(conventional[:,:3]-actual[eligible,:3],axis=1))),
        dense_posterior_velocity_difference_max_m_s=float(np.max(np.linalg.norm(conventional[:,3:]-actual[eligible,3:],axis=1))))
    return data, checks


def markdown_table(frame: pd.DataFrame) -> str:
    """Write Markdown without an optional tabulate dependency."""
    def value(item: object) -> str:
        return f'{item:.6g}' if isinstance(item, (float, np.floating)) else str(item)
    return '\n'.join(['| '+' | '.join(frame.columns)+' |', '| '+' | '.join(['---']*len(frame.columns))+' |',
                      *['| '+' | '.join(value(v) for v in row)+' |' for row in frame.itertuples(index=False, name=None)]])


def analyze(source: Path, results_root: Path, data_root: Path) -> Path:
    """Snapshot a verified committed generation; never change the source run."""
    source = source.resolve()
    commit = json.loads((source/'checkpoint.json').read_text('utf-8'))
    generation = source/'checkpoints'/commit['generation']
    if generation.resolve().parent != (source/'checkpoints').resolve() or commit['format'] != 4:
        raise ValueError('Unsafe or unsupported checkpoint')
    assert file_sha256(generation/'state.json') == commit['state_sha256'], 'Damaged state hash'
    state = json.loads((generation/'state.json').read_text('utf-8'))
    run = json.loads((source/'run.json').read_text('utf-8'))
    assert state['fingerprint'] == run['config_key'], 'Run/checkpoint identity mismatch'
    for name, digest in state['tables_sha256'].items():
        assert file_sha256(generation/name) == digest, f'Damaged table: {name}'
    sample = str(run['fingerprint']['sample'])
    manifest = data_manifest(data_root, sample)
    assert manifest == run['fingerprint']['input_manifest'], 'Different dataset version'
    data = pd.read_parquet(generation/'pairs.parquet').sort_values('pair_index').reset_index(drop=True)
    assert not data.pair_id.duplicated().any()
    assert data.pair_id.tolist() == run['fingerprint']['selected_pair_ids'][:state['next_index']]
    assert len(data) == state['next_index']
    observations = pd.read_parquet(data_root/f'validation_{sample}_observations.parquet').set_index('observation_id')
    complete_plan = pd.read_parquet(data_root/f'validation_{sample}_pairs.parquet').set_index('pair_id')
    plan = complete_plan.loc[data.pair_id]
    for block, ids in [('raw_initial', data.initial_observation_id), ('reference', data.reference_observation_id)]:
        values = observations.loc[ids, list(STATE_COLUMNS)].to_numpy(float)*1000
        assert np.array_equal(values, vectors(data, block)), 'Wrong raw endpoint/state/units'
    assert np.array_equal(plan.horizon_s.to_numpy(), data.horizon_seconds.to_numpy())
    assert np.array_equal(plan.start_observation_id.to_numpy(), data.initial_observation_id.to_numpy())
    assert np.array_equal(plan.end_observation_id.to_numpy(), data.reference_observation_id.to_numpy())
    data['horizon_bin'] = pd.cut(data.horizon_seconds/3600, BINS_H, labels=LABELS, right=True, include_lowest=True)
    data['chain_step'] = data.groupby(['norad_id','segment_id']).cumcount()+1
    data['chain_age_days'] = (pd.to_datetime(data.epoch_utc, utc=True) -
        pd.to_datetime(data.epoch_utc, utc=True).groupby([data.norad_id,data.segment_id]).transform('min')).dt.total_seconds()/86400
    audit, checks = audit_update(data)
    previous = data.shift(1)
    linked = (data.ekf_status.eq('ok') & previous.ekf_status.eq('ok') & ~data.ekf_reset &
              data.segment_id.eq(previous.segment_id) & data.initial_observation_id.eq(previous.reference_observation_id))
    checks['causally_linked_pairs'] = int(linked.sum())
    checks['next_initial_minus_previous_posterior_max_abs_si'] = float(np.max(np.abs(
        vectors(data.loc[linked], 'initial') - vectors(previous.loc[linked], 'posterior'))))
    for model, block in [('direct','direct'), ('ekf_prior','predicted')]:
        good = data if model == 'direct' else data.loc[data.ekf_status.eq('ok')]
        error = vectors(good, block)[:, :3] - vectors(good, 'reference')[:, :3]
        rt_error = np.einsum('nij,nj->ni',rotations(vectors(good, 'reference')),error)
        columns = MODEL_COLUMNS[model][1:4]
        checks[model+'_rtn_reconstruction_max_abs_m'] = float(np.max(np.abs(rt_error-good[columns].to_numpy(float))))
    code_digest = file_sha256(Path(__file__))
    analysis_runtime = {'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}
    identity = {'source_config_key': run['config_key'], 'checkpoint': commit, 'analysis_code_sha256': code_digest,
                'bins_h': BINS_H, 'data_manifest_sha256': manifest['local_manifest_sha256'], 'analysis_runtime':analysis_runtime}
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    output = (results_root/f'validation_{sample}_partial_{key}').resolve()
    if output == source or source in output.parents:
        raise ValueError('Analysis must not write inside the source run')
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output/'source_snapshot'; snapshot.mkdir(exist_ok=True)
    for name in ('pairs.parquet','skipped.parquet','state.json'):
        shutil.copy2(generation/name, snapshot/name)
    for name in ('run.json','checkpoint.json','failure.json'):
        if (source/name).exists():
            shutil.copy2(source/name, snapshot/name)
    # One immutable snapshot, including the hashes, allows later source resume.
    assert json.loads((source/'checkpoint.json').read_text('utf-8')) == commit, 'Checkpoint changed during analysis'
    audit.to_parquet(output/'ekf_diagnostics.parquet',index=False)
    coverage = data.groupby('norad_id').agg(pairs=('pair_id','size'), segments=('segment_id','nunique'),
                                          min_h=('horizon_seconds','min'),max_h=('horizon_seconds','max'))
    coverage[['min_h','max_h']] /= 3600
    coverage['planned_pairs'] = complete_plan.groupby('norad_id').size()
    coverage['processed_fraction'] = coverage.pairs/coverage.planned_pairs
    coverage['ekf_updates'] = data.ekf_status.eq('ok').groupby(data.norad_id).sum()
    coverage.to_csv(output/'coverage_by_object.csv')
    paired = data.loc[data.ekf_status.eq('ok')]
    triple = paired.loc[paired.sgp4_status.eq('ok')] if 'sgp4_status' in paired else pd.DataFrame()
    summary = aggregate(paired,('direct','ekf_prior'))
    horizon = aggregate(paired,('direct','ekf_prior'),'horizon_bin')
    summary.to_csv(output/'matched_overall.csv',index=False)
    horizon.to_csv(output/'matched_horizon.csv',index=False)
    aggregate(data,('direct',),'horizon_bin').to_csv(output/'direct_all_horizon.csv',index=False)
    aggregate(paired,('direct','ekf_prior'),'norad_id').to_csv(output/'matched_by_object.csv',index=False)
    aggregate(audit.assign(step_band=pd.cut(audit.chain_step,[0,5,20,100,300,1000,100000])),
              ('direct','ekf_prior'),'step_band').to_csv(output/'chain_step_summary.csv',index=False)
    # Equal-object weighting reveals sensitivity to long/densely sampled chains.
    objects = paired.groupby(['horizon_bin','norad_id'],observed=True)[MODEL_COLUMNS['direct']+MODEL_COLUMNS['ekf_prior']].median()
    objects.reset_index().groupby('horizon_bin',observed=True).median(numeric_only=True).drop(columns='norad_id').to_csv(output/'equal_object_horizon.csv')
    plot_horizons(horizon,output/'errors_vs_horizon.png',('direct','ekf_prior'),
                  f'Partial {sample}-object experiment: identical {len(paired):,} pairs, EKF before update')
    # The norm of velocity-vector error differs from error of scalar speed.
    speed_rows=[]
    speed_frame=paired.copy()
    reference_speed=np.linalg.norm(vectors(speed_frame,'reference')[:,3:],axis=1)
    for model, block in [('direct','direct'),('ekf_prior','predicted')]:
        speed_frame[model+'_speed_difference_m_s']=np.linalg.norm(vectors(speed_frame,block)[:,3:],axis=1)-reference_speed
    for label, group in [('all',speed_frame),*speed_frame.groupby('horizon_bin',observed=True)]:
        for model in ('direct','ekf_prior'):
            for definition,column in [('vector_difference_norm',MODEL_COLUMNS[model][-1]),
                                      ('speed_magnitude_difference',model+'_speed_difference_m_s')]:
                speed_rows.append({'group':str(label),'model':model,'definition':definition,
                    'horizon_median_h':float(group.horizon_seconds.median()/3600),
                    'unit':'m/s',**statistics(group[column])})
    speeds=pd.DataFrame(speed_rows);speeds.to_csv(output/'speed_definitions_horizon.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,definition in zip(axes,['vector_difference_norm','speed_magnitude_difference']):
        for model in ('direct','ekf_prior'):
            table=speeds.loc[(speeds.group!='all')&(speeds.model==model)&(speeds.definition==definition)]
            ax.plot(table.horizon_median_h,table.median_abs,'o-',color=COLORS[model],label=model+' median')
            ax.plot(table.horizon_median_h,table.p95_abs,'--',color=COLORS[model],label=model+' P95')
        ax.set(xscale='log',yscale='log',title=definition.replace('_',' '),xlabel='Forecast horizon [h]',ylabel='Error [m/s]')
        ax.grid(True,which='both',alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'speed_error_definitions.png',dpi=160);plt.close(fig)
    if len(triple):
        table = aggregate(triple,('direct','ekf_prior','dsgp4'),'horizon_bin')
        table.to_csv(output/'three_model_matched_horizon.csv',index=False)
        aggregate(triple,('direct','ekf_prior','dsgp4')).to_csv(output/'three_model_matched_overall.csv',index=False)
        plot_horizons(table,output/'three_model_errors_vs_horizon.png',('direct','ekf_prior','dsgp4'),
                      f'All three models: identical {len(triple):,} pairs (old dSGP4 fit policy)')
    # Correlation is descriptive: different objects/chains occur at different horizons.
    correlations=[]
    for label, group in [('all',paired), *paired.groupby('norad_id')]:
        for model in ('direct','ekf_prior'):
            for metric, column in zip(METRICS,MODEL_COLUMNS[model]):
                correlations.append({'group':str(label),'model':model,'metric':metric,'n':len(group),
                    'spearman_horizon_abs_error':float(spearmanr(group.horizon_seconds,np.abs(group[column])).statistic)})
    pd.DataFrame(correlations).to_csv(output/'horizon_correlations.csv',index=False)
    # Gain diagonals are directional responses, not six independent scalar weights.
    diagnostics=[]
    for label, group in [('all',audit), *audit.groupby('norad_id')]:
        diagnostics.append({'norad_id':label,'pairs':len(group),
            'prior_better_position_fraction':float(group.position_improvement_vs_direct.mean()),
            'prior_better_velocity_fraction':float(group.velocity_improvement_vs_direct.mean()),
            'posterior_improved_position_fraction':float(group.posterior_position_improved.mean()),
            'posterior_improved_velocity_fraction':float(group.posterior_velocity_improved.mean()),
            'posterior_position_median_m':float(group.posterior_position_error.median()),
            'posterior_velocity_median_m_s':float(group.posterior_velocity_error.median()),
            'posterior_to_prior_position_median':float(group.posterior_to_prior_position_ratio.median()),
            'correction_to_innovation_position_median':float(group.correction_to_innovation_position_ratio.median()),
            'nis_median':float(group.innovation_nis.median()),
            'nis_above_chi2_6_95_fraction':float((group.innovation_nis>chi2.ppf(.95,6)).mean()),
            **{f'prior_within_3sigma_{axis}_fraction':float((group[f'prior_abs_error_over_sigma_{axis}']<=3).mean()) for axis in 'rtn'},
            **{f'innovation_within_3sigma_{axis}_fraction':float((group[f'innovation_abs_over_sigma_{axis}']<=3).mean()) for axis in 'rtn'},
            **{f'gain_{kind}_{axis}_median':float(group[f'gain_{kind}_{axis}_diagonal'].median()) for kind in ('position','velocity') for axis in 'rtn'}})
    diag=pd.DataFrame(diagnostics); diag.to_csv(output/'ekf_update_summary.csv',index=False)
    calibration=audit.groupby('horizon_bin',observed=True).agg(n=('pair_id','size'),nis_median=('innovation_nis','median'),
        posterior_to_prior_position_median=('posterior_to_prior_position_ratio','median'),
        sigma_r_median=('sigma_r_m','median'),sigma_t_median=('sigma_t_m','median'),sigma_n_median=('sigma_n_m','median'))
    calibration.to_csv(output/'calibration_vs_horizon.csv')
    audit.groupby(['norad_id','segment_id']).agg(pairs=('pair_id','size'),
        age_max_days=('chain_age_days','max'),prior_pos_median_m=('position_error_norm_m','median'),
        prior_pos_max_m=('position_error_norm_m','max'),nis_median=('innovation_nis','median'),
        correction_fraction_median=('correction_to_innovation_position_ratio','median')).to_csv(output/'chains.csv')
    age_table = audit.groupby(pd.cut(audit.chain_step,[0,5,20,100,300,1000,100000]),observed=True).agg(
        n=('pair_id','size'),objects=('norad_id','nunique'),ekf_position_median_m=('position_error_norm_m','median'),
        direct_position_median_m=('direct_position_error_norm_m','median'),
        sigma_t_median_m=('sigma_t_m','median'),gain_t_median=('gain_position_t_diagonal','median'))
    age_table.to_csv(output/'chain_age_and_gain.csv')
    fixed = audit.loc[audit.horizon_seconds.gt(2*3600) & audit.horizon_seconds.le(4*3600)]
    fixed.groupby(pd.cut(fixed.chain_step,[0,5,20,100,300,1000,100000]),observed=True).agg(
        n=('pair_id','size'),objects=('norad_id','nunique'),ekf_position_median_m=('position_error_norm_m','median'),
        direct_position_median_m=('direct_position_error_norm_m','median'),
        sigma_t_median_m=('sigma_t_m','median'),gain_t_median=('gain_position_t_diagonal','median')).to_csv(output/'chain_age_horizon_2_4h.csv')
    sources=[]
    for side in ('initial','reference'):
        for kind in ('position','velocity'):
            for axis in 'uvw':
                for provenance,count in data[f'{side}_{kind}_sigma_{axis}_source'].value_counts().items():
                    sources.append({'side':side,'kind':kind,'axis':axis,'source':provenance,'pairs':int(count)})
    pd.DataFrame(sources).to_csv(output/'sigma_provenance.csv',index=False)
    data.loc[data.ekf_status.ne('ok'),['pair_id','pair_index','norad_id','segment_id','ekf_status','ekf_reason_code']].to_csv(output/'ekf_unavailable.csv',index=False)
    top=audit.nlargest(20,'position_error_norm_m')
    top[['pair_id','pair_index','norad_id','segment_id','horizon_seconds','chain_step','position_error_norm_m',
         'direct_position_error_norm_m','velocity_error_norm_m_s','innovation_nis','posterior_position_error']].to_csv(output/'worst_prior_pairs.csv',index=False)
    fig, axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    calibration.nis_median.plot(ax=axes[0,0],marker='o',logy=True)
    axes[0,0].axhline(chi2.ppf(.95,6),color='red',ls='--',label='Chi-square(6), 95% (assumed model)')
    axes[0,0].set(title='Median prior NIS',xlabel='Horizon bin [h]');axes[0,0].legend(fontsize=8)
    calibration[['sigma_r_median','sigma_t_median','sigma_n_median']].plot(ax=axes[0,1],marker='o',logy=True)
    axes[0,1].set(title='Median predicted position sigma',ylabel='Sigma [m]',xlabel='Horizon bin [h]')
    calibration.posterior_to_prior_position_median.plot(ax=axes[1,0],marker='o')
    axes[1,0].set(title='Residual after update / prior innovation',ylabel='Position norm ratio',xlabel='Horizon bin [h]')
    for axis in 'rtn':
        fraction=audit.groupby('horizon_bin',observed=True)[f'innovation_abs_over_sigma_{axis}'].apply(lambda s:(s<=3).mean())
        axes[1,1].plot(np.arange(len(fraction)),fraction,marker='o',label=axis.upper())
    axes[1,1].set_xticks(np.arange(len(calibration)),calibration.index.astype(str),rotation=45)
    axes[1,1].set(title='Innovation within 3-sigma of P_prior + R',ylim=(0,1),xlabel='Horizon bin [h]');axes[1,1].legend()
    fig.suptitle('EKF consistency: partial run, Q=0, disclosed velocity sigma fallback')
    fig.savefig(output/'ekf_update_diagnostics.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,11),constrained_layout=True)
    for row,norad in enumerate((11,2435,2674)):
        obj=data.loc[data.norad_id.eq(norad)]
        for segment,g in obj.groupby('segment_id'):
            axes[row,0].plot(g.chain_age_days,g.direct_position_error_norm_m,color=COLORS['direct'],alpha=.7)
            axes[row,0].plot(g.chain_age_days,g.position_error_norm_m,color=COLORS['ekf_prior'],alpha=.7)
            gg=audit.loc[audit.segment_id.eq(segment)]
            axes[row,1].plot(gg.chain_age_days,gg.correction_to_innovation_position_ratio,color='#7d48a3',alpha=.7)
        axes[row,0].set(yscale='log',title=f'NORAD {norad}: blue direct, orange EKF prior',ylabel='Position error [m]',xlabel='Age within segment [days]')
        axes[row,1].set(yscale='log',title=f'NORAD {norad}: correction / innovation',ylabel='Position norm ratio',xlabel='Age within segment [days]')
        axes[row,0].grid(alpha=.2);axes[row,1].grid(alpha=.2)
    fig.savefig(output/'ekf_chain_evolution.png',dpi=160);plt.close(fig)
    details={'format':'partial-checkpoint-analysis-v1',**identity,'source':str(source),'source_status':run['status'],
        'processed_pairs':len(data),'planned_pairs':len(run['fingerprint']['selected_pair_ids']),
        'objects_processed':int(data.norad_id.nunique()),'segments_processed':int(data.segment_id.nunique()),
        'ekf_updates':len(audit),'ekf_status_counts':data.ekf_status.value_counts().to_dict(),
        'three_model_matched_pairs':len(triple),'sigma_complete_pairs':int(data.sigma_complete.sum()),
        'sigma_unmodified_pairs':int(data.sigma_unmodified.sum()),'update_checks':checks,
        'chi_square_6_95':float(chi2.ppf(.95,6)),
        'limitations':['partial ordered prefix, not all 100 objects','end VCM is not independent truth',
                       'no independent validation of each STM here','posterior uses end VCM; it is not forecast accuracy',
                       'correlated chained pairs; no independent-sample p-values','covariance inputs include disclosed fallback',
                       'old jointly computed dSGP4 fit policy, no retrospective refit'],
        'source_snapshot_sha256':{p.name:file_sha256(p) for p in snapshot.iterdir() if p.is_file()}}
    (output/'analysis.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    compact=horizon.loc[horizon.metric.eq('position'),['group','model','n','objects','median_abs','p95_abs']]
    diagnostic_table = diag.loc[diag.norad_id.eq('all')].iloc[0].rename_axis('metric').reset_index(name='value')
    report=(f'# Частичный эксперимент 100 КА: анализ горизонта и EKF\n\n'
        f'Сохранено {len(data)} из {details["planned_pairs"]} пар; {details["objects_processed"]} КА, '
        f'{details["segments_processed"]} участков. Статус исходного запуска: {run["status"]}. '
        f'Это префикс, упорядоченный по КА, а не репрезентативная выборка всех 100 КА.\n\n'
        '**Вывод:** прямой Orekit из свежего VCM существенно лучше причинного прогноза EKF. '
        'Формула обновления численно верна, но ковариационная модель не согласуется с накопленными ошибками: '
        'фильтр слишком уверен в prior и слабо корректирует его по следующим VCM.\n\n'
        'Ошибки — различия с конечным VCM: R радиальное, T касательное, N нормаль к плоскости орбиты. '
        'Нормы положения/скорости — нормы разности векторов, не разности их модулей. '
        'Для скорости дополнительно сохранён abs(norm(v_pred)-norm(v_VCM)) в speed_definitions_horizon.csv. '
        'Главное сравнение использует одинаковые пары с пригодным prior EKF. '
        'Прогноз EKF измерен до обновления; posterior использует конечное наблюдение и не является прогнозом.\n\n'
        '## Одинаковые пары: все горизонты\n\n'+markdown_table(summary)+'\n\n'
        '## Положение по горизонтам, м\n\n'+markdown_table(compact)+'\n\n'
        'Полные RTN/скоростные агрегаты (м и м/с), P95, RMSE, signed bias, численность КА: matched_horizon.csv. '
        'equal_object_horizon.csv даёт медиану объектных медиан вместо веса по числу пар. '
        'Пустые интервалы не интерполируются. Длинные горизонты имеют малую численность.\n\n'
        'Нормы ошибки вектора скорости и разности модулей скоростей на одинаковых парах:\n\n'
        +markdown_table(speeds.loc[speeds.group.eq('all'),['model','definition','n','median_abs','p95_abs','unit']])+'\n\n'
        '## Проверка обновления\n\n'+markdown_table(diagnostic_table)+'\n\n'
        'Независимое восстановление R по сохранённым σ и QR-обновления:\n\n'
        '```json\n'+json.dumps(checks,indent=2)+'\n```\n\n'
        'Численная формула обновления воспроизводит запись. Это не проверяет точность сил/STM, '
        'правильность исходных σ и применимость локальной линеаризации на расходящейся цепочке. '
        'Gain-диагонали RTN описывают отклик по одному направлению при нулевых остальных компонентах; '
        'это не независимые проценты смешивания, поскольку есть связи положения и скорости.\n\n'
        'NIS = innovation.T inv(P_prior+R) innovation, 6 компонент. '
        'Порог chi-square(6) 95% — условный диагностический ориентир при гауссовой модели, '
        'не независимый статистический тест этих коррелированных VCM. '
        'Ошибки prior/sigma также включают ошибку конечного VCM; это не NEES относительно истины.\n\n'
        '## Возраст цепочки, уверенность и отклик на измерение\n\n'
        +markdown_table(age_table.reset_index())+'\n\n'
        'chain_step — номер пары внутри пассивного участка, не горизонт одного прогноза. '
        'Эти группы имеют различный состав КА/участков, поэтому это описательная зависимость. '
        'chain_age_horizon_2_4h.csv показывает ту же диагностику только при горизонте (2,4] часа. '
        'При ограничении горизонта ухудшение с возрастом цепочки сохраняется, '
        'но возраст не отделён экспериментально от всех прочих факторов.\n\n'
        '## Интерпретация и ограничения\n\n'
        'EKF снижает остаток после обновления в большинстве пар, но causal prior обычно существенно хуже '
        'прямого Orekit из свежего VCM. Малый posterior-остаток сам по себе не доказывает хорошего следующего прогноза. '
        'Малые заявленные σ на фоне крупных инноваций и слабой коррекции означают несогласованность ковариационной модели. '
        'Q=0, отсутствие модели неопределённости сил, fallback скорости и неизвестные корреляции VCM '
        'дают возможные причины избыточной уверенности. Причинный вклад каждой из них здесь не установлен. '
        'Для сильно расходящихся цепочек нужно отдельно проверить STM/линеаризацию; новая Q не исследована.\n\n'
        'Все обработанные пары используют fallback хотя бы одной компоненты σ; '
        'реальные и fallback компоненты перечислены в sigma_provenance.csv. '
        'Ни одной полностью реальной немодифицированной 6D-ковариации здесь нет. '
        'Повторяющиеся наблюдения соседних пар и зависимость от возраста цепочки не позволяют '
        'приписать все изменения ошибок одному горизонту прогноза.\n\n'
        '## Рисунки\n\n'
        '![Горизонты](errors_vs_horizon.png)\n\n![Согласованность EKF](ekf_update_diagnostics.png)\n\n'
        '![Возраст цепочки](ekf_chain_evolution.png)\n\n'
        'Исходный run.json, checkpoint и таблицы скопированы без изменений в source_snapshot; '
        'SHA-256, исходная конфигурация и версия кода анализа зафиксированы в analysis.json. '
        'Пропагация не запускалась; исходные результаты и данные не изменялись.\n')
    (output/'report.md').write_text(report,encoding='utf-8')
    print(json.dumps({'output':str(output),'coverage':{k:details[k] for k in ['processed_pairs','objects_processed','segments_processed','ekf_updates']},'checks':checks},ensure_ascii=False,indent=2))
    return output


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--results-root',type=Path,default=Path('results/orekit_vcm/checkpoint_analysis'))
    parser.add_argument('--data-root',type=Path,default=Path('data/vcm/orekit_ekf_v2'))
    args=parser.parse_args()
    analyze(**vars(args))


if __name__ == '__main__':
    main()
