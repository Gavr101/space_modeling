"""Audited historical B*: prior unambiguous TLE, never a numerical fallback."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import file_sha256

BSTAR_POLICY = {'units': 'earth_radii^-1', 'maximum_age_hours': 120,
    'selection': 'latest finite unambiguous TLE epoch <= initial VCM epoch',
    'conflicting_epoch': 'reject entire epoch; use previous eligible epoch',
    'equal_values': 'smallest canonical record SHA-256', 'constant_on_pair': True,
    'publication_date': 'unavailable in mirror; epoch-only retrospective selection',
    'zero_and_negative': 'accept source values', 'fallback': 'none',
    'parameter_uncertainty': 'not estimated'}

def record_identity(row: dict, source_sha256: str) -> str:
    """Hash a complete mirror row with its source, independent of row order."""
    fields = {}
    for name, value in row.items():
        if isinstance(value, pd.Timestamp):
            fields[name] = value.isoformat()
        elif isinstance(value, (float, np.floating)):
            fields[name] = float(value).hex()
        elif isinstance(value, (int, np.integer)):
            fields[name] = int(value)
        else:
            fields[name] = None if value is None else str(value)
    return hashlib.sha256(json.dumps({'source_sha256': source_sha256, 'fields': fields},
                                    sort_keys=True).encode()).hexdigest()

def _utc(series: pd.Series) -> None:
    if not isinstance(series.dtype, pd.DatetimeTZDtype) or str(series.dt.tz) != 'UTC' or series.isna().any():
        raise ValueError('B* selection requires finite explicit UTC epochs')

def select_bstar(observations: pd.DataFrame, history: pd.DataFrame,
                 maximum_age_hours: float = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select before each VCM; discard conflicting/nonfinite epochs as a whole.

    The mirror has no publication time. Neither interpolation nor VCM endpoint
    information is used. Rejection metadata discloses use of an earlier TLE.
    """
    if not np.isfinite(maximum_age_hours) or maximum_age_hours <= 0:
        raise ValueError('B* maximum age must be finite and positive')
    obs = observations[['observation_id', 'norad_id', 'epoch_utc']].copy()
    if obs.observation_id.duplicated().any() or history.record_id.duplicated().any():
        raise ValueError('Duplicate VCM/B* record identity')
    _utc(obs.epoch_utc); _utc(history.epoch)
    obs['epoch_utc'] = obs.epoch_utc.dt.as_unit('ns')
    obs['norad_id'] = obs.norad_id.astype('int64')
    tles = history.copy()
    tles['epoch'] = tles.epoch.dt.as_unit('ns')
    tles['norad_id'] = tles.norad_id.astype('int64')
    grouped = tles.groupby(['norad_id', 'epoch'], sort=True)
    epochs = grouped.agg(record_count=('bstar', 'size'), distinct_values=('bstar', lambda x: x.nunique(dropna=False)),
                         finite=('bstar', lambda x: np.isfinite(x.to_numpy(float)).all())).reset_index()
    bad = epochs.loc[~epochs.finite | epochs.distinct_values.gt(1)].copy()
    bad['reason_code'] = np.where(~bad.finite, 'bstar_nonfinite', 'bstar_conflicting_epoch')
    bad = bad.drop(columns='finite')
    rejected_index = pd.MultiIndex.from_frame(bad[['norad_id', 'epoch']])
    usable = tles.loc[~pd.MultiIndex.from_frame(tles[['norad_id', 'epoch']]).isin(rejected_index)]
    usable = usable.sort_values(['norad_id', 'epoch', 'record_id'], kind='stable').drop_duplicates(['norad_id', 'epoch'])
    right = usable[['norad_id', 'epoch', 'bstar', 'record_id', 'source_file', 'source_file_sha256']].rename(columns={
        'epoch': 'bstar_epoch_utc', 'bstar': 'bstar_per_earth_radius', 'record_id': 'bstar_record_id',
        'source_file': 'bstar_source_file', 'source_file_sha256': 'bstar_source_file_sha256'})
    # merge_asof needs its time keys globally sorted even when matching by NORAD.
    selected = pd.merge_asof(obs.sort_values('epoch_utc'), right.sort_values('bstar_epoch_utc'),
        left_on='epoch_utc', right_on='bstar_epoch_utc', by='norad_id', direction='backward')
    selected['bstar_age_seconds'] = (selected.epoch_utc - selected.bstar_epoch_utc).dt.total_seconds()
    available = selected.bstar_epoch_utc.notna() & selected.bstar_age_seconds.le(maximum_age_hours * 3600)
    selected['bstar_status'] = np.where(available, 'available', 'input_unavailable')
    selected['bstar_reason_code'] = np.where(available, '', np.where(selected.bstar_epoch_utc.isna(),
        'bstar_no_prior_eligible_tle', 'bstar_stale_tle'))
    selected['bstar_rejected_epochs_since_selected'] = 0
    for norad, group in selected.groupby('norad_id', sort=False):
        rejected = bad.loc[bad.norad_id.eq(norad), 'epoch'].sort_values().astype('int64').to_numpy()
        if len(rejected):
            upper = np.searchsorted(rejected, group.epoch_utc.astype('int64'), side='right')
            lower = np.searchsorted(rejected, group.bstar_epoch_utc.astype('int64'), side='right')
            selected.loc[group.index, 'bstar_rejected_epochs_since_selected'] = upper - lower
    selected['bstar_selection_reason'] = np.where(selected.bstar_rejected_epochs_since_selected.gt(0),
        'earlier_tle_after_epoch_rejection', 'latest_unambiguous_tle')
    selected.loc[selected.bstar_epoch_utc.isna(), 'bstar_selection_reason'] = 'no_prior_eligible_tle'
    selected['bstar_publication_check'] = 'unavailable_in_mirror'
    selected['bstar_units'] = BSTAR_POLICY['units']
    # Unavailable values are not used or replaced, although their source remains audited.
    return selected.sort_values('observation_id', kind='stable').reset_index(drop=True), bad

def load_bstar(root: Path, sample: str, observations: pd.DataFrame,
               vcm_manifest: dict) -> tuple[pd.DataFrame, dict]:
    """Verify local slice + mapping, then independently recompute the full selection."""
    root = Path(root)
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text('utf-8'))
    if manifest.get('format') != 'bstar-mirror-v1' or manifest.get('policy') != BSTAR_POLICY:
        raise ValueError('Unsupported B* manifest/policy/units')
    if manifest['vcm_manifests_sha256'][sample] != vcm_manifest['local_manifest_sha256']:
        raise ValueError('B* mapping belongs to different VCM inputs')
    required = {'history.parquet', 'rejected_epochs.csv', 'validation_10_bstar.parquet', 'validation_100_bstar.parquet', 'coverage.json'}
    if not required.issubset(manifest['artifacts_sha256']):
        raise ValueError('B* manifest omits mandatory input hashes')
    for name, digest in manifest['artifacts_sha256'].items():
        target = (root / name).resolve()
        if target.parent != root.resolve() or file_sha256(target) != digest:
            raise ValueError(f'B* artifact hash mismatch: {name}')
    history = pd.read_parquet(root / 'history.parquet')
    for name, group in history.groupby('source_file'):
        if name not in manifest['upstream_files'] or not group.source_file_sha256.eq(manifest['upstream_files'][name]['sha256']).all():
            raise ValueError('B* source record hash differs from provenance')
    raw_columns = manifest['history_raw_columns']
    for row in history.to_dict('records'):
        raw = {name: row[name] for name in raw_columns}
        if record_identity(raw, row['source_file_sha256']) != row['record_id']:
            raise ValueError('B* record identity mismatch')
    expected, _ = select_bstar(observations, history, BSTAR_POLICY['maximum_age_hours'])
    actual = pd.read_parquet(root / f'validation_{sample}_bstar.parquet')
    if not expected.equals(actual):
        raise ValueError('B* mapping differs from causal epoch-selection policy')
    return actual.set_index('observation_id'), {**manifest, 'local_manifest_sha256': file_sha256(path)}

def bstar_request(row: pd.Series) -> dict:
    """Convert one audited mapping row to a small worker/result message."""
    return {name: (None if pd.isna(value) else value) for name, value in row.items() if name.startswith('bstar_')}
