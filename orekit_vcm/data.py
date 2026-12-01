"""Validated v2 exports: explicit pair plan, SI states and immutable hashes."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

STATE_COLUMNS = tuple([f'position_{a}_km' for a in 'xyz'] + [f'velocity_{a}_km_s' for a in 'xyz'])
UNITS = {'position': 'km', 'velocity': 'km/s', 'position_sigma': 'km', 'velocity_sigma': 'km/s',
         'BC': 'm2/kg', 'SRP': 'm2/kg', 'epoch': 'UTC'}
EXPECTED_COUNTS = {'10': (10, 36, 4321, 4285), '100': (100, 409, 77252, 76843)}

@dataclass(frozen=True, slots=True)
class VcmPair:
    """An exported pair within one passive segment; state in m, m/s."""
    norad_id: int
    segment_id: str
    epoch_utc: pd.Timestamp
    horizon_seconds: float
    initial_state_si: np.ndarray
    reference_state_si: np.ndarray
    initial_observation_id: str
    reference_observation_id: str
    pair_id: str

def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def data_manifest(data_root: str | Path, sample: str) -> dict:
    """Verify every local artifact before a run or resume."""
    root = Path(data_root)
    path = root / f'validation_{sample}_manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('format') != 'orekit-ekf-v2-local-1' or manifest.get('units') != UNITS:
        raise ValueError('Unsupported VCM manifest or units')
    if manifest.get('state_frame') != 'J2000/EME2000':
        raise ValueError('Unsupported VCM frame')
    required = {f'validation_{sample}_{part}.parquet' for part in ('objects', 'segments', 'observations', 'pairs')}
    if not required.issubset(manifest['artifacts_sha256']):
        raise ValueError('Manifest omits mandatory input hashes')
    for name, expected in manifest['artifacts_sha256'].items():
        target = (root / name).resolve()
        if target.parent != root.resolve() or file_sha256(target) != expected:
            raise ValueError(f'VCM artifact hash mismatch: {name}')
    return {**manifest, 'local_manifest_sha256': file_sha256(path)}

def validate_tables(obs: pd.DataFrame, plan: pd.DataFrame, segments: pd.DataFrame) -> None:
    """Check identity, exact stored adjacency, SI conversion inputs and sigma policy.

    Export errors abort preflight. Original-corpus adjacency and maneuver checks
    are independently performed at import; the explicit plan is never rebuilt.
    """
    from .covariance import sigma_policy
    if obs.observation_id.duplicated().any() or plan.pair_id.duplicated().any():
        raise ValueError('Duplicate observation_id or pair_id')
    if not obs.coordinate_system.eq('J2000').all() or not obs.in_track_thrust.eq(False).all():
        raise ValueError('Non-J2000 or thrust-enabled VCM')
    for row in obs.itertuples():
        identity = f'{row.source_file}\0{row.source_record_index}\0{row.norad_id}\0{row.epoch_utc.isoformat()}'
        if row.observation_id != hashlib.sha256(identity.encode()).hexdigest()[:24]:
            raise ValueError('Observation identity mismatch')
    states = obs[list(STATE_COLUMNS)].to_numpy(float)
    if not np.isfinite(states).all() or np.any(np.linalg.norm(np.cross(states[:, :3], states[:, 3:]), axis=1) <= 1e-12):
        raise ValueError('Nonfinite or degenerate VCM state')
    for kind, unit in (('position', 'km'), ('velocity', 'km_s')):
        if not np.array_equal(obs[[f'{kind}_{a}_{unit}' for a in 'xyz']].to_numpy(float),
                              obs[[f'j2k_{kind}_{unit}_{a}' for a in 'xyz']].to_numpy(float)):
            raise ValueError('State differs from J2000 vector (units/frame mismatch)')
    for name in ('f10', 'average_f10', 'ballistic_coefficient_m2_kg', 'srp_coefficient_m2_kg'):
        values = obs[name].to_numpy(float)
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError(f'Invalid full-force VCM input: {name}')
    if not obs.average_ap.between(0, 400).all():
        raise ValueError('Invalid VCM Ap; expected finite value in [0,400]')
    all_modes = []
    for kind, unit in (('position', 'km'), ('velocity', 'km_s')):
        raw = obs[[f'{kind}_sigma_uvw_{unit}_{a}' for a in 'xyz']].to_numpy(float)
        effective, modes = sigma_policy(raw, kind)
        actual = obs[[f'{kind}_sigma_{a}_effective_si' for a in 'uvw']].to_numpy(float)
        sources = obs[[f'{kind}_sigma_{a}_source' for a in 'uvw']].to_numpy(str)
        if not np.array_equal(effective, actual) or not np.array_equal(modes, sources):
            raise ValueError('Sigma audit differs from configured covariance policy')
        all_modes.append(modes)
    modes = np.column_stack(all_modes)
    if not np.array_equal((modes != 'fallback').all(axis=1), obs.sigma_complete) or not np.array_equal((modes == 'real').all(axis=1), obs.sigma_unmodified):
        raise ValueError('Sigma completeness flags mismatch')
    if not np.array_equal((modes == 'fallback').sum(axis=1), obs.sigma_fallback_components):
        raise ValueError('Sigma fallback count mismatch')
    ordered = obs.sort_values(['segment_id', 'epoch_utc', 'observation_id'], kind='stable')
    following = ordered.groupby('segment_id').observation_id.shift(-1)
    expected = set(zip(ordered.observation_id[following.notna()], following.dropna()))
    if expected != set(zip(plan.start_observation_id, plan.end_observation_id)) or len(expected) != len(plan):
        raise ValueError('Explicit pair plan differs from exact segment adjacency')
    indexed = obs.set_index('observation_id')
    a = indexed.loc[plan.start_observation_id].reset_index(drop=True)
    b = indexed.loc[plan.end_observation_id].reset_index(drop=True)
    gap = (b.epoch_utc - a.epoch_utc).dt.total_seconds().to_numpy()
    if not ((gap > 0) & (gap <= 72 * 3600)).all() or not np.array_equal(gap, plan.horizon_s):
        raise ValueError('Invalid pair horizon')
    for name in ('norad_id', 'segment_id'):
        if not np.array_equal(a[name], plan[name]) or not np.array_equal(b[name], plan[name]):
            raise ValueError('Pair crosses object or segment boundary')
    if not np.array_equal(a.original_segment_id, b.original_segment_id):
        raise ValueError('Pair crosses original passive boundary')
    for name, actual in (('start_utc', a.epoch_utc), ('end_utc', b.epoch_utc)):
        if not np.array_equal(plan[name], actual):
            raise ValueError('Pair endpoint epoch mismatch')
    for flag in ('sigma_complete', 'sigma_unmodified'):
        if not np.array_equal(plan[flag], a[flag] & b[flag]):
            raise ValueError('Pair sigma flag mismatch')
    for side, endpoint in (('start', a), ('end', b)):
        if not np.array_equal(plan[f'{side}_sigma_fallback_components'], endpoint.sigma_fallback_components):
            raise ValueError('Pair fallback count mismatch')
    if not plan.preflight_passed.eq(True).all():
        raise ValueError('Pair failed source preflight')
    for row in plan.itertuples():
        expected_id = hashlib.sha256(f'{row.start_observation_id}:{row.end_observation_id}'.encode()).hexdigest()[:24]
        if row.pair_id != expected_id:
            raise ValueError('Pair identity mismatch')
    if segments.segment_id.duplicated().any() or set(segments.segment_id) != set(obs.segment_id):
        raise ValueError('Segment coverage mismatch')
    for row in segments.itertuples():
        group = ordered.loc[ordered.segment_id.eq(row.segment_id)]
        if len(group) != row.observation_count or len(group) < 20 or (group.epoch_utc.iloc[-1] - group.epoch_utc.iloc[0]).total_seconds() < 3 * 86400:
            raise ValueError('Insufficient or inconsistent passive segment')
        if row.norad_id != group.norad_id.iloc[0] or group.norad_id.nunique() != 1:
            raise ValueError('Segment object mismatch')

def load_sample(data_root: str | Path, sample: str) -> tuple[list[VcmPair], pd.DataFrame, dict]:
    """Load the complete verified export and order its explicit plan causally."""
    root = Path(data_root)
    manifest = data_manifest(root, sample)
    prefix = f'validation_{sample}'
    obs = pd.read_parquet(root / f'{prefix}_observations.parquet')
    obs['epoch_utc'] = pd.to_datetime(obs.epoch_utc, utc=True)
    plan = pd.read_parquet(root / f'{prefix}_pairs.parquet')
    segments = pd.read_parquet(root / f'{prefix}_segments.parquet')
    objects = pd.read_parquet(root / f'{prefix}_objects.parquet')
    validate_tables(obs, plan, segments)
    counts = (len(objects), len(segments), len(obs), len(plan))
    if counts != EXPECTED_COUNTS[sample] or len(set(objects.norad_id)) != int(sample):
        raise ValueError(f'Unexpected v2 selection counts: {counts}')
    if set(objects.norad_id) != set(obs.norad_id) or not objects.satcat_object_type.eq('PAY').all():
        raise ValueError('Object coverage/type mismatch')
    metadata = obs.set_index('observation_id')
    for kind, unit in (('position', 'km'), ('velocity', 'km_s')):
        metadata[f'{kind}_sigma_uvw_{unit}'] = list(metadata[[f'{kind}_sigma_uvw_{unit}_{a}' for a in 'xyz']].to_numpy(float))
    metadata['vcm_srp_on'] = metadata.solar_radiation_pressure.eq(True)
    metadata['vcm_solid_tides_on'] = metadata.solid_earth_tides.eq(True)
    plan = plan.sort_values(['norad_id', 'segment_id', 'start_utc', 'pair_id'], kind='stable')
    # Array lookup avoids 150k repeated Series conversions in the 100-object export.
    state_lookup = dict(zip(metadata.index, metadata[list(STATE_COLUMNS)].to_numpy(float) * 1000))
    pairs = [VcmPair(int(row.norad_id), str(row.segment_id), row.start_utc, float(row.horizon_s),
                     state_lookup[row.start_observation_id], state_lookup[row.end_observation_id],
                     row.start_observation_id, row.end_observation_id, row.pair_id)
             for row in plan.itertuples()]
    return pairs, metadata, manifest
