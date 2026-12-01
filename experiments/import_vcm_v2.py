"""Read-only source preflight and verified import of the Orekit/EKF v2 exports."""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from orekit_vcm.data import EXPECTED_COUNTS, STATE_COLUMNS, UNITS, file_sha256, validate_tables

DEFAULT_SOURCE = Path(r'C:\Users\Gavriil\VS_projects\space_VCM_dataset')
DEFAULT_TARGET = Path('data/vcm/orekit_ekf_v2')

def import_samples(source_project: Path, target: Path) -> dict:
    """Verify raw sources and original adjacency before copying any export.

    No source files are modified. Manifests record only v2 inputs and primary
    provenance; object-selection histories are not imported.
    """
    source = source_project / 'data/results/propagator-samples-orekit-ekf-v2'
    manifests = {s: json.loads((source / f'validation_{s}_manifest.json').read_text('utf-8')) for s in ('10', '100')}
    if not json.loads((source / 'preflight.json').read_text('utf-8'))['passed']:
        raise ValueError('Source preflight failed')
    # Select primary provenance by role; do not retain previous selection metadata.
    roles = {'raw_archive': 'vcm_data.zip', 'satcat': 'satcat_2026-09-21.csv',
             'passive_corpus': 'passive_observations.parquet',
             'passive_segments': 'passive_segments.parquet',
             'temporal_labels': 'vcm_observation_labels.parquet',
             'maneuver_intervals': 'tle_maneuver_intervals.parquet'}
    paths, primary = {}, {}
    for role, basename in roles.items():
        candidates = [(name, value) for name, value in manifests['10']['sources'].items() if Path(name).name == basename]
        if len(candidates) != 1:
            raise ValueError(f'Ambiguous/missing primary source: {role}')
        name, expected = candidates[0]
        path = source_project / name
        actual = file_sha256(path)
        if actual != expected or manifests['100']['sources'].get(name) != expected:
            raise ValueError(f'Primary source hash mismatch: {role}')
        paths[role] = path
        primary[role] = {'sha256': actual, 'size_bytes': path.stat().st_size}
        print(f'Verified primary source: {role}', flush=True)
    samples, reports = {}, {}
    for sample, manifest in manifests.items():
        for section in ('artifacts_sha256', 'diagnostics_sha256'):
            for name, expected in manifest[section].items():
                if file_sha256(source / name) != expected:
                    raise ValueError(f'Export hash mismatch: {name}')
        frames = {part: pd.read_parquet(source / f'validation_{sample}_{part}.parquet')
                  for part in ('objects', 'segments', 'observations', 'pairs')}
        obs, plan, segments = frames['observations'], frames['pairs'], frames['segments']
        validate_tables(obs, plan, segments)
        counts = tuple(len(frames[p]) for p in ('objects', 'segments', 'observations', 'pairs'))
        if counts != EXPECTED_COUNTS[sample]:
            raise ValueError(f'Export counts mismatch: {sample}: {counts}')
        ids = sorted(map(int, frames['objects'].norad_id))
        original = pd.read_parquet(paths['passive_corpus'],
                                   columns=['observation_id', 'norad_id', 'segment_id', 'epoch_utc', *STATE_COLUMNS],
                                   filters=[('norad_id', 'in', ids)])
        original = original.sort_values(['segment_id', 'epoch_utc'], kind='stable')
        following = original.groupby('segment_id').observation_id.shift(-1)
        adjacent = set(zip(original.observation_id[following.notna()], following.dropna()))
        if not set(zip(plan.start_observation_id, plan.end_observation_id)).issubset(adjacent):
            raise ValueError('Pair bridges an excluded original VCM')
        ref = original.set_index('observation_id').loc[obs.observation_id]
        if not np.array_equal(ref.segment_id, obs.original_segment_id) or not np.array_equal(ref.epoch_utc, obs.epoch_utc):
            raise ValueError('Original passive identity mismatch')
        if not np.array_equal(ref[list(STATE_COLUMNS)].to_numpy(), obs[list(STATE_COLUMNS)].to_numpy()):
            raise ValueError('Export state differs from passive corpus')
        labels = pd.read_parquet(paths['temporal_labels'], filters=[('norad_id', 'in', ids)])
        labels = labels.set_index('observation_id').loc[obs.observation_id]
        if not labels.vcm_class.eq('non_maneuvering').all() or not labels.in_track_thrust.eq(False).all():
            raise ValueError('Temporal label mismatch')
        if not np.array_equal(labels.norad_id, obs.norad_id) or not np.array_equal(labels.epoch_utc, obs.epoch_utc):
            raise ValueError('Temporal label identity mismatch')
        maneuvers = pd.read_parquet(paths['maneuver_intervals'], filters=[('norad_id', 'in', ids)])
        for norad, group in plan.groupby('norad_id', sort=False):
            for interval in maneuvers.loc[maneuvers.norad_id.eq(norad)].itertuples():
                if ((group.start_utc < interval.end_utc) & (group.end_utc > interval.start_utc)).any():
                    raise ValueError('Pair crosses maneuver interval')
        reports[sample] = dict(zip(('objects', 'segments', 'observations', 'pairs'), counts))
        reports[sample].update(passed=True, sigma_complete_pairs=int(plan.sigma_complete.sum()),
                               sigma_unmodified_pairs=int(plan.sigma_unmodified.sum()))
        samples[sample] = frames
        print(f'Independent original-corpus preflight passed: {sample}', flush=True)
    if set(samples['10']['objects'].norad_id) & set(samples['100']['objects'].norad_id):
        raise ValueError('Selections overlap')
    target.mkdir(parents=True, exist_ok=True)
    for sample, frames in samples.items():
        artifacts = {}
        for part in frames:
            name = f'validation_{sample}_{part}.parquet'
            dst = target / name
            if dst.exists() and file_sha256(dst) != manifests[sample]['artifacts_sha256'][name]:
                raise ValueError(f'Refusing to overwrite changed import: {dst}')
            if not dst.exists():
                shutil.copyfile(source / name, dst)
            artifacts[name] = file_sha256(dst)
        local = {'format': 'orekit-ekf-v2-local-1', 'sample': sample, 'units': UNITS,
                 'state_frame': 'J2000/EME2000', 'maximum_gap_seconds': 259200,
                 'upstream_manifest_sha256': file_sha256(source / f'validation_{sample}_manifest.json'),
                 'upstream_export': str(source.resolve()), 'primary_sources': primary,
                 'artifacts_sha256': artifacts, 'preflight': reports[sample],
                 'pair_policy': 'explicit validated original adjacency; no bridge over rejection',
                 'force_policy': 'F10/F10A/BC/SRP>0; Ap in [0,400]; no imputation'}
        audit = pd.read_parquet(source / 'record_audit.parquet', filters=[('norad_id', 'in', sorted(map(int, frames['objects'].norad_id)))])
        exclusions = audit.loc[~audit.force_valid, ['norad_id', 'observation_id', 'epoch_utc', 'rejection_reasons']]
        exclusions.to_csv(target / f'validation_{sample}_source_exclusions.csv', index=False)
        artifacts[f'validation_{sample}_source_exclusions.csv'] = file_sha256(target / f'validation_{sample}_source_exclusions.csv')
        numeric_audit = []
        categorical_audit = []
        obs = frames['observations']
        for name in ('f10', 'average_f10', 'average_ap', 'ballistic_coefficient_m2_kg', 'srp_coefficient_m2_kg',
                     'bdot_m2_kg_s', 'edr_w_kg', 'thrust_acceleration_m_s2', 'center_of_mass_offset_m'):
            values = pd.to_numeric(obs[name], errors='coerce').to_numpy(float)
            finite = values[np.isfinite(values)]
            numeric_audit.append({'parameter': name, 'count': len(values), 'missing_nonfinite': int((~np.isfinite(values)).sum()),
                                  'zero': int((values == 0).sum()), 'negative': int((values < 0).sum()),
                                  'min': float(finite.min()) if len(finite) else None, 'max': float(finite.max()) if len(finite) else None})
        for name in ('geopotential_model', 'geopotential_degree', 'geopotential_order', 'drag_model', 'lunar_solar_mode',
                     'solar_radiation_pressure', 'solid_earth_tides', 'in_track_thrust',
                     *[f'{kind}_sigma_{axis}_source' for kind in ('position', 'velocity') for axis in 'uvw']):
            for value, count in obs[name].value_counts(dropna=False).items():
                categorical_audit.append({'parameter': name, 'value': str(value), 'count': int(count)})
        for part, records in (('force_numeric_audit', numeric_audit), ('force_sigma_category_audit', categorical_audit)):
            name = f'validation_{sample}_{part}.csv'
            pd.DataFrame(records).to_csv(target / name, index=False)
            artifacts[name] = file_sha256(target / name)
        (target / f'validation_{sample}_manifest.json').write_text(json.dumps(local, indent=2), encoding='utf-8')
    (target / 'preflight.json').write_text(json.dumps({'passed': True, 'samples': reports, 'primary_sources': primary}, indent=2), encoding='utf-8')
    return reports

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-project', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    print(json.dumps(import_samples(args.source_project.resolve(), args.data_root.resolve()), indent=2))

if __name__ == '__main__':
    main()
