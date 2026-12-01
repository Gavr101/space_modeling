"""Read-only import of the downloaded mirror's B* for the new VCM selections."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from orekit_vcm.bstar import BSTAR_POLICY, record_identity, select_bstar
from orekit_vcm.checkpoint import atomic_json
from orekit_vcm.data import data_manifest, file_sha256

DEFAULT_SOURCE = Path(r'C:\Users\Gavriil\VS_projects\space_VCM_dataset\data\raw\tle_history_open')

def import_history(source: Path, data_root: Path, output: Path) -> dict:
    """Verify annual raw hashes, preserve a reproducible local slice and mapping."""
    upstream = json.loads((source / 'manifest.json').read_text('utf-8'))
    manifests = {s: data_manifest(data_root, s) for s in ('10', '100')}
    observations = {s: pd.read_parquet(data_root / f'validation_{s}_observations.parquet',
        columns=['observation_id', 'norad_id', 'epoch_utc']) for s in manifests}
    combined = pd.concat(observations.values(), ignore_index=True)
    ids = sorted(map(int, combined.norad_id.unique()))
    start = combined.epoch_utc.min() - pd.Timedelta(hours=BSTAR_POLICY['maximum_age_hours'])
    end = combined.epoch_utc.max()
    frames, sources = [], {}
    raw_columns = None
    for year in (2022, 2023):
        name = f'tle_{year}.parquet'
        expected = [f for f in upstream['files'] if f['name'] == name]
        if len(expected) != 1 or file_sha256(source / name) != expected[0]['sha256'] or (source / name).stat().st_size != expected[0]['size_bytes']:
            raise ValueError(f'B* annual source hash/size mismatch: {name}')
        sources[name] = {k: expected[0][k] for k in ('sha256', 'size_bytes', 'source_url')}
        frame = pd.read_parquet(source / name, filters=[('norad_id', 'in', ids), ('epoch', '>=', start.to_pydatetime()), ('epoch', '<=', end.to_pydatetime())])
        if raw_columns is None:
            raw_columns = list(frame.columns)
        if raw_columns != list(frame.columns):
            raise ValueError('Annual mirror schemas differ')
        frame['record_id'] = [record_identity(row, sources[name]['sha256']) for row in frame.to_dict('records')]
        frame['source_file'], frame['source_file_sha256'] = name, sources[name]['sha256']
        frames.append(frame)
        print(f'Verified B* source {name}', flush=True)
    history = pd.concat(frames, ignore_index=True).drop_duplicates('record_id').sort_values(['norad_id', 'epoch', 'record_id']).reset_index(drop=True)
    if set(history.norad_id) != set(ids):
        raise ValueError('B* mirror does not cover all requested objects')
    mappings = {s: select_bstar(obs, history)[0] for s, obs in observations.items()}
    _, rejected = select_bstar(combined, history)
    coverage = {}
    for sample, mapping in mappings.items():
        plan = pd.read_parquet(data_root / f'validation_{sample}_pairs.parquet')
        starts = mapping.set_index('observation_id').loc[plan.start_observation_id]
        available = starts.bstar_status.eq('available')
        coverage[sample] = {'observations': len(mapping), 'available_observations': int(mapping.bstar_status.eq('available').sum()),
            'pairs': len(starts), 'available_pairs': int(available.sum()),
            'actual_zero_pairs': int((available & starts.bstar_per_earth_radius.eq(0)).sum()),
            'negative_pairs': int((available & starts.bstar_per_earth_radius.lt(0)).sum()),
            'earlier_tle_after_rejection_pairs': int((available & starts.bstar_rejected_epochs_since_selected.gt(0)).sum()),
            'maximum_age_hours': float(starts.loc[available, 'bstar_age_seconds'].max() / 3600)}
    output.mkdir(parents=True, exist_ok=True)
    history.to_parquet(output / 'history.parquet', index=False)
    rejected.to_csv(output / 'rejected_epochs.csv', index=False)
    for sample, mapping in mappings.items():
        mapping.to_parquet(output / f'validation_{sample}_bstar.parquet', index=False)
    atomic_json(output / 'coverage.json', coverage)
    manifest = {'format': 'bstar-mirror-v1', 'source': upstream['source'], 'license': upstream['license'],
        'upstream_manifest_sha256': file_sha256(source / 'manifest.json'), 'upstream_files': sources,
        'history_raw_columns': raw_columns, 'slice_start_inclusive': start.isoformat(), 'slice_end_inclusive': end.isoformat(),
        'policy': BSTAR_POLICY, 'vcm_manifests_sha256': {s: m['local_manifest_sha256'] for s, m in manifests.items()},
        'objects': len(ids), 'unique_source_records': len(history), 'rejected_epochs': len(rejected),
        'coverage': coverage, 'artifacts_sha256': {name: file_sha256(output / name) for name in
            ('history.parquet', 'rejected_epochs.csv', 'validation_10_bstar.parquet', 'validation_100_bstar.parquet', 'coverage.json')}}
    atomic_json(output / 'manifest.json', manifest)
    return manifest

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--data-root', type=Path, default=Path('data/vcm/orekit_ekf_v2'))
    parser.add_argument('--bstar-root', type=Path)
    args = parser.parse_args()
    manifest = import_history(args.source_root, args.data_root, args.bstar_root or args.data_root / 'bstar_history')
    print(json.dumps(manifest['coverage'], indent=2))

if __name__ == '__main__':
    main()
