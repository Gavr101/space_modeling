"""Проверенный VCM экспорт и новые горизонты исключительно вдоль исходных рёбер."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

STATE_COLUMNS = tuple([f'position_{a}_km' for a in 'xyz']+[f'velocity_{a}_km_s' for a in 'xyz'])
UNITS = {'position':'km','velocity':'km/s','position_sigma':'km','velocity_sigma':'km/s',
         'BC':'m2/kg','SRP':'m2/kg','epoch':'UTC'}
EXPECTED = {'10':(1186,11917),'100':(14118,218074)}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def data_manifest(data_root: str | Path, sample: str) -> dict:
    root = Path(data_root)
    path = root/f'validation_{sample}_manifest.json'
    m = json.loads(path.read_text('utf-8'))
    if m.get('format') != 'orekit-ekf-v2-local-1' or m.get('units') != UNITS or m.get('state_frame') != 'J2000/EME2000':
        raise ValueError('Unsupported VCM units/frame/format')
    required = {f'validation_{sample}_{p}.parquet' for p in ['objects','segments','observations','pairs']}
    if not required.issubset(m['artifacts_sha256']):
        raise ValueError('Missing input hashes')
    for name,h in m['artifacts_sha256'].items():
        target = (root/name).resolve()
        if target.parent != root.resolve() or file_sha256(target) != h:
            raise ValueError(f'Input hash mismatch: {name}')
    return {**m,'local_manifest_sha256':file_sha256(path)}


def validate_tables(obs: pd.DataFrame, plan: pd.DataFrame, segments: pd.DataFrame) -> None:
    """Проверить эпохи, исходные векторы, идентичность и каждое разрешённое ребро.

    Отсутствующее ребро разрывает цепочку; алгоритм не соединяет через пропуск.
    Смена segment/original_segment/NORAD запрещена, как и повторные эпохи.
    """
    if obs.observation_id.duplicated().any() or plan.pair_id.duplicated().any():
        raise ValueError('Duplicate observation/pair identity')
    if not obs.coordinate_system.eq('J2000').all() or not obs.in_track_thrust.eq(False).all():
        raise ValueError('Non-J2000/thrust-enabled input')
    if obs.epoch_utc.isna().any() or str(obs.epoch_utc.dt.tz) != 'UTC':
        raise ValueError('Explicit UTC required')
    states = obs[list(STATE_COLUMNS)].to_numpy(float)
    if not np.isfinite(states).all() or np.any(np.linalg.norm(np.cross(states[:,:3],states[:,3:]),axis=1)==0):
        raise ValueError('Nonfinite/degenerate VCM state')
    for kind,unit in [('position','km'),('velocity','km_s')]:
        if not np.array_equal(obs[[f'{kind}_{a}_{unit}' for a in 'xyz']],obs[[f'j2k_{kind}_{unit}_{a}' for a in 'xyz']]):
            raise ValueError('State differs from source J2000 vector')
    for name in ['f10','average_f10','ballistic_coefficient_m2_kg','srp_coefficient_m2_kg']:
        if not (np.isfinite(obs[name]) & obs[name].gt(0)).all():
            raise ValueError(f'Invalid physical input: {name}')
    if not obs.average_ap.between(0,400).all():
        raise ValueError('Invalid Ap')
    for row in obs.itertuples():
        identity=f'{row.source_file}\0{row.source_record_index}\0{row.norad_id}\0{row.epoch_utc.isoformat()}'
        if row.observation_id != hashlib.sha256(identity.encode()).hexdigest()[:24]:
            raise ValueError('Observation identity mismatch')
    ordered = obs.sort_values(['segment_id','epoch_utc','observation_id'])
    following = ordered.groupby('segment_id').observation_id.shift(-1)
    adjacency = set(zip(ordered.observation_id[following.notna()],following.dropna()))
    edges = set(zip(plan.start_observation_id,plan.end_observation_id))
    if len(edges) != len(plan) or not edges.issubset(adjacency):
        raise ValueError('Plan contains nonadjacent/duplicate edges')
    indexed = obs.set_index('observation_id')
    a=indexed.loc[plan.start_observation_id].reset_index(drop=True)
    b=indexed.loc[plan.end_observation_id].reset_index(drop=True)
    gap=(b.epoch_utc-a.epoch_utc).dt.total_seconds().to_numpy()
    if not ((gap>0)&(gap<=259200)).all() or not np.array_equal(gap,plan.horizon_s):
        raise ValueError('Invalid edge horizon')
    for name in ['norad_id','segment_id']:
        if not np.array_equal(a[name],plan[name]) or not np.array_equal(b[name],plan[name]):
            raise ValueError('Cross-boundary edge')
    if not np.array_equal(a.original_segment_id,b.original_segment_id) or not plan.preflight_passed.eq(True).all():
        raise ValueError('Original boundary/preflight violation')
    for row in plan.itertuples():
        if row.pair_id != hashlib.sha256(f'{row.start_observation_id}:{row.end_observation_id}'.encode()).hexdigest()[:24]:
            raise ValueError('Edge identity mismatch')
    if set(segments.segment_id) != set(obs.segment_id) or segments.segment_id.duplicated().any():
        raise ValueError('Segment coverage mismatch')
    for _,g in ordered.groupby('segment_id'):
        if not (g.epoch_utc.diff().dropna().dt.total_seconds()>0).all():
            raise ValueError('Nonincreasing segment epochs')


def build_plan(obs: pd.DataFrame, adjacency: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Первый VCM каждого [24k,24(k+1)) часа; все последующие до 72 ч включительно.

    Суточная фаза — начало экспортированного пассивного участка, даже если
    ребро отсутствует внутри него. Старты без будущего достижимого VCM не берутся.
    """
    edges=set(zip(adjacency.start_observation_id,adjacency.end_observation_id))
    starts,pairs=[],[]
    for _,g in obs.sort_values(['norad_id','segment_id','epoch_utc']).groupby('segment_id',sort=False):
        ids=g.observation_id.to_numpy(); rows=list(g.itertuples())
        ts=(g.epoch_utc-g.epoch_utc.iloc[0]).dt.total_seconds().to_numpy()
        selected=np.unique(np.floor(ts/86400).astype(int),return_index=True)[1]
        for j in selected:
            endpoints=[]
            for k in range(j+1,len(g)):
                if (ids[k-1],ids[k]) not in edges or ts[k]-ts[j]>259200:
                    break
                endpoints.append(k)
            if not endpoints:
                continue
            row=rows[j]; start_id=str(ids[j])
            starts.append(dict(start_id=start_id,norad_id=int(row.norad_id),segment_id=row.segment_id,
                initial_observation_id=start_id,epoch_utc=row.epoch_utc,day_index=int(ts[j]//86400)))
            for k in endpoints:
                pair_id=hashlib.sha256(f'{start_id}:{ids[k]}'.encode()).hexdigest()[:24]
                pairs.append(dict(pair_id=pair_id,start_id=start_id,norad_id=int(row.norad_id),
                    segment_id=row.segment_id,initial_observation_id=start_id,
                    reference_observation_id=str(ids[k]),horizon_s=float(ts[k]-ts[j]),
                    initial_epoch_utc=row.epoch_utc,reference_epoch_utc=rows[k].epoch_utc))
    return pd.DataFrame(starts),pd.DataFrame(pairs)


def load_sample(root: Path, sample: str) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,dict]:
    m=data_manifest(root,sample)
    obs=pd.read_parquet(root/f'validation_{sample}_observations.parquet')
    obs['epoch_utc']=pd.to_datetime(obs.epoch_utc,utc=True)
    plan=pd.read_parquet(root/f'validation_{sample}_pairs.parquet')
    segments=pd.read_parquet(root/f'validation_{sample}_segments.parquet')
    validate_tables(obs,plan,segments)
    starts,pairs=build_plan(obs,plan)
    if (len(starts),len(pairs)) != EXPECTED[sample] or obs.norad_id.nunique()!=int(sample):
        raise ValueError(f'Unexpected selection: {len(starts)}, {len(pairs)}')
    return obs.set_index('observation_id'),starts,pairs,m
