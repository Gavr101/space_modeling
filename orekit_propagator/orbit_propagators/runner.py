"""Один независимый checkpoint на модель/сценарий и атомарные части по стартам."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import numpy as np
import pandas as pd
from . import (OrekitSpacecraft,Sgp4Spacecraft,SpacecraftParameters,SpaceWeather,
               IntegratorSettings,Sgp4FitSettings)
from .errors import Sgp4FitFailure
from .data import STATE_COLUMNS, file_sha256
from .provenance import atomic_json, status_json, environment, source_hashes, finite_diagnostics
from .storage import atomic_output
from .resume import checkpoint_manifest


def initialize_worker() -> None:
    """Каждому процессу — своя JVM; исключить скрытый параллелизм BLAS/Torch."""
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[key]='1'
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    np.random.seed(0)


def forecast_task(task: dict) -> dict:
    """Вычислить один старт. Будущие опорные состояния здесь не передаются."""
    started=time.perf_counter()
    model=task['model']; info={}
    try:
        if model=='orekit':
            sc=OrekitSpacecraft(parameters=SpacecraftParameters(**task['physical']),
                forces=task['forces'],space_weather=SpaceWeather(**task['weather']),
                integrator=IntegratorSettings(**task['integrator']),paths=task['paths'])
        else:
            if task['bstar']['bstar_status']!='available':
                return dict(status='input_unavailable',reason_code=task['bstar']['bstar_reason_code'],
                    diagnostics=task['bstar'],elapsed_seconds=time.perf_counter()-started)
            sc=Sgp4Spacecraft(fit=Sgp4FitSettings(bstar=task['bstar']['bstar_per_earth_radius'],
                norad_id=task['norad_id'],**task['fit_settings']),paths=task['paths'])
        options = {'record_segment_timing': True} if task.get('record_segment_timing') else {}
        _,states=sc.propagate(task['state'],epoch_seconds=task['epoch_seconds'],
                duration_seconds=float(task['times'][-1]),output_times_seconds=np.r_[0.,task['times']],
                **options)
        info=sc.diagnostics
        return dict(status='ok',states=states[1:],diagnostics=info,
                    elapsed_seconds=time.perf_counter()-started)
    except Sgp4FitFailure as exc:
        return dict(status='fit_failed',reason_code=exc.reason_code,
                    diagnostics={**getattr(sc,'diagnostics',{}),**exc.diagnostics,'message':str(exc)},
                    elapsed_seconds=time.perf_counter()-started)
    except Exception as exc:
        # Only documented propagation-domain failures are local exclusions.
        message=str(exc)
        if model=='orekit' and ('POINT_INSIDE_ELLIPSOID' in message or 'point is inside ellipsoid' in message.lower()):
            return dict(status='propagation_failed',reason_code='point_inside_ellipsoid',
                        diagnostics={'message':message},elapsed_seconds=time.perf_counter()-started)
        return dict(status='fatal',reason_code=type(exc).__name__,
            diagnostics={'message':message,'traceback':traceback.format_exc()},
            elapsed_seconds=time.perf_counter()-started)


def make_task(model: str, start_id: str, obs: pd.DataFrame, pairs: pd.DataFrame,
              paths, forces, integrator: dict, fit_settings: dict, bstar: pd.DataFrame | None) -> dict:
    row=obs.loc[start_id]
    task=dict(model=model,norad_id=int(row.norad_id),state=row[list(STATE_COLUMNS)].to_numpy(float)*1000.,
        epoch_seconds=row.epoch_utc.timestamp(),times=pairs.horizon_s.to_numpy(float),paths=paths,
        forces=forces,integrator=integrator,fit_settings=fit_settings,
        physical=dict(mass_kg=1.,area_m2=1.,drag_coefficient=float(row.ballistic_coefficient_m2_kg),
                      reflectivity_coefficient=float(row.srp_coefficient_m2_kg)),
        weather=dict(f10=float(row.f10),average_f10=float(row.average_f10),average_ap=float(row.average_ap)))
    if model=='dsgp4':
        from .bstar import bstar_request
        task['bstar']=bstar_request(bstar.loc[start_id])
    return task


def read_parts(output: Path, expected_ids: list[str] | None = None) -> tuple[pd.DataFrame,list[dict]]:
    """Читать только атомарно завершённые части, проверяя хеш таблицы."""
    tables,diagnostics=[],[]
    for path in sorted((output/'parts').glob('*.json')):
        meta=json.loads(path.read_text('utf-8'))
        if expected_ids is not None and meta['start_id'] not in expected_ids:
            raise ValueError('Checkpoint contains an unselected start')
        data=path.with_suffix('.parquet')
        if file_sha256(data)!=meta['parquet_sha256']:
            raise ValueError(f'Checkpoint corruption: {data}')
        frame=pd.read_parquet(data)
        if frame.start_id.nunique()!=1 or frame.start_id.iloc[0]!=meta['start_id'] or frame.pair_id.duplicated().any():
            raise ValueError('Invalid checkpoint identities')
        tables.append(frame);diagnostics.append(meta)
    result=pd.concat(tables,ignore_index=True) if tables else pd.DataFrame()
    if not result.empty and result.pair_id.duplicated().any():
        raise ValueError('Duplicate checkpoint pairs')
    return result,diagnostics


def run_model(*, model: str, scenario: str, sample: str, obs: pd.DataFrame,
              starts: pd.DataFrame, pairs: pd.DataFrame, paths, forces,
              integrator: dict, fit_settings: dict, bstar: pd.DataFrame | None,
              input_provenance: dict, output: Path, workers: int = 4,
              stop_after_starts: int | None = None) -> Path:
    """Возобновлять части только при точном совпадении данных/кода/среды/плана.

    Завершённая часть: parquet сначала, затем JSON с SHA256 (точка commit).
    Рабочие процессы не записывают результаты. Системный отказ прерывает модель.
    """
    if model not in ['orekit','dsgp4'] or workers<1:
        raise ValueError('Invalid model/workers')
    output.mkdir(parents=True,exist_ok=True)
    signature=dict(format='standalone-orbit-v1',model=model,scenario=scenario,sample=sample,
        sources=source_hashes(model),environment=environment(model),inputs=input_provenance,
        start_ids=starts.start_id.tolist(),pair_ids=pairs.pair_id.tolist(),
        units={'position':'m','velocity':'m/s','relative_time':'s','epoch':'UTC POSIX'},frame='EME2000',
        settings=dict(forces=asdict(forces),integrator=integrator) if model=='orekit' else dict(fit=fit_settings))
    lock=output/'running.lock'
    # An exclusive lock protects against two parents writing one scenario.
    if lock.exists():
        pid=int(lock.read_text())
        import psutil
        if psutil.pid_exists(pid):
            raise RuntimeError(f'Scenario already running in process {pid}')
        lock.unlink()
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        digest,revision=checkpoint_manifest(output,signature)
        _,completed=read_parts(output,starts.start_id.tolist())
        done={x['start_id'] for x in completed}
        for meta in completed:
            if meta['fingerprint']!=digest:
                raise ValueError('Part belongs to a different configuration')
        pending=[x for x in starts.start_id if x not in done]
        if stop_after_starts is not None:
            pending=pending[:stop_after_starts]
        groups={key:g.reset_index(drop=True) for key,g in pairs.groupby('start_id',sort=False)}
        print(f'{sample} {model}/{scenario}: всего {len(starts)} стартов; '
              f'сохранено {len(done)}; к расчёту {len(pending)}; процессов {workers}',flush=True)
        run_started=time.monotonic();run_completed=0
        (output/'parts').mkdir(exist_ok=True)
        status_json(output/'status.json',dict(status='running',completed_starts=len(done),total_starts=len(starts)))
        context=mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=initialize_worker) as pool:
            it=iter(pending);active={}
            def submit_one() -> bool:
                key=next(it,None)
                if key is None:
                    return False
                task=make_task(model,key,obs,groups[key],paths,forces,integrator,fit_settings,bstar)
                if model == 'orekit':
                    task['record_segment_timing'] = True
                print(f'  старт NORAD={task["norad_id"]} VCM={key}; '
                      f'эпох выдачи={len(task["times"])}; горизонт={task["times"][-1]/3600:.2f} ч',flush=True)
                active[pool.submit(forecast_task,task)]=(key,task)
                return True
            for _ in range(workers):
                submit_one()
            while active:
                finished,_=wait(active,return_when=FIRST_COMPLETED)
                for future in finished:
                    key,task=active.pop(future)
                    result=future.result()
                    if result['status']=='fatal':
                        atomic_json(output/'fatal.json',dict(start_id=key,**result))
                        raise RuntimeError(f'{model}/{scenario}: {result["diagnostics"]["message"]}')
                    frame=groups[key].copy()
                    frame['status']=result['status'];frame['reason_code']=result.get('reason_code','')
                    states=result.pop('states',np.full((len(frame),6),np.nan))
                    reference=obs.loc[frame.reference_observation_id,list(STATE_COLUMNS)].to_numpy(float)*1000.
                    for j in range(6):
                        frame[f'predicted_{j}_si']=states[:,j]
                        frame[f'initial_{j}_si']=task['state'][j]
                        frame[f'reference_{j}_si']=reference[:,j]
                    target=output/'parts'/f'{key}.parquet'
                    with atomic_output(target) as temp:
                        frame.to_parquet(temp,index=False)
                    # Nonfinite diagnostic floats are explicit strings, never accepted states.
                    result=finite_diagnostics(result)
                    meta=dict(start_id=key,fingerprint=digest,execution_revision=revision,parquet_sha256=file_sha256(target),
                              initialization={k:v for k,v in task.items() if k in ['physical','weather','bstar','epoch_seconds']},**result)
                    atomic_json(target.with_suffix('.json'),meta)
                    done.add(key)
                    run_completed+=1
                    status_json(output/'status.json',dict(status='running',completed_starts=len(done),total_starts=len(starts)))
                    elapsed=time.monotonic()-run_started
                    remaining=max(0,len(pending)-run_completed)*elapsed/run_completed
                    print(f'{sample} {model}/{scenario}: итерация {len(done)}/{len(starts)} '
                          f'({100*len(done)/len(starts):.1f}%); NORAD={task["norad_id"]}; '
                          f'{result["status"]}; {len(frame)} пар; {result["elapsed_seconds"]:.1f} с; '
                          f'примерно осталось {remaining/3600:.2f} ч',flush=True)
                    submit_one()
        status='complete' if len(done)==len(starts) else 'partial'
        status_json(output/'status.json',dict(status=status,completed_starts=len(done),total_starts=len(starts)))
        frame,diagnostics=read_parts(output,starts.start_id.tolist())
        if not frame.empty:
            frame=frame.set_index('pair_id').loc[pairs.loc[pairs.start_id.isin(done),'pair_id']].reset_index()
            with atomic_output(output/'predictions.parquet') as temp:
                frame.to_parquet(temp,index=False)
            with atomic_output(output/'exclusions.csv') as temp:
                frame.loc[frame.status.ne('ok')].drop(columns=[c for c in frame if c.startswith('predicted_')]).to_csv(temp,index=False)
        return output
    except BaseException as exc:
        status_json(output/'status.json',dict(status='failed',message=str(exc)))
        raise
    finally:
        lock.unlink(missing_ok=True)
