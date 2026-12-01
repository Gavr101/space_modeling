"""Первый выбранный старт каждого КА: общий проверенный максимальный шаг."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load_sample, file_sha256
from .settings import ablation_scenarios
from .runner import forecast_task, initialize_worker, make_task
from .provenance import atomic_json, status_json, environment, source_hashes
from .storage import atomic_output
from .resume import checkpoint_manifest


def run_convergence(cfg: dict, paths, output: Path, inputs: dict, *, sample: str | None = None) -> dict:
    """Сравнить 30/15 с, затем 15/7.5 и т.д. без изменения tolerance.

    Измеренная чувствительность — максимум разности двух решений на всех
    нужных VCM-эпохах пилота; это не доказанная глобальная граница ошибки.
    Допускается продолжение только после проверки всех КА и сценариев.
    """
    output.mkdir(parents=True,exist_ok=True)
    # LM parameters and process count do not change Orekit's numerical pilot.
    scientific_config={key:cfg[key] for key in ['integrator','convergence','seed']}
    if sample is not None:
        if sample not in ('10','100'):
            raise ValueError('Supported samples are 10 and 100')
        scientific_config['sample']=sample
    signature=dict(config=scientific_config,inputs=inputs,sources=source_hashes('orekit'),
                   pilot_source=file_sha256(Path(__file__)),environment=environment('orekit'))
    digest,revision=checkpoint_manifest(output,signature)
    tasks={}; selection=[]
    scenarios=ablation_scenarios()
    for selected_sample in ([sample] if sample is not None else ['100','10']):
        obs,starts,pairs,_=load_sample(paths.vcm,selected_sample)
        chosen=starts.groupby('norad_id',sort=False).head(1)
        names=list(scenarios) if sample is not None or selected_sample=='10' else ['full']
        for name in names:
            for row in chosen.itertuples():
                pair=pairs.loc[pairs.start_id.eq(row.start_id)].copy()
                key=f'{selected_sample}_{name}_{row.start_id}'
                tasks[key]=make_task('orekit',row.start_id,obs,pair,paths,scenarios[name],cfg['integrator'],cfg['fit'],None)
                selection.append(dict(key=key,sample=selected_sample,scenario=name,norad_id=row.norad_id,
                                      start_id=row.start_id,pair_ids=pair.pair_id.tolist()))
    atomic_json(output/'selection.json',selection)
    context=mp.get_context('spawn')
    step=float(cfg['integrator']['max_step_seconds']); levels=[]
    with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=context,initializer=initialize_worker) as pool:
        def compute(level: float) -> dict[str,np.ndarray]:
            folder=output/f'max_step_{level:g}s';folder.mkdir(exist_ok=True)
            values={};futures={};pending=[]
            for key,task in tasks.items():
                target=folder/f'{key}.npz';meta=folder/f'{key}.json'
                if meta.exists():
                    saved=json.loads(meta.read_text('utf-8'))
                    if saved['fingerprint']!=digest or saved['sha256']!=file_sha256(target):
                        raise ValueError('Corrupted/incompatible convergence part')
                    values[key]=np.load(target)['states']
                else:
                    request={**task,'integrator':{**cfg['integrator'],'max_step_seconds':level}}
                    pending.append((request,key,target,meta))
            completed=len(values)
            requests=iter(pending)
            def submit_one() -> None:
                item=next(requests,None)
                if item is not None:
                    request,key,target,meta=item
                    futures[pool.submit(forecast_task,request)]=(key,target,meta)
            print(f'Пилот, шаг ≤{level:g} с: сохранено {completed}/{len(tasks)}',flush=True)
            for _ in range(cfg['workers']):
                submit_one()
            while futures:
                finished,_=wait(futures,return_when=FIRST_COMPLETED)
                for f in finished:
                    key,target,meta=futures.pop(f);result=f.result()
                    if result['status']!='ok':
                        atomic_json(folder/f'{key}.failure.json',result)
                        raise RuntimeError(f'Convergence pilot failed {key}: {result}')
                    states=result.pop('states')
                    with atomic_output(target) as temp:
                        with temp.open('wb') as stream:
                            np.savez_compressed(stream,states=states)
                    atomic_json(meta,dict(fingerprint=digest,execution_revision=revision,sha256=file_sha256(target),**result))
                    values[key]=states;completed+=1
                    status_json(output/'status.json',dict(status='running',max_step_seconds=level,completed=completed,total=len(tasks)))
                    print(f'Пилот {level:g} с: итерация {completed}/{len(tasks)} '
                          f'({100*completed/len(tasks):.1f}%); {key}; {result["elapsed_seconds"]:.1f} с',flush=True)
                    submit_one()
            return values
        coarse=compute(step)
        for iteration in range(cfg['convergence']['maximum_halvings']):
            finer=step/2
            if finer<cfg['integrator']['min_step_seconds']:
                raise RuntimeError('Convergence refinement below minimum integration step')
            fine=compute(finer)
            rows=[]
            for item in selection:
                key=item['key'];delta=coarse[key]-fine[key]
                for j,pair_id in enumerate(item['pair_ids']):
                    rows.append(dict(key=key,pair_id=pair_id,norad_id=item['norad_id'],sample=item['sample'],
                        scenario=item['scenario'],horizon_s=float(tasks[key]['times'][j]),
                        position_sensitivity_m=float(np.linalg.norm(delta[j,:3])),
                        velocity_sensitivity_m_s=float(np.linalg.norm(delta[j,3:]))))
            table=pd.DataFrame(rows);table.to_csv(output/f'sensitivity_{step:g}_vs_{finer:g}s.csv',index=False)
            dr=float(table.position_sensitivity_m.max());dv=float(table.velocity_sensitivity_m_s.max())
            passed=dr<=cfg['convergence']['position_threshold_m'] and dv<=cfg['convergence']['velocity_threshold_m_s']
            levels.append(dict(coarse_max_step_seconds=step,fine_max_step_seconds=finer,
                               position_sensitivity_m=dr,velocity_sensitivity_m_s=dv,passed=passed))
            if passed:
                table.to_csv(output/'accepted_sensitivity.csv',index=False)
                result=dict(status='passed',fingerprint=digest,accepted_max_step_seconds=step,
                    verified_against_max_step_seconds=finer,levels=levels,pilot_start_scenarios=len(tasks),
                    position_threshold_m=cfg['convergence']['position_threshold_m'],
                    velocity_threshold_m_s=cfg['convergence']['velocity_threshold_m_s'])
                atomic_json(output/'convergence.json',result)
                status_json(output/'status.json',result)
                return result
            coarse=fine;step=finer
    atomic_json(output/'convergence.json',dict(status='failed',levels=levels))
    raise RuntimeError('Numerical convergence thresholds not met')
