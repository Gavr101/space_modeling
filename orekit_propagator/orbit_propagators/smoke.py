"""Короткая проверка всей цепочки без запуска полных экспериментальных серий."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load_sample
from .bstar import load_bstar
from .settings import ablation_scenarios
from .gravity_ablation import gravity_scenarios
from .planning import DSGP4_SCENARIO, prepare_dsgp4_output, dsgp4_model_provenance
from .runner import run_model,read_parts
from .provenance import atomic_json,model_data_hashes
from .analysis import build_reports


def run_smoke(cfg: dict, paths, root: Path) -> Path:
    """По два КА (минимальный/максимальный e), два конечных VCM; все силы.

    Проверяются 30/15 с (или заданный шаг и его половина), dSGP4 и отчёты.
    Этот расчёт не заменяет обязательный пилот первого старта каждого КА.
    """
    root=root.parent/'checks';root.mkdir(parents=True,exist_ok=True)
    smoke_cfg={**cfg,'run_scope':'smoke'}
    available={**ablation_scenarios(), **gravity_scenarios()}
    scenarios={name:available[name] for name in cfg['ablation']['scenarios']}
    loaded={};inputs=model_data_hashes(paths)
    coarse=float(cfg['integrator']['max_step_seconds']);fine=coarse/2
    for sample in ['10','100']:
        obs,starts,pairs,manifest=load_sample(paths.vcm,sample)
        first=starts.groupby('norad_id',sort=False).head(1).copy()
        e=obs.loc[first.start_id,'eccentricity'].to_numpy(float)
        chosen=first.iloc[list(dict.fromkeys([int(np.argmin(e)),int(np.argmax(e))]))]
        selected=pairs.loc[pairs.start_id.isin(chosen.start_id)].groupby('start_id',sort=False).head(2)
        loaded[sample]=(obs,chosen,selected,manifest)
    sensitivity=[]
    for step in [coarse,fine]:
        output=root/f'max_step_{step:g}s'
        for sample,(obs,starts,pairs,manifest) in loaded.items():
            target=output/f'plans/validation_{sample}';target.mkdir(parents=True,exist_ok=True)
            starts.to_parquet(target/'starts.parquet',index=False);pairs.to_parquet(target/'pairs.parquet',index=False)
            atomic_json(target/'selection.json',dict(scope='smoke',starts=len(starts),pairs=len(pairs),satellites=len(starts)))
            names=list(scenarios) if sample=='10' else ['full']
            for name in names:
                run_model(model='orekit',scenario=name,sample=sample,obs=obs,starts=starts,pairs=pairs,
                    paths=paths,forces=scenarios[name],integrator={**cfg['integrator'],'max_step_seconds':step},
                    fit_settings=cfg['fit'],bstar=None,input_provenance=dict(vcm=manifest,model_data=inputs,scope='smoke'),
                    output=output/f'validation_{sample}/orekit/{name}',workers=cfg['workers'])
            if step==coarse:
                bstar,bmanifest=load_bstar(paths.bstar,sample,obs.reset_index(),manifest)
                if sample=='100':
                    run_model(model='dsgp4',scenario=DSGP4_SCENARIO,sample=sample,obs=obs,starts=starts,pairs=pairs,
                        paths=paths,forces=scenarios['full'],integrator=cfg['integrator'],fit_settings=cfg['fit'],
                        bstar=bstar,input_provenance=dict(vcm=manifest,model_data=inputs,bstar=bmanifest,scope='smoke',
                                                        dsgp4_model=dsgp4_model_provenance()),
                        output=prepare_dsgp4_output(output/f'validation_{sample}/dsgp4/{DSGP4_SCENARIO}'),workers=cfg['workers'])
        atomic_json(output/'experiment.json',smoke_cfg)
    for sample,(obs,starts,pairs,manifest) in loaded.items():
        for name in (list(scenarios) if sample=='10' else ['full']):
            a,_=read_parts(root/f'max_step_{coarse:g}s/validation_{sample}/orekit/{name}')
            b,_=read_parts(root/f'max_step_{fine:g}s/validation_{sample}/orekit/{name}')
            a=a.set_index('pair_id').loc[pairs.pair_id];b=b.set_index('pair_id').loc[pairs.pair_id]
            if not a.status.eq('ok').all() or not b.status.eq('ok').all():
                raise RuntimeError('Smoke Orekit forecasts must all succeed')
            delta=a[[f'predicted_{j}_si' for j in range(6)]].to_numpy()-b[[f'predicted_{j}_si' for j in range(6)]].to_numpy()
            for j,pair_id in enumerate(pairs.pair_id):
                sensitivity.append(dict(sample=sample,scenario=name,pair_id=pair_id,
                    norad_id=int(pairs.norad_id.iloc[j]),horizon_s=float(pairs.horizon_s.iloc[j]),
                    position_sensitivity_m=float(np.linalg.norm(delta[j,:3])),
                    velocity_sensitivity_m_s=float(np.linalg.norm(delta[j,3:]))))
    table=pd.DataFrame(sensitivity);table.to_csv(root/'numerical_sensitivity.csv',index=False)
    dr=float(table.position_sensitivity_m.max());dv=float(table.velocity_sensitivity_m_s.max())
    passed=dr<=cfg['convergence']['position_threshold_m'] and dv<=cfg['convergence']['velocity_threshold_m_s']
    atomic_json(root/'check.json',dict(scope='smoke',passed=passed,max_position_sensitivity_m=dr,
        max_velocity_sensitivity_m_s=dv,pair_scenarios=len(table),
        note='Full all-satellite convergence pilot remains required before main runs'))
    # Sensitivities are explicitly marked as belonging to this short check.
    output=root/f'max_step_{coarse:g}s';(output/'pilot').mkdir(exist_ok=True)
    table.to_csv(output/'pilot/accepted_sensitivity.csv',index=False)
    build_reports(smoke_cfg,output)
    if not passed:
        raise RuntimeError('Short-check numerical thresholds failed')
    print(f'Короткая проверка пройдена: чувствительность {dr:.6g} м, {dv:.6g} м/с. '
          'Полные серии не запускались.',flush=True)
    return root
