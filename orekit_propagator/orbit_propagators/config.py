"""Один JSON для обеих серий, численного пилота, путей и отчётов."""
from __future__ import annotations
import json
from pathlib import Path
from .settings import DataPaths, IntegratorSettings, Sgp4FitSettings, ablation_scenarios
from .gravity_ablation import gravity_scenarios


def load_config(path: str | Path) -> tuple[dict,DataPaths,Path]:
    path=Path(path).resolve()
    cfg=json.loads(path.read_text('utf-8'))
    if cfg['format']!='orbit-study-v1' or cfg['seed']!=0 or not 1<=cfg['workers']<=64:
        raise ValueError('Unsupported study configuration')
    samples=cfg.get('samples',['10','100'])
    if not samples or len(set(samples))!=len(samples) or not set(samples).issubset({'10','100'}):
        raise ValueError('Supported samples are 10 and 100')
    if cfg['horizon_edges_hours'] != [0,.25,.5,1,2,4,8,16,32,72]:
        raise ValueError('Unexpected horizon bins')
    scenarios=cfg['ablation']['scenarios']
    original=set(ablation_scenarios())
    if len(scenarios)!=len(set(scenarios)) or set(scenarios) not in (original, original | gravity_scenarios().keys()):
        raise ValueError('Expected the original ablation scenarios, optionally with the complete gravity series')
    IntegratorSettings(**cfg['integrator'])
    Sgp4FitSettings(bstar=0.,**cfg['fit'])
    if cfg['fit']['position_threshold_m']>.001 or cfg['fit']['velocity_threshold_m_s']>1e-6:
        raise ValueError('This protocol requires initial fit <=1 mm and <=1e-6 m/s')
    if (cfg['convergence']['position_threshold_m']>1. or cfg['convergence']['velocity_threshold_m_s']>.001
            or cfg['convergence']['position_threshold_m']<=0 or cfg['convergence']['velocity_threshold_m_s']<=0
            or cfg['convergence']['maximum_halvings']<1):
        raise ValueError('Convergence requires positive limits <=1 m, <=0.001 m/s and >=1 refinement')
    paths=DataPaths(**{k:(path.parent/v).resolve() for k,v in cfg['paths'].items()})
    result=(path.parent/cfg['results']).resolve()
    if result==paths.vcm or result.is_relative_to(paths.vcm) or paths.vcm.is_relative_to(result):
        raise ValueError('Results must be separated from input data')
    return cfg,paths,result
