"""Запуски comparison|ablation|all и отдельных моделей с --sample 10|100."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .data import load_sample
from .gravity_ablation import gravity_scenarios, run_gravity_convergence
from .planning import SAMPLES, STUDIES, DSGP4_SCENARIO, experiment_jobs, pilot_directory, report_directory
from .provenance import atomic_json, model_data_hashes
from .settings import DataPaths, ablation_scenarios
from .planning import prepare_dsgp4_output, dsgp4_model_provenance


def prepare(cfg: dict, paths: DataPaths, output: Path, sample: str) -> tuple[dict, dict]:
    """Проверить и сохранить план только выбранной выборки."""
    manifest_data = model_data_hashes(paths)
    obs, starts, pairs, manifest = load_sample(paths.vcm, sample)
    target = output / 'plans' / f'validation_{sample}'
    target.mkdir(parents=True, exist_ok=True)
    starts.to_parquet(target / 'starts.parquet', index=False)
    pairs.to_parquet(target / 'pairs.parquet', index=False)
    atomic_json(target / 'selection.json', dict(
        satellites=obs.norad_id.nunique(), starts=len(starts), pairs=len(pairs),
        policy='first VCM per 24h bin from passive segment start; reachable successors within 72h'))
    inputs = {'model_data': manifest_data, sample: manifest}
    scope = output / f'validation_{sample}'
    atomic_json(scope / 'input_provenance.json', inputs)
    atomic_json(scope / 'experiment.json', cfg)
    print(f'validation_{sample}: {len(starts)} стартов, {len(pairs)} пар', flush=True)
    return {sample: (obs, starts, pairs, manifest)}, inputs


def print_results(output: Path, sample: str, studies: tuple[str, ...],
                  notebooks: list[Path]) -> None:
    """Print verified coverage after both reports and notebooks are saved."""
    print(f'Команда выполнена успешно; выборка {sample} КА.', flush=True)
    notebook_paths={path.stem.removesuffix('_ru'):path for path in notebooks}
    for study in studies:
        report=report_directory(output,study,sample)
        manifest=report/'analysis_manifest.json'
        if not manifest.exists():
            continue
        result=json.loads(manifest.read_text('utf-8'))
        status='СЕРИЯ ЗАВЕРШЕНА' if result['status']=='complete' else 'СЕРИЯ НЕ ЗАВЕРШЕНА'
        print(f'{study}: {status}; общих успешных пар: {result["matched_pairs"]}.', flush=True)
        print(f'  Отчёт: {report / "report_ru.md"}', flush=True)
        if study in notebook_paths:
            print(f'  Ноутбук: {notebook_paths[study]}', flush=True)


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'fit-check', 'plan', 'pilot', 'run', 'comparison', 'ablation', 'report', 'all'])
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'experiment.json')
    parser.add_argument('--model', choices=['orekit', 'dsgp4'])
    parser.add_argument('--sample', choices=SAMPLES)
    gravity = gravity_scenarios()
    parser.add_argument('--scenario', choices=[*ablation_scenarios(), *gravity])
    parser.add_argument('--stop-after-starts', type=int)
    parser.add_argument('--dry-run', action='store_true', help='Показать план без расчёта и записи результатов')
    parser.add_argument('--all-starts', action='store_true', help='Для fit-check: проверить все начальные VCM без прогнозов')
    args = parser.parse_args()
    if args.command != 'check' and args.sample is None:
        parser.error('Укажите --sample 10 или --sample 100')
    if args.command == 'check' and args.sample is not None:
        parser.error('check — общая короткая проверка; для экспериментов укажите comparison, ablation или all')
    if args.stop_after_starts is not None and (args.stop_after_starts < 1 or args.command != 'run'):
        parser.error('--stop-after-starts задаёт положительное число только для команды run')
    if args.command != 'run' and (args.model or args.scenario):
        parser.error('--model и --scenario применяются только к команде run')
    if args.all_starts and args.command != 'fit-check':
        parser.error('--all-starts применяется только к fit-check')
    cfg, paths, output = load_config(args.config)
    if args.sample and args.sample not in cfg.get('samples', SAMPLES):
        parser.error('Выборка отключена в конфигурации')
    jobs = []
    if args.command in ('all', 'comparison', 'ablation', 'run'):
        try:
            jobs = experiment_jobs(args.sample, args.command, cfg['ablation']['scenarios'],
                                   model=args.model, scenario=args.scenario)
        except ValueError as exc:
            parser.error(str(exc))
    studies = (args.command,) if args.command in STUDIES else STUDIES
    if args.dry_run:
        if args.command == 'check':
            parser.error('--dry-run доступен для команд с выборкой')
        print(json.dumps(dict(command=args.command, sample=args.sample,
            pilot=str(pilot_directory(output, args.sample)), workers=cfg['workers'],
            jobs=[dict(sample=s, model=m, scenario=n, output=str(output / f'validation_{s}' / m / n))
                  for s, m, n in jobs],
            reports={study: str(report_directory(output, study, args.sample)) for study in studies}),
            ensure_ascii=False, indent=2))
        return
    if args.command == 'check':
        from .smoke import run_smoke
        run_smoke(cfg, paths, output)
        return
    if args.command == 'fit-check':
        from .fit_check import run_fit_check
        result = run_fit_check(cfg, paths, output, sample=args.sample, all_starts=args.all_starts)
        if result['status'] != 'passed':
            raise SystemExit(1)
        return
    from .analysis import build_reports
    from .notebooks import write_notebooks
    if args.command == 'report':
        build_reports(cfg, output, sample=args.sample)
        notebooks=write_notebooks(args.config.resolve(), sample=args.sample)
        print_results(output,args.sample,STUDIES,notebooks)
        return
    loaded, inputs = prepare(cfg, paths, output, args.sample)
    if args.command == 'plan':
        return
    convergence = None
    if args.command == 'pilot' or any(model == 'orekit' for _, model, _ in jobs):
        from .convergence import run_convergence
        # Один общий пилот сил даёт одинаковый шаг и совместимый full для обоих этапов.
        convergence = run_convergence(cfg, paths, pilot_directory(output, args.sample), inputs,
                                      sample=args.sample)
        if convergence['status'] != 'passed':
            raise RuntimeError('Full runs require a passed convergence pilot')
    from .runner import run_model
    integrator = ({**cfg['integrator'], 'max_step_seconds': convergence['accepted_max_step_seconds']}
                  if convergence else cfg['integrator'])
    scenarios = {**ablation_scenarios(), **gravity}
    obs, starts, pairs, manifest = loaded[args.sample]

    def check_gravity_convergence() -> dict:
        print(f'validation_{args.sample}: пилот сходимости для усечений EGM2008', flush=True)
        result = run_gravity_convergence(
            cfg, paths, pilot_directory(output, args.sample) / 'gravity',
            sample=args.sample, obs=obs, starts=starts, pairs=pairs,
            inputs=dict(vcm=manifest, model_data=inputs['model_data'], scope='gravity_convergence'),
            initial_step=convergence['accepted_max_step_seconds'])
        print(f'Усечения EGM2008: максимальный шаг {result["accepted_max_step_seconds"]:g} с', flush=True)
        return result

    if args.command == 'pilot':
        if any(name in gravity for name in cfg['ablation']['scenarios']):
            check_gravity_convergence()
        return
    bstar = None
    bmanifest = None
    if any(model == 'dsgp4' for _, model, _ in jobs):
        from .bstar import load_bstar
        bstar, bmanifest = load_bstar(paths.bstar, args.sample, obs.reset_index(), manifest)
    if args.command in ('all', 'comparison'):
        chosen = starts.groupby('norad_id', sort=False).head(1)
        run_model(model='dsgp4', scenario=DSGP4_SCENARIO, sample=args.sample, obs=obs, starts=chosen,
            pairs=pairs.loc[pairs.start_id.isin(chosen.start_id)], paths=paths, forces=scenarios['full'],
            integrator=integrator, fit_settings=cfg['fit'], bstar=bstar,
            input_provenance=dict(vcm=manifest, bstar=bmanifest, model_data=inputs['model_data'],
                                  dsgp4_model=dsgp4_model_provenance()),
            output=prepare_dsgp4_output(pilot_directory(output, args.sample) / 'dsgp4_first_starts'), workers=cfg['workers'])
    gravity_convergence = None
    for sample, model, name in jobs:
        provenance = dict(vcm=manifest, model_data=inputs['model_data'])
        job_integrator = integrator
        if model == 'orekit':
            if name in gravity and gravity_convergence is None:
                gravity_convergence = check_gravity_convergence()
            pilot = gravity_convergence if name in gravity else convergence
            provenance['convergence'] = pilot
            job_integrator = {**integrator, 'max_step_seconds': pilot['accepted_max_step_seconds']}
        target = output / f'validation_{sample}' / model / name
        if model == 'dsgp4':
            provenance['bstar'] = bmanifest
            provenance['dsgp4_model'] = dsgp4_model_provenance()
            target = prepare_dsgp4_output(target)
        run_model(model=model, scenario=name, sample=sample, obs=obs, starts=starts, pairs=pairs,
            paths=paths, forces=scenarios.get(name, scenarios['full']), integrator=job_integrator,
            fit_settings=cfg['fit'], bstar=bstar, input_provenance=provenance,
            output=target, workers=cfg['workers'],
            stop_after_starts=args.stop_after_starts)
    build_reports(cfg, output, sample=args.sample, studies=studies)
    notebooks=write_notebooks(args.config.resolve(), sample=args.sample, studies=studies)
    print_results(output,args.sample,studies,notebooks)


if __name__ == '__main__':
    main()
