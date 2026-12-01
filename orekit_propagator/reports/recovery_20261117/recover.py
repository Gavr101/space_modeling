"""Execute and audit the approved recovery; never change numerical settings."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4

PROJECT=Path(__file__).resolve().parents[2]
FOLDER=Path(__file__).resolve().parent
ROOT=PROJECT/'results/study'
sys.path.insert(0,str(PROJECT))

from orbit_propagators.provenance import atomic_json


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def update(phase, **extra):
    value=dict(phase=phase,updated_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**extra)
    atomic_json(FOLDER/'progress.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def run(command, name):
    update(name,command=[str(item) for item in command])
    log=FOLDER/f'{name}.log'
    with log.open('a',encoding='utf-8') as stream:
        stream.write(f'\nStarted {datetime.now(timezone.utc).isoformat()}\n')
        stream.flush()
        result=subprocess.run(command,cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT,
                              env={**os.environ,'PYTHONIOENCODING':'utf-8','MPLBACKEND':'Agg'})
    atomic_json(FOLDER/f'{name}_result.json',dict(returncode=result.returncode,log=str(log)))
    if result.returncode:
        raise RuntimeError(f'{name} failed ({result.returncode}); see {log}')


def immutable_paths():
    paths=[]
    for sample in ('10','100'):
        for model in ('orekit','dsgp4'):
            if sample=='100' and model=='dsgp4':
                continue
            for output in sorted((ROOT/f'validation_{sample}'/model).iterdir()):
                if output.name=='archive' or not (output/'manifest.json').is_file():
                    continue
                paths.append(output/'manifest.json')
                paths.extend(sorted((output/'parts').glob('*.json')))
                paths.extend(sorted((output/'parts').glob('*.parquet')))
        pilot=ROOT/f'pilot/validation_{sample}'
        paths.append(pilot/'manifest.json')
        for level in sorted(pilot.glob('max_step_*')):
            paths.extend(sorted(level.glob('*.json')))
            paths.extend(sorted(level.glob('*.npz')))
    return paths


def snapshot(paths, phase):
    records={}
    for index,path in enumerate(paths,1):
        records[str(path.relative_to(PROJECT))]=sha(path)
        if index%2000==0:
            update(phase,checked=index,total=len(paths))
    return records


def verify_notebook(path):
    notebook=json.loads(path.read_text('utf-8'))
    cells=[cell for cell in notebook['cells'] if cell['cell_type']=='code']
    errors=[output for cell in cells for output in cell.get('outputs',[]) if output['output_type']=='error']
    if errors or any(cell.get('execution_count') is None for cell in cells):
        raise RuntimeError(f'Notebook did not execute cleanly: {path}')
    return dict(path=str(path),code_cells=len(cells),errors=len(errors))


def verify_results():
    import numpy as np
    import pandas as pd
    checks=[]
    for sample,study,expected in [('10','ablation',11917),('100','comparison',218074)]:
        report=ROOT/f'reports/validation_{sample}/{study}'
        manifest=json.loads((report/'analysis_manifest.json').read_text('utf-8'))
        coverage=pd.read_csv(report/'coverage.csv')
        if manifest['status']!='complete' or not coverage.status.eq('complete').all():
            raise RuntimeError(f'Incomplete report: {report}')
        if not coverage.completed_pairs.eq(expected).all() or not coverage.pending_pairs.eq(0).all():
            raise RuntimeError(f'Unexpected coverage: {report}')
        checks.append(dict(sample=sample,study=study,status=manifest['status'],
                           matched_pairs=manifest['matched_pairs'],coverage=coverage.to_dict('records')))
    dsgp4=ROOT/'validation_100/dsgp4/fit_lm'
    frame=pd.read_parquet(dsgp4/'predictions.parquet')
    planned=pd.read_parquet(ROOT/'plans/validation_100/pairs.parquet')
    if frame.pair_id.duplicated().any() or set(frame.pair_id)!=set(planned.pair_id):
        raise RuntimeError('dSGP4 predictions do not exactly cover the selected pairs')
    if frame.start_id.nunique()!=14118:
        raise RuntimeError('dSGP4 start coverage differs from 14118')
    if not np.isfinite(frame.loc[frame.status.eq('ok'),[f'predicted_{i}_si' for i in range(6)]].to_numpy()).all():
        raise RuntimeError('Successful predictions contain nonfinite states')
    from orbit_propagators._lm import FIT_PROTOCOL
    manifest=json.loads((dsgp4/'manifest.json').read_text('utf-8'))
    if manifest['configuration']['inputs']['dsgp4_model']['protocol']!=FIT_PROTOCOL:
        raise RuntimeError('Unexpected dSGP4 protocol')
    independent_dr=[];independent_dv=[];parts=[]
    for path in sorted((dsgp4/'parts').glob('*.json')):
        meta=json.loads(path.read_text('utf-8'))
        if meta['fingerprint']!=manifest['fingerprint']:
            raise RuntimeError(f'Wrong calculation fingerprint: {path}')
        if meta['status']=='ok':
            d=meta['diagnostics']
            independent_dr.append(d['independent_position_residual_m'])
            independent_dv.append(d['independent_velocity_residual_m_s'])
            if d['protocol']!=FIT_PROTOCOL or d['position_residual_m']>.001 or d['velocity_residual_m_s']>1e-6:
                raise RuntimeError(f'Invalid initial fit: {path}')
        parts.append(path)
    if max(independent_dr)>.001 or max(independent_dv)>1e-6 or len(parts)!=14118:
        raise RuntimeError('Independent fit checks or committed start count failed')
    notebooks=[verify_notebook(PROJECT/f'notebooks/validation_{sample}/{study}_ru.ipynb')
               for sample,study in [('10','ablation'),('10','comparison'),('100','comparison')]]
    return dict(reports=checks,notebooks=notebooks,starts=frame.start_id.nunique(),pairs=len(frame),
                statuses=frame.status.value_counts().to_dict(),
                independent_position_residual_max_m=max(independent_dr),
                independent_velocity_residual_max_m_s=max(independent_dv))


def main(finish_only=False):
    FOLDER.mkdir(parents=True,exist_ok=True)
    test_temp=PROJECT.parent/'tmp'/f'recovery_full_tests_{uuid4().hex}'
    if finish_only:
        if json.loads((FOLDER/'tests_result.json').read_text('utf-8'))['returncode']!=0:
            raise RuntimeError('Postprocessing requires passed verification')
        if not (FOLDER/'immutable_before.json').exists():
            raise RuntimeError('Postprocessing requires the original integrity snapshot')
    else:
        run([sys.executable,'-B','-u','-m','pytest','tests','-q','-p','no:cacheprovider','-p','no:faulthandler',
             '--basetemp',str(test_temp),'--junitxml',str(FOLDER/'tests.xml'),'--tb=short'],'tests')
    saved=FOLDER/'immutable_before.json'
    if not saved.exists():
        update('snapshot_before')
        atomic_json(saved,snapshot(immutable_paths(),'snapshot_before'))
    before=json.loads(saved.read_text('utf-8'))
    archive_record=FOLDER/'archive_candidates.json'
    if not archive_record.exists():
        candidates={}
        for rel in ['validation_100/dsgp4/fit_lm','pilot/validation_100/dsgp4_first_starts']:
            source=ROOT/rel
            candidates[rel]={str(path.relative_to(source)):sha(path) for path in sorted(source.rglob('*')) if path.is_file()}
        atomic_json(archive_record,candidates)
    # run.ps1 forwards these exact arguments. Invoke Python directly when the
    # host disables PowerShell scripts, without changing execution policy.
    if finish_only:
        # The calculation completed before restricted loopback prevented the
        # notebook kernel from starting. Reuse every part and assert no submit.
        run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'verify-resume'],'comparison_100')
        atomic_json(FOLDER/'resume_without_computation_result.json',
                    dict(returncode=0,verified_by='comparison_100.log',numerical_submissions=0))
    else:
        run([sys.executable,'-B','-u','-m','orbit_propagators','comparison','--sample','100',
             '--config',str(PROJECT/'experiment.json')],'comparison_100')
    run([sys.executable,'-B','-u','-m','orbit_propagators','report','--sample','10',
         '--config',str(PROJECT/'experiment.json')],'report_10')
    update('verify_results')
    checks=verify_results()
    atomic_json(FOLDER/'results_checks.json',checks)
    if not finish_only:
        run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'verify-resume'],'resume_without_computation')
    update('snapshot_after')
    after=snapshot([PROJECT/path for path in before],'snapshot_after')
    differences=[path for path in before if before[path]!=after[path]]
    if differences:
        raise RuntimeError(f'Existing results changed: {differences[:10]}')
    candidates=json.loads(archive_record.read_text('utf-8'));archives=[]
    for rel,files in candidates.items():
        original=ROOT/rel
        matches=[path for path in (original.parent/'archive').glob(f'{original.name}_*')
                 if (path/'manifest.json').exists() and sha(path/'manifest.json')==files['manifest.json']]
        if len(matches)!=1:
            raise RuntimeError(f'Cannot identify preserved archive: {rel}')
        archive=matches[0]
        if any(not (archive/path).is_file() or sha(archive/path)!=digest for path,digest in files.items()):
            raise RuntimeError(f'Archive bytes differ: {archive}')
        archives.append(dict(original=str(original),archive=str(archive),preserved_files=len(files)))
    result=dict(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),
                immutable_files=len(before),changed_immutable_files=0,archives=archives,**checks)
    atomic_json(FOLDER/'summary.json',result)
    archive_lines='\n'.join(f'- `{item["archive"]}`: {item["preserved_files"]} файлов.' for item in archives)
    (FOLDER/'report_ru.md').write_text(
        '# Восстановление экспериментов 17 ноября 2026 года\n\n'
        'Абляция на 10 КА была завершена до восстановления: предупреждение IPKernelApp '
        'сообщало о TCP-соединении Jupyter, а не об ошибке ячеек.\n\n'
        'Сравнение на 100 КА остановилось при атомарной замене status.json: Windows вернула WinError 5. '
        'Конкретный источник отказа по журналу не установлен. Трассировка старой записи и неполный '
        'манифест согласуются с работой старого процесса после обновления файлов. Новый процесс '
        'использует существующую запись с повторными попытками; сбой индикатора статуса не прерывает расчёт.\n\n'
        'В среде восстановления PowerShell-скрипты запрещены, поэтому использован эквивалентный запуск '
        'модуля Python без изменения политики Windows. После окончания расчётов ограничение локальных '
        'соединений остановило запуск Jupyter; выполнение ноутбуков завершено вне ограниченной среды. '
        'При продолжении подача новых численных задач была запрещена проверкой.\n\n'
        'Отчётность исправлена: полнота определяется проверенными стартами и парами; '
        'повреждённые расчётные части по-прежнему вызывают ошибку. Команда выводит итог и пути к артефактам.\n\n'
        'По выбору пользователя 55 старых стартов dSGP4 и прежний пилот сохранены в архиве. '
        'Серия dSGP4 рассчитана актуальным алгоритмом. Длительные расчёты Orekit не повторялись.\n\n'
        f'Сохранено побайтно {len(before)} исходных файлов результатов и пилотов; изменений нет.\n\n'
        'Архивы:\n\n'+archive_lines+'\n\n'
        'Команды comparison/100 и report/10 завершились с кодом 0. '
        'Повтор comparison/100 выполнен с запретом подачи новых численных задач; код 0. '
        'Полный набор тестов: tests.xml. Проверки результатов: results_checks.json.\n\n'
        'Итоговое покрытие, исключения и проверка начального состояния:\n\n```json\n'+
        json.dumps(checks,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')
    update('complete',summary=str(FOLDER/'summary.json'))


if __name__=='__main__':
    if sys.argv[1:]==['verify-resume']:
        from concurrent.futures import ProcessPoolExecutor
        def forbid_submission(*args,**kwargs):
            raise AssertionError('A completed experiment submitted a new numerical task')
        ProcessPoolExecutor.submit=forbid_submission
        from orbit_propagators.__main__ import main as cli
        sys.argv=['orbit_propagators','comparison','--sample','100','--config',str(PROJECT/'experiment.json')]
        cli()
    else:
        try:
            main(finish_only=sys.argv[1:]==['finish-only'])
        except BaseException as exc:
            update('failed',message=str(exc),traceback=traceback.format_exc())
            raise
