"""Долгий локальный запуск: проверка, пилот, две серии, отчёты и ноутбуки.

При перезапуске безопасно использует только завершённые совместимые части.
Каждая итерация видна в консоли и одновременно сохраняется в журнале.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback
from orbit_propagators.config import load_config
from orbit_propagators.provenance import atomic_json,status_json,file_sha256


def main() -> None:
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8',line_buffering=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).parent/'experiment.json')
    parser.add_argument('--sample',choices=['10','100'],required=True)
    args=parser.parse_args()
    config=args.config.resolve();cfg,paths,root=load_config(config)
    if args.sample not in cfg.get('samples',['10','100']):
        parser.error('Выборка отключена в конфигурации')
    scope=root/f'validation_{args.sample}'
    scope.mkdir(parents=True,exist_ok=True)
    project=Path(__file__).resolve().parent
    status=scope/'study_status.json'
    def update(phase: str, **extra) -> None:
        status_json(status,dict(phase=phase,sample=args.sample,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra))
        print(f'Выборка {args.sample} КА; этап: {phase}',flush=True)
    def run_logged(command: list[str], log_path: Path) -> int:
        with log_path.open('a',encoding='utf-8') as log:
            with subprocess.Popen(command,cwd=project,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'}) as child:
                for line in child.stdout:
                    print(line,end='',flush=True);log.write(line);log.flush()
                return child.wait()
    try:
        update('verification')
        returncode=run_logged([sys.executable,'-u','-m','pytest','-q','-p','no:faulthandler','tests',
                '--basetemp',str(scope/'verification_tmp'),'--junitxml',str(scope/'verification.xml')],scope/'verification.log')
        atomic_json(scope/'verification.json',dict(passed=returncode==0,
            log_sha256=file_sha256(scope/'verification.log'),junit_sha256=file_sha256(scope/'verification.xml')))
        if returncode:
            raise RuntimeError('Scientific/protocol verification failed; see verification.log')
        update('experiments')
        returncode=run_logged([sys.executable,'-u','-m','orbit_propagators','all','--sample',args.sample,'--config',str(config)],scope/'run.log')
        if returncode:
            raise RuntimeError('Experiment process failed; see run.log and scenario diagnostics')
        update('complete')
    except BaseException as exc:
        update('failed',message=str(exc),traceback=traceback.format_exc())
        # Preserve an inspectable, executed report even after an interrupted computation.
        from orbit_propagators.analysis import build_reports
        from orbit_propagators.notebooks import write_notebooks
        try:
            build_reports(cfg,root,sample=args.sample)
            write_notebooks(config,sample=args.sample)
        except Exception:
            (scope/'report_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':
    main()
