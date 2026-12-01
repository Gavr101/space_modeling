"""План запусков: размер выборки задаётся независимо от типа эксперимента."""
from __future__ import annotations

from pathlib import Path

SAMPLES = ('10', '100')
STUDIES = ('comparison', 'ablation')
DSGP4_SCENARIO = 'fit_lm'


def experiment_jobs(sample: str, command: str, scenarios: list[str], *,
                    model: str | None = None, scenario: str | None = None
                    ) -> list[tuple[str, str, str]]:
    """Вернуть (выборка, модель, сценарий), считая общий Orekit/full один раз."""
    if sample not in SAMPLES:
        raise ValueError(f'Unsupported sample: {sample}')
    if command not in ('all', 'comparison', 'ablation', 'run'):
        raise ValueError(f'Unsupported experiment command: {command}')
    comparison = [(sample, 'orekit', 'full'), (sample, 'dsgp4', DSGP4_SCENARIO)]
    ablation = [(sample, 'orekit', name) for name in scenarios]
    jobs = comparison if command == 'comparison' else ablation if command == 'ablation' else list(dict.fromkeys(comparison + ablation))
    if command == 'run':
        if model not in (None, 'orekit', 'dsgp4') or model == 'dsgp4' and scenario:
            raise ValueError('dSGP4 has no force-ablation scenarios')
        jobs = [job for job in jobs if (model is None or job[1] == model)
                and (scenario is None or job[2] == scenario)]
    elif model is not None or scenario is not None:
        raise ValueError('Model/scenario filters belong to the run command')
    if not jobs:
        raise ValueError('No experiment matches the requested model/scenario')
    return jobs


def pilot_directory(root: Path, sample: str) -> Path:
    return root / 'pilot' / f'validation_{sample}'


def report_directory(root: Path, study: str, sample: str | None = None) -> Path:
    """Без sample сохранить чтение прежних смешанных отчётов/короткой проверки."""
    folder = root / 'reports'
    return folder / f'validation_{sample}' / study if sample else folder / study


def archive_directory(path: Path, label: str) -> Path:
    """Preserve an obsolete generated directory beside the current output.

    Resolve both paths before moving anything; never replace an existing archive.
    The operation is a single filesystem rename, not a recursive copy/delete.
    """
    from datetime import datetime, timezone
    path = path.resolve()
    parent = path.parent
    target = parent / 'archive' / f'{path.name}_{label}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}'
    if not target.resolve().is_relative_to(parent) or path == parent:
        raise ValueError('Archive target outside result parent')
    target.parent.mkdir(exist_ok=True)
    path.rename(target)
    print(f'Archived previous output: {target}', flush=True)
    return target


def prepare_dsgp4_output(path: Path) -> Path:
    """Preserve obsolete results or an incompatible empty failed checkpoint.

    A failed run with no committed parts has nothing to resume. Archive its
    manifest rather than requiring the user to delete it after a code repair.
    Completed current-protocol parts still require exact source compatibility.
    """
    import json
    from ._lm import FIT_PROTOCOL
    from .provenance import source_hashes
    manifest = path / 'manifest.json'
    if manifest.exists():
        configuration = json.loads(manifest.read_text('utf-8'))['configuration']
        obsolete = configuration.get('inputs', {}).get('dsgp4_model', {}).get('protocol') != FIT_PROTOCOL
        empty_incompatible = (bool(configuration.get('sources'))
            and configuration['sources'] != source_hashes('dsgp4')
            and not any((path/'parts').glob('*.json')))
        if obsolete or empty_incompatible:
            lock = path / 'running.lock'
            if lock.exists():
                import psutil
                if psutil.pid_exists(int(lock.read_text())):
                    raise RuntimeError('Previous dSGP4 calculation is still running')
            archive_directory(path, 'before_equinoctial_fit' if obsolete else 'empty_before_code_repair')
    return path


def dsgp4_model_provenance() -> dict:
    """Record kernel code, including locally installed deep-space support."""
    import hashlib
    import dsgp4
    from ._lm import FIT_PROTOCOL
    root = Path(dsgp4.__file__).parent
    return dict(protocol=FIT_PROTOCOL, kernel_sources={
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))})
