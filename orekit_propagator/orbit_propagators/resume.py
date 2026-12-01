"""Допуски возобновления для проверенных правок записи и замера времени.

Старые подписи и части не переписываются. Реальные исходники нового процесса
фиксируются отдельно. Любое изменение данных, численного кода или настроек
по-прежнему требует нового каталога результатов.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from .provenance import atomic_json, canonical, file_sha256, fingerprint


# Only these exact before/after files have been reviewed as an I/O-only repair.
# These are actual SHA-256 values, never substituted by source_hashes().
REPAIRED_SOURCES = {
    'provenance.py': ('ad83cc2699d9d12b4c6534d4b752eb4418c52d9a9400ab45ba0955d831389b43', 'c4fab455f3ba0a5fb9793ee48d56e6be8ae7304d5f3855f5c755a7874d4bb590'),
    'runner.py': ('ca07592fda11e2d78f24f35cb4b1e2869ed3cf39da595c0dc27637bcaff4ba76', '252919eb8525f9166989473b426f015d1e77be0d153a75cd854b1e73e4be3856'),
    'convergence.py': ('2e7b720c361576819088705ee3a2b868d5f6f12e71641d9d54d7a3d2b4d17579', '2e1321ec9893b89159906a4f3c0d874731307cca2df6d45eef9d8890c6ec1d8f'),
}
STORAGE_SHA256 = '046d1f153daebf9bc5342b8974ac1dd0d74f4ab73219c24653996824cc9ca996'
REPAIR = 'windows-storage-2026-11-03'
TIMING = 'orekit-segment-timing'
# The observer preserves the integration path and the sampled states.
TIMING_SOURCES = {
    'runner.py': (REPAIRED_SOURCES['runner.py'][1], '529283d42595897b76200d5d62434d5c2e036764abec5024b8f013eb71522678'),
    'orekit.py': ('d5325b9d84e2194a9b93f2f8bd011e853d90faf467183d940bd3973e4d5fe129',
                  '21f945ca353939a0926e3a35a5ad4e914688cedc3ca61a1606eb54646f72b9ab'),
}
PRE_TIMING_RESUME = '5c22508df5ca82383065e9bece3e7abc865603bede01179c11b01ac0533f52b9'


def storage_repair_compatible(old: dict, current: dict) -> bool:
    """Разрешить только перечисленную замену I/O, сравнив всё остальное."""
    candidate = deepcopy(old)
    previous = candidate.get('sources', {})
    actual = current.get('sources', {})
    if set(actual) != set(previous) | {'storage.py', 'resume.py'}:
        return False
    if {'storage.py', 'resume.py'} & set(previous):
        return False
    if actual.get('storage.py') != STORAGE_SHA256 or not actual.get('resume.py'):
        return False
    for name in ('provenance.py', 'runner.py'):
        before, after = REPAIRED_SOURCES[name]
        if previous.get(name) != before or actual.get(name) != after:
            return False
        previous[name] = after
    previous.update({name: actual[name] for name in ('storage.py', 'resume.py')})
    if 'pilot_source' in candidate:
        before, after = REPAIRED_SOURCES['convergence.py']
        if candidate['pilot_source'] != before or current.get('pilot_source') != after:
            return False
        candidate['pilot_source'] = after
    return canonical(candidate) == canonical(current)


def timing_compatibility(old: dict, current: dict) -> str | None:
    """Сравнить с ревизией до замеров, сохранив хеши исполнения в журнале."""
    predecessor = deepcopy(current)
    sources = predecessor['sources']
    if sources.get('resume.py') != file_sha256(Path(__file__)):
        return None
    for name, (before, after) in TIMING_SOURCES.items():
        if name == 'orekit.py' and name not in sources:
            continue
        if sources.get(name) != after:
            return None
        sources[name] = before
    sources['resume.py'] = PRE_TIMING_RESUME
    if canonical(old) == canonical(predecessor):
        return TIMING
    if storage_repair_compatible(old, predecessor):
        return f'{REPAIR}+{TIMING}'
    return None


def checkpoint_manifest(output: Path, configuration: dict) -> tuple[str, str]:
    """Вернуть исходный ID расчёта и отдельный ID исполняемой ревизии."""
    manifest = output / 'manifest.json'
    execution = fingerprint(configuration)
    calculation = execution
    compatibility = 'exact'
    if manifest.exists():
        saved = json.loads(manifest.read_text('utf-8'))
        calculation = saved['fingerprint']
        if fingerprint(saved['configuration']) != calculation:
            raise ValueError(f'Corrupted manifest: {manifest}')
        if calculation != execution:
            old = saved['configuration']
            compatibility = REPAIR if storage_repair_compatible(old, configuration) else timing_compatibility(old, configuration)
            if compatibility is None:
                raise RuntimeError(f'Incompatible resume: {output}; use a new output directory')
    else:
        atomic_json(manifest, dict(fingerprint=calculation, configuration=configuration))
    audit = dict(calculation_fingerprint=calculation, execution_fingerprint=execution,
                 compatibility=compatibility, sources=configuration['sources'])
    if 'pilot_source' in configuration:
        audit['pilot_source'] = configuration['pilot_source']
    revision = fingerprint(audit)
    target = output / 'execution_revisions' / f'{revision}.json'
    if target.exists():
        if json.loads(target.read_text('utf-8')) != audit:
            raise ValueError(f'Corrupted execution revision: {target}')
    else:
        atomic_json(target, audit)
    return calculation, revision
