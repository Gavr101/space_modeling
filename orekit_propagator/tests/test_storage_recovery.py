"""Файловая блокировка Windows, целостность commit и точное возобновление."""
from concurrent.futures import Future
from copy import deepcopy
import ctypes
import json
import os
from pathlib import Path
import threading

import numpy as np
import pandas as pd
import pytest

from orbit_propagators.provenance import atomic_json, fingerprint, source_hashes
from orbit_propagators.resume import (
    PRE_TIMING_RESUME, REPAIRED_SOURCES, STORAGE_SHA256, TIMING_SOURCES,
    checkpoint_manifest, storage_repair_compatible, timing_compatibility,
)


@pytest.mark.skipif(os.name != 'nt', reason='Windows file sharing semantics')
def test_json_retries_real_windows_lock_and_readers_see_complete_file(tmp_path):
    from ctypes import wintypes
    path = tmp_path / 'status.json'
    atomic_json(path, {'iteration': 910})
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL
    # A reader shares reads and writes, but temporarily denies delete/replace.
    handle = api.CreateFileW(str(path), 0x80000000, 1 | 2, None, 3, 0x80, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    started = threading.Event()
    errors = []
    def write():
        started.set()
        try:
            atomic_json(path, {'iteration': 911, 'payload': 'complete' * 1000})
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=write)
    thread.start()
    try:
        assert started.wait(2.)
        # The writer cannot publish while the actual Windows handle is open.
        thread.join(.15)
        assert thread.is_alive()
        assert json.loads(path.read_text('utf-8')) == {'iteration': 910}
        assert list(tmp_path.glob('*.json')) == [path]
    finally:
        api.CloseHandle(handle)
        thread.join(7.)
    assert not thread.is_alive() and not errors
    assert json.loads(path.read_text('utf-8'))['iteration'] == 911
    assert list(tmp_path.iterdir()) == [path]


def test_permanent_denial_preserves_previous_json_and_is_bounded(tmp_path, monkeypatch):
    import orbit_propagators.storage as storage
    path = tmp_path / 'status.json'
    atomic_json(path, {'iteration': 910})
    def denied(self, target):
        exc = PermissionError('denied')
        exc.winerror = 5
        raise exc
    monkeypatch.setattr(Path, 'replace', denied)
    original = storage.replace_with_retry
    monkeypatch.setattr(storage, 'replace_with_retry', lambda source, target: original(source, target, timeout=.025))
    with pytest.raises(PermissionError):
        atomic_json(path, {'iteration': 911})
    assert json.loads(path.read_text('utf-8')) == {'iteration': 910}
    assert list(tmp_path.iterdir()) == [path]


def test_unrelated_io_error_is_not_retried(tmp_path, monkeypatch):
    import orbit_propagators.storage as storage
    def full_disk(self, target):
        raise OSError(28, 'No space left')
    monkeypatch.setattr(Path, 'replace', full_disk)
    monkeypatch.setattr(storage.time, 'sleep', lambda delay: pytest.fail('Non-lock error was retried'))
    with pytest.raises(OSError, match='No space left'):
        atomic_json(tmp_path / 'part.json', {'complete': True})
    assert not list(tmp_path.iterdir())


def signatures(pilot=False, *, timing=False):
    current = dict(sources=source_hashes('orekit' if pilot else 'dsgp4'),
                   inputs={'vcm': 'original'}, environment={'python': 'same'},
                   settings={'tolerance': 1e-8}, start_ids=['s'], pair_ids=['p'])
    if pilot:
        current['pilot_source'] = REPAIRED_SOURCES['convergence.py'][1]
    if not timing:
        for name, (before, _) in TIMING_SOURCES.items():
            if name in current['sources']:
                current['sources'][name] = before
        current['sources']['resume.py'] = PRE_TIMING_RESUME
    old = deepcopy(current)
    del old['sources']['storage.py'], old['sources']['resume.py']
    for name in ('provenance.py', 'runner.py'):
        old['sources'][name] = REPAIRED_SOURCES[name][0]
    if pilot:
        old['pilot_source'] = REPAIRED_SOURCES['convergence.py'][0]
    return old, current


@pytest.mark.parametrize('pilot', [False, True])
def test_io_only_resume_keeps_original_manifest_and_audits_actual_code(tmp_path, pilot):
    old, current = signatures(pilot)
    path = tmp_path / 'manifest.json'
    atomic_json(path, dict(fingerprint=fingerprint(old), configuration=old))
    original = path.read_bytes()
    calculation, revision = checkpoint_manifest(tmp_path, current)
    assert calculation == fingerprint(old) != fingerprint(current)
    assert path.read_bytes() == original
    audit = json.loads((tmp_path / 'execution_revisions' / f'{revision}.json').read_text('utf-8'))
    assert audit['sources'] == current['sources']
    assert audit['execution_fingerprint'] == fingerprint(current)
    assert audit['compatibility'] == 'windows-storage-2026-11-03'
    assert checkpoint_manifest(tmp_path, current) == (calculation, revision)


@pytest.mark.parametrize('change', ['vcm', 'settings', 'environment', 'plan', 'dsgp4', 'runner', 'storage', 'extra'])
def test_resume_rejects_any_change_beyond_reviewed_io_patch(tmp_path, change):
    old, current = signatures()
    if change == 'vcm': current['inputs']['vcm'] = 'different'
    elif change == 'settings': current['settings']['tolerance'] = 1e-7
    elif change == 'environment': current['environment']['python'] = 'different'
    elif change == 'plan': current['pair_ids'] = ['other']
    elif change == 'extra': current['sources']['extra.py'] = 'unreviewed'
    else: current['sources'][{'dsgp4': 'sgp4.py', 'runner': 'runner.py', 'storage': 'storage.py'}[change]] = 'unreviewed'
    atomic_json(tmp_path / 'manifest.json', dict(fingerprint=fingerprint(old), configuration=old))
    with pytest.raises(RuntimeError, match='Incompatible resume'):
        checkpoint_manifest(tmp_path, current)
    assert not (tmp_path / 'execution_revisions').exists()


def test_pilot_source_and_manifest_corruption_are_rejected(tmp_path):
    old, current = signatures(pilot=True)
    current['pilot_source'] = 'unreviewed'
    assert not storage_repair_compatible(old, current)
    atomic_json(tmp_path / 'manifest.json', dict(fingerprint='wrong', configuration=old))
    with pytest.raises(ValueError, match='Corrupted manifest'):
        checkpoint_manifest(tmp_path, current)


def test_reviewed_hashes_are_exact_current_sources():
    from orbit_propagators.data import file_sha256
    import orbit_propagators
    package = Path(orbit_propagators.__file__).parent
    for name, (_, expected) in (REPAIRED_SOURCES | TIMING_SOURCES).items():
        assert file_sha256(package / name) == expected
    assert file_sha256(package / 'storage.py') == STORAGE_SHA256


@pytest.mark.parametrize('pilot', [False, True])
def test_timing_revision_resumes_both_historical_signatures(pilot):
    old, predecessor = signatures(pilot)
    _, current = signatures(pilot, timing=True)
    assert timing_compatibility(predecessor, current) == 'orekit-segment-timing'
    assert timing_compatibility(old, current) == 'windows-storage-2026-11-03+orekit-segment-timing'
    current['settings']['tolerance'] *= 10
    assert timing_compatibility(predecessor, current) is None


def test_status_denial_does_not_abort_committed_start_and_resume_skips_it(tmp_path, monkeypatch, capsys):
    import orbit_propagators.runner as runner
    import orbit_propagators.provenance as provenance
    from orbit_propagators import DataPaths, ablation_scenarios
    from orbit_propagators.data import STATE_COLUMNS
    rows = dict(norad_id=[1, 1], epoch_utc=pd.to_datetime(['2023-01-01', '2023-01-02'], utc=True))
    rows.update({name: [float(i + 1), float(i + 2)] for i, name in enumerate(STATE_COLUMNS)})
    rows.update({name: [1., 1.] for name in ['ballistic_coefficient_m2_kg', 'srp_coefficient_m2_kg', 'f10', 'average_f10', 'average_ap']})
    obs = pd.DataFrame(rows, index=['s', 'r'])
    starts = pd.DataFrame({'start_id': ['s']})
    pairs = pd.DataFrame(dict(start_id=['s'], pair_id=['p'], reference_observation_id=['r'], horizon_s=[60.]))
    class ImmediatePool:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def submit(self, function, request):
            future = Future(); future.set_result(function(request)); return future
    monkeypatch.setattr(runner, 'ProcessPoolExecutor', ImmediatePool)
    monkeypatch.setattr(runner, 'forecast_task', lambda request: dict(status='ok', states=np.zeros((1, 6)), elapsed_seconds=.01))
    strict = provenance.atomic_json
    def deny_status(path, value):
        if path.name == 'status.json': raise PermissionError('locked status')
        strict(path, value)
    monkeypatch.setattr(provenance, 'atomic_json', deny_status)
    kwargs = dict(model='orekit', scenario='full', sample='10', obs=obs, starts=starts, pairs=pairs,
                  paths=DataPaths(), forces=ablation_scenarios()['full'], integrator={}, fit_settings={},
                  bstar=None, input_provenance={}, output=tmp_path, workers=1)
    runner.run_model(**kwargs)
    table, parts = runner.read_parts(tmp_path)
    assert len(table) == len(parts) == 1
    assert parts[0]['status'] == 'ok' and parts[0]['execution_revision']
    original = (tmp_path / 'parts/s.json').read_bytes()
    monkeypatch.setattr(runner, 'forecast_task', lambda request: pytest.fail('Completed start was recalculated'))
    runner.run_model(**kwargs)
    assert (tmp_path / 'parts/s.json').read_bytes() == original
    assert 'locked status' in capsys.readouterr().err


def test_failed_status_write_preserves_original_computation_error(tmp_path, monkeypatch):
    import orbit_propagators.provenance as provenance
    def denied(path, value): raise PermissionError('locked status')
    monkeypatch.setattr(provenance, 'atomic_json', denied)
    with pytest.raises(RuntimeError, match='original calculation failure'):
        try:
            raise RuntimeError('original calculation failure')
        except RuntimeError:
            provenance.status_json(tmp_path / 'status.json', {'status': 'failed'})
            raise
