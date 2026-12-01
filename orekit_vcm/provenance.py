"""Model-specific identities: changing dSGP4 must not invalidate Orekit."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from .data import file_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OREKIT_MODULES = ('__init__', 'ekf', 'checkpoint', 'config', 'covariance', 'data', 'metrics',
    'orekit_backend', 'sqrt_ekf', 'worker', 'process_worker', 'results', 'plotting', 'provenance', 'selection')
SGP4_MODULES = ('__init__', 'config', 'ekf', 'checkpoint', 'covariance', 'data', 'metrics', 'bstar',
    'dsgp4_backend', 'sgp4_worker', 'sgp4_errors', 'process_worker', 'sqrt_ekf', 'results', 'plotting', 'provenance', 'selection')
COMMON_PACKAGES = ('numpy', 'scipy', 'pandas', 'pyarrow', 'matplotlib', 'orekit-jpype', 'JPype1', 'jdk4py')

def fingerprint_key(value: dict) -> str:
    """Stable identity of the explicit computation configuration."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

def environment(engine: str) -> dict:
    """Pin only packages executed by this model, plus Python/OS."""
    packages = COMMON_PACKAGES + (('torch', 'dsgp4') if engine == 'dsgp4' else ())
    return {'python': sys.version, 'platform': platform.platform(),
            'packages': {p: importlib.metadata.version(p) for p in packages}}

def code_hashes(engine: str) -> dict:
    """Explicit module closure; dSGP4 backend/runner are absent from Orekit."""
    modules = SGP4_MODULES if engine == 'dsgp4' else OREKIT_MODULES
    scripts = ('run_dsgp4_vcm',) if engine == 'dsgp4' else (
        'run_orekit_full_baseline', 'run_orekit_vcm_10', 'run_orekit_vcm_100',
        'run_orekit_gravity_sweep', 'run_orekit_force_ablation')
    paths = [*[PROJECT_ROOT/'orekit_vcm'/f'{m}.py' for m in modules],
             *[PROJECT_ROOT/'experiments'/f'{m}.py' for m in scripts],
             *[PROJECT_ROOT/'propagator'/f'{m}.py' for m in
                ('orekit_baseline', 'forces', 'constants', 'propagation', '__init__')]]
    return {str(p.relative_to(PROJECT_ROOT)): file_sha256(p) for p in paths}

def model_data(engine: str) -> dict:
    """Orekit model resources; dSGP4 uses Orekit solely for frame transforms."""
    import orekit_jpype
    import jdk4py
    from propagator.orekit_baseline import DEFAULT_EGM2008_FILE, DEFAULT_OREKIT_DATA_PATH
    resources = {str(p.relative_to(DEFAULT_OREKIT_DATA_PATH)): file_sha256(p)
        for p in sorted(DEFAULT_OREKIT_DATA_PATH.rglob('*')) if p.is_file()}
    if not resources:
        raise FileNotFoundError('Orekit data directory is empty/missing')
    jars = Path(orekit_jpype.__file__).parent/'jars'
    result = {'orekit_files_sha256': resources,
              'java_release_sha256': file_sha256(Path(jdk4py.JAVA_HOME)/'release'),
              'jars_sha256': {p.name: file_sha256(p) for p in sorted(jars.glob('*.jar'))}}
    if engine == 'orekit':
        result['egm2008_sha256'] = file_sha256(DEFAULT_EGM2008_FILE)
    return result
