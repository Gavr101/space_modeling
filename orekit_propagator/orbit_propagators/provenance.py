"""Хеши конфигурации, исходников, данных и используемой среды."""
from __future__ import annotations
from dataclasses import asdict, is_dataclass
from importlib.metadata import version
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .data import file_sha256
from .storage import atomic_text


def json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value,(Path,pd.Timestamp)):
        return str(value)
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def canonical(value: object) -> str:
    return json.dumps(value,default=json_default,sort_keys=True,ensure_ascii=False,allow_nan=False)


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path,canonical(value))


def status_json(path: Path, value: object) -> None:
    """Статус — индикатор; завершённость определяется проверенными частями."""
    try:
        atomic_json(path,value)
    except OSError as exc:
        print(f'Предупреждение: не удалось обновить {path}: {exc}; '
              'состояние расчёта восстанавливается по сохранённым частям.',file=sys.stderr,flush=True)


def finite_diagnostics(value):
    """Нефинитная диагностика — строка; расчётные состояния проверяются отдельно."""
    if isinstance(value,dict):
        return {k:finite_diagnostics(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [finite_diagnostics(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return str(value)
    return value


def environment(model: str) -> dict:
    packages=['numpy','orekit-jpype','jdk4py','jpype1','pandas','pyarrow']
    if model=='dsgp4':
        packages+=['dsgp4','torch','scipy','sgp4']
    return dict(python=sys.version,platform=platform.platform(),
                packages={p:version(p) for p in packages})


def source_hashes(model: str) -> dict[str,str]:
    names=['settings.py','runtime.py','propagation.py','data.py','runner.py','provenance.py',
           'storage.py','resume.py']
    names+=['orekit.py','_orekit_forces.py'] if model=='orekit' else ['sgp4.py','_lm.py','errors.py','bstar.py']
    root=Path(__file__).parent
    return {name:file_sha256(root/name) for name in names}


def model_data_hashes(paths) -> dict[str,str]:
    files=[paths.gravity_file]+sorted(p for p in paths.orekit_data.rglob('*') if p.is_file())
    return {str(p.relative_to(paths.orekit_data)) if p.is_relative_to(paths.orekit_data)
            else p.name:file_sha256(p) for p in files}
