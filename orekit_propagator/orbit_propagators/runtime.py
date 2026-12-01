"""Локальная JVM, UTC и полные преобразования PV между EME2000/TEME."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import os
import numpy as np
from .settings import DataPaths

_DATA: tuple[str, str] | None = None


def ensure_vm() -> None:
    import jpype
    if not jpype.isJVMStarted():
        import jdk4py
        import orekit_jpype
        os.environ['JAVA_HOME'] = str(jdk4py.JAVA_HOME)
        library = Path(jdk4py.JAVA_HOME) / ('bin/server/jvm.dll' if os.name == 'nt' else 'lib/server/libjvm.so')
        orekit_jpype.initVM(jvmpath=str(library))


def configure_data(paths: DataPaths) -> None:
    """Один проверенный контекст данных на процесс; смена контекста запрещена."""
    global _DATA
    ensure_vm()
    key = (str(paths.orekit_data.resolve()), str(paths.gravity_file.resolve()))
    if _DATA == key:
        return
    if _DATA is not None:
        raise RuntimeError('Different Orekit data require a separate process')
    if not paths.orekit_data.is_dir() or not paths.gravity_file.is_file():
        raise FileNotFoundError(f'Missing Orekit data: {key}')
    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler
    from org.orekit.forces.gravity.potential import GravityFieldFactory, ICGEMFormatReader
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.clearProviders()
    manager.addProvider(DirectoryCrawler(File(key[0])))
    manager.addProvider(DirectoryCrawler(File(str(paths.gravity_file.parent.resolve()))))
    GravityFieldFactory.clearPotentialCoefficientsReaders()
    # Match only the explicitly configured EGM2008, never another field in orekit-data.
    import re
    GravityFieldFactory.addPotentialCoefficientsReader(ICGEMFormatReader(re.escape(paths.gravity_file.name), False))
    _DATA = key


def absolute_date(epoch_seconds: float):
    """Календарный UTC из POSIX, без сдвига J2000 на POSIX-разность."""
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    dt = datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc)
    return AbsoluteDate(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                        dt.second + dt.microsecond / 1e6, TimeScalesFactory.getUTC())


def get_frame(name: str):
    from org.orekit.frames import FramesFactory
    factories = dict(EME2000=FramesFactory.getEME2000, TEME=FramesFactory.getTEME,
                     GCRF=FramesFactory.getGCRF)
    if name not in factories:
        raise ValueError(f'Unsupported frame: {name}')
    return factories[name]()


def transform_state(state: np.ndarray, date, source: str, target: str) -> np.ndarray:
    """Преобразовать r,v с производной вращения системы, а не только вращением v."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.utils import PVCoordinates
    pv = PVCoordinates(Vector3D(*map(float, state[:3])), Vector3D(*map(float, state[3:])))
    pv = get_frame(source).getTransformTo(get_frame(target), date).transformPVCoordinates(pv)
    r, v = pv.getPosition(), pv.getVelocity()
    return np.array([r.getX(), r.getY(), r.getZ(), v.getX(), v.getY(), v.getZ()])
