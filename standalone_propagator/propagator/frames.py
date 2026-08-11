"""Преобразования времени и систем координат для пропагатора."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
from astropy import units as u
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation, get_body_barycentric
from astropy.coordinates.builtin_frames.intermediate_rotation_transforms import (
    cirs_to_itrs_mat,
    gcrs_to_cirs_mat,
)
from astropy.time import Time
from astropy.utils import iers

from .constants import OMEGA_EARTH

iers.conf.auto_max_age = None
iers.conf.auto_download = False
iers.conf.iers_degraded_accuracy = "warn"


def datetime_from_epoch_seconds(epoch_seconds: float, t_seconds: float) -> datetime:
    """Вернуть UTC datetime для смещения `t_seconds` от UNIX-эпохи `epoch_seconds`."""
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=epoch_seconds)
    return epoch + timedelta(seconds=t_seconds)


@lru_cache(maxsize=8192)
def gcrs_to_itrs_rotation(epoch_seconds: float, t_seconds: float) -> np.ndarray:
    """Матрица поворота из GCRS в ITRS для заданной UTC-эпохи."""
    obstime = Time(epoch_seconds + t_seconds, format="unix", scale="utc")
    return np.asarray(cirs_to_itrs_mat(obstime) @ gcrs_to_cirs_mat(obstime), dtype=float)


def body_position_gcrs(body: str, epoch_seconds: float, t_seconds: float) -> np.ndarray:
    """Положение Солнца или Луны относительно центра Земли в GCRS [м]."""
    obs_time = Time(datetime_from_epoch_seconds(epoch_seconds, t_seconds))
    body_bary = get_body_barycentric(body, obs_time)
    earth_bary = get_body_barycentric("earth", obs_time)
    return (body_bary.xyz - earth_bary.xyz).to(u.m).value


def co_rotating_atmosphere_velocity_gcrs(
    epoch_seconds: float,
    t_seconds: float,
    r_gcrs_m: np.ndarray,
) -> np.ndarray:
    """Скорость атмосферы, жёстко вращающейся с Землёй, в GCRS [м/с].

    Вектор `OMEGA_EARTH` задан вдоль оси z земной системы ITRS. Прецессия,
    нутация и полярное движение учитываются ориентацией ITRS; изменения самой
    угловой скорости и ветры атмосферы в этой простой модели не учитываются.
    """
    rotation = gcrs_to_itrs_rotation(float(epoch_seconds), float(t_seconds))
    r_itrs_m = rotation @ np.asarray(r_gcrs_m, dtype=float)
    return rotation.T @ np.cross(OMEGA_EARTH, r_itrs_m)


def gcrs_position_to_geodetic(
    epoch_seconds: float,
    t_seconds: float,
    r_gcrs_m: np.ndarray,
) -> tuple[float, float, float]:
    """Вернуть геодезические широту, долготу [град] и высоту [м] для GCRS-позиции."""
    obs_time = Time(datetime_from_epoch_seconds(epoch_seconds, t_seconds))
    gcrs = GCRS(
        obstime=obs_time,
        representation_type=CartesianRepresentation,
        x=float(r_gcrs_m[0]) * u.m,
        y=float(r_gcrs_m[1]) * u.m,
        z=float(r_gcrs_m[2]) * u.m,
    )
    itrs = gcrs.transform_to(ITRS(obstime=obs_time))
    loc = itrs.earth_location
    return (
        float(loc.lat.to_value(u.deg)),
        float(loc.lon.to_value(u.deg)),
        float(loc.height.to_value(u.m)),
    )
