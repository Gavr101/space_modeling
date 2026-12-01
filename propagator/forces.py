"""Негравитационные и внешние гравитационные силы для `Spacecraft`."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

from dynamics.space_weather import (
    load_celestrak_space_weather_csv,
    quiet_space_weather_sample,
    sample_space_weather,
)

from .constants import (
    AU_METERS,
    EARTH_IR_FLUX_W_M2,
    MU_MOON,
    MU_SUN,
    R_EARTH,
    R_SUN,
    SOLAR_PRESSURE_AT_1AU,
    SOLID_EARTH_LOVE_K2,
    SPEED_OF_LIGHT,
)
from .frames import (
    body_position_gcrs,
    co_rotating_atmosphere_velocity_gcrs,
    datetime_from_epoch_seconds,
    gcrs_position_to_geodetic,
)

try:
    from nrlmsise00 import msise_model as _nrlmsise_model
except Exception:  # pragma: no cover - опциональная зависимость
    _nrlmsise_model = None

DensityModel = Literal["nrlmsise00", "exp"] | None


@lru_cache(maxsize=8)
def _cached_space_weather_records(path: str):
    """Загрузить CSSI/CelesTrak space weather один раз на файл."""
    return load_celestrak_space_weather_csv(path)


@dataclass(frozen=True, slots=True)
class SpacecraftParameters:
    """Баллистические параметры КА.

    mass_kg: масса аппарата [кг].
    drag_coefficient: коэффициент аэродинамического сопротивления Cd.
    reflectivity_coefficient: коэффициент отражения Cr для SRP/излучения Земли.
    area_m2: эффективная площадь [м^2].
    """

    mass_kg: float = 5.0
    drag_coefficient: float = 2.2
    reflectivity_coefficient: float = 1.3
    area_m2: float = 0.05


@dataclass(frozen=True, slots=True)
class ForceSettings:
    """Набор сил собственного пропагатора."""

    gravity_degree: int = 8
    gravity_order: int = 8
    density_model: DensityModel = "nrlmsise00"
    third_body_sun: bool = True
    third_body_moon: bool = True
    solar_radiation_pressure: bool = False
    earth_radiation_model: bool = False
    tide_model: bool = False
    ocean_tides: bool = False
    relativity: bool = False

    def __post_init__(self) -> None:
        if self.gravity_degree < 2:
            raise ValueError("gravity_degree must be at least 2 for EGM2008.")
        if self.gravity_order < 0:
            raise ValueError("gravity_order must be non-negative.")
        if self.gravity_order > self.gravity_degree:
            raise ValueError("gravity_order must be <= gravity_degree.")
        if self.density_model not in {"nrlmsise00", "exp", None}:
            raise ValueError("density_model must be 'nrlmsise00', 'exp' or None.")


def third_body_acceleration(r_sc_m: np.ndarray, r_body_m: np.ndarray, mu_body: float) -> np.ndarray:
    """Дифференциальное ускорение третьего тела в геоцентрической системе [м/с^2]."""
    d_sc_body = r_body_m - r_sc_m
    return mu_body * (
        d_sc_body / np.linalg.norm(d_sc_body) ** 3
        - r_body_m / np.linalg.norm(r_body_m) ** 3
    )


def exponential_density_kg_m3(r_gcrs_m: np.ndarray) -> float:
    """Простая экспоненциальная плотность атмосферы [кг/м^3]."""
    altitude_m = max(0.0, float(np.linalg.norm(r_gcrs_m) - R_EARTH))
    return float(1.225 * np.exp(-altitude_m / 8500.0))


def nrlmsise_density_kg_m3(
    *,
    epoch_seconds: float,
    t_seconds: float,
    r_gcrs_m: np.ndarray,
    space_weather_file: str | Path | None,
) -> float:
    """Плотность NRLMSISE-00 [кг/м^3].

    Ошибки данных не маскируются другой моделью атмосферы: такой переход сделал
    бы эксперимент невоспроизводимым при неизменном `density_model`.
    """
    if _nrlmsise_model is None:
        raise RuntimeError("NRLMSISE-00 is selected, but the nrlmsise00 package is not installed.")

    dt = datetime_from_epoch_seconds(epoch_seconds, t_seconds)
    lat_deg, lon_deg, altitude_m = gcrs_position_to_geodetic(epoch_seconds, t_seconds, r_gcrs_m)
    altitude_km = max(0.0, altitude_m / 1000.0)

    if space_weather_file is None:
        weather = quiet_space_weather_sample()
    else:
        records = _cached_space_weather_records(str(Path(space_weather_file).resolve()))
        weather = sample_space_weather(dt, records)

    try:
        out = _nrlmsise_model(
            dt,
            altitude_km,
            lat_deg,
            lon_deg,
            weather.f107a,
            weather.f107,
            weather.ap,
            method="gtd7d",
        )
        densities = out[0] if isinstance(out, tuple) else out
        return float(densities[5] * 1000.0)
    except Exception as exc:
        raise RuntimeError(f"NRLMSISE-00 density calculation failed at {dt.isoformat()}.") from exc


def drag_acceleration(
    state_gcrs: np.ndarray,
    *,
    epoch_seconds: float,
    t_seconds: float,
    parameters: SpacecraftParameters,
    density_model: DensityModel,
    space_weather_file: str | Path | None,
) -> np.ndarray:
    """Аэродинамическое сопротивление `-0.5*Cd*A/m*rho*|v_rel|*v_rel` [м/с^2]."""
    if density_model is None:
        return np.zeros(3, dtype=float)

    r = state_gcrs[:3]
    v = state_gcrs[3:]
    if density_model == "nrlmsise00":
        rho = nrlmsise_density_kg_m3(
            epoch_seconds=epoch_seconds,
            t_seconds=t_seconds,
            r_gcrs_m=r,
            space_weather_file=space_weather_file,
        )
    else:
        rho = exponential_density_kg_m3(r)

    if not np.isfinite(rho) or rho < 0.0:
        raise RuntimeError(f"Atmospheric density must be finite and non-negative, got {rho!r}.")

    atmosphere_velocity = co_rotating_atmosphere_velocity_gcrs(epoch_seconds, t_seconds, r)
    v_rel = v - atmosphere_velocity
    speed = float(np.linalg.norm(v_rel))
    if speed < 1e-9:
        return np.zeros(3, dtype=float)
    factor = 0.5 * parameters.drag_coefficient * parameters.area_m2 / parameters.mass_kg
    return -factor * rho * speed * v_rel


def circle_overlap_area(radius_a: float, radius_b: float, distance: float) -> float:
    """Площадь пересечения двух угловых дисков."""
    if distance >= radius_a + radius_b:
        return 0.0
    if distance <= abs(radius_a - radius_b):
        return float(np.pi * min(radius_a, radius_b) ** 2)

    arg_a = np.clip((distance**2 + radius_a**2 - radius_b**2) / (2.0 * distance * radius_a), -1.0, 1.0)
    arg_b = np.clip((distance**2 + radius_b**2 - radius_a**2) / (2.0 * distance * radius_b), -1.0, 1.0)
    area_a = radius_a**2 * np.arccos(arg_a)
    area_b = radius_b**2 * np.arccos(arg_b)
    area_c = 0.5 * np.sqrt(
        max(
            0.0,
            (-distance + radius_a + radius_b)
            * (distance + radius_a - radius_b)
            * (distance - radius_a + radius_b)
            * (distance + radius_a + radius_b),
        )
    )
    return float(area_a + area_b - area_c)


def conical_srp_illumination_factor(r_sc_m: np.ndarray, r_sun_m: np.ndarray) -> float:
    """Доля видимого солнечного диска в конической модели тени Земли."""
    sun_distance = float(np.linalg.norm(r_sun_m))
    sc_distance = float(np.linalg.norm(r_sc_m))
    if sun_distance < 1.0 or sc_distance <= R_EARTH:
        return 0.0

    sun_hat = r_sun_m / sun_distance
    projection = float(np.dot(r_sc_m, sun_hat))
    if projection >= 0.0:
        return 1.0

    sun_from_sc = r_sun_m - r_sc_m
    sun_from_sc_distance = float(np.linalg.norm(sun_from_sc))
    if sun_from_sc_distance < 1.0:
        return 1.0

    earth_from_sc = -r_sc_m
    cos_separation = float(np.dot(sun_from_sc, earth_from_sc) / (sun_from_sc_distance * sc_distance))
    separation = float(np.arccos(np.clip(cos_separation, -1.0, 1.0)))
    earth_angular_radius = float(np.arcsin(np.clip(R_EARTH / sc_distance, 0.0, 1.0)))
    sun_angular_radius = float(np.arcsin(np.clip(R_SUN / sun_from_sc_distance, 0.0, 1.0)))

    overlap = circle_overlap_area(earth_angular_radius, sun_angular_radius, separation)
    sun_disk_area = np.pi * sun_angular_radius**2
    if sun_disk_area <= 0.0:
        return 1.0
    return float(np.clip(1.0 - overlap / sun_disk_area, 0.0, 1.0))


def solar_radiation_pressure_acceleration(
    state_gcrs: np.ndarray,
    *,
    epoch_seconds: float,
    t_seconds: float,
    parameters: SpacecraftParameters,
) -> np.ndarray:
    """Ускорение от давления солнечного излучения с конической тенью [м/с^2]."""
    r = state_gcrs[:3]
    r_sun = body_position_gcrs("sun", epoch_seconds, t_seconds)
    illumination = conical_srp_illumination_factor(r, r_sun)
    if illumination <= 0.0:
        return np.zeros(3, dtype=float)

    d_sun_sc = r - r_sun
    distance = float(np.linalg.norm(d_sun_sc))
    if distance < 1.0:
        return np.zeros(3, dtype=float)
    pressure = SOLAR_PRESSURE_AT_1AU * (AU_METERS / distance) ** 2
    factor = pressure * parameters.reflectivity_coefficient * parameters.area_m2 / parameters.mass_kg
    return illumination * factor * d_sun_sc / distance


def earth_radiation_acceleration(state_gcrs: np.ndarray, parameters: SpacecraftParameters) -> np.ndarray:
    """Изотропное ИК-излучение Земли как простая радиальная модель [м/с^2]."""
    r = state_gcrs[:3]
    radius = float(np.linalg.norm(r))
    if radius <= R_EARTH:
        return np.zeros(3, dtype=float)
    flux = EARTH_IR_FLUX_W_M2 * (R_EARTH / radius) ** 2
    pressure = flux / SPEED_OF_LIGHT
    factor = pressure * parameters.reflectivity_coefficient * parameters.area_m2 / parameters.mass_kg
    return factor * r / radius


def degree2_solid_tide_body_acceleration(
    r_sc_m: np.ndarray,
    r_body_m: np.ndarray,
    mu_body: float,
) -> np.ndarray:
    """Ускорение твёрдотельного прилива степени 2 от одного внешнего тела [м/с^2]."""
    r_norm = float(np.linalg.norm(r_sc_m))
    body_norm = float(np.linalg.norm(r_body_m))
    if r_norm <= R_EARTH or body_norm < 1.0:
        return np.zeros(3, dtype=float)

    body_hat = r_body_m / body_norm
    projection = float(np.dot(r_sc_m, body_hat))
    coefficient = SOLID_EARTH_LOVE_K2 * mu_body * R_EARTH**5 / body_norm**3
    return 0.5 * coefficient * (
        6.0 * projection * body_hat / r_norm**5
        - 15.0 * projection**2 * r_sc_m / r_norm**7
        + 3.0 * r_sc_m / r_norm**5
    )


def solid_earth_tide_acceleration(
    state_gcrs: np.ndarray,
    *,
    epoch_seconds: float,
    t_seconds: float,
) -> np.ndarray:
    """Приливная поправка от Луны и Солнца в GCRS [м/с^2]."""
    from .frames import gcrs_to_itrs_rotation

    rotation = gcrs_to_itrs_rotation(float(epoch_seconds), float(t_seconds))
    r_itrs = rotation @ state_gcrs[:3]
    r_moon_itrs = rotation @ body_position_gcrs("moon", epoch_seconds, t_seconds)
    r_sun_itrs = rotation @ body_position_gcrs("sun", epoch_seconds, t_seconds)
    a_itrs = (
        degree2_solid_tide_body_acceleration(r_itrs, r_moon_itrs, MU_MOON)
        + degree2_solid_tide_body_acceleration(r_itrs, r_sun_itrs, MU_SUN)
    )
    return rotation.T @ a_itrs
