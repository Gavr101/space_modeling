"""Типизированные настройки; состояние не хранится в настройках КА. Единицы SI."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MU_EARTH = 3.986004418e14  # m^3/s^2, прежняя модель
R_EARTH = 6378136.3  # m, прежняя модель


@dataclass(frozen=True)
class DataPaths:
    orekit_data: Path = ROOT / "data/orekit-data"
    gravity_file: Path = ROOT / "data/egm2008_70x70.gfc"
    vcm: Path = ROOT / "data/vcm"
    bstar: Path = ROOT / "data/vcm/bstar_history"


@dataclass(frozen=True)
class SpacecraftParameters:
    mass_kg: float = 1.0
    area_m2: float = 1.0
    drag_coefficient: float = 2.2
    reflectivity_coefficient: float = 1.3

    def __post_init__(self) -> None:
        if not all(np.isfinite(v) and v > 0 for v in self.__dict__.values()):
            raise ValueError("Physical parameters must be finite and positive")


@dataclass(frozen=True)
class SpaceWeather:
    f10: float
    average_f10: float
    average_ap: float

    def __post_init__(self) -> None:
        if not (np.isfinite([self.f10, self.average_f10, self.average_ap]).all()
                and self.f10 > 0 and self.average_f10 > 0 and 0 <= self.average_ap <= 400):
            raise ValueError("F10/F10A > 0 sfu, Ap in [0,400] required")


@dataclass(frozen=True)
class IntegratorSettings:
    position_tolerance_m: float = 1e-8
    min_step_seconds: float = .001
    max_step_seconds: float = 30.0

    def __post_init__(self) -> None:
        if not (np.isfinite(list(self.__dict__.values())).all()
                and self.position_tolerance_m > 0
                and 0 < self.min_step_seconds <= self.max_step_seconds):
            raise ValueError("Invalid integrator settings")


@dataclass(frozen=True)
class ForceSettings:
    gravity_degree: int = 70
    gravity_order: int = 70
    density_model: Literal['nrlmsise00', 'exp'] | None = 'nrlmsise00'
    third_body_sun: bool = True
    third_body_moon: bool = True
    solar_radiation_pressure: bool = True
    earth_radiation_model: bool = True
    tide_model: bool = True
    ocean_tides: bool = True
    relativity: bool = True

    def __post_init__(self) -> None:
        if not 2 <= self.gravity_degree <= 70 or not 0 <= self.gravity_order <= self.gravity_degree:
            raise ValueError("Packaged EGM2008 supports 2 <= degree <= 70, order <= degree")
        if self.density_model not in ('nrlmsise00', 'exp', None):
            raise ValueError("Unknown atmosphere")


def ablation_scenarios() -> dict[str, ForceSettings]:
    """Полная модель, восемь отключений, экспонента rho=1.225 exp(-h/8500)."""
    full = ForceSettings()
    fields = dict(drag='density_model', sun='third_body_sun', moon='third_body_moon',
                  srp='solar_radiation_pressure', earth_radiation='earth_radiation_model',
                  solid_tides='tide_model', ocean_tides='ocean_tides', relativity='relativity')
    return {'full': full, **{f'no_{name}': replace(full, **{field: None if name == 'drag' else False})
                            for name, field in fields.items()},
            'exponential_atmosphere': replace(full, density_model='exp')}


@dataclass(frozen=True)
class Sgp4FitSettings:
    bstar: float
    norad_id: int = 99999
    max_nfev: int = 300
    ftol: float = 1e-12
    xtol: float = 1e-12
    gtol: float = 1e-12
    position_threshold_m: float = .001
    velocity_threshold_m_s: float = 1e-6

    def __post_init__(self) -> None:
        if not np.isfinite(self.bstar):
            raise ValueError("A finite historical B* is required; zero and negative are allowed")
        if self.max_nfev < 1 or not all(np.isfinite(v) and v > 0 for v in
                (self.ftol, self.xtol, self.gtol, self.position_threshold_m, self.velocity_threshold_m_s)):
            raise ValueError("Invalid LM settings")
