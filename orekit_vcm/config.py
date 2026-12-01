"""Неизменяемые настройки сценариев Orekit/VCM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


SampleName = Literal["10", "100"]


@dataclass(frozen=True, slots=True)
class ForceScenario:
    """Набор сил Orekit; degree и order EGM2008 задаются явно."""

    name: str = "full_70x70"
    gravity_degree: int = 70
    gravity_order: int = 70
    drag: bool = True
    sun: bool = True
    moon: bool = True
    srp: bool = True
    earth_radiation: bool = True
    solid_tides: bool = True
    ocean_tides: bool = True
    relativity: bool = True

    def __post_init__(self) -> None:
        if self.gravity_degree < 2 or not 0 <= self.gravity_order <= self.gravity_degree:
            raise ValueError("EGM2008 degree/order must satisfy degree >= 2 and 0 <= order <= degree.")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Пути и общие настройки одного воспроизводимого запуска."""

    sample: SampleName
    data_root: Path = Path("data/vcm/orekit_ekf_v2")
    results_root: Path = Path("results/orekit_vcm/orekit_ekf_v2_split/orekit")
    scenario: ForceScenario = ForceScenario()
    process_noise: float = 0.0
    max_pairs: int | None = None

    @property
    def observations_path(self) -> Path:
        return self.data_root / f"validation_{self.sample}_observations.parquet"

    @property
    def output_dir(self) -> Path:
        return self.results_root / f"validation_{self.sample}" / self.scenario.name
