"""Загрузка эталонных орбит и выбор точек измерений."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.time import Time

from dynamics.eof import eof_state_samples
from dynamics.sp3 import sp3_state_samples

from .frames import gcrs_position_to_geodetic


@dataclass(frozen=True, slots=True)
class ReferenceOrbit:
    """Эталонная орбита в GCRS с состояниями `[r, v]` в SI."""

    epochs: Time
    states: np.ndarray
    name: str

    @property
    def epoch_seconds(self) -> np.ndarray:
        return np.asarray(self.epochs.unix, dtype=float)


@dataclass(frozen=True, slots=True)
class Measurement:
    """Одна точка измерения состояния КА."""

    epoch_seconds: float
    state: np.ndarray
    latitude_deg: float | None = None
    longitude_deg: float | None = None


def load_reference_orbit(
    path: str | Path,
    *,
    name: str | None = None,
    satellite_id: str | None = None,
    duration_hours: float = 12.0,
    step_seconds: float = 60.0,
) -> ReferenceOrbit:
    """Загрузить EOF или SP3 в общий формат `ReferenceOrbit`."""
    source = Path(path)
    suffixes = "".join(source.suffixes).lower()
    if source.suffix.lower() == ".eof":
        epochs, states = eof_state_samples(source, duration_hours=duration_hours, step_seconds=step_seconds)
    elif ".sp3" in suffixes or source.suffix.lower() == ".zip":
        if satellite_id is None:
            raise ValueError("satellite_id is required for SP3 reference orbit.")
        epochs, states = sp3_state_samples(
            source,
            satellite_id=satellite_id,
            duration_hours=duration_hours,
            step_seconds=step_seconds,
        )
    else:
        raise ValueError(f"Unsupported reference orbit format: {source}")
    return ReferenceOrbit(epochs=epochs, states=np.asarray(states, dtype=float), name=name or source.name)


def interpolate_reference_state(reference: ReferenceOrbit, epoch_seconds: float) -> np.ndarray:
    """Линейно интерполировать состояние эталонной орбиты по UNIX-времени."""
    source_t = reference.epoch_seconds
    if not source_t[0] <= epoch_seconds <= source_t[-1]:
        raise ValueError(
            f"Requested epoch {epoch_seconds} is outside reference coverage "
            f"[{source_t[0]}, {source_t[-1]}]."
        )
    return np.array(
        [np.interp(epoch_seconds, source_t, reference.states[:, axis]) for axis in range(6)],
        dtype=float,
    )


def find_latitude_crossings(
    reference: ReferenceOrbit,
    *,
    target_latitude_deg: float,
    max_count: int = 2,
) -> list[Measurement]:
    """Найти ближайшие отсчёты пересечения заданной геодезической широты."""
    epochs = reference.epoch_seconds
    latitudes = np.empty(reference.states.shape[0], dtype=float)
    longitudes = np.empty(reference.states.shape[0], dtype=float)
    epoch0 = float(epochs[0])
    for idx, state in enumerate(reference.states):
        lat, lon, _ = gcrs_position_to_geodetic(epoch0, float(epochs[idx] - epoch0), state[:3])
        latitudes[idx] = lat
        longitudes[idx] = lon

    values = latitudes - target_latitude_deg
    candidates: list[int] = []
    for idx in range(len(values) - 1):
        if values[idx] == 0.0 or values[idx] * values[idx + 1] <= 0.0:
            nearest = idx if abs(values[idx]) <= abs(values[idx + 1]) else idx + 1
            if not candidates or candidates[-1] != nearest:
                candidates.append(nearest)
        if len(candidates) >= max_count:
            break

    return [
        Measurement(
            epoch_seconds=float(epochs[idx]),
            state=reference.states[idx].copy(),
            latitude_deg=float(latitudes[idx]),
            longitude_deg=float(longitudes[idx]),
        )
        for idx in candidates
    ]


def first_measurements(reference: ReferenceOrbit, count: int = 2) -> list[Measurement]:
    """Взять первые `count` состояний как измерения, если пересечения широт не нужны."""
    count = min(count, reference.states.shape[0])
    return [
        Measurement(epoch_seconds=float(reference.epoch_seconds[idx]), state=reference.states[idx].copy())
        for idx in range(count)
    ]
