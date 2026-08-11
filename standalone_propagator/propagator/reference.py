"""Загрузка опорных орбит EOF и SP3 для демонстраций пропагатора."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.time import Time

from .eof import eof_state_samples
from .sp3 import sp3_state_samples


@dataclass(frozen=True, slots=True)
class ReferenceOrbit:
    """Опорная орбита в GCRS с состояниями `[r, v]` в единицах SI."""

    epochs: Time
    states: np.ndarray
    name: str

    @property
    def epoch_seconds(self) -> np.ndarray:
        """Вернуть эпохи как POSIX-время UTC [с]."""
        return np.asarray(self.epochs.unix, dtype=float)


def load_reference_orbit(
    path: str | Path,
    *,
    name: str | None = None,
    satellite_id: str | None = None,
    duration_hours: float = 12.0,
    step_seconds: float = 60.0,
) -> ReferenceOrbit:
    """Загрузить EOF или SP3 и преобразовать состояние в GCRS и SI.

    Функция предназначена для воспроизводимых примеров и проверки модели.
    Она не выполняет выбор измерений и не связана с определением орбиты.
    """
    source = Path(path)
    suffixes = "".join(source.suffixes).lower()
    if source.suffix.lower() == ".eof":
        epochs, states = eof_state_samples(
            source,
            duration_hours=duration_hours,
            step_seconds=step_seconds,
        )
    elif ".sp3" in suffixes or source.suffix.lower() == ".zip":
        if satellite_id is None:
            raise ValueError("satellite_id is required for an SP3 reference orbit.")
        epochs, states = sp3_state_samples(
            source,
            satellite_id=satellite_id,
            duration_hours=duration_hours,
            step_seconds=step_seconds,
        )
    else:
        raise ValueError(f"Unsupported reference orbit format: {source}")
    states_array = np.asarray(states, dtype=float)
    if states_array.ndim != 2 or states_array.shape[1] != 6:
        raise ValueError(f"Reference states must have shape (N, 6), got {states_array.shape}.")
    return ReferenceOrbit(epochs=epochs, states=states_array, name=name or source.name)
