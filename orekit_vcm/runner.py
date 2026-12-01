"""Оркестрация пар VCM; backend инъецируется, чтобы не скрывать ошибки Orekit."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .data import VcmPair
from .metrics import position_error_rtn, rtn_position_sigmas

Propagator = Callable[[np.ndarray, float, float], tuple[np.ndarray, np.ndarray]]


def evaluate_pairs(pairs: list[VcmPair], propagate: Propagator, covariance_for_pair: Callable[[VcmPair], np.ndarray]) -> pd.DataFrame:
    """Получить ошибки *до* EKF update для набора последовательных VCM-пар."""
    rows: list[dict[str, object]] = []
    for pair in pairs:
        predicted, transition = propagate(pair.initial_state_si, pair.epoch_utc.timestamp(), pair.horizon_seconds)
        error_rtn = position_error_rtn(predicted, pair.reference_state_si)
        covariance = transition @ covariance_for_pair(pair) @ transition.T
        sigmas = rtn_position_sigmas(covariance, pair.reference_state_si)
        rows.append({
            "norad_id": pair.norad_id, "segment_id": pair.segment_id, "epoch_utc": pair.epoch_utc,
            "horizon_seconds": pair.horizon_seconds, "initial_observation_id": pair.initial_observation_id,
            "reference_observation_id": pair.reference_observation_id, "error_r_m": error_rtn[0],
            "error_t_m": error_rtn[1], "error_n_m": error_rtn[2], "sigma_r_m": sigmas[0],
            "sigma_t_m": sigmas[1], "sigma_n_m": sigmas[2], "position_error_norm_m": float(np.linalg.norm(predicted[:3] - pair.reference_state_si[:3])),
            "velocity_error_norm_m_s": float(np.linalg.norm(predicted[3:] - pair.reference_state_si[3:])),
        })
    return pd.DataFrame(rows)
