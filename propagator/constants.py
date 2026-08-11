"""Физические константы, используемые собственным пропагатором.

Все величины заданы в SI, если явно не указано обратное.
"""

from __future__ import annotations

import numpy as np

MU_EARTH = 3.986004418e14
R_EARTH = 6378136.3
J2_EARTH = 1.08262668e-3
OMEGA_EARTH = np.array([0.0, 0.0, 7.2921150e-5], dtype=float)

MU_SUN = 1.32712440018e20
MU_MOON = 4.9048695e12
R_SUN = 695700000.0
AU_METERS = 149597870700.0

SOLAR_PRESSURE_AT_1AU = 4.56e-6
SPEED_OF_LIGHT = 299792458.0
EARTH_IR_FLUX_W_M2 = 239.0
SOLID_EARTH_LOVE_K2 = 0.3
