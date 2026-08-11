"""Гравитация Земли EGM2008 с аналитическим градиентом потенциала."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import MU_EARTH
from .frames import gcrs_to_itrs_rotation


@dataclass(frozen=True, slots=True)
class GravityHarmonics:
    """Полностью нормированные коэффициенты гравитационного поля ICGEM."""

    mu_m3_s2: float
    radius_m: float
    c: np.ndarray
    s: np.ndarray

    @property
    def max_degree(self) -> int:
        return int(self.c.shape[0] - 1)


def _parse_icgem_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


@lru_cache(maxsize=8)
def read_icgem_gfc(
    path: str | Path,
    *,
    max_degree: int | None = None,
    max_order: int | None = None,
) -> GravityHarmonics:
    """Прочитать полностью нормированные коэффициенты ICGEM `.gfc`."""
    source = Path(path)
    mu = math.nan
    radius = math.nan
    norm = ""
    rows: list[tuple[int, int, float, float]] = []

    for line in source.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0].lower()
        if key == "earth_gravity_constant" and len(parts) >= 2:
            mu = _parse_icgem_float(parts[1])
        elif key == "radius" and len(parts) >= 2:
            radius = _parse_icgem_float(parts[1])
        elif key == "norm" and len(parts) >= 2:
            norm = parts[1].lower()
        elif key == "gfc" and len(parts) >= 5:
            n = int(parts[1])
            m = int(parts[2])
            if max_degree is not None and n > max_degree:
                continue
            if max_order is not None and m > max_order:
                continue
            rows.append((n, m, _parse_icgem_float(parts[3]), _parse_icgem_float(parts[4])))

    if not math.isfinite(mu) or not math.isfinite(radius):
        raise ValueError(f"{source} does not contain ICGEM gravity metadata.")
    if norm and norm not in {"fully_normalized", "fully-normalized"}:
        raise ValueError(f"{source} uses unsupported normalization {norm!r}.")

    degree = max((n for n, _, _, _ in rows), default=0)
    c = np.zeros((degree + 1, degree + 1), dtype=float)
    s = np.zeros_like(c)
    for n, m, c_nm, s_nm in rows:
        c[n, m] = c_nm
        s[n, m] = s_nm
    return GravityHarmonics(mu_m3_s2=mu, radius_m=radius, c=c, s=s)


def central_earth_gravity_acceleration(r_m: np.ndarray, mu: float = MU_EARTH) -> np.ndarray:
    """Ускорение центрального поля Земли `-mu*r/|r|^3` [м/с^2]."""
    r = np.asarray(r_m, dtype=float)
    radius = np.linalg.norm(r)
    if radius <= 0.0:
        raise ValueError("Position norm must be positive.")
    return -mu * r / radius**3


def normalized_legendre_and_derivative(max_degree: int, sin_latitude: float) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть полностью нормированные P_nm(sin(phi)) и dP_nm/dx, x=sin(phi).

    Используется рекурсия для нормировки ICGEM без фазы Кондона-Шортли. Она не
    содержит факториалов и остаётся конечной на степенях, где прямое вычисление
    нормировочного коэффициента уже переполняет `float64`. Производная получается
    аналитическим дифференцированием той же рекурсии.
    """
    if max_degree < 0:
        raise ValueError("max_degree must be non-negative.")

    x = float(np.clip(sin_latitude, -1.0 + 1e-12, 1.0 - 1e-12))
    p = np.zeros((max_degree + 1, max_degree + 1), dtype=float)
    dp_dx = np.zeros_like(p)
    p[0, 0] = 1.0
    if max_degree == 0:
        return p, dp_dx

    cos_latitude = math.sqrt(max(1.0 - x * x, np.finfo(float).eps))
    d_cos_dx = -x / cos_latitude

    # Диагональные члены P_mm.
    for m in range(1, max_degree + 1):
        # Для m=1 появляется дополнительный sqrt(2): нормировка P_00 имеет
        # множитель (2-delta_0m)=1, а все секторные члены m>0 — множитель 2.
        factor = math.sqrt(3.0) if m == 1 else math.sqrt((2.0 * m + 1.0) / (2.0 * m))
        p[m, m] = factor * cos_latitude * p[m - 1, m - 1]
        dp_dx[m, m] = factor * (
            d_cos_dx * p[m - 1, m - 1]
            + cos_latitude * dp_dx[m - 1, m - 1]
        )

    # Первые внедиагональные члены P_(m+1,m).
    for m in range(max_degree):
        factor = math.sqrt(2.0 * m + 3.0)
        p[m + 1, m] = factor * x * p[m, m]
        dp_dx[m + 1, m] = factor * (p[m, m] + x * dp_dx[m, m])

    # Остальные члены по устойчивой трёхчленной рекурсии.
    for m in range(max_degree + 1):
        for n in range(m + 2, max_degree + 1):
            a_nm = math.sqrt(
                (2.0 * n + 1.0) * (2.0 * n - 1.0)
                / ((n - m) * (n + m))
            )
            b_nm = math.sqrt(
                (2.0 * n + 1.0) * (n + m - 1.0) * (n - m - 1.0)
                / ((2.0 * n - 3.0) * (n - m) * (n + m))
            )
            p[n, m] = a_nm * x * p[n - 1, m] - b_nm * p[n - 2, m]
            dp_dx[n, m] = (
                a_nm * (p[n - 1, m] + x * dp_dx[n - 1, m])
                - b_nm * dp_dx[n - 2, m]
            )
    return p, dp_dx


def harmonic_perturbing_acceleration_itrs(
    r_itrs_m: np.ndarray,
    coefficients: GravityHarmonics,
    *,
    max_degree: int | None = None,
    max_order: int | None = None,
) -> np.ndarray:
    """Аналитический градиент нецентральной части гармонического потенциала [м/с^2].

    Потенциал имеет стандартный вид ICGEM:
    U = mu/r * sum((R/r)^n P_nm(sin(phi)) * (C_nm cos(m*lambda) + S_nm sin(m*lambda))).
    Возвращается grad(U) для членов n>=2, то есть только возмущение к центральному полю.
    """
    r_vec = np.asarray(r_itrs_m, dtype=float)
    radius = float(np.linalg.norm(r_vec))
    if radius <= 0.0:
        raise ValueError("Position norm must be positive.")

    x_m, y_m, z_m = r_vec
    rho = math.hypot(x_m, y_m)
    sin_phi = z_m / radius
    cos_phi = max(rho / radius, 1e-12)
    lon = math.atan2(y_m, x_m)

    nmax = coefficients.max_degree if max_degree is None else min(max_degree, coefficients.max_degree)
    mmax = nmax if max_order is None else min(max_order, nmax)
    p, dp_dx = normalized_legendre_and_derivative(nmax, sin_phi)

    d_u_dr_sum = 0.0
    d_u_dphi_sum = 0.0
    d_u_dlon_sum = 0.0
    for n in range(2, nmax + 1):
        radial_scale = (coefficients.radius_m / radius) ** n
        for m in range(0, min(mmax, n) + 1):
            angle = m * lon
            cos_m = math.cos(angle)
            sin_m = math.sin(angle)
            trig = coefficients.c[n, m] * cos_m + coefficients.s[n, m] * sin_m
            d_trig_dlon = m * (-coefficients.c[n, m] * sin_m + coefficients.s[n, m] * cos_m)

            term = radial_scale * p[n, m] * trig
            d_u_dr_sum += -(n + 1) * term
            d_u_dphi_sum += radial_scale * dp_dx[n, m] * cos_phi * trig
            d_u_dlon_sum += radial_scale * p[n, m] * d_trig_dlon

    mu_over_r2 = coefficients.mu_m3_s2 / radius**2
    a_r = mu_over_r2 * d_u_dr_sum
    a_phi = mu_over_r2 * d_u_dphi_sum
    a_lon = mu_over_r2 * d_u_dlon_sum / cos_phi

    e_r = np.array([cos_phi * math.cos(lon), cos_phi * math.sin(lon), sin_phi], dtype=float)
    e_phi = np.array([-sin_phi * math.cos(lon), -sin_phi * math.sin(lon), cos_phi], dtype=float)
    e_lon = np.array([-math.sin(lon), math.cos(lon), 0.0], dtype=float)
    return a_r * e_r + a_phi * e_phi + a_lon * e_lon


def egm2008_acceleration_gcrs(
    r_gcrs_m: np.ndarray,
    *,
    epoch_seconds: float,
    t_seconds: float,
    coefficients_file: str | Path,
    gravity_degree: int,
    gravity_order: int,
) -> np.ndarray:
    """Центральная гравитация плюс EGM2008-возмущение, возвращённые в GCRS [м/с^2]."""
    coefficients = read_icgem_gfc(
        str(Path(coefficients_file).resolve()),
        max_degree=gravity_degree,
        max_order=gravity_order,
    )
    rotation = gcrs_to_itrs_rotation(float(epoch_seconds), float(t_seconds))
    r_itrs = rotation @ np.asarray(r_gcrs_m, dtype=float)
    a_harmonic_itrs = harmonic_perturbing_acceleration_itrs(
        r_itrs,
        coefficients,
        max_degree=gravity_degree,
        max_order=gravity_order,
    )
    return central_earth_gravity_acceleration(r_gcrs_m, coefficients.mu_m3_s2) + rotation.T @ a_harmonic_itrs
