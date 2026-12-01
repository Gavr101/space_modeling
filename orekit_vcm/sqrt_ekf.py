"""QR square-root EKF for H=I, Q=0; no jitter, clipping or covariance inflation.

Keep P=L L.T with a nonsingular lower factor throughout the causal chain.
Prediction triangularizes Phi L. Measurement update triangularizes the joint
array [[L_R, L_prior], [0, L_prior]], whose covariance blocks are [[S,P],[P,P]].
The lower blocks give S_root, P S_root^-T and the posterior root directly.
This is the Schur complement/Kalman update without squaring condition numbers
in the solve or subtracting nearly equal dense matrices.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_triangular

SQRT_POLICY = {'representation': 'lower triangular QR square root, P=L@L.T',
    'prediction': 'QR of (Phi@L).T', 'measurement': 'joint QR, H=I',
    'Q': 0.0, 'jitter': 'none', 'eigenvalue_clipping': 'none',
    'divergence_reset': 'none', 'dense_covariance': 'derived rounded export; factor is authoritative'}

def check_root(root: np.ndarray) -> None:
    """Require a finite nonsingular 6x6 lower factor with positive diagonal."""
    value = np.asarray(root, dtype=float)
    if value.shape != (6, 6):
        raise ValueError('Invalid square-root covariance shape')
    if not np.isfinite(value).all():
        raise FloatingPointError('Nonfinite square-root covariance')
    if np.any(np.diag(value) <= 0) or np.any(np.triu(value, 1) != 0):
        raise np.linalg.LinAlgError('Covariance factor is not nonsingular lower triangular')

def _lower_qr(array: np.ndarray) -> np.ndarray:
    """Factor A A.T without forming it, fixing QR signs deterministically."""
    _, upper = np.linalg.qr(array.T, mode='reduced')
    signs = np.where(np.diag(upper) < 0, -1., 1.)
    return (signs[:, None] * upper).T

def covariance_from_root(root: np.ndarray) -> np.ndarray:
    """Export dense SI covariance; small eigenvalues may be lost by rounding."""
    check_root(root)
    covariance = root @ root.T
    if not np.isfinite(covariance).all():
        raise FloatingPointError('Nonfinite covariance from square root')
    return covariance

def predict_root(root: np.ndarray, transition: np.ndarray) -> np.ndarray:
    """Propagate the authoritative factor at Q=0; no materialized P is reused."""
    check_root(root)
    phi = np.asarray(transition, dtype=float)
    if phi.shape != (6, 6) or not np.isfinite(phi).all():
        raise ValueError('Invalid STM')
    predicted = _lower_qr(phi @ root)
    check_root(predicted)
    return predicted

def update_root(predicted_state: np.ndarray, predicted_root: np.ndarray,
                measurement: np.ndarray, measurement_root: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return posterior, its factor, innovation, innovation factor and prior NIS.

    With the joint lower factor [[L_S,0],[C,L_post]], K=C inv(L_S).
    Apply K innovation using a triangular solve. NIS=||inv(L_S) innovation||².
    The covariance update is independent of innovation values (no gating).
    """
    check_root(predicted_root); check_root(measurement_root)
    x, z = np.asarray(predicted_state, dtype=float), np.asarray(measurement, dtype=float)
    if x.shape != (6,) or z.shape != (6,) or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('Invalid EKF state/measurement')
    joint = _lower_qr(np.block([[measurement_root, predicted_root],
                               [np.zeros((6, 6)), predicted_root]]))
    innovation_root, cross = joint[:6, :6], joint[6:, :6]
    posterior_root = joint[6:, 6:]
    check_root(innovation_root); check_root(posterior_root)
    innovation = z - x
    whitened = solve_triangular(innovation_root, innovation, lower=True)
    posterior = x + cross @ whitened
    nis = float(whitened @ whitened)
    if not np.isfinite(posterior).all() or not np.isfinite(nis):
        raise FloatingPointError('Nonfinite EKF update/NIS')
    return posterior, posterior_root, innovation, innovation_root, nis
