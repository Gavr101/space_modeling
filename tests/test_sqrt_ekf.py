"""QR EKF equivalence and high-precision regression beyond dense SPD resolution."""
from decimal import Decimal, localcontext
import numpy as np
import pytest
from orekit_vcm.ekf import predict, update
from orekit_vcm.sqrt_ekf import check_root, covariance_from_root, predict_root, update_root

def test_qr_matches_kalman_on_well_conditioned_problem():
    rng = np.random.default_rng(412)
    for _ in range(20):
        a, b = rng.normal(size=(6,6)), rng.normal(size=(6,6))
        p, r = a@a.T + np.eye(6), b@b.T + np.eye(6)
        phi = np.eye(6) + .1*rng.normal(size=(6,6))
        x, z = rng.normal(size=6), rng.normal(size=6)
        dense_prior = predict(x,p,phi)[1]
        expected_x, expected_p, innovation = update(x,dense_prior,z,r)
        prior_root = predict_root(np.linalg.cholesky(p),phi)
        actual_x, posterior_root, actual_innovation, s_root, nis = update_root(x,prior_root,z,np.linalg.cholesky(r))
        np.testing.assert_allclose(actual_x, expected_x, atol=1e-13,rtol=1e-13)
        np.testing.assert_allclose(covariance_from_root(posterior_root),expected_p,atol=1e-13,rtol=1e-13)
        np.testing.assert_allclose(covariance_from_root(s_root),dense_prior+r,atol=1e-13,rtol=1e-13)
        np.testing.assert_array_equal(actual_innovation,innovation)
        assert nis == pytest.approx(innovation@np.linalg.solve(dense_prior+r,innovation),rel=1e-13)

def decimal_reference(root: np.ndarray, r: np.ndarray, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Independent 90-digit H=I update using standard-library Decimal elimination."""
    with localcontext() as context:
        context.prec = 90
        d = lambda value: Decimal.from_float(float(value))
        p = [[sum(d(root[i,k])*d(root[j,k]) for k in range(6)) for j in range(6)] for i in range(6)]
        augmented = [[p[i][j]+d(r[i,j]) for j in range(6)] + [Decimal(i==j) for j in range(6)] for i in range(6)]
        for col in range(6):
            pivot = max(range(col,6),key=lambda row:abs(augmented[row][col]))
            augmented[col],augmented[pivot]=augmented[pivot],augmented[col]
            divisor = augmented[col][col]
            augmented[col] = [v/divisor for v in augmented[col]]
            for row in range(6):
                if row != col:
                    factor=augmented[row][col]
                    augmented[row]=[v-factor*w for v,w in zip(augmented[row],augmented[col])]
        inverse = [row[6:] for row in augmented]
        gain=[[sum(p[i][k]*inverse[k][j] for k in range(6)) for j in range(6)] for i in range(6)]
        posterior=[[p[i][j]-sum(gain[i][k]*p[k][j] for k in range(6)) for j in range(6)] for i in range(6)]
        state=[d(x[i])+sum(gain[i][k]*(d(z[k])-d(x[k])) for k in range(6)) for i in range(6)]
        return np.array(state,float),np.array(posterior,float)

def test_ill_conditioned_factor_against_90_digit_reference():
    root=np.diag([1e4,2e2,3.,1e-5,2e-8,3e-10])
    root[1,0]=.7e4;root[3,0]=2e3;root[5,2]=3.
    measurement=np.diag([1.,4.,9.,.01,.01,.01])
    x=np.array([1.,2.,3.,4.,5.,6.]);z=x+np.array([1e3,-2e3,1.,-3.,2.,.5])
    expected_x,expected_p=decimal_reference(root,measurement,x,z)
    actual_x,post,_,_,_=update_root(x,root,z,np.linalg.cholesky(measurement))
    check_root(post)
    np.testing.assert_allclose(actual_x,expected_x,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(covariance_from_root(post),expected_p,rtol=1e-7,atol=1e-15)
    assert np.diag(post).min() > 0

def test_long_q_zero_chain_retains_factor_without_dense_recholesky():
    root=np.diag([10.,30.,12.,.1,.1,.1])
    r_root=np.diag([11.7,35.7,12.7,.1,.1,.1])
    phi=np.eye(6);phi[:3,3:]=np.eye(3)*60000.
    for _ in range(1200):
        root=predict_root(root,phi)
        _,root,_,_,nis=update_root(np.zeros(6),root,np.ones(6),r_root)
        assert nis >= 0
    check_root(root)
    assert np.isfinite(covariance_from_root(root)).all()

@pytest.mark.parametrize('problem',['negative','singular','upper','nan'])
def test_invalid_factors_stop_without_clipping(problem):
    root=np.eye(6)
    if problem=='negative':root[0,0]=-1
    if problem=='singular':root[0,0]=0
    if problem=='upper':root[0,1]=.1
    if problem=='nan':root[0,0]=np.nan
    with pytest.raises((ValueError,np.linalg.LinAlgError,FloatingPointError)): check_root(root)
