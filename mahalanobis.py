"""Mahalanobis distance from scratch, plus the whitening view.

The Mahalanobis distance between x and a distribution with mean mu and
covariance S is  sqrt((x - mu)^T S^-1 (x - mu)).

Equivalently (the PCA-style view): rotate the data onto uncorrelated
axes, rescale each axis to unit variance, then take *plain Euclidean*
distance in that whitened coordinate system. Both views are implemented
here and asserted equal in the demos.
"""

from __future__ import annotations

import numpy as np


def covariance(X: np.ndarray) -> np.ndarray:
    return np.cov(X, rowvar=False)


def whitening_matrix(cov: np.ndarray) -> np.ndarray:
    """ZCA whitening matrix W with W @ W.T == inv(cov).

    Built from the eigendecomposition cov = V diag(e) V^T:
    W = V diag(1/sqrt(e)) V^T. Applying W decorrelates the features and
    scales each independent axis to unit variance.
    """
    vals, vecs = np.linalg.eigh(cov)
    if np.any(vals <= 0):
        raise ValueError("covariance must be positive definite")
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


def sqrt_matrix(cov: np.ndarray) -> np.ndarray:
    """Symmetric square root of cov (used to draw distance contours)."""
    vals, vecs = np.linalg.eigh(cov)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def mahalanobis(x: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
    d = np.asarray(x, dtype=float) - mu
    return float(np.sqrt(d @ np.linalg.inv(cov) @ d))


def mahalanobis_whitened(x: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
    """Same value via the whitening route: Euclidean in decorrelated space."""
    W = whitening_matrix(cov)
    return float(np.linalg.norm(W @ (np.asarray(x, dtype=float) - mu)))


def mahalanobis_batch(X: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    D = X - mu
    inv = np.linalg.inv(cov)
    return np.sqrt(np.einsum("ij,jk,ik->i", D, inv, D))


def chi2_ppf_2d(p: float) -> float:
    """Exact chi-square inverse CDF for 2 degrees of freedom.

    For df=2 the chi-square CDF is F(x) = 1 - exp(-x/2), so the inverse
    is closed-form: x = -2 ln(1 - p). Squared Mahalanobis distances of
    d-dimensional Gaussian data follow chi-square with d dof, which gives
    a principled outlier cutoff.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    return -2.0 * np.log(1.0 - p)


def make_correlated_data(n: int = 500, rho: float = 0.9, seed: int = 0) -> np.ndarray:
    """2-D Gaussian sample with strong feature correlation."""
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    return rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
