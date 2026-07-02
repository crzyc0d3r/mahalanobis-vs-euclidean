"""Demo 3: kNN with Mahalanobis distance beats Euclidean kNN when
features are correlated.

Two classes share a strongly elongated covariance (major axis spread >>
class separation, which sits along the *minor* axis). Euclidean kNN gets
confused by the major-axis spread; whitening the features first (which
makes Euclidean == Mahalanobis) recovers the separation.

Usage: python demo_knn.py
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from mahalanobis import covariance, whitening_matrix


def make_two_classes(n_per_class: int = 400, seed: int = 2):
    """Shared covariance elongated along (1,1); class means differ by a
    small offset along (1,-1) — smaller than the major-axis spread."""
    rng = np.random.default_rng(seed)
    u = np.array([1.0, 1.0]) / np.sqrt(2)
    v = np.array([1.0, -1.0]) / np.sqrt(2)
    cov = 9.0 * np.outer(u, u) + 0.15 * np.outer(v, v)  # 60:1 axis ratio
    offset = 0.9 * v
    X0 = rng.multivariate_normal(-offset, cov, size=n_per_class)
    X1 = rng.multivariate_normal(+offset, cov, size=n_per_class)
    X = np.vstack([X0, X1])
    y = np.array([0] * n_per_class + [1] * n_per_class)
    return X, y


def main() -> None:
    X, y = make_two_classes()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )

    k = 15
    # --- Euclidean kNN on raw correlated features -------------------------
    knn_euc = KNeighborsClassifier(n_neighbors=k)
    knn_euc.fit(X_tr, y_tr)
    acc_euc = accuracy_score(y_te, knn_euc.predict(X_te))

    # --- Mahalanobis kNN, implemented as: whiten (fit on TRAIN only),
    #     then plain Euclidean kNN in the decorrelated space ----------------
    W = whitening_matrix(covariance(X_tr))
    mu = X_tr.mean(axis=0)
    knn_mah = KNeighborsClassifier(n_neighbors=k)
    knn_mah.fit((X_tr - mu) @ W.T, y_tr)
    acc_mah = accuracy_score(y_te, knn_mah.predict((X_te - mu) @ W.T))

    # --- cross-check: sklearn's built-in mahalanobis metric ----------------
    knn_direct = KNeighborsClassifier(
        n_neighbors=k, metric="mahalanobis",
        metric_params={"VI": np.linalg.inv(covariance(X_tr))},
        algorithm="brute",
    )
    knn_direct.fit(X_tr, y_tr)
    acc_direct = accuracy_score(y_te, knn_direct.predict(X_te))

    print(f"kNN (k={k}) on two correlated classes, "
          f"{len(X_te)} test points:")
    print(f"  Euclidean distance:                 {acc_euc:.1%}")
    print(f"  Mahalanobis via whitening:          {acc_mah:.1%}")
    print(f"  Mahalanobis via sklearn metric:     {acc_direct:.1%}")
    print("\nwhitening and the direct metric agree (same neighbors), and both "
          "beat raw Euclidean because distance is measured relative to the "
          "data distribution, not the axes.")


if __name__ == "__main__":
    main()
