"""Demo 2: outlier detection with a chi-square cutoff on Mahalanobis
distance.

An off-distribution point is injected at a *modest* Euclidean radius but
across the minor axis of a strongly correlated cloud. Ranking by
Euclidean distance from the mean buries it among ordinary points on the
major axis; the chi-square test on squared Mahalanobis distance flags it
immediately. Saves outliers.png.

Usage: python demo_outliers.py
"""

from __future__ import annotations

import numpy as np

from mahalanobis import (
    chi2_ppf_2d,
    covariance,
    mahalanobis_batch,
    make_correlated_data,
)


def main() -> None:
    X = make_correlated_data(n=500, rho=0.9, seed=1)
    outlier = np.array([1.8, -1.8])  # Euclidean norm ~2.5: unremarkable
    X = np.vstack([X, outlier])
    idx_outlier = len(X) - 1

    mu = X.mean(axis=0)
    cov = covariance(X)

    d_euc = np.linalg.norm(X - mu, axis=1)
    d_mah = mahalanobis_batch(X, mu, cov)

    # chi-square cutoff: squared Mahalanobis distance of 2-D Gaussian data
    # is chi2 with 2 dof; use the 99.9th percentile as the outlier line.
    p = 0.999
    cutoff_sq = chi2_ppf_2d(p)
    flagged = np.where(d_mah**2 > cutoff_sq)[0]

    rank_euc = int((d_euc > d_euc[idx_outlier]).sum()) + 1

    print(f"injected point {outlier} at index {idx_outlier}")
    print(f"  euclidean distance from mean: {d_euc[idx_outlier]:.2f} "
          f"(rank {rank_euc} of {len(X)} — hidden in the pack)")
    print(f"  mahalanobis distance:         {d_mah[idx_outlier]:.2f} "
          f"(rank {int((d_mah > d_mah[idx_outlier]).sum()) + 1})")
    print(f"\nchi-square(df=2) {p:.1%} cutoff on squared distance: "
          f"{cutoff_sq:.2f}")
    print(f"points flagged as outliers: {flagged.tolist()}")
    print("flagged the injected point:",
          "YES" if idx_outlier in flagged else "no")

    top_euc = set(np.argsort(d_euc)[-len(flagged):]) if len(flagged) else set()
    print(f"\nfor comparison, the top-{len(flagged)} points by *Euclidean* "
          f"distance are {sorted(top_euc)} — "
          + ("they include" if idx_outlier in top_euc else "they miss")
          + " the injected outlier.")

    # ---- plot ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X[:, 0], X[:, 1], s=8, alpha=0.35, color="gray", label="data")
    ax.scatter(X[flagged, 0], X[flagged, 1], s=60, facecolors="none",
               edgecolors="tab:red", lw=1.5,
               label=f"chi2 {p:.1%} Mahalanobis flags")
    ax.scatter(*X[idx_outlier], s=60, color="tab:orange", zorder=5,
               label="injected outlier")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title("Mahalanobis + chi-square flags the cross-correlation outlier")
    fig.tight_layout()
    fig.savefig("outliers.png", dpi=120)
    print("saved plot -> outliers.png")


if __name__ == "__main__":
    main()
