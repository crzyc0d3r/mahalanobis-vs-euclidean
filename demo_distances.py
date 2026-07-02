"""Demo 1: two points at the *same* Euclidean distance can be at very
different Mahalanobis distances.

P2 lies along the data's major axis (inside the cloud), P3 along the
minor axis (outside it). Euclidean calls them equidistant from P1;
Mahalanobis correctly calls P2 much closer. Saves distance_contours.png.

Usage: python demo_distances.py
"""

from __future__ import annotations

import numpy as np

from mahalanobis import (
    covariance,
    mahalanobis,
    mahalanobis_whitened,
    make_correlated_data,
    sqrt_matrix,
)


def main() -> None:
    X = make_correlated_data(n=800, rho=0.9, seed=0)
    mu = X.mean(axis=0)
    cov = covariance(X)

    u = np.array([1.0, 1.0]) / np.sqrt(2)   # major axis of the cloud
    v = np.array([1.0, -1.0]) / np.sqrt(2)  # minor axis
    r = 2.0
    P1 = mu
    P2 = mu + r * u
    P3 = mu + r * v

    e2, e3 = np.linalg.norm(P2 - P1), np.linalg.norm(P3 - P1)
    m2, m3 = mahalanobis(P2, mu, cov), mahalanobis(P3, mu, cov)

    print("point  euclidean(P1,.)  mahalanobis(P1,.)")
    print(f"P2     {e2:>14.3f}  {m2:>17.3f}   (along the major axis)")
    print(f"P3     {e3:>14.3f}  {m3:>17.3f}   (across the minor axis)")
    print()
    print(f"Euclidean says P2 and P3 are equidistant from P1 "
          f"({e2:.3f} == {e3:.3f}),")
    print(f"Mahalanobis says P3 is {m3 / m2:.1f}x farther — it lies outside "
          "the data distribution.")

    # whitening equivalence: Euclidean in decorrelated space == Mahalanobis
    for p in (P2, P3):
        assert abs(mahalanobis(p, mu, cov) - mahalanobis_whitened(p, mu, cov)) < 1e-9
    print("\nverified: whitening (decorrelate -> unit variance -> Euclidean) "
          "reproduces Mahalanobis exactly.")

    # ---- plot -----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(t), np.sin(t)])

    for ax, title in zip(axes, ["Euclidean contours (circles)",
                                "Mahalanobis contours (ellipses)"]):
        ax.scatter(X[:, 0], X[:, 1], s=6, alpha=0.25, color="gray")
        for pt, name, c in [(P2, "P2", "tab:green"), (P3, "P3", "tab:red")]:
            ax.scatter(*pt, color=c, zorder=5)
            ax.annotate(name, pt, textcoords="offset points", xytext=(6, 6))
        ax.scatter(*P1, color="black", zorder=5)
        ax.annotate("P1", P1, textcoords="offset points", xytext=(6, 6))
        ax.set_title(title)
        ax.set_aspect("equal")

    for d in (1.0, 2.0):  # Euclidean circles
        pts = P1[:, None] + d * circle
        axes[0].plot(pts[0], pts[1], "b--", lw=1)
    A = sqrt_matrix(cov)
    for d in (m2, m3):  # Mahalanobis ellipses through P2 and P3
        pts = P1[:, None] + A @ (d * circle)
        axes[1].plot(pts[0], pts[1], "b--", lw=1)

    fig.suptitle("Same Euclidean distance, very different Mahalanobis distance")
    fig.tight_layout()
    fig.savefig("distance_contours.png", dpi=120)
    print("saved plot -> distance_contours.png")


if __name__ == "__main__":
    main()
