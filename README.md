# Mahalanobis vs. Euclidean distance

Three small, self-contained demos of why **Euclidean distance misleads on
correlated features** and how **Mahalanobis distance** fixes it — with the
distance implemented from scratch in numpy, verified against its
whitening interpretation and against
[scikit-learn's `mahalanobis` metric](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html).

## The idea

A step along a data cloud's major axis can be typical, while a step of
the same length across its minor axis can be unusual. Mahalanobis
distance accounts for the covariance. For mean $`\mu`$ and invertible
covariance matrix $`S`$, the distance from the mean is

```math
d_M(x)=\sqrt{(x-\mu)^{\mathsf T} S^{-1}(x-\mu)}
```

Equivalently — and this is the PCA-flavored intuition the code verifies
numerically — it is what you get by (1) rotating the data onto
uncorrelated axes, (2) scaling each axis to unit variance, and then
(3) taking plain Euclidean distance in that whitened coordinate system.

Two payoffs demonstrated here:

- **Outlier detection.** For Gaussian data with known mean and covariance,
  squared Mahalanobis distance follows a chi-square distribution with one
  degree of freedom per dimension. In two dimensions, its quantile at
  probability $`p`$ is $`-2\ln(1-p)`$. The demo uses this cutoff with estimated
  parameters and compares the rankings of an injected outlier.

- **kNN.** A kNN variant using Mahalanobis distance (implemented as
  whitening + ordinary kNN, cross-checked against sklearn's built-in
  metric) clearly beats Euclidean kNN when class separation lies along
  the minor axis of a strongly correlated cloud.

## Code map

| File | What it does |
|---|---|
| `mahalanobis.py` | Core library: covariance, ZCA whitening matrix, matrix square root, single/batch Mahalanobis, exact chi-square(df=2) inverse CDF, correlated-data generator |
| `demo_distances.py` | P1/P2/P3 story: equal Euclidean distances, unequal Mahalanobis distances; asserts the whitening equivalence; plots circle vs. ellipse contours (`distance_contours.png`) |
| `demo_outliers.py` | Chi-square outlier flagging vs. Euclidean ranking on an injected cross-correlation outlier (`outliers.png`) |
| `demo_knn.py` | Euclidean kNN vs. Mahalanobis kNN (whitening route + sklearn `metric="mahalanobis"` cross-check) |

## How the pieces fit

![Mahalanobis vs. Euclidean distance · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python demo_distances.py   # equidistant by Euclidean, not by Mahalanobis
python demo_outliers.py    # chi-square cutoff catches the hidden outlier
python demo_knn.py         # Mahalanobis kNN > Euclidean kNN on correlated data
```

Each demo prints its conclusion and (for the first two) writes a PNG next
to the script. Everything is seeded and deterministic.
