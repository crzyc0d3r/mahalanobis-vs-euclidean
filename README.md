# mahalanobis-vs-euclidean

Three small, self-contained demos of why **Euclidean distance misleads on
correlated features** and how **Mahalanobis distance** fixes it — with the
distance implemented from scratch in numpy, verified against its
whitening interpretation and against
[scikit-learn's `mahalanobis` metric](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html).

## The idea

Euclidean distance treats every direction the same. But in a dataset
whose features are correlated, a step *along* the data cloud's major axis
is ordinary while an equal-length step *across* the minor axis is
extreme. Mahalanobis distance bakes the covariance into the metric:

```
d_M(x) = sqrt((x - mu)^T  S^-1  (x - mu))
```

Equivalently — and this is the PCA-flavored intuition the code verifies
numerically — it is what you get by (1) rotating the data onto
uncorrelated axes, (2) scaling each axis to unit variance, and then
(3) taking plain Euclidean distance in that whitened coordinate system.

Two payoffs demonstrated here:

- **Outlier detection.** Squared Mahalanobis distances of Gaussian data
  follow a chi-square distribution (df = dimensionality), giving a
  principled cutoff. For 2-D the inverse CDF is closed-form
  (`-2 ln(1-p)`), so no scipy is needed. An injected point at a modest
  Euclidean radius but across the correlation structure is invisible to
  Euclidean ranking and flagged instantly by the chi-square test.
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

```mermaid
flowchart LR
    LIB[mahalanobis.py<br/>cov, whitening, distance, chi2] --> D1[demo_distances.py<br/>equal Euclidean, unequal Mahalanobis]
    LIB --> D2[demo_outliers.py<br/>chi-square outlier cutoff]
    LIB --> D3[demo_knn.py<br/>kNN metric comparison]
    D1 --> P1[(distance_contours.png)]
    D2 --> P2[(outliers.png)]
```

## Run it

```bash
pip install -r requirements.txt
python demo_distances.py   # equidistant by Euclidean, not by Mahalanobis
python demo_outliers.py    # chi-square cutoff catches the hidden outlier
python demo_knn.py         # Mahalanobis kNN > Euclidean kNN on correlated data
```

Each demo prints its conclusion and (for the first two) writes a PNG next
to the script. Everything is seeded and deterministic.
