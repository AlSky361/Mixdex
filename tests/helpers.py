"""Shared test helpers."""
import hashlib
import json
import math

import numpy as np

import mixdex

METHODS = [mixdex.SearchMethod.BallTree, mixdex.SearchMethod.BruteForce]


def _numeric_ds(X):
    n, d = X.shape
    return mixdex.Dataset(
        X.ravel().tolist(), [], n, d, 0,
        [mixdex.FeatureType.Numeric] * d,
        [mixdex.NumericType.Continuous] * d,
        [f"f{i}" for i in range(d)],
    )


def three_clusters(rng, rows_per_cluster, std):
    """Sample three Gaussian clusters in a fixed order."""
    centers = ([0, 0], [3, 0], [0, 3])
    return np.vstack([rng.normal(center, std, (rows_per_cluster, 2)) for center in centers])


def _mixed_ds(seed=1, n=450):
    rng = np.random.default_rng(seed)
    X = three_clusters(rng, n // 3, 0.4)
    cat = np.repeat([0, 1, 2], n // 3)
    cat = np.where(rng.random(n) < 0.15, rng.integers(0, 3, n), cat)
    return make(X, cat[:, None], names=["a", "b", "c"])


def _distance_matrix(ds):
    n = ds.n_rows()
    return np.array([[mixdex.distance(ds, i, j) for j in range(n)] for i in range(n)])


def unique_lattice_rows(rng, n, dn, dc, slack=1.5, max_tries=20):
    """Generate distinct lattice rows with frequent coordinate and distance ties.

    Choose the alphabet from n and dimension so there are enough unique rows
    without making ties artificially rare."""
    d = dn + dc
    if d == 0:
        raise ValueError("unique_lattice_rows: dn + dc must be > 0")
    card = max(2, math.ceil((n * slack) ** (1.0 / d)))
    for attempt in range(max_tries):
        batch_n = int(n * slack) + attempt * n
        Xn = rng.integers(0, card, (batch_n, dn)).astype(float) if dn else np.zeros((batch_n, 0))
        Xc = (
            rng.integers(0, card, (batch_n, dc)).astype(np.int32)
            if dc
            else np.zeros((batch_n, 0), dtype=np.int32)
        )
        combined = np.hstack([Xn, Xc.astype(float)])
        _, first_idx = np.unique(combined, axis=0, return_index=True)
        if len(first_idx) >= n:
            keep = np.sort(first_idx)[:n]
            return Xn[keep], Xc[keep]
        card += 1
    raise RuntimeError(f"unique_lattice_rows: could not generate {n} unique rows for d={d}")


def make(Xn, Xc, *, names=None):
    """Build a Dataset from numeric and categorical matrices."""
    nf, of = [], []
    for k in range(Xn.shape[1]):
        f = mixdex.NumFeature()
        f.array = Xn[:, k].tolist()
        f.type = mixdex.NumericType.Continuous
        nf.append(f)
    for k in range(Xc.shape[1]):
        f = mixdex.CategoricalFeature()
        f.encoded = [int(v) for v in Xc[:, k]]
        of.append(f)
    if names is None:
        names = [f"f{i}" for i in range(Xn.shape[1] + Xc.shape[1])]
    return mixdex.Dataset(nf, of, names)


def distance_np(Qn, Qc, Xn, Xc):
    """Compute equal-weight Composite distances from Q rows to X rows."""
    d = Xn.shape[1] + Xc.shape[1]
    out = np.zeros((len(Qn), len(Xn)))
    for k in range(Xn.shape[1]):
        out += np.abs(Qn[:, [k]] - Xn[:, k][None, :])
    for k in range(Xc.shape[1]):
        out += (Qc[:, [k]] != Xc[:, k][None, :])
    return out / d


EXACT = mixdex.MSTMode.Exact
APPROX = mixdex.MSTMode.Approximate
BT = mixdex.SearchMethod.BallTree
BF = mixdex.SearchMethod.BruteForce


def rehash_snapshot(envelope):
    """Update the checksum after deliberately editing a snapshot payload."""
    canonical = json.dumps(
        envelope["payload"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    envelope["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
