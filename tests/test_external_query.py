"""Check external queries and knn_predict."""
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

import mixdex
from helpers import BF, BT, METHODS, distance_np, make, unique_lattice_rows

def assert_knn_distances(neighbors, distances, k):
    for actual, full_row in zip(neighbors, distances, strict=True):
        np.testing.assert_allclose(
            [distance for _, distance in actual], np.sort(full_row)[:k],
            rtol=1e-5, atol=1e-8, equal_nan=False,
        )


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(0)
    n = 400
    Xn = np.vstack([rng.normal(c, 0.5, (n // 4, 3)) for c in ([0] * 3, [3] * 3, [0, 3, 0], [3, 0, 3])])
    Xc = rng.integers(0, 4, (n, 2)).astype(np.int32)
    Qn = rng.normal(1.5, 1.5, (60, 3))
    Qc = rng.integers(0, 6, (60, 2)).astype(np.int32)  # Codes 4 and 5 are absent from training data.
    return Xn, Xc, Qn, Qc, make(Xn, Xc)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 5, 20])
def test_knn_query_matches_numpy(mixed, method, k):
    Xn, Xc, Qn, Qc, ds = mixed
    D = distance_np(Qn, Qc, Xn, Xc)
    res = mixdex.knn_query(ds, Qn, Qc, k, method)
    assert_knn_distances(res, D, k)  # Neighbor IDs may differ on exact distance ties.
    for i, nb in enumerate(res):
        indices = [index for index, _ in nb]
        distances = [distance for _, distance in nb]
        np.testing.assert_allclose(D[i][indices], distances, rtol=1e-5, atol=1e-8, equal_nan=False)


@pytest.mark.parametrize("method", METHODS)
def test_radius_query_points_matches_numpy(mixed, method):
    Xn, Xc, Qn, Qc, ds = mixed
    D = distance_np(Qn, Qc, Xn, Xc)
    r = 0.25
    res = mixdex.radius_query_points(ds, Qn, Qc, r, method)
    for i, nb in enumerate(res):
        assert sorted(j for j, _ in nb) == sorted(np.nonzero(D[i] <= r)[0].tolist())


def test_balltree_object_methods(mixed):
    Xn, Xc, Qn, Qc, ds = mixed
    tree = mixdex.BallTree(ds, 20)
    a = tree.knn_query(Qn, Qc, 7)
    b = mixdex.knn_query(ds, Qn, Qc, 7, mixdex.SearchMethod.BruteForce)
    for x, y in zip(a, b):
        assert np.allclose([d for _, d in x], [d for _, d in y])


def test_row_of_dataset_as_external_point(mixed):
    Xn, Xc, _, _, ds = mixed
    tree = mixdex.BallTree(ds, 20)
    for i in (0, 123, 399):
        ext = tree.knn_query(Xn[[i]], Xc[[i]], 6)[0]
        assert ext[0][1] == 0.0  # External queries include a matching training point at distance zero.
        inner = tree.knn(i, 5)
        assert np.allclose([d for _, d in ext[1:]], [d for _, d in inner])


def test_numeric_only_and_categorical_only():
    rng = np.random.default_rng(1)
    Xn = rng.normal(size=(150, 2))
    ds = make(Xn, np.zeros((150, 0), dtype=np.int32))
    Q = rng.normal(size=(10, 2))
    res = mixdex.knn_query(ds, Q, None, 3)
    D = distance_np(Q, np.zeros((10, 0)), Xn, np.zeros((150, 0)))
    assert_knn_distances(res, D, 3)

    _, Xc = unique_lattice_rows(rng, 150, 0, 4)
    ds = make(np.zeros((150, 0)), Xc)
    Qc = rng.integers(0, 3, (10, 4)).astype(np.int32)
    res = mixdex.knn_query(ds, None, Qc, 3)
    D = distance_np(np.zeros((10, 0)), Qc, np.zeros((150, 0)), Xc)
    assert_knn_distances(res, D, 3)


def test_schema_errors(mixed):
    Xn, Xc, Qn, Qc, ds = mixed
    with pytest.raises(mixdex.InvalidArgument):
        mixdex.knn_query(ds, Qn[:, :2], Qc, 3)  # Wrong numeric column count.
    with pytest.raises(mixdex.InvalidArgument):
        mixdex.knn_query(ds, Qn, None, 3)  # Missing categorical block.
    with pytest.raises(mixdex.InvalidArgument, match="X_cat must be a 2D array"):
        mixdex.knn_query(ds, Qn, Qc[:, :1], 3)
    with pytest.raises(mixdex.InvalidArgument):
        mixdex.knn_query(ds, Qn[:10], Qc[:11], 3)  # Mismatched row counts.
    with pytest.raises(mixdex.InvalidArgument):
        mixdex.knn_query(ds, Qn.ravel(), Qc, 3)  # Input is not two-dimensional.


@pytest.mark.parametrize("numeric_only", [True, False])
def test_external_query_inactive_block(numeric_only):
    num = np.arange(3, dtype=np.float64).reshape(-1, 1)
    cat = np.arange(3, dtype=np.int32).reshape(-1, 1)
    num_empty = np.empty((3, 0), dtype=np.float64)
    cat_empty = np.empty((3, 0), dtype=np.int32)
    if numeric_only:
        data = make(num, cat_empty)
        present = (num, None)
        empty_block = (num, cat_empty)
        required = "X_num"
        absent = "categorical"
    else:
        data = make(num_empty, cat)
        present = (None, cat)
        empty_block = (num_empty, cat)
        required = "X_cat"
        absent = "numeric"

    expected = [[(i, 0.0)] for i in range(3)]
    assert mixdex.knn_query(data, *present, k=1) == expected
    assert mixdex.knn_query(data, *empty_block, k=1) == expected
    with pytest.raises(mixdex.InvalidArgument, match=f"{required} is required"):
        mixdex.knn_query(data, None, None, k=1)
    with pytest.raises(mixdex.InvalidArgument, match=f"no {absent} features"):
        mixdex.knn_query(data, num, cat, k=1)


def test_external_query_rejects_empty_schema():
    with pytest.raises(mixdex.InvalidArgument, match="empty dataset schema"):
        mixdex.knn_query(mixdex.Dataset(), None, None, k=1, method=BF)


def test_external_query_not_supported_in_mreach_mode(mixed):
    Xn, Xc, Qn, Qc, ds = mixed
    tree = mixdex.BallTree(ds, 20)
    tree.set_core_dist([0.1] * ds.n_rows())
    with pytest.raises(mixdex.InvalidArgument):
        tree.knn_query(Qn, Qc, 3)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("k", [1, 5, 15])
@pytest.mark.parametrize("weighted", [False, True])
def test_knn_predict_matches_sklearn(method, k, weighted):
    rng = np.random.default_rng(3)
    centers = np.array([[0, 0], [3, 0], [0, 3]], dtype=float)
    y = np.repeat([0, 1, 2], 120)
    Xn = centers[y] + rng.normal(0, 0.8, (360, 2))
    Xc = np.where(rng.random((360, 1)) < 0.8, y[:, None], rng.integers(0, 3, (360, 1))).astype(np.int32)
    test = rng.random(360) < 0.3
    ds_train = make(Xn[~test], Xc[~test])

    pred = np.array(mixdex.knn_predict(ds_train, y[~test].tolist(), Xn[test], Xc[test], k, weighted, method))

    G = distance_np(Xn[test], Xc[test], Xn[~test], Xc[~test])
    clf = KNeighborsClassifier(n_neighbors=k, metric="precomputed",
                               weights="distance" if weighted else "uniform").fit(
        distance_np(Xn[~test], Xc[~test], Xn[~test], Xc[~test]), y[~test])
    ref = clf.predict(G)
    assert (pred == ref).mean() >= 0.98


def test_knn_predict_ignores_unlabeled_rows(mixed):
    Xn, Xc, Qn, Qc, ds = mixed
    labels = [mixdex.UNLABELED] * ds.n_rows()
    labels[3], labels[250] = 0, 1
    pred = mixdex.knn_predict(ds, labels, Qn, Qc, 10)
    assert set(pred) <= {0, 1}


def test_tree_radius_query_points_matches_batch_function(mixed):
    _, _, num, cat, data = mixed
    tree = mixdex.BallTree(data, 20)
    assert tree.radius_query_points(num[:3], cat[:3], 0.25) == (
        mixdex.radius_query_points(data, num[:3], cat[:3], 0.25)
    )


def test_filtered_query_rejects_multidimensional_mask(mixed):
    _, _, num, cat, data = mixed
    mask = np.ones((data.n_rows(), 1), dtype=np.uint8)
    with pytest.raises(mixdex.InvalidArgument, match="one-dimensional uint8 mask"):
        mixdex.knn_filtered(mixdex.Index(data), num[0], cat[0], 1, mask)


def test_low_level_query_rejects_unconvertible_arrays(mixed):
    _, _, num, cat, data = mixed
    bad_num = np.full((len(num), num.shape[1]), "missing")
    bad_cat = np.full((len(cat), cat.shape[1]), "unknown")
    with pytest.raises(mixdex.InvalidArgument, match="X_num must be a 2D array"):
        mixdex.knn_query(data, bad_num, cat, 1)
    with pytest.raises(mixdex.InvalidArgument, match="X_cat must be a 2D array"):
        mixdex.knn_query(data, num, bad_cat, 1)


def test_lof_exposes_fitted_k_distance_and_density():
    numeric = np.array([[0.0], [2.0], [9.0]])
    data = make(numeric, np.empty((3, 0), dtype=np.int32))
    model = mixdex.LOF(mixdex.Index(data), 1)
    assert model.k_distance == [2.0, 2.0, 7.0]
    assert model.lrd == pytest.approx([0.5, 0.5, 1 / 7])


def test_empty_ball_tree_returns_no_external_neighbors():
    data = mixdex.Dataset()
    queries = np.empty((2, 0))
    tree = mixdex.BallTree(data, 1)
    index = mixdex.Index(data)
    assert tree.root == -1
    assert mixdex.knn_query(index, queries, None, 1) == [[], []]
    assert tree.radius_query_points(queries, None, 0.5) == [[], []]
    assert mixdex.knn_filtered(index, [], [], 1, np.empty(0, dtype=np.uint8)) == []


@pytest.mark.parametrize("excluded", [[-1], [3]])
def test_filtered_query_rejects_out_of_range_exclusions(excluded):
    data = make(np.array([[0.0], [1.0], [2.0]]), np.empty((3, 0), dtype=np.int32))
    index = mixdex.Index(data)
    with pytest.raises(mixdex.InvalidArgument, match="excluded row out of range"):
        mixdex.knn_filtered(index, [0.0], [], 1, np.ones(3, dtype=np.uint8), excluded)


@pytest.mark.parametrize("query", [np.array(["invalid"]), np.array([1])])
@pytest.mark.parametrize("absent", ["numeric", "categorical"])
def test_unused_query_block_rejects_bad_dtype_or_rank(query, absent):
    values = np.array([[0.0], [1.0]])
    categorical = np.array([[0], [1]], dtype=np.int32)
    if absent == "numeric":
        data = make(np.empty((2, 0)), categorical)
        num, cat = query, categorical
    else:
        data = make(values, np.empty((2, 0), dtype=np.int32))
        num, cat = values, query
    with pytest.raises(mixdex.InvalidArgument, match=f"no {absent} features"):
        mixdex.knn_query(data, num, cat, k=1)


def test_categorical_query_rejects_incorrect_rank(mixed):
    _, _, num, cat, data = mixed
    with pytest.raises(mixdex.InvalidArgument, match="X_cat must be a 2D array"):
        mixdex.knn_query(data, num, cat.ravel(), k=1)
