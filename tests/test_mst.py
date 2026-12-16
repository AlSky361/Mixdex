"""Compare dual-tree and full Boruvka mutual-reachability MST weights.

Tied MST edge choices may differ while their weight multisets agree."""
import numpy as np
import pytest

import mixdex
from helpers import make, unique_lattice_rows


def test_mst_edge_recall_uses_distinct_reference_pairs():
    edge = mixdex.Edge
    reference = [edge(0, 1, 1.0), edge(1, 2, 2.0), edge(1, 0, 3.0)]
    candidate = [edge(1, 0, 10.0), edge(0, 1, 11.0), edge(2, 3, 12.0)]

    assert mixdex.mst_edge_recall(candidate, reference) == 0.5
    assert mixdex.mst_edge_recall([*candidate, edge(2, 1, 20.0)], reference) == 1.0
    assert mixdex.mst_edge_recall([edge(2, 3, 12.0)], reference) == 0.0
    assert mixdex.mst_edge_recall([], reference) == 0.0
    assert mixdex.mst_edge_recall(candidate, []) == 0.0


def _total(edges):
    return float(sum(e.w for e in edges))


def _datasets():
    rng = np.random.default_rng(5)
    for trial in range(8):
        n = int(rng.integers(30, 140))
        dn = int(rng.integers(0, 6))
        dc = int(rng.integers(0, 3))
        if dn + dc == 0:
            dn = 2
        # Alternate tied data with continuous data. Categorical-only rows must be unique.
        if trial % 2 or dn == 0:
            Xn, Xc = unique_lattice_rows(rng, n, dn, dc)
        else:
            Xn = np.vstack([rng.normal(c, 0.5, (n // 3 + 1, dn)) for c in (0, 2, 5)])[:n]
            Xc = rng.integers(0, 3, (n, dc)).astype(np.int32)
        yield trial, make(Xn, Xc)


@pytest.mark.parametrize("leaf", [1, 5, 20])
def test_dt_boruvka_weight_equals_full_boruvka(leaf):
    for trial, ds in _datasets():
        n = ds.n_rows()
        core = mixdex.core_distances(ds, 4)
        full = mixdex.boruvka_edges(mixdex.full_mreach_edges(ds, core), n)
        dt = mixdex.dt_boruvka(ds, core, leaf)
        assert len(dt) == n - 1 == len(full)
        assert _total(dt) == pytest.approx(_total(full), rel=1e-12, abs=1e-12), trial


def test_dt_boruvka_connects_all_points():
    for _, ds in _datasets():
        n = ds.n_rows()
        core = mixdex.core_distances(ds, 3)
        edges = mixdex.dt_boruvka(ds, core, 8)
        assert _connected(n, edges)


def _connected(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        parent[find(e.u)] = find(e.v)
    return len({find(i) for i in range(n)}) == 1


@pytest.mark.parametrize("leaf", [1, 8])
def test_dt_boruvka_nondeterministic_mode_is_still_a_valid_mst(leaf):
    """Nondeterministic MSTs may vary on ties but must retain n-1 edges, connectivity
    and the deterministic MST weight multiset."""
    for trial, ds in _datasets():
        n = ds.n_rows()
        core = mixdex.core_distances(ds, 4)
        det = mixdex.dt_boruvka(ds, core, leaf)
        for _ in range(3):
            fast = mixdex.dt_boruvka(ds, core, leaf, deterministic=False)
            assert len(fast) == n - 1, trial
            assert _connected(n, fast), trial
            # MST weight multisets agree even if tied edges differ.
            assert sorted(e.w for e in fast) == sorted(e.w for e in det), trial


def _partition(labels):
    """Compare labels up to renaming while preserving noise=-1."""
    seen, out = {}, []
    for v in labels:
        out.append(-1 if v < 0 else seen.setdefault(v, len(seen)))
    return out


def test_hdbscan_result_does_not_depend_on_mst_determinism_flag():
    """Canonical HDBSCAN labels and GLOSH must match across tied MST choices.
    
    Allow rounding differences in summed stabilities."""
    for trial, ds in _datasets():
        ref = mixdex.hdbscan(ds, 4, 5, mixdex.HDBSCANMode.Exact, mixdex.SearchMethod.BallTree)
        for _ in range(3):
            got = mixdex.hdbscan(ds, 4, 5, mixdex.HDBSCANMode.Exact, mixdex.SearchMethod.BallTree,
                                 deterministic_mst=False)
            assert list(got.labels) == list(ref.labels), trial
            # Stability sum order depends on the MST; allow rounding differences.
            assert len(got.cluster_stabilities) == len(ref.cluster_stabilities), trial
            assert np.allclose(list(got.cluster_stabilities), list(ref.cluster_stabilities),
                               rtol=1e-12, atol=0.0), trial
            assert list(got.outlier_scores) == list(ref.outlier_scores), trial


def test_hdbscan_labels_are_canonically_numbered():
    """Canonical labels follow first point occurrence, preserving noise=-1.
    
    The stability array has one entry per cluster."""
    for trial, ds in _datasets():
        r = mixdex.hdbscan(ds, 4, 5, mixdex.HDBSCANMode.Exact, mixdex.SearchMethod.BallTree)
        labels = list(r.labels)
        assert labels == _partition(labels), trial
        n_clusters = len({v for v in labels if v >= 0})
        assert len(list(r.cluster_stabilities)) == n_clusters, trial


def test_graph_boruvka_and_dual_tree_statistics():
    graph = mixdex.Graph(3)
    graph.add_edge(0, 1, 1.0)
    graph.add_edge(1, 2, 2.0)
    graph.add_edge(0, 2, 4.0)
    assert _total(mixdex.boruvka(graph)) == 3.0

    numeric = np.array([[0.0], [1.0], [3.0]])
    data = make(numeric, np.empty((3, 0), dtype=np.int32))
    core = [0.0] * 3
    result = mixdex.dt_boruvka_with_stats(data, core, leaf_size=1)
    stats = result.stats
    assert _total(result.edges) == _total(mixdex.dt_boruvka(data, core, 1)) == 3.0
    assert stats.total_calls > 0 and stats.iterations > 0
    assert stats.pruned_ratio() == stats.pruned_calls / stats.total_calls
    assert stats.zero_lb_ratio() == stats.zero_lb_calls / stats.total_calls
    assert repr(stats).startswith("DTBoruvkaStats(")
    empty = mixdex.Dataset()
    assert mixdex.dt_boruvka(empty, []) == []
    result = mixdex.dt_boruvka_with_stats(empty, [])
    assert result.edges == [] and result.stats.iterations == 0
    assert result.stats.pruned_ratio() == result.stats.zero_lb_ratio() == 0.0


def test_condensed_tree_bindings_on_two_points():
    core = [1.0, 1.0]
    edges = [mixdex.Edge(0, 1, 2.0), mixdex.Edge(0, 0, 1.0), mixdex.Edge(1, 1, 1.0)]
    rows, birth, next_cluster, final = mixdex.build_condensed_tree(edges, 2, 2, core)
    assert next_cluster == 3
    assert sorted(row.child_cl for row in rows) == [0, 1]
    labels, stabilities = mixdex.extract_clusters(rows, birth, 2, next_cluster, final)
    assert labels == [-1, -1]
    assert stabilities == []
    assert mixdex.compute_glosh(core, rows, [-1], 2, next_cluster) == [0.0, 0.0]


@pytest.mark.parametrize(
    "edges,n,minimum,core,diagnostic",
    [
        ([], 2**31 - 1, 1, [], "no room for cluster IDs"),
        ([], 1, 0, [0.0], "condensed-tree size"),
        ([], 1, 1, [], "core distance count"),
        ([], 1, 1, [float("nan")], "finite and nonnegative"),
        ([], 1, 1, [-1.0], "finite and nonnegative"),
        ([mixdex.Edge(-1, 0, 0.0)], 1, 1, [0.0], "edge vertex"),
        ([mixdex.Edge(0, -1, 0.0)], 1, 1, [0.0], "edge vertex"),
        ([mixdex.Edge(1, 0, 0.0)], 1, 1, [0.0], "edge vertex"),
        ([mixdex.Edge(0, 1, 0.0)], 1, 1, [0.0], "edge vertex"),
        ([mixdex.Edge(0, 0, -1.0)], 1, 1, [0.0], "distance must be nonnegative"),
        ([mixdex.Edge(0, 0, float("nan"))], 1, 1, [0.0], "distance must be nonnegative"),
    ],
)
def test_condensed_tree_rejects_invalid_input(edges, n, minimum, core, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        mixdex.build_condensed_tree(edges, n, minimum, core)


def test_condensed_tree_tied_self_edge_on_a_third_vertex():
    edge = mixdex.Edge
    core = [1.0, 1.0, 3.0]
    edges = [edge(0, 1, 3.0), edge(2, 2, 3.0), edge(1, 2, 2.0),
             edge(0, 0, 1.0), edge(1, 1, 1.0)]
    rows, birth, next_cl, final = mixdex.build_condensed_tree(edges, 3, 2, core)
    assert next_cl == 4
    expected = [(0, 1 / 3), (1, 1 / 2), (2, 1 / 2)]
    assert sorted((row.child_cl, row.lambda_) for row in rows) == expected
    assert mixdex.extract_clusters(rows, birth, 3, next_cl, final) == ([-1] * 3, [])
    assert mixdex.compute_glosh(core, rows, [-1], 3, next_cl) == pytest.approx([1 / 3, 0, 0])


@pytest.mark.parametrize(
    "birth,n,next_cl,final,error",
    [
        ([], -1, 1, [], "condensed-tree size"),
        ([], 2, 2, [], "condensed-tree size"),
        ([], 2, 3, [2, 2], "birth levels"),
        ([0], 2, 3, [], "final clusters"),
        ([0], 2, 3, [0, 2], "final cluster ID"),
        ([0], 2, 3, [2, 3], "final cluster ID"),
    ],
)
def test_condensed_tree_extraction_checks_metadata(birth, n, next_cl, final, error):
    with pytest.raises(ValueError, match=error):
        mixdex.extract_clusters([], birth, n, next_cl, final)


@pytest.mark.parametrize(
    "parents,n,next_cl,error",
    [
        ([], -1, 1, "condensed-tree size"),
        ([], 2, 1, "condensed-tree size"),
        ([], 2, 3, "parent offsets"),
        ([-1, -2], 2, 4, "parent offset must precede"),
        ([-1, 1], 2, 4, "parent offset must precede"),
        ([1, -1], 2, 4, "parent offset must precede"),
    ],
)
def test_glosh_checks_parent_offsets(parents, n, next_cl, error):
    with pytest.raises(ValueError, match=error):
        mixdex.compute_glosh([], [], parents, n, next_cl)


def test_empty_hdbscan_and_empty_hierarchy():
    empty = mixdex.Dataset()
    result = mixdex.hdbscan(empty, 1, 1, mixdex.MSTMode.Exact, mixdex.SearchMethod.BallTree)
    assert (result.labels, result.cluster_stabilities, result.outlier_scores) == ([], [], [])
    rows, birth, next_cl, final = mixdex.build_condensed_tree([], 0, 1, [])
    assert mixdex.extract_clusters(rows, birth, 0, next_cl, final) == ([], [])
    assert mixdex.compute_glosh([], rows, [-1], 0, next_cl) == []


def test_glosh_preserves_empty_parent_table():
    assert mixdex.compute_glosh([], [], [], 0, 0) == []


def test_condensed_tree_extraction_accepts_unassigned_points():
    assert mixdex.extract_clusters([], [0], 2, 3, [-1, 2]) == ([-1, -1], [])



def test_condensed_spanning_forest_matches_explicit_infinite_bridges():
    e = mixdex.Edge
    core = [0.0] * 5
    finite = [e(0, 1, 4.0), e(2, 3, 1.0)]
    full = [e(0, 2, np.inf), e(0, 4, np.inf), *finite]

    def signature(edges):
        rows, birth, next_cl, final = mixdex.build_condensed_tree(edges, 5, 2, core)
        values = [(r.parent_cl, r.child_cl, r.lambda_, r.size) for r in rows]
        labels, stability = mixdex.extract_clusters(rows, birth, 5, next_cl, final)
        return values, labels, stability

    rows, labels, stability = signature(finite)
    assert (rows, labels, stability) == signature(full)
    assert labels == [0, 0, 1, 1, -1]
    assert stability == [0.5, 2.0]
    assert sorted((child, lam) for _, child, lam, _ in rows if child < 5) == [
        (0, 0.25), (1, 0.25), (2, 1.0), (3, 1.0), (4, 0.0)
    ]


def test_hdbscan_handles_an_unrepresentable_tree_edge():
    largest = np.finfo(float).max
    data = make(np.array([[-largest], [largest]]), np.empty((2, 0), dtype=np.int32))
    assert np.isinf(mixdex.distance(data, 0, 1))
    result = mixdex.hdbscan(data, 1, 2, mixdex.MSTMode.Exact, mixdex.SearchMethod.BallTree)
    assert result.labels == [-1, -1]
    assert result.cluster_stabilities == []
    assert result.outlier_scores == [1.0, 1.0]


def test_extraction_reports_stability_only_for_assigned_clusters():
    edge = mixdex.Edge
    mst = [edge(1, 2, 5.0), edge(2, 3, 2.0), edge(0, 1, 1.0)]
    rows, birth, next_cl, final = mixdex.build_condensed_tree(mst, 4, 2, [0.0] * 4)

    assigned = [-1, -1, *final[2:]]
    labels, stabilities = mixdex.extract_clusters(rows, birth, 4, next_cl, assigned)
    assert labels == [-1, -1, 0, 0]
    assert stabilities == pytest.approx([0.6])
    assert mixdex.extract_clusters(rows, birth, 4, next_cl, [-1] * 4) == ([-1] * 4, [])


def test_extraction_rejects_repeated_cluster_birth():
    edge = mixdex.Edge
    mst = [edge(1, 2, 5.0), edge(2, 3, 2.0), edge(0, 1, 1.0)]
    rows, birth, next_cl, final = mixdex.build_condensed_tree(mst, 4, 2, [0.0] * 4)

    cluster_birth = next(row for row in rows if row.child_cl >= 4)
    with pytest.raises(ValueError, match="cluster must have one birth"):
        mixdex.extract_clusters([*rows, cluster_birth], birth, 4, next_cl, final)


def test_condensation_keeps_component_after_redundant_edge_cut():
    edge = mixdex.Edge
    triangle = [edge(0, 1, 3.0), edge(1, 2, 2.0), edge(2, 0, 1.0)]
    rows, birth, next_cl, final = mixdex.build_condensed_tree(triangle, 3, 2, [0.0] * 3)
    assert sorted((row.child_cl, row.lambda_) for row in rows) == [(0, 1.0), (1, 0.5), (2, 1.0)]
    assert mixdex.extract_clusters(rows, birth, 3, next_cl, final) == ([-1] * 3, [])


@pytest.mark.parametrize(
    "self_weights,departures,labels,stabilities",
    [
        ([1.0, 1.0], [1.0, 1.0], [0, 1], [0.5, 0.5]),
        ([2.0, 1.0], [0.5, 1.0], [-1, -1], []),
        ([2.0, 2.0], [0.5, 0.5], [-1, -1], []),
    ],
)
def test_condensation_keeps_singletons_until_their_self_edges_are_removed(
    self_weights, departures, labels, stabilities
):
    edge = mixdex.Edge
    mst = [edge(0, 1, 2.0), edge(0, 0, self_weights[0]), edge(1, 1, self_weights[1])]
    rows, birth, next_cl, final = mixdex.build_condensed_tree(mst, 2, 1, self_weights)
    point_rows = sorted((row.child_cl, row.lambda_) for row in rows if row.child_cl < 2)
    assert point_rows == list(enumerate(departures))
    assert mixdex.extract_clusters(rows, birth, 2, next_cl, final) == (labels, stabilities)


def test_hdbscan_zero_core_self_edges_keep_singletons_until_infinite_density():
    data = make(np.array([[0.0], [2.0]]), np.empty((2, 0), dtype=np.int32))
    result = mixdex.hdbscan(data, 1, 1, mixdex.MSTMode.Exact, mixdex.SearchMethod.BallTree)
    assert result.labels == [0, 1]
    assert result.cluster_stabilities == [np.inf, np.inf]
    assert result.outlier_scores == [0.0, 0.0]


def test_glosh_at_infinite_point_density_has_zero_outlier_score():
    data = make(np.array([[0.0], [5e-13]]), np.empty((2, 0), dtype=np.int32))
    result = mixdex.hdbscan(data, 1, 2, mixdex.MSTMode.Exact, mixdex.SearchMethod.BallTree)
    assert result.outlier_scores == [0.0, 0.0]


def test_condensation_profile_counts_completed_steps():
    if not hasattr(mixdex, "_fp_stats"):
        pytest.skip("fast-path profiling disabled")

    def build(n, cuts, loops=()):
        links = [mixdex.Edge(i, i + 1, cuts.get(i, 1.0)) for i in range(n - 1)]
        edges = links + [mixdex.Edge(i, i, 3.0) for i in loops]
        edges.sort(key=lambda edge: edge.w, reverse=True)
        mixdex.build_condensed_tree(edges, n, 2, [0.0] * n)

    mixdex._fp_reset()
    count_fields = ("multicluster", "multinonself", "group_gt2", "self_unrelated", "cap_bothbig", "ok")
    try:
        assert all(value == 0 for value in mixdex._fp_stats().values())
        build(160, {79: 4.0, 0: 3.0, 80: 3.0})
        build(64, {0: 3.0}, (0, 1))
        build(64, {0: 3.0}, (3,))
        build(64, {0: 3.0})
        stats = mixdex._fp_stats()
        assert stats["hot_steps"] == sum(stats[key] for key in count_fields)
        assert all(stats[key] > 0 for key in count_fields)
        assert stats["multinonself_avg_edges"] > 1
        assert stats["multinonself_avg_size"] > 50
    finally:
        mixdex._fp_reset()
