import numpy as np

from networks.metrics import (degree_correlation, degree_preserving_samples, global_series,
                              incident_turnover, node_metrics, triangles)


def test_node_metrics_directions():
    A = np.zeros((1, 3, 3), bool)
    A[0, 0, 1] = A[0, 0, 2] = True
    W = np.full((1, 3, 3), 0.5)
    m = node_metrics(A, W)
    assert m["out_degree"][0].tolist() == [2, 0, 0]
    assert m["in_degree"][0].tolist() == [0, 1, 1]
    assert np.isclose(m["out_strength"][0, 0], 1.0)


def test_triangles_undirected_projection():
    A = np.zeros((3, 3), bool)
    A[0, 1] = A[1, 2] = A[2, 0] = True        # directed cycle -> one undirected triangle
    assert triangles(A) == 1


def test_degree_preserving_keeps_degrees():
    rng = np.random.default_rng(0)
    A = rng.random((12, 12)) < 0.4
    np.fill_diagonal(A, False)
    for B in degree_preserving_samples(A, 5, rng):
        assert (B.sum(0) == A.sum(0)).all() and (B.sum(1) == A.sum(1)).all()
        assert not np.diag(B).any()


def test_turnover_and_global_series():
    A = np.zeros((2, 3, 3), bool)
    A[0, 0, 1] = True
    A[1, 1, 2] = True
    t = incident_turnover(A, 1)
    assert t[1].tolist() == [1, 2, 1]
    g = global_series(A, 1)
    assert g["turnover"][1] == 1.0


def test_degree_correlation_star_is_negative():
    A = np.zeros((5, 5), bool)
    A[0, 1:] = True
    assert np.isnan(degree_correlation(A)) or degree_correlation(A) < 0
