import numpy as np
import scipy.sparse as sp

from graphinsight.metrics import beyond_accuracy, ranking_metrics, serendipity
from graphinsight.models.base import topk


def test_ranking_metrics_hand_computed():
    recs = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    truth = [{2, 4, 9}, {10}]
    m = ranking_metrics(recs, truth, ks=(4,))
    # usuario 0: aciertos en posiciones 2 y 4
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert np.isclose(m["ndcg@4"][0], dcg / idcg)
    assert np.isclose(m["precision@4"][0], 0.5)
    assert np.isclose(m["recall@4"][0], 2 / 3)
    assert np.isclose(m["map@4"][0], (1 / 2 + 2 / 4) / 3)
    assert np.isclose(m["mrr@4"][0], 0.5)
    assert m["hit_rate@4"][0] == 1 and m["hit_rate@4"][1] == 0 and m["ndcg@4"][1] == 0


def test_empty_slots_never_hit():
    m = ranking_metrics(np.array([[-1, -1]]), [{0}], ks=(2,))
    assert m["recall@2"][0] == 0


def test_topk_deterministic_ties_and_inf():
    S = np.array([[1.0, 3.0, 3.0, -np.inf, 0.5]])
    assert topk(S, 4).tolist() == [[1, 2, 0, 4]]
    assert topk(S, 6).tolist() == [[1, 2, 0, 4, -1, -1]]


def test_beyond_accuracy_bounds():
    X = sp.csr_matrix(np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=float))
    recs = np.array([[2, 3], [1, 3], [1, 2]])
    b = beyond_accuracy(recs, X, k=2)
    assert b["coverage@2"] == 0.75
    assert 0 <= b["gini@2"] <= 1 and 0 <= b["ild@2"] <= 1
    assert np.isclose(serendipity(recs, [{2}, {0}, {1}], np.array([[2, 0]] * 3), k=2), [0, 0, 0.5]).all()
