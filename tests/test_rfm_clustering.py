import numpy as np
import pandas as pd
import pytest

from src.clustering import knee_point, profile_clusters
from src.rfm import compute_rfm, rfm_scores, rfm_segments, scale_for_clustering


@pytest.fixture
def transactions():
    return pd.DataFrame({
        "Invoice": ["1", "1", "2", "3", "4"],
        "StockCode": ["A", "B", "A", "C", "A"],
        "InvoiceDate": pd.to_datetime(["2011-01-01", "2011-01-01", "2011-03-01", "2011-03-10", "2011-02-01"]),
        "TotalPrice": [10.0, 5.0, 20.0, 100.0, 7.0],
        "CustomerID": pd.array([1, 1, 1, 2, 3], dtype="Int64"),
    })


def test_compute_rfm(transactions):
    rfm = compute_rfm(transactions, reference=pd.Timestamp("2011-03-11"))
    assert rfm.loc[1, "Recency"] == 10           # dernier achat le 1er mars
    assert rfm.loc[1, "Frequency"] == 2          # factures 1 et 2 (deux lignes sur la facture 1)
    assert rfm.loc[1, "Monetary"] == pytest.approx(35.0)
    assert rfm.loc[2].tolist() == [1, 1, 100.0]


def test_compute_rfm_ignores_purchases_after_reference(transactions):
    rfm = compute_rfm(transactions, reference=pd.Timestamp("2011-02-15"))
    assert 2 not in rfm.index
    assert rfm.loc[1, "Monetary"] == pytest.approx(15.0)


def test_scores_and_segments_cover_every_customer():
    rng = np.random.default_rng(0)
    rfm = pd.DataFrame({"Recency": rng.integers(0, 700, 500), "Frequency": rng.integers(1, 30, 500),
                        "Monetary": rng.gamma(2, 500, 500)})
    scores = rfm_scores(rfm)
    assert scores[["R", "F", "M"]].isin(range(1, 6)).all().all()
    # le client le plus récent a le meilleur score R
    assert scores.loc[rfm["Recency"].idxmin(), "R"] == 5
    segments = rfm_segments(scores)
    assert segments.notna().all() and (segments != "Autres").all()


def test_scale_for_clustering_is_standardized():
    rfm = pd.DataFrame({"Recency": [1, 10, 100, 300], "Frequency": [1, 2, 5, 40], "Monetary": [10, 50, 500, 9000]})
    X, _ = scale_for_clustering(rfm)
    assert np.allclose(X.mean(axis=0), 0) and np.allclose(X.std(axis=0), 1)


def test_knee_point_on_elbow_curve():
    curve = np.concatenate([np.linspace(0, 1, 90), np.linspace(1.5, 10, 10)])
    assert 0.8 <= knee_point(curve) <= 1.5


def test_profile_clusters_shares_sum_to_100():
    rfm = pd.DataFrame({"Recency": [1, 2, 300, 400], "Frequency": [10, 8, 1, 1], "Monetary": [900, 700, 20, 30]})
    profile = profile_clusters(rfm, [0, 0, 1, 1])
    assert profile["% clients"].sum() == pytest.approx(100)
    assert profile.loc[0, "% CA"] == pytest.approx(100 * 1600 / 1650)


def test_extra_features(transactions):
    from src.rfm import extra_features

    extra = extra_features(transactions, reference=pd.Timestamp("2011-03-11"))
    assert extra.loc[1, "AvgBasket"] == pytest.approx(17.5)   # 35 £ sur 2 factures
    assert extra.loc[1, "NbProducts"] == 2                    # produits A et B
    assert extra.loc[1, "TenureDays"] == 69                   # premier achat le 1er janvier
