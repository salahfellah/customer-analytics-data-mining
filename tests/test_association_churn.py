import pandas as pd
import pytest

from src.association import basket_matrix, frequent_itemsets, mine_rules
from src.churn import FEATURES, build_dataset, churn_labels, top_share_precision


@pytest.fixture
def baskets():
    # 10 factures : A et B presque toujours ensemble, C indépendant
    invoices = {
        "1": "AB", "2": "AB", "3": "AB", "4": "ABC", "5": "AB",
        "6": "C", "7": "C", "8": "A", "9": "D", "10": "D",
    }
    rows = [(inv, code, f"PRODUIT {code}", "United Kingdom") for inv, codes in invoices.items() for code in codes]
    return pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Country"])


def test_basket_matrix_drops_rare_products_but_keeps_all_baskets(baskets):
    basket = basket_matrix(baskets, min_support=0.25)
    assert len(basket) == 10                      # le dénominateur du support reste 10 factures
    assert set(basket.columns) == {"PRODUIT A", "PRODUIT B", "PRODUIT C"}  # D : 2/10 < 0,25
    assert basket["PRODUIT A"].sum() == 6


def test_rules_find_a_and_b_together(baskets):
    basket = basket_matrix(baskets, min_support=0.2)
    itemsets = frequent_itemsets(basket, min_support=0.2)
    rules = mine_rules(itemsets, n_baskets=len(basket), min_lift=1.2)
    top = rules.iloc[0]
    assert {top["Si le panier contient"], top["Alors il contient aussi"]} == {"PRODUIT A", "PRODUIT B"}
    assert top["support"] == pytest.approx(0.5)
    # lift(A → B) = P(A et B) / (P(A) P(B)) = 0,5 / (0,6 × 0,5)
    assert top["lift"] == pytest.approx(0.5 / (0.6 * 0.5))


@pytest.fixture
def history():
    dates = ["2011-01-05", "2011-02-05", "2011-03-05",   # client 1 : achète encore après la coupure
             "2011-01-10", "2011-02-20",                 # client 2 : n'achète plus
             "2009-01-01",                               # client 3 : inactif depuis plus d'un an
             "2011-04-10", "2011-08-01"]
    customers = [1, 1, 1, 2, 2, 3, 1, 4]
    return pd.DataFrame({
        "Invoice": [str(i) for i in range(len(dates))], "StockCode": "A",
        "InvoiceDate": pd.to_datetime(dates), "TotalPrice": 10.0,
        "CustomerID": pd.array(customers, dtype="Int64"), "Country": "United Kingdom",
    })


def test_build_dataset_uses_only_the_past_and_active_customers(history):
    X, y = build_dataset(history, "2011-04-01", horizon_days=90)
    assert list(X.columns) == FEATURES
    assert sorted(X.index) == [1, 2]             # 3 inactif depuis > 365 jours, 4 pas encore client
    assert X.loc[1, "n_invoices"] == 3           # l'achat du 10 avril (après la coupure) n'est pas compté
    assert X.loc[1, "recency_days"] == 27
    assert y.loc[1] == 0 and y.loc[2] == 1


def test_churn_labels_refuse_incomplete_window(history):
    with pytest.raises(ValueError):
        churn_labels(history, pd.Timestamp("2011-07-01"), [1], horizon_days=90)


def test_top_share_precision():
    # les 2 clients au score le plus élevé (40 %) sont bien les 2 churners
    assert top_share_precision([1, 0, 1, 0, 0], [0.9, 0.1, 0.8, 0.2, 0.3], share=0.4) == 1.0
    assert top_share_precision([1, 0, 1, 0, 0], [0.1, 0.9, 0.8, 0.2, 0.3], share=0.4) == 0.5


def test_signed_log1p_keeps_sign_and_order():
    import numpy as np

    from src.churn import signed_log1p

    values = np.array([-10.0, 0.0, 1.0, 100.0])
    out = signed_log1p(values)
    assert out[1] == 0 and out[0] < 0 < out[2] < out[3]


def test_threshold_for_precision_reaches_target():
    import numpy as np
    from sklearn.metrics import precision_score

    from src.churn import threshold_for_precision

    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    t = threshold_for_precision(y, scores, min_precision=0.75)
    assert precision_score(y, scores >= t) >= 0.75
