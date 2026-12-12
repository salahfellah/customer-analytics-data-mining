"""Prédiction du churn : quels clients actifs ne vont plus acheter ?

Définition (pas de résiliation explicite dans un commerce en ligne, il faut en choisir une) :
à une date de coupure T, on considère les clients ayant acheté au cours des 365 jours précédents.
Un client est « churné » s'il ne passe aucune commande pendant les HORIZON_DAYS jours qui suivent T.

Les variables ne sont calculées qu'avec les transactions antérieures à T : aucune information
du futur n'entre dans le modèle.
"""

import numpy as np
import pandas as pd

HORIZON_DAYS = 90
LOOKBACK_DAYS = 365
# coupures retenues dans notebooks/04_churn.ipynb (même date de l'année, à un an d'écart)
TRAIN_CUTOFF_DEFAULT = pd.Timestamp("2010-09-09")
TEST_CUTOFF_DEFAULT = pd.Timestamp("2011-09-09")

FEATURES = [
    "recency_days", "tenure_days", "n_invoices", "n_invoices_90d", "n_invoices_365d",
    "monetary", "monetary_90d", "monetary_365d", "avg_basket", "avg_items_per_invoice",
    "n_products", "mean_days_between", "recency_vs_rhythm", "spend_trend", "active_months_365d", "is_uk",
]


def customer_features(df: pd.DataFrame, cutoff: pd.Timestamp, lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Variables par client à la date de coupure, pour les clients actifs sur la période d'observation."""
    history = df[df["InvoiceDate"] < cutoff]
    invoices = history.groupby(["CustomerID", "Invoice"]).agg(
        date=("InvoiceDate", "min"), amount=("TotalPrice", "sum"), items=("StockCode", "nunique"),
        country=("Country", "first"))

    by_customer = invoices.groupby(level="CustomerID")
    first, last = by_customer["date"].min(), by_customer["date"].max()
    active = last[last >= cutoff - pd.Timedelta(days=lookback_days)].index
    invoices = invoices.loc[invoices.index.get_level_values("CustomerID").isin(active)]
    by_customer = invoices.groupby(level="CustomerID")

    def window(days: int, start_days: int = 0) -> pd.DataFrame:
        lo = cutoff - pd.Timedelta(days=days + start_days)
        hi = cutoff - pd.Timedelta(days=start_days)
        return invoices[(invoices["date"] >= lo) & (invoices["date"] < hi)].groupby(level="CustomerID")

    f = pd.DataFrame(index=active.sort_values())
    f.index.name = "CustomerID"
    f["recency_days"] = (cutoff - last).dt.days
    f["tenure_days"] = (cutoff - first).dt.days
    f["n_invoices"] = by_customer.size()
    f["n_invoices_90d"] = window(90).size()
    f["n_invoices_365d"] = window(365).size()
    f["monetary"] = by_customer["amount"].sum()
    f["monetary_90d"] = window(90)["amount"].sum()
    f["monetary_365d"] = window(365)["amount"].sum()
    previous_90d = window(90, start_days=90)["amount"].sum()
    f = f.fillna({c: 0 for c in ["n_invoices_90d", "n_invoices_365d", "monetary_90d", "monetary_365d"]})
    f["avg_basket"] = f["monetary"] / f["n_invoices"]
    f["avg_items_per_invoice"] = by_customer["items"].mean()
    f["n_products"] = history[history["CustomerID"].isin(active)].groupby("CustomerID")["StockCode"].nunique()

    # rythme d'achat : intervalle moyen entre deux factures (ancienneté si une seule facture)
    span = (last - first).dt.days.reindex(f.index)
    f["mean_days_between"] = np.where(f["n_invoices"] > 1, span / (f["n_invoices"] - 1).clip(lower=1),
                                      f["tenure_days"])
    # > 1 : le client est « en retard » sur son rythme habituel
    f["recency_vs_rhythm"] = f["recency_days"] / f["mean_days_between"].clip(lower=1)
    # évolution des dépenses : 90 derniers jours par rapport aux 90 jours précédents (de -1 à +1)
    prev = previous_90d.reindex(f.index, fill_value=0)
    total = f["monetary_90d"] + prev
    f["spend_trend"] = np.where(total > 0, (f["monetary_90d"] - prev) / total.where(total > 0, 1), 0.0)
    f["active_months_365d"] = (invoices[invoices["date"] >= cutoff - pd.Timedelta(days=365)]
                               .assign(month=lambda x: x["date"].dt.to_period("M"))
                               .groupby(level="CustomerID")["month"].nunique()
                               .reindex(f.index, fill_value=0))
    country = by_customer["country"].agg(lambda s: s.value_counts().index[0])
    f["is_uk"] = (country == "United Kingdom").astype(int)
    return f[FEATURES]


def churn_labels(df: pd.DataFrame, cutoff: pd.Timestamp, customers, horizon_days: int = HORIZON_DAYS) -> pd.Series:
    """1 si le client n'achète rien entre la coupure et la coupure + horizon, 0 sinon."""
    end = cutoff + pd.Timedelta(days=horizon_days)
    if df["InvoiceDate"].max() < end - pd.Timedelta(days=1):
        raise ValueError(f"Les données s'arrêtent avant la fin de la fenêtre d'observation ({end:%d/%m/%Y}).")
    future = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < end)]
    buyers = set(future["CustomerID"].unique())
    return pd.Series([0 if c in buyers else 1 for c in customers], index=pd.Index(customers, name="CustomerID"),
                     name="churn")


def build_dataset(df: pd.DataFrame, cutoff, horizon_days: int = HORIZON_DAYS,
                  lookback_days: int = LOOKBACK_DAYS) -> tuple[pd.DataFrame, pd.Series]:
    cutoff = pd.Timestamp(cutoff)
    X = customer_features(df, cutoff, lookback_days)
    y = churn_labels(df, cutoff, X.index, horizon_days)
    return X, y


def signed_log1p(X):
    """log(1 + |x|) en gardant le signe : réduit l'asymétrie des montants et des comptages.

    Fonction nommée (et non lambda) pour que le pipeline puisse être sauvegardé avec joblib.
    """
    return np.sign(X) * np.log1p(np.abs(X))


def threshold_for_precision(y_true, scores, min_precision: float) -> float:
    """Plus petit seuil (donc rappel maximal) dont la précision atteint min_precision.

    Renvoie le seuil qui maximise la précision si aucun n'atteint l'objectif.
    """
    from sklearn.metrics import precision_recall_curve

    precision, _, thresholds = precision_recall_curve(y_true, scores)
    ok = np.where(precision[:-1] >= min_precision)[0]
    if len(ok) == 0:
        return float(thresholds[np.argmax(precision[:-1])])
    return float(thresholds[ok[0]])


def top_share_precision(y_true, scores, share: float = 0.2) -> float:
    """Taux de churn réel parmi les `share` clients au score le plus élevé (précision du ciblage)."""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(scores), kind="stable")
    n_top = int(np.ceil(share * len(order)))
    return float(y_true[order[:n_top]].mean())
