"""Indicateurs RFM (Récence, Fréquence, Montant) et segments métier.

- Récence : nombre de jours entre le dernier achat et la date de référence ;
- Fréquence : nombre de factures distinctes ;
- Montant : chiffre d'affaires total du client.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]


def reference_date(df: pd.DataFrame) -> pd.Timestamp:
    """Lendemain (à minuit) du dernier jour de données : un achat ce dernier jour donne une récence de 0."""
    return df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)


def compute_rfm(df: pd.DataFrame, reference: pd.Timestamp | None = None) -> pd.DataFrame:
    """Une ligne par client avec Recency (jours), Frequency (factures) et Monetary (£)."""
    if reference is None:
        reference = reference_date(df)
    history = df[df["InvoiceDate"] < reference]
    grouped = history.groupby("CustomerID")
    rfm = pd.DataFrame({
        "Recency": (reference - grouped["InvoiceDate"].max()).dt.days,
        "Frequency": grouped["Invoice"].nunique(),
        "Monetary": grouped["TotalPrice"].sum(),
    })
    return rfm


EXTRA_COLUMNS = ["AvgBasket", "NbProducts", "TenureDays"]


def extra_features(df: pd.DataFrame, reference: pd.Timestamp | None = None) -> pd.DataFrame:
    """Variables complémentaires par client, pour décrire les segments au-delà de R, F, M.

    - AvgBasket : panier moyen (£ par facture) ;
    - NbProducts : nombre de produits différents achetés ;
    - TenureDays : ancienneté, en jours depuis le premier achat.
    """
    if reference is None:
        reference = reference_date(df)
    history = df[df["InvoiceDate"] < reference]
    grouped = history.groupby("CustomerID")
    return pd.DataFrame({
        "AvgBasket": grouped["TotalPrice"].sum() / grouped["Invoice"].nunique(),
        "NbProducts": grouped["StockCode"].nunique(),
        "TenureDays": (reference - grouped["InvoiceDate"].min()).dt.days,
    })


def _quintile(values: pd.Series, reverse: bool = False, q: int = 5) -> pd.Series:
    """Score de 1 à q par quantiles. Le rang évite les bornes en double (beaucoup de clients à 1 facture)."""
    labels = list(range(q, 0, -1)) if reverse else list(range(1, q + 1))
    return pd.qcut(values.rank(method="first"), q, labels=labels).astype(int)


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Scores R, F, M de 1 (moins bon) à 5 (meilleur). Une faible récence donne un score R élevé."""
    scores = pd.DataFrame({
        "R": _quintile(rfm["Recency"], reverse=True),
        "F": _quintile(rfm["Frequency"]),
        "M": _quintile(rfm["Monetary"]),
    }, index=rfm.index)
    scores["FM"] = np.ceil((scores["F"] + scores["M"]) / 2).astype(int)
    return scores


# Segments classiques de la grille RFM, définis sur R et sur la moyenne de F et M (FM).
# L'ordre compte : la première condition vraie l'emporte.
SEGMENT_RULES = [
    ("Champions", lambda s: (s["R"] >= 4) & (s["FM"] >= 4)),
    ("Clients fidèles", lambda s: (s["R"] == 3) & (s["FM"] >= 4)),
    ("À ne pas perdre", lambda s: (s["R"] <= 2) & (s["FM"] >= 4)),
    ("Fidèles potentiels", lambda s: (s["R"] >= 4) & (s["FM"] >= 2)),
    ("Nouveaux clients", lambda s: (s["R"] >= 4) & (s["FM"] == 1)),
    ("À surveiller", lambda s: (s["R"] == 3) & (s["FM"] >= 2)),
    ("À risque", lambda s: (s["R"] <= 2) & (s["FM"] == 3)),
    ("Sur le départ", lambda s: (s["R"] == 3) & (s["FM"] == 1)),
    ("Hibernants", lambda s: (s["R"] <= 2) & (s["FM"] <= 2)),
]
SEGMENT_ORDER = [name for name, _ in SEGMENT_RULES]


def rfm_segments(scores: pd.DataFrame) -> pd.Series:
    """Affecte à chaque client un segment métier lisible à partir de ses scores R et FM."""
    conditions = [rule(scores) for _, rule in SEGMENT_RULES]
    segment = np.select(conditions, SEGMENT_ORDER, default="Autres")
    return pd.Series(pd.Categorical(segment, categories=SEGMENT_ORDER + ["Autres"]), index=scores.index,
                     name="Segment")


def scale_for_clustering(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """log(1 + x) puis standardisation.

    Les trois variables sont très asymétriques (quelques très gros clients) : sans le log, K-means
    isolerait seulement les valeurs extrêmes. La standardisation donne le même poids aux trois axes.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(np.log1p(rfm[RFM_COLUMNS]))
    return X, scaler
