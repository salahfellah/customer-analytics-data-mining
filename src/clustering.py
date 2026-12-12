"""Clustering des clients sur les variables RFM : K-means, DBSCAN et classification hiérarchique."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.config import RANDOM_STATE
from src.rfm import RFM_COLUMNS


def evaluate_kmeans(X: np.ndarray, ks=range(2, 11), sample_size: int = 5000) -> pd.DataFrame:
    """Inertie (méthode du coude) et indices de qualité pour chaque nombre de clusters k.

    - silhouette : de -1 à 1, plus haut = clusters plus compacts et mieux séparés ;
    - Davies-Bouldin : plus bas = mieux ;
    - Calinski-Harabasz : plus haut = mieux.
    """
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({
            "k": k,
            "Inertie": model.inertia_,
            "Silhouette": silhouette_score(X, model.labels_, sample_size=min(sample_size, len(X)),
                                           random_state=RANDOM_STATE),
            "Davies-Bouldin": davies_bouldin_score(X, model.labels_),
            "Calinski-Harabasz": calinski_harabasz_score(X, model.labels_),
        })
    return pd.DataFrame(rows).set_index("k")


def fit_kmeans(X: np.ndarray, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)


def k_distances(X: np.ndarray, k: int) -> np.ndarray:
    """Distance de chaque point à son k-ième voisin, triée : sert à choisir eps pour DBSCAN."""
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return np.sort(distances[:, -1])


def knee_point(values: np.ndarray) -> float:
    """Valeur au « coude » d'une courbe croissante : le point le plus éloigné de la corde.

    On cherche le coude sur les 99 % premiers points pour que les quelques valeurs extrêmes de la fin
    de courbe ne l'écrasent pas.
    """
    y = np.asarray(values, dtype=float)
    y = y[: max(3, int(0.99 * len(y)))]
    x = np.linspace(0, 1, len(y))
    y_norm = (y - y.min()) / (y.max() - y.min())
    gap = x - y_norm  # la courbe est sous la corde y = x
    return float(y[np.argmax(gap)])


def run_dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Étiquettes DBSCAN ; -1 désigne les points considérés comme du bruit (clients atypiques)."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def hierarchical_labels(X: np.ndarray, k: int) -> np.ndarray:
    """Classification ascendante hiérarchique, critère de Ward (même objectif que K-means)."""
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


def profile_clusters(rfm: pd.DataFrame, labels, label_name: str = "Cluster") -> pd.DataFrame:
    """Taille, part du chiffre d'affaires et valeurs médianes de R, F, M par cluster."""
    data = rfm[RFM_COLUMNS].assign(**{label_name: labels})
    profile = data.groupby(label_name).agg(
        Clients=("Recency", "size"),
        Récence_médiane=("Recency", "median"),
        Fréquence_médiane=("Frequency", "median"),
        Montant_médian=("Monetary", "median"),
        CA=("Monetary", "sum"),
    )
    profile["% clients"] = 100 * profile["Clients"] / profile["Clients"].sum()
    profile["% CA"] = 100 * profile["CA"] / profile["CA"].sum()
    return profile


def describe_cluster(row: pd.Series, overall: pd.Series) -> str:
    """Nom lisible d'un cluster, d'après ses médianes comparées aux médianes de tous les clients."""
    recent = row["Récence_médiane"] < overall["Recency"]
    frequent = row["Fréquence_médiane"] > overall["Frequency"]
    valuable = row["Montant_médian"] > overall["Monetary"]
    if recent and frequent and valuable:
        return "Meilleurs clients"
    if not recent and (frequent or valuable):
        return "Bons clients devenus inactifs"
    if recent and (frequent or valuable):
        return "Clients actifs réguliers"
    if recent:
        return "Clients récents, peu d'achats"
    return "Clients occasionnels inactifs"
