"""Règles d'association : quels produits sont achetés ensemble ?

Chaque facture est un « panier ». On cherche les ensembles de produits fréquents (Apriori, FP-Growth),
puis les règles A → B, évaluées par :
- support : part des paniers contenant A et B ;
- confiance : P(B | A), part des paniers contenant A qui contiennent aussi B ;
- lift : confiance / P(B). Un lift de 1 = indépendance ; > 1 = A et B vont ensemble plus que par hasard.
"""

import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

ALGORITHMS = {"Apriori": apriori, "FP-Growth": fpgrowth}


def product_names(df: pd.DataFrame) -> pd.Series:
    """Description la plus fréquente de chaque code produit (une même référence a parfois plusieurs libellés)."""
    return (df.dropna(subset=["Description"])
            .groupby("StockCode")["Description"]
            .agg(lambda s: s.value_counts().index[0]))


def basket_matrix(df: pd.DataFrame, min_support: float, country: str | None = None) -> pd.DataFrame:
    """Matrice booléenne factures × produits, limitée aux produits dont le support atteint min_support.

    Un produit moins fréquent que min_support ne peut figurer dans aucun ensemble fréquent : le retirer
    dès le départ ne change pas le résultat et réduit fortement la mémoire utilisée.
    """
    data = df if country is None else df[df["Country"] == country]
    pairs = data[["Invoice", "StockCode"]].drop_duplicates()
    n_baskets = pairs["Invoice"].nunique()
    support = pairs["StockCode"].value_counts() / n_baskets
    keep = support[support >= min_support].index
    pairs = pairs[pairs["StockCode"].isin(keep)]
    basket = pd.crosstab(pairs["Invoice"], pairs["StockCode"]).astype(bool)
    # les factures sans aucun produit fréquent comptent quand même dans le dénominateur du support
    missing = n_baskets - len(basket)
    if missing:
        empty = pd.DataFrame(False, index=[f"_vide_{i}" for i in range(missing)], columns=basket.columns)
        basket = pd.concat([basket, empty])
    names = product_names(data)
    basket.columns = [names.get(code, code) for code in basket.columns]
    return basket.T.groupby(level=0).any().T  # deux codes avec le même libellé → une seule colonne


def frequent_itemsets(basket: pd.DataFrame, min_support: float, algorithm: str = "FP-Growth",
                      max_len: int = 3) -> pd.DataFrame:
    itemsets = ALGORITHMS[algorithm](basket, min_support=min_support, use_colnames=True, max_len=max_len)
    itemsets["Taille"] = itemsets["itemsets"].apply(len)
    return itemsets.sort_values("support", ascending=False).reset_index(drop=True)


def mine_rules(itemsets: pd.DataFrame, n_baskets: int, min_lift: float = 1.0,
               min_confidence: float = 0.0) -> pd.DataFrame:
    rules = association_rules(itemsets, num_itemsets=n_baskets, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence].copy()
    rules["Si le panier contient"] = [" + ".join(sorted(s)) for s in rules["antecedents"]]
    rules["Alors il contient aussi"] = [" + ".join(sorted(s)) for s in rules["consequents"]]
    return rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def compare_algorithms(basket: pd.DataFrame, supports, max_len: int = 3) -> pd.DataFrame:
    """Temps de calcul d'Apriori et de FP-Growth, et vérification qu'ils trouvent les mêmes ensembles."""
    rows = []
    for min_support in supports:
        found = {}
        for name, algo in ALGORITHMS.items():
            # Apriori en mode « low_memory » : il génère les candidats sans les stocker tous en mémoire
            options = {"low_memory": True} if name == "Apriori" else {}
            start = time.perf_counter()
            result = algo(basket, min_support=min_support, use_colnames=True, max_len=max_len, **options)
            rows.append({"Support minimal": min_support, "Algorithme": name,
                         "Temps (s)": time.perf_counter() - start, "Ensembles fréquents": len(result)})
            found[name] = set(result["itemsets"])
        rows[-1]["Mêmes résultats"] = rows[-2]["Mêmes résultats"] = found["Apriori"] == found["FP-Growth"]
    return pd.DataFrame(rows)
