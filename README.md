# Analyse client e-commerce — Data Mining & Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue) ![License](https://img.shields.io/badge/License-MIT-green) ![Status](https://img.shields.io/badge/Statut-terminé-brightgreen)

Projet complet de data mining sur ~1 million de transactions réelles d'un commerce en ligne :
**segmentation des clients**, **règles d'association** et **prédiction du churn**, jusqu'à des
recommandations métier chiffrées.

📄 **Rapport de synthèse (lisible sans connaissances techniques) : [`reports/rapport.md`](reports/rapport.md)**

## Problématique

| # | Question métier | Technique |
|---|---|---|
| Q1 | Quels sont les différents types de clients ? | Segmentation RFM + clustering (K-means, DBSCAN, hiérarchique) |
| Q2 | Quels produits sont achetés ensemble ? | Règles d'association (Apriori, FP-Growth) |
| Q3 | Quels clients risquent de ne plus acheter ? | Classification supervisée + interprétabilité (SHAP) |

## Données

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI Machine Learning Repository) :
transactions d'un e-commerçant britannique entre décembre 2009 et décembre 2011.

Colonnes : `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`.

Les données ne sont pas versionnées. Pour les télécharger :

```bash
python -m src.download_data
```

## Avancement

- [x] Module A — Nettoyage et exploration (`notebooks/01_eda.ipynb`)
- [x] Module B — Segmentation RFM et clustering (`notebooks/02_segmentation.ipynb`)
- [x] Module C — Règles d'association (`notebooks/03_regles_association.ipynb`)
- [x] Module D — Prédiction du churn (`notebooks/04_churn.ipynb`)
- [x] Module E — Synthèse et recommandations (`notebooks/05_synthese.ipynb`, [`reports/rapport.md`](reports/rapport.md))

## Résultats clés

### Module A — Nettoyage et exploration

| Indicateur | Valeur |
|---|---|
| Lignes conservées | 767 351 / 1 067 371 (71,9 %) |
| Factures · Clients · Produits · Pays | 36 267 · 5 838 · 4 612 · 41 |
| Chiffre d'affaires | 16,3 M£ (déc. 2009 → déc. 2011) |
| Part du CA des 20 % meilleurs clients | 76,5 % |
| Clients n'ayant acheté qu'une fois | 27,6 % |

- Une annulation ne supprime pas la commande d'origine : sans appariement des annulations, des commandes de
  80 995 articles annulées le jour même faussaient l'analyse (ligne max. 168 470 £ → 8 925 £ après correction).
- Forte saisonnalité de fin d'année (commerce de cadeaux) et quasiment aucune vente le samedi.

![Chiffre d'affaires mensuel](reports/figures/01_ca_mensuel.png)
![Courbe de Pareto des clients](reports/figures/06_clients_pareto.png)

### Module B — Segmentation des clients

- **Grille RFM** (9 segments) : les « Champions » représentent 27 % des clients et **72 % du chiffre d'affaires**.
- **K-means, k = 4**, choisi sur deux critères (meilleure silhouette et meilleur Davies-Bouldin entre k = 3 et 10).
  À échantillon égal, K-means fait mieux que la classification hiérarchique sur les trois indices de qualité ;
  DBSCAN ne convient pas (les clients forment un continuum sans zones de densité séparées).

| Groupe K-means | Clients | CA | Action proposée |
|---|---|---|---|
| Meilleurs clients | 19,9 % | **73,2 %** | fidélisation, avant-premières |
| Bons clients devenus inactifs | 25,1 % | 16,7 % | réactivation personnalisée |
| Clients récents, peu d'achats | 21,2 % | 6,3 % | inciter à la 2ᵉ et 3ᵉ commande |
| Clients occasionnels inactifs | 33,8 % | 3,8 % | e-mail saisonnier peu coûteux |

![Clusters en ACP et t-SNE](reports/figures/21_kmeans_acp_tsne.png)

### Module C — Règles d'association

- 33 082 paniers (Royaume-Uni). Apriori et FP-Growth trouvent **exactement les mêmes 851 ensembles fréquents**
  (support ≥ 1 %) ; temps comparés de 3 % à 1 % de support.
- 229 règles (lift ≥ 3, confiance ≥ 50 %), dont **90 % relient des variantes d'un même produit** (couleurs) :
  le notebook les sépare des associations entre produits différents, plus utiles pour la vente croisée.
- Exemples : sucrier → pot à lait assorti (confiance 68 %, lift 25,5) ; tasses Regency → présentoir à gâteaux
  Regency (52 à 54 %, lift ≈ 6,5).

![Réseau des règles](reports/figures/16_reseau_regles.png)

### Module D — Prédiction du churn

Churn = aucun achat dans les 90 jours suivant une date de coupure. **Apprentissage sur la coupure de 2010, test
sur celle de 2011** (même date de l'année, à cause de la saisonnalité) : aucune information du futur n'entre dans
les variables, et le test porte sur une année jamais vue.

| Modèle | ROC AUC (validation croisée, 5 plis) | ROC AUC (test 2011) |
|---|---|---|
| **Régression logistique (retenue)** | **0,735 ± 0,009** | **0,761** |
| Forêt aléatoire | 0,723 ± 0,011 | 0,756 |
| SVM (RBF) | 0,718 ± 0,013 | 0,749 |
| XGBoost | 0,720 ± 0,012 | 0,740 |
| Arbre de décision | 0,716 ± 0,013 | 0,724 |

- Parmi les 20 % de clients au score le plus élevé, **77,5 % partent réellement** (49,5 % au hasard).
- Seuil métier (précision ≥ 60 %) : sur le test, 70 % des clients signalés partent et 62 % des partants sont repérés.
- SHAP : l'ancienneté, l'intervalle moyen entre deux achats et le retard sur ce rythme pèsent le plus.
- Modèle sauvegardé dans `models/churn_model.joblib` (avec ses seuils), rechargé et vérifié dans le notebook.

![Évaluation du churn](reports/figures/18_churn_evaluation.png)

### Module E — Synthèse

- Le taux de départ réel va de **21 %** (Champions) à **76 %** (Hibernants) : la segmentation RFM et le modèle
  concordent.
- **CA à risque** (probabilité de départ × CA des 12 derniers mois) : 1,49 M£, dont la moitié porte sur 20 % des
  clients, une liste de priorité directement utilisable par l'équipe commerciale.
- Cinq recommandations chiffrées et les limites du projet : [`reports/rapport.md`](reports/rapport.md).

## Installation

```bash
git clone https://github.com/salahfellah/customer-analytics-data-mining.git
cd customer-analytics-data-mining
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data      # ≈ 45 Mo depuis l'UCI
pytest
jupyter notebook notebooks/      # exécuter les notebooks dans l'ordre, de 01 à 05
```

## Structure

```
├── data/              raw/ et processed/ (non versionnés)
├── notebooks/         un notebook par module (01_eda → 05_synthese)
├── src/
│   ├── cleaning.py    nettoyage et journal des étapes
│   ├── rfm.py         indicateurs RFM, segments, variables complémentaires
│   ├── clustering.py  K-means, DBSCAN, hiérarchique, profils
│   ├── association.py paniers, Apriori / FP-Growth, règles
│   └── churn.py       variables à une date de coupure, cible, seuils
├── tests/             tests unitaires (pytest)
├── models/            modèle de churn entraîné (joblib)
└── reports/
    ├── rapport.md     rapport de synthèse
    ├── figures/       23 graphiques exportés
    └── *.csv, *.json  segments, règles et métriques
```

## Ce que j'ai appris

- **Le nettoyage décide des résultats.** Les annulations non appariées à leur commande d'origine créaient des
  ventes fictives de 80 995 articles ; sans ce travail, toute la segmentation aurait été faussée.
- **Le choix de la validation compte plus que le modèle.** Un découpage aléatoire aurait mélangé des périodes ;
  la coupure temporelle (apprentissage 2010, test 2011) mesure ce que le modèle ferait vraiment.
- **Un modèle simple peut gagner.** Les cinq modèles sont proches ; la régression logistique, la plus simple à
  expliquer, est la meilleure en validation croisée. Optimiser les hyperparamètres a peu changé les scores : la
  limite vient des données disponibles.
- **Une méthode adaptée à certaines données ne l'est pas à d'autres** : DBSCAN, très bon pour des groupes
  denses et séparés, n'apporte rien sur un continuum de clients.
- **Un résultat utile se traduit en action** : « CA à risque », top 20 % à relancer, lots de produits, plutôt
  qu'un score seul.

## Auteur

Gofrane El-Hadj Salah Fellah — élève ingénieur en génie logiciel (5ᵉ année), Université Constantine 2 – Abdelhamid Mehri

- GitHub : [salahfellah](https://github.com/salahfellah)
- LinkedIn : [salah-fellah](https://www.linkedin.com/in/salah-fellah)
- Email : [eng.fellahsalah@gmail.com](mailto:eng.fellahsalah@gmail.com)
