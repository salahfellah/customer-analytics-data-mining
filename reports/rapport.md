# Rapport de synthèse — Analyse client d'un commerce en ligne

*Projet de data mining et de machine learning sur deux ans de transactions réelles (Online Retail II, UCI).
Ce rapport s'adresse à un lecteur non technique ; le détail des méthodes est dans les notebooks.*

## 1. Contexte et questions

Un commerçant en ligne britannique, qui vend des articles de décoration et de cadeaux surtout à des
professionnels, veut mieux connaître ses clients pour cibler ses actions marketing. Le projet répond à trois
questions :

1. **Quels sont les différents types de clients ?** (segmentation)
2. **Quels produits sont achetés ensemble ?** (règles d'association)
3. **Quels clients risquent de ne plus acheter ?** (prédiction du départ, ou *churn*)

## 2. Données

- **1 067 371 lignes de factures**, du 1ᵉʳ décembre 2009 au 9 décembre 2011.
- Après nettoyage, **767 351 lignes** sont conservées (71,9 %) : **36 267 factures**, **5 838 clients**,
  **4 612 produits**, **41 pays**, pour **16,3 M£** de chiffre d'affaires.
- Les lignes retirées sont surtout celles **sans identifiant client** (23 %), inutilisables pour analyser des
  clients, ainsi que les doublons, les factures d'annulation et les frais (port, remises).
- Un point de vigilance : une annulation ne supprime pas la commande d'origine. Sans les apparier, des commandes
  de 80 995 articles annulées le jour même faussaient toute l'analyse.

Deux traits marquent l'activité : une **forte saisonnalité** (pic d'octobre-novembre, commerce de cadeaux) et une
**clientèle très concentrée** : les 20 % de meilleurs clients font 76,5 % du chiffre d'affaires.

## 3. Méthode, en bref

| Question | Méthode | Ce qu'il faut retenir |
|---|---|---|
| Types de clients | Indicateurs **RFM** (récence, fréquence, montant), grille de 9 segments, puis 3 algorithmes de regroupement comparés (K-means, DBSCAN, hiérarchique) | K-means en 4 groupes donne les meilleurs indices de qualité |
| Produits achetés ensemble | Règles d'association (Apriori, FP-Growth) sur 33 082 paniers du Royaume-Uni | Les deux algorithmes trouvent exactement les mêmes résultats |
| Clients sur le départ | 5 modèles de classification comparés ; apprentissage sur 2010, test sur 2011 | Le modèle est évalué sur une année qu'il n'a jamais vue, comme en usage réel |

Un client est considéré comme **parti** s'il n'achète rien dans les **90 jours** qui suivent une date donnée.

## 4. Résultats

### 4.1 Quatre types de clients

| Groupe | Part des clients | Part du CA | Portrait |
|---|---|---|---|
| Meilleurs clients | 20 % | **73 %** | achat il y a 16 jours, 13 factures, 4 900 £ |
| Bons clients devenus inactifs | 25 % | 17 % | plus d'achat depuis 6 mois, 4 factures |
| Clients récents, peu d'achats | 21 % | 6 % | arrivés depuis 7 mois, 3 factures |
| Clients occasionnels inactifs | 34 % | 4 % | une seule commande, il y a plus d'un an |

Un client sur cinq fait près des trois quarts du chiffre d'affaires : **perdre l'un d'eux coûte beaucoup plus que
d'en recruter un nouveau occasionnel.**

![Groupes de clients](figures/11_kmeans_clusters.png)

### 4.2 Les produits achetés ensemble

Neuf associations fortes sur dix relient **le même produit dans une autre couleur** : utile pour afficher
« existe aussi en… », pas pour vendre autre chose. Les associations entre produits différents sont plus rares mais
directement exploitables :

| Si le client achète… | …il achète aussi | Dans quelle proportion |
|---|---|---|
| une tasse Regency | le présentoir à gâteaux Regency 3 étages | 52 à 54 % des cas |
| le sucrier Red Retrospot | le petit pot à lait assorti | 68 % |
| les assiettes en carton à pois rouges | les serviettes assorties | 68 % |
| le jeu de cartes Vintage Heads and Tails | le jeu Vintage Snap Cards | 59 % |

### 4.3 Prédire les départs

- Un client actif sur deux (49,5 %) n'a rien acheté dans les 90 jours suivant le 9 septembre 2011.
- Le modèle retenu (une **régression logistique**, la plus simple des cinq et la meilleure en validation) classe
  correctement un partant au-dessus d'un fidèle dans **76 % des cas**.
- Concrètement : si l'équipe ne peut relancer que **20 % des clients**, en prenant ceux que le modèle juge les plus
  à risque, **77,5 % d'entre eux allaient vraiment partir**, contre 49,5 % en choisissant au hasard.
- Les signaux qui comptent le plus : un client **récent**, qui achète **à intervalles longs**, et qui est **en
  retard sur son rythme habituel**.

![Churn par segment](figures/20_churn_par_segment.png)

Les segments RFM confirment le modèle : le taux de départ va de **21 %** chez les Champions à **76 %** chez les
Hibernants.

## 5. Recommandations

1. **Protéger les meilleurs clients en priorité.** Les Champions font 71 % du CA des 12 derniers mois et 21 %
   d'entre eux ne rachètent pas dans les 90 jours. Un programme de fidélité (avant-premières, interlocuteur dédié)
   coûte peu au regard de ce qu'ils représentent.
2. **Appeler d'abord les clients au « CA à risque » le plus élevé** (probabilité de départ × CA des 12 derniers
   mois). Le total atteint **1,49 M£**, et **20 % des clients en concentrent la moitié** : une liste courte, triée,
   pour l'équipe commerciale.
3. **Réactiver les segments « À ne pas perdre » et « À risque »** (54 % et 65 % de départ) avec des offres
   construites sur leurs achats passés et les associations de produits, plutôt qu'avec une remise générale.
4. **Créer des lots et des recommandations** à partir des associations : présentoir Regency proposé avec les
   tasses, lot sucrier + pot à lait, kit « fête » assiettes + serviettes. Ces associations s'observent dans
   50 à 70 % des paniers concernés.
5. **Limiter l'effort sur les clients occasionnels inactifs** (34 % des clients, 4 % du CA) à un e-mail
   saisonnier peu coûteux, envoyé avant le pic d'octobre-novembre.

## 6. Limites

- **Un seul commerçant, deux ans de données** : les résultats ne se transposent pas tels quels à un autre site.
- **23 % des lignes n'ont pas d'identifiant client** et sont exclues : une partie de l'activité n'est pas analysée.
- **Le modèle de départ reste modéré** (76 %) : il hiérarchise bien les clients mais se trompe souvent au cas par
  cas. Il sert à **prioriser**, pas à décider seul.
- **Variables absentes** : visites du site, réclamations, promotions reçues, qui aideraient à anticiper un départ.
- Les associations décrivent des achats simultanés, **pas une cause** : leur effet réel doit être mesuré.

## 7. Perspectives

- **Tester les recommandations** par une expérience contrôlée (un groupe relancé, un groupe témoin) pour mesurer
  le gain réel.
- **Recalculer chaque mois** les segments et les scores de départ, et suivre leur évolution.
- **Estimer la valeur future** de chaque client (*customer lifetime value*) pour mieux arbitrer les budgets.
- **Ajouter des données comportementales** (navigation, paniers abandonnés) si elles deviennent disponibles.
