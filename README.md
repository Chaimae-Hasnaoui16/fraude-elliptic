# Détection de fraude sur Elliptic Bitcoin : dérive temporelle et remèdes

Un modèle de fraude entraîné sur le passé reste-t-il fiable dans le futur ? Ce projet étudie la chute des modèles
après le pas de temps 43 du dataset Elliptic, phénomène déjà documenté (Weber et al., 2019), et pose deux questions :

1. Peut-on voir venir cette panne **sans étiquettes** ?
2. Comment la réparer quand les étiquettes arrivent **avec du retard** ?

## Résultats principaux

| Random Forest | Pas 35-42 | Pas 43-49 |
|---|---|---|
| F1 | 0,888 | 0,024 |
| AUC | 0,967 | 0,646 |

- **Détection :** aucun des 7 signaux sans étiquettes testés ne prévient la panne de façon fiable.
- **Cause :** à la rupture, ce sont les fraudes qui changent (KS médian 0,377), pas l'ensemble des transactions (0,033).
- **Remède :** réentraîner et recalculer le seuil remonte le F1 après le pas 43 à 0,609 (IC 95 % [0,118 ; 0,822]) sans
  retard des étiquettes, mais à 0,190 seulement avec 2 pas de retard.

Présentation du projet : [presentation_v3.pptx](presentation/presentation_v3.pptx). Limites détaillées : [docs/limites.md](docs/limites.md).

## Installation

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Les données ne sont pas dans ce dépôt (fichier de plus de 100 Mo). Télécharger
[Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) et placer dans `data/raw/` les trois
fichiers, en `.csv` ou en `.csv.zip` : `elliptic_txs_features`, `elliptic_txs_classes`, `elliptic_txs_edgelist`.

## Relancer les calculs

```
cd src
..\.venv\Scripts\python 01_preparation.py
..\.venv\Scripts\python 02_reference.py
..\.venv\Scripts\python 03_diagnostic_derive.py
..\.venv\Scripts\python 04_signaux_sans_labels.py     # environ 13 min
..\.venv\Scripts\python 04b_borne_superieure.py
..\.venv\Scripts\python 05_remedes.py                 # environ 10 min
```

Les résultats sont déjà dans `results/` et les figures dans `figures/`.

## Protocole

Apprentissage : pas 1-30. Validation : pas 31-34 (choix du seuil). Test : pas 35-49. Les transactions inconnues sont
exclues de l'apprentissage supervisé et des métriques. Graine : 42.

## Structure

| Dossier | Contenu |
|---|---|
| `src/` | calculs, dans l'ordre des numéros |
| `results/`, `figures/` | résultats et figures produits |
| `annexe/` | comparaison des six modèles |
| `presentation/` | diapositives et code de leurs figures |
| `archive/` | notebook initial et ses sorties, lus par `src/` pour vérifier que les résultats sont reproduits |
