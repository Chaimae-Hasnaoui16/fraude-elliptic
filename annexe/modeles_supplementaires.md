# Annexe : les six modèles testés

Tous les chiffres viennent des fichiers générés par `src/annexe_modeles.py`, qui les **lit** dans les sorties du notebook d'origine (archivé dans `archive/projet_fraude_origine/`) :

- `tableau_court.md` : le tableau comparatif du corps du rapport ;
- `tableau_six_modeles.csv` : toutes les colonnes (précision, rappel, AP, F1 et AUC par période) ;
- `diagnostics_modeles.json` : les défauts du MLP cités plus bas.

Aucun de ces modèles n'a été réentraîné pour cette annexe. Le Random Forest et la régression logistique sont réentraînés ailleurs dans la v2 (`src/02_reference.py`), avec contrôle de conformité : `results/verif_reference.json`.

## Protocole commun

- Apprentissage sur les transactions étiquetées des pas 1–30, validation sur 31–34, test sur 35–49.
- Seuil de décision : celui qui maximise le F1 sur la **validation**. Le test ne sert qu'à l'évaluation.
- Les transactions inconnues sont exclues de l'apprentissage et des métriques. Le GCN est la seule exception : il les garde comme voisins dans le graphe.
- 3 graines (42, 1, 2) sauf pour la régression logistique (1 graine). Les AUC et AP par période sont calculées sur la graine 42.

## Les modèles

| Modèle | Paramètres (notebook, cellule) | Rôle dans le projet recentré | Limites connues |
|---|---|---|---|
| Régression logistique | `class_weight="balanced"`, `max_iter=1000`, variables standardisées (cellules 21–23) | **Référence dans le corps du rapport** : modèle simple, qui garde une meilleure AUC que le RF après le pas 43 | Seuil choisi très haut (vers 0,96), donc sensible à de petits écarts numériques : le résultat dépend du nombre de threads (`results/verif_reference.json`) |
| Random Forest | 300 arbres, `class_weight="balanced_subsample"`, valeurs brutes (cellules 24–26, 33) | **Modèle surveillé** dans toute l'étude de la dérive | S'effondre après le pas 43 |
| XGBoost | 300 arbres, `learning_rate=0.1`, `max_depth=6`, `subsample` et `colsample_bytree` à 0,8, `scale_pos_weight` = licites / illicites (cellule 36) | Montre qu'un second modèle à base d'arbres atteint le même niveau | Scores non sauvegardés : pas d'AUC par période |
| MLP | 165 → 64 → 32 → 1, Adam (lr = 0,005), 400 époques sur tout le jeu, perte pondérée, meilleure époque choisie sur l'AUC de validation (cellule 39) | Non retenu | Entrées non écrêtées (des valeurs du test dépassent 1 000 écarts-types), donc scores saturés : voir `diagnostics_modeles.json` (part des scores inférieurs à 10⁻⁶, fraudes parmi les 50 plus suspectes) |
| GCN | 2 couches, normalisation D^-1/2 (A+I) D^-1/2, graphe non orienté, dropout 0,3, Adam (lr = 0,01), 200 époques (cellules 44–46) | Non retenu ; l'effondrement des GNN à t=43 est déjà documenté (Weber et al., 2019) | Entrées non écrêtées ; environ 3 minutes par graine sur CPU |
| Isolation Forest | 300 arbres, sans étiquettes ; score de **normalité**, sens choisi sur la validation (cellules 42–43) | Non retenu comme détecteur. Son constat est gardé : les fraudes ont *moins* de valeurs extrêmes que les licites | Détecte « l'inhabituel », or ici les fraudes sont plus « habituelles » que les licites |

## Ce qu'il faut retenir pour la soutenance

1. Le Random Forest est le meilleur modèle, et sa stabilité d'une graine à l'autre est bonne (petit écart-type du F1).
2. **Tous les modèles évalués par période perdent nettement en AUC entre 35–42 et 43–49**, quelle que soit leur famille (linéaire, arbres, réseau, graphe, non supervisé). L'effondrement ne vient donc pas d'un mauvais choix de modèle : il vient des données. C'est ce qui justifie le recentrage sur la dérive.
3. Les écarts entre MLP ou GCN et Random Forest sont en partie dus au prétraitement (pas d'écrêtage). Ils ne prouvent pas que les réseaux sont moins bons par nature.
