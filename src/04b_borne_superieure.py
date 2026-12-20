"""Étape 4b (jour 3) : contrôle « tricheur », présenté comme tel.

Question : l'échec des signaux vient-il de la règle d'alarme (moyenne ± 3 écarts-types sur les pas 1-34)
ou du signal lui-même ?
On s'autorise ici ce qui est interdit pour une vraie alarme : regarder le test pour choisir le meilleur seuil.
  - AUC du signal pour séparer les 7 pas dégradés (43-49) des 8 pas normaux (35-42) : 1 = séparation parfaite,
    0,5 = aucune information. Pour les signaux « haut », le sens est fixé (plus haut = plus de dérive).
    Pour les signaux bilatéraux (taux d'alertes, score moyen), on donne le sens le plus favorable : c'est une borne
    supérieure optimiste.
  - Valeur au pas 43 comparée aux pas 1-42 : combien de pas antérieurs avaient une valeur au moins aussi extrême ?
Ce n'est PAS un détecteur utilisable : c'est une borne supérieure de ce que chaque signal pourrait faire.
Sortie : results/jour3_borne_superieure.csv
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import RES, T_RUPTURE

sig = pd.read_csv(RES / "jour3_signaux_par_pas.csv", index_col="pas")
ev = pd.read_csv(RES / "jour3_evaluation.csv").set_index("signal")
test = sig.loc[35:49]
degrade = (test["f1_rf"] < 0.5).astype(int)
lignes = []
for col, r in ev.iterrows():
    x = test[col]
    auc_haut = roc_auc_score(degrade, x)
    if r.sens == "haut":
        auc, sens = auc_haut, "plus haut"
        aussi_extremes = int((sig.loc[1:42, col] >= sig.loc[T_RUPTURE, col]).sum())
    else:
        auc, sens = (auc_haut, "plus haut") if auc_haut >= 0.5 else (1 - auc_haut, "plus bas")
        anter = sig.loc[1:42, col]
        aussi_extremes = int((anter >= sig.loc[T_RUPTURE, col]).sum() if sens == "plus haut"
                             else (anter <= sig.loc[T_RUPTURE, col]).sum())
    lignes.append({"signal": col, "libelle": r.libelle, "sens_le_plus_favorable": sens,
                   "auc_degrades_vs_normaux_test": round(auc, 3),
                   "valeur_pas_43": round(float(sig.loc[T_RUPTURE, col]), 4),
                   "n_pas_1_42_au_moins_aussi_extremes": aussi_extremes})
tab = pd.DataFrame(lignes)
tab.to_csv(RES / "jour3_borne_superieure.csv", index=False)
print(tab.drop(columns="libelle").to_string(index=False))
