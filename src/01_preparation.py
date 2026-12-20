"""Étape 1 : préparation unique des données (remplace preprocess.py ET les cellules 1-9 et 20 du notebook).

Ce que fait ce script, dans l'ordre :
  1. contrôles qualité sur les données brutes
  2. découpage temporel unique : train 1-30, validation 31-34, test 35-49
  3. contrôles anti-fuite sur le graphe (aucune arête entre deux parties ou deux pas)
  4. tableau des tailles et des classes par partie
  5. variables "horloges" (|corrélation avec le temps| > 0,5), repérées sur le TRAIN seulement
  6. standardisation : moyenne et écart-type des transactions ÉTIQUETÉES du train
     (exactement comme la cellule 20 du notebook : StandardScaler sur X_train)
  7. poids de classes calculés sur le train étiqueté

Sorties :
  data/processed/meta.json, data/processed/aretes.npy
  results/preparation_stats.json, results/preparation_tableau.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data import (COLONNES, PROC, RES, SEED, SPLITS, T_RUPTURE, charger_brut,
                  indices_aretes, partie_de)

SEUIL_HORLOGE = 0.5
np.random.seed(SEED)
RES.mkdir(exist_ok=True)
stats = {}

noeuds, aretes = charger_brut()
X = noeuds[COLONNES]

# ---------- 1. Contrôles qualité ----------
q = {
    "n_transactions": len(noeuds),
    "n_aretes_brutes": len(aretes),
    "valeurs_manquantes": int(X.isna().sum().sum()),
    "valeurs_infinies": int(np.isinf(X.values).sum()),
    "txId_en_double": int(noeuds["txId"].duplicated().sum()),
    "lignes_de_variables_identiques": int(X.duplicated().sum()),
    "aretes_vers_txId_absent": int((~aretes.txId1.isin(noeuds.txId) | ~aretes.txId2.isin(noeuds.txId)).sum()),
    "boucles": int((aretes.txId1 == aretes.txId2).sum()),
    "aretes_en_double": int(aretes.duplicated().sum()),
    "classes": noeuds["label"].map({1: "illicite", 0: "licite", -1: "inconnu"}).value_counts().to_dict(),
}
stats["qualite"] = q

# ---------- 2. Découpage temporel ----------
partie = partie_de(noeuds["pas"])
assert (partie != "?").all()
noeuds = noeuds.copy().assign(partie=partie)

# ---------- 3. Arêtes et contrôles anti-fuite ----------
ei = indices_aretes(noeuds, aretes)
ei = ei[:, ei[0] != ei[1]]          # retire les boucles (garde-fou)
ei = np.unique(ei, axis=1)          # retire les doublons (garde-fou)
pas_arr, part_arr = noeuds["pas"].values, noeuds["partie"].values
stats["anti_fuite_graphe"] = {
    "aretes_entre_deux_parties": int((part_arr[ei[0]] != part_arr[ei[1]]).sum()),
    "aretes_entre_deux_pas": int((pas_arr[ei[0]] != pas_arr[ei[1]]).sum()),
    "n_aretes_apres_nettoyage": int(ei.shape[1]),
}

# ---------- 4. Tableau par partie ----------
lignes = []
groupes = [(p, noeuds.partie == p) for p in SPLITS] + [
    ("test_35_42", (noeuds.partie == "test") & (noeuds.pas < T_RUPTURE)),
    ("test_43_49", (noeuds.partie == "test") & (noeuds.pas >= T_RUPTURE))]
for nom, m in groupes:
    idx = np.where(m.values)[0]
    lab = noeuds.loc[m, "label"]
    n_ill, n_lic, n_inc = int((lab == 1).sum()), int((lab == 0).sum()), int((lab == -1).sum())
    lignes.append({"partie": nom, "pas": f"{noeuds.pas[m].min()}-{noeuds.pas[m].max()}",
                   "transactions": int(m.sum()), "aretes": int(np.isin(ei[0], idx).sum()),
                   "licites": n_lic, "illicites": n_ill, "inconnus": n_inc,
                   "etiquetees": n_lic + n_ill,
                   "pct_illicite_parmi_etiquetees": round(100 * n_ill / (n_ill + n_lic), 2),
                   "pct_inconnus": round(100 * n_inc / int(m.sum()), 1)})
tableau = pd.DataFrame(lignes)
tableau.to_csv(RES / "preparation_tableau.csv", index=False)
stats["tableau_parties"] = lignes
print(tableau.to_string(index=False))

# Lignes de variables identiques : traversent-elles deux parties ? (sinon, pas de fuite par doublon)
dup = X.duplicated(keep=False)
gd = noeuds[dup].groupby(COLONNES, sort=False)
stats["doublons"] = {"n_groupes": int(gd.ngroups), "n_lignes": int(dup.sum()),
                     "groupes_sur_plusieurs_parties": int(gd["partie"].nunique().gt(1).sum())}

# ---------- 5. Variables horloges (train seulement, toutes transactions du train) ----------
tr = (noeuds.partie == "train").values
corr = X[tr].corrwith(noeuds.loc[tr, "pas"]).abs().sort_values(ascending=False)
horloges = corr[corr > SEUIL_HORLOGE].index.tolist()
ecart_tr = X[tr].std()
constantes = ecart_tr[ecart_tr < 1e-12].index.tolist()
stats["variables"] = {"n": len(COLONNES), "constantes_sur_train": constantes,
                      "horloges_corr_train": {v: round(float(corr[v]), 3) for v in horloges}}

# ---------- 6. Standardisation (train ÉTIQUETÉ, comme la cellule 20 du notebook) ----------
tr_etiq = tr & (noeuds["label"].values >= 0)
scaler = StandardScaler().fit(X[tr_etiq])
Z = pd.DataFrame(scaler.transform(X), columns=COLONNES)
controle = {}
for p in SPLITS:
    m = (noeuds.partie == p).values
    controle[p] = {"moyenne_des_moyennes": float(Z[m].mean().mean()),
                   "ecart_type_median": float(Z[m].std().median()),
                   "max_abs": float(np.abs(Z[m].values).max()),
                   "part_lignes_avec_abs_z_sup_5": float((np.abs(Z[m].values) > 5).any(axis=1).mean())}
stats["controle_standardisation"] = controle

# ---------- 7. Poids de classes (train étiqueté) ----------
y_tr = noeuds.loc[tr_etiq, "label"].values
stats["scale_pos_weight_train"] = float((y_tr == 0).sum() / (y_tr == 1).sum())

# ---------- Sauvegarde ----------
np.save(PROC / "aretes.npy", ei)
meta = {"seed": SEED, "splits": SPLITS, "t_rupture": T_RUPTURE, "seuil_horloge": SEUIL_HORLOGE,
        "variables": COLONNES, "horloges": horloges,
        "variables_sans_horloges": [v for v in COLONNES if v not in horloges],
        "scaler_ajuste_sur": "transactions etiquetees du train (pas 1-30)",
        "scaler_moyenne": dict(zip(COLONNES, scaler.mean_.tolist())),
        "scaler_ecart_type": dict(zip(COLONNES, scaler.scale_.tolist())),
        "scale_pos_weight_train": stats["scale_pos_weight_train"]}
json.dump(meta, open(PROC / "meta.json", "w", encoding="utf-8"), indent=1)
json.dump(stats, open(RES / "preparation_stats.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in stats.items() if k != "tableau_parties"}, indent=2, ensure_ascii=False))
