"""Étape 2 : modèles de référence (Random Forest et régression logistique), paramètres du notebook d'origine.

  1. Entraînement sur les transactions étiquetées des pas 1-30 (cellules 9, 20-26 du notebook)
       - Random Forest : 300 arbres, class_weight="balanced_subsample", random_state=42, valeurs brutes
       - Régression logistique : class_weight="balanced", max_iter=1000, valeurs standardisées
  2. Seuil choisi sur la validation (pas 31-34) : celui qui maximise le F1
  3. VÉRIFICATION : les scores du RF sur le test doivent être identiques à
     archive/projet_fraude_origine/scores_test.csv. Sinon le script s'arrête SANS rien exporter.
  4. Métriques sur le test (35-49, 35-42, 43-49) et F1 par pas
  5. Scores de TOUTES les transactions (étiquetées et inconnues), pour les signaux sans labels

Sorties : results/verif_reference.json, results/reference_metriques.csv, results/reference_f1_par_pas.csv,
          results/seuils_reference.json, results/scores_toutes_transactions.parquet
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

from data import COLONNES, RES, ROOT, SEED, T_RUPTURE, charger_prepare

ARCHIVE = ROOT / "archive" / "projet_fraude_origine"


def seuil_optimal(y, proba):
    """Seuil qui maximise le F1 (même calcul que le notebook)."""
    precision, rappel, seuils = precision_recall_curve(y, proba)
    f1 = 2 * precision * rappel / (precision + rappel + 1e-9)
    return float(seuils[f1[:-1].argmax()])


df, X_brut, _, meta = charger_prepare(standardise=False)
etiq = df.label >= 0
m_tr, m_va, m_te = [(etiq & (df.partie == p)).values for p in ("train", "val", "test")]
X_tr, X_va, X_te = X_brut[m_tr], X_brut[m_va], X_brut[m_te]
y_tr, y_va, y_te = [df.label[m].astype(int).values for m in (m_tr, m_va, m_te)]
pas_te = df.pas[m_te].values

# ---------- 1-2. Entraînement et seuils ----------
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                            random_state=SEED, n_jobs=-1).fit(X_tr, y_tr)
seuil_rf = seuil_optimal(y_va, rf.predict_proba(X_va)[:, 1])

scaler = StandardScaler().fit(X_tr)
# le scaler doit être exactement celui de 01_preparation.py (meta.json)
assert np.allclose(scaler.mean_, pd.Series(meta["scaler_moyenne"])[COLONNES].values, rtol=0, atol=1e-12)
lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(scaler.transform(X_tr), y_tr)
seuil_lr = seuil_optimal(y_va, lr.predict_proba(scaler.transform(X_va))[:, 1])

p_rf_te = rf.predict_proba(X_te)[:, 1]
p_lr_te = lr.predict_proba(scaler.transform(X_te))[:, 1]

# ---------- 3. Vérification contre l'archive ----------
arch = pd.read_csv(ARCHIVE / "scores_test.csv")
arch_seuils = json.load(open(ARCHIVE / "seuils.json"))
v2 = pd.DataFrame({"txId": df.txId[m_te].values, "rf_v2": p_rf_te})
comp = arch.merge(v2, on="txId", how="outer", indicator=True)
diff = (comp["random_forest"] - comp["rf_v2"]).abs()
verif = {
    "transactions_archive": int(len(arch)), "transactions_v2": int(len(v2)),
    "transactions_communes": int((comp["_merge"] == "both").sum()),
    "rf_scores_identiques_exactement": int((diff == 0).sum()),
    "rf_ecart_absolu_max": float(diff.max()),
    "rf_seuil_archive": arch_seuils["random_forest"], "rf_seuil_v2": seuil_rf,
}
# régression logistique : comparée à la sortie imprimée de la cellule 23 du notebook (lue, pas recopiée)
nb = json.load(open(ARCHIVE / "Untitled-1.ipynb", encoding="utf-8"))
cell = [c for c in nb["cells"] if c["cell_type"] == "code"
        and 'resultats_modeles["Régression logistique"] = {' in "".join(c["source"])][0]
txt = "".join("".join(o.get("text", "")) for o in cell["outputs"])
ref_lr = {k: float(v) for k, v in re.findall(r"'(\w+)': ([0-9.]+)", txt)}
pred_lr = (p_lr_te >= seuil_lr).astype(int)
v2_lr = {"seuil": round(seuil_lr, 4), "precision": round(precision_score(y_te, pred_lr), 3),
         "rappel": round(recall_score(y_te, pred_lr), 3), "f1": round(f1_score(y_te, pred_lr), 3),
         "auc": round(roc_auc_score(y_te, p_lr_te), 3)}
verif["logreg_notebook"] = ref_lr
verif["logreg_v2"] = v2_lr
verif["logreg_identique"] = ref_lr == v2_lr
# Régression logistique : pas d'arrêt strict. Son résultat dépend du nombre de threads de calcul
# (ordre des additions dans lbfgs ; diagnostic dans src/diag_logreg.py et verif_reference.json).
# On vérifie seulement que l'écart reste de l'ordre de l'arrondi affiché.
verif["logreg_ecart_max"] = max(abs(ref_lr[k] - v2_lr[k]) for k in ref_lr)
verif["logreg_dans_la_tolerance_0.002"] = verif["logreg_ecart_max"] <= 0.002
verif["logreg_explication"] = ("Résultat sensible au nombre de threads (lbfgs) : sur 1 thread, seuil 0,9677, "
                               "F1 0,326, AUC 0,853. Le Random Forest n'est pas concerné.")
# Arrêt strict sur le Random Forest (consigne) : scores identiques au bit près et même seuil.
ok = (verif["transactions_communes"] == len(arch) == len(v2)
      and verif["rf_scores_identiques_exactement"] == len(arch)
      and seuil_rf == arch_seuils["random_forest"])
verif["rf_identique"] = bool(ok)
json.dump(verif, open(RES / "verif_reference.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(verif, indent=2, ensure_ascii=False))
if not ok:
    print("ÉCART AVEC L'ARCHIVE : arrêt sans export. Voir results/verif_reference.json.")
    sys.exit(1)

# ---------- 4. Métriques ----------
lignes = []
for nom, p, s in [("Random Forest", p_rf_te, seuil_rf), ("Régression logistique", p_lr_te, seuil_lr)]:
    for periode, m in [("35-49", pas_te >= 35), ("35-42", pas_te < T_RUPTURE), ("43-49", pas_te >= T_RUPTURE)]:
        pred = (p[m] >= s).astype(int)
        lignes.append({"modele": nom, "periode": periode, "seuil": round(s, 4),
                       "n_illicites": int(y_te[m].sum()),
                       "precision": precision_score(y_te[m], pred, zero_division=0),
                       "rappel": recall_score(y_te[m], pred), "f1": f1_score(y_te[m], pred),
                       "auc": roc_auc_score(y_te[m], p[m]), "ap": average_precision_score(y_te[m], p[m])})
metriques = pd.DataFrame(lignes)
metriques.round(4).to_csv(RES / "reference_metriques.csv", index=False)
print(metriques.round(3).to_string(index=False))

par_pas = []
for t in sorted(set(pas_te)):
    m = pas_te == t
    par_pas.append({"pas": t, "n_illicites": int(y_te[m].sum()),
                    "f1_rf": f1_score(y_te[m], (p_rf_te[m] >= seuil_rf).astype(int), zero_division=0),
                    "f1_logreg": f1_score(y_te[m], (p_lr_te[m] >= seuil_lr).astype(int), zero_division=0)})
pd.DataFrame(par_pas).round(4).to_csv(RES / "reference_f1_par_pas.csv", index=False)
json.dump({"random_forest": seuil_rf, "logreg": seuil_lr}, open(RES / "seuils_reference.json", "w"), indent=2)

# ---------- 5. Scores de toutes les transactions ----------
scores = df[["txId", "pas", "label", "partie"]].copy()
scores["rf"] = rf.predict_proba(X_brut)[:, 1]
scores["logreg"] = lr.predict_proba(scaler.transform(X_brut))[:, 1]
# contrôle : sur le test étiqueté, ce sont bien les mêmes scores que ci-dessus
assert np.array_equal(scores.loc[m_te, "rf"].values, p_rf_te)
scores.to_parquet(RES / "scores_toutes_transactions.parquet", index=False)
print("Scores exportés :", len(scores), "transactions, dont", int((scores.label == -1).sum()), "inconnues")
