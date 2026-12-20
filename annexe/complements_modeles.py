"""Complète les cases vides de annexe/tableau_six_modeles.csv par de vraies exécutions.

- XGBoost : réglages du notebook (cellule 36), graines 42, 1, 2 ; F1 et AUC par période (graine 42).
- Régression logistique : 3 graines (le solveur lbfgs est déterministe : écart-type attendu nul).
- Isolation Forest : score de normalité, seuil choisi sur la validation (maximum du F1), graines 42, 1, 2.
Même protocole que src/02_reference.py : train 1-30, validation 31-34, test 35-49, étiquetées seulement.
Sortie : annexe/complements_modeles.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import T_RUPTURE, charger_prepare  # noqa: E402

GRAINES = [42, 1, 2]


def seuil_optimal(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(t[f1[:-1].argmax()])


df, X, _, _ = charger_prepare(standardise=False)
etiq = df.label >= 0
m_tr, m_va, m_te = [(etiq & (df.partie == p)).values for p in ("train", "val", "test")]
X_tr, X_va, X_te = X[m_tr], X[m_va], X[m_te]
y_tr, y_va, y_te = [df.label[m].astype(int).values for m in (m_tr, m_va, m_te)]
avant = df.pas[m_te].values < T_RUPTURE
sc = StandardScaler().fit(X_tr)

modeles = {
    "XGBoost": lambda g: XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8,
                                       colsample_bytree=0.8, scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(),
                                       random_state=g, n_jobs=-1).fit(X_tr, y_tr),
    "Régression logistique": lambda g: LogisticRegression(class_weight="balanced", max_iter=1000,
                                                          random_state=g).fit(sc.transform(X_tr), y_tr),
    "Isolation Forest (normalité)": lambda g: IsolationForest(n_estimators=300, random_state=g,
                                                              n_jobs=-1).fit(X_tr),
}


def scores(nom, m, Xp):
    if nom == "Isolation Forest (normalité)":
        return m.score_samples(Xp)          # plus grand = plus normal (sens retenu sur la validation)
    if nom == "Régression logistique":
        Xp = sc.transform(Xp)
    return m.predict_proba(Xp)[:, 1]


lignes = []
for nom, fab in modeles.items():
    for g in GRAINES:
        m = fab(g)
        sv, st = scores(nom, m, X_va), scores(nom, m, X_te)
        pred = (st >= seuil_optimal(y_va, sv)).astype(int)
        l = {"modele": nom, "graine": g, "f1": f1_score(y_te, pred), "precision": precision_score(y_te, pred),
             "rappel": recall_score(y_te, pred), "auc": roc_auc_score(y_te, st),
             "ap": average_precision_score(y_te, st)}
        for per, msk in (("35_42", avant), ("43_49", ~avant)):
            l[f"f1_{per}"] = f1_score(y_te[msk], pred[msk])
            l[f"auc_{per}"] = roc_auc_score(y_te[msk], st[msk])
        lignes.append(l)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in l.items()}, flush=True)

res = pd.DataFrame(lignes)
res.round(4).to_csv(Path(__file__).with_name("complements_modeles.csv"), index=False)
print(res.groupby("modele")[["f1", "precision", "rappel", "auc"]].agg(["mean", "std"]).round(3))
