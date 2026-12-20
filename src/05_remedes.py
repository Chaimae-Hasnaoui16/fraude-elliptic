"""Étape 5 (jour 4) : remèdes simples à la dérive.

Simulation « en production » sur le test : à chaque pas t (35 à 49), on ne connaît que les étiquettes des pas
<= t - 1 - retard (retard = 0, 2 ou 4 pas). Le pas t est prédit, puis on passe au suivant.
Random Forest : 100 arbres, class_weight="balanced_subsample", random_state=42 (comme les cellules 53-54 du notebook).

Politiques comparées :
  figé                     RF de référence (300 arbres, pas 1-30, seuil 0,31) : jamais réentraîné
  fixe                     réentraîné à chaque pas sur toutes les étiquettes connues, seuil fixe 0,31   (cellule 53)
  recal_origine            seuil choisi sur les 3 derniers pas connus ; le modèle qui PRÉDIT est entraîné SANS
                           ces 3 pas (cellule 54 : effet du seuil et perte de données récentes mélangés)
  recal_corrige            seuil choisi de la même façon, puis le modèle est RÉENTRAÎNÉ sur toutes les étiquettes
                           connues avant de prédire (seul le seuil change par rapport à « fixe »)
  fenetre_10               comme « fixe », mais seulement sur les 10 derniers pas connus (ajout, taille fixée a priori)
  declenche_S1             le modèle n'est réentraîné qu'aux pas où le signal « valeurs extrêmes » (jour 3, K = 3)
                           sonne ; sinon on garde le dernier modèle (avant la première alarme : le modèle figé)

1. Vérification : « fixe » et « recal_origine » doivent redonner les CSV archivés (arrondis à 3 décimales).
   Sinon arrêt sans export.
2. Métriques par période (35-42, 43-49) et par pas.
3. Bootstrap par blocs de pas : IC 95 % du F1, et des écarts entre politiques (tirages appariés).

Sorties : results/jour4_*.csv|json, figures/jour4_*.png
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from data import COLONNES, FIG, RES, ROOT, SEED, T_RUPTURE, charger_prepare
from style import SERIES, setup

setup()
ARCH = ROOT / "archive" / "projet_fraude_origine"
RETARDS = [0, 2, 4]
TEST = list(range(35, 50))
SEUIL_FIXE = 0.31
FENETRE = 10
B = 2000

df, X, _, _ = charger_prepare(standardise=False)
etiq = (df.label >= 0).values
# même construction que le notebook : pd.concat([train, valid, test]) des transactions étiquetées
ordre = np.r_[np.where(etiq & (df.partie == "train").values)[0], np.where(etiq & (df.partie == "val").values)[0],
              np.where(etiq & (df.partie == "test").values)[0]]
E = df.iloc[ordre].reset_index(drop=True)
XE = X.iloc[ordre].reset_index(drop=True)
pas_e, y_e = E.pas.values, E.label.values.astype(int)
sc_ref = pd.read_parquet(RES / "scores_toutes_transactions.parquet")
sig = pd.read_csv(RES / "jour3_signaux_par_pas.csv", index_col="pas")
ev3 = pd.read_csv(RES / "jour3_evaluation.csv").set_index("signal")
alarme_S1 = {t: str(t) in str(ev3.loc["S1_extremes_reference", "pas_en_alarme"]).split() for t in TEST}


def rf():
    return RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)


def seuil_optimal(y, p):
    precision, rappel, seuils = precision_recall_curve(y, p)
    f1 = 2 * precision * rappel / (precision + rappel + 1e-9)
    return seuils[f1[:-1].argmax()]


# ---------- Simulation ----------
lignes = []          # une ligne par (politique, retard, transaction du test)
modeles_fixe = {}    # (retard, t) -> modèle « fixe », réutilisé par la politique déclenchée
for retard in RETARDS:
    for t in TEST:
        derniere = t - 1 - retard
        a_predire = pas_e == t
        Xt, yt = XE[a_predire], y_e[a_predire]

        connues = pas_e <= derniere
        m_fixe = rf().fit(XE[connues], y_e[connues])
        modeles_fixe[(retard, t)] = m_fixe
        p_fixe = m_fixe.predict_proba(Xt)[:, 1]

        apprendre = pas_e <= derniere - 3
        regler = (pas_e > derniere - 3) & (pas_e <= derniere)
        m_court = rf().fit(XE[apprendre], y_e[apprendre])
        s_recal = seuil_optimal(y_e[regler], m_court.predict_proba(XE[regler])[:, 1])
        p_court = m_court.predict_proba(Xt)[:, 1]

        fen = (pas_e <= derniere) & (pas_e > derniere - FENETRE)
        p_fen = rf().fit(XE[fen], y_e[fen]).predict_proba(Xt)[:, 1]

        for pol, p, s in [("fixe", p_fixe, SEUIL_FIXE), ("recal_origine", p_court, s_recal),
                          ("recal_corrige", p_fixe, s_recal), ("fenetre_10", p_fen, SEUIL_FIXE)]:
            lignes.append(pd.DataFrame({"politique": pol, "retard": retard, "pas": t, "y": yt, "score": p,
                                        "pred": (p >= s).astype(int), "seuil": s}))
        print(f"retard {retard} pas {t} : seuil recalibré {s_recal:.3f}", flush=True)

    # politique déclenchée par le signal S1 : réentraîner seulement aux pas en alarme
    dernier_modele = None
    for t in TEST:
        a_predire = pas_e == t
        if alarme_S1[t]:
            dernier_modele = modeles_fixe[(retard, t)]
        if dernier_modele is None:      # pas encore d'alarme : modèle figé
            txid = E.txId[a_predire].values
            p = sc_ref.set_index("txId").loc[txid, "rf"].values
        else:
            p = dernier_modele.predict_proba(XE[a_predire])[:, 1]
        lignes.append(pd.DataFrame({"politique": "declenche_S1", "retard": retard, "pas": t, "y": y_e[a_predire],
                                    "score": p, "pred": (p >= SEUIL_FIXE).astype(int), "seuil": SEUIL_FIXE}))

# modèle figé (indépendant du retard)
te = sc_ref[(sc_ref.partie == "test") & (sc_ref.label >= 0)]
for retard in RETARDS:
    lignes.append(pd.DataFrame({"politique": "fige", "retard": retard, "pas": te.pas.values, "y": te.label.values,
                                "score": te.rf.values, "pred": (te.rf.values >= SEUIL_FIXE).astype(int),
                                "seuil": SEUIL_FIXE}))
P = pd.concat(lignes, ignore_index=True)
P.to_parquet(RES / "jour4_predictions.parquet", index=False)


def periode(p):
    return np.where(p < T_RUPTURE, "35-42", "43-49")


# ---------- 1. Vérification contre l'archive ----------
nom_arch = {"fixe": "{} pas de retard", "fige": "modèle figé"}
arch_fixe = pd.read_csv(ARCH / "resultats_reentrainement_seuil_fixe.csv")
arch_recal = pd.read_csv(ARCH / "resultats_reentrainement_seuil_recalibre.csv")
verif = []
for pol, arch, avec_auc in [("fixe", arch_fixe, True), ("recal_origine", arch_recal, False)]:
    for retard in RETARDS:
        for per in ["35-42", "43-49"]:
            g = P[(P.politique == pol) & (P.retard == retard) & (periode(P.pas) == per)]
            ref = arch[(arch.politique == f"{retard} pas de retard") & (arch.periode == f"pas {per.replace('-', ' à ')}")]
            assert len(ref) == 1, (pol, retard, per)
            ligne = {"politique": pol, "retard": retard, "periode": per,
                     "f1_archive": float(ref.f1.iloc[0]), "f1_v2": round(f1_score(g.y, g.pred), 3)}
            if avec_auc:
                ligne.update({"auc_archive": float(ref.auc.iloc[0]), "auc_v2": round(roc_auc_score(g.y, g.score), 3)})
            ligne["identique"] = all(ligne[f"{m}_archive"] == ligne[f"{m}_v2"] for m in (["f1", "auc"] if avec_auc else ["f1"]))
            verif.append(ligne)
verif = pd.DataFrame(verif)
verif.to_csv(RES / "jour4_verif_archive.csv", index=False)
print(verif.to_string(index=False))
if not verif.identique.all():
    print("ÉCART AVEC L'ARCHIVE : arrêt sans exporter les résultats. Voir results/jour4_verif_archive.csv.")
    sys.exit(1)

# ---------- 2. Métriques ----------
POLITIQUES = ["fige", "fixe", "recal_origine", "recal_corrige", "fenetre_10", "declenche_S1"]
met = []
for (pol, retard), g in P.groupby(["politique", "retard"]):
    for per in ["35-42", "43-49"]:
        h = g[periode(g.pas) == per]
        met.append({"politique": pol, "retard": retard, "periode": per, "f1": f1_score(h.y, h.pred),
                    "auc": roc_auc_score(h.y, h.score), "ap": average_precision_score(h.y, h.score),
                    "seuil_moyen": h.groupby("pas").seuil.first().mean()})
met = pd.DataFrame(met)
met.round(4).to_csv(RES / "jour4_metriques.csv", index=False)
f1_pas = P.groupby(["politique", "retard", "pas"]).apply(lambda h: f1_score(h.y, h.pred, zero_division=0),
                                                         include_groups=False).rename("f1").reset_index()
f1_pas.round(4).to_csv(RES / "jour4_f1_par_pas.csv", index=False)
print(met.pivot_table(index=["politique", "retard"], columns="periode", values=["f1", "auc"]).round(3).to_string())

# ---------- 3. Bootstrap par blocs de pas ----------
rng = np.random.default_rng(SEED)
tirages = {per: [rng.choice(pas_list, len(pas_list), replace=True) for _ in range(B)]
           for per, pas_list in [("35-42", np.arange(35, 43)), ("43-49", np.arange(43, 50))]}
index = {}
for (pol, retard), g in P.groupby(["politique", "retard"]):
    index[(pol, retard)] = {t: (g.y.values[g.pas.values == t], g.pred.values[g.pas.values == t]) for t in TEST}


def f1_tirage(pol, retard, pas_tires):
    y = np.concatenate([index[(pol, retard)][t][0] for t in pas_tires])
    p = np.concatenate([index[(pol, retard)][t][1] for t in pas_tires])
    return f1_score(y, p, zero_division=0)


boot = {}
for pol in POLITIQUES:
    for retard in RETARDS:
        for per in tirages:
            boot[(pol, retard, per)] = np.array([f1_tirage(pol, retard, tt) for tt in tirages[per]])
ic = [{"politique": pol, "retard": r, "periode": per,
       "f1": float(met[(met.politique == pol) & (met.retard == r) & (met.periode == per)].f1.iloc[0]),
       "ic95_bas": np.percentile(v, 2.5), "ic95_haut": np.percentile(v, 97.5)} for (pol, r, per), v in boot.items()]
ic = pd.DataFrame(ic)
ic.round(4).to_csv(RES / "jour4_ic_f1.csv", index=False)

# écarts appariés (mêmes pas tirés) : questions précises
comparaisons = [(("fixe", 0), ("recal_origine", 0)), (("fixe", 0), ("recal_corrige", 0)),
                (("recal_corrige", 0), ("recal_origine", 0)), (("fixe", 0), ("fige", 0)),
                (("fixe", 0), ("fixe", 2)), (("fixe", 2), ("fixe", 4)), (("fenetre_10", 0), ("fixe", 0)),
                (("declenche_S1", 0), ("fixe", 0))]
ecarts = []
for (a, b) in comparaisons:
    for per in tirages:
        d = boot[(*a, per)] - boot[(*b, per)]
        ecarts.append({"A": f"{a[0]} (retard {a[1]})", "B": f"{b[0]} (retard {b[1]})", "periode": per,
                       "ecart_f1_A_moins_B": float(met[(met.politique == a[0]) & (met.retard == a[1]) & (met.periode == per)].f1.iloc[0]
                                                   - met[(met.politique == b[0]) & (met.retard == b[1]) & (met.periode == per)].f1.iloc[0]),
                       "ic95_bas": np.percentile(d, 2.5), "ic95_haut": np.percentile(d, 97.5),
                       "ic_contient_zero": bool(np.percentile(d, 2.5) <= 0 <= np.percentile(d, 97.5))})
ecarts = pd.DataFrame(ecarts)
ecarts.round(4).to_csv(RES / "jour4_ecarts_politiques.csv", index=False)
print(ecarts.round(3).to_string(index=False))

seuils_recal = P[P.politique == "recal_corrige"].groupby(["retard", "pas"]).seuil.first().unstack(0)
seuils_recal.round(4).to_csv(RES / "jour4_seuils_recalibres.csv")
json.dump({"alarmes_S1_utilisees": [t for t in TEST if alarme_S1[t]], "fenetre": FENETRE, "B": B,
           "seuil_fixe": SEUIL_FIXE}, open(RES / "jour4_resume.json", "w", encoding="utf-8"), indent=2)

# ---------- 4. Figures ----------
NOMS = {"fige": "modèle figé", "fixe": "réentraîné, seuil fixe", "recal_origine": "seuil recalibré (notebook)",
        "recal_corrige": "seuil recalibré (corrigé)", "fenetre_10": "fenêtre des 10 derniers pas",
        "declenche_S1": "réentraîné seulement sur alarme S1"}

# (a) F1 par pas : effet du retard des étiquettes
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, (pol, r) in enumerate([("fige", 0), ("fixe", 0), ("fixe", 2), ("fixe", 4)]):
    g = f1_pas[(f1_pas.politique == pol) & (f1_pas.retard == r)]
    ax.plot(g.pas, g.f1, marker="o", ms=3, color=SERIES[i],
            label=NOMS[pol] if pol == "fige" else f"{NOMS[pol]}, retard {r}")
ax.axvline(T_RUPTURE - 0.5, color="#666666", ls="--", lw=1)
ax.text(T_RUPTURE - 0.3, 1.0, "pas 43", color="#666666", fontsize=8)
ax.set_xlabel("pas de temps")
ax.set_ylabel("F1 du RF")
ax.set_ylim(-0.05, 1.08)
ax.set_title("Réentraîner avec les étiquettes connues : effet du retard des étiquettes")
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "jour4_01_retard_etiquettes.png")
plt.close(fig)

# (b) F1 par pas : les autres remèdes, retard 0
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, pol in enumerate(["fixe", "recal_origine", "recal_corrige", "fenetre_10", "declenche_S1"]):
    g = f1_pas[(f1_pas.politique == pol) & (f1_pas.retard == 0)]
    ax.plot(g.pas, g.f1, marker="o", ms=3, color=SERIES[i], label=NOMS[pol])
ax.axvline(T_RUPTURE - 0.5, color="#666666", ls="--", lw=1)
ax.text(T_RUPTURE - 0.3, 1.0, "pas 43", color="#666666", fontsize=8)
ax.set_xlabel("pas de temps")
ax.set_ylabel("F1 du RF")
ax.set_ylim(-0.05, 1.08)
ax.set_title("Remèdes comparés (étiquettes sans retard)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "jour4_02_remedes.png")
plt.close(fig)

# (c) IC du F1 après le pas 43
g = ic[ic.periode == "43-49"].copy()
g["nom"] = [f"{NOMS[p]}, retard {r}" if p != "fige" else NOMS[p] for p, r in zip(g.politique, g.retard)]
g = g[~((g.politique == "fige") & (g.retard > 0))].sort_values("f1")
fig, ax = plt.subplots(figsize=(9, 6))
ax.hlines(range(len(g)), g.ic95_bas, g.ic95_haut, color=SERIES[0], lw=3)
ax.scatter(g.f1, range(len(g)), color="black", zorder=5, s=15)
ax.set_yticks(range(len(g)), g.nom, fontsize=8)
ax.set_xlabel("F1 sur les pas 43-49 (point) et IC 95 % (bootstrap par blocs de pas)")
ax.set_title("Après la rupture : quel remède, avec quelle incertitude ?")
fig.tight_layout()
fig.savefig(FIG / "jour4_03_ic_apres_43.png")
plt.close(fig)
print("Figures écrites.")
