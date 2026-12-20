"""Étape 4 (jour 3) : signaux de dérive SANS étiquettes, et leur évaluation honnête.

Question : peut-on voir venir la chute de performance du Random Forest avant de recevoir les étiquettes ?

Règles fixées AVANT de regarder le test :
  - population : toutes les transactions de chaque pas (étiquetées et inconnues).
    Pour les pas 1-30, les transactions étiquetées ont servi à entraîner le RF : leurs scores sont remplacés par
    des scores hors échantillon (RF mêmes paramètres, validation croisée groupée par pas). Variantes calculées :
    inconnues seules, étiquetées seules (= version de la cellule 52 du notebook).
  - seuil d'alarme : moyenne ± K écarts-types des pas 1-34 (train + validation), K = 3 (sensibilité : K = 2).
    Unilatéral (vers le haut) pour les mesures de distance, bilatéral pour le taux d'alertes et le score moyen.
  - pas « dégradé » : F1 du RF < 0,5 (robustesse vérifiée plus bas).
  - le test (35-49) ne sert qu'à l'évaluation.

Signaux par pas (1 à 49) :
  S1 part de valeurs extrêmes |z| > 5 (deux scalers, repris du jour 2)
  S2 taux d'alertes du RF au seuil de validation (0,31)       S3 score moyen du RF
  S4 PSI des scores du RF par rapport au train                 S5 KS des scores du RF par rapport au train
  S6 AUC adversariale : le pas t se distingue-t-il du train ? (sans horloges ; variante avec)
  S7 rupture d'un pas à l'autre : médiane sur les variables du KS entre le pas t et le pas t-1
Diagnostic de la rupture (pas un signal d'alarme : il suppose de connaître la date) :
  KS 35-42 contre 43-49, comparé à deux périodes témoins de même durée.
Intervalles de confiance bootstrap du F1 avant et après 43 (par transaction et par blocs de pas).

Sorties : results/jour3_*.csv|json, figures/jour3_*.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict

from data import COLONNES, FIG, RES, SEED, T_RUPTURE, charger_prepare
from style import C_ILL, C_LIC, SERIES, setup

setup()
K, K_SENS = 3, 2
F1_DEGRADE = 0.5
PAS = range(1, 50)
TEST = list(range(35, 50))
N_REF_ADV, N_PAS_ADV = 10000, 5000
B = 2000

df, X, _, meta = charger_prepare(standardise=False)
sc = pd.read_parquet(RES / "scores_toutes_transactions.parquet")
assert (sc.txId.values == df.txId.values).all()
SEUIL_RF = json.load(open(RES / "seuils_reference.json"))["random_forest"]
pas, lab = df.pas.values, df.label.values
f1_rf = pd.read_csv(RES / "reference_f1_par_pas.csv", index_col="pas")["f1_rf"]
resume = {"regles": {"K": K, "periode_seuils": "pas 1-34", "pas_degrade": f"F1 RF < {F1_DEGRADE}",
                     "seuil_rf": SEUIL_RF}}

# ---------- 0. Scores hors échantillon pour les étiquetées du train ----------
rf_sig = sc.rf.values.copy()
idx = np.where((pas <= 30) & (lab >= 0))[0]
oof = np.zeros(len(idx))
for a, b in GroupKFold(n_splits=5).split(idx, groups=pas[idx]):
    m = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1).fit(X.iloc[idx[a]], lab[idx[a]])
    oof[b] = m.predict_proba(X.iloc[idx[b]])[:, 1]
resume["scores_hors_echantillon"] = {
    "n_transactions": int(len(idx)),
    "taux_alertes_scores_appris": round(float((sc.rf.values[idx] >= SEUIL_RF).mean()), 4),
    "taux_alertes_hors_echantillon": round(float((oof >= SEUIL_RF).mean()), 4)}
rf_sig[idx] = oof

# ---------- 1. Signaux par pas ----------
sig = pd.DataFrame(index=pd.Index(PAS, name="pas"))
ext = pd.read_csv(RES / "diagnostic_valeurs_extremes_deux_scalers.csv", index_col="pas")
sig["S1_extremes_reference"] = ext["reference_scaler_etiquetees"]
sig["S1_extremes_variante"] = ext["variante_scaler_toutes_transactions"]
alerte = rf_sig >= SEUIL_RF
sig["S2_taux_alertes"] = pd.Series(alerte).groupby(pas).mean()
sig["S2_variante_inconnues"] = pd.Series(alerte[lab == -1]).groupby(pas[lab == -1]).mean()
sig["S2_variante_etiquetees_notebook"] = pd.Series(alerte[lab >= 0]).groupby(pas[lab >= 0]).mean()
sig["S3_score_moyen"] = pd.Series(rf_sig).groupby(pas).mean()

# S4 / S5 : distribution des scores par rapport au train (pour t <= 30 : train sans le pas t)
ref_tout = rf_sig[pas <= 30]
bords = np.unique(np.r_[0.0, np.quantile(ref_tout, np.linspace(0.1, 0.9, 9)), 1.0])
bords[0], bords[-1] = -1e-12, 1 + 1e-12


def psi(ref, cur):
    r = np.clip(np.histogram(ref, bords)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, bords)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


for t in PAS:
    ref = rf_sig[(pas <= 30) & (pas != t)]
    cur = rf_sig[pas == t]
    sig.loc[t, "S4_psi_scores"] = psi(ref, cur)
    sig.loc[t, "S5_ks_scores"] = ks_2samp(ref, cur).statistic
resume["S4_nombre_de_classes_psi"] = int(len(bords) - 1)

# S6 : AUC adversariale par pas (plis groupés par ligne identique)
hachage = pd.util.hash_pandas_object(X[COLONNES], index=False).values


def auc_adv(t, colonnes):
    rng = np.random.default_rng(SEED + t)
    ref = rng.choice(np.where((pas <= 30) & (pas != t))[0], N_REF_ADV, replace=False)
    cur = np.where(pas == t)[0]
    if len(cur) > N_PAS_ADV:
        cur = rng.choice(cur, N_PAS_ADV, replace=False)
    I = np.r_[ref, cur]
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    plis = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(I, y, groups=hachage[I]))
    p = cross_val_predict(RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                                 random_state=SEED),
                          X.iloc[I][colonnes].values, y, cv=plis, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


for t in PAS:
    sig.loc[t, "S6_auc_adversariale"] = auc_adv(t, meta["variables_sans_horloges"])
    sig.loc[t, "S6_variante_avec_horloges"] = auc_adv(t, COLONNES)
    print("S6 pas", t, round(sig.loc[t, "S6_auc_adversariale"], 3), flush=True)

# S7 : rupture d'un pas à l'autre
for t in PAS[1:]:
    a, b = X[pas == t - 1], X[pas == t]
    sig.loc[t, "S7_rupture_pas_a_pas"] = float(np.median([ks_2samp(a[c], b[c]).statistic for c in COLONNES]))

sig["f1_rf"] = f1_rf
sig.to_csv(RES / "jour3_signaux_par_pas.csv")

# ---------- 2. Évaluation ----------
degrade = (f1_rf.loc[TEST] < F1_DEGRADE)
resume["pas_degrades"] = [int(t) for t in degrade[degrade].index]
resume["robustesse_definition_degrade"] = {
    "f1_min_35_42": round(float(f1_rf.loc[35:42].min()), 3), "f1_max_43_49": round(float(f1_rf.loc[43:49].max()), 3),
    "commentaire": "tout seuil de F1 entre ces deux valeurs donne exactement les mêmes pas dégradés"}

SIGNAUX = {  # nom de colonne : (libellé, sens)
    "S1_extremes_reference": ("Valeurs extrêmes (scaler de référence)", "haut"),
    "S1_extremes_variante": ("Valeurs extrêmes (scaler sur toutes les transactions)", "haut"),
    "S2_taux_alertes": ("Taux d'alertes du RF", "deux"),
    "S2_variante_inconnues": ("Taux d'alertes, inconnues seules", "deux"),
    "S2_variante_etiquetees_notebook": ("Taux d'alertes, étiquetées seules (notebook ; utilise les labels)", "deux"),
    "S3_score_moyen": ("Score moyen du RF", "deux"),
    "S4_psi_scores": ("PSI des scores", "haut"),
    "S5_ks_scores": ("KS des scores", "haut"),
    "S6_auc_adversariale": ("AUC adversariale (sans horloges)", "haut"),
    "S6_variante_avec_horloges": ("AUC adversariale (avec horloges)", "haut"),
    "S7_rupture_pas_a_pas": ("Rupture d'un pas à l'autre (KS médian t contre t-1)", "haut"),
}


def alarmes(serie, sens, k):
    ref = serie.loc[1:34].dropna()
    mu, sd = ref.mean(), ref.std()
    if sens == "haut":
        return serie > mu + k * sd, (None, mu + k * sd)
    return (serie - mu).abs() > k * sd, (mu - k * sd, mu + k * sd)


evaluation, categories = [], {}
for col, (nom, sens) in SIGNAUX.items():
    ligne = {"signal": col, "libelle": nom, "sens": sens}
    for k in (K, K_SENS):
        al, (bas, haut) = alarmes(sig[col], sens, k)
        a = al.loc[TEST]
        vraies = [t for t in TEST if a[t] and degrade[t]]
        fausses = [t for t in TEST if a[t] and not degrade[t]]
        ratees = [t for t in TEST if not a[t] and degrade[t]]
        suffixe = "" if k == K else f"_k{k}"
        ligne.update({f"seuil_bas{suffixe}": bas, f"seuil_haut{suffixe}": haut,
                      f"alarmes_dans_1_34{suffixe}": int(al.loc[1:34].sum()),
                      f"vraies_alertes{suffixe}": len(vraies), f"fausses_alertes{suffixe}": len(fausses),
                      f"chutes_ratees{suffixe}": len(ratees)})
        if k == K:
            ligne["pas_en_alarme"] = " ".join(map(str, [t for t in TEST if a[t]]))
            ligne["alarme_au_pas_43"] = bool(a[T_RUPTURE])
            ligne["premiere_alarme_test"] = int(a[a].index[0]) if a.any() else None
            ligne["delai_premiere_vraie_alerte_vs_43"] = (vraies[0] - T_RUPTURE) if vraies else None
            categories[col] = {t: ("vraie" if t in vraies else "fausse" if t in fausses
                                   else "ratee" if t in ratees else "calme") for t in TEST}
    evaluation.append(ligne)
evaluation = pd.DataFrame(evaluation)
evaluation.to_csv(RES / "jour3_evaluation.csv", index=False)
pd.DataFrame(categories).T.to_csv(RES / "jour3_categories_par_pas.csv", index_label="signal")
print(evaluation[["signal", "pas_en_alarme", "vraies_alertes", "fausses_alertes", "chutes_ratees",
                  "alarmes_dans_1_34", "vraies_alertes_k2", "fausses_alertes_k2", "chutes_ratees_k2"]].to_string())

# ---------- 3. Diagnostic de la rupture : KS 35-42 contre 43-49, et périodes témoins ----------
paires = {"rupture_35_42_vs_43_49": ((35, 42), (43, 49)),
          "temoin_28_34_vs_35_42": ((28, 34), (35, 42)),
          "temoin_21_27_vs_28_34": ((21, 27), (28, 34))}


def entre(a, b):
    return (pas >= a) & (pas <= b)


ks_tab = {}
for nom, (p1, p2) in paires.items():
    m1, m2 = entre(*p1), entre(*p2)
    ks_tab[nom] = {c: ks_2samp(X.loc[m1, c], X.loc[m2, c]).statistic for c in COLONNES}
    ks_tab[nom]["score_rf"] = ks_2samp(rf_sig[m1], rf_sig[m2]).statistic
m1, m2 = entre(35, 42), entre(43, 49)
for nom, v in [("rupture_illicites", 1), ("rupture_licites", 0)]:
    ks_tab[nom] = {c: ks_2samp(X.loc[m1 & (lab == v), c], X.loc[m2 & (lab == v), c]).statistic for c in COLONNES}
    ks_tab[nom]["score_rf"] = ks_2samp(rf_sig[m1 & (lab == v)], rf_sig[m2 & (lab == v)]).statistic
ks_tab = pd.DataFrame(ks_tab)
ks_tab.round(4).to_csv(RES / "jour3_ks_rupture.csv", index_label="variable")
var = ks_tab.drop(index="score_rf")
resume["ks_rupture"] = {
    nom: {"mediane_variables": round(float(var[nom].median()), 4), "n_variables_ks_sup_0.3": int((var[nom] > 0.3).sum()),
          "ks_score_rf": round(float(ks_tab.loc["score_rf", nom]), 4)} for nom in ks_tab.columns}
resume["ks_rupture"]["top10_rupture_illicites"] = var["rupture_illicites"].sort_values(ascending=False).head(10).round(3).to_dict()
resume["ks_rupture"]["top10_rupture_toutes"] = var["rupture_35_42_vs_43_49"].sort_values(ascending=False).head(10).round(3).to_dict()

# ---------- 4. Bootstrap du F1 avant / après 43 ----------
seuils = json.load(open(RES / "seuils_reference.json"))
te = (df.partie == "test").values & (lab >= 0)
rng = np.random.default_rng(SEED)
boot = []
for modele, col in [("Random Forest", "rf"), ("Régression logistique", "logreg")]:
    pred = (sc[col].values[te] >= seuils["random_forest" if col == "rf" else "logreg"]).astype(int)
    y, p_te = lab[te], pas[te]
    for periode, m in [("35-42", p_te < T_RUPTURE), ("43-49", p_te >= T_RUPTURE)]:
        yy, pp, ss = y[m], pred[m], p_te[m]
        f_tr = [f1_score(yy[i], pp[i], zero_division=0) for i in
                (rng.integers(0, len(yy), len(yy)) for _ in range(B))]
        pas_uniques = np.unique(ss)
        par_pas = {t: np.where(ss == t)[0] for t in pas_uniques}
        f_bl = []
        for _ in range(B):
            i = np.concatenate([par_pas[t] for t in rng.choice(pas_uniques, len(pas_uniques), replace=True)])
            f_bl.append(f1_score(yy[i], pp[i], zero_division=0))
        boot.append({"modele": modele, "periode": periode, "n_illicites": int(yy.sum()),
                     "f1": f1_score(yy, pp), "ic95_transactions_bas": np.percentile(f_tr, 2.5),
                     "ic95_transactions_haut": np.percentile(f_tr, 97.5),
                     "ic95_blocs_de_pas_bas": np.percentile(f_bl, 2.5),
                     "ic95_blocs_de_pas_haut": np.percentile(f_bl, 97.5)})
boot = pd.DataFrame(boot)
boot.round(4).to_csv(RES / "jour3_bootstrap_f1.csv", index=False)
print(boot.round(3).to_string(index=False))
json.dump(resume, open(RES / "jour3_resume.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
print(json.dumps(resume, indent=2, ensure_ascii=False, default=str))

# ---------- 5. Figures ----------
COUL = {"vraie": "#00a000", "fausse": "#f2a600", "ratee": "#d62728"}


def figure_signal(fichier, titre, colonnes, ylabel):
    """Haut : le signal (pas 1-49), seuil d'alarme, alarmes sur le test colorées.
    Bas : F1 du RF par pas sur le test. Pas 43 marqué dans les deux panneaux."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.axvspan(0.5, 34.5, color="#f0f0f0", zorder=0)
    a1.text(1, 0.98, "référence pour les seuils (pas 1-34)", transform=a1.get_xaxis_transform(),
            va="top", fontsize=8, color="#666666")
    for i, col in enumerate(colonnes):
        nom, sens = SIGNAUX[col]
        coul = SERIES[i]
        a1.plot(sig.index, sig[col], marker="o", ms=3, color=coul, label=nom, lw=1.8 if i == 0 else 1.2,
                alpha=1 if i == 0 else 0.7)
        _, (bas, haut) = alarmes(sig[col], sens, K)
        for s in (bas, haut):
            if s is not None:
                a1.axhline(s, color=coul, ls=":", lw=1)
        if i == 0:
            for t, cat in categories[col].items():
                if cat in ("vraie", "fausse"):
                    a1.scatter(t, sig.loc[t, col], s=70, color=COUL[cat], zorder=5, edgecolor="black", lw=0.5)
    a1.set_ylabel(ylabel)
    a1.set_title(titre)
    a1.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.92))
    a2.plot(TEST, f1_rf.loc[TEST], color="#333333", marker="o", ms=3)
    a2.axhline(F1_DEGRADE, color="#999999", ls=":", lw=1)
    for t, cat in categories[colonnes[0]].items():
        if cat == "ratee":
            a2.scatter(t, f1_rf[t], marker="X", s=80, color=COUL["ratee"], zorder=5)
    a2.set_ylabel("F1 du RF")
    a2.set_xlabel("pas de temps")
    a2.set_ylim(-0.05, 1.05)
    for ax in (a1, a2):
        ax.axvline(T_RUPTURE - 0.5, color="#666666", ls="--", lw=1)
    a2.text(T_RUPTURE - 0.3, 0.85, "pas 43", color="#666666", fontsize=8)
    poignees = [plt.Line2D([], [], marker="o", ls="", color=COUL["vraie"], label="vraie alerte"),
                plt.Line2D([], [], marker="o", ls="", color=COUL["fausse"], label="fausse alerte"),
                plt.Line2D([], [], marker="X", ls="", color=COUL["ratee"], label="chute ratée"),
                plt.Line2D([], [], ls=":", color="#999999", label="seuil d'alarme / F1 = 0,5")]
    a2.legend(handles=poignees, frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, -0.75))
    fig.tight_layout()
    fig.savefig(FIG / fichier, bbox_inches="tight")
    plt.close(fig)


figure_signal("jour3_01_valeurs_extremes.png", "S1 : part de transactions avec une valeur extrême",
              ["S1_extremes_reference", "S1_extremes_variante"], "part avec |z| > 5")
figure_signal("jour3_02_taux_alertes.png", "S2 : taux d'alertes du Random Forest (seuil 0,31)",
              ["S2_taux_alertes", "S2_variante_inconnues", "S2_variante_etiquetees_notebook"], "taux d'alertes")
figure_signal("jour3_03_score_moyen.png", "S3 : score moyen du Random Forest", ["S3_score_moyen"], "score moyen")
figure_signal("jour3_04_psi_scores.png", "S4 : PSI des scores du RF par rapport au train", ["S4_psi_scores"], "PSI")
figure_signal("jour3_05_ks_scores.png", "S5 : KS des scores du RF par rapport au train", ["S5_ks_scores"], "KS")
figure_signal("jour3_06_auc_adversariale.png", "S6 : AUC adversariale, pas t contre train",
              ["S6_auc_adversariale", "S6_variante_avec_horloges"], "AUC")
figure_signal("jour3_07_rupture_pas_a_pas.png", "S7 : rupture d'un pas à l'autre (KS médian, pas t contre t-1)",
              ["S7_rupture_pas_a_pas"], "KS médian")

# Diagnostic de la rupture
fig, ax = plt.subplots(figsize=(9, 4))
ordre = ["temoin_21_27_vs_28_34", "temoin_28_34_vs_35_42", "rupture_35_42_vs_43_49", "rupture_licites", "rupture_illicites"]
noms = ["témoin\n21-27 / 28-34", "témoin\n28-34 / 35-42", "RUPTURE\n35-42 / 43-49", "rupture\nlicites seules",
        "rupture\nillicites seules"]
ax.boxplot([var[c].values for c in ordre], tick_labels=noms, showfliers=False)
ax.scatter(range(1, 6), [ks_tab.loc["score_rf", c] for c in ordre], color=C_ILL, zorder=5,
           label="KS du score du RF")
ax.set_ylabel("KS (165 variables)")
ax.set_title("Changement de distribution entre deux périodes de même durée")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "jour3_08_ks_rupture.png")
plt.close(fig)

# Bootstrap
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, (_, r) in enumerate(boot.iterrows()):
    for j, (bas, haut, coul, nom) in enumerate([("ic95_transactions_bas", "ic95_transactions_haut", C_LIC, "par transaction"),
                                                ("ic95_blocs_de_pas_bas", "ic95_blocs_de_pas_haut", C_ILL, "par blocs de pas")]):
        y = i + (j - 0.5) * 0.25
        ax.plot([r[bas], r[haut]], [y, y], color=coul, lw=3, label=nom if i == 0 else None)
        ax.scatter(r.f1, y, color="black", s=15, zorder=5)
ax.set_yticks(range(len(boot)), [f"{r.modele}, {r.periode}" for _, r in boot.iterrows()])
ax.set_xlabel("F1 (point) et intervalle de confiance à 95 %")
ax.set_title("F1 avant et après le pas 43 : intervalles de confiance bootstrap")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "jour3_09_bootstrap_f1.png")
plt.close(fig)

# Synthèse
cat = pd.DataFrame(categories).T
code = {"calme": 0, "vraie": 1, "fausse": 2, "ratee": 3}
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.imshow(cat.replace(code).astype(int).values, cmap=ListedColormap(["#f5f5f5", COUL["vraie"], COUL["fausse"], COUL["ratee"]]),
          vmin=0, vmax=3, aspect="auto")
ax.set_xticks(range(len(TEST)), TEST)
ax.set_yticks(range(len(cat)), [SIGNAUX[c][0] for c in cat.index], fontsize=8)
ax.axvline(TEST.index(T_RUPTURE) - 0.5, color="black", ls="--", lw=1)
ax.grid(False)
ax.set_xlabel("pas de temps (test)")
ax.set_title("Synthèse des alarmes sur le test (seuils fixés sur les pas 1-34)\n"
             "vert = vraie alerte · orange = fausse alerte · rouge = chute ratée · gris = calme", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "jour3_10_synthese.png")
plt.close(fig)
print("Figures écrites.")
