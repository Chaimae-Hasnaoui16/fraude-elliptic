"""Étape 3 : diagnostic de la dérive, sur le découpage unique (train 1-30, val 31-34, test 35-49).

  A. Proportion de fraudes par pas
  B. Validation adversariale : un classifieur distingue-t-il le train (1-30) du test (35-49) ?
       B1 méthode d'origine (explore.py : validation croisée à 3 plis, NON groupée par pas)
       B2 plis groupés par pas (un pas entier est soit appris, soit évalué)
       B3 comme B2, sans les 6 variables horloges
       B4 comme B2, sur TOUTES les transactions (inconnues comprises) : n'utilise aucun label
  C. Test KS : quelles variables changent de distribution entre train et test, chez les illicites et les licites
  D. Profil moyen des illicites et des licites par pas : distance au profil du train
  E. Signal « valeurs extrêmes » : scaler de référence (étiquetées du train) contre
     scaler ajusté sur toutes les transactions du train (sans labels)

Sorties : results/diagnostic_*.csv, results/diagnostic_derive.json, figures/diag_*.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from data import COLONNES, FIG, RES, SEED, T_RUPTURE, charger_prepare
from style import C_ILL, C_LIC, SERIES, setup

setup()
FIG.mkdir(exist_ok=True)
stats = {}
df, X_brut, _, meta = charger_prepare(standardise=False)
_, Z_ref, _, _ = charger_prepare(standardise=True)          # scaler de référence
pas = df["pas"].values
lab = df["label"].values


def lignes_verticales(ax):
    ax.axvline(30.5, color="#00a000", ls=":", lw=1)          # fin du train
    ax.axvline(34.5, color="#666666", ls=":", lw=1)          # fin de la validation
    ax.axvline(T_RUPTURE - 0.5, color="#666666", ls="--", lw=1)


# ---------- A. Proportion de fraudes par pas ----------
par_pas = pd.DataFrame({"pas": pas, "label": lab}).groupby("pas")["label"].agg(
    illicites=lambda s: int((s == 1).sum()), licites=lambda s: int((s == 0).sum()),
    inconnues=lambda s: int((s == -1).sum()))
par_pas["part_illicites"] = par_pas.illicites / (par_pas.illicites + par_pas.licites)
par_pas.to_csv(RES / "diagnostic_proportion_par_pas.csv")
stats["A_part_illicites"] = {
    nom: round(float(par_pas.loc[a:b, "illicites"].sum() / (par_pas.loc[a:b, "illicites"].sum()
                                                         + par_pas.loc[a:b, "licites"].sum())), 4)
    for nom, (a, b) in {"train_1_30": (1, 30), "val_31_34": (31, 34),
                        "test_35_42": (35, 42), "test_43_49": (43, 49)}.items()}

fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
a1.bar(par_pas.index, par_pas.licites, color=C_LIC, label="licites", width=0.8)
a1.bar(par_pas.index, par_pas.illicites, bottom=par_pas.licites, color=C_ILL, label="illicites", width=0.8)
a1.set_ylabel("transactions étiquetées")
a1.legend(frameon=False, loc="upper left", ncol=2)
a1.set_title("Transactions étiquetées par pas de temps")
a2.plot(par_pas.index, 100 * par_pas.part_illicites, color=C_ILL, marker="o", ms=3)
a2.set_ylabel("% illicites")
a2.set_xlabel("pas de temps")
for ax in (a1, a2):
    lignes_verticales(ax)
fig.tight_layout()
fig.savefig(FIG / "diag_01_proportion_fraudes.png")
plt.close(fig)

# ---------- B. Validation adversariale ----------
periode = np.where(pas <= 30, 0, np.where(pas >= 35, 1, -1))     # 0 = train, 1 = test, -1 = val (exclue)
horloges = meta["horloges"]
sans_horloges = [c for c in COLONNES if c not in horloges]


def rf_adv():
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=SEED)


def auc_adversariale(masque, colonnes, groupe):
    Xa, ya = X_brut.loc[masque, colonnes].values, periode[masque]
    if groupe:
        cv = list(GroupKFold(n_splits=5).split(Xa, ya, groups=pas[masque]))
    else:
        cv = 3                                                   # comme explore.py
    p = cross_val_predict(rf_adv(), Xa, ya, cv=cv, method="predict_proba")[:, 1]
    ill = lab[masque] == 1
    return {"auc": round(float(roc_auc_score(ya, p)), 4),
            "auc_illicites_seuls": round(float(roc_auc_score(ya[ill], p[ill])), 4) if ill.any() else None,
            "n": int(masque.sum())}


etiq_tt = (lab >= 0) & (periode >= 0)
tout_tt = periode >= 0
stats["B_validation_adversariale"] = {
    "B1_etiquetees_methode_origine_non_groupee": auc_adversariale(etiq_tt, COLONNES, groupe=False),
    "B2_etiquetees_groupee_par_pas": auc_adversariale(etiq_tt, COLONNES, groupe=True),
    "B3_etiquetees_groupee_sans_horloges": auc_adversariale(etiq_tt, sans_horloges, groupe=True),
    "B4_toutes_transactions_groupee_sans_labels": auc_adversariale(tout_tt, COLONNES, groupe=True),
}
print("B:", json.dumps(stats["B_validation_adversariale"], indent=1))

# ---------- C. Test KS (statistique seulement : avec ces effectifs, les p-valeurs sont toutes minuscules) ----------
ks = {}
for nom, v in [("illicites", 1), ("licites", 0)]:
    a = X_brut[(lab == v) & (pas <= 30)]
    b = X_brut[(lab == v) & (pas >= 35)]
    ks[nom] = pd.Series({c: ks_2samp(a[c], b[c]).statistic for c in COLONNES})
ks = pd.DataFrame(ks).sort_values("illicites", ascending=False)
ks.round(4).to_csv(RES / "diagnostic_ks_train_vs_test.csv", index_label="variable")
stats["C_ks"] = {
    "n_variables_ks_sup_0.3_illicites": int((ks.illicites > 0.3).sum()),
    "n_variables_ks_sup_0.3_licites": int((ks.licites > 0.3).sum()),
    "ks_median_illicites": round(float(ks.illicites.median()), 4),
    "ks_median_licites": round(float(ks.licites.median()), 4),
    "n_variables_ou_illicites_derivent_plus_que_licites": int((ks.illicites > ks.licites).sum()),
    "top10_illicites": ks.illicites.head(10).round(3).to_dict(),
    "horloges_parmi_top10_illicites": [c for c in ks.head(10).index if c in horloges],
}

# ---------- D. Profil moyen par pas (scaler de référence, z bornés à ±5) ----------
MIN_N = 20
Zc = Z_ref.clip(-5, 5)
profils = {}
for nom, v in [("illicites", 1), ("licites", 0)]:
    m = lab == v
    cent = Zc[m].groupby(pas[m]).mean().reindex(range(1, 50))
    n = pd.Series(m).groupby(pas).sum().reindex(range(1, 50))
    cent[n.values < MIN_N] = np.nan
    ref = Zc[m & (pas <= 30)].mean()                             # profil moyen du train
    profils[nom] = np.sqrt(((cent - ref) ** 2).sum(axis=1, min_count=1))
    if nom == "illicites":
        D = np.sqrt(((cent.values[:, None, :] - cent.values[None, :, :]) ** 2).sum(-1))
        stats["D_pas_masques_moins_de_20_illicites"] = [int(t) for t in n.index[n.values < MIN_N]]
profils = pd.DataFrame(profils)
profils.round(4).to_csv(RES / "diagnostic_distance_profil_par_pas.csv", index_label="pas")
stats["D_distance_moyenne_au_profil_du_train"] = {
    nom: {per: round(float(profils.loc[a:b, nom].mean()), 3)
          for per, (a, b) in {"train_1_30": (1, 30), "val_31_34": (31, 34),
                              "test_35_42": (35, 42), "test_43_49": (43, 49)}.items()}
    for nom in ["illicites", "licites"]}

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(profils.index, profils.illicites, color=C_ILL, marker="o", ms=3, label="illicites")
ax.plot(profils.index, profils.licites, color=C_LIC, marker="o", ms=3, label="licites")
lignes_verticales(ax)
ax.set_xlabel("pas de temps")
ax.set_ylabel("distance au profil du train")
ax.set_title(f"Distance du profil moyen de chaque pas au profil moyen du train (pas < {MIN_N} cas : masqués)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "diag_02_distance_profils.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(D, cmap="Blues", origin="lower", extent=[0.5, 49.5] * 2)
for v in (30.5, T_RUPTURE - 0.5):
    ax.axvline(v, color=C_ILL, lw=1)
    ax.axhline(v, color=C_ILL, lw=1)
ax.set_facecolor("#d9d9d9")
ax.grid(False)
ax.set_xlabel("pas de temps")
ax.set_ylabel("pas de temps")
ax.set_title(f"Distance entre profils moyens des illicites\n(gris : moins de {MIN_N} illicites)")
fig.colorbar(im, ax=ax, label="distance euclidienne")
fig.tight_layout()
fig.savefig(FIG / "diag_03_carte_profils_illicites.png")
plt.close(fig)

# ---------- E. Signal « valeurs extrêmes » : deux scalers ----------
tr_tout = pas <= 30
moy_alt = X_brut[tr_tout].mean()
ect_alt = X_brut[tr_tout].std(ddof=0)                            # même convention que StandardScaler
Z_alt = (X_brut - moy_alt) / ect_alt
signal = pd.DataFrame({
    "reference_scaler_etiquetees": pd.Series((np.abs(Z_ref.values) > 5).any(axis=1)).groupby(pas).mean(),
    "variante_scaler_toutes_transactions": pd.Series((np.abs(Z_alt.values) > 5).any(axis=1)).groupby(pas).mean(),
})
f1 = pd.read_csv(RES / "reference_f1_par_pas.csv", index_col="pas")["f1_rf"]
comparaison = {}
for col in signal:
    base = signal.loc[1:30, col]
    seuil = float(base.mean() + 3 * base.std())
    alarme = signal.loc[35:49, col] > seuil
    signal[f"alarme_{col}"] = signal[col] > seuil
    comparaison[col] = {
        "seuil_alarme_moy_plus_3_ecarts_types_pas_1_30": round(seuil, 4),
        "pas_test_en_alarme": [int(t) for t in alarme[alarme].index],
        "moyenne_35_42": round(float(signal.loc[35:42, col].mean()), 4),
        "moyenne_43_49": round(float(signal.loc[43:49, col].mean()), 4),
        "spearman_avec_f1_rf_pas_35_49": round(float(spearmanr(signal.loc[35:49, col], f1.loc[35:49])[0]), 3),
    }
r, c = signal.columns[:2]
comparaison["spearman_entre_les_deux_versions_pas_1_49"] = round(float(spearmanr(signal[r], signal[c])[0]), 3)
comparaison["spearman_entre_les_deux_versions_pas_35_49"] = round(float(spearmanr(signal.loc[35:49, r], signal.loc[35:49, c])[0]), 3)
comparaison["pas_test_meme_decision_d_alarme"] = int((signal.loc[35:49, f"alarme_{r}"] == signal.loc[35:49, f"alarme_{c}"]).sum())
comparaison["variable_responsable_max_abs_z_train"] = {
    "reference": str(np.abs(Z_ref[tr_tout]).max().idxmax()), "variante": str(np.abs(Z_alt[tr_tout]).max().idxmax())}
stats["E_valeurs_extremes_deux_scalers"] = comparaison
signal["f1_rf"] = f1
signal.round(4).to_csv(RES / "diagnostic_valeurs_extremes_deux_scalers.csv", index_label="pas")

fig, ax = plt.subplots(figsize=(10, 3.8))
for i, (col, nom) in enumerate([(r, "scaler de référence (étiquetées du train)"),
                                (c, "variante : scaler sur toutes les transactions du train")]):
    ax.plot(signal.index, signal[col], marker="o", ms=3, color=SERIES[i], label=nom)
    ax.axhline(comparaison[col]["seuil_alarme_moy_plus_3_ecarts_types_pas_1_30"], color=SERIES[i], ls=":", lw=1)
lignes_verticales(ax)
ax.set_xlabel("pas de temps")
ax.set_ylabel("part avec |z| > 5")
ax.set_title("Signal « valeurs extrêmes » selon le scaler (pointillés : seuils d'alarme)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "diag_04_valeurs_extremes_deux_scalers.png")
plt.close(fig)

json.dump(stats, open(RES / "diagnostic_derive.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in stats.items() if not k.startswith("B")}, indent=2, ensure_ascii=False))
