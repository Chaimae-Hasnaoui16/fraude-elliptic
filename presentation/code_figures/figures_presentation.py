"""Figures de la présentation, produites à partir des résultats (rien n'est recalculé).

Lancer depuis la racine du projet :
    .venv\\Scripts\\python presentation\\code_figures\\figures_presentation.py

Entrées (results/) :
  jour3_signaux_par_pas.csv     valeur de chaque signal à chaque pas
  jour3_evaluation.csv          seuils d'alarme et bilan de chaque signal
  jour3_categories_par_pas.csv  catégorie de chaque pas du test (vraie alerte, fausse alerte, chute ratée, calme)
  jour4_f1_par_pas.csv          F1 de chaque remède à chaque pas du test

Sorties (presentation/figures/) :
  S1.png ... S7.png             courbe de chaque signal avec ses points d'alarme
  signaux_1.png, signaux_2.png  les mêmes, en planches de 4 cases (S1-S4, puis S5-S7 + légende)
  synthese_7_signaux.png        synthèse des alarmes des 7 signaux sur le test
  remedes.png                   F1 de chaque remède à chaque pas du test (étiquettes sans retard)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "presentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

sig = pd.read_csv(RES / "jour3_signaux_par_pas.csv").set_index("pas")
ev = pd.read_csv(RES / "jour3_evaluation.csv").set_index("signal")
cat = pd.read_csv(RES / "jour3_categories_par_pas.csv").set_index("signal")
cat.columns = cat.columns.astype(int)
f1_pas = pd.read_csv(RES / "jour4_f1_par_pas.csv")

NUIT, GRIS, BLEU = "#1B2633", "#5F6B78", "#2b6cb0"
CATEGORIES = {"calme": ("#bbbbbb", "calme"), "fausse": ("#f2a600", "fausse alerte"),
              "vraie": ("#00a000", "vraie alerte"), "ratee": ("#d62728", "chute ratée")}
SIGNAUX = [("S1_extremes_reference", "S1 · Valeurs très anormales"),
           ("S2_taux_alertes", "S2 · Taux d'alertes du modèle"),
           ("S3_score_moyen", "S3 · Soupçon moyen du modèle"),
           ("S4_psi_scores", "S4 · PSI des scores"),
           ("S5_ks_scores", "S5 · KS des scores"),
           ("S6_auc_adversariale", "S6 · AUC adversariale"),
           ("S7_rupture_pas_a_pas", "S7 · Saut depuis le pas précédent")]
PANNE = 43
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.edgecolor": "#B8C0C8",
                     "axes.spines.top": False, "axes.spines.right": False})


def accord(k, singulier, pluriel):
    return f"{k} {singulier if k <= 1 else pluriel}"


# =============== 1. Courbe de chaque signal, avec ses points d'alarme ===============
def courbe_signal(ax, col, nom):
    y, e, c = sig[col], ev.loc[col], cat.loc[col]
    ax.axvspan(PANNE - 0.5, 49.5, color="#d62728", alpha=0.10, lw=0)      # pas en panne
    ax.axvline(34.5, color=GRIS, lw=0.8, ls=":")                           # début du test
    ax.axvline(PANNE - 0.5, color=GRIS, lw=1.0, ls="--")                   # rupture
    ax.plot(y.index, y.values, color=NUIT, lw=1.6, zorder=2)
    etendue = np.ptp(y.dropna())
    for seuil in (e.seuil_bas, e.seuil_haut):                              # seuils d'alarme proches de la courbe
        if pd.notna(seuil) and y.min() - 0.3 * etendue < seuil < y.max() + 0.3 * etendue:
            ax.axhline(seuil, color=BLEU, lw=1.0, ls=(0, (3, 3)))
    for code, (couleur, _) in CATEGORIES.items():                          # un point par pas du test
        pas = [t for t in c.index if c[t] == code]
        ax.scatter(pas, y.loc[pas], s=55, color=couleur, zorder=4, edgecolor="white", lw=0.8)
    ax.set_xlim(0.5, 49.5)
    ax.set_xticks([1, 10, 20, 30, 35, 43, 49])
    ax.tick_params(colors=GRIS, labelsize=9)
    ax.set_title(nom, loc="left", fontsize=13, fontweight="bold", color=NUIT)
    bilan = " · ".join([accord(int(e.vraies_alertes), "vraie alerte", "vraies alertes"),
                        accord(int(e.fausses_alertes), "fausse alerte", "fausses alertes"),
                        accord(int(e.chutes_ratees), "chute ratée", "chutes ratées")])
    ax.text(0.0, -0.2, bilan, transform=ax.transAxes, fontsize=10.5, color=NUIT)


def legende_signaux(ax):
    ax.axis("off")
    y = 0.92
    for couleur, texte in [CATEGORIES[k] for k in ("vraie", "fausse", "ratee", "calme")]:
        ax.scatter([0.07], [y], s=80, color=couleur, transform=ax.transAxes)
        ax.text(0.17, y, texte, va="center", fontsize=11.5, color=NUIT, transform=ax.transAxes)
        y -= 0.13
    ax.plot([0.02, 0.12], [y, y], color=BLEU, ls=(0, (3, 3)), transform=ax.transAxes)
    ax.text(0.17, y, "seuil d'alarme (moyenne ± 3 écarts-types, pas 1-34)", va="center", fontsize=11.5,
            color=NUIT, transform=ax.transAxes)
    y -= 0.13
    ax.add_patch(plt.Rectangle((0.02, y - 0.04), 0.1, 0.08, color="#d62728", alpha=0.15, transform=ax.transAxes))
    ax.text(0.17, y, "pas en panne 43-49 (F1 < 0,5)", va="center", fontsize=11.5, color=NUIT, transform=ax.transAxes)
    ax.text(0.02, 0.0, "Un bon signal : gris avant 43, vert après.", fontsize=11.5, fontweight="bold",
            color=NUIT, transform=ax.transAxes)


for col, nom in SIGNAUX:
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    courbe_signal(ax, col, nom)
    fig.tight_layout()
    fig.savefig(OUT / f"{col.split('_')[0]}.png")
    plt.close(fig)

for k, groupe in enumerate([SIGNAUX[:4], SIGNAUX[4:]], start=1):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), dpi=200)
    for ax, (col, nom) in zip(axes.flat, groupe):
        courbe_signal(ax, col, nom)
    if len(groupe) == 3:
        legende_signaux(axes.flat[3])
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(OUT / f"signaux_{k}.png")
    plt.close(fig)

# =============== 2. Synthèse des alarmes des 7 signaux ===============
codes = list(CATEGORIES)
m = cat.loc[[col for col, _ in SIGNAUX]]
pas_test = list(m.columns)
z = m.apply(lambda colonne: colonne.map({c: i for i, c in enumerate(codes)})).values.astype(float)
assert not np.isnan(z).any(), "catégorie inconnue dans jour3_categories_par_pas.csv"

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
ax.imshow(z, cmap=ListedColormap([CATEGORIES[c][0] for c in codes]), vmin=-0.5, vmax=len(codes) - 0.5, aspect="auto")
ax.set_xticks(range(len(pas_test)), [str(p) for p in pas_test], fontsize=11, color=GRIS)
ax.set_yticks(range(len(SIGNAUX)), [nom for _, nom in SIGNAUX], fontsize=12, color=NUIT)
ax.set_xticks(np.arange(-0.5, len(pas_test)), minor=True)
ax.set_yticks(np.arange(-0.5, len(SIGNAUX)), minor=True)
ax.grid(which="minor", color="white", lw=1.5)
ax.tick_params(which="both", length=0)
ax.axvline(pas_test.index(PANNE) - 0.5, color=NUIT, lw=2, ls="--")
ax.set_xlabel("pas de temps du test (panne à partir du pas 43)", fontsize=12, color=GRIS)
for bord in ax.spines.values():
    bord.set_visible(False)
ax.legend(handles=[Patch(color=CATEGORIES[c][0], label=CATEGORIES[c][1]) for c in codes], loc="upper center",
          bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "synthese_7_signaux.png")
plt.close(fig)

# =============== 3. Remèdes : F1 à chaque pas du test, étiquettes sans retard ===============
REMEDES = [("fige", "modèle figé (jamais réentraîné)", "#9aa3ad", "--"),
           ("fixe", "réentraîné, seuil fixe", "#2b6cb0", "-"),
           ("recal_origine", "seuil recalculé, modèle sans les 3 derniers pas", "#f47230", "-"),
           ("recal_corrige", "seuil recalculé, modèle complet", "#00a37a", "-"),
           ("fenetre_10", "réentraîné sur les 10 derniers pas", "#e0a800", "-"),
           ("declenche_S1", "réentraîné seulement sur alarme S1", "#d45d9e", "-")]
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
for code, nom, couleur, trait in REMEDES:
    g = f1_pas[(f1_pas.politique == code) & (f1_pas.retard == 0)].sort_values("pas")
    assert len(g) == 15, f"{code} : 15 pas attendus"
    ax.plot(g.pas, g.f1, marker="o", ms=3.5, lw=2.2 if code == "recal_corrige" else 1.6,
            color=couleur, ls=trait, label=nom)
ax.axvspan(PANNE - 0.5, 49.5, color="#d62728", alpha=0.07, lw=0)
ax.axvline(PANNE - 0.5, color=GRIS, ls="--", lw=1)
ax.text(PANNE - 0.3, 1.01, "pas 43", color=GRIS, fontsize=10)
ax.set_xticks(range(35, 50))
ax.set_xlim(34.5, 49.5)
ax.set_xlabel("pas de temps du test", color=GRIS)
ax.set_ylabel("F1", color=GRIS)
ax.set_ylim(-0.05, 1.08)
ax.tick_params(colors=GRIS)
ax.grid(axis="y", color="#E3E7EC")
ax.legend(frameon=False, fontsize=10, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "remedes.png")
plt.close(fig)

print("Figures écrites dans", OUT)
for f in sorted(OUT.glob("*.png")):
    print("  ", f.name)
