"""Annexe : tableau des six modèles à partir des résultats EXISTANTS (aucun modèle réentraîné).

Sources :
  - chiffres imprimés dans le notebook archivé (archive/projet_fraude_origine/Untitled-1.ipynb), LUS par
    expressions régulières, jamais recopiés à la main ;
  - AP et F1 par période recalculés à partir de archive/.../scores_test.csv et seuils.json (graine 42) ;
  - régression logistique : AP tirée de results/reference_metriques.csv (réexécution v2, cf. verif_reference.json),
    car le notebook ne l'avait pas sauvegardée.
Sorties : annexe/tableau_six_modeles.csv, annexe/tableau_court.md, annexe/modeles_supplementaires.md
"""
import json
import re

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from data import RES, ROOT

ARCH = ROOT / "archive" / "projet_fraude_origine"
OUT = ROOT / "annexe"
OUT.mkdir(exist_ok=True)
nb = json.load(open(ARCH / "Untitled-1.ipynb", encoding="utf-8"))


def sortie(motif):
    c = [c for c in nb["cells"] if c["cell_type"] == "code" and motif in "".join(c["source"])]
    assert len(c) == 1, motif
    return "".join("".join(o.get("text", "")) for o in c[0].get("outputs", []))


def num(motif, texte, n=1):
    m = re.search(motif, texte, flags=re.M)
    assert m, motif
    return [float(g) for g in m.groups()][:n] if n > 1 else float(m.group(1))


F = r"([0-9.]+)"
lignes = {}

# Régression logistique (1 graine)
t = sortie('resultats_modeles["Régression logistique"] = {')
lr = {k: float(v) for k, v in re.findall(r"'(\w+)': ([0-9.]+)", t)}
t_f1 = sortie("f1_avant = f1_score(y[avant], pred[avant])")
t_auc = sortie("auc_avant = roc_auc_score(y[avant], proba[avant])")
lignes["Régression logistique"] = dict(
    graines=1, f1=lr["f1"], f1_std=None, precision=lr["precision"], rappel=lr["rappel"], auc=lr["auc"],
    f1_35_42=num(rf"Régression logistique \| pas 35 . 42 : {F}", t_f1),
    f1_43_49=num(rf"Régression logistique \| pas 35 . 42 : [0-9.]+ \| pas 43 . 49 : {F}", t_f1),
    auc_35_42=num(rf"Régression logistique \| AUC pas 35 . 42 : {F}", t_auc),
    auc_43_49=num(rf"Régression logistique \| AUC pas 35 . 42 : [0-9.]+ \| pas 43 . 49 : {F}", t_auc))

# Random Forest (3 graines, 165 variables)
t = sortie('for nom, cols in [("165 variables", colonnes), ("93 locales", colonnes_locales)]:')
p, ps, r, rs, f, fs, a, as_ = num(r"^165 variables\s+" + r"\s+".join([F] * 8), t, 8)
lignes["Random Forest"] = dict(graines=3, f1=f, f1_std=fs, precision=p, rappel=r, auc=a)

# XGBoost (3 graines)
t = sortie("def tester_xgb(graine):")
p, r, f, a = num(r"^mean\s+" + r"\s+".join([F] * 4), t, 4)
fs = num(r"^std\s+[0-9.]+\s+[0-9.]+\s+" + F, t)
lignes["XGBoost"] = dict(graines=3, f1=f, f1_std=fs, precision=p, rappel=r, auc=a)

# MLP (3 graines)
t = sortie("def tester_mlp(graine):")
p, r, f, a = num(r"^mean\s+" + r"\s+".join([F] * 4), t, 4)
fs = num(r"^std\s+[0-9.]+\s+[0-9.]+\s+" + F, t)
lignes["MLP"] = dict(graines=3, f1=f, f1_std=fs, precision=p, rappel=r, auc=a)

# GCN (3 graines)
t = sortie("for graine in [1, 2]:")
p, r, f, a = num(r"^mean\s+" + r"\s+".join([F] * 4), t, 4)
fs = num(r"^std\s+[0-9.]+\s+[0-9.]+\s+" + F, t)
lignes["GCN"] = dict(graines=3, f1=f, f1_std=fs, precision=p, rappel=r, auc=a)

# Isolation Forest, score de normalité (3 graines) : moyenne des AUC imprimées (arrondies à 3 décimales)
t = sortie("normalite_v = iso.score_samples(X_valid)")
rows = re.findall(r"^\d\s+\d+\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)$", t, flags=re.M)
assert len(rows) == 3
auc_iso = [float(x[1]) for x in rows]
lignes["Isolation Forest (normalité)"] = dict(graines=3, f1=None, f1_std=None, precision=None, rappel=None,
                                              auc=round(sum(auc_iso) / 3, 3))

# AUC avant / après 43 (graine 42) : cellule 48
t = sortie('for col in ["random_forest", "mlp", "gcn", "isolation_forest_normalite"]:')
for nom, col in [("Random Forest", "random_forest"), ("MLP", "mlp"), ("GCN", "gcn"),
                 ("Isolation Forest (normalité)", "isolation_forest_normalite")]:
    lignes[nom]["auc_35_42"] = num(rf"^{col} \| AUC pas 35 . 42 : {F}", t)
    lignes[nom]["auc_43_49"] = num(rf"^{col} \| AUC pas 35 . 42 : [0-9.]+ \| pas 43 . 49 : {F}", t)

# AP et F1 par période (graine 42) recalculés sur les scores archivés
sc = pd.read_csv(ARCH / "scores_test.csv")
seuils = json.load(open(ARCH / "seuils.json"))
av = sc.pas <= 42
for nom, col in [("Random Forest", "random_forest"), ("MLP", "mlp"), ("GCN", "gcn"),
                 ("Isolation Forest (normalité)", "isolation_forest_normalite")]:
    lignes[nom]["ap_graine42"] = round(average_precision_score(sc.y, sc[col]), 3)
    if col in seuils:
        pred = (sc[col] >= seuils[col]).astype(int)
        lignes[nom]["f1_35_42"] = round(f1_score(sc.y[av], pred[av]), 3)
        lignes[nom]["f1_43_49"] = round(f1_score(sc.y[~av], pred[~av]), 3)
ref = pd.read_csv(RES / "reference_metriques.csv")
lignes["Régression logistique"]["ap_graine42"] = round(float(
    ref[(ref.modele == "Régression logistique") & (ref.periode == "35-49")].ap.iloc[0]), 3)

tab = pd.DataFrame(lignes).T
ordre = ["graines", "f1", "f1_std", "precision", "rappel", "auc", "ap_graine42",
         "f1_35_42", "f1_43_49", "auc_35_42", "auc_43_49"]
tab = tab[ordre]
tab.to_csv(OUT / "tableau_six_modeles.csv", index_label="modele")
print(tab.to_string())


def fmt(v, std=None):
    if v is None or pd.isna(v):
        return "—"
    return f"{v:.3f}" + (f" ± {std:.3f}" if std is not None and not pd.isna(std) else "")


court = ["| Modèle | F1 test (35–49) | AUC test | AUC 35–42 | AUC 43–49 |", "|---|---|---|---|---|"]
for nom, l in tab.iterrows():
    court.append(f"| {nom} | {fmt(l.f1, l.f1_std)} | {fmt(l.auc)} | {fmt(l.auc_35_42)} | {fmt(l.auc_43_49)} |")
note = ("\n\nF1 : moyenne ± écart-type sur 3 graines (régression logistique : 1 graine). "
        "AUC 35–42 / 43–49 : graine 42. Isolation Forest : sans étiquettes, pas de seuil donc pas de F1 ; "
        "score de normalité (sens choisi sur la validation). XGBoost : AUC par période non calculée dans le notebook.\n")
(OUT / "tableau_court.md").write_text("\n".join(court) + note, encoding="utf-8")
print("\n".join(court))

# Défauts du MLP cités dans l'annexe (calculés sur les scores archivés, graine 42)
diag = {"mlp_part_scores_inferieurs_1e-6": round(float((sc.mlp < 1e-6).mean()), 3),
        "mlp_illicites_parmi_50_plus_suspectes": int(sc.sort_values("mlp", ascending=False).head(50).y.sum()),
        "rf_illicites_parmi_50_plus_suspectes": int(sc.sort_values("random_forest", ascending=False).head(50).y.sum())}
json.dump(diag, open(OUT / "diagnostics_modeles.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(diag)
