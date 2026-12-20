"""Vérifie que le pipeline unique reproduit le notebook d'origine.

Les valeurs de référence sont LUES dans les sorties enregistrées du notebook archivé
(archive/projet_fraude_origine/Untitled-1.ipynb), jamais recopiées à la main.
Contrôles :
  (a) effectifs train / validation / test (cellule 9 du notebook)
  (b) part de transactions avec une valeur extrême (|z| > 5) par pas (cellule 50)
      -> vérifie que la standardisation est identique
  (c) seuil d'alarme moyenne + 3 écarts-types sur les pas 1-30 (cellule 51)
Sortie : results/verif_origine.json
"""
import json
import re

import numpy as np
import pandas as pd

from data import RES, ROOT, charger_prepare

NB = ROOT / "archive" / "projet_fraude_origine" / "Untitled-1.ipynb"


def sortie_de_la_cellule(nb, motif):
    """Texte des sorties de l'unique cellule dont le code contient `motif`."""
    cellules = [c for c in nb["cells"] if c["cell_type"] == "code" and motif in "".join(c["source"])]
    assert len(cellules) == 1, (motif, len(cellules))
    return "".join("".join(o.get("text", "")) for o in cellules[0].get("outputs", []))


nb = json.load(open(NB, encoding="utf-8"))
df, Z, _, _ = charger_prepare(standardise=True)
rapport = {}

# (a) effectifs
txt = sortie_de_la_cellule(nb, 'print("Train :", X_train.shape')
ref = {nom: (int(n), int(ill)) for nom, n, ill in
       re.findall(r"(Train|Valid|Test)\s*: \((\d+), 165\) illicites : (\d+)", txt)}
etiq = df[df.label >= 0]
v2 = {"Train": etiq[etiq.partie == "train"], "Valid": etiq[etiq.partie == "val"], "Test": etiq[etiq.partie == "test"]}
rapport["effectifs"] = {k: {"notebook": ref[k], "v2": (len(v2[k]), int(v2[k].label.sum())),
                            "identique": ref[k] == (len(v2[k]), int(v2[k].label.sum()))} for k in ref}

# (b) part de valeurs extrêmes par pas
txt = sortie_de_la_cellule(nb, "extreme_tous = (np.abs(X_tous_n) > 5)")
ref_ext = pd.Series({int(p): float(v) for p, v in re.findall(r"^(\d+)\s+([0-9.]+)$", txt, flags=re.M)})
ext_v2 = pd.Series((np.abs(Z.values) > 5).any(axis=1)).groupby(df["pas"].values).mean()
ecart = (ext_v2.round(3) - ref_ext).abs()
rapport["valeurs_extremes_par_pas"] = {"n_pas_compares": int(len(ref_ext)),
                                       "ecart_max_apres_arrondi_3_decimales": float(ecart.max()),
                                       "identique": bool(len(ref_ext) == 49 and ecart.max() < 1e-9)}

# (c) seuil d'alarme
txt = sortie_de_la_cellule(nb, "seuil_alarme = ref.mean() + 3 * ref.std()")
ref_seuil = float(re.search(r"pas 1 . 30\) : ([0-9.]+)", txt).group(1))
ref_pas = ext_v2.loc[1:30]
seuil_v2 = ref_pas.mean() + 3 * ref_pas.std()
rapport["seuil_alarme"] = {"notebook": ref_seuil, "v2": round(float(seuil_v2), 3),
                           "identique": round(float(seuil_v2), 3) == ref_seuil}

json.dump(rapport, open(RES / "verif_origine.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(rapport, indent=2, ensure_ascii=False))
assert all(v["identique"] for v in rapport["effectifs"].values())
assert rapport["valeurs_extremes_par_pas"]["identique"] and rapport["seuil_alarme"]["identique"]
print("OK : le pipeline unique reproduit le notebook d'origine sur ces trois contrôles.")
