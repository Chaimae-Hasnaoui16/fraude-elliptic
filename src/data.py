"""Chargement du dataset Elliptic et conventions communes à tout le projet.

Conventions (identiques au notebook d'origine) :
  - colonnes des variables : v1 ... v165 (v1-v93 = locales, v94-v165 = agrégées sur les voisins)
  - "pas" = pas de temps (1 à 49), jamais utilisé comme variable
  - label : 1 = illicite, 0 = licite, -1 = inconnu
  - découpage unique : train 1-30, validation 31-34, test 35-49 (sous-périodes 35-42 / 43-49)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"

COLONNES = [f"v{i}" for i in range(1, 166)]
LOCALES = COLONNES[:93]
AGREGEES = COLONNES[93:]

SPLITS = {"train": (1, 30), "val": (31, 34), "test": (35, 49)}
T_RUPTURE = 43   # fermeture du marché noir : sous-périodes du test 35-42 / 43-49
SEED = 42


def _fichier(nom):
    """Le CSV s'il a été décompressé, sinon le .zip (pandas lit directement le zip)."""
    chemin = RAW / nom
    return chemin if chemin.exists() else RAW / (nom + ".zip")


def charger_brut():
    """Retourne (noeuds, aretes) à partir des fichiers bruts, avec un cache parquet.

    noeuds : une ligne par transaction, dans l'ordre du fichier d'origine
             (txId, pas, v1..v165 en float64, label).
    aretes : txId1 -> txId2.
    """
    PROC.mkdir(parents=True, exist_ok=True)
    cache = PROC / "noeuds_brut.parquet"
    if cache.exists():
        noeuds = pd.read_parquet(cache)
    else:
        feats = pd.read_csv(_fichier("elliptic_txs_features.csv"), header=None,
                            names=["txId", "pas"] + COLONNES)
        classes = pd.read_csv(_fichier("elliptic_txs_classes.csv"))
        label = classes["class"].astype(str).map({"1": 1, "2": 0, "unknown": -1})
        classes = classes.assign(label=label.astype("int8"))[["txId", "label"]]
        noeuds = feats.merge(classes, on="txId", how="left", validate="1:1")  # garde l'ordre de feats
        assert noeuds["label"].notna().all()
        noeuds.to_parquet(cache)
    aretes = pd.read_csv(_fichier("elliptic_txs_edgelist.csv"))
    return noeuds, aretes


def partie_de(pas):
    """'train', 'val' ou 'test' selon le pas de temps (vectorisé)."""
    pas = np.asarray(pas)
    choix = [(pas >= a) & (pas <= b) for a, b in SPLITS.values()]
    return np.select(choix, list(SPLITS.keys()), default="?")


def indices_aretes(noeuds, aretes):
    """Liste d'arêtes convertie en numéros de lignes de `noeuds` (tableau 2 x E)."""
    pos = pd.Series(np.arange(len(noeuds)), index=noeuds["txId"].values)
    return np.vstack([pos.loc[aretes["txId1"].values].values,
                      pos.loc[aretes["txId2"].values].values])


def charger_prepare(standardise=True):
    """Charge les données produites par 01_preparation.py.

    Retourne (df, X, ei, meta) :
      df   : txId, pas, label, partie, test_periode (une ligne par transaction, ordre d'origine)
      X    : DataFrame v1..v165 ; brut si standardise=False (pour les arbres),
             standardisé avec les paramètres du train sinon
      ei   : arêtes nettoyées (2 x E), en numéros de lignes
      meta : paramètres du découpage, du scaler, variables horloges, poids de classes
    """
    meta = json.load(open(PROC / "meta.json", encoding="utf-8"))
    noeuds, _ = charger_brut()
    df = noeuds[["txId", "pas", "label"]].copy()
    df["partie"] = partie_de(df["pas"])
    df["test_periode"] = np.where(df["partie"] != "test", "",
                                  np.where(df["pas"] < T_RUPTURE, "test_35_42", "test_43_49"))
    X = noeuds[COLONNES]
    if standardise:
        moy = pd.Series(meta["scaler_moyenne"])[COLONNES]
        ect = pd.Series(meta["scaler_ecart_type"])[COLONNES]
        X = (X - moy) / ect
    ei = np.load(PROC / "aretes.npy")
    return df, X, ei, meta
