| Modèle | F1 test (35–49) | AUC test | AUC 35–42 | AUC 43–49 |
|---|---|---|---|---|
| Régression logistique | 0.322 | 0.853 | 0.886 | 0.724 |
| Random Forest | 0.786 ± 0.005 | 0.925 | 0.967 | 0.646 |
| XGBoost | 0.777 ± 0.020 | 0.919 | — | — |
| MLP | 0.436 ± 0.020 | 0.861 | 0.899 | 0.686 |
| GCN | 0.488 ± 0.012 | 0.876 | 0.910 | 0.680 |
| Isolation Forest (normalité) | — | 0.834 | 0.879 | 0.516 |

F1 : moyenne ± écart-type sur 3 graines (régression logistique : 1 graine). AUC 35–42 / 43–49 : graine 42. Isolation Forest : sans étiquettes, pas de seuil donc pas de F1 ; score de normalité (sens choisi sur la validation). XGBoost : AUC par période non calculée dans le notebook.
