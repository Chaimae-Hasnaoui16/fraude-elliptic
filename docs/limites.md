# Limites du projet

Chaque limite renvoie au fichier qui contient les chiffres correspondants. Ce document sera complété à chaque étape.

## Reproductibilité

1. **La tolérance de 0,002 sur la régression logistique a été fixée après coup.** Le Random Forest est reproduit au bit près (`results/verif_reference.json`). La régression logistique, non : la v2 donne un seuil de 0,9625 et une AUC de 0,854, contre 0,9627 et 0,853 dans le notebook. Le diagnostic (`src/diag_logreg.py`) montre que son résultat dépend du nombre de threads de calcul. J'ai alors remplacé la comparaison stricte par une tolérance de 0,002 sur les chiffres affichés. **Cette tolérance a été choisie après avoir vu l'écart, pas avant.** Elle se justifie par la cause identifiée, mais elle n'était pas un critère fixé à l'avance.
2. **Le seuil de la régression logistique se trouve vers 0,96, tout en haut de l'échelle des scores.** De petits écarts numériques y suffisent à le déplacer. Sur 1 thread, le F1 vaut 0,326 au lieu de 0,322. La régression logistique ne sert que de référence secondaire.

## Diagnostic de la dérive (jour 2)

3. **La validation adversariale globale est saturée** (AUC de 0,99 à 1,0, `results/diagnostic_derive.json`). En excluant la validation (pas 31–34), on crée un trou de 4 pas entre les deux périodes comparées, ce qui facilite la séparation. Ce chiffre n'est pas directement comparable à celui de l'ancien `explore.py`, dont la frontière était au pas 34.
4. **La distance entre profils additionne 165 variables très redondantes.** Une même dérive peut donc être comptée plusieurs fois.

## Signaux de dérive sans étiquettes (jour 3)

5. **Seulement 15 pas de test, dont 7 dégradés.** Les résultats par signal (vraies alertes, fausses alertes, chutes ratées) décrivent ce qui s'est passé. Ils ne permettent pas d'estimer un taux d'erreur général d'un signal.
6. **La règle d'alarme (moyenne ± 3 écarts-types sur les pas 1–34) est simple, mais elle est mal adaptée aux signaux qui varient beaucoup ou qui ont une tendance pendant la période de référence.** Pour le taux d'alertes et le score moyen, le seuil bas est négatif, donc impossible à atteindre. Je ne l'ai pas changée après avoir vu le test. Le contrôle « tricheur » (`results/jour3_borne_superieure.csv`), qui choisit le meilleur seuil sur le test, montre que changer de règle n'aurait pas suffi : aucun signal sans étiquettes ne sépare bien les pas dégradés.
7. **La validation (pas 31–34) fait partie de la période de référence des seuils.** Comme elle dérive déjà, sans perte de performance, elle relève les seuils (par exemple celui du PSI). C'est un choix assumé : on n'utilise jamais le test, mais cela rend les alarmes moins sensibles.
8. **Les scores des transactions étiquetées des pas 1–30 sont « hors échantillon ».** Ils sont produits par des RF entraînés sans leur pas (validation croisée groupée par pas), donc légèrement différents du RF final.
9. **L'AUC adversariale par pas est calculée sur des échantillons** (10 000 transactions du train, jusqu'à 5 000 du pas t). Sa valeur varie de l'ordre de 10⁻¹⁶ d'une exécution à l'autre (calcul parallèle), sans effet sur les alarmes.
10. **Le diagnostic « seuls les illicites changent au pas 43 » utilise les étiquettes** et suppose de connaître la date de la rupture. Il explique l'échec des signaux, mais il ne peut pas servir d'alarme.
11. **Les intervalles de confiance « par blocs de pas » reposent sur 7 ou 8 pas par période.** Ils sont donc grossiers, mais plus honnêtes que le bootstrap par transaction, qui suppose des transactions indépendantes.

## Remèdes (jour 4)

12. **« Retard 0 » suppose que les étiquettes d'un pas sont connues dès le pas suivant**, soit environ deux semaines. En pratique, l'étiquetage des fraudes peut prendre beaucoup plus longtemps. Or dès 2 pas de retard, le gain du réentraînement disparaît presque entièrement.
13. **Le meilleur remède (seuil recalculé, version corrigée) a un intervalle de confiance très large** (0,118 à 0,822 sur les pas 43–49). Son gain repose surtout sur les pas 48 et 49. Avec 7 pas après la rupture, on ne peut pas affirmer qu'il ferait aussi bien sur une autre rupture.
14. **Le seuil fixe de 0,31 vient du RF de référence (300 arbres)**, mais il est appliqué à des RF de 100 arbres, comme dans le notebook. Cela **peut** avantager le seuil recalculé, qui est réglé sur les modèles qu'il utilise. Je ne l'ai pas mesuré.
15. **Plusieurs écarts sont à la limite de la significativité** : la fenêtre glissante contre l'historique complet, et le réentraînement sur alarme contre le réentraînement systématique. Le seuil recalculé corrigé contre sa version d'origine ne l'est pas (IC de −0,006 à 0,531). Avec 7 à 8 pas par période, le bootstrap par blocs est grossier.
16. **La taille de la fenêtre glissante (10 pas) a été fixée avant les résultats, mais une seule taille a été testée.**
17. **Seuls les écarts listés dans `results/jour4_ecarts_politiques.csv` ont un intervalle de confiance.** Par exemple, l'effet du seuil recalculé avec 2 pas de retard (0,190 contre 0,032) n'a pas été testé.
