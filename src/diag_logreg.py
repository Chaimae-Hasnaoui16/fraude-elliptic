"""Diagnostic de l'écart de la régression logistique avec le notebook (jour 2).

Usage (depuis src/) : python diag_logreg.py 100 1000      -> une ligne par valeur de max_iter
Sur 1 thread : définir OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 avant l'appel.
Montre que le résultat dépend du nombre de threads (ordre des additions dans lbfgs).
"""
import warnings, sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, precision_score, recall_score
from data import charger_prepare
df,X,_,_=charger_prepare(standardise=False); e=df.label>=0
m={p:(e&(df.partie==p)).values for p in ["train","val","test"]}
sc=StandardScaler().fit(X[m["train"]]); T=lambda p: sc.transform(X[m[p]]); Y=lambda p: df.label[m[p]].values
for it in [int(a) for a in sys.argv[1:]]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); lr=LogisticRegression(class_weight="balanced", max_iter=it).fit(T("train"),Y("train"))
    pv=lr.predict_proba(T("val"))[:,1]; P,R,S=precision_recall_curve(Y("val"),pv); f=2*P*R/(P+R+1e-9); s=S[f[:-1].argmax()]
    pt=lr.predict_proba(T("test"))[:,1]; pr=(pt>=s).astype(int); yt=Y("test")
    print(f"max_iter={it} n_iter={lr.n_iter_[0]} warn={[x.category.__name__ for x in w]} seuil={s:.4f} P={precision_score(yt,pr):.3f} R={recall_score(yt,pr):.3f} F1={f1_score(yt,pr):.3f} AUC={roc_auc_score(yt,pt):.3f}")
