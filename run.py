"""Nested experiment: 10 outer stratified 70/30 splits; inside each, every optimiser tunes the QSNN
with an equal budget of 60 fitness evaluations on an inner 75/25 split; best configuration is retrained
on the full outer-training set and scored on the untouched outer test set."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, pickle, time, numpy as np
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from core import *

RES = os.path.join(ROOT, "results", "raw"); os.makedirs(RES, exist_ok=True)
POP, FES, TUNE_EP, FINAL_EP = 10, 60, 30, 30
X, y, COLS, CLASSES = encode(*load_soybean()[1:])
K = len(CLASSES)

def one_run(r):
    torch.set_num_threads(1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=100 + r)
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=200 + r)
    out = dict(run=r, yte=yte, methods={})
    def fitness(v):
        m = train_qsnn(Xa, ya, decode(v), K, epochs=TUNE_EP, bs=64, seed=r)
        p, _, _ = predict(m, Xv)
        ce = -np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-9, 1)))
        return (1 - f1_score(yv, p.argmax(1), average='macro')) + 0.1 * ce
    def final(name, hp, extra):
        t0 = time.time()
        m, hist = train_qsnn(Xtr, ytr, hp, K, epochs=FINAL_EP, bs=64, seed=r, Xva=Xte, yva=yte, log=True)
        ttrain = time.time() - t0
        t0 = time.time(); prob, s1, s2 = predict(m, Xte); tinf = (time.time() - t0) / len(Xte) * 1e3
        rec = dict(hp=hp, prob=prob, pred=prob.argmax(1), hist=hist, train_time=ttrain, infer_ms=tinf,
                   spikes_hidden=float(s1.mean()), spikes_out=float(s2.mean()),
                   synops=float(s1.mean() * K), **extra)
        if r == 0 and name in ("FLO-QSNN", "APO-QSNN", "SSMO-QSNN"):
            m.eval()
            with torch.no_grad():
                _, _, _, raster = m(torch.tensor(Xte[:40]), record=True)
            rec['raster'] = raster.numpy()
        out['methods'][name] = rec
    for k, (name, fn) in enumerate(OPTIMIZERS.items()):
        t0 = time.time()
        bx, bf, hist, div = fn(fitness, POP, FES, np.random.default_rng(1000 + 10 * r + k))
        final(name, decode(bx), dict(conv=hist, div=div, tune_time=time.time() - t0, best_fit=bf, best_vec=bx))
        print(f"run {r} {name} fit={bf:.4f} hp={decode(bx)}", flush=True)
    final("Default-QSNN", DEFAULT_HP, dict(tune_time=0.0))
    for name, clf in [("MLP", MLPClassifier((64,), max_iter=600, random_state=r)),
                      ("SVM-RBF", SVC(probability=True, random_state=r)),
                      ("Random Forest", RandomForestClassifier(300, random_state=r))]:
        t0 = time.time(); clf.fit(Xtr, ytr); tt = time.time() - t0
        t0 = time.time(); prob = clf.predict_proba(Xte); tinf = (time.time() - t0) / len(Xte) * 1e3
        out['methods'][name] = dict(prob=prob, pred=prob.argmax(1), train_time=tt, infer_ms=tinf, tune_time=0.0)
    pickle.dump(out, open(os.path.join(RES, f"run{r}.pkl"), "wb"))
    print(f"run {r} done", flush=True)
    return r

if __name__ == "__main__":
    runs = [int(a) for a in sys.argv[1:]] or list(range(10))
    with Pool(2) as p:
        p.map(one_run, runs, chunksize=1)
