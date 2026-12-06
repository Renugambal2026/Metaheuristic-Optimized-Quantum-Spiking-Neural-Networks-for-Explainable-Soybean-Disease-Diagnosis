import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, json, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import stats
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score,
                             matthews_corrcoef, roc_auc_score, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize
from core import load_soybean, encode, LB, UB, HP_NAMES, DEFAULT_HP

plt.rcParams.update({"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 18, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 15, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
FIG = os.path.join(ROOT, "results", "figures") + os.sep; os.makedirs(FIG, exist_ok=True)
HYB = ["FLO-QSNN", "APO-QSNN", "SSMO-QSNN"]
ALL = HYB + ["RS-QSNN", "Default-QSNN", "MLP", "SVM-RBF", "Random Forest"]
COL = {"FLO-QSNN": "#1f5fa8", "APO-QSNN": "#d1495b", "SSMO-QSNN": "#2a9d55", "RS-QSNN": "#8c8c8c",
       "Default-QSNN": "#b8b8b8", "MLP": "#e3a33b", "SVM-RBF": "#9467bd", "Random Forest": "#6b4f2c"}
names, attrs, rows = load_soybean(); X, y, cols, CLASSES = encode(attrs, rows); K = len(CLASSES)
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "run*.pkl")))]
NR = len(R); print("runs", NR)
def save(name): plt.tight_layout(); plt.savefig(FIG + name, dpi=200, bbox_inches="tight"); plt.close()
T = {}

# ---------------------------------------------------------------- Table 1 + Fig 1-3 (data)
Rw = np.array(rows, dtype=object); feat = attrs[:-1]
miss = np.array([(Rw[:, j] == "?").mean() * 100 for j in range(len(feat))])
counts = np.bincount(y, minlength=K)
T["t1"] = dict(summary=[["Source", "UCI Machine Learning Repository, Soybean (Large); training (307) and test (376) files combined"],
                         ["Instances", str(len(y))], ["Input attributes", f"{len(feat)} nominal (ordered and unordered)"],
                         ["Classes", f"{K} diseases / injuries"],
                         ["Instances with ≥1 missing value", f"{int((Rw[:, :-1] == '?').any(1).sum())} ({(Rw[:, :-1] == '?').any(1).mean()*100:.1f}%)"],
                         ["Missing cells", f"{int((Rw[:, :-1] == '?').sum())} of {Rw[:, :-1].size} ({(Rw[:, :-1] == '?').mean()*100:.2f}%)"],
                         ["Encoded input dimension", f"{X.shape[1]} binary indicators (one-hot + explicit 'missing' level)"],
                         ["Class imbalance ratio (max/min)", f"{counts.max()/counts.min():.1f} ({counts.max()} / {counts.min()})"]],
               classes=[[c, int(n), f"{n/len(y)*100:.1f}"] for c, n in zip(CLASSES, counts)])

o = np.argsort(counts)
plt.figure(figsize=(11, 9)); plt.barh(np.array(CLASSES)[o], counts[o], color="#1f5fa8")
for i, v in enumerate(counts[o]): plt.text(v + 1, i, str(v), va="center", fontsize=14)
plt.xlabel("Number of instances"); plt.title("Class distribution of the Soybean (Large) dataset"); save("fig01_class_distribution.png")

o = np.argsort(miss)[::-1]
plt.figure(figsize=(14, 7)); plt.bar(np.array([f[0] for f in feat])[o], miss[o], color="#d1495b")
plt.xticks(rotation=75, ha="right", fontsize=15); plt.ylabel("Missing values (%)"); plt.title("Missing-value rate per attribute"); save("fig02_missing_values.png")

def cramers_v(a, b):
    ct = np.array([[np.sum((a == u) & (b == v)) for v in np.unique(b)] for u in np.unique(a)])
    chi2 = stats.chi2_contingency(ct, correction=False)[0]; n = ct.sum(); r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))
cv = np.array([cramers_v(Rw[:, j], Rw[:, -1]) for j in range(len(feat))]); o = np.argsort(cv)[::-1][:20]
plt.figure(figsize=(11, 9)); plt.barh(np.array([f[0] for f in feat])[o][::-1], cv[o][::-1], color="#2a9d55")
plt.xlabel("Cramér's V with disease class"); plt.title("Top-20 attribute–class associations"); save("fig03_cramers_v.png")
T["cramer_top"] = [[feat[j][0], round(float(cv[j]), 3)] for j in o[:5]]

# ---------------------------------------------------------------- Fig 4 framework schematic
fig, ax = plt.subplots(figsize=(16, 8)); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 8)
def box(x, yy, w, h, txt, c):
    ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle="round,pad=0.1", fc=c, ec="black", lw=1.5))
    ax.text(x + w / 2, yy + h / 2, txt, ha="center", va="center", fontsize=15)
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, lw=2))
box(0.2, 5.2, 2.6, 1.8, "Soybean (Large)\n683 × 35 nominal\n19 classes", "#e8eef7")
box(3.5, 5.2, 2.6, 1.8, "One-hot +\nmissing indicator\n(133 inputs)", "#e8eef7")
box(6.8, 5.2, 2.6, 1.8, "Rate coding\nBernoulli spikes\nover T steps", "#fdecef")
box(10.1, 5.2, 2.7, 1.8, "Quantum spiking layer\nI = sin²(θ·x + γU)\nLIF neurons", "#fdecef")
box(13.4, 5.2, 2.4, 1.8, "LIF readout\n19 outputs\nmean membrane", "#fdecef")
for a, b in [(2.8, 3.5), (6.1, 6.8), (9.4, 10.1), (12.8, 13.4)]: arr(a + .1, 6.1, b - .1, 6.1)
box(5.0, 1.0, 6.0, 2.2, "Metaheuristic tuner: FLO / APO / SSMO\nsearches (N_h, T, V_th, β, lr, wd)\nfitness = (1 − macro-F1) + 0.1·CE (inner val.)", "#e7f5ec")
box(12.0, 1.2, 3.8, 1.8, "Retrain best config\non outer-train;\nevaluate on outer-test", "#fff4dc")
arr(8.0, 3.3, 11.3, 5.1); arr(11.5, 5.1, 8.6, 3.3); arr(11.1, 2.1, 11.9, 2.1)
ax.text(10.6, 4.3, "candidate\nhyper-parameters", fontsize=13, ha="center"); ax.text(8.6, 4.3, "validation\nfitness", fontsize=13, ha="center")
ax.set_title("Proposed metaheuristic-optimised QSNN framework", fontsize=20); save("fig04_framework.png")

# ---------------------------------------------------------------- Table 2 settings
T["t2"] = [[HP_NAMES[i], f"[{LB[i]:g}, {UB[i]:g}]", {0: "64", 1: "8", 2: "1.0", 3: "0.9", 4: "-2 (0.01)", 5: "-4 (1e-4)"}[i]] for i in range(6)]
T["t2b"] = [["Population size", "10 (all optimisers)"], ["Budget", "60 fitness evaluations per optimiser per run"],
            ["Fitness (minimised)", "(1 − macro-F1) + 0.1 × cross-entropy on inner validation split (25% of outer-train)"],
            ["Training (tuning and final)", "30 epochs, mini-batch 64, Adam; identical fidelity in both stages"],
            ["FLO", "Phase 1 hunting (I ∈ {1,2}); phase 2 retreat with step (ub−lb)/t; greedy selection"],
            ["APO", "pf_max = 0.1; autotroph/heterotroph foraging, dormancy, reproduction; np = 1"],
            ["SSMO", "C_f = 2; Lévy migration (β = 1.5) + dynamic soaring; spiral pursuit dive (b = 1)"],
            ["Outer protocol", "10 stratified 70/30 splits (seeds 100–109); identical splits for all methods"]]

# ---------------------------------------------------------------- Fig 5 convergence
plt.figure(figsize=(11, 7))
for m in HYB + ["RS-QSNN"]:
    H = np.array([np.array(r["methods"][m]["conv"][:60]) for r in R]); mu, sd = H.mean(0), H.std(0)
    fe = np.arange(1, H.shape[1] + 1); plt.plot(fe, mu, lw=3, color=COL[m], label=m, ls="--" if m == "RS-QSNN" else "-")
    plt.fill_between(fe, mu - sd, mu + sd, color=COL[m], alpha=.12)
plt.xlabel("Fitness evaluations"); plt.ylabel("Best fitness\n(1 − macro-F1 + 0.1·CE)"); plt.title("Convergence (mean ± SD, 10 runs)")
plt.legend(loc="upper right"); plt.yscale("log"); save("fig05_convergence.png")

# ---------------------------------------------------------------- Fig 6 diversity
plt.figure(figsize=(11, 7))
for m in HYB:
    D = [r["methods"][m]["div"] for r in R]; L = min(map(len, D)); D = np.array([d[:L] for d in D])
    plt.plot(np.arange(1, L + 1), D.mean(0), "o-", lw=3, ms=9, color=COL[m], label=m)
    plt.fill_between(np.arange(1, L + 1), D.mean(0) - D.std(0), D.mean(0) + D.std(0), color=COL[m], alpha=.12)
plt.xlabel("Iteration"); plt.ylabel("Population diversity\n(normalised mean distance)"); plt.title("Exploration–exploitation behaviour")
plt.legend(); save("fig06_diversity.png")

# ---------------------------------------------------------------- Table 3 + Fig 7 hyper-parameters
keys = ["n_hidden", "T", "vth", "beta", "lr", "wd"]
T["t3"] = []
for m in HYB + ["RS-QSNN"]:
    hp = [r["methods"][m]["hp"] for r in R]
    row = [m]
    for k in keys:
        v = np.array([h[k] for h in hp])
        row.append(f"{v.mean():.1f} ± {v.std():.1f}" if k in ("n_hidden", "T") else
                   (f"{v.mean():.3f} ± {v.std():.3f}" if k in ("vth", "beta") else f"{np.exp(np.log(v).mean()):.1e}"))
    row.append(f"{np.mean([r['methods'][m]['best_fit'] for r in R]):.4f}")
    row.append(f"{np.mean([r['methods'][m]['tune_time'] for r in R]):.0f}")
    T["t3"].append(row)
fig, axs = plt.subplots(2, 3, figsize=(17, 10))
for i, ax in enumerate(axs.flat):
    for j, m in enumerate(HYB):
        v = np.array([r["methods"][m]["best_vec"][i] for r in R])
        ax.scatter(np.full(len(v), j) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=110, color=COL[m], alpha=.8, edgecolor="k")
        ax.hlines(v.mean(), j - .3, j + .3, color="k", lw=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["FLO", "APO", "SSMO"]); ax.set_ylim(LB[i], UB[i]); ax.set_title(HP_NAMES[i], fontsize=17)
fig.suptitle("Optimised QSNN hyper-parameters across 10 runs (bar = mean)", fontsize=20); save("fig07_hyperparameters.png")

# ---------------------------------------------------------------- metrics, Table 4
def metrics(yt, p, pr):
    Yb = label_binarize(yt, classes=range(K)); present = Yb.sum(0) > 0
    return dict(Accuracy=accuracy_score(yt, p), Precision=precision_score(yt, p, average="macro", zero_division=0),
                Recall=recall_score(yt, p, average="macro", zero_division=0), F1=f1_score(yt, p, average="macro", zero_division=0),
                Kappa=cohen_kappa_score(yt, p), MCC=matthews_corrcoef(yt, p),
                AUC=roc_auc_score(Yb[:, present], pr[:, present], average="macro"))
M = {m: [metrics(r["yte"], r["methods"][m]["pred"], r["methods"][m]["prob"]) for r in R] for m in ALL}
MK = ["Accuracy", "Precision", "Recall", "F1", "Kappa", "MCC", "AUC"]
T["t4"] = [[m] + [f"{np.mean([d[k] for d in M[m]])*100:.2f} ± {np.std([d[k] for d in M[m]])*100:.2f}" for k in MK] for m in ALL]
T["means"] = {m: {k: float(np.mean([d[k] for d in M[m]])) for k in MK} for m in ALL}
T["f1runs"] = {m: [d["F1"] for d in M[m]] for m in ALL}
T["sds"] = {m: {k: float(np.std([d[k] for d in M[m]])) for k in MK} for m in ALL}

for key, fname, lab in [("Accuracy", "fig08_accuracy_boxplot.png", "Test accuracy (%)"), ("F1", "fig09_f1_boxplot.png", "Test macro-F1 (%)")]:
    plt.figure(figsize=(15, 7.5)); data = [[d[key] * 100 for d in M[m]] for m in ALL]
    bp = plt.boxplot(data, patch_artist=True, widths=.6, medianprops=dict(color="k", lw=2.5))
    for b, m in zip(bp["boxes"], ALL): b.set_facecolor(COL[m]); b.set_alpha(.8)
    for i, d in enumerate(data): plt.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-.15, .15, len(d)), d, s=35, color="k", zorder=3)
    plt.xticks(range(1, len(ALL) + 1), [m.replace("-QSNN", "\n-QSNN").replace("Random Forest", "Random\nForest") for m in ALL])
    plt.ylabel(lab); plt.title(f"{lab.split(' (')[0]} over 10 independent runs"); save(fname)

# ---------------------------------------------------------------- Fig 10 confusion
fig, axs = plt.subplots(2, 2, figsize=(20, 19))
for ax, m in zip(axs.flat[:3], HYB):
    cm = sum(confusion_matrix(r["yte"], r["methods"][m]["pred"], labels=range(K)) for r in R).astype(float)
    cmn = cm / cm.sum(1, keepdims=True); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K)); ax.set_yticks(range(K)); ax.set_xticklabels(range(1, K + 1), fontsize=13); ax.set_yticklabels(range(1, K + 1), fontsize=13)
    for i in range(K):
        for j in range(K):
            if cmn[i, j] >= .05: ax.text(j, i, f"{cmn[i,j]:.2f}"[1:] if cmn[i, j] < 1 else "1", ha="center", va="center", fontsize=10, color="white" if cmn[i, j] > .5 else "black")
    ax.set_title(m, fontsize=22); ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.spines[:].set_visible(True)
ax = axs[1, 1]; ax.axis("off")
ax.text(0.02, 0.98, "Class key", fontsize=19, weight="bold", va="top", transform=ax.transAxes)
for i, c in enumerate(CLASSES): ax.text(0.04, 0.92 - i * 0.047, f"{i+1:>2}  {c}", fontsize=16, va="top", transform=ax.transAxes)
fig.colorbar(im, ax=axs[:, :], fraction=.025, pad=.02); fig.suptitle("Row-normalised confusion matrices pooled over 10 test sets", fontsize=24, y=.93)
plt.savefig(FIG + "fig10_confusion_matrices.png", dpi=170, bbox_inches="tight"); plt.close()

# ---------------------------------------------------------------- Fig 11 per-class F1
plt.figure(figsize=(18, 8)); w = .27
pcf = {m: np.mean([f1_score(r["yte"], r["methods"][m]["pred"], labels=range(K), average=None, zero_division=0) for r in R], 0) for m in HYB}
for i, m in enumerate(HYB): plt.bar(np.arange(K) + (i - 1) * w, pcf[m], w, color=COL[m], label=m)
plt.xticks(range(K), CLASSES, rotation=70, ha="right", fontsize=15); plt.ylabel("Mean F1-score"); plt.ylim(0, 1.08)
plt.title("Per-class F1-score (mean of 10 runs)"); plt.legend(ncol=3, loc="lower left"); save("fig11_per_class_f1.png")
T["perclass"] = {m: pcf[m].tolist() for m in HYB}

# ---------------------------------------------------------------- Fig 12 ROC (micro)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 8))
for m in HYB:
    yt = np.concatenate([r["yte"] for r in R]); pr = np.concatenate([r["methods"][m]["prob"] for r in R])
    Yb = label_binarize(yt, classes=range(K)); fpr, tpr, _ = roc_curve(Yb.ravel(), pr.ravel())
    for a in (a1, a2): a.plot(fpr, tpr, lw=3, color=COL[m], label=f"{m} (micro-AUC = {auc(fpr, tpr):.4f})")
for a in (a1, a2): a.plot([0, 1], [0, 1], "k:", lw=1.5); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
a1.set_title("Micro-averaged ROC (pooled runs)"); a1.legend(loc="lower right", fontsize=14)
a2.set_xlim(0, .1); a2.set_ylim(.85, 1.0); a2.set_title("Zoom: FPR ≤ 0.10"); save("fig12_roc.png")

# ---------------------------------------------------------------- Fig 13 learning curves
fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 7.5))
for m in HYB:
    L = np.array([[h["train_loss"] for h in r["methods"][m]["hist"]] for r in R]); V = np.array([[h["val_loss"] for h in r["methods"][m]["hist"]] for r in R])
    A = np.array([[h["val_acc"] for h in r["methods"][m]["hist"]] for r in R]); ep = np.arange(1, L.shape[1] + 1)
    a1.plot(ep, L.mean(0), lw=3, color=COL[m], label=f"{m} train"); a1.plot(ep, V.mean(0), lw=3, ls="--", color=COL[m], label=f"{m} test")
    a2.plot(ep, A.mean(0) * 100, lw=3, color=COL[m], label=m); a2.fill_between(ep, (A.mean(0) - A.std(0)) * 100, (A.mean(0) + A.std(0)) * 100, color=COL[m], alpha=.12)
a1.set_xlabel("Epoch"); a1.set_ylabel("Cross-entropy loss"); a1.set_title("Loss of the final models"); a1.legend(fontsize=12); a1.set_yscale("log")
a2.set_xlabel("Epoch"); a2.set_ylabel("Test accuracy (%)"); a2.set_title("Accuracy during training (mean ± SD)"); a2.set_ylim(40, 100); a2.legend(loc="lower right")
save("fig13_learning_curves.png")

# ---------------------------------------------------------------- Fig 14 spike raster
r0 = R[0]; fig, axs = plt.subplots(2, 3, figsize=(20, 11), gridspec_kw=dict(height_ratios=[2, 1]))
for j, m in enumerate(HYB):
    ras = r0["methods"][m]["raster"]; n, Tt, H = ras.shape; ax = axs[0, j]
    for s in range(min(n, 10)):
        tt, hh = np.nonzero(ras[s]); ax.scatter(s * Tt + tt, hh, s=6, color=COL[m], marker="|")
    ax.set_xlabel("Time step (10 samples concatenated)"); ax.set_ylabel("Hidden neuron"); ax.set_title(f"{m}\nN_h={H}, T={Tt}", fontsize=17)
    fr = ras.mean((0, 1)); axs[1, j].hist(fr, bins=20, color=COL[m], edgecolor="k"); axs[1, j].set_xlabel("Firing rate (spikes/step)"); axs[1, j].set_ylabel("Neurons")
fig.suptitle("Hidden-layer spiking activity (run 1, first test samples)", fontsize=22); save("fig14_spike_activity.png")

# ---------------------------------------------------------------- Fig 15 cost, Table 5 stats
QS = HYB + ["RS-QSNN", "Default-QSNN"]
fig, axs = plt.subplots(1, 3, figsize=(19, 7.5))
for ax, key, lab in zip(axs, ["tune_time", "spikes_hidden", "infer_ms"], ["Tuning time (s)", "Hidden spikes per sample", "Inference time (ms/sample)"]):
    ms = HYB + ["RS-QSNN"] if key == "tune_time" else QS
    v = [[r["methods"][m][key] for r in R] for m in ms]
    ax.bar(range(len(ms)), np.mean(v, 1), yerr=np.std(v, 1), capsize=8, color=[COL[m] for m in ms], edgecolor="k")
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([m.replace("-QSNN", "") for m in ms], rotation=30); ax.set_ylabel(lab); ax.set_title(lab)
fig.suptitle("Computational and energy-proxy cost (mean ± SD, 10 runs)", fontsize=22); save("fig15_cost.png")
T["cost"] = [[m, f"{np.mean([r['methods'][m]['tune_time'] for r in R]):.0f}", f"{np.mean([r['methods'][m]['train_time'] for r in R]):.1f}",
              f"{np.mean([r['methods'][m]['infer_ms'] for r in R]):.3f}",
              f"{np.mean([r['methods'][m]['spikes_hidden'] for r in R]):.0f}", f"{np.mean([r['methods'][m]['synops'] for r in R]):.0f}"] for m in QS]

F1m = np.array([[d["F1"] for d in M[m]] for m in QS])
fr = stats.friedmanchisquare(*F1m); ranks = stats.rankdata(-F1m, axis=0).mean(1)
pairs = [(a, b) for i, a in enumerate(QS) for b in QS[i + 1:] if a in HYB]
raw = []
for a, b in pairs:
    da, db = F1m[QS.index(a)], F1m[QS.index(b)]
    try: p = stats.wilcoxon(da, db, zero_method="zsplit").pvalue
    except ValueError: p = 1.0
    raw.append(p)
order = np.argsort(raw); holm = np.empty(len(raw)); run = 0
for k, i in enumerate(order): run = max(run, min(1, raw[i] * (len(raw) - k))); holm[i] = run
T["t5_rank"] = [[m, f"{ranks[i]:.2f}"] for i, m in enumerate(QS)]
T["t5_friedman"] = [f"{fr.statistic:.3f}", f"{fr.pvalue:.4f}"]
T["t5_pairs"] = [[f"{a} vs {b}", f"{(F1m[QS.index(a)]-F1m[QS.index(b)]).mean()*100:+.2f}", f"{raw[i]:.4f}", f"{holm[i]:.4f}", "Yes" if holm[i] < .05 else "No"] for i, (a, b) in enumerate(pairs)]
json.dump(T, open(os.path.join(ROOT, "results", "tables.json"), "w"), indent=1, default=float)
for k in ["t3", "t4", "t5_rank", "t5_friedman", "t5_pairs", "cost", "cramer_top"]: print(k, json.dumps(T[k], default=float))
