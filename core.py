"""Core: data loading, quantum-inspired spiking neural network (QSNN), metaheuristics (FLO, APO, SSMO, RS)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
ARFF = os.path.join(ROOT, "data", "soybean.arff")

# ----------------------------------------------------------------------------- data
def load_soybean(path=ARFF):
    attrs, rows, in_data = [], [], False
    for line in open(path):
        s = line.strip()
        if not s or s.startswith('%'):
            continue
        if s.lower().startswith('@attribute'):
            name = s.split()[1]
            levels = s[s.index('{') + 1:s.rindex('}')]
            attrs.append((name, [v.strip() for v in levels.split(',')]))
        elif s.lower().startswith('@data'):
            in_data = True
        elif in_data:
            rows.append([v.strip() for v in s.split(',')])
    names = [a[0] for a in attrs]
    return names, attrs, rows

def encode(attrs, rows):
    """One-hot encode each nominal attribute, with '?' (missing) kept as its own explicit category."""
    feat_attrs = attrs[:-1]
    classes = attrs[-1][1]
    cols, Xcols = [], []
    R = np.array(rows, dtype=object)
    for j, (name, levels) in enumerate(feat_attrs):
        for lv in levels + ['?']:
            Xcols.append((R[:, j] == lv).astype(np.float32))
            cols.append(f"{name}={lv}")
    X = np.stack(Xcols, 1)
    keep = X.sum(0) > 0                     # drop never-observed indicator columns
    X = X[:, keep]; cols = [c for c, k in zip(cols, keep) if k]
    y = np.array([classes.index(v) for v in R[:, -1]])
    return X, y, cols, classes

# ----------------------------------------------------------------------------- QSNN
class SpikeFn(torch.autograd.Function):
    """Heaviside spike with fast-sigmoid surrogate gradient."""
    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u); return (u > 0).float()
    @staticmethod
    def backward(ctx, g):
        (u,) = ctx.saved_tensors; return g / (1 + 10 * u.abs()) ** 2
spike = SpikeFn.apply

class QSNN(nn.Module):
    """Quantum-inspired spiking network.
    Layer 1 (quantum spiking layer): each hidden neuron is a qubit prepared by RY(2*phi) with
    phi = theta . x_t + b ; the measured |1> probability sin^2(phi) drives a LIF membrane.
    A second rotation of learnable phase gamma provides interference: I = sin^2(phi + gamma*U_prev).
    Layer 2: LIF readout; the class score is the time-averaged output membrane."""
    def __init__(self, d_in, n_hidden, n_out, T=8, vth=1.0, beta=0.9, p_in=0.9):
        super().__init__()
        self.theta = nn.Linear(d_in, n_hidden)
        self.gamma = nn.Parameter(torch.zeros(n_hidden))
        self.fc2 = nn.Linear(n_hidden, n_out)
        nn.init.uniform_(self.theta.weight, -0.5, 0.5)
        self.T, self.vth, self.beta, self.p_in = int(T), float(vth), float(beta), p_in

    def forward(self, x, record=False):
        B = x.shape[0]
        u1 = torch.zeros(B, self.theta.out_features); u2 = torch.zeros(B, self.fc2.out_features)
        out_mem, s1_sum, s2_sum, raster = 0, 0, 0, []
        for t in range(self.T):
            xt = torch.bernoulli(x * self.p_in) if self.training else x * self.p_in   # rate-coded input spikes
            phi = self.theta(xt) + self.gamma * u1.detach()
            I1 = torch.sin(phi) ** 2                                                # Born-rule measurement probability
            u1 = self.beta * u1 + I1
            s1 = spike(u1 - self.vth); u1 = u1 - s1 * self.vth                      # soft reset
            u2 = self.beta * u2 + self.fc2(s1)
            s2 = spike(u2 - self.vth); u2 = u2 - s2 * self.vth
            out_mem = out_mem + u2 + s2 * self.vth
            s1_sum = s1_sum + s1; s2_sum = s2_sum + s2
            if record: raster.append(s1.detach())
        logits = out_mem / self.T
        if record:
            return logits, s1_sum, s2_sum, torch.stack(raster, 1)
        return logits, s1_sum, s2_sum

# search space: [n_hidden, T, vth, beta, log10 lr, log10 wd]
LB = np.array([16, 4, 0.2, 0.50, -3.0, -6.0])
UB = np.array([128, 16, 1.5, 0.99, -1.5, -2.0])
HP_NAMES = ["Hidden neurons (N_h)", "Time steps (T)", "Firing threshold (V_th)", "Leak factor (beta)",
            "log10 learning rate", "log10 weight decay"]

def decode(v):
    v = np.clip(v, LB, UB)
    return dict(n_hidden=int(round(v[0])), T=int(round(v[1])), vth=float(v[2]), beta=float(v[3]),
                lr=float(10 ** v[4]), wd=float(10 ** v[5]))

DEFAULT_HP = dict(n_hidden=64, T=8, vth=1.0, beta=0.9, lr=1e-2, wd=1e-4)

def train_qsnn(Xtr, ytr, hp, n_classes, epochs=40, bs=64, seed=0, Xva=None, yva=None, log=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = QSNN(Xtr.shape[1], hp['n_hidden'], n_classes, hp['T'], hp['vth'], hp['beta'])
    opt = torch.optim.Adam(m.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    hist = []
    for ep in range(epochs):
        m.train(); idx = rng.permutation(len(Xt)); tot = 0
        for k in range(0, len(idx), bs):
            b = idx[k:k + bs]
            logits, _, _ = m(Xt[b]); loss = F.cross_entropy(logits, yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if log:
            row = dict(epoch=ep + 1, train_loss=tot / len(Xt), train_acc=acc_of(m, Xtr, ytr))
            if Xva is not None:
                m.eval()
                with torch.no_grad():
                    lv, _, _ = m(torch.tensor(Xva))
                row['val_loss'] = F.cross_entropy(lv, torch.tensor(yva)).item(); row['val_acc'] = acc_of(m, Xva, yva)
            hist.append(row)
    return (m, hist) if log else m

def predict(m, X):
    m.eval()
    with torch.no_grad():
        logits, s1, s2 = m(torch.tensor(X))
    return F.softmax(logits, 1).numpy(), s1.sum(1).numpy(), s2.sum(1).numpy()

def acc_of(m, X, y):
    p, _, _ = predict(m, X); return float((p.argmax(1) == y).mean())

# ----------------------------------------------------------------------------- metaheuristics
# All minimise f(v) over box [LB, UB]; equal budget in function evaluations (FEs).
def _clip(x): return np.clip(x, LB, UB)

def run_rs(f, pop, fes, rng):
    hist, best, bx = [], np.inf, None
    for _ in range(fes):
        x = LB + rng.random(len(LB)) * (UB - LB); v = f(x)
        if v < best: best, bx = v, x
        hist.append(best)
    return bx, best, hist, None

def run_flo(f, pop, fes, rng):
    """Frilled Lizard Optimization: phase 1 hunting (move toward a better member), phase 2 retreat to tree (local)."""
    d = len(LB); X = LB + rng.random((pop, d)) * (UB - LB); fit = np.array([f(x) for x in X])
    hist = list(np.minimum.accumulate(fit)); used = pop; t = 0; div = []
    while used < fes:
        t += 1
        for i in range(pop):
            if used >= fes: break
            better = np.where(fit < fit[i])[0]
            SP = X[rng.choice(better)] if len(better) else X[fit.argmin()]
            I = rng.integers(1, 3)
            xn = _clip(X[i] + rng.random(d) * (SP - I * X[i])); fn = f(xn); used += 1
            if fn < fit[i]: X[i], fit[i] = xn, fn
            hist.append(min(hist[-1], fit.min()))
            if used >= fes: break
            xn = _clip(X[i] + (1 - 2 * rng.random(d)) * (UB - LB) / t); fn = f(xn); used += 1
            if fn < fit[i]: X[i], fit[i] = xn, fn
            hist.append(min(hist[-1], fit.min()))
        div.append(_diversity(X))
    return X[fit.argmin()], fit.min(), hist, div

def run_apo(f, pop, fes, rng, pf_max=0.1, npairs=1):
    """Artificial Protozoa Optimizer: autotrophic / heterotrophic foraging, dormancy and reproduction."""
    d = len(LB); X = LB + rng.random((pop, d)) * (UB - LB); fit = np.array([f(x) for x in X])
    hist = list(np.minimum.accumulate(fit)); used = pop
    maxit = max(1, (fes - pop) // pop); div = []
    for it in range(1, maxit + 1):
        order = np.argsort(fit); X, fit = X[order], fit[order]
        pf = pf_max * rng.random(); dr_idx = set(rng.choice(pop, int(np.ceil(pop * pf)), replace=False))
        Xn = X.copy()
        for i in range(pop):
            if i in dr_idx:                                      # dormancy or reproduction
                if rng.random() < 0.5:
                    Xn[i] = LB + rng.random(d) * (UB - LB)
                else:
                    Mr = np.zeros(d); Mr[rng.choice(d, max(1, int(np.ceil(rng.random() * d))), replace=False)] = 1
                    Xn[i] = X[i] + (1 if rng.random() < .5 else -1) * rng.random() * (LB + rng.random(d) * (UB - LB)) * Mr
            else:                                                 # foraging
                ff = rng.random() * (1 + math.cos(it / maxit * math.pi))
                Mf = np.zeros(d); Mf[rng.choice(d, max(1, int(np.ceil(d * (i + 1) / pop))), replace=False)] = 1
                pah = 0.5 * (1 + math.cos(it / maxit * math.pi))
                km, kp = max(0, i - 1), min(pop - 1, i + 1)
                if rng.random() < pah:                            # autotroph: photosynthesis-driven drift
                    j = rng.integers(pop)
                    wa = math.exp(-abs(fit[km] / (fit[kp] + 1e-12)))
                    Xn[i] = X[i] + ff * (X[j] - X[i] + wa * (X[km] - X[kp]) / npairs) * Mf
                else:                                             # heterotroph: absorb nearby nutrients
                    imk, ipk = max(0, i - 1), min(pop - 1, i + 1)
                    wh = math.exp(-abs(fit[imk] / (fit[ipk] + 1e-12)))
                    xnear = (1 + (1 if rng.random() < .5 else -1) * rng.random(d) * (1 - it / maxit)) * X[i]
                    Xn[i] = X[i] + ff * (xnear - X[i] + wh * (X[imk] - X[ipk]) / npairs) * Mf
            Xn[i] = _clip(Xn[i])
        for i in range(pop):
            if used >= fes: break
            fn = f(Xn[i]); used += 1
            if fn < fit[i]: X[i], fit[i] = Xn[i], fn
            hist.append(min(hist[-1], fit.min()))
        div.append(_diversity(X))
        if used >= fes: break
    return X[fit.argmin()], fit.min(), hist, div

def _levy(d, rng, b=1.5):
    s = (math.gamma(1 + b) * math.sin(math.pi * b / 2) / (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)
    return rng.normal(0, s, d) / np.abs(rng.normal(0, 1, d)) ** (1 / b)

def run_ssmo(f, pop, fes, rng, Cf=2.0):
    """Sooty Shearwater Migration Optimizer (implemented from the bird's behaviours):
    (i) trans-equatorial migration: Levy-flight flock movement toward the leader with a decaying
        collision-avoidance factor S_A = Cf*(1 - t/T);
    (ii) dynamic soaring: sinusoidal wind-gradient perturbation;
    (iii) pursuit diving: logarithmic spiral dive around the leader (exploitation).
    Migration probability decreases linearly over iterations."""
    d = len(LB); X = LB + rng.random((pop, d)) * (UB - LB); fit = np.array([f(x) for x in X])
    hist = list(np.minimum.accumulate(fit)); used = pop
    maxit = max(1, (fes - pop) // pop); div = []
    for it in range(1, maxit + 1):
        best = X[fit.argmin()].copy(); SA = Cf * (1 - it / maxit); pm = 1 - it / maxit
        for i in range(pop):
            if used >= fes: break
            if rng.random() < max(pm, 0.2):
                step = 0.05 * _levy(d, rng) * (UB - LB)
                soar = SA * np.sin(2 * np.pi * rng.random(d)) * (best - X[i])
                xn = X[i] + rng.random(d) * (best - SA * X[i] * 0 - X[i]) + soar + step
            else:
                l = rng.uniform(-1, 1, d); b = 1.0
                xn = best + np.abs(best - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l)
            xn = _clip(xn); fn = f(xn); used += 1
            if fn < fit[i]: X[i], fit[i] = xn, fn
            hist.append(min(hist[-1], fit.min()))
        div.append(_diversity(X))
        if used >= fes: break
    return X[fit.argmin()], fit.min(), hist, div

def _diversity(X):
    Z = (X - LB) / (UB - LB); return float(np.mean(np.linalg.norm(Z - Z.mean(0), axis=1)))

OPTIMIZERS = {"FLO-QSNN": run_flo, "APO-QSNN": run_apo, "SSMO-QSNN": run_ssmo, "RS-QSNN": run_rs}
