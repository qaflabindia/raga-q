"""Can a quantum model beat the classical ones on raga classification - fairly?

Run from api/:  python -m bench.advantage [B|C ...]  -> bench/advantage_results.json

Rules (so any win would survive review)
  * same audio, features and 9 outer CV splits as bench/benchmark.py (conditions B, C)
  * every model family - quantum and classical - is tuned by 3-fold CV inside the
    training clips only; test clips never influence a choice
  * the headline compares the BEST quantum pipeline and the BEST classical pipeline,
    each chosen inside the training folds (AutoML vs AutoML), with a paired
    Wilcoxon test over splits and McNemar's test over pooled predictions
  * a few-shot curve (1-4 training clips per raga, 30 random draws, a-priori default
    settings for every model because there is too little data to tune)

Quantum families
  QK    fidelity kernel |<phi(x)|phi(y)>|^2  (angle map, CX/ZZ, 1-2 layers, bandwidth, C)
  PQK   projected quantum kernel: exp(-g * sum_q ||r_q(x) - r_q(y)||^2) on each qubit's
        Bloch vector r_q = (<X>, <Y>, <Z>)  (Huang et al., Nat. Commun. 2021)
  QKA   trainable quantum kernel: per-feature weights on the angles, fitted to maximise
        centred kernel-target alignment on the training clips (IBM's QKA idea)
  HYB   hybrid: a*K_quantum + (1-a)*K_rbf  (reported separately; not "pure quantum")
Classical families: random forest, extra trees, hist. gradient boosting, RBF SVM,
polynomial SVM, logistic regression, k-NN, cosine nearest-centroid.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.audio import parse_wav, swara_profile, to_angles
from app.classifier import _psd
from app.features import extract
from app.quantum.backends import simulate_statevector
from app.quantum.circuit import angle_feature_map
from app.synth import synth_raga, wav_bytes
from bench.benchmark import CLIPS_PER_RAGA, CONDITIONS, CV, SRUTIS

INNER = 3
OUT = Path(__file__).with_name("advantage_results.json")


# ---------------------------------------------------------------------------
# data: identical audio to benchmark.py (mono, v2 drone tonic)
# ---------------------------------------------------------------------------
def build(cfg):
    rng = np.random.default_rng(0)
    F = {"swara12": [], "swara24": [], "nyasa12": []}
    y = []
    for ri, raga in enumerate(cfg["ragas"]):
        for k in range(CLIPS_PER_RAGA):
            tonic = SRUTIS[k % len(SRUTIS)]
            sig = synth_raga(raga, cfg["seconds"] + 1, tonic_hz=tonic, seed=5000 + 97 * ri + k)
            if cfg["snr_db"] is not None:
                p = np.mean(sig ** 2)
                sig = sig + rng.normal(0, np.sqrt(p / 10 ** (cfg["snr_db"] / 10)), sig.shape)
                sig = (sig / np.abs(sig).max() * 0.9).astype(np.float32)
            x = parse_wav(wav_bytes(sig)).samples
            sp = swara_profile(x, tonic_hz=tonic if cfg["known_tonic"] else None)
            m = extract(x, tonic_hz=sp["tonic_hz"])
            F["swara12"].append(sp["profile"]); F["swara24"].append(sp["profile24"])
            F["nyasa12"].append(m["temporal"]["nyasa12"]); y.append(raga)
    F = {k: np.array(v) for k, v in F.items()}
    F["swara12+nyasa12"] = np.hstack([F["swara12"], F["nyasa12"]])
    return F, np.array(y)


FEATURE_SETS = ["swara12", "swara24", "swara12+nyasa12"]
QUBITS = {"swara12": 6, "swara24": 12, "swara12+nyasa12": 12}


# ---------------------------------------------------------------------------
# quantum states and kernels (exact state-vector simulation)
# ---------------------------------------------------------------------------
def states(X, nq, layers, ent, bw, w=None):
    A = [to_angles(x, bw) * (1 if w is None else w) for x in X]
    return np.array([simulate_statevector(angle_feature_map(a, nq, layers, ent)) for a in A])


def fidelity(S):
    return np.abs(S.conj() @ S.T) ** 2


PAULI = {"X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.array([[1, 0], [0, -1]], complex)}


def bloch(S, nq):
    """Per-qubit Bloch vectors (n_states x nq x 3) from state vectors."""
    out = np.zeros((len(S), nq, 3))
    for i, psi in enumerate(S):
        t = psi.reshape([2] * nq)
        for q in range(nq):
            m = np.moveaxis(t, q, 0).reshape(2, -1)
            rho = m @ m.conj().T
            out[i, q] = [np.real(np.trace(rho @ PAULI[p])) for p in "XYZ"]
    return out


def pqk(B, gamma):
    # gamma multiplies 1/median distance (same convention as the classical RBF);
    # an unscaled gamma makes the kernel near-diagonal at 6-12 qubits
    D = ((B[:, None] - B[None]) ** 2).sum((-1, -2))
    med = np.median(D[D > 0]) if np.any(D > 0) else 1.0
    return np.exp(-gamma * D / med)


def rbf(X, gmult):
    A = np.sqrt(np.clip(X, 0, 1))
    d2 = ((A[:, None] - A[None]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    return np.exp(-gmult * d2 / med)


def alignment(K, y):
    Y = (y[:, None] == y[None]).astype(float)
    n = len(y); H = np.eye(n) - 1.0 / n
    Kc, Yc = H @ K @ H, H @ Y @ H
    return float((Kc * Yc).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Yc) + 1e-12))


# ---------------------------------------------------------------------------
# generic precomputed-kernel SVM helpers
# ---------------------------------------------------------------------------
def svm_pred(K, y, tr, te, C):
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(_psd(K[np.ix_(tr, tr)]), y[tr])
    return clf.predict(K[np.ix_(te, tr)])


def inner_acc_kernel(K, y, tr, C):
    skf = StratifiedKFold(INNER, shuffle=True, random_state=1)
    return float(np.mean([accuracy_score(y[tr][b], svm_pred(K, y, tr[a], tr[b], C))
                          for a, b in skf.split(tr, y[tr])]))


def inner_acc_model(X, y, tr, make):
    skf = StratifiedKFold(INNER, shuffle=True, random_state=1)
    return float(np.mean([accuracy_score(y[tr][b], make().fit(X[tr][a], y[tr][a]).predict(X[tr][b]))
                          for a, b in skf.split(tr, y[tr])]))


CS = [0.3, 1, 3, 10, 30]


# ---------------------------------------------------------------------------
# candidate generators: each returns a list of (name, predict_fn(tr, te, C?), is_kernel)
# kernels are precomputed on all clips when they do not depend on labels (unsupervised).
# ---------------------------------------------------------------------------
def quantum_kernels(F):
    """Label-free quantum kernels (QK, PQK) for every feature set and setting."""
    out = {}
    for fs in FEATURE_SETS:
        nq = QUBITS[fs]
        for L, ent, bw in itertools.product([1, 2], ["cx", "zz"], [0.2, 0.3, 0.5, 0.8]):
            S = states(F[fs], nq, L, ent, bw)
            out[("QK", fs, L, ent, bw)] = fidelity(S)
            B = bloch(S, nq)
            for g in [0.25, 0.5, 1, 2, 4, 8]:
                out[("PQK", fs, L, ent, bw, g)] = pqk(B, g)
    return out


def classical_kernels(F):
    return {("RBF", fs, g): rbf(F[fs], g) for fs in FEATURE_SETS for g in [0.25, 0.5, 1, 2, 4, 8]}


def classical_models():
    ms = []
    for fs in FEATURE_SETS:
        for mf in ["sqrt", 0.3]:
            ms.append((("RF", fs, mf), fs, lambda mf=mf: RandomForestClassifier(300, max_features=mf, random_state=0, n_jobs=-1)))
            ms.append((("ET", fs, mf), fs, lambda mf=mf: ExtraTreesClassifier(300, max_features=mf, random_state=0, n_jobs=-1)))
        for lr in [0.05, 0.1]:
            ms.append((("HGB", fs, lr), fs, lambda lr=lr: HistGradientBoostingClassifier(learning_rate=lr, max_iter=200, min_samples_leaf=2, random_state=0)))
        for C in [0.1, 1, 10]:
            ms.append((("LR", fs, C), fs, lambda C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))))
        for d, C in itertools.product([2, 3], [1, 10]):
            ms.append((("POLY", fs, d, C), fs, lambda d=d, C=C: make_pipeline(StandardScaler(), SVC(kernel="poly", degree=d, C=C, class_weight="balanced"))))
        for k in [1, 3, 5]:
            ms.append((("KNN", fs, k), fs, lambda k=k: KNeighborsClassifier(k)))
        ms.append((("NC", fs), fs, lambda: NearestCosineCentroid()))
    return ms


class NearestCosineCentroid:
    def fit(self, X, y):
        X = np.sqrt(np.clip(X, 0, 1)); self.classes_ = np.unique(y)
        self.C_ = np.array([X[y == c].mean(0) for c in self.classes_])
        self.C_ /= np.linalg.norm(self.C_, axis=1, keepdims=True) + 1e-12
        return self

    def predict(self, X):
        X = np.sqrt(np.clip(X, 0, 1)); X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        return self.classes_[np.argmax(X @ self.C_.T, 1)]


# ---------------------------------------------------------------------------
# QKA: trainable per-feature weights, fitted on training clips only
# ---------------------------------------------------------------------------
def qka_kernel(X, y, tr, nq, bw, ent, iters=60):
    d = X.shape[1]
    def loss(w):
        S = states(X[tr], nq, 1, ent, bw, np.abs(w))
        return -alignment(fidelity(S), y[tr])
    res = minimize(loss, np.ones(d), method="Powell", options={"maxiter": iters, "xtol": 1e-2, "ftol": 1e-3})
    w = np.abs(res.x)
    return fidelity(states(X, nq, 1, ent, bw, w)), w


# ---------------------------------------------------------------------------
# nested evaluation
# ---------------------------------------------------------------------------
def best_kernel_choice(Ks, y, tr):
    best = (-1, None, None)
    for key, K in Ks.items():
        for C in CS:
            s = inner_acc_kernel(K, y, tr, C)
            if s > best[0]:
                best = (s, key, C)
    return best


def run_condition(cid):
    cfg = CONDITIONS[cid]
    t0 = time.perf_counter()
    F, y = build(cfg)
    splits = list(CV.split(np.zeros(len(y)), y))
    QK = quantum_kernels(F)
    CK = classical_kernels(F)
    CM = classical_models()
    print(cid, "features + kernels", round(time.perf_counter() - t0, 1), "s", flush=True)

    fam_preds = {}          # family -> list of per-split predictions (aligned with splits)
    choices = {}

    def record(fam, si, te, pred, choice):
        fam_preds.setdefault(fam, [None] * len(splits))[si] = (te, pred)
        choices.setdefault(fam, []).append(choice)

    for si, (tr, te) in enumerate(splits):
        # quantum families (pure)
        for fam in ["QK", "PQK"]:
            sub = {k: v for k, v in QK.items() if k[0] == fam}
            s, key, C = best_kernel_choice(sub, y, tr)
            record(fam, si, te, svm_pred(QK[key], y, tr, te, C), {"setting": key, "C": C, "inner": s})
        # QKA on swara12, 6 qubits (trainable weights fitted on training clips)
        best = (-1, None)
        for ent, bw in itertools.product(["cx", "zz"], [0.3, 0.5]):
            K, w = qka_kernel(F["swara12"], y, tr, 6, bw, ent)
            for C in CS:
                s = inner_acc_kernel(K, y, tr, C)
                if s > best[0]:
                    best = (s, (K, ent, bw, C, w))
        K, ent, bw, C, w = best[1]
        record("QKA", si, te, svm_pred(K, y, tr, te, C),
               {"ent": ent, "bw": bw, "C": C, "weights": np.round(w, 2).tolist(), "inner": best[0]})
        # hybrid: best quantum kernel (QK/PQK) mixed with best RBF, mixing weight tuned inside
        sq, kq, Cq = best_kernel_choice(QK, y, tr)
        sr, kr, Cr = best_kernel_choice(CK, y, tr)
        bh = (-1, None)
        for a in [0.25, 0.5, 0.75]:
            Kh = a * QK[kq] + (1 - a) * CK[kr]
            for C in CS:
                s = inner_acc_kernel(Kh, y, tr, C)
                if s > bh[0]:
                    bh = (s, (a, C))
        a, C = bh[1]
        record("HYB", si, te, svm_pred(a * QK[kq] + (1 - a) * CK[kr], y, tr, te, C),
               {"alpha_quantum": a, "q": kq, "rbf": kr, "C": C})
        # classical kernel SVM
        record("RBF-SVM", si, te, svm_pred(CK[kr], y, tr, te, Cr), {"setting": kr, "C": Cr, "inner": sr})
        # classical models, per family
        fams = sorted(set(k[0][0] for k in CM))
        for fam in fams:
            cands = [m for m in CM if m[0][0] == fam]
            s, key, fs, make = max(((inner_acc_model(F[fs], y, tr, mk), k, fs, mk) for k, fs, mk in cands),
                                   key=lambda t: t[0])
            record(fam, si, te, make().fit(F[fs][tr], y[tr]).predict(F[fs][te]), {"setting": key, "inner": s})
        print(f"  split {si + 1}/9 done", flush=True)

    # AutoML-style headline: within each split choose the best QUANTUM family and the best
    # CLASSICAL family by their inner-CV score (not by test accuracy)
    quantum_fams = ["QK", "PQK", "QKA"]
    classical_fams = ["RBF-SVM", "RF", "ET", "HGB", "LR", "POLY", "KNN", "NC"]
    def auto(fams):
        preds = []
        for si in range(len(splits)):
            f = max(fams, key=lambda fm: choices[fm][si].get("inner", -1))
            preds.append(fam_preds[f][si] + (f,))
        return preds
    autoq, autoc = auto(quantum_fams), auto(classical_fams)

    def acc_per_split(pl):
        return [accuracy_score(y[te], p) for te, p, *_ in pl]
    res = {"label": cfg["label"], "n_clips": len(y), "families": {}}
    for fam, pl in fam_preds.items():
        a = acc_per_split(pl)
        res["families"][fam] = {"acc_mean": round(float(np.mean(a)), 4), "acc_std": round(float(np.std(a)), 4),
                                "kind": "quantum" if fam in quantum_fams else ("hybrid" if fam == "HYB" else "classical")}
    qa, ca = acc_per_split(autoq), acc_per_split(autoc)
    # pooled McNemar on per-prediction correctness
    qc = np.concatenate([y[te] == p for te, p, *_ in autoq]); cc = np.concatenate([y[te] == p for te, p, *_ in autoc])
    b, c = int(np.sum(qc & ~cc)), int(np.sum(~qc & cc))
    mcn = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    try:
        wp = wilcoxon(qa, ca).pvalue
    except ValueError:
        wp = 1.0
    res["headline"] = {"auto_quantum_acc": round(float(np.mean(qa)), 4), "auto_classical_acc": round(float(np.mean(ca)), 4),
                       "quantum_chosen_families": [t[2] for t in autoq], "classical_chosen_families": [t[2] for t in autoc],
                       "quantum_only_correct": b, "classical_only_correct": c,
                       "mcnemar_p": round(float(mcn), 4), "wilcoxon_p": round(float(wp), 4)}
    res["choices_sample"] = {k: v[:2] for k, v in choices.items()}
    res["few_shot"] = few_shot(F, y, QK, CK)
    return res


# ---------------------------------------------------------------------------
# few-shot: k training clips per raga, a-priori defaults (no tuning possible)
# ---------------------------------------------------------------------------
def few_shot(F, y, QK, CK, draws=30):
    rng = np.random.default_rng(42)
    classes = np.unique(y)
    models = {
        "QK (6q, 1 layer, CX, b=0.3)": ("k", QK[("QK", "swara12", 1, "cx", 0.3)]),
        "PQK (6q, g=1)": ("k", QK[("PQK", "swara12", 1, "cx", 0.3, 1)]),
        "RBF-SVM (median width)": ("k", CK[("RBF", "swara12", 1)]),
        "Random forest": ("m", lambda: RandomForestClassifier(300, random_state=0, n_jobs=-1)),
        "Logistic regression": ("m", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000))),
        "k-NN (k=1)": ("m", lambda: KNeighborsClassifier(1)),
        "Cosine nearest-centroid": ("m", lambda: NearestCosineCentroid()),
    }
    out = {}
    for k in [1, 2, 3, 4]:
        accs = {m: [] for m in models}
        for _ in range(draws):
            tr = np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c in classes])
            te = np.setdiff1d(np.arange(len(y)), tr)
            for name, (kind, obj) in models.items():
                if kind == "k":
                    p = svm_pred(obj, y, tr, te, 1.0) if k > 1 else y[tr][np.argmax(obj[np.ix_(te, tr)], 1)]
                else:
                    X = F["swara12"]
                    p = obj().fit(X[tr], y[tr]).predict(X[te])
                accs[name].append(accuracy_score(y[te], p))
        out[k] = {m: {"mean": round(float(np.mean(a)), 4), "std": round(float(np.std(a)), 4)} for m, a in accs.items()}
        print("   few-shot k", k, {m: v["mean"] for m, v in out[k].items()}, flush=True)
    return out


def main():
    conds = sys.argv[1:] or ["C", "B"]
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cid in conds:
        allres[cid] = run_condition(cid)
        OUT.write_text(json.dumps(allres, indent=2, default=str))
        r = allres[cid]
        print(cid, "families:", {k: v["acc_mean"] for k, v in sorted(r["families"].items(), key=lambda kv: -kv[1]["acc_mean"])})
        print(cid, "headline:", r["headline"], flush=True)


if __name__ == "__main__":
    main()
