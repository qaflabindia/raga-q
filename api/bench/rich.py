"""Rich-feature benchmark: which metric groups help, classical vs quantum, advanced metrics.

Run from api/:  python -m bench.rich  -> bench/rich_results.json

Same audio and outer splits as benchmark.py / tune.py (conditions B and C, v2
drone tonic). Each clip is written as stereo with a random, raga-independent
stereo image (right-channel gain 0.6-1.0 plus decorrelated ambience), so the
spatial group describes the recording only.

Feature sets (cumulative):  swara12 | tonal | tonal+temporal | +vocal | all (+core+spatial)
Models, all tuned by nested CV (inner 3-fold on the training clips only):
  classical  RBF SVM, random forest, logistic regression (standardised features)
  quantum    QSVM: standardise -> PCA (fitted on training clips) -> min-max [0,1]
             -> linear angle embedding -> fidelity kernel (exact) -> SVM;
             the chosen configuration is re-scored with 1,024-shot sampling
Metrics: accuracy, balanced accuracy, macro-F1, Matthews correlation (MCC),
Cohen's kappa, top-2 accuracy.
"""
from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.audio import parse_wav
from app.classifier import _psd, exact_kernel
from app.features import GROUPS, extract, vectorise
from app.synth import synth_raga
from bench.benchmark import CLIPS_PER_RAGA, CONDITIONS, CV, SRUTIS
from bench.tune import shot_noise
from scipy.io import wavfile
import io

FEATURE_SETS = {
    "swara12": None,
    "tonal": ["tonal"],
    "tonal+temporal": ["tonal", "temporal"],
    "tonal+temporal+vocal": ["tonal", "temporal", "vocal"],
    "all groups": GROUPS,
}
QUANTUM_SETS = ["swara12", "tonal+temporal", "all groups"]
INNER = 3


def stereo_wav(y, rng, sr=22_050):
    """Raga-independent stereo image: random balance and a decorrelated ambience
    component on the right channel. No inter-channel delay: a delayed copy comb-
    filters the mono mixdown and damages drone detection (a real effect with
    spaced microphones, measured separately), which would confound this test."""
    g = rng.uniform(0.6, 1.0)
    amb = rng.normal(0, 1, len(y)) * rng.uniform(0.0, 0.05) * np.sqrt(np.mean(y ** 2)) / 0.05 * 0.05
    R = g * y + amb
    pcm = (np.stack([y, R], 1) / max(np.abs(y).max(), np.abs(R).max()) * 32767 * 0.95).astype(np.int16)
    buf = io.BytesIO(); wavfile.write(buf, sr, pcm)
    return buf.getvalue()


def build(cfg):
    rng = np.random.default_rng(0)
    rng_st = np.random.default_rng(123)
    M, y = [], []
    for ri, raga in enumerate(cfg["ragas"]):
        for k in range(CLIPS_PER_RAGA):
            tonic = SRUTIS[k % len(SRUTIS)]
            sig = synth_raga(raga, cfg["seconds"] + 1, tonic_hz=tonic, seed=5000 + 97 * ri + k)
            if cfg["snr_db"] is not None:
                p = np.mean(sig ** 2)
                sig = sig + rng.normal(0, np.sqrt(p / 10 ** (cfg["snr_db"] / 10)), sig.shape)
                sig = (sig / np.abs(sig).max() * 0.9).astype(np.float32)
            clip = parse_wav(stereo_wav(sig, rng_st))
            M.append(extract(clip.samples, tonic_hz=tonic if cfg["known_tonic"] else None,
                             spatial=clip.spatial))
            y.append(raga)
    return M, np.array(y)


def matrix(M, fs):
    if fs == "swara12":
        return np.array([m["tonal"]["swara12"] for m in M])
    return np.array([vectorise(m, FEATURE_SETS[fs]) for m in M])


def top2_from_scores(scores, classes, y_true):
    top = np.argsort(scores, axis=1)[:, -2:]
    return float(np.mean([y in classes[t] for y, t in zip(y_true, top)]))


def all_metrics(y_true, y_pred, top2):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "mcc": matthews_corrcoef(y_true, y_pred),
            "kappa": cohen_kappa_score(y_true, y_pred),
            "top2_accuracy": top2}


def agg(rows):
    return {k: {"mean": round(float(np.mean([r[k] for r in rows])), 4),
                "std": round(float(np.std([r[k] for r in rows])), 4)} for k in rows[0]}


# ---------------------------------------------------------------------------
# classical, nested
# ---------------------------------------------------------------------------
def classical_space():
    sp = []
    for g, C in itertools.product(["scale", 0.003, 0.01, 0.03, 0.1], [1, 10, 100]):
        sp.append(("RBF SVM", {"gamma": g, "C": C}, lambda g=g, C=C: make_pipeline(
            StandardScaler(), SVC(kernel="rbf", gamma=g, C=C, class_weight="balanced", probability=False))))
    for mf in ["sqrt", 0.3]:
        sp.append(("Random forest", {"max_features": mf}, lambda mf=mf: RandomForestClassifier(
            300, max_features=mf, random_state=0, n_jobs=-1)))
    for C in [0.01, 0.1, 1, 10]:
        sp.append(("Logistic regression", {"C": C}, lambda C=C: make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=5000))))
    return sp


def scores_of(model, X):
    if hasattr(model, "predict_proba") and not isinstance(model[-1] if hasattr(model, "__getitem__") else model, SVC):
        return model.predict_proba(X)
    return model.decision_function(X)


def run_classical(X, y, splits):
    out = {}
    space = classical_space()
    for fam in sorted(set(s[0] for s in space)):
        cands = [s for s in space if s[0] == fam]
        rows, picks = [], []
        for tr, te in splits:
            skf = StratifiedKFold(INNER, shuffle=True, random_state=1)
            best, bh, bm = -1, None, None
            for _, hp, make in cands:
                sc = np.mean([accuracy_score(y[tr][b], make().fit(X[tr][a], y[tr][a]).predict(X[tr][b]))
                              for a, b in skf.split(X[tr], y[tr])])
                if sc > best:
                    best, bh, bm = sc, hp, make
            m = bm().fit(X[tr], y[tr])
            pred = m.predict(X[te])
            classes = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
            rows.append(all_metrics(y[te], pred, top2_from_scores(scores_of(m, X[te]), classes, y[te])))
            picks.append(bh)
        out[fam] = {**agg(rows), "most_chosen": Counter(json.dumps(p, sort_keys=True) for p in picks).most_common(1)[0][0]}
    return out


# ---------------------------------------------------------------------------
# quantum, nested
# ---------------------------------------------------------------------------
Q_ENC = [(6, 6), (12, 6), (12, 12)]          # (PCA components, qubits)
Q_LAYERS = [1, 2]
Q_ENT = ["cx", "zz"]
Q_BW = [0.2, 0.3, 0.5, 0.8, 1.0]
Q_C = [0.3, 1, 3, 10, 30]


def pca_angles(X, tr, k):
    sc = StandardScaler().fit(X[tr])
    k = min(k, X.shape[1], len(tr) - 1)
    pca = PCA(k, random_state=0).fit(sc.transform(X[tr]))
    Z = pca.transform(sc.transform(X))
    lo, hi = Z[tr].min(0), Z[tr].max(0)
    return np.clip((Z - lo) / (hi - lo + 1e-12), 0, 1)


def svc_pred(K, y, tr, te, C):
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(_psd(K[np.ix_(tr, tr)]), y[tr])
    Kt = K[np.ix_(te, tr)]
    return clf.predict(Kt), clf.decision_function(Kt), clf.classes_


def run_quantum(X, y, splits, raw_swara=False):
    rows0, rows1, picks = [], [], []
    for si, (tr, te) in enumerate(splits):
        best = (-1, None)
        cache = {}
        for (k, nq), L, ent, bw in itertools.product(Q_ENC, Q_LAYERS, Q_ENT, Q_BW):
            if raw_swara:
                if k != 12:
                    continue
                Z, tf = X, "sqrt"
            else:
                Z, tf = pca_angles(X, tr, k), "linear"
            K = exact_kernel(Z, nq, L, bw, ent, tf)
            cache[(k, nq, L, ent, bw)] = K
            skf = StratifiedKFold(INNER, shuffle=True, random_state=1)
            for C in Q_C:
                sc = np.mean([accuracy_score(y[tr][b], svc_pred(K, y, tr[a], tr[b], C)[0])
                              for a, b in skf.split(tr, y[tr])])
                if sc > best[0]:
                    best = (sc, ((k, nq, L, ent, bw), C))
        key, C = best[1]
        picks.append({"pca_components": key[0] if not raw_swara else "none (12 swaras)", "qubits": key[1],
                      "layers": key[2], "entangler": key[3], "bandwidth": key[4], "C": C})
        for shots, rows in [(0, rows0), (1024, rows1)]:
            K = cache[key] if shots == 0 else shot_noise(cache[key], shots, seed=500 + si)
            pred, dec, classes = svc_pred(K, y, tr, te, C)
            rows.append(all_metrics(y[te], pred, top2_from_scores(dec, classes, y[te])))
    mc = Counter(json.dumps(p, sort_keys=True) for p in picks).most_common(1)[0]
    return {"exact": agg(rows0), "shots_1024": agg(rows1), "most_chosen": json.loads(mc[0]),
            "most_chosen_count": mc[1]}


def main():
    res = {"feature_sets": {k: (v or ["tonal.swara12 only"]) for k, v in FEATURE_SETS.items()},
           "conditions": {}}
    path = Path(__file__).with_name("rich_results.json")
    for cid in ["B", "C"]:
        cfg = CONDITIONS[cid]
        t0 = time.perf_counter()
        M, y = build(cfg)
        splits = list(CV.split(np.zeros(len(y)), y))
        cond = {"label": cfg["label"], "n_clips": len(y), "feature_s": round(time.perf_counter() - t0, 1),
                "dims": {fs: int(matrix(M, fs).shape[1]) for fs in FEATURE_SETS}, "results": {}}
        for fs in FEATURE_SETS:
            X = matrix(M, fs)
            t0 = time.perf_counter()
            r = {"classical": run_classical(X, y, splits)}
            if fs in QUANTUM_SETS:
                r["quantum"] = run_quantum(X, y, splits, raw_swara=(fs == "swara12"))
            r["seconds"] = round(time.perf_counter() - t0, 1)
            cond["results"][fs] = r
            line = "  ".join(f"{fam} {v['accuracy']['mean']:.3f}" for fam, v in r["classical"].items())
            q = (f"  QSVM {r['quantum']['exact']['accuracy']['mean']:.3f} / 1024sh "
                 f"{r['quantum']['shots_1024']['accuracy']['mean']:.3f}") if "quantum" in r else ""
            print(cid, f"{fs:22s}", line, q, f"({r['seconds']} s)", flush=True)
            res["conditions"][cid] = cond
            path.write_text(json.dumps(res, indent=2))
    path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
