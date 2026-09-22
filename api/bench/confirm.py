"""Confirmatory test of the one quantum approach that looked promising in advantage.py.

advantage.py was exploratory: it tried 12 model families, so the best-looking family
there is partly luck. This script tests a hypothesis fixed *before* seeing new data:

  H1: the projected quantum kernel (PQK) - tuned by nested CV over its own grid - is more
      accurate than each equally tuned classical model and than an AutoML-style choice
      among all classical families.

  Pre-registered a-priori PQK setting for the few-shot test (the setting inner CV picked
  most often in advantage.py): swara24 features on 12 qubits, 1 layer, ZZ entangler,
  bandwidth 0.8, gamma = 1 x median, C = 1.

Fresh data: new synthesis seeds, new noise seed, 10 clips per raga (advantage.py used 6).
Outer CV: 5-fold x 2 repeats. McNemar uses repeat 1 only, where every clip is predicted
exactly once, so the test counts are independent clips.

Run:  python -m bench.confirm [C B]   -> bench/confirm_results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from app.audio import parse_wav, swara_profile
from app.features import extract
from app.synth import synth_raga, wav_bytes
from bench import advantage as A
from bench.benchmark import CONDITIONS, SRUTIS

CLIPS = 10
OUTER = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=7)
OUT = Path(__file__).with_name("confirm_results.json")
PREREG = ("PQK", "swara24", 1, "zz", 0.8, 1)


def build_fresh(cfg):
    rng = np.random.default_rng(1)
    F = {"swara12": [], "swara24": [], "nyasa12": []}
    y = []
    for ri, raga in enumerate(cfg["ragas"]):
        for k in range(CLIPS):
            tonic = SRUTIS[(k + 3) % len(SRUTIS)]
            sig = synth_raga(raga, cfg["seconds"] + 1, tonic_hz=tonic, seed=90_000 + 131 * ri + k)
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


def mcnemar(a, b):
    x, z = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return x, z, (binomtest(x, x + z, 0.5, alternative="greater").pvalue if x + z else 1.0)


def run(cid):
    cfg = CONDITIONS[cid]
    t0 = time.perf_counter()
    F, y = build_fresh(cfg)
    QK = A.quantum_kernels(F)
    CK = A.classical_kernels(F)
    CM = A.classical_models()
    PQ = {k: v for k, v in QK.items() if k[0] == "PQK"}
    print(cid, len(y), "clips; kernels", round(time.perf_counter() - t0, 1), "s", flush=True)

    splits = list(OUTER.split(np.zeros(len(y)), y))
    n_first = OUTER.cvargs["n_splits"]
    preds = {}          # model -> full-length prediction array per repeat
    def put(name, rep, te, p):
        preds.setdefault(name, [np.empty(len(y), dtype=object) for _ in range(2)])[rep][te] = p

    fams = sorted(set(k[0][0] for k in CM))
    for si, (tr, te) in enumerate(splits):
        rep = si // n_first
        s, key, C = A.best_kernel_choice(PQ, y, tr)
        put("PQK (quantum)", rep, te, A.svm_pred(PQ[key], y, tr, te, C))
        put("PQK pre-registered default", rep, te, A.svm_pred(QK[PREREG], y, tr, te, 1.0))
        sr, kr, Cr = A.best_kernel_choice(CK, y, tr)
        put("RBF-SVM", rep, te, A.svm_pred(CK[kr], y, tr, te, Cr))
        inner = {"RBF-SVM": sr}
        best_c = ("RBF-SVM", sr, None)
        for fam in fams:
            cands = [m for m in CM if m[0][0] == fam]
            s2, k2, fs, mk = max(((A.inner_acc_model(F[f], y, tr, m), k, f, m) for k, f, m in cands), key=lambda t: t[0])
            p = mk().fit(F[fs][tr], y[tr]).predict(F[fs][te])
            put(fam, rep, te, p)
            if s2 > best_c[1]:
                best_c = (fam, s2, p)
        put("AutoML classical", rep, te, preds[best_c[0]][rep][te] if best_c[2] is None else best_c[2])
        print(f"  split {si + 1}/{len(splits)}", flush=True)

    res = {"label": cfg["label"].replace("12 ragas", f"{len(set(y))} ragas"), "n_clips": int(len(y)),
           "clips_per_raga": CLIPS, "models": {}, "tests_vs_PQK": {}}
    for name, reps in preds.items():
        accs = [accuracy_score(y, r) for r in reps]
        res["models"][name] = {"accuracy": round(float(np.mean(accs)), 4),
                               "accuracy_by_repeat": [round(a, 4) for a in accs],
                               "macro_f1": round(float(np.mean([f1_score(y, r, average="macro") for r in reps])), 4),
                               "correct_repeat1": int(np.sum(reps[0] == y))}
    q = preds["PQK (quantum)"][0] == y
    for name in preds:
        if name.startswith("PQK"):
            continue
        b, c, p = mcnemar(q, preds[name][0] == y)
        res["tests_vs_PQK"][name] = {"pqk_only_correct": b, "classical_only_correct": c, "p_one_sided": round(float(p), 4)}
    res["few_shot"] = few_shot(F, y, QK, CK)
    return res


def few_shot(F, y, QK, CK, draws=40):
    rng = np.random.default_rng(99)
    classes = np.unique(y)
    kern = {"PQK pre-registered": QK[PREREG], "RBF-SVM (median width, swara24)": CK[("RBF", "swara24", 1)],
            "RBF-SVM (median width, swara12)": CK[("RBF", "swara12", 1)]}
    mods = {"Cosine nearest-centroid (swara12)": lambda: A.NearestCosineCentroid(),
            "Random forest (swara12)": lambda: A.RandomForestClassifier(300, random_state=0, n_jobs=-1)}
    out = {}
    for k in [1, 2, 3, 4, 6]:
        acc = {m: [] for m in [*kern, *mods]}
        for _ in range(draws):
            tr = np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c in classes])
            te = np.setdiff1d(np.arange(len(y)), tr)
            for n, K in kern.items():
                p = A.svm_pred(K, y, tr, te, 1.0) if k > 1 else y[tr][np.argmax(K[np.ix_(te, tr)], 1)]
                acc[n].append(accuracy_score(y[te], p))
            for n, mk in mods.items():
                acc[n].append(accuracy_score(y[te], mk().fit(F["swara12"][tr], y[tr]).predict(F["swara12"][te])))
        out[k] = {m: round(float(np.mean(v)), 4) for m, v in acc.items()}
        q = np.array(acc["PQK pre-registered"])
        best = max((m for m in acc if not m.startswith("PQK")), key=lambda m: np.mean(acc[m]))
        rbf = max((m for m in acc if m.startswith("RBF")), key=lambda m: np.mean(acc[m]))
        for tag, other in [("_paired_vs_best_classical", best), ("_paired_vs_best_rbf_svm", rbf)]:
            c = np.array(acc[other]); d = q - c
            out[k][tag] = {
                "classical": other, "mean_gain_points": round(float(100 * d.mean()), 2),
                "pqk_wins_draws": int(np.sum(d > 0)), "ties": int(np.sum(d == 0)), "losses": int(np.sum(d < 0)),
                "wilcoxon_p_one_sided": round(float(wilcoxon(q, c, alternative="greater").pvalue), 5) if np.any(d) else 1.0}
        print("   few-shot", k, out[k], flush=True)
    return out


def few_shot_main(conds):
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cid in conds:
        F, y = build_fresh(CONDITIONS[cid])
        allres.setdefault(cid, {})["few_shot"] = few_shot(F, y, A.quantum_kernels(F), A.classical_kernels(F))
        OUT.write_text(json.dumps(allres, indent=2))


def main():
    if sys.argv[1:2] == ["--few-shot"]:
        return few_shot_main(sys.argv[2:] or ["C", "B"])
    conds = sys.argv[1:] or ["C", "B"]
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cid in conds:
        allres[cid] = run(cid)
        OUT.write_text(json.dumps(allres, indent=2))
        print(cid, json.dumps({k: v["accuracy"] for k, v in allres[cid]["models"].items()}))
        print(cid, json.dumps(allres[cid]["tests_vs_PQK"]), flush=True)


if __name__ == "__main__":
    main()
