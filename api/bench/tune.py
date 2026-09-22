"""Fine-tuning Raga-Q for accuracy, with nested cross-validation.

Run from api/:  python -m bench.tune  -> bench/tuning_results.json

Same audio, conditions and outer splits as bench/benchmark.py (conditions B
and C; A is already at 100%). For every outer split, hyper-parameters are
chosen by 3-fold cross-validation on the training clips only, then the chosen
model is scored once on the held-out clips. Test clips never influence any
choice, so the reported accuracy is an unbiased estimate.

Stages (ablation, each evaluated on identical splits)
  1  v1 pipeline: melody-only tonic, default QSVM (12 swaras, 6 qubits, 1 layer, CX, b=0.3, C=1)
  2  v2 tonic (drone-based), same default QSVM
  3  v2 tonic + tuned QSVM (features, qubits, layers, entangler, bandwidth, C)
  4  v2 tonic + tuned classical models (same features, same nested protocol)
"""
from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from app.audio import parse_wav, swara_profile
from app.classifier import _psd, exact_kernel
from app.synth import synth_raga, wav_bytes
from bench.benchmark import CLIPS_PER_RAGA, CONDITIONS, CV, SRUTIS

INNER = 3
SHOTS = 1024


# ---------------------------------------------------------------------------
# data (mirrors bench.benchmark.build_dataset exactly, keeps both feature sets)
# ---------------------------------------------------------------------------
def build(cfg, tonic_method):
    F12, F24, y, tonic_ok = [], [], [], []
    rng = np.random.default_rng(0)
    for ri, raga in enumerate(cfg["ragas"]):
        for k in range(CLIPS_PER_RAGA):
            tonic = SRUTIS[k % len(SRUTIS)]
            sig = synth_raga(raga, cfg["seconds"] + 1, tonic_hz=tonic, seed=5000 + 97 * ri + k)
            if cfg["snr_db"] is not None:
                p = np.mean(sig ** 2)
                sig = sig + rng.normal(0, np.sqrt(p / 10 ** (cfg["snr_db"] / 10)), sig.shape)
                sig = (sig / np.abs(sig).max() * 0.9).astype(np.float32)
            clip = parse_wav(wav_bytes(sig))
            f = swara_profile(clip.samples, tonic_hz=tonic if cfg["known_tonic"] else None,
                              tonic_method=tonic_method)
            c = 1200 * np.log2(f["tonic_hz"] / tonic) % 1200
            tonic_ok.append(min(c, 1200 - c) < 40)
            F12.append(f["profile"]); F24.append(f["profile24"]); y.append(raga)
    return {"swara12": np.array(F12), "swara24": np.array(F24)}, np.array(y), int(np.sum(tonic_ok))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def shot_noise(K, shots, seed):
    """Replace off-diagonal entries by a binomial estimate from `shots` measurements."""
    rng = np.random.default_rng(seed)
    n = len(K)
    S = K.copy()
    iu = np.triu_indices(n, 1)
    S[iu] = rng.binomial(shots, np.clip(K[iu], 0, 1)) / shots
    S[(iu[1], iu[0])] = S[iu]
    np.fill_diagonal(S, 1.0)
    return S


def svc_acc(K, y, tr, te, C):
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(_psd(K[np.ix_(tr, tr)]), y[tr])
    return clf.predict(K[np.ix_(te, tr)])


def inner_score_kernel(K, y, tr, C):
    skf = StratifiedKFold(INNER, shuffle=True, random_state=1)
    s = []
    for a, b in skf.split(tr, y[tr]):
        itr, ite = tr[a], tr[b]
        s.append(accuracy_score(y[ite], svc_acc(K, y, itr, ite, C)))
    return float(np.mean(s))


def inner_score_model(X, y, tr, make):
    skf = StratifiedKFold(INNER, shuffle=True, random_state=1)
    s = []
    for a, b in skf.split(tr, y[tr]):
        itr, ite = tr[a], tr[b]
        s.append(accuracy_score(y[ite], make().fit(X[itr], y[itr]).predict(X[ite])))
    return float(np.mean(s))


def summarise(name, accs, f1s, extra=None):
    return {"model": name, "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4), **(extra or {})}


# ---------------------------------------------------------------------------
# search spaces
# ---------------------------------------------------------------------------
Q_ENCODINGS = [("swara12", 6), ("swara12", 12), ("swara24", 12)]
Q_LAYERS = [1, 2]
Q_ENTANGLERS = ["cx", "zz"]
Q_BANDWIDTHS = [0.1, 0.2, 0.3, 0.5, 0.8]
Q_C = [0.3, 1, 3, 10, 30]


def classical_space():
    space = []
    for fs, tf in itertools.product(["swara12", "swara24"], ["sqrt", "raw"]):
        for C in [0.1, 1, 10, 100]:
            space.append(("Logistic regression", fs, tf, {"C": C},
                          lambda C=C: LogisticRegression(max_iter=5000, C=C)))
        for k in [1, 3, 5]:
            space.append(("k-NN", fs, tf, {"k": k}, lambda k=k: KNeighborsClassifier(k)))
        for C in [0.1, 1, 10]:
            space.append(("Linear SVM", fs, tf, {"C": C},
                          lambda C=C: SVC(kernel="linear", C=C, class_weight="balanced")))
        for g, C in itertools.product([0.3, 1, 3, 10, 30], [0.3, 1, 10, 100]):
            space.append(("RBF SVM", fs, tf, {"gamma": g, "C": C},
                          lambda g=g, C=C: SVC(kernel="rbf", gamma=g, C=C, class_weight="balanced")))
        for mf, md in itertools.product(["sqrt", 0.5], [None, 6]):
            space.append(("Random forest", fs, tf, {"max_features": mf, "max_depth": md},
                          lambda mf=mf, md=md: RandomForestClassifier(200, max_features=mf, max_depth=md,
                                                                     random_state=0, n_jobs=-1)))
    return space


def transform(F, tf):
    return np.sqrt(np.clip(F, 0, 1)) if tf == "sqrt" else F


# ---------------------------------------------------------------------------
def run_condition(cid):
    cfg = CONDITIONS[cid]
    out = {"label": cfg["label"]}
    t0 = time.perf_counter()
    F1, y, ok1 = build(cfg, "melody")
    F2, y2, ok2 = build(cfg, "drone")
    assert (y == y2).all()
    out["tonic_correct"] = {"v1_melody": ok1, "v2_drone": ok2, "clips": len(y)}
    out["feature_s"] = round(time.perf_counter() - t0, 1)
    splits = list(CV.split(F1["swara12"], y))

    # --- stages 1 and 2: default QSVM --------------------------------------
    for tag, F in [("v1 pipeline, default QSVM", F1), ("v2 tonic, default QSVM", F2)]:
        K = exact_kernel(F["swara12"], 6, 1, 0.3, "cx")
        for shots in [0, SHOTS]:
            Kx = K if shots == 0 else shot_noise(K, shots, seed=7)
            accs, f1s = [], []
            for tr, te in splits:
                p = svc_acc(Kx, y, tr, te, 1.0)
                accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
            out.setdefault("stages", []).append(
                summarise(f"{tag} ({'exact' if shots == 0 else f'{shots:,} shots'})", accs, f1s))

    # --- stage 3: tuned QSVM (nested) ---------------------------------------
    t0 = time.perf_counter()
    kernels = {}
    for (fs, nq), L, ent, bw in itertools.product(Q_ENCODINGS, Q_LAYERS, Q_ENTANGLERS, Q_BANDWIDTHS):
        kernels[(fs, nq, L, ent, bw)] = exact_kernel(F2[fs], nq, L, bw, ent)
    kernel_s = time.perf_counter() - t0
    chosen, accs0, f1s0, accs1, f1s1 = [], [], [], [], []
    for si, (tr, te) in enumerate(splits):
        best = max(((inner_score_kernel(K, y, tr, C), key, C) for key, K in kernels.items() for C in Q_C),
                   key=lambda t: t[0])
        _, key, C = best
        chosen.append({"features": key[0], "qubits": key[1], "layers": key[2], "entangler": key[3],
                       "bandwidth": key[4], "C": C})
        for shots, accs, f1s in [(0, accs0, f1s0), (SHOTS, accs1, f1s1)]:
            K = kernels[key] if shots == 0 else shot_noise(kernels[key], shots, seed=100 + si)
            p = svc_acc(K, y, tr, te, C)
            accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
    counts = Counter(json.dumps(c, sort_keys=True) for c in chosen)
    out["stages"].append(summarise("v2 tonic, tuned QSVM (exact)", accs0, f1s0))
    out["stages"].append(summarise(f"v2 tonic, tuned QSVM ({SHOTS:,} shots)", accs1, f1s1))
    out["quantum_search"] = {"configs": len(kernels) * len(Q_C), "kernels": len(kernels),
                             "kernel_sim_s": round(kernel_s, 1),
                             "chosen_per_split": chosen,
                             "most_chosen": json.loads(counts.most_common(1)[0][0]),
                             "most_chosen_count": counts.most_common(1)[0][1]}

    # --- stage 4: tuned classical (nested), per family -----------------------
    space = classical_space()
    fams = sorted(set(s[0] for s in space))
    out["classical_tuned"] = []
    for fam in fams:
        cands = [s for s in space if s[0] == fam]
        accs, f1s, picks = [], [], []
        for tr, te in splits:
            best = max(((inner_score_model(transform(F2[fs], tf), y, tr, make), fs, tf, hp, make)
                        for _, fs, tf, hp, make in cands), key=lambda t: t[0])
            _, fs, tf, hp, make = best
            X = transform(F2[fs], tf)
            p = make().fit(X[tr], y[tr]).predict(X[te])
            accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
            picks.append({"features": fs, "transform": tf, **hp})
        mc = Counter(json.dumps(p, sort_keys=True) for p in picks).most_common(1)[0]
        out["classical_tuned"].append(summarise(f"{fam} (tuned)", accs, f1s,
                                                {"most_chosen": json.loads(mc[0]), "most_chosen_count": mc[1]}))
    return out, F2, y


def noisy_device(F, y, cfg):
    """Chosen config on a noisy fake IBM device (needs qiskit-ibm-runtime)."""
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    from app.classifier import train_kernel
    from app.quantum.backends import IBMRuntimeBackend
    be = IBMRuntimeBackend.__new__(IBMRuntimeBackend)
    be.backend, be._last_job = FakeTorino(), None
    t0 = time.perf_counter()
    K, circuits = train_kernel(be, list(F[cfg["features"]]), cfg["qubits"], cfg["layers"], SHOTS,
                               cfg["bandwidth"], cfg["entangler"])
    accs, f1s = [], []
    for tr, te in CV.split(K, y):
        p = svc_acc(K, y, tr, te, cfg["C"])
        accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
    K0 = exact_kernel(F[cfg["features"]], cfg["qubits"], cfg["layers"], cfg["bandwidth"], cfg["entangler"])
    off = ~np.eye(len(y), dtype=bool)
    return summarise("v2 tonic, tuned QSVM config on noisy IBM fake device (1,024 shots)", accs, f1s,
                     {"device": "FakeTorino (133 qubits)", "config": cfg, "circuits": len(circuits),
                      "sim_s": round(time.perf_counter() - t0, 1),
                      "mean_kernel_noisy": round(float(K[off].mean()), 4),
                      "mean_kernel_exact": round(float(K0[off].mean()), 4)})


def main():
    res = {"protocol": {"outer": "stratified 3-fold x 3 repeats (same splits as benchmark.py)",
                        "inner": f"stratified {INNER}-fold on training clips only",
                        "quantum_space": {"encodings": Q_ENCODINGS, "layers": Q_LAYERS, "entanglers": Q_ENTANGLERS,
                                          "bandwidths": Q_BANDWIDTHS, "C": Q_C}},
           "conditions": {}}
    for cid in ["B", "C"]:
        out, F2, y = run_condition(cid)
        res["conditions"][cid] = out
        print(cid, out["label"], "tonic", out["tonic_correct"])
        for r in out["stages"] + out["classical_tuned"]:
            print(f"   {r['model']:58s} acc {r['acc_mean']:.3f}±{r['acc_std']:.3f}  F1 {r['f1_mean']:.3f}")
        print("   most chosen quantum config:", out["quantum_search"]["most_chosen"],
              f"({out['quantum_search']['most_chosen_count']}/9)")
        Path(__file__).with_name("tuning_results.json").write_text(json.dumps(res, indent=2))
        if cid == "C":
            try:
                res["conditions"][cid]["noisy_device"] = noisy_device(F2, y, out["quantum_search"]["most_chosen"])
                print("   noisy:", res["conditions"][cid]["noisy_device"])
            except Exception as exc:  # pragma: no cover
                res["conditions"][cid]["noisy_device"] = {"error": repr(exc)}
                print("   noisy failed:", exc)
    Path(__file__).with_name("tuning_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
