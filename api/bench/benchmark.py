"""Classical ML vs quantum ML benchmark for Raga-Q.

Run from api/:  python -m bench.benchmark  -> bench/results.json

Conditions
  A  12 ragas, 60 s clips, sruti supplied, clean audio
  B  12 ragas, 15 s clips, sruti auto-detected, white noise at 5 dB SNR
  C  6 closely related ragas (differ by 1-2 swaras), 15 s, auto sruti, 5 dB SNR

Protocol: 6 clips per raga at 4 different srutis; stratified 3-fold CV
repeated 3 times (9 train/test splits); mean and std of accuracy and macro-F1.
The quantum kernel matrix is computed once over all clips (each entry is an
independent circuit), then sliced per split, exactly as a per-split run would.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from app.audio import parse_wav, swara_profile, to_angles
from app.classifier import _psd, train_kernel
from app.quantum import get_backend
from app.ragas import RAGAS
from app.synth import synth_raga, wav_bytes

SRUTIS = [130.81, 146.83, 196.0, 220.0, 138.59, 164.81]
CLIPS_PER_RAGA = 6
CLOSE = ["Shankarabharanam", "Kalyani", "Harikambhoji", "Kharaharapriya", "Mohanam", "Hamsadhwani"]
CONDITIONS = {
    "A": dict(ragas=list(RAGAS), seconds=60, known_tonic=True, snr_db=None,
              label="12 ragas · 60 s · sruti given · clean"),
    "B": dict(ragas=list(RAGAS), seconds=15, known_tonic=False, snr_db=5,
              label="12 ragas · 15 s · auto sruti · 5 dB noise"),
    "C": dict(ragas=CLOSE, seconds=15, known_tonic=False, snr_db=5,
              label="6 close ragas · 15 s · auto sruti · 5 dB noise"),
}
CV = RepeatedStratifiedKFold(n_splits=3, n_repeats=3, random_state=0)


def build_dataset(cfg, seed0=0):
    X, y = [], []
    rng = np.random.default_rng(seed0)
    for ri, raga in enumerate(cfg["ragas"]):
        for k in range(CLIPS_PER_RAGA):
            tonic = SRUTIS[k % len(SRUTIS)]
            sig = synth_raga(raga, cfg["seconds"] + 1, tonic_hz=tonic, seed=5000 + 97 * ri + k)
            if cfg["snr_db"] is not None:
                p = np.mean(sig ** 2)
                sig = sig + rng.normal(0, np.sqrt(p / 10 ** (cfg["snr_db"] / 10)), sig.shape)
                sig = (sig / np.abs(sig).max() * 0.9).astype(np.float32)
            clip = parse_wav(wav_bytes(sig))
            feats = swara_profile(clip.samples, tonic_hz=tonic if cfg["known_tonic"] else None)
            X.append(feats["profile"])
            y.append(raga)
    return np.array(X), np.array(y)


def classical_models():
    return {
        "Logistic regression": lambda: LogisticRegression(max_iter=5000, C=10),
        "k-nearest neighbours (k=3)": lambda: KNeighborsClassifier(3),
        "Linear SVM": lambda: SVC(kernel="linear", C=1.0, class_weight="balanced"),
        "RBF SVM": lambda: SVC(kernel="rbf", gamma="scale", C=1.0, class_weight="balanced"),
        "Random forest": lambda: RandomForestClassifier(300, random_state=0),
    }


def evaluate_features(Xf, y, make):
    accs, f1s, fit_ms = [], [], []
    for tr, te in CV.split(Xf, y):
        m = make()
        t0 = time.perf_counter()
        m.fit(Xf[tr], y[tr])
        fit_ms.append((time.perf_counter() - t0) * 1000)
        p = m.predict(Xf[te])
        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p, average="macro"))
    return accs, f1s, fit_ms


def evaluate_kernel(K, y, collect_confusion=False):
    accs, f1s, fit_ms, yt, yp = [], [], [], [], []
    for tr, te in CV.split(K, y):
        t0 = time.perf_counter()
        clf = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(_psd(K[np.ix_(tr, tr)]), y[tr])
        fit_ms.append((time.perf_counter() - t0) * 1000)
        p = clf.predict(K[np.ix_(te, tr)])
        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p, average="macro"))
        yt += list(y[te]); yp += list(p)
    return accs, f1s, fit_ms, (yt, yp)


def summary(name, family, accs, f1s, fit_ms, extra=None):
    return {"model": name, "family": family,
            "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
            "fit_ms_mean": round(float(np.mean(fit_ms)), 2), **(extra or {})}


def quantum_kernel(X, shots, backend_id="local", n_qubits=6, layers=1, bandwidth=0.3):
    be = get_backend(backend_id)
    t0 = time.perf_counter()
    K, circuits = train_kernel(be, list(X), n_qubits, layers, shots, bandwidth)
    return K, len(circuits), time.perf_counter() - t0


def main():
    out = {"protocol": {"clips_per_raga": CLIPS_PER_RAGA, "cv": "stratified 3-fold x 3 repeats",
                        "qubits": 6, "layers": 1, "bandwidth": 0.3}, "conditions": {}}
    for cid, cfg in CONDITIONS.items():
        t0 = time.perf_counter()
        X, y = build_dataset(cfg)
        feat_s = time.perf_counter() - t0
        A = np.array([to_angles(x) for x in X])            # same transformed features for all models
        rows = []
        for name, make in classical_models().items():
            rows.append(summary(name, "Classical ML", *evaluate_features(A, y, make)))
        conf = None
        for shots, label in [(0, "Quantum kernel SVM (exact)"), (1024, "Quantum kernel SVM (1,024 shots)"),
                             (256, "Quantum kernel SVM (256 shots)")]:
            K, n_circ, q_s = quantum_kernel(X, shots)
            accs, f1s, fit_ms, (yt, yp) = evaluate_kernel(K, y)
            rows.append(summary(label, "Quantum ML", accs, f1s, fit_ms,
                                {"kernel_circuits": n_circ, "kernel_sim_s": round(q_s, 2), "shots": shots}))
            if shots == 1024:
                labels = sorted(set(y))
                conf = {"labels": labels, "matrix": confusion_matrix(yt, yp, labels=labels).tolist()}
        out["conditions"][cid] = {"label": cfg["label"], "n_clips": len(y), "n_ragas": len(set(y)),
                                  "feature_extraction_s": round(feat_s, 1), "results": rows,
                                  "quantum_confusion_1024": conf}
        print(cid, cfg["label"])
        for r in rows:
            print(f"   {r['model']:36s} acc {r['acc_mean']:.3f}±{r['acc_std']:.3f}  F1 {r['f1_mean']:.3f}")

        if cid == "C":
            X_c, y_c = X, y
    # shot sweep on the hardest condition
    sweep = []
    for shots in [16, 32, 64, 128, 256, 512, 1024, 4096, 0]:
        accs_all = []
        for rep in range(3):
            be = get_backend("local"); be.rng = np.random.default_rng(100 + rep)
            K, _ = train_kernel(be, list(X_c), 6, 1, shots, 0.3)
            accs_all += evaluate_kernel(K, y_c)[0]
        sweep.append({"shots": shots or "exact", "acc_mean": round(float(np.mean(accs_all)), 4),
                      "acc_std": round(float(np.std(accs_all)), 4)})
        print("sweep", shots, sweep[-1])
    out["shot_sweep_C"] = sweep
    # noisy hardware stand-in on condition C
    try:
        from qiskit_ibm_runtime.fake_provider import FakeNairobiV2
        from app.quantum.backends import IBMRuntimeBackend
        be = IBMRuntimeBackend.__new__(IBMRuntimeBackend)
        be.backend, be._last_job = FakeNairobiV2(), None
        t0 = time.perf_counter()
        K, circuits = train_kernel(be, list(X_c), 6, 1, 1024, 0.3)
        accs, f1s, fit_ms, _ = evaluate_kernel(K, y_c)
        K_exact, _, _ = quantum_kernel(X_c, 0)
        off = ~np.eye(len(y_c), dtype=bool)
        out["noisy_device_C"] = summary("Quantum kernel SVM (noisy IBM fake device, 1,024 shots)", "Quantum ML",
                                        accs, f1s, fit_ms,
                                        {"kernel_circuits": len(circuits), "sim_s": round(time.perf_counter() - t0, 1),
                                         "mean_kernel_noisy": round(float(K[off].mean()), 4),
                                         "mean_kernel_exact": round(float(K_exact[off].mean()), 4)})
        print("noisy", out["noisy_device_C"])
    except Exception as exc:  # pragma: no cover
        out["noisy_device_C"] = {"error": str(exc)}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
