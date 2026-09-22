"""Quantum-kernel raga classifier.

Two quantum kernels are offered:
  fidelity   K = |<phi(x)|phi(y)>|^2, one compute-uncompute circuit per pair of clips
  projected  Gaussian kernel on per-qubit Bloch vectors, 3 circuits per clip (Ch. 30.17)

Fidelity training builds the fidelity-kernel matrix K[i, j] = |<phi(x_i)|phi(x_j)>|^2
on the chosen quantum backend (one compute-uncompute circuit per pair) and
fits a support-vector machine on the precomputed kernel. Classifying a new
clip needs one circuit per training clip.

For honest reporting (Ch. 24 / 30.5 "Benchmarking"), training also computes
leave-one-out accuracy for the quantum kernel and for a classical RBF-kernel
SVM on exactly the same features.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.svm import SVC

from .audio import DEFAULT_BANDWIDTH, to_angles
from .quantum import QuantumBackend, kernel_circuit


def _psd(K: np.ndarray) -> np.ndarray:
    """Symmetrise and clip negative eigenvalues caused by shot noise."""
    K = (K + K.T) / 2
    w, v = np.linalg.eigh(K)
    return (v * np.clip(w, 0, None)) @ v.T


def train_kernel(backend: QuantumBackend, X: Sequence, n_qubits: int, layers: int, shots: int,
                 bandwidth: float = DEFAULT_BANDWIDTH, entangler: str = "cx", transform: str = "sqrt"):
    n = len(X)
    A = [to_angles(x, bandwidth, transform) for x in X]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    circuits = [kernel_circuit(A[i], A[j], n_qubits, layers, entangler) for i, j in pairs]
    probs = backend.zero_probabilities(circuits, shots) if circuits else []
    K = np.eye(n)
    for (i, j), p in zip(pairs, probs):
        K[i, j] = K[j, i] = p
    return _psd(K), circuits


def kernel_row(backend: QuantumBackend, x, X_train: Sequence, n_qubits: int, layers: int, shots: int,
               bandwidth: float = DEFAULT_BANDWIDTH, entangler: str = "cx", transform: str = "sqrt"):
    a = to_angles(x, bandwidth, transform)
    circuits = [kernel_circuit(a, to_angles(xt, bandwidth, transform), n_qubits, layers, entangler)
                for xt in X_train]
    return np.array(backend.zero_probabilities(circuits, shots)), circuits


def exact_kernel(X: Sequence, n_qubits: int, layers: int, bandwidth: float = DEFAULT_BANDWIDTH,
                 entangler: str = "cx", transform: str = "sqrt") -> np.ndarray:
    """Exact fidelity kernel via one state-vector simulation per clip.

    |<0|U(y)^dagger U(x)|0>|^2 = |<psi(y)|psi(x)>|^2, so simulating n states and
    taking overlaps equals running the n(n-1)/2 compute-uncompute circuits
    with infinite shots. Used for fast hyper-parameter tuning on a simulator.
    """
    from .quantum.backends import simulate_statevector
    from .quantum.circuit import angle_feature_map
    S = np.array([simulate_statevector(angle_feature_map(to_angles(x, bandwidth, transform), n_qubits, layers, entangler))
                  for x in X])
    return np.abs(S.conj() @ S.T) ** 2


# ---------------------------------------------------------------------------
# Projected quantum kernel (PQK)
# ---------------------------------------------------------------------------
# Instead of comparing whole 2^n-dimensional states (fidelity), each clip's state is
# projected onto its per-qubit Bloch vectors <X_q>, <Y_q>, <Z_q> (3n numbers), and clips
# are compared with a Gaussian kernel on those vectors (Huang et al., Nat. Commun. 2021).
# Two practical wins: it avoids the fidelity kernel's concentration at many qubits, and
# the hardware cost is 3 circuits per clip instead of one circuit per PAIR of clips.
PQK_DEFAULT = {"feature_set": "swara24", "n_qubits": 12, "layers": 1, "entangler": "zz",
               "bandwidth": 0.8, "gamma": 1.0, "C": 1.0}   # pre-registered in bench/confirm.py
PQK_GAMMAS = [0.25, 0.5, 1, 2, 4, 8]


def bloch_circuits(a: np.ndarray, n_qubits: int, layers: int, entangler: str) -> List:
    """Three circuits for one clip: measure every qubit in the Z, X and Y basis."""
    from .quantum.circuit import angle_feature_map
    base = angle_feature_map(a, n_qubits, layers, entangler)
    z = base
    x = angle_feature_map(a, n_qubits, layers, entangler)
    y = angle_feature_map(a, n_qubits, layers, entangler)
    for q in range(n_qubits):
        x.h(q)                                   # X basis: H then measure Z
        y.rz(q, -np.pi / 2).h(q)                 # Y basis: S-dagger (= RZ(-pi/2) up to phase), H
    return [z, x, y]


def exact_bloch(Z: Sequence, n_qubits: int, layers: int, bandwidth: float, entangler: str,
                transform: str = "sqrt") -> np.ndarray:
    """Exact Bloch vectors (n_clips, n_qubits, 3) from state-vector simulation."""
    from .quantum.backends import simulate_statevector
    from .quantum.circuit import angle_feature_map
    P = {"X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.array([[1, 0], [0, -1]], complex)}
    out = np.zeros((len(Z), n_qubits, 3))
    for i, z in enumerate(Z):
        psi = simulate_statevector(angle_feature_map(to_angles(z, bandwidth, transform), n_qubits, layers, entangler))
        t = psi.reshape([2] * n_qubits)
        for q in range(n_qubits):
            m = np.moveaxis(t, q, 0).reshape(2, -1)
            rho = m @ m.conj().T
            out[i, q] = [np.real(np.trace(rho @ P[k])) for k in "XYZ"]
    return out


def bloch_vectors(backend: QuantumBackend | None, Z: Sequence, n_qubits: int, layers: int, shots: int,
                  bandwidth: float, entangler: str, transform: str = "sqrt"):
    """Bloch vectors on a backend (3 circuits per clip), or exactly when shots == 0."""
    if not shots:
        return exact_bloch(Z, n_qubits, layers, bandwidth, entangler, transform), []
    circuits = [c for z in Z for c in bloch_circuits(to_angles(z, bandwidth, transform), n_qubits, layers, entangler)]
    m0 = backend.qubit_zero_marginals(circuits, shots)          # P(0) per circuit and qubit
    e = (2 * m0 - 1).reshape(len(Z), 3, n_qubits)              # <Z>, <X>, <Y> per clip
    return np.stack([e[:, 1], e[:, 2], e[:, 0]], axis=-1), circuits   # -> (clip, qubit, [X, Y, Z])


def projected_kernel(B: np.ndarray, gamma: float = 1.0, median: float | None = None):
    """Gaussian kernel on Bloch vectors; gamma is a multiplier on 1/median squared distance
    (the median is fitted on training clips and stored with the model)."""
    B = np.asarray(B).reshape(len(B), -1)
    D = ((B[:, None] - B[None]) ** 2).sum(-1)
    if median is None:
        median = float(np.median(D[D > 0])) if np.any(D > 0) else 1.0
    return np.exp(-gamma * D / median), median


def projected_row(B_train: np.ndarray, b: np.ndarray, gamma: float, median: float) -> np.ndarray:
    B_train = np.asarray(B_train).reshape(len(B_train), -1)
    d = ((B_train - np.asarray(b).reshape(1, -1)) ** 2).sum(-1)
    return np.exp(-gamma * d / median)


def fit_svc(K: np.ndarray, y: Sequence[str], C: float = 1.0) -> SVC:
    return SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K, y)


def loo_accuracy(K: np.ndarray, y: Sequence[str]) -> float | None:
    y = np.asarray(y)
    n = len(y)
    hits, tested = 0, 0
    for i in range(n):
        m = np.arange(n) != i
        if len(set(y[m])) < 2:
            continue
        clf = fit_svc(K[np.ix_(m, m)], y[m])
        hits += int(clf.predict(K[i, m][None, :])[0] == y[i])
        tested += 1
    return round(hits / tested, 4) if tested else None


def classical_rbf_loo(X: Sequence, y: Sequence[str], gamma: float | None = None) -> float | None:
    X = np.asarray([to_angles(x) for x in X])
    if gamma is None:
        d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / med
    K = np.exp(-gamma * ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return loo_accuracy(K, y)


def predict(K_train: np.ndarray, y_train: Sequence[str], k_row: np.ndarray, C: float = 1.0,
            nearest: bool = False) -> Dict:
    """SVM prediction, or for zero-shot template models (one example per raga) the most
    similar template by quantum-kernel fidelity."""
    y_train = np.asarray(y_train)
    classes = sorted(set(y_train))
    clf = fit_svc(K_train, y_train, C)
    label = str(y_train[int(np.argmax(k_row))]) if nearest else str(clf.predict(k_row[None, :])[0])
    # interpretable per-raga score: mean quantum-kernel similarity to that raga's clips
    sims = {c: float(k_row[y_train == c].mean()) for c in classes}
    total = sum(sims.values()) or 1.0
    scores = {c: round(v / total, 4) for c, v in sorted(sims.items(), key=lambda kv: -kv[1])}
    decision = clf.decision_function(k_row[None, :])[0]
    return {"raga": label, "scores": scores,
            "similarity": {c: round(v, 4) for c, v in sims.items()},
            "decision": np.atleast_1d(decision).round(4).tolist()}


def circuit_stats(circuits: List) -> Dict:
    if not circuits:
        return {"circuits": 0}
    c = circuits[0]
    return {"circuits": len(circuits), "qubits": c.n_qubits,
            "gates_per_circuit": len(c.ops),
            "two_qubit_gates": sum(1 for g, *_ in c.ops if g == "cx"),
            "example_qasm3": c.to_qasm3()}


# ---------------------------------------------------------------------------
# v2: feature pipelines, auto-tuning and advanced metrics
# ---------------------------------------------------------------------------
FEATURE_SETS = {
    "swara12": "12-bin swara profile (tonal core)",
    "swara24": "24 quarter-tone bins (tonal + gamaka position)",
    "rich": "tonal + temporal metrics, standardised and PCA-reduced",
}
RICH_GROUPS = ["tonal", "temporal"]          # groups that describe the raga, not the recording
PRESENCE_THRESHOLD = 0.05   # swara counts as used at >= 5% of the most-used swara's weight;
                            # chosen on a 70-clip synthetic development set (quantum 81% -> 96%)


def raw_features(features: Dict, feature_set: str) -> np.ndarray:
    """Pull the raw vector for one clip from its stored features JSON."""
    if feature_set == "swara12":
        return np.asarray(features["profile"], float)
    if feature_set == "swara24":
        if "profile24" in features:
            return np.asarray(features["profile24"], float)
        h = np.asarray(features["hist120"], float)            # older clips: derive from the histogram
        q = np.roll(h, 2).reshape(24, 5).sum(1)
        return q / (q.max() + 1e-12)
    if feature_set == "rich":
        from .features import vectorise
        if "metrics" not in features:
            raise ValueError("clip has no rich metrics; re-upload it")
        return vectorise(features["metrics"], RICH_GROUPS)
    raise ValueError(f"unknown feature set {feature_set}")


class FeaturePipeline:
    """Raw features -> values in [0, 1] ready for angle embedding.

    swara sets are already in [0, 1] and use the sqrt angle transform. The rich
    set is standardised, reduced with PCA and min-max scaled; every statistic
    is fitted on the training clips only and stored with the model.
    """

    def __init__(self, feature_set: str, n_components: int | None = None, state: Dict | None = None):
        self.feature_set = feature_set
        self.n_components = n_components
        self.state = state or {}

    @property
    def transform_kind(self) -> str:
        return "linear" if self.feature_set == "rich" else "sqrt"

    def fit(self, X: np.ndarray) -> "FeaturePipeline":
        if self.feature_set != "rich":
            return self
        mean, std = X.mean(0), X.std(0) + 1e-9
        Z = (X - mean) / std
        k = int(min(self.n_components or 12, Z.shape[1], max(len(X) - 1, 1)))
        _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        comps = Vt[:k]
        P = Z @ comps.T
        self.state = {"mean": mean.tolist(), "std": std.tolist(), "components": comps.tolist(),
                      "lo": P.min(0).tolist(), "hi": P.max(0).tolist()}
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        if self.state.get("presence_threshold") is not None:
            # zero-shot template models: compare WHICH swaras are used, as a raga template does
            return (X >= self.state["presence_threshold"]).astype(float)
        if self.feature_set != "rich":
            return np.clip(X, 0, 1)
        s = self.state
        P = ((X - np.array(s["mean"])) / np.array(s["std"])) @ np.array(s["components"]).T
        lo, hi = np.array(s["lo"]), np.array(s["hi"])
        return np.clip((P - lo) / (hi - lo + 1e-12), 0, 1)

    def to_dict(self) -> Dict:
        return {"feature_set": self.feature_set, "n_components": self.n_components, "state": self.state}

    @classmethod
    def from_dict(cls, d: Dict | None) -> "FeaturePipeline":
        d = d or {"feature_set": "swara12"}
        return cls(d["feature_set"], d.get("n_components"), d.get("state"))


def loo_predictions(K: np.ndarray, y: Sequence[str], C: float = 1.0) -> List[str | None]:
    y = np.asarray(y)
    out = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        if len(set(y[m])) < 2:
            out.append(None)
            continue
        out.append(str(fit_svc(_psd(K[np.ix_(m, m)]), y[m], C).predict(K[i, m][None, :])[0]))
    return out


def advanced_metrics(y_true: Sequence[str], y_pred: Sequence[str | None]) -> Dict | None:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                                 f1_score, matthews_corrcoef)
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    if not pairs:
        return None
    t, p = zip(*pairs)
    return {"accuracy": round(accuracy_score(t, p), 4),
            "balanced_accuracy": round(balanced_accuracy_score(t, p), 4),
            "macro_f1": round(f1_score(t, p, average="macro", zero_division=0), 4),
            "mcc": round(matthews_corrcoef(t, p), 4),
            "kappa": round(cohen_kappa_score(t, p), 4),
            "n_scored": len(pairs),
            "accuracy_ci95": wilson_ci(sum(a == b for a, b in pairs), len(pairs))}


def classical_rbf_kernel(Z: np.ndarray, transform: str, bandwidth: float = DEFAULT_BANDWIDTH) -> np.ndarray:
    A = np.array([to_angles(z, bandwidth, transform) for z in Z])
    d2 = ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    return np.exp(-d2 / med)


TUNE_GRID = {"layers": [1, 2], "entangler": ["cx", "zz"], "bandwidth": [0.2, 0.3, 0.5, 0.8],
             "C": [0.3, 1, 3, 10]}


def wilson_ci(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; honest at small n and at 0% or 100%."""
    if n == 0:
        return (0.0, 1.0)
    p = correct / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def _inner_score(K: np.ndarray, y: np.ndarray, idx: np.ndarray, C: float) -> float:
    """Accuracy of settings on the clips `idx` only: leave-one-out when small, else 3-fold."""
    from sklearn.model_selection import StratifiedKFold
    yy = y[idx]
    if len(idx) <= 20 or min(np.unique(yy, return_counts=True)[1]) < 3:
        preds = loo_predictions(K[np.ix_(idx, idx)], yy, C)
        pairs = [(t, p) for t, p in zip(yy, preds) if p is not None]
        return float(np.mean([t == p for t, p in pairs])) if pairs else 0.0
    hits = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=1).split(idx, yy):
        tr, te = idx[a], idx[b]
        clf = fit_svc(_psd(K[np.ix_(tr, tr)]), y[tr], C)
        hits += list(clf.predict(K[np.ix_(te, tr)]) == y[te])
    return float(np.mean(hits))


def _nested(kernels: Dict, y: np.ndarray, simplicity) -> List[str | None]:
    """Nested leave-one-out: for each clip, choose (kernel, C) using the OTHER clips only,
    then predict that clip. This is an honest estimate of the tuned model's accuracy."""
    n = len(y)
    preds = []
    for i in range(n):
        rest = np.array([j for j in range(n) if j != i])
        if len(set(y[rest])) < 2:
            preds.append(None)
            continue
        best = max(((_inner_score(K, y, rest, C), simplicity(key, C), key, C)
                    for key, K in kernels.items() for C in TUNE_GRID["C"]), key=lambda t: (t[0], t[1]))
        _, _, key, C = best
        K = kernels[key]
        clf = fit_svc(_psd(K[np.ix_(rest, rest)]), y[rest], C)
        preds.append(str(clf.predict(K[i, rest][None, :])[0]))
    return preds


def _q_simplicity(key, C):
    L, ent, bw = key
    return (-L, ent == "cx", -abs(bw - 0.3), -abs(np.log10(C)))


def _pqk_simplicity(key, C):
    L, ent, bw, g = key
    return (-L, -abs(np.log2(g)), -abs(bw - 0.8), -abs(np.log10(C)))


def auto_tune_projected(Z: np.ndarray, y: Sequence[str], n_qubits: int, transform: str) -> Dict:
    """auto_tune for the projected kernel: layers, entangler, bandwidth, gamma and C."""
    y = np.asarray(y)
    kernels = {}
    for L in TUNE_GRID["layers"]:
        for ent in TUNE_GRID["entangler"]:
            for bw in TUNE_GRID["bandwidth"]:
                B = exact_bloch(Z, n_qubits, L, bw, ent, transform)
                for g in PQK_GAMMAS:
                    kernels[(L, ent, bw, g)] = projected_kernel(B, g)[0]
    allidx = np.arange(len(y))
    scored = sorted(((_inner_score(K, y, allidx, C), _pqk_simplicity(k, C), k, C)
                     for k, K in kernels.items() for C in TUNE_GRID["C"]), key=lambda r: (r[0], r[1]), reverse=True)
    top, _, key, C = scored[0]
    return {"layers": key[0], "entangler": key[1], "bandwidth": key[2], "gamma": key[3], "C": C,
            "selection_accuracy_optimistic": round(top, 4), "settings_tried": len(scored),
            "settings_tied_best": sum(1 for r in scored if r[0] == top),
            "nested_predictions": _nested(kernels, y, _pqk_simplicity)}


def auto_tune(Z: np.ndarray, y: Sequence[str], n_qubits: int, transform: str) -> Dict:
    """Pick layers, entangler, bandwidth and C on the free exact simulator, so paid
    hardware runs only the chosen circuit.

    Two numbers are kept apart on purpose:
      * the chosen setting is the best by leave-one-out on ALL clips (used for the model);
      * the reported accuracy comes from NESTED leave-one-out, where each held-out clip
        is predicted by settings chosen without it. Scoring the chosen setting on the
        same clips that chose it would be optimistic by construction.
    """
    y = np.asarray(y)
    kernels = {(L, ent, bw): exact_kernel(Z, n_qubits, L, bw, ent, transform)
               for L in TUNE_GRID["layers"] for ent in TUNE_GRID["entangler"] for bw in TUNE_GRID["bandwidth"]}
    allidx = np.arange(len(y))
    scored = [(_inner_score(K, y, allidx, C), _q_simplicity(key, C), key, C)
              for key, K in kernels.items() for C in TUNE_GRID["C"]]
    scored.sort(key=lambda r: (r[0], r[1]), reverse=True)
    top, _, key, C = scored[0]
    return {"layers": key[0], "entangler": key[1], "bandwidth": key[2], "C": C,
            "selection_accuracy_optimistic": round(top, 4), "settings_tried": len(scored),
            "settings_tied_best": sum(1 for r in scored if r[0] == top),
            "nested_predictions": _nested(kernels, y, _q_simplicity)}


def classical_auto_tune(Z: np.ndarray | Dict[str, np.ndarray], y: Sequence[str], transform: str) -> Dict:
    """The same tuning and nested scoring for the classical RBF baseline (width and C).

    Z may be a dict of alternative feature sets (e.g. swara12 and swara24); the feature set
    is then tuned too, so the classical model is never held to the quantum model's choice."""
    y = np.asarray(y)
    variants = Z if isinstance(Z, dict) else {"same": Z}
    kernels = {}
    for fs, X in variants.items():
        A = np.array([to_angles(z, 1.0, transform) for z in X])
        d2 = ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        for mult in [0.25, 0.5, 1, 2, 4, 8]:
            kernels[(fs, mult)] = np.exp(-mult * d2 / med)
    simp = lambda k, C: (-abs(np.log2(k[1])), -abs(np.log10(C)))
    allidx = np.arange(len(y))
    scored = sorted(((_inner_score(K, y, allidx, C), simp(k, C), k, C) for k, K in kernels.items()
                     for C in TUNE_GRID["C"]), key=lambda r: (r[0], r[1]), reverse=True)
    _, _, (fs, m), C = scored[0]
    out = {"gamma_multiplier": m, "C": C, "settings_tried": len(scored),
           "nested_predictions": _nested(kernels, y, simp)}
    if fs != "same":
        out["feature_set"] = fs
    return out

