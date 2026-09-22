"""Zero-shot evaluation on real recordings (GaneshTS06/Raga-Classifier, 10 ragas, one each).

Run from api/:  python -m bench.real_zero_shot <folder of wavs>  -> bench/real_results.json

No model is trained on these recordings. Each recording's 12-swara profile is compared
with the textbook swara set (template) of each of the 10 ragas, and the most similar
template is the prediction:
  classical  cosine similarity of sqrt(profile) with the binary template
  quantum    fidelity kernel |<phi(template)|phi(profile)>|^2, 6 qubits, 1 layer, CNOT ring,
             bandwidth 0.3 (the app defaults, fixed in advance, not tuned on these files)
  quantum presence  the same kernel on the swara-presence vector (threshold 0.05, chosen on a
             synthetic development set AFTER the raw run showed subset-template errors here,
             so this figure is not fully blind)
Tonic (Sa) is found three ways: entered sruti (D, 293.66 Hz), v2 drone+melody detector,
and 'lowest sustained note' (suited to scale recordings, which start or end on Sa).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

from app.audio import parse_wav, pitch_frames, swara_profile
from app.classifier import PRESENCE_THRESHOLD, exact_kernel, wilson_ci
from app.ragas import RAGAS

FILES = {"aboghi": "Abhogi", "hindolam": "Hindolam", "kalyani": "Kalyani", "madhyamavathi": "Madhyamavati",
         "mayamalavagowla": "Mayamalavagowla", "mohanam": "Mohanam", "panthuvarali": "Pantuvarali",
         "sankara": "Shankarabharanam", "shanmug": "Shanmukhapriya", "vasantha": "Vasantha"}
CANDIDATES = sorted(set(FILES.values()))
SRUTI_D = 293.66


def lowest_sustained_tonic(x):
    """Pitch of the lowest note held for at least 0.2 s (Sa in an arohanam/avarohanam)."""
    f0, _, v = pitch_frames(x)
    cents = 1200 * np.log2(f0 / 55.0)
    q = np.rint(cents / 50).astype(int)            # quarter-tone bins
    best = None
    run = 1
    for i in range(1, len(q)):
        run = run + 1 if (v[i] and v[i - 1] and abs(q[i] - q[i - 1]) <= 1) else 1
        if run >= 6 and (best is None or cents[i] < best):
            best = cents[i]
    return 55.0 * 2 ** (best / 1200)


def template(raga):
    t = np.zeros(12)
    t[RAGAS[raga]["swaras"]] = 1.0
    return t


def main(folder):
    T = np.array([template(r) for r in CANDIDATES])
    rows = []
    for f in sorted(glob.glob(str(Path(folder) / "*.wav"))):
        name = Path(f).stem
        truth = FILES[name]
        clip = parse_wav(open(f, "rb").read())
        entry = {"file": Path(f).name, "raga": truth, "seconds": round(clip.duration, 1)}
        for mode in ["sruti D (entered)", "v2 drone detector", "lowest sustained note"]:
            if mode.startswith("sruti"):
                feats = swara_profile(clip.samples, tonic_hz=SRUTI_D)
            elif mode.startswith("v2"):
                feats = swara_profile(clip.samples)
            else:
                feats = swara_profile(clip.samples, tonic_hz=lowest_sustained_tonic(clip.samples))
            p = np.array(feats["profile"])
            cents = 1200 * np.log2(feats["tonic_hz"] / SRUTI_D) % 1200
            sq = np.sqrt(p)
            cos = (T @ sq) / (np.linalg.norm(T, axis=1) * np.linalg.norm(sq) + 1e-12)
            K = exact_kernel(np.vstack([T, p]), 6, 1, 0.3, "cx")
            fid = K[-1, :-1]
            Kp = exact_kernel(np.vstack([T, (p >= PRESENCE_THRESHOLD).astype(float)]), 6, 1, 0.3, "cx")
            fidp = Kp[-1, :-1]
            entry[mode] = {"tonic_hz": feats["tonic_hz"], "tonic_error_cents": round(float(min(cents, 1200 - cents)), 1),
                           "profile": [round(v, 3) for v in p],
                           "classical_pred": CANDIDATES[int(np.argmax(cos))],
                           "quantum_pred": CANDIDATES[int(np.argmax(fid))],
                           "classical_top2": [CANDIDATES[i] for i in np.argsort(cos)[-2:][::-1]],
                           "quantum_top2": [CANDIDATES[i] for i in np.argsort(fid)[-2:][::-1]],
                           "quantum_presence_pred": CANDIDATES[int(np.argmax(fidp))],
                           "quantum_presence_top2": [CANDIDATES[i] for i in np.argsort(fidp)[-2:][::-1]]}
        rows.append(entry)
    summary = {}
    for mode in ["sruti D (entered)", "v2 drone detector", "lowest sustained note"]:
        s = {}
        for m in ["classical", "quantum", "quantum_presence"]:
            hits = sum(r[mode][f"{m}_pred"] == r["raga"] for r in rows)
            top2 = sum(r["raga"] in r[mode][f"{m}_top2"] for r in rows)
            s[m] = {"correct": hits, "of": len(rows), "ci95": wilson_ci(hits, len(rows)), "top2": top2}
        s["tonic_within_40_cents"] = sum(r[mode]["tonic_error_cents"] < 40 for r in rows)
        summary[mode] = s
    out = {"source": "https://github.com/GaneshTS06/Raga-Classifier (audio/wav; no licence file)",
           "candidates": CANDIDATES, "summary": summary, "recordings": rows}
    Path(__file__).with_name("real_results.json").write_text(json.dumps(out, indent=2))
    for mode, s in summary.items():
        print(f"{mode:24s} tonic ok {s['tonic_within_40_cents']}/10 | classical {s['classical']['correct']}/10 "
              f"(top2 {s['classical']['top2']}) | quantum raw {s['quantum']['correct']}/10 (top2 {s['quantum']['top2']}) "
              f"| quantum presence {s['quantum_presence']['correct']}/10 (top2 {s['quantum_presence']['top2']})")
    for r in rows:
        m = r["sruti D (entered)"]
        print(f"  {r['raga']:18s} sruti-given -> classical {m['classical_pred']:16s} quantum {m['quantum_pred']:16s} "
              f"| drone tonic err {r['v2 drone detector']['tonic_error_cents']:6.1f}c | lowest-note err {r['lowest sustained note']['tonic_error_cents']:5.1f}c")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/workspace/Raga-Classifier/audio/wav")
