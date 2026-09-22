"""Synthetic raga-like audio for demos and tests (not a substitute for real recordings).

Generates stepwise phrases over a raga's swaras that resolve on Sa or Pa,
with a tanpura-like Sa-Pa drone, simple gamaka-like pitch oscillation and a
harmonic 'voice' timbre.
Run:  python -m app.synth out_dir   -> writes 10 demo WAVs (3 ragas + unknowns)
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .ragas import RAGAS


def synth_raga(raga: str, seconds: float = 60, tonic_hz: float = 146.83, sr: int = 22_050,
               seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    swaras = RAGAS[raga]["swaras"]
    scale = [s + 12 * o for o in (-1, 0, 1) for s in swaras] + [24]   # three octaves
    home = scale.index(0)
    n = int(seconds * sr)
    f = np.empty(n)
    pos, i = 0, home

    def note(semi, dur):
        nonlocal pos
        t = np.arange(min(int(sr * dur), n - pos)) / sr
        gamaka = 35 * np.sin(2 * np.pi * rng.uniform(4, 7) * t) * rng.random()   # cents
        f[pos:pos + len(t)] = tonic_hz * 2 ** ((semi * 100 + gamaka) / 1200)
        pos += len(t)

    while pos < n:
        # a phrase: stepwise movement through the raga's swaras ...
        for _ in range(rng.integers(4, 9)):
            if pos >= n:
                break
            i = int(np.clip(i + rng.choice([-2, -1, -1, 1, 1, 2]), 0, len(scale) - 1))
            note(scale[i], rng.uniform(0.2, 0.5))
        # ... resolving (nyasa) on Sa or Pa, held longer
        target = 7 if (7 in swaras and rng.random() < 0.35) else 0
        cands = [k for k, s in enumerate(scale) if s % 12 == target]
        i = min(cands, key=lambda k: abs(k - i))
        if pos < n:
            note(scale[i], rng.uniform(0.8, 1.6))
    phase = 2 * np.pi * np.cumsum(f) / sr
    y = sum((0.7 ** h) * np.sin((h + 1) * phase) for h in range(6))
    drone = 0.3 * (np.sin(2 * np.pi * tonic_hz / 2 * np.arange(n) / sr)
                    + np.sin(2 * np.pi * tonic_hz * 1.5 / 2 * np.arange(n) / sr))
    y = y + drone + 0.02 * rng.standard_normal(n)
    return (y / np.abs(y).max() * 0.9).astype(np.float32)


def wav_bytes(y: np.ndarray, sr: int = 22_050, stereo: bool = False) -> bytes:
    pcm = (y * 32767).astype(np.int16)
    if stereo:
        pcm = np.stack([pcm, pcm], axis=1)
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return buf.getvalue()


if __name__ == "__main__":
    # python -m app.synth OUT_DIR [--clean]
    # Default demo: three ragas that differ by a single swara (Shankarabharanam M1/N3,
    # Kalyani M2, Harikambhoji N2), 70 s each, with background noise at 5 dB SNR, so the
    # demo is a realistic test rather than an easy one. --clean gives the easy v1 set.
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    clean = "--clean" in sys.argv
    out = Path(args[0] if args else "demo_wavs")
    out.mkdir(parents=True, exist_ok=True)
    plan = ([("Shankarabharanam", 3), ("Kalyani", 3), ("Mayamalavagowla", 3), ("Kalyani", 1)] if clean else
            [("Shankarabharanam", 3), ("Kalyani", 3), ("Harikambhoji", 3), ("Kalyani", 1)])
    rng = np.random.default_rng(2026)
    srutis = [130.81, 146.83, 196.0, 220.0, 138.59]
    k = 0
    for raga, count in plan:
        for i in range(count):
            k += 1
            y = synth_raga(raga, 70, tonic_hz=146.83 if clean else srutis[k % len(srutis)], seed=100 + k)
            if not clean:
                y = y + rng.normal(0, np.sqrt(np.mean(y ** 2) / 10 ** 0.5), y.shape)
                y = (y / np.abs(y).max() * 0.9).astype(np.float32)
            (out / f"{k:02d}_{raga.lower()}.wav").write_bytes(wav_bytes(y, stereo=(k % 2 == 0)))
    print(f"wrote {k} files to {out} ({'clean' if clean else 'close ragas, 5 dB noise'})")
