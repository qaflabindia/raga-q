"""Rich audio metrics for Raga-Q, grouped by what they describe.

  tonal     where the melody sits relative to Sa: 12- and 24-bin swara profiles,
            octave register, gamaka (off-grid pitch), profile entropy, drone clarity
  temporal  how the melody moves in time: note rate and durations, nyasa (resting
            swara) profile, stepwise/leap/ascending ratios, transition entropy, pitch velocity
  vocal     properties of the voice: vibrato/oscillation rate and extent, tessitura
            (range and median register), voiced ratio, harmonicity
  core      signal-level spectral descriptors: loudness, centroid, roll-off,
            flatness, zero-crossing rate, spectral flux, 13 MFCC means
  spatial   stereo image of the original file: inter-channel correlation, width, balance

Only tonal and temporal metrics describe the raga itself. Vocal, core and
spatial metrics describe the performer, instrument and recording; they are
useful for quality control and diagnostics but can let a model learn the
recording set-up instead of the raga, so the benchmark tests them separately.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.fft import dct

from .audio import (HOP, TARGET_SR, drone_chroma, estimate_tonic, estimate_tonic_drone,
                    pitch_frames)

FRAME_S = HOP / TARGET_SR          # 32 ms per pitch frame
GROUPS = ["tonal", "temporal", "vocal", "core", "spatial"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def _segments(labels: np.ndarray, valid: np.ndarray):
    """Runs of identical swara labels over valid frames -> list of (label, start, length)."""
    segs, start = [], None
    for i in range(len(labels) + 1):
        cur = labels[i] if i < len(labels) and valid[i] else None
        prev = labels[i - 1] if i > 0 and valid[i - 1] else None
        if start is not None and cur != prev:
            segs.append((prev, start, i - start))
            start = None
        if cur is not None and start is None:
            start = i
    return segs


def _mel_filterbank(sr: int, nfft: int, n_mels: int = 26, fmin: float = 50, fmax: Optional[float] = None):
    fmax = fmax or sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        if c > l:
            fb[m - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[m - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


# ---------------------------------------------------------------------------
# main extractor
# ---------------------------------------------------------------------------
def extract(x: np.ndarray, sr: int = TARGET_SR, tonic_hz: Optional[float] = None,
            spatial: Optional[dict] = None, tonic_method: str = "drone") -> Dict[str, Dict[str, object]]:
    """Return {group: {metric: value or list}} for one mono clip."""
    f0, sal, voiced = pitch_frames(x, sr)
    if voiced.sum() < 20:
        raise ValueError("Too little pitched content for rich metrics")
    ref = tonic_hz or 55.0
    cents_abs = 1200 * np.log2(np.maximum(f0, 1e-6) / ref)             # unfolded, relative to ref
    folded = cents_abs % 1200
    hist = np.bincount(np.rint(folded[voiced] / 10).astype(int) % 120, weights=sal[voiced], minlength=120)
    D = drone_chroma(x, sr)
    if tonic_hz:
        shift = 0
    else:
        shift = estimate_tonic_drone(D, hist) if tonic_method == "drone" else estimate_tonic(hist)
    rel = cents_abs - shift * 10                                     # cents above (estimated) Sa
    # The octave of Sa is arbitrary (a sruti menu spans one octave; female singers sit an
    # octave above male singers), so define the middle octave from the melody itself:
    # shift by whole octaves until the median voiced pitch lies in [-500, +700) cents.
    rel = rel - 1200 * np.floor((np.median(rel[voiced]) + 500) / 1200)
    relf = rel % 1200
    rot = np.roll(hist, -shift)

    # ---------------- tonal ----------------
    sw12 = np.roll(rot, 5).reshape(12, 10).sum(1)
    sw24 = np.roll(rot, 2).reshape(24, 5).sum(1)
    swara_idx = np.rint(relf / 100).astype(int) % 12                 # nearest swara per frame
    dev = ((relf + 50) % 100) - 50                                   # cents from nearest swara centre
    v = voiced
    octave = np.floor((rel[v] + 50) / 1200).astype(int)             # 0 = middle (madhya) octave
    Dn = D / (D.sum() + 1e-12)
    tonal = {
        "swara12": (sw12 / (sw12.max() + 1e-12)).round(5).tolist(),
        "swara24": (sw24 / (sw24.max() + 1e-12)).round(5).tolist(),
        "register_lower": round(float(np.mean(octave < 0)), 4),
        "register_middle": round(float(np.mean(octave == 0)), 4),
        "register_upper": round(float(np.mean(octave > 0)), 4),
        "gamaka_offgrid_ratio": round(float(np.mean(np.abs(dev[v]) > 30)), 4),
        "gamaka_mean_abs_dev_cents": round(float(np.mean(np.abs(dev[v]))), 3),
        "profile_entropy_bits": round(_entropy(sw12), 4),
        "drone_clarity": round(float(np.sort(Dn)[-6:].sum()), 4),     # energy share of top 6 of 120 bins
    }

    # ---------------- temporal ----------------
    segs = [s for s in _segments(swara_idx, v) if s[2] >= 2]          # notes of >= 64 ms
    durs = np.array([s[2] for s in segs]) * FRAME_S
    notes = [s[0] for s in segs]
    long_mask = durs >= 0.6
    nyasa = np.bincount([n for n, lm in zip(notes, long_mask) if lm], minlength=12).astype(float)
    trans = np.zeros((12, 12))
    steps = []
    for (a, sa, la), (b, sb, lb) in zip(segs[:-1], segs[1:]):
        if sb - (sa + la) <= 10:                                     # consecutive within ~0.3 s
            trans[a, b] += 1
            ma = np.median(rel[sa:sa + la]); mb = np.median(rel[sb:sb + lb])
            steps.append((mb - ma) / 100)
    steps = np.array(steps)                                          # may be empty: reported as None
    dcent = np.abs(np.diff(rel))[(v[1:] & v[:-1])]
    dur_total = len(x) / sr
    temporal = {
        "note_rate_per_s": round(len(segs) / dur_total, 4),
        "note_duration_mean_s": round(float(durs.mean()) if len(durs) else 0.0, 4),
        "note_duration_std_s": round(float(durs.std()) if len(durs) else 0.0, 4),
        "long_note_ratio": round(float(long_mask.mean()) if len(durs) else 0.0, 4),
        "nyasa12": (nyasa / (nyasa.max() + 1e-12)).round(5).tolist(),
        "stepwise_ratio": round(float(np.mean(np.abs(steps) <= 2.5)), 4) if len(steps) else None,
        "leap_ratio": round(float(np.mean(np.abs(steps) > 4.5)), 4) if len(steps) else None,
        "ascending_ratio": round(float(np.mean(steps > 0.5)), 4) if len(steps) else None,
        "transition_entropy_bits": round(_entropy(trans.ravel()), 4) if trans.sum() else None,
        "pitch_velocity_cents_per_s": round(float(np.mean(np.minimum(dcent, 600)) / FRAME_S), 3) if len(dcent) else None,
    }

    # ---------------- vocal ----------------
    rates, extents = [], []
    for _, s, L in segs:
        if L * FRAME_S < 0.4:
            continue
        seg = rel[s:s + L]
        seg = seg - np.polyval(np.polyfit(np.arange(L), seg, 1), np.arange(L))   # remove glide
        zc = np.sum(np.diff(np.sign(seg)) != 0)
        rates.append(zc / 2 / (L * FRAME_S)); extents.append(np.std(seg))
    vocal = {
        "oscillation_rate_hz": round(float(np.median(rates)) if rates else 0.0, 3),
        "oscillation_extent_cents": round(float(np.median(extents)) if extents else 0.0, 3),
        "range_semitones": round(float((np.percentile(rel[v], 95) - np.percentile(rel[v], 5)) / 100), 3),
        "median_register_semitones": round(float(np.median(rel[v]) / 100), 3),
        "voiced_ratio": round(float(v.mean()), 4),
        "harmonicity": round(float(np.median(sal[v]) / (np.median(np.abs(sal)) + 1e-12)), 4),
    }

    # ---------------- core ----------------
    frame = 1024
    n = 1 + (len(x) - frame) // HOP
    idx = np.arange(frame)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(frame)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1)) + 1e-9
    centroid = (P * freqs).sum(1) / P.sum(1)
    cum = np.cumsum(P, 1)
    rolloff = freqs[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]
    flat = np.exp(np.mean(np.log(P), 1)) / np.mean(P, 1)
    zcr = np.mean(np.abs(np.diff(np.sign(x[idx]), axis=1)) > 0, axis=1)
    mag = np.sqrt(P)
    flux = np.sqrt((np.diff(mag / (mag.sum(1, keepdims=True)), axis=0) ** 2).sum(1))
    mfcc = dct(np.log(P @ _mel_filterbank(sr, frame).T + 1e-10), type=2, axis=1, norm="ortho")[:, :13]
    core = {
        "loudness_mean_db": round(float(np.mean(20 * np.log10(rms))), 3),
        "loudness_std_db": round(float(np.std(20 * np.log10(rms))), 3),
        "spectral_centroid_hz": round(float(np.mean(centroid)), 2),
        "spectral_rolloff_hz": round(float(np.mean(rolloff)), 2),
        "spectral_flatness": round(float(np.mean(flat)), 5),
        "zero_crossing_rate": round(float(np.mean(zcr)), 5),
        "spectral_flux": round(float(np.mean(flux)), 5),
        "mfcc_mean": np.mean(mfcc, 0).round(4).tolist(),
    }

    sp = spatial or {"channels": 1, "correlation": 1.0, "width": 0.0, "balance_db": 0.0}
    spatial_m = {"channels": sp["channels"], "correlation": sp["correlation"],
                 "width": sp["width"], "balance_db": sp["balance_db"]}

    return {"tonal": tonal, "temporal": temporal, "vocal": vocal, "core": core, "spatial": spatial_m}


def vectorise(metrics: Dict[str, Dict[str, object]], groups: List[str]) -> np.ndarray:
    """Flatten the chosen groups into one numeric vector (lists expanded in order)."""
    out = []
    for g in groups:
        for k, val in metrics[g].items():
            if k == "channels":
                continue
            out.extend(val if isinstance(val, list) else [0.0 if val is None else val])
    return np.asarray(out, dtype=float)


def names(metrics: Dict[str, Dict[str, object]], groups: List[str]) -> List[str]:
    out = []
    for g in groups:
        for k, val in metrics[g].items():
            if k == "channels":
                continue
            out.extend([f"{g}.{k}[{i}]" for i in range(len(val))] if isinstance(val, list) else [f"{g}.{k}"])
    return out
