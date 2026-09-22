"""WAV parsing, 60-second clipping and swara-profile features.

Pipeline for one upload
  1. parse the WAV (8/16/24/32-bit PCM or float), mix to mono
  2. resample to 16 kHz and cut a 60-second clip
  3. track the predominant pitch frame by frame (harmonic-sum salience)
  4. fold pitch to cents relative to the tonic (Sa) -> 120-bin histogram
  5. collapse to the 12 swarasthanas -> normalised swara profile in [0, 1]
  6. scale to rotation angles in [0, pi] for the quantum angle embedding

A raga is largely characterised by which swaras it uses and how much it
dwells on each, so the tonic-normalised swara profile is a compact and
well-established feature for raga recognition. Gamakas smear pitch between
swaras; the 10-cent histogram keeps that information before pooling.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from math import gcd
from typing import Optional

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

TARGET_SR = 16_000
CLIP_SECONDS = 60
MIN_SECONDS = 5

SWARA_NAMES = ["S", "R1", "R2/G1", "R3/G2", "G3", "M1",
               "M2", "P", "D1", "D2/N1", "D3/N2", "N3"]


class AudioError(ValueError):
    pass


@dataclass
class Clip:
    samples: np.ndarray       # float32 mono, TARGET_SR
    sample_rate: int
    duration: float
    source_sr: int
    source_channels: int
    spatial: dict = None      # stereo image of the original clip (before mono mixdown)


def parse_wav(data: bytes, start_sec: float = 0.0, clip_seconds: int = CLIP_SECONDS) -> Clip:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError("Not a WAV file (missing RIFF/WAVE header)")
    try:
        sr, raw = wavfile.read(io.BytesIO(data))
    except Exception as exc:  # malformed chunks, unsupported codecs
        raise AudioError(f"Could not parse WAV: {exc}") from exc

    channels = 1 if raw.ndim == 1 else raw.shape[1]
    x = raw.astype(np.float64)
    if raw.dtype == np.uint8:
        x = (x - 128.0) / 128.0
    elif np.issubdtype(raw.dtype, np.integer):
        x /= float(np.iinfo(raw.dtype).max)
    start = int(max(start_sec, 0) * sr)
    x = x[start: start + int(clip_seconds * sr)]
    spatial = stereo_image(x)
    if x.ndim == 2:
        x = x.mean(axis=1)

    if len(x) < MIN_SECONDS * sr:
        raise AudioError(f"Clip shorter than {MIN_SECONDS} s after the start offset")

    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g)
    peak = np.max(np.abs(x)) or 1.0
    x = (x / peak * 0.95).astype(np.float32)
    return Clip(x, TARGET_SR, len(x) / TARGET_SR, int(sr), int(channels), spatial)


def stereo_image(x: np.ndarray) -> dict:
    """Spatial metrics of a (possibly stereo) clip: correlation, width, balance."""
    if x.ndim == 1 or x.shape[1] < 2:
        return {"channels": 1, "correlation": 1.0, "width": 0.0, "balance_db": 0.0}
    L, R = x[:, 0], x[:, 1]
    mid, side = (L + R) / 2, (L - R) / 2
    eps = 1e-12
    corr = float(np.dot(L - L.mean(), R - R.mean()) /
                 (np.sqrt(np.sum((L - L.mean()) ** 2) * np.sum((R - R.mean()) ** 2)) + eps))
    return {"channels": int(x.shape[1]), "correlation": round(corr, 4),
            "width": round(float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + eps)), 4),
            "balance_db": round(float(10 * np.log10((np.mean(L ** 2) + eps) / (np.mean(R ** 2) + eps))), 3)}


def encode_wav(clip: Clip) -> bytes:
    """16-bit PCM WAV bytes for blob storage and browser playback."""
    buf = io.BytesIO()
    wavfile.write(buf, clip.sample_rate, (clip.samples * 32767).astype(np.int16))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Predominant pitch and swara profile
# ---------------------------------------------------------------------------
FRAME = 2048
HOP = 512
F_MIN, F_MAX = 70.0, 900.0
N_HARM = 5


def pitch_track(x: np.ndarray, sr: int = TARGET_SR):
    """Return (f0_hz, salience) per voiced frame using harmonic summation."""
    f0, sal, voiced = pitch_frames(x, sr)
    return f0[voiced], sal[voiced]


def pitch_frames(x: np.ndarray, sr: int = TARGET_SR):
    """Per-frame (f0_hz, salience, voiced mask); frame hop = HOP / sr seconds (32 ms)."""
    n_frames = 1 + (len(x) - FRAME) // HOP
    if n_frames <= 0:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(FRAME)[None, :]
    nfft = FRAME * 2
    mag = np.abs(np.fft.rfft(frames, n=nfft, axis=1))
    mag = np.log1p(mag / (mag.max() + 1e-12) * 1000)          # compress dynamics

    # candidate f0 grid in 10-cent steps
    cents = np.arange(0, 1200 * np.log2(F_MAX / F_MIN), 10)
    f0s = F_MIN * 2 ** (cents / 1200)
    weights = 0.8 ** np.arange(N_HARM)
    harm = np.arange(1, N_HARM + 1)
    bins = np.clip(np.rint(np.outer(f0s, harm) * nfft / sr).astype(int), 0, mag.shape[1] - 1)
    # energy half-way between harmonics means the candidate is a sub-harmonic
    # (e.g. a fifth or octave below the true pitch): penalise it
    mids = np.clip(np.rint(np.outer(f0s, harm - 0.5) * nfft / sr).astype(int), 0, mag.shape[1] - 1)
    salience = (mag[:, bins] * weights).sum(axis=2) - 0.7 * (mag[:, mids] * weights).sum(axis=2)

    best = salience.argmax(axis=1)
    sal = salience[np.arange(n_frames), best]
    energy = np.sqrt((frames ** 2).mean(axis=1))
    voiced = (energy > 0.1 * np.median(energy[energy > 0]) if np.any(energy > 0) else energy > 0) \
        & (sal > np.percentile(sal, 30))
    return f0s[best], sal, voiced


def _smooth120(h: np.ndarray, width: int = 3) -> np.ndarray:
    return np.convolve(np.tile(h, 3), np.ones(width) / width, "same")[120:240]


def estimate_tonic(hist120: np.ndarray) -> int:
    """Melody-only Sa estimate (v1): maximise weight at Sa plus Pa (700 cents above).

    Kept as a fallback for recordings without a drone. It fails on ragas
    without Pa (Hindolam, Abhogi) and under noise; see estimate_tonic_drone.
    """
    smooth = _smooth120(hist120)
    scores = [smooth[r] + 0.7 * smooth[(r + 70) % 120] for r in range(120)]
    return int(np.argmax(scores))


DRONE_FRAME = 8192          # 0.5 s frames: ~2 Hz resolution, refined by peak interpolation


def drone_chroma(x: np.ndarray, sr: int = TARGET_SR, fmin: float = 50, fmax: float = 1000) -> np.ndarray:
    """120-bin pitch-class energy of the *sustained* part of the signal.

    Carnatic performance is accompanied by a tanpura drone (Sa and Pa) that
    sounds continuously while the melody moves. The median magnitude across
    all frames keeps continuous components and suppresses the melody, so its
    spectral peaks are the drone. Peaks are located with parabolic
    interpolation because low notes need better than FFT-bin resolution.
    """
    frame, hop = DRONE_FRAME, DRONE_FRAME // 2
    n = 1 + (len(x) - frame) // hop
    if n < 3:
        return np.zeros(120)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    nfft = frame * 2
    med = np.median(np.abs(np.fft.rfft(x[idx] * np.hanning(frame), n=nfft, axis=1)), axis=0)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    k = np.arange(1, len(med) - 1)
    peaks = k[(med[k] > med[k - 1]) & (med[k] >= med[k + 1]) & (f[k] >= fmin) & (f[k] <= fmax)]
    if len(peaks) == 0:
        return np.zeros(120)
    a, b, c = (np.log(med[peaks + d] + 1e-12) for d in (-1, 0, 1))
    delta = np.clip(0.5 * (a - c) / (a - 2 * b + c + 1e-12), -0.5, 0.5)
    cents = 1200 * np.log2((peaks + delta) * sr / nfft / 55.0) % 1200
    return np.bincount(np.rint(cents / 10).astype(int) % 120, weights=med[peaks] ** 2, minlength=120)


def estimate_tonic_drone(drone120: np.ndarray, melody120: np.ndarray,
                         w_pa: float = 0.6, w_melody: float = 0.3) -> int:
    """Sa estimate (v2) combining the drone (Sa strongest, Pa a fifth above) with the melody.

    Weights were chosen on a separate tuning set (different seeds from the
    benchmark): 47/48 correct at 5 dB SNR on 15 s clips vs 29/48 for v1.
    """
    D = _smooth120(drone120, 5)
    H = _smooth120(melody120)
    D = D / (D.max() + 1e-12)
    H = H / (H.max() + 1e-12)
    scores = [D[r] + w_pa * D[(r + 70) % 120] + w_melody * (H[r] + 0.5 * H[(r + 70) % 120])
              for r in range(120)]
    return int(np.argmax(scores))


TONIC_METHOD = "drone"      # "drone" (v2, default) or "melody" (v1)


def swara_profile(x: np.ndarray, sr: int = TARGET_SR, tonic_hz: Optional[float] = None,
                  tonic_method: Optional[str] = None):
    f0, sal = pitch_track(x, sr)
    if len(f0) < 20:
        raise AudioError("Too little pitched content to extract a raga profile")
    ref = tonic_hz or 55.0                                        # A1 as arbitrary reference
    cents = (1200 * np.log2(f0 / ref)) % 1200
    hist = np.bincount(np.rint(cents / 10).astype(int) % 120, weights=sal, minlength=120)

    method = "user"
    if tonic_hz:
        shift, tonic_est = 0, float(tonic_hz)
    else:
        method = tonic_method or TONIC_METHOD
        shift = (estimate_tonic_drone(drone_chroma(x, sr), hist) if method == "drone"
                 else estimate_tonic(hist))
        tonic_est = ref * 2 ** (shift * 10 / 1200)
        while tonic_est < 100:                                    # report in a singing range
            tonic_est *= 2
    rotated = np.roll(hist, -shift)
    # swara k covers (100k - 50, 100k + 50] cents: roll by +5 bins so bins 0..9 = Sa
    swaras = np.roll(rotated, 5).reshape(12, 10).sum(axis=1)
    profile = swaras / (swaras.max() + 1e-12)
    # 24 quarter-tone bins of 50 cents: keeps where within a swara the pitch sits
    # (gamaka approach from above or below), which separates close ragas better
    quarter = np.roll(rotated, 2).reshape(24, 5).sum(axis=1)
    profile24 = quarter / (quarter.max() + 1e-12)
    return {
        "profile": profile.round(6).tolist(),
        "profile24": profile24.round(6).tolist(),
        "hist120": (rotated / (rotated.max() + 1e-12)).round(5).tolist(),
        "tonic_hz": round(float(tonic_est), 2),
        "tonic_source": "user" if tonic_hz else "estimated",
        "tonic_method": method,
        "voiced_frames": int(len(f0)),
    }


DEFAULT_BANDWIDTH = 0.3


def to_angles(profile, bandwidth: float = DEFAULT_BANDWIDTH, transform: str = "sqrt") -> np.ndarray:
    """Angle embedding: swara weight w in [0, 1] -> angle pi * bandwidth * sqrt(w).

    sqrt emphasises whether a swara is used at all over how long it is held,
    and the bandwidth keeps the fidelity kernel from collapsing to ~0 for
    every pair of different clips (exponential concentration).
    """
    w = np.clip(np.asarray(profile, dtype=float), 0, 1)
    return np.pi * bandwidth * (np.sqrt(w) if transform == "sqrt" else w)
