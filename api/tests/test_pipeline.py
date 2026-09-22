"""Simulator-only tests: run with `pytest -q` in CI, no hardware or network needed."""
import numpy as np
import pytest

from app.audio import AudioError, encode_wav, parse_wav, swara_profile, to_angles
from app.classifier import loo_accuracy, predict, train_kernel, kernel_row
from app.quantum import angle_feature_map, get_backend, kernel_circuit
from app.quantum.backends import simulate_statevector
from app.synth import synth_raga, wav_bytes


def test_simulator_bell_state():
    from app.quantum.circuit import Circuit
    psi = simulate_statevector(Circuit(2).h(0).cx(0, 1))
    probs = np.abs(psi) ** 2
    assert np.allclose(probs, [0.5, 0, 0, 0.5])


def test_kernel_is_one_for_identical_inputs_and_less_otherwise():
    be = get_backend("local")
    x = to_angles(np.linspace(0, 1, 12))
    y = to_angles(np.linspace(1, 0, 12))
    same, diff = be.zero_probabilities([kernel_circuit(x, x, 6, 2), kernel_circuit(x, y, 6, 2)], 0)
    assert same == pytest.approx(1.0)
    assert diff < 0.9


def test_qasm_export():
    qasm = angle_feature_map(to_angles(np.ones(12) * 0.5), 6, 1).to_qasm3()
    assert qasm.startswith("OPENQASM 3.0;") and "cx q[5], q[0];" in qasm


def test_parse_wav_clips_to_60_seconds_and_mono():
    raw = wav_bytes(synth_raga("Kalyani", 75, seed=1), stereo=True)
    clip = parse_wav(raw)
    assert clip.source_channels == 2 and clip.sample_rate == 16_000
    assert clip.duration == pytest.approx(60, abs=0.01)
    assert encode_wav(clip)[:4] == b"RIFF"


def test_rejects_non_wav():
    with pytest.raises(AudioError):
        parse_wav(b"ID3 not a wav file at all.......")


def test_swara_profile_finds_raga_swaras_with_known_tonic():
    clip = parse_wav(wav_bytes(synth_raga("Mayamalavagowla", 30, seed=3)))
    prof = np.array(swara_profile(clip.samples, tonic_hz=146.83)["profile"])
    top7 = set(np.argsort(prof)[-7:])
    assert top7 == {0, 1, 4, 5, 7, 8, 11}


@pytest.mark.parametrize("raga", ["Shankarabharanam", "Kalyani", "Hanumatodi", "Mohanam"])
def test_tonic_estimation_close_to_true_sa(raga):
    clip = parse_wav(wav_bytes(synth_raga(raga, 40, seed=4)))
    t = swara_profile(clip.samples)["tonic_hz"]
    cents = 1200 * np.log2(t / 146.83) % 1200
    assert min(cents, 1200 - cents) < 40


def test_end_to_end_quantum_classification():
    ragas = ["Shankarabharanam", "Kalyani", "Mayamalavagowla", "Kharaharapriya"]
    X, y = [], []
    for r in ragas:
        for s in range(3):
            clip = parse_wav(wav_bytes(synth_raga(r, 20, seed=10 * ragas.index(r) + s)))
            X.append(swara_profile(clip.samples, tonic_hz=146.83)["profile"]); y.append(r)
    be = get_backend("local")
    K, circuits = train_kernel(be, X, 6, 1, shots=2048)
    assert len(circuits) == 12 * 11 // 2
    assert loo_accuracy(K, y) >= 0.8
    test = parse_wav(wav_bytes(synth_raga("Kalyani", 20, seed=999)))
    row, _ = kernel_row(be, swara_profile(test.samples, tonic_hz=146.83)["profile"], X, 6, 1, 2048)
    assert predict(K, y, row)["raga"] == "Kalyani"


def test_nested_estimate_is_not_fooled_by_random_labels():
    """With random labels there is nothing to learn: the tuned-on-the-same-clips score
    looks good, the nested score stays near chance (1/3). This is why the app reports
    the nested figure."""
    from app.classifier import advanced_metrics, auto_tune, wilson_ci
    rng = np.random.default_rng(0)
    Z = rng.random((12, 12))
    y = np.array(["A", "B", "C"] * 4)
    t = auto_tune(Z, y, 6, "sqrt")
    nested = advanced_metrics(y, t["nested_predictions"])["accuracy"]
    assert t["selection_accuracy_optimistic"] >= 0.5
    assert nested <= 0.5
    assert nested < t["selection_accuracy_optimistic"]
    assert wilson_ci(9, 9)[0] < 0.75            # 9/9 correct is still compatible with ~70%
