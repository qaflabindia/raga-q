# Raga-Q: a hybrid quantum–classical Carnatic raga classifier

[![Licence: CC BY-NC 4.0](https://img.shields.io/badge/Licence-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

Upload up to 10 WAV recordings. Each one is cut to a 60-second clip and stored as a blob in PostgreSQL. The app turns each clip into a swara profile, angle-encodes it into qubits, and classifies the raga with a quantum fidelity kernel on whichever quantum service you choose.

```
React + Tailwind UI ──► FastAPI middleware ──► PostgreSQL (BYTEA audio blobs, JSONB features/results)
                              │
                              └─► Quantum layer (provider-agnostic)
                                    local numpy sim · Qiskit Aer · IBM Quantum · Braket local · Braket managed
```

## Quick start

```bash
cp .env.example .env            # add IBM / AWS credentials only if you will use hardware
docker compose up --build       # UI http://localhost:8080 · API docs http://localhost:8000/docs
```

Without Docker:

```bash
# database
createdb ragaq && psql ragaq -f api/schema.sql
# middleware
cd api && pip install -r requirements.txt -r requirements-quantum.txt
DATABASE_URL=postgresql+psycopg://USER:PASS@localhost:5432/ragaq uvicorn app.main:app --reload
# front end (separate terminal)
cd web && npm install && npm run dev          # http://localhost:5173, proxies /api to :8000
```

No recordings to hand? `cd api && python -m app.synth demo_wavs` writes 10 synthetic 70-second WAVs covering 3 ragas.

## Using it

1. **Upload**: drop up to 10 `.wav` files. For each file you can set a raga label (for training) and the sruti (Sa). Leave the label blank for clips you want classified.
2. **Library**: listen to the stored 60-second clips, fix labels, and check each clip's swara profile.
3. **Train**: choose a backend, qubits, layers, bandwidth and shots. The panel shows how many circuits the run needs, then reports leave-one-out accuracy for the quantum kernel next to a classical RBF baseline, a kernel heat-map, and an example OpenQASM 3 circuit.
4. **Classify**: select clips and a trained model. Each result shows the predicted raga and a relative similarity score for every raga. It also warns you when the clip was part of the training set.

## How it works

| Stage | File | What happens |
|---|---|---|
| WAV parsing | `api/app/audio.py` | RIFF check; 8/16/24/32-bit PCM or float; mono mix; resample to 16 kHz; take 60 s from the chosen start offset (minimum 5 s) |
| Blob storage | `api/app/db.py`, `schema.sql` | Clip re-encoded as 16-bit PCM WAV (≈1.9 MB for 60 s) in `audio_clips.audio_wav BYTEA` |
| Pitch | `audio.py: pitch_track` | Harmonic-sum salience over a 10-cent grid, with a sub-harmonic penalty to avoid errors a fifth or an octave low |
| Tonic | `audio.py: estimate_tonic` | Uses the sruti you enter; otherwise a heuristic that maximises Sa + Pa weight |
| Features | `audio.py: swara_profile` | 120-bin (10-cent) pitch histogram relative to Sa, pooled into 12 swarasthanas and normalised to [0, 1] |
| Angle embedding | `audio.py: to_angles`, `quantum/circuit.py` | θ = π · bandwidth · √w. With 6 qubits each qubit carries two swaras (RY, RZ) after an H layer, followed by a CNOT ring; `layers` re-uploads the data |
| Quantum kernel | `classifier.py` | Circuit U(x)U†(y) for every pair; P(000000) = \|⟨φ(y)\|φ(x)⟩\|². Training on n clips takes n(n−1)/2 circuits; classifying one clip takes n circuits |
| Classifier | `classifier.py` | SVM on the precomputed kernel (shot noise repaired to positive semi-definite) |

### Provider-agnostic quantum layer

Circuits are built once in a small neutral form (`quantum/circuit.py`). Each provider translates them for its own SDK. The only thing a provider must return is the all-zeros probability, so differences in qubit bit-ordering between providers don't matter.

| id | Service | Setup |
|---|---|---|
| `local` | numpy state-vector simulator | none (`shots=0` gives exact values) |
| `qiskit-aer` | Qiskit Aer | `requirements-quantum.txt` |
| `ibm` | IBM Quantum hardware, run in **Batch** mode with SamplerV2 | `QISKIT_IBM_TOKEN` or a saved account; optional `IBM_BACKEND` |
| `braket-local` | Amazon Braket local simulator | `amazon-braket-sdk` |
| `braket` | Any Braket device (SV1, IonQ, Rigetti, IQM…) via `run_batch`, cost logged with `Tracker` | `BRAKET_DEVICE_ARN` + AWS credentials |

To add another provider (Azure Quantum, Quantinuum, an on-premise QPU), subclass `QuantumBackend`, implement `zero_probabilities()`, and register it in `backends.py`.

### Which backend to choose

- **Development and demos: `local`.** It is instant and free.
- **Before using hardware: `qiskit-aer` or `braket-local`**, to check that the SDK paths work.
- **Hardware: `ibm`** gives the cheapest access to real noise and records the device calibration time.
- **Managed simulators and several hardware vendors behind one billing account: `braket`.** Use SV1 first, then a QPU.

Budget for hardware before you run it. 10 clips mean 45 training circuits plus 10 per classified clip. The circuits have 6 qubits and 12 CNOTs, so they are shallow enough for current devices, but noise lowers every kernel value (on a noisy fake IBM device an identical pair read 0.94 instead of 1.0). Train and classify on the same backend so the noise affects both sides equally.

## Operations (mapped to Chapter 30.5)

| Area | What the app does |
|---|---|
| Credentials | Only environment variables or a saved account; tokens never pass through the API or the UI |
| Reproducibility | Every model and prediction stores backend, shots, qubits, layers, bandwidth, the kernel matrix and run metadata (device, job id, calibration time, timestamp) |
| Portability | An OpenQASM 3 export of an example circuit is saved with each run |
| Benchmarking | Every training run reports a classical RBF-SVM baseline on the same features |
| Cost control | Circuit counts are shown before you run; Braket cost is captured by `Tracker` |
| Testing in CI | `pytest` runs on the simulator only (`.github/workflows/ci.yml`) |

## Tested so far

- `pytest`: 12 tests pass. They cover the WAV parser, 60-second clipping, the simulator, the kernel, QASM export, tonic detection, end-to-end classification and the HTTP API.
- Live run against PostgreSQL 16: 10 files uploaded and stored as blobs, a model trained, and a held-out clip classified correctly through the UI.
- Kernel values from `local`, `qiskit-aer` and `braket-local` agree within shot noise.
- The IBM adapter was run on a noisy fake device (`FakeNairobiV2`). It has **not** been run on real IBM or Braket hardware, which needs your credentials.
- Synthetic benchmark (12 ragas × 4 clips, 60 s): leave-one-out accuracy was 100% with the tonic supplied and 97.9% with it auto-detected. **The classical RBF baseline scored exactly the same.**

## Limitations

- **No quantum advantage has been shown.** On these 12-dimensional features the classical baseline matches the quantum kernel. The app lets you measure the comparison honestly; it does not claim a speed-up.
- **The synthetic audio is not real music.** Before relying on accuracy figures, validate on real recordings (for example the CompMusic Carnatic dataset).
- **Swara profiles cannot separate ragas that use the same swaras** but differ in phrasing, gamaka or arohana/avarohana (for example Arabhi and Devagandhari, two janyas of Shankarabharanam). That needs sequence features.
- **Auto tonic detection can land on Ma instead of Sa.** Enter the sruti when you know it.
- **Hardware requests block until the job finishes.** For production use, move quantum calls to a job queue (Celery/RQ) and poll for results.

## Benchmark: classical ML vs quantum ML

`cd api && python -m bench.benchmark` rebuilds `bench/results.json`. It compares 5 classical models (logistic regression, k-NN, linear SVM, RBF SVM, random forest) with the quantum kernel SVM (exact, 1,024 shots, 256 shots, and a noisy fake IBM device). The protocol is repeated stratified 3-fold cross-validation, 6 clips per raga.

| Condition | Best classical accuracy | Quantum kernel accuracy |
|---|---|---|
| A: 12 ragas, 60 s, sruti given, clean | 100% (4 of 5 models) | 100% |
| B: 12 ragas, 15 s, auto sruti, 5 dB noise | 67.1% (random forest) | 58.8–60.7% |
| C: 6 close ragas, 15 s, auto sruti, 5 dB noise | 59.3% (random forest) | 50.0–54.6% (noisy device 52.8%) |

The quantum kernel correlates at 0.995 with a classical RBF kernel on the same features, which explains why the two score so closely. Screenshots of the app are in `docs/screenshots/`.

## v2: fine-tuning and rich metrics

- **Drone-based tonic detection** (`audio.py: drone_chroma, estimate_tonic_drone`) finds Sa from the tanpura. The median spectrum over 0.5 s frames keeps sustained tones, and peaks are located with parabolic interpolation. On noisy 15 s clips it gets 68/72 right, against 51/72 for the v1 melody heuristic.
- **Rich metrics** (`features.py`): 93 per clip, in five groups: tonal, temporal, vocal, core spectral and spatial. They are stored with each clip and shown in the UI's Metrics panel.
- **Training options:** `feature_set` (swara12 | swara24 | rich), `entangler` (cx | zz), `C`, and `auto_tune`. Auto-tune runs a 64-setting leave-one-out search on the free exact simulator, and tunes the classical baseline the same way. Metrics reported: accuracy, balanced accuracy, macro-F1, MCC and Cohen's kappa.
- **Benchmarks:** `python -m bench.tune` (nested-CV tuning, writes `bench/tuning_results.json`) and `python -m bench.rich` (feature-group ablation with advanced metrics, writes `bench/rich_results.json`).

| Condition | v1 QSVM | v2 tonic, default QSVM | v2 tuned QSVM (1,024 shots) | Tuned random forest |
|---|---|---|---|---|
| B: 12 ragas, 15 s, auto sruti, 5 dB noise | 58.8% | 84.3% | 85.2% | 89.3% |
| C: 6 close ragas, same degradation | 54.6% | 79.6% | 75.9% | 87.0% |

**Recommended:** 12-bin swara profile, drone tonic (or enter the sruti), 6 qubits, 1 layer, and auto-tune. Use the rich metrics for quality control rather than as classifier input: in every test they lowered accuracy for all models.

**Upgrading a v1 database:** the API adds the `quantum_models.config` column on startup, or you can run `schema.sql` again. Clips uploaded before v2 have no rich metrics; re-upload them to compute them.

## Honest accuracy reporting

- **Nested scoring.** Auto-tune reports nested leave-one-out accuracy: each clip is predicted by settings chosen without it, and the classical baseline is scored the same way. Scoring settings on the clips that chose them is optimistic by construction. With random labels it reported 100% on three of three seeds, while nested scoring gave 42–67% (chance 33%). `tests/test_pipeline.py::test_nested_estimate_is_not_fooled_by_random_labels` guards this.
- **Intervals and warnings.** Every accuracy carries a 95% Wilson interval. Below 30 clips, or 5 per raga, the app flags the result as a smoke test.

## Real recordings (zero-shot)

`python -m bench.real_zero_shot <folder>` evaluates the 10 WAVs in [GaneshTS06/Raga-Classifier](https://github.com/GaneshTS06/Raga-Classifier) (`audio/wav`, one scale recording per raga). The repository has no licence file, so the audio is **not** included here; clone it yourself. There is one recording per raga, so nothing is trained on them: each profile is matched to each raga's textbook swara set. In the app, choose "Zero-shot: textbook swara sets" in step 3.

| How Sa was found | Classical | Quantum (raw) | Quantum (presence ≥ 0.05) |
|---|---|---|---|
| Sruti entered (D) | 10/10 | 9/10 | 10/10 |
| Lowest sustained note | 9/10 | 8/10 | 9/10 |
| v2 drone detector (no drone in these files) | 8/10 | 7/10 | 7/10 |

- 10/10 has a 95% interval of 72–100%.
- The presence threshold was chosen on synthetic data after the raw run showed a subset error (Shankarabharanam called Mohanam), so the presence figure is not fully blind.
- Scale renditions are the easiest raga audio, so treat these figures as an upper bound for concert recordings.

## v3: projected quantum kernel (Ch. 30.17)

The app now defaults to the **projected quantum kernel**: each clip's circuit (24 quarter-tone
bins on 12 qubits, ZZ entangler, 1 layer, bandwidth 0.8) is measured in the X, Y and Z bases,
and clips are compared with a Gaussian kernel on the per-qubit Bloch vectors (gamma x 1/median).
Training runs 3 circuits per clip instead of one per pair; classifying a clip runs 3 circuits.
Every backend now implements `run_counts`; `qubit_zero_marginals` turns counts into Bloch vectors.

Fair search (`bench/advantage.py`, exploratory; `bench/confirm.py`, pre-registered on fresh clips):
* PQK beats the classical RBF kernel at every few-shot size (+1.7 to +4.4 points, p <= 0.0002).
* 6 close ragas, 2-6 clips per raga: PQK beats the best classical model (+1.3 to +2.4 points;
  k=2 and k=6 significant after Holm correction).
* 10 clips per raga: PQK ties the best tuned classical model (95.0% vs 95.0%/96.8%, McNemar p >= 0.66).
* This is a better feature map, not a quantum computational advantage: 12 qubits simulate exactly.

## Licence

Free for individuals. Commercial use is prohibited.

This work is licensed under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) (CC BY-NC 4.0). You may copy, share and adapt it for non-commercial purposes if you give credit. See [LICENSE](LICENSE).
