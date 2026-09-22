"""Raga-Q middleware: FastAPI service between the React UI, PostgreSQL and the
quantum backends."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import classifier
from .audio import CLIP_SECONDS, SWARA_NAMES, AudioError, encode_wav, parse_wav, swara_profile
from .features import extract as extract_metrics
from .db import AudioClip, Prediction, QuantumModel, get_session, init_db
from .quantum import available_backends, get_backend
from .ragas import RAGAS

MAX_FILES = 10
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
DEFAULT_BACKEND = os.getenv("QUANTUM_BACKEND", "local")

@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield


app = FastAPI(title="Raga-Q API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


def clip_json(c: AudioClip) -> dict:
    return {"id": c.id, "filename": c.filename, "raga_label": c.raga_label,
            "duration_sec": round(c.duration_sec, 2), "sample_rate": c.sample_rate,
            "source_sample_rate": c.source_sample_rate, "source_channels": c.source_channels,
            "start_offset_sec": c.start_offset_sec, "tonic_hz": c.tonic_hz,
            "tonic_source": c.tonic_source, "tonic_method": c.features.get("tonic_method", "melody"),
            "profile": c.features["profile"], "profile24": c.features.get("profile24"),
            "metrics": c.features.get("metrics"),
            "blob_bytes": len(c.audio_wav), "created_at": c.created_at.isoformat()}


def model_json(m: QuantumModel) -> dict:
    return {"id": m.id, "name": m.name, "backend": m.backend, "n_qubits": m.n_qubits,
            "layers": m.layers, "bandwidth": m.bandwidth, "shots": m.shots, "ragas": sorted(set(m.train_labels)),
            "config": {k: v for k, v in (m.config or {}).items() if k not in ("pipeline", "train_bloch")},
            "n_train": len(m.train_labels), "metrics": m.metrics,
            "run_metadata": m.run_metadata, "created_at": m.created_at.isoformat()}


# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    return {"ragas": RAGAS, "swaras": SWARA_NAMES, "max_files": MAX_FILES,
            "feature_sets": classifier.FEATURE_SETS, "tune_grid": classifier.TUNE_GRID,
            "kernels": {"fidelity": "Fidelity kernel |<phi(x)|phi(y)>|^2 - one circuit per pair of clips",
                        "projected": "Projected kernel on per-qubit Bloch vectors - 3 circuits per clip"},
            "pqk_default": classifier.PQK_DEFAULT,
            "clip_seconds": CLIP_SECONDS, "default_backend": DEFAULT_BACKEND}


@app.get("/api/backends")
def backends():
    return available_backends()


# ---------------------------------------------------------------------------
# Clips (audio blobs)
# ---------------------------------------------------------------------------
@app.post("/api/clips")
async def upload_clips(files: List[UploadFile] = File(...),
                       labels: Optional[List[str]] = Form(None),
                       tonics: Optional[List[str]] = Form(None),
                       start_sec: float = Form(0.0),
                       db: Session = Depends(get_session)):
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Select at most {MAX_FILES} WAV files per upload")
    saved, errors = [], []
    for i, f in enumerate(files):
        data = await f.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            errors.append({"filename": f.filename, "error": f"Larger than {MAX_UPLOAD_MB} MB"})
            continue
        label = (labels[i].strip() if labels and i < len(labels) and labels[i] else None)
        tonic = None
        if tonics and i < len(tonics) and tonics[i]:
            try:
                tonic = float(tonics[i])
            except ValueError:
                errors.append({"filename": f.filename, "error": "Tonic must be a number in Hz"})
                continue
        try:
            clip = parse_wav(data, start_sec=start_sec)
            feats = swara_profile(clip.samples, clip.sample_rate, tonic_hz=tonic)
            # tonal, temporal, vocal, core and spatial metrics, relative to the same Sa
            feats["metrics"] = extract_metrics(clip.samples, clip.sample_rate, tonic_hz=feats["tonic_hz"],
                                               spatial=clip.spatial)
        except (AudioError, ValueError) as exc:
            errors.append({"filename": f.filename, "error": str(exc)})
            continue
        row = AudioClip(filename=f.filename or f"clip_{i}.wav", raga_label=label,
                        audio_wav=encode_wav(clip), sample_rate=clip.sample_rate,
                        duration_sec=clip.duration, source_sample_rate=clip.source_sr,
                        source_channels=clip.source_channels, start_offset_sec=start_sec,
                        tonic_hz=feats["tonic_hz"], tonic_source=feats["tonic_source"],
                        features=feats)
        db.add(row)
        db.flush()
        saved.append(clip_json(row))
    db.commit()
    return {"saved": saved, "errors": errors}


@app.get("/api/clips")
def list_clips(db: Session = Depends(get_session)):
    rows = db.scalars(select(AudioClip).order_by(AudioClip.id.desc())).all()
    return [clip_json(c) for c in rows]


@app.get("/api/clips/{clip_id}/audio")
def clip_audio(clip_id: int, db: Session = Depends(get_session)):
    c = db.get(AudioClip, clip_id)
    if not c:
        raise HTTPException(404, "Clip not found")
    return Response(c.audio_wav, media_type="audio/wav",
                    headers={"Content-Disposition": f'inline; filename="clip_{clip_id}.wav"'})


class ClipPatch(BaseModel):
    raga_label: Optional[str] = None


@app.patch("/api/clips/{clip_id}")
def update_clip(clip_id: int, body: ClipPatch, db: Session = Depends(get_session)):
    c = db.get(AudioClip, clip_id)
    if not c:
        raise HTTPException(404, "Clip not found")
    c.raga_label = (body.raga_label or "").strip() or None
    db.commit()
    return clip_json(c)


@app.delete("/api/clips/{clip_id}")
def delete_clip(clip_id: int, db: Session = Depends(get_session)):
    c = db.get(AudioClip, clip_id)
    if not c:
        raise HTTPException(404, "Clip not found")
    db.delete(c)
    db.commit()
    return {"deleted": clip_id}


# ---------------------------------------------------------------------------
# Quantum training and classification
# ---------------------------------------------------------------------------
class TrainRequest(BaseModel):
    clip_ids: Optional[List[int]] = None          # default: every labelled clip
    backend: str = DEFAULT_BACKEND
    n_qubits: int = Field(6, ge=2, le=12)
    layers: int = Field(1, ge=1, le=4)
    bandwidth: float = Field(0.3, gt=0, le=1.0)   # angle = pi * bandwidth * sqrt(swara weight)
    shots: int = Field(1024, ge=0, le=100_000)    # 0 = exact (local simulator only)
    name: Optional[str] = None
    feature_set: str = "swara12"                  # swara12 | swara24 | rich
    entangler: str = "cx"                         # cx | zz
    C: float = Field(1.0, gt=0, le=1000)          # SVM regularisation
    auto_tune: bool = False                       # choose layers/entangler/bandwidth/C on the exact simulator first
    templates: Optional[List[str]] = None         # zero-shot: train on textbook swara sets of these ragas
    kernel: str = "fidelity"                      # fidelity | projected (Bloch-vector kernel, Ch. 30.17)
    gamma: float = Field(1.0, gt=0, le=100)       # projected kernel width, x 1/median distance


def _backend_or_400(backend_id: str):
    info = next((b for b in available_backends() if b["id"] == backend_id), None)
    if info and not info["available"]:
        raise HTTPException(400, f"Backend '{backend_id}' is not set up here: {info['note']}")
    try:
        return get_backend(backend_id)
    except Exception as exc:
        raise HTTPException(400, f"Backend '{backend_id}' unavailable: {exc}")


def _train_templates(req: TrainRequest, db: Session):
    """Zero-shot model: one training example per raga = its textbook swara set (1 for each
    swara the raga uses, 0 otherwise). No recording is used for training, so every uploaded
    clip is a fair test. Suited to small collections with one recording per raga."""
    unknown = [r for r in req.templates if r not in RAGAS]
    if unknown:
        raise HTTPException(400, f"Unknown ragas: {unknown}")
    ragas = sorted(set(req.templates))
    if len(ragas) < 2:
        raise HTTPException(400, "Choose at least two ragas as templates")
    backend = _backend_or_400(req.backend)
    X = []
    for r in ragas:
        t = np.zeros(12); t[RAGAS[r]["swaras"]] = 1.0
        X.append(t)
    X = np.array(X)
    try:
        K, circuits = classifier.train_kernel(backend, list(X), req.n_qubits, req.layers, req.shots,
                                               req.bandwidth, req.entangler, "sqrt")
    except Exception as exc:
        raise HTTPException(502, f"Quantum execution failed: {exc}")
    pipe = classifier.FeaturePipeline("swara12", state={"presence_threshold": classifier.PRESENCE_THRESHOLD})
    metrics = {"loo_accuracy_quantum": None, "loo_accuracy_classical_rbf": None,
               "estimate": "zero-shot: trained on textbook swara sets; score it by classifying labelled clips",
               "n_clips": 0, "templates": ragas,
               **{k: v for k, v in classifier.circuit_stats(circuits).items() if k != "example_qasm3"}}
    config = {"feature_set": "swara12", "entangler": req.entangler, "C": req.C, "transform": "sqrt",
              "pipeline": pipe.to_dict(), "tuning": None, "mode": "templates",
              "encoded_dims": 12, "raw_dims": 12}
    m = QuantumModel(name=req.name or f"{req.backend}-templates-{len(ragas)}ragas", backend=req.backend,
                     n_qubits=req.n_qubits, layers=req.layers, bandwidth=req.bandwidth, shots=req.shots,
                     train_clip_ids=[], train_features=X.tolist(), train_labels=ragas,
                     kernel_matrix=np.round(K, 6).tolist(), metrics=metrics, config=config,
                     run_metadata={**backend.metadata(),
                                   "example_qasm3": classifier.circuit_stats(circuits)["example_qasm3"]})
    db.add(m)
    db.commit()
    return {**model_json(m), "kernel_matrix": m.kernel_matrix, "train_labels": ragas, "train_clip_ids": []}


@app.post("/api/models/train")
def train(req: TrainRequest, db: Session = Depends(get_session)):
    if req.kernel not in ("fidelity", "projected"):
        raise HTTPException(400, "kernel must be 'fidelity' or 'projected'")
    if req.templates:
        if req.kernel != "fidelity":
            raise HTTPException(400, "Zero-shot templates use the fidelity kernel")
        return _train_templates(req, db)
    q = select(AudioClip).where(AudioClip.raga_label.is_not(None))
    if req.clip_ids:
        q = q.where(AudioClip.id.in_(req.clip_ids))
    clips = db.scalars(q.order_by(AudioClip.id)).all()
    labels = [c.raga_label for c in clips]
    if len(set(labels)) < 2:
        raise HTTPException(400, "Need labelled clips from at least two different ragas")
    if req.shots == 0 and req.backend != "local":
        raise HTTPException(400, "Exact (0-shot) mode is only available on the local simulator")

    if req.feature_set not in classifier.FEATURE_SETS:
        raise HTTPException(400, f"feature_set must be one of {list(classifier.FEATURE_SETS)}")
    backend = _backend_or_400(req.backend)
    try:
        raw = np.array([classifier.raw_features(c.features, req.feature_set) for c in clips])
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    n_qubits = 12 if req.feature_set == "swara24" and req.n_qubits < 12 else req.n_qubits
    pipe = classifier.FeaturePipeline(req.feature_set, n_components=2 * n_qubits).fit(raw)
    Z = pipe.transform(raw)
    tf = pipe.transform_kind

    layers, entangler, bandwidth, C, tuning = req.layers, req.entangler, req.bandwidth, req.C, None
    gamma, pqk = req.gamma, {}
    projected = req.kernel == "projected"
    if req.auto_tune:
        tuning = (classifier.auto_tune_projected if projected else classifier.auto_tune)(Z, labels, n_qubits, tf)
        layers, entangler, bandwidth, C = tuning["layers"], tuning["entangler"], tuning["bandwidth"], tuning["C"]
        gamma = tuning.get("gamma", gamma)
    try:
        if projected:
            B, circuits = classifier.bloch_vectors(backend, list(Z), n_qubits, layers, req.shots,
                                                   bandwidth, entangler, tf)
            K, median = classifier.projected_kernel(B, gamma)
            pqk = {"gamma": gamma, "median": median, "train_bloch": np.round(B, 6).tolist()}
        else:
            K, circuits = classifier.train_kernel(backend, list(Z), n_qubits, layers, req.shots,
                                                   bandwidth, entangler, tf)
    except Exception as exc:
        raise HTTPException(502, f"Quantum execution failed: {exc}")
    if projected and not circuits:            # exact mode: report the circuits a device would run
        circuits = [c for z in Z for c in
                    classifier.bloch_circuits(classifier.to_angles(z, bandwidth, tf), n_qubits, layers, entangler)]

    if req.auto_tune:
        # Honest estimate: nested leave-one-out on the exact simulator, where every held-out
        # clip is predicted by settings chosen without it. The classical baseline gets the
        # identical treatment. (Scoring the chosen settings on the clips that chose them
        # would be optimistic by construction.)
        q_adv = classifier.advanced_metrics(labels, tuning.pop("nested_predictions"))
        cz = Z
        if req.feature_set in ("swara12", "swara24"):     # classical baseline may pick either swara set
            cz = {fs: np.clip(np.array([classifier.raw_features(c.features, fs) for c in clips]), 0, 1)
                  for fs in ("swara12", "swara24")}
        ct = classifier.classical_auto_tune(cz, labels, tf)
        c_adv = classifier.advanced_metrics(labels, ct.pop("nested_predictions"))
        tuning["classical"] = ct
        estimate = "nested leave-one-out (settings chosen without the held-out clip; exact simulator)"
    else:
        q_adv = classifier.advanced_metrics(labels, classifier.loo_predictions(K, labels, C))
        c_adv = classifier.advanced_metrics(labels, classifier.loo_predictions(
            classifier.classical_rbf_kernel(Z, tf, bandwidth), labels, C))
        estimate = f"leave-one-out with fixed settings ({req.shots or 'exact'} shots on {req.backend})"
    per_raga = min(labels.count(r) for r in set(labels))
    warning = None
    if len(labels) < 30 or per_raga < 5:
        warning = (f"Only {len(labels)} clips ({per_raga} for the smallest raga). The 95% interval is wide; "
                   "treat this as a smoke test, not an accuracy claim. Use bench/tune.py on a larger "
                   "labelled set for a reportable figure.")
    metrics = {"loo_accuracy_quantum": q_adv["accuracy"] if q_adv else None,
               "loo_accuracy_classical_rbf": c_adv["accuracy"] if c_adv else None,
               "loo_quantum": q_adv, "loo_classical_rbf": c_adv,
               "estimate": estimate, "n_clips": len(labels), "min_clips_per_raga": per_raga,
               "warning": warning,
               "class_counts": {r: labels.count(r) for r in sorted(set(labels))},
               **{k: v for k, v in classifier.circuit_stats(circuits).items() if k != "example_qasm3"}}
    config = {"feature_set": req.feature_set, "entangler": entangler, "C": C, "transform": tf,
              "kernel": req.kernel, **pqk,
              "pipeline": pipe.to_dict(), "tuning": tuning,
              "encoded_dims": int(Z.shape[1]), "raw_dims": int(raw.shape[1])}
    m = QuantumModel(name=req.name or f"{req.backend}-{req.feature_set}-{len(clips)}clips", backend=req.backend,
                     n_qubits=n_qubits, layers=layers, bandwidth=bandwidth, shots=req.shots,
                     train_clip_ids=[c.id for c in clips], train_features=Z.round(6).tolist(),
                     train_labels=labels, kernel_matrix=np.round(K, 6).tolist(), metrics=metrics,
                     config=config,
                     run_metadata={**backend.metadata(),
                                   "example_qasm3": classifier.circuit_stats(circuits)["example_qasm3"]})
    db.add(m)
    db.commit()
    return {**model_json(m), "kernel_matrix": m.kernel_matrix, "train_labels": labels,
            "train_clip_ids": m.train_clip_ids}


@app.get("/api/models")
def list_models(db: Session = Depends(get_session)):
    return [model_json(m) for m in db.scalars(select(QuantumModel).order_by(QuantumModel.id.desc()))]


class ClassifyRequest(BaseModel):
    clip_ids: List[int]
    model_id: int
    backend: Optional[str] = None                # default: the backend the model was trained on
    shots: Optional[int] = None


@app.post("/api/classify")
def classify(req: ClassifyRequest, db: Session = Depends(get_session)):
    m = db.get(QuantumModel, req.model_id)
    if not m:
        raise HTTPException(404, "Model not found")
    backend_id = req.backend or m.backend
    shots = m.shots if req.shots is None else req.shots
    backend = _backend_or_400(backend_id)
    K = np.asarray(m.kernel_matrix)
    results = []
    for cid in req.clip_ids:
        c = db.get(AudioClip, cid)
        if not c:
            raise HTTPException(404, f"Clip {cid} not found")
        cfg = m.config or {}
        pipe = classifier.FeaturePipeline.from_dict(cfg.get("pipeline"))
        try:
            z = pipe.transform(classifier.raw_features(c.features, pipe.feature_set))[0]
        except ValueError as exc:
            raise HTTPException(400, f"Clip {cid}: {exc}")
        try:
            if cfg.get("kernel") == "projected":
                if shots == 0 and backend_id != "local":
                    raise HTTPException(400, "Exact (0-shot) mode is only available on the local simulator")
                b, circuits = classifier.bloch_vectors(backend, [z], m.n_qubits, m.layers, shots, m.bandwidth,
                                                       cfg.get("entangler", "cx"), cfg.get("transform", "sqrt"))
                row = classifier.projected_row(cfg["train_bloch"], b[0], cfg["gamma"], cfg["median"])
            else:
                row, circuits = classifier.kernel_row(backend, z, m.train_features, m.n_qubits, m.layers, shots,
                                                      m.bandwidth, cfg.get("entangler", "cx"),
                                                      cfg.get("transform", "sqrt"))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, f"Quantum execution failed: {exc}")
        out = classifier.predict(K, m.train_labels, row, cfg.get("C", 1.0),
                                 nearest=cfg.get("mode") == "templates")
        in_training = cid in m.train_clip_ids
        p = Prediction(clip_id=cid, model_id=m.id, predicted_raga=out["raga"], scores=out["scores"],
                       kernel_row=np.round(row, 6).tolist(), backend=backend_id, shots=shots,
                       run_metadata={**backend.metadata(), "circuits": len(circuits),
                                     "clip_in_training_set": in_training},
                       qasm_example=circuits[0].to_qasm3() if circuits else None)
        db.add(p)
        db.flush()
        results.append({"prediction_id": p.id, "clip_id": cid, "filename": c.filename,
                        "true_label": c.raga_label, "clip_in_training_set": in_training,
                        **out, "backend": backend_id, "shots": shots, "circuits": len(circuits),
                        "run_metadata": p.run_metadata})
    db.commit()
    return {"model_id": m.id, "results": results}


@app.get("/api/predictions")
def list_predictions(limit: int = 50, db: Session = Depends(get_session)):
    rows = db.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(limit)).all()
    return [{"id": p.id, "clip_id": p.clip_id, "model_id": p.model_id,
             "predicted_raga": p.predicted_raga, "scores": p.scores, "backend": p.backend,
             "shots": p.shots, "created_at": p.created_at.isoformat()} for p in rows]
