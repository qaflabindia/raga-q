"""API tests against an in-memory SQLite database (PostgreSQL in production)."""
import os

os.environ.setdefault("DATABASE_URL", "sqlite://")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app import db  # noqa: E402

if os.environ["DATABASE_URL"] == "sqlite://":            # one shared in-memory DB
    db.engine = db.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    db.SessionLocal.configure(bind=db.engine)

from app.main import app  # noqa: E402
from app.synth import synth_raga, wav_bytes  # noqa: E402


def test_upload_train_classify():
    with TestClient(app) as c:
        files, labels = [], []
        for k, r in enumerate(["Shankarabharanam", "Mayamalavagowla", "Hindolam"] * 3 + ["Hindolam"]):
            files.append(("files", (f"{k}.wav", wav_bytes(synth_raga(r, 15, seed=k)), "audio/wav")))
            labels.append(("labels", r if k < 9 else ""))
        tonics = [("tonics", "146.83")] * 10
        r = c.post("/api/clips", files=files, data={"labels": [l for _, l in labels],
                                                    "tonics": [t for _, t in tonics]})
        assert r.status_code == 200 and len(r.json()["saved"]) == 10, r.text
        assert c.post("/api/clips", files=files + files[:1]).status_code == 400   # 11 files

        m = c.post("/api/models/train", json={"backend": "local", "shots": 0}).json()
        assert m["n_train"] == 9 and m["metrics"]["circuits"] == 36
        unlabelled = [x["id"] for x in c.get("/api/clips").json() if not x["raga_label"]]
        res = c.post("/api/classify", json={"model_id": m["id"], "clip_ids": unlabelled}).json()
        assert res["results"][0]["raga"] == "Hindolam"
        assert c.get(f"/api/clips/{unlabelled[0]}/audio").content[:4] == b"RIFF"


def test_rich_features_auto_tune_and_metrics():
    with TestClient(app) as c:
        ragas = ["Mohanam", "Hanumatodi", "Kalyani"]
        files, labels = [], []
        for k in range(9):
            files.append(("files", (f"r{k}.wav", wav_bytes(synth_raga(ragas[k % 3], 15, seed=300 + k), stereo=True),
                                    "audio/wav")))
            labels.append(ragas[k % 3])
        saved = c.post("/api/clips", files=files, data={"labels": labels}).json()["saved"]
        assert len(saved) == 9
        m = saved[0]["metrics"]
        assert set(m) == {"tonal", "temporal", "vocal", "core", "spatial"}
        assert m["spatial"]["channels"] == 2 and len(m["core"]["mfcc_mean"]) == 13
        ids = [s["id"] for s in saved]
        for fs in ["swara24", "rich"]:
            r = c.post("/api/models/train", json={"clip_ids": ids, "backend": "local", "shots": 0,
                                                  "feature_set": fs, "n_qubits": 6, "auto_tune": True})
            assert r.status_code == 200, r.text
            model = r.json()
            assert model["config"]["tuning"]["settings_tried"] == 64
            assert {"balanced_accuracy", "mcc", "kappa"} <= set(model["metrics"]["loo_quantum"])
            res = c.post("/api/classify", json={"model_id": model["id"], "clip_ids": ids[:3]}).json()
            assert [x["raga"] for x in res["results"]] == ragas


def test_zero_shot_template_model():
    with TestClient(app) as c:
        ragas = ["Mohanam", "Hanumatodi", "Kalyani", "Hindolam"]
        files = [("files", (f"t{k}.wav", wav_bytes(synth_raga(r, 15, seed=700 + k)), "audio/wav"))
                 for k, r in enumerate(ragas)]
        saved = c.post("/api/clips", files=files, data={"labels": ragas, "tonics": ["146.83"] * 4}).json()["saved"]
        m = c.post("/api/models/train", json={"backend": "local", "shots": 0, "templates": ragas}).json()
        assert m["n_train"] == 4 and m["config"]["mode"] == "templates"
        res = c.post("/api/classify", json={"model_id": m["id"], "clip_ids": [s["id"] for s in saved]}).json()
        print([(r["true_label"], r["raga"], r["similarity"]) for r in res["results"]])
        assert [r["raga"] for r in res["results"]] == ragas
        assert not any(r["clip_in_training_set"] for r in res["results"])



def test_projected_kernel_train_and_classify():
    with TestClient(app) as c:
        ragas = ["Mohanam", "Hanumatodi", "Kalyani"]
        files = [("files", (f"p{k}.wav", wav_bytes(synth_raga(ragas[k % 3], 15, seed=700 + k)), "audio/wav"))
                 for k in range(9)]
        saved = c.post("/api/clips", files=files, data={"labels": [ragas[k % 3] for k in range(9)],
                                                        "tonics": ["146.83"] * 9}).json()["saved"]
        ids = [s["id"] for s in saved]
        r = c.post("/api/models/train", json={"clip_ids": ids, "kernel": "projected", "feature_set": "swara24",
                                              "n_qubits": 12, "layers": 1, "entangler": "zz",
                                              "bandwidth": 0.8, "shots": 0})
        assert r.status_code == 200, r.text
        m = r.json()
        assert m["config"]["kernel"] == "projected" and "train_bloch" not in m["config"]
        assert m["metrics"]["circuits"] == 27         # 3 basis circuits per clip, not 36 pair circuits
        res = c.post("/api/classify", json={"clip_ids": ids[:3], "model_id": m["id"], "shots": 2000}).json()
        assert all(x["circuits"] == 3 for x in res["results"])   # 3 per clip, not one per training clip
        assert [x["raga"] for x in res["results"]] == [ragas[k] for k in range(3)]
        r = c.post("/api/models/train", json={"clip_ids": ids, "kernel": "projected", "feature_set": "swara24",
                                              "shots": 0, "auto_tune": True})
        assert r.status_code == 200, r.text
        assert r.json()["config"]["tuning"]["settings_tried"] == 16 * 6 * 4
