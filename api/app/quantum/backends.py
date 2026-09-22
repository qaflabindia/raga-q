"""Provider-agnostic quantum execution layer.

Every backend implements ``run_counts(circuits, shots)``, which runs a batch of
neutral ``Circuit`` objects and returns one bitstring->count dict per circuit.
Two estimators are built on it:
  zero_probabilities   P(all zeros) per circuit - the fidelity kernel
  qubit_zero_marginals P(qubit q reads 0) per circuit and qubit - the projected
                       quantum kernel (one X, Y and Z basis circuit per clip)
Adding a new provider (IonQ, Quantinuum, Azure, a sovereign on-prem QPU) means
writing one small adapter class with ``run_counts`` and its ``bit_order``.

Built-in providers
  local          numpy state-vector simulator, no extra dependencies
  qiskit-aer     Qiskit Aer simulator (optionally with a noise model later)
  ibm            IBM Quantum hardware via qiskit-ibm-runtime, Batch mode
  braket-local   Amazon Braket local simulator
  braket         Amazon Braket managed device given by BRAKET_DEVICE_ARN

Credentials are never passed through the API: IBM uses the saved account or
QISKIT_IBM_TOKEN, Braket uses the standard AWS credential chain (Ch. 30.5).
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from .circuit import Circuit


class QuantumBackend(ABC):
    name: str = "abstract"
    is_hardware: bool = False
    bit_order: str = "little"      # "little": qubit 0 is the right-most character (Qiskit)

    @abstractmethod
    def run_counts(self, circuits: List[Circuit], shots: int) -> List[Dict[str, int]]:
        ...

    def zero_probabilities(self, circuits: List[Circuit], shots: int) -> List[float]:
        return [_zero_prob_from_counts(c, shots) for c in self.run_counts(circuits, shots)]

    def qubit_zero_marginals(self, circuits: List[Circuit], shots: int) -> np.ndarray:
        """P(qubit q measured 0) for every circuit and qubit, shape (n_circuits, n_qubits)."""
        out = []
        for circ, counts in zip(circuits, self.run_counts(circuits, shots)):
            n = circ.n_qubits
            zeros, total = np.zeros(n), 0
            for bits, v in counts.items():
                bits = bits.replace(" ", "")[-n:] if self.bit_order == "little" else bits.replace(" ", "")[:n]
                if self.bit_order == "little":
                    bits = bits[::-1]
                zeros += v * (np.frombuffer(bits.encode(), dtype=np.uint8) == ord("0"))
                total += v
            out.append(zeros / max(total, 1))
        return np.array(out)

    def metadata(self) -> Dict:
        """Run metadata stored with every result (reproducibility)."""
        return {"backend": self.name, "hardware": self.is_hardware,
                "run_at": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# Local numpy simulator
# ---------------------------------------------------------------------------
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]], dtype=complex)


def simulate_statevector(circ: Circuit) -> np.ndarray:
    n = circ.n_qubits
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    psi = psi.reshape([2] * n)                 # axis q == qubit q
    for gate, qs, theta in circ.ops:
        if gate == "cx":
            c, t = qs
            psi = psi.copy()
            idx = [slice(None)] * n
            idx[c] = 1
            sub = psi[tuple(idx)]
            t_axis = t if t < c else t - 1
            psi[tuple(idx)] = np.flip(sub, axis=t_axis)
            continue
        u = _H if gate == "h" else _ry(theta) if gate == "ry" else _rz(theta)
        q = qs[0]
        psi = np.moveaxis(np.tensordot(u, psi, axes=([1], [q])), 0, q)
    return psi.reshape(-1)


class LocalStatevectorBackend(QuantumBackend):
    name = "local"

    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)

    def run_counts(self, circuits, shots):
        shots = shots or 1024
        out = []
        for circ in circuits:
            p = np.abs(simulate_statevector(circ)) ** 2
            idx = self.rng.choice(len(p), size=shots, p=p / p.sum())
            vals, cnt = np.unique(idx, return_counts=True)
            # big-endian index (qubit 0 = most significant) -> little-endian string
            out.append({format(v, f"0{circ.n_qubits}b")[::-1]: int(c) for v, c in zip(vals, cnt)})
        return out

    def zero_probabilities(self, circuits, shots):
        out = []
        for circ in circuits:
            p0 = float(abs(simulate_statevector(circ)[0]) ** 2)
            if shots and shots > 0:            # emulate finite-shot noise
                p0 = self.rng.binomial(shots, min(max(p0, 0.0), 1.0)) / shots
            out.append(p0)
        return out

    def qubit_zero_marginals(self, circuits, shots):
        out = []
        for circ in circuits:
            n = circ.n_qubits
            p = (np.abs(simulate_statevector(circ)) ** 2).reshape([2] * n)
            m = np.array([p.sum(axis=tuple(a for a in range(n) if a != q))[0] for q in range(n)])
            if shots and shots > 0:
                m = self.rng.binomial(shots, np.clip(m, 0, 1)) / shots
            out.append(m)
        return np.array(out)

    def metadata(self):
        return {**super().metadata(), "simulator": "numpy-statevector"}


# ---------------------------------------------------------------------------
# Qiskit: Aer simulator and IBM Quantum hardware
# ---------------------------------------------------------------------------
def _zero_prob_from_counts(counts: Dict[str, int], shots: int) -> float:
    total = sum(counts.values()) or shots
    zero = next((v for k, v in counts.items() if set(k.replace(" ", "")) <= {"0"}), 0)
    return zero / total


class QiskitAerBackend(QuantumBackend):
    name = "qiskit-aer"

    def run_counts(self, circuits, shots):
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        sim = AerSimulator(seed_simulator=7)
        qcs = transpile([c.to_qiskit() for c in circuits], sim, seed_transpiler=7)
        result = sim.run(qcs, shots=shots or 1024).result()
        return [result.get_counts(i) for i in range(len(qcs))]


class IBMRuntimeBackend(QuantumBackend):
    name = "ibm"
    is_hardware = True

    def __init__(self):
        from qiskit_ibm_runtime import QiskitRuntimeService
        token = os.getenv("QISKIT_IBM_TOKEN")
        self.service = (QiskitRuntimeService(channel=os.getenv("QISKIT_IBM_CHANNEL", "ibm_quantum_platform"),
                                             token=token, instance=os.getenv("QISKIT_IBM_INSTANCE"))
                        if token else QiskitRuntimeService())
        name = os.getenv("IBM_BACKEND")
        self.backend = (self.service.backend(name) if name
                        else self.service.least_busy(operational=True, simulator=False))
        self._last_job = None

    def run_counts(self, circuits, shots):
        from qiskit.transpiler import generate_preset_pass_manager
        from qiskit_ibm_runtime import Batch, SamplerV2
        pm = generate_preset_pass_manager(backend=self.backend, optimization_level=3, seed_transpiler=7)
        isa = [pm.run(c.to_qiskit()) for c in circuits]
        with Batch(backend=self.backend) as batch:
            job = SamplerV2(mode=batch).run(isa, shots=shots or 1024)
            self._last_job = job.job_id()
            results = job.result()
        return [r.data.meas.get_counts() for r in results]

    def metadata(self):
        md = {**super().metadata(), "device": self.backend.name, "job_id": self._last_job}
        try:                                    # calibration snapshot (drift tracking)
            props = self.backend.properties()
            md["calibration_time"] = props.last_update_date.isoformat() if props else None
        except Exception:
            md["calibration_time"] = None
        return md


# ---------------------------------------------------------------------------
# Amazon Braket
# ---------------------------------------------------------------------------
class BraketBackend(QuantumBackend):
    bit_order = "big"              # Braket: qubit 0 is the left-most character

    def __init__(self, managed: bool):
        self.managed = managed
        if managed:
            from braket.aws import AwsDevice
            arn = os.getenv("BRAKET_DEVICE_ARN")
            if not arn:
                raise RuntimeError("Set BRAKET_DEVICE_ARN to use a managed Braket device")
            self.device = AwsDevice(arn)
            self.name = "braket"
            self.is_hardware = "/qpu/" in arn
        else:
            from braket.devices import LocalSimulator
            self.device = LocalSimulator()
            self.name = "braket-local"
        self._cost = None

    def run_counts(self, circuits, shots):
        shots = shots or 1000
        tracker = None
        if self.managed:
            from braket.tracking import Tracker
            tracker = Tracker().start()
        batch = self.device.run_batch([c.to_braket() for c in circuits], shots=shots,
                                      max_parallel=int(os.getenv("BRAKET_MAX_PARALLEL", "10")))
        out = [dict(r.measurement_counts) for r in batch.results()]
        if tracker:
            tracker.stop()
            self._cost = float(tracker.qpu_tasks_cost() + tracker.simulator_tasks_cost())
        return out

    def metadata(self):
        md = {**super().metadata(), "device": getattr(self.device, "name", self.name)}
        if self._cost is not None:
            md["cost_usd"] = self._cost
        if self.managed:
            try:
                md["device_arn"] = self.device.arn
                md["device_status"] = self.device.status
            except Exception:
                pass
        return md


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def available_backends() -> List[Dict]:
    return [
        {"id": "local", "label": "Local state-vector simulator", "hardware": False,
         "available": True, "note": "Always available; exact or finite-shot sampling."},
        {"id": "qiskit-aer", "label": "Qiskit Aer simulator", "hardware": False,
         "available": _has("qiskit_aer"), "note": "pip install qiskit qiskit-aer"},
        {"id": "ibm", "label": "IBM Quantum (hardware)", "hardware": True,
         "available": _has("qiskit_ibm_runtime"),
         "note": "Needs a saved IBM account or QISKIT_IBM_TOKEN; queue times apply."},
        {"id": "braket-local", "label": "Amazon Braket local simulator", "hardware": False,
         "available": _has("braket.devices"), "note": "pip install amazon-braket-sdk"},
        {"id": "braket", "label": "Amazon Braket managed device", "hardware": True,
         "available": _has("braket.aws") and bool(os.getenv("BRAKET_DEVICE_ARN")),
         "note": "Set BRAKET_DEVICE_ARN and AWS credentials; billed per task and shot."},
    ]


def get_backend(backend_id: str) -> QuantumBackend:
    if backend_id == "local":
        return LocalStatevectorBackend()
    if backend_id == "qiskit-aer":
        return QiskitAerBackend()
    if backend_id == "ibm":
        return IBMRuntimeBackend()
    if backend_id == "braket-local":
        return BraketBackend(managed=False)
    if backend_id == "braket":
        return BraketBackend(managed=True)
    raise ValueError(f"Unknown quantum backend '{backend_id}'")


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0
