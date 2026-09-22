"""Provider-neutral circuit description.

Circuits are built once as a small list of gate operations and then
translated to whichever SDK the chosen backend needs (numpy, Qiskit,
Braket) or exported as OpenQASM 3 for the audit trail (Ch. 30.5,
"Portability: keep OpenQASM exports of every circuit run on hardware").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

Op = Tuple[str, Tuple[int, ...], float]   # (gate, qubits, angle)


@dataclass
class Circuit:
    n_qubits: int
    ops: List[Op] = field(default_factory=list)

    # -- builders -------------------------------------------------------
    def ry(self, q: int, theta: float) -> "Circuit":
        self.ops.append(("ry", (q,), float(theta)))
        return self

    def rz(self, q: int, theta: float) -> "Circuit":
        self.ops.append(("rz", (q,), float(theta)))
        return self

    def h(self, q: int) -> "Circuit":
        self.ops.append(("h", (q,), 0.0))
        return self

    def cx(self, c: int, t: int) -> "Circuit":
        self.ops.append(("cx", (c, t), 0.0))
        return self

    def extend(self, other: "Circuit") -> "Circuit":
        assert other.n_qubits == self.n_qubits
        self.ops.extend(other.ops)
        return self

    def inverse(self) -> "Circuit":
        inv = Circuit(self.n_qubits)
        for gate, qs, theta in reversed(self.ops):
            if gate in ("ry", "rz"):
                inv.ops.append((gate, qs, -theta))
            else:                       # h and cx are self-inverse
                inv.ops.append((gate, qs, theta))
        return inv

    # -- exports --------------------------------------------------------
    def to_qasm3(self) -> str:
        lines = ["OPENQASM 3.0;", 'include "stdgates.inc";',
                 f"qubit[{self.n_qubits}] q;", f"bit[{self.n_qubits}] c;"]
        for gate, qs, theta in self.ops:
            if gate in ("ry", "rz"):
                lines.append(f"{gate}({theta:.12f}) q[{qs[0]}];")
            elif gate == "h":
                lines.append(f"h q[{qs[0]}];")
            elif gate == "cx":
                lines.append(f"cx q[{qs[0]}], q[{qs[1]}];")
        lines.append("c = measure q;")
        return "\n".join(lines)

    def to_qiskit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(self.n_qubits)
        for gate, qs, theta in self.ops:
            if gate == "ry":
                qc.ry(theta, qs[0])
            elif gate == "rz":
                qc.rz(theta, qs[0])
            elif gate == "h":
                qc.h(qs[0])
            elif gate == "cx":
                qc.cx(qs[0], qs[1])
        qc.measure_all()
        return qc

    def to_braket(self):
        from braket.circuits import Circuit as BCircuit
        bc = BCircuit()
        for gate, qs, theta in self.ops:
            if gate == "ry":
                bc.ry(qs[0], theta)
            elif gate == "rz":
                bc.rz(qs[0], theta)
            elif gate == "h":
                bc.h(qs[0])
            elif gate == "cx":
                bc.cnot(qs[0], qs[1])
        # make sure every qubit exists in the circuit even if untouched
        for q in range(self.n_qubits):
            if q not in bc.qubits:
                bc.i(q)
        return bc


# ---------------------------------------------------------------------------
# Angle embedding feature map
# ---------------------------------------------------------------------------
def angle_feature_map(x: np.ndarray, n_qubits: int, layers: int = 2, entangler: str = "cx") -> Circuit:
    """Angle-encode a feature vector x (values already in [0, pi]).

    Features are spread across qubits in RY/RZ pairs (two swaras per qubit
    for 12 features on 6 qubits; one per qubit when n_qubits >= len(x)).
    Then neighbouring qubits are entangled:
      cx  a CNOT ring (fixed entangler)
      zz  a data-dependent ZZ interaction exp(-i phi Z_q Z_q+1 / 2), with
          phi = 2 * a_q * a_q+1 (the IBM ZZFeatureMap idea), built as CX-RZ-CX
    The block is repeated ``layers`` times (data re-uploading).
    """
    x = np.asarray(x, dtype=float)
    per_qubit = int(np.ceil(len(x) / n_qubits))
    padded = np.zeros(per_qubit * n_qubits)
    padded[: len(x)] = x
    grid = padded.reshape(n_qubits, per_qubit)

    circ = Circuit(n_qubits)
    for q in range(n_qubits):
        circ.h(q)
    for _ in range(layers):
        for q in range(n_qubits):
            for j, theta in enumerate(grid[q]):
                (circ.ry if j % 2 == 0 else circ.rz)(q, theta)
        if n_qubits > 1:
            for q in range(n_qubits):
                t = (q + 1) % n_qubits
                if entangler == "zz":
                    circ.cx(q, t).rz(t, 2 * grid[q, 0] * grid[t, 0]).cx(q, t)
                else:
                    circ.cx(q, t)
    return circ


def kernel_circuit(x: np.ndarray, y: np.ndarray, n_qubits: int, layers: int,
                   entangler: str = "cx") -> Circuit:
    """Compute-uncompute circuit U(x) U(y)^dagger.

    P(measure all zeros) = |<phi(y)|phi(x)>|^2, the fidelity kernel.
    Only the all-zero probability is used, so bit-ordering conventions of
    different providers do not matter.
    """
    return angle_feature_map(x, n_qubits, layers, entangler).extend(
        angle_feature_map(y, n_qubits, layers, entangler).inverse()
    )
