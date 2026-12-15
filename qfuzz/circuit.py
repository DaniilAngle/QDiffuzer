"""Minimal library-independent circuit IR."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .gates import GATES, gate_matrix


@dataclass(frozen=True)
class Op:
    name: str                 # a key of GATES, or "mat" for an explicit matrix
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()
    mat: np.ndarray | None = field(default=None, compare=False, hash=False)

    def matrix(self) -> np.ndarray:
        if self.name == "mat":
            return self.mat
        return gate_matrix(self.name, self.params)

    def to_dict(self) -> dict:
        d = {"name": self.name, "qubits": list(self.qubits)}
        if self.params:
            d["params"] = [float(p) for p in self.params]
        if self.mat is not None:
            d["mat"] = [[[float(z.real), float(z.imag)] for z in row] for row in self.mat]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Op":
        mat = None
        if "mat" in d:
            mat = np.array([[complex(a, b) for a, b in row] for row in d["mat"]])
        return Op(d["name"], tuple(d["qubits"]), tuple(d.get("params", ())), mat)


@dataclass
class Circuit:
    num_qubits: int
    ops: list[Op] = field(default_factory=list)

    def append(self, name, qubits, params=()):
        if name not in GATES:
            raise KeyError(name)
        g = GATES[name]
        if len(qubits) != g.num_qubits or len(set(qubits)) != len(qubits):
            raise ValueError(f"bad qubits {qubits} for {name}")
        self.ops.append(Op(name, tuple(qubits), tuple(float(p) for p in params)))
        return self

    def copy(self, ops=None) -> "Circuit":
        return Circuit(self.num_qubits, list(self.ops if ops is None else ops))

    def __len__(self):
        return len(self.ops)

    def gate_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for o in self.ops:
            out[o.name] = out.get(o.name, 0) + 1
        return out

    # ---- serialization -------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({"num_qubits": self.num_qubits, "ops": [o.to_dict() for o in self.ops]})

    @staticmethod
    def from_json(s: str) -> "Circuit":
        d = json.loads(s)
        return Circuit(d["num_qubits"], [Op.from_dict(o) for o in d["ops"]])

    def to_qasm(self) -> str:
        lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.num_qubits}];"]
        for o in self.ops:
            if o.name == "mat":
                raise ValueError("explicit-matrix ops cannot be exported to QASM")
            name = {"p": "u1", "cp": "cu1", "u": "u3"}.get(o.name, o.name)
            args = ",".join(f"q[{q}]" for q in o.qubits)
            if o.params:
                ps = ",".join(_fmt_angle(p) for p in o.params)
                lines.append(f"{name}({ps}) {args};")
            else:
                lines.append(f"{name} {args};")
        return "\n".join(lines) + "\n"


def _fmt_angle(p: float) -> str:
    """Print angles as exact multiples of pi where possible (nicer repros)."""
    for den in (1, 2, 4, 8, 16):
        k = p * den / math.pi
        if abs(k - round(k)) < 1e-12:
            k = int(round(k))
            if k == 0:
                return "0"
            num = "pi" if abs(k) == 1 else f"{abs(k)}*pi"
            sign = "-" if k < 0 else ""
            return f"{sign}{num}" + (f"/{den}" if den > 1 else "")
    return repr(float(p))
