"""Qiskit transpiler adapter.

Configs are "<target>-O<level>":
  free     no basis/coupling map (exercises high-level synthesis, ElidePermutations)
  ibm      basis rz,sx,x,cx
  ucx      basis u,cx
  line     basis rz,sx,x,cx on a line coupling map (layout + routing)
"""
from __future__ import annotations

import numpy as np

from ..circuit import Circuit, Op
from .base import Backend, CompileResult

TARGETS = {
    "free": dict(basis=None, line=False),
    "ibm": dict(basis=["rz", "sx", "x", "cx"], line=False),
    "ucx": dict(basis=["u", "cx"], line=False),
    "line": dict(basis=["rz", "sx", "x", "cx"], line=True),
}

# Qiskit gate names whose semantics are identical to ours (checked in
# tests/test_qiskit_adapter.py when qiskit is installed). Anything else is
# converted through its own matrix.
NAMED = {
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg",
    "rx", "ry", "rz", "p", "u1", "u2", "u3", "u",
    "cx", "cy", "cz", "ch", "swap", "crx", "cry", "crz", "cp", "cu1",
    "rzz", "rxx", "ryy", "ccx", "cswap",
}
SKIP = {"barrier", "delay", "global_phase"}


class QiskitBackend(Backend):
    name = "qiskit"

    @classmethod
    def available(cls):
        try:
            import qiskit  # noqa: F401
            return True
        except ImportError:
            return False

    def configs(self):
        return [f"{t}-O{l}" for t in TARGETS for l in range(4)]

    def versions(self):
        import qiskit
        return {"qiskit": qiskit.__version__}

    @staticmethod
    def _kwargs(config, n, seed):
        target, lvl = config.rsplit("-O", 1)
        t = TARGETS[target]
        kw = dict(optimization_level=int(lvl), seed_transpiler=seed)
        if t["basis"]:
            kw["basis_gates"] = t["basis"]
        return kw, t["line"] and n > 1

    def compile(self, circ, config, seed):
        from qiskit import QuantumCircuit, transpile
        from qiskit.transpiler import CouplingMap

        qc = QuantumCircuit.from_qasm_str(circ.to_qasm())
        kw, line = self._kwargs(config, circ.num_qubits, seed)
        if line:
            kw["coupling_map"] = CouplingMap.from_line(circ.num_qubits)
        out = transpile(qc, **kw)
        if out.num_qubits != circ.num_qubits:
            raise RuntimeError(f"unexpected ancillas: {out.num_qubits} vs {circ.num_qubits}")

        init = final = None
        if out.layout is not None:
            init = list(out.layout.initial_index_layout(filter_ancillas=True))
            final = list(out.layout.final_index_layout(filter_ancillas=True))
        return CompileResult(_from_qiskit(out), init, final, {"ops": dict(out.count_ops())})

    def repro_script(self, circ, config, seed):
        kw, line = self._kwargs(config, circ.num_qubits, seed)
        cm = f", coupling_map=CouplingMap.from_line({circ.num_qubits})" if line else ""
        args = ", ".join(f"{k}={v!r}" for k, v in kw.items()) + cm
        return f'''from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import Operator

qasm = """{circ.to_qasm()}"""
qc = QuantumCircuit.from_qasm_str(qasm)
out = transpile(qc, {args})
print(out)
# Operator.from_circuit accounts for the layout and final permutation.
assert Operator.from_circuit(out).equiv(Operator(qc)), "transpiled circuit is NOT equivalent to the input"
print("equivalent")
'''


def _from_qiskit(qc) -> Circuit:
    from qiskit.quantum_info import Operator

    ops = []
    for inst in qc.data:
        op = inst.operation
        qs = tuple(qc.find_bit(q).index for q in inst.qubits)
        if op.name in SKIP:
            continue
        if op.name == "measure" or inst.clbits:
            raise RuntimeError(f"unexpected non-unitary op {op.name}")
        if op.name in NAMED and not getattr(op, "condition", None):
            ops.append(Op(op.name, qs, tuple(float(p) for p in op.params)))
        else:
            # Qiskit matrices are little-endian in the qubit list -> reverse.
            ops.append(Op("mat", tuple(reversed(qs)), (), np.asarray(Operator(op).data)))
    return Circuit(qc.num_qubits, ops)
