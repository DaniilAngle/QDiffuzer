"""pytket adapter.

Each config is a pass sequence followed by a rebase to {CX, Rz, Rx}.
Implicit wire swaps (allow_swaps=True) are *not* removed: the reported
implicit permutation is used as the final layout, so bugs in permutation
bookkeeping are caught too.
"""
from __future__ import annotations

import math

import numpy as np

from ..circuit import Circuit, Op
from .base import Backend, CompileResult

# config -> python expression list (also used verbatim in repro scripts)
PIPELINES = {
    "redundancies": ["DecomposeBoxes()", "RemoveRedundancies()"],
    "clifford_simp": ["DecomposeBoxes()", "CliffordSimp(allow_swaps=True)"],
    "commute_multis": ["DecomposeBoxes()", "CommuteThroughMultis()", "RemoveRedundancies()"],
    "kak": ["DecomposeBoxes()", "KAKDecomposition()"],
    "synthesise": ["DecomposeBoxes()", "SynthesiseTket()"],
    "peephole2q": ["PeepholeOptimise2Q(allow_swaps=True)"],
    "full_peephole": ["FullPeepholeOptimise(allow_swaps=True)"],
    "full_peephole_noswap": ["FullPeepholeOptimise(allow_swaps=False)"],
}

_NAMED = {  # OpType name -> (our name, param scale)
    "X": ("x", None), "Y": ("y", None), "Z": ("z", None), "H": ("h", None),
    "S": ("s", None), "Sdg": ("sdg", None), "T": ("t", None), "Tdg": ("tdg", None),
    "SX": ("sx", None), "SXdg": ("sxdg", None),
    "Rx": ("rx", math.pi), "Ry": ("ry", math.pi), "Rz": ("rz", math.pi),
    "CX": ("cx", None), "CY": ("cy", None), "CZ": ("cz", None), "CH": ("ch", None),
    "SWAP": ("swap", None), "CCX": ("ccx", None), "CSWAP": ("cswap", None),
}
_SKIP = {"Barrier", "Phase", "noop"}

_IMPORTS = """from pytket.qasm import circuit_from_qasm_str
from pytket.circuit import OpType
from pytket.passes import *
try:
    from pytket.passes import AutoRebase as _rebase
except ImportError:
    from pytket.passes import auto_rebase_pass as _rebase
"""


class TketBackend(Backend):
    name = "tket"

    @classmethod
    def available(cls):
        try:
            import pytket  # noqa: F401
            return True
        except ImportError:
            return False

    def configs(self):
        return list(PIPELINES)

    def versions(self):
        import pytket
        return {"pytket": pytket.__version__}

    def _passes(self, config):
        env: dict = {}
        exec(_IMPORTS, env)
        passes = [eval(p, env) for p in PIPELINES[config]]
        passes.append(env["_rebase"]({env["OpType"].CX, env["OpType"].Rz, env["OpType"].Rx}))
        return passes

    def compile(self, circ, config, seed):
        from pytket.qasm import circuit_from_qasm_str

        tc = circuit_from_qasm_str(circ.to_qasm())
        inputs = list(tc.qubits)
        for p in self._passes(config):
            p.apply(tc)
        perm = tc.implicit_qubit_permutation()
        index = {q: i for i, q in enumerate(sorted(tc.qubits))}
        if sorted(index) != sorted(inputs) or len(index) != circ.num_qubits:
            raise RuntimeError(f"qubit set changed: {tc.qubits}")
        # implicit_qubit_permutation() maps the wire q a value ends up on back to
        # the input qubit it started on, i.e. physical -> virtual. Our final
        # layout is virtual -> physical, so invert it. (Transpositions are
        # self-inverse, so only 3+-cycles expose the direction.)
        final = [0] * circ.num_qubits
        for q in inputs:
            final[index[perm[q]]] = index[q]
        return CompileResult(_from_tket(tc, index, circ.num_qubits), None, final,
                             {"n_gates": tc.n_gates})

    def repro_script(self, circ, config, seed):
        passes = ",\n    ".join(PIPELINES[config] + ["_rebase({OpType.CX, OpType.Rz, OpType.Rx})"])
        return f'''import numpy as np
{_IMPORTS}
qasm = """{circ.to_qasm()}"""
orig = circuit_from_qasm_str(qasm)
c = orig.copy()
for p in [
    {passes},
]:
    p.apply(c)
print(c.get_commands())
u, v = orig.get_unitary(), c.get_unitary()   # get_unitary includes implicit permutations
phase = np.vdot(u, v) / abs(np.vdot(u, v))
assert np.allclose(u * phase, v, atol=1e-6), "compiled circuit is NOT equivalent to the input"
print("equivalent")
'''


def _from_tket(tc, index, n) -> Circuit:
    from pytket.circuit import Circuit as TkCircuit

    ops = []
    for cmd in tc.get_commands():
        op = cmd.op
        tname = op.type.name
        if tname in _SKIP or not cmd.qubits:
            continue
        if cmd.bits:
            raise RuntimeError(f"unexpected classical op {tname}")
        qs = tuple(index[q] for q in cmd.qubits)
        if tname in _NAMED:
            name, scale = _NAMED[tname]
            params = tuple(float(p) * scale for p in op.params) if scale else ()
            ops.append(Op(name, qs, params))
            continue
        try:
            m = op.get_unitary()
        except Exception:
            one = TkCircuit(len(qs))
            one.add_gate(op, list(range(len(qs))))
            m = one.get_unitary()
        ops.append(Op("mat", qs, (), np.asarray(m)))  # tket is big-endian (ILO-BE)
    return Circuit(n, ops)
