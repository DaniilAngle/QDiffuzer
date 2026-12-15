"""Cirq transformer adapter. Circuits are built directly with Cirq gates (the
same expressions appear in the repro scripts)."""
from __future__ import annotations

import numpy as np

from ..circuit import Circuit, Op
from .base import Backend, CompileResult

GATE_EXPR = {
    "x": "cirq.X", "y": "cirq.Y", "z": "cirq.Z", "h": "cirq.H",
    "s": "cirq.S", "sdg": "cirq.S**-1", "t": "cirq.T", "tdg": "cirq.T**-1",
    "sx": "cirq.XPowGate(exponent=0.5)",
    "rx": "cirq.rx({0!r})", "ry": "cirq.ry({0!r})", "rz": "cirq.rz({0!r})",
    "p": "cirq.ZPowGate(exponent={0!r} / np.pi)",
    "cx": "cirq.CNOT", "cy": "cirq.Y.controlled(1)", "cz": "cirq.CZ",
    "ch": "cirq.H.controlled(1)", "swap": "cirq.SWAP",
    "crz": "cirq.rz({0!r}).controlled(1)",
    "cp": "cirq.CZPowGate(exponent={0!r} / np.pi)",
    "rzz": "cirq.ZZPowGate(exponent={0!r} / np.pi, global_shift=-0.5)",
    "ccx": "cirq.CCX", "cswap": "cirq.CSWAP",
    "u3": "cirq.MatrixGate(np.array({mat}))",
}

PIPELINES = {
    "merge_1q_phxz": ["cirq.merge_single_qubit_gates_to_phxz(c)"],
    "cz_gateset": ["cirq.optimize_for_target_gateset(c, gateset=cirq.CZTargetGateset())"],
    "sqrt_iswap_gateset": ["cirq.optimize_for_target_gateset(c, gateset=cirq.SqrtIswapTargetGateset())"],
    "cz_eject": [
        "cirq.optimize_for_target_gateset(c, gateset=cirq.CZTargetGateset())",
        "cirq.eject_phased_paulis(c)",
        "cirq.eject_z(c)",
        "cirq.drop_negligible_operations(c)",
        "cirq.drop_empty_moments(c)",
    ],
    "expand_merge": [
        "cirq.expand_composite(c)",
        "cirq.merge_single_qubit_moments_to_phxz(c)",
        "cirq.drop_negligible_operations(c)",
    ],
}


def cirq_source(circ: Circuit) -> str:
    lines = [f"q = cirq.LineQubit.range({circ.num_qubits})", "c = cirq.Circuit()"]
    for o in circ.ops:
        if o.name == "u3":
            mat = np.array2string(o.matrix(), separator=", ", precision=17, max_line_width=10**6)
            g = GATE_EXPR["u3"].format(mat=mat)
        else:
            g = GATE_EXPR[o.name].format(*o.params)
        lines.append(f"c.append(({g}).on({', '.join(f'q[{i}]' for i in o.qubits)}))")
    return "\n".join(lines)


class CirqBackend(Backend):
    name = "cirq"

    @classmethod
    def available(cls):
        try:
            import cirq  # noqa: F401
            return True
        except ImportError:
            return False

    def configs(self):
        return list(PIPELINES)

    def versions(self):
        import cirq
        return {"cirq": cirq.__version__}

    def supported_gates(self):
        return set(GATE_EXPR)

    def compile(self, circ, config, seed):
        import cirq

        env = {"cirq": cirq, "np": np}
        exec(cirq_source(circ), env)
        for step in PIPELINES[config]:
            env["c"] = eval(step, env)
        out = env["c"]
        qubits = env["q"]
        index = {q: i for i, q in enumerate(qubits)}
        ops = []
        for op in out.all_operations():
            if cirq.is_measurement(op):
                raise RuntimeError("unexpected measurement")
            if not op.qubits:           # GlobalPhaseGate etc.
                continue
            m = cirq.unitary(op)        # big-endian over op.qubits
            ops.append(Op("mat", tuple(index[q] for q in op.qubits), (), np.asarray(m)))
        return CompileResult(Circuit(circ.num_qubits, ops), meta={"n_ops": len(ops)})

    def repro_script(self, circ, config, seed):
        steps = "\n".join(f"c = {s}" for s in PIPELINES[config])
        return f'''import numpy as np
import cirq

{cirq_source(circ)}
orig = c
{steps}
print(c)
u = orig.unitary(qubit_order=q)
v = c.unitary(qubit_order=q)
cirq.testing.assert_allclose_up_to_global_phase(u, v, atol=1e-6)
print("equivalent")
'''
