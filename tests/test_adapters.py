"""Adapter convention checks. Skipped unless the compiler is installed.

Run these first after installing a new compiler version: a failure here
almost always means a convention mismatch in the adapter (bit order, angle
units, gate definition), i.e. a fuzzer bug, not a compiler bug.
"""
import math

import numpy as np
import pytest

from qfuzz import backends
from qfuzz.circuit import Circuit, Op
from qfuzz.executor import run_job
from qfuzz.gates import DEFAULT_GENERATOR_GATES, GATES
from qfuzz.generator import GenConfig, Generator

REAL = ["qiskit", "tket", "cirq"]


def _single_gate_circuits():
    rng = np.random.default_rng(0)
    for name in DEFAULT_GENERATOR_GATES:
        g = GATES[name]
        n = g.num_qubits + 1
        # asymmetric placement + a non-trivial neighbour catches ordering bugs
        qs = tuple(range(n - 1, 0, -1)) if g.num_qubits > 1 else (1,)
        params = tuple(float(rng.uniform(-3, 3)) for _ in range(g.num_params))
        yield name, Circuit(n, [Op("h", (0,)), Op("ry", (n - 1,), (0.4,)), Op(name, qs, params)])


@pytest.mark.parametrize("backend", REAL)
def test_every_gate_every_config(backend):
    if not backends.ALL[backend].available():
        pytest.skip(f"{backend} not installed")
    b = backends.get(backend)
    for name, circ in _single_gate_circuits():
        for cfg in b.configs():
            out = run_job(backend, cfg, circ.to_json(), 0, 1e-6)
            assert out.kind == "ok", f"{backend}/{cfg} on {name}: {out.kind} {out.detail[:500]}"


@pytest.mark.parametrize("backend", REAL)
def test_random_smoke(backend):
    if not backends.ALL[backend].available():
        pytest.skip(f"{backend} not installed")
    b = backends.get(backend)
    g = Generator(99, GenConfig(max_qubits=4, max_gates=25))
    bad = []
    for _ in range(10):
        circ = g.circuit()
        for cfg in b.configs():
            out = run_job(backend, cfg, circ.to_json(), 0, 1e-5)
            if out.kind != "ok":
                bad.append((cfg, out.kind, out.detail[:200], circ.to_qasm()))
    # Not asserting zero: real bugs may exist. Print for inspection instead.
    for item in bad:
        print("POSSIBLE FINDING", *item, sep="\n")


def test_tket_implicit_permutation_direction():
    """A 3-cycle implicit permutation (transpositions can't tell the direction apart).
    CliffordSimp(allow_swaps=True) reduces this to one CX plus a cyclic relabelling."""
    if not backends.ALL["tket"].available():
        pytest.skip("tket not installed")
    circ = Circuit(3).append("cx", [0, 2]).append("swap", [1, 0]).append("cx", [2, 1])
    for cfg in ("clifford_simp", "peephole2q", "full_peephole"):
        out = run_job("tket", cfg, circ.to_json(), 0, 1e-6)
        assert out.kind == "ok", f"tket/{cfg}: {out.kind} {out.detail[:300]} {out.hint}"


def test_qiskit_named_gates_match_our_matrices():
    if not backends.ALL["qiskit"].available():
        pytest.skip("qiskit not installed")
    from qiskit.circuit.library import get_standard_gate_name_mapping
    from qiskit.quantum_info import Operator

    from qfuzz.backends.qiskit_backend import NAMED

    mapping = get_standard_gate_name_mapping()
    for name in NAMED:
        if name not in mapping or name not in GATES:
            continue
        gate = mapping[name]
        params = [0.3, -1.1, 0.7][: len(gate.params)]
        if params:
            gate = gate.__class__(*params)
        ours = Op(name, tuple(range(GATES[name].num_qubits)), tuple(params)).matrix()
        theirs = np.asarray(Operator(gate).data)
        k = GATES[name].num_qubits
        # convert Qiskit little-endian to our big-endian
        t = theirs.reshape((2,) * 2 * k)
        rev = list(range(k))[::-1]
        t = t.transpose(rev + [k + i for i in rev]).reshape(2**k, 2**k)
        assert np.allclose(ours, t), name
