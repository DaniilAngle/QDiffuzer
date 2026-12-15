import math

import numpy as np
import pytest

from qfuzz.circuit import Circuit, Op
from qfuzz.gates import DEFAULT_GENERATOR_GATES, GATES
from qfuzz.generator import GenConfig, Generator, inverse
from qfuzz.reducer import reduce
from qfuzz.sim import check_equivalent, permutation_matrix, unitary


def c(n, *ops):
    circ = Circuit(n)
    for o in ops:
        circ.append(*o)
    return circ


def test_gates_unitary():
    for name, g in GATES.items():
        m = Op(name, tuple(range(g.num_qubits)), tuple([0.3, -1.2, 2.5][: g.num_params])).matrix()
        assert np.allclose(m @ m.conj().T, np.eye(2**g.num_qubits)), name


@pytest.mark.parametrize("a,b", [
    (c(1, ("h", [0]), ("z", [0]), ("h", [0])), c(1, ("x", [0]))),
    (c(1, ("s", [0]), ("s", [0])), c(1, ("z", [0]))),
    (c(1, ("t", [0]), ("t", [0])), c(1, ("s", [0]))),
    (c(1, ("sx", [0]), ("sx", [0])), c(1, ("x", [0]))),
    (c(1, ("rz", [0], [0.7])), c(1, ("p", [0], [0.7]))),            # equal up to global phase
    (c(1, ("u3", [0], [math.pi / 2, 0.3, 0.4])), c(1, ("u2", [0], [0.3, 0.4]))),
    (c(1, ("u3", [0], [0.0, 0.0, 0.9])), c(1, ("p", [0], [0.9]))),
    (c(2, ("h", [1]), ("cx", [0, 1]), ("h", [1])), c(2, ("cz", [0, 1]))),
    (c(2, ("cx", [0, 1]), ("cx", [1, 0]), ("cx", [0, 1])), c(2, ("swap", [0, 1]))),
    (c(2, ("cx", [0, 1]), ("rz", [1], [0.8]), ("cx", [0, 1])), c(2, ("rzz", [0, 1], [0.8]))),
    (c(2, ("cp", [0, 1], [0.6])), c(2, ("cu1", [0, 1], [0.6]))),
    (c(3, ("h", [2]), ("ccx", [0, 1, 2]), ("h", [2])), c(3, ("ccz", [0, 1, 2]))),
])
def test_known_identities(a, b):
    assert check_equivalent(a, b).equivalent


def test_cx_control_is_first_and_msb():
    u = unitary(c(2, ("cx", [0, 1])))
    assert np.argmax(abs(u[:, 0b10])) == 0b11  # |q0=1,q1=0> -> |11>
    assert np.argmax(abs(u[:, 0b01])) == 0b01


def test_non_equivalence_detected_and_distance_is_linear():
    for eps in (1e-2, 1e-3, 1e-4):
        r = check_equivalent(c(1, ("rz", [0], [eps])), c(1))
        assert r.distance == pytest.approx(eps / 2, rel=1e-3)
    assert not check_equivalent(c(1, ("rz", [0], [1e-3])), c(1), tol=1e-5).equivalent


def test_layouts():
    assert check_equivalent(c(2, ("swap", [0, 1])), c(2), final_layout=[1, 0]).equivalent
    assert not check_equivalent(c(2, ("swap", [0, 1])), c(2)).equivalent
    assert check_equivalent(c(2, ("cx", [0, 1])), c(2, ("cx", [1, 0])), [1, 0], [1, 0]).equivalent
    # 3-cycle relabelling
    perm = [2, 0, 1]
    orig = c(3, ("h", [0]), ("cx", [0, 1]), ("t", [2]))
    phys = c(3, ("h", [2]), ("cx", [2, 0]), ("t", [1]))
    assert check_equivalent(orig, phys, perm, perm).equivalent
    p = permutation_matrix(perm)
    assert np.allclose(p @ p.conj().T, np.eye(8))


def test_triage_hint_permutation():
    r = check_equivalent(c(2, ("h", [0]), ("t", [1])), c(2, ("h", [0]), ("t", [1]), ("swap", [0, 1])))
    assert not r.equivalent and "permutation" in r.hint


def test_statevector_mode_matches_unitary_mode():
    g = Generator(5, GenConfig(min_qubits=4, max_qubits=4, max_gates=30))
    for _ in range(10):
        a = g.circuit()
        b = a.copy(a.ops[:-1]) if len(a) > 1 else a
        u = check_equivalent(a, b)
        s = check_equivalent(a, b, max_unitary_qubits=0)
        assert u.equivalent == s.equivalent
    big = Generator(9, GenConfig(min_qubits=12, max_qubits=12, max_gates=60)).circuit()
    assert check_equivalent(big, big.copy()).equivalent
    assert not check_equivalent(big, big.copy(big.ops + [Op("x", (3,))])).equivalent


def test_generator_deterministic_and_valid():
    a = [Generator(42).circuit().to_json() for _ in range(3)]
    assert len(set(a)) == 1
    g = Generator(1)
    for _ in range(300):
        circ = g.circuit()
        for o in circ.ops:
            assert o.name in DEFAULT_GENERATOR_GATES or o.name in ("h", "x", "t", "rz", "cx")
            assert len(set(o.qubits)) == len(o.qubits) and max(o.qubits) < circ.num_qubits
        circ.to_qasm()


def test_restricted_gate_set():
    g = Generator(3, GenConfig(gates=["cx", "rz", "h"]))
    for _ in range(100):
        assert set(g.circuit().gate_counts()) <= {"cx", "rz", "h", "x", "t"}


def test_inverses():
    for name, gd in GATES.items():
        op = Op(name, tuple(range(gd.num_qubits)), tuple([0.37, 1.1, -2.0][: gd.num_params]))
        try:
            inv = inverse(op)
        except ValueError:
            continue
        assert check_equivalent(Circuit(gd.num_qubits, [op, inv]), Circuit(gd.num_qubits)).equivalent, name


def test_json_roundtrip_with_matrix():
    circ = c(2, ("rx", [0], [0.1]), ("cx", [0, 1]))
    circ.ops.append(Op("mat", (1,), (), np.array([[0, 1j], [1j, 0]])))
    back = Circuit.from_json(circ.to_json())
    assert check_equivalent(circ, back).equivalent and np.allclose(unitary(circ), unitary(back))


def test_qasm_pretty_angles():
    q = c(1, ("rz", [0], [math.pi / 4]), ("rx", [0], [-math.pi]), ("ry", [0], [0.123])).to_qasm()
    assert "rz(pi/4)" in q and "rx(-pi)" in q and "ry(0.123)" in q


def test_reducer_finds_minimal_core():
    # "bug": any circuit containing an rz followed (anywhere later) by a cx on qubit 1
    def fails(circ):
        seen_rz = False
        for o in circ.ops:
            if o.name == "rz":
                seen_rz = True
            if seen_rz and o.name == "cx" and 1 in o.qubits:
                return True
        return False

    big = Generator(11, GenConfig(min_qubits=4, max_qubits=4, min_gates=60, max_gates=60)).circuit()
    big.ops.insert(0, Op("rz", (0,), (0.3,)))
    big.ops.append(Op("cx", (0, 1)))
    assert fails(big)
    small = reduce(big, fails)
    assert fails(small)
    assert len(small) == 2
    assert small.ops[0].params == (0.0,) or small.ops[0].params[0] in (math.pi, math.pi / 2)
