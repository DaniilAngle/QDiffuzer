"""Gate table: the single source of truth for gate semantics in the fuzzer.

Matrix convention: for a gate applied to qubits [q0, q1, ...], the FIRST listed
qubit is the most significant bit of the matrix row/column index
("big-endian on the argument list"). This matches OpenQASM 2 argument order
(control first), Cirq's and tket's per-operation unitaries. Qiskit's
Operator is little-endian, so the Qiskit adapter reverses qubit lists when
it falls back to raw matrices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


def _phase(l):
    return np.array([[1, 0], [0, np.exp(1j * l)]], dtype=complex)


def _rx(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def _ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def _u3(t, p, l):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array(
        [[c, -np.exp(1j * l) * s], [np.exp(1j * p) * s, np.exp(1j * (p + l)) * c]],
        dtype=complex,
    )


def controlled(u: np.ndarray, n_controls: int = 1) -> np.ndarray:
    """Controls are the leading (most significant) qubits."""
    d = u.shape[0]
    full = np.eye(d * 2**n_controls, dtype=complex)
    full[-d:, -d:] = u
    return full


def _rzz(t):
    a, b = np.exp(-0.5j * t), np.exp(0.5j * t)
    return np.diag([a, b, b, a]).astype(complex)


def _rxx(t):
    return _two_pauli_rot(X, t)


def _ryy(t):
    return _two_pauli_rot(Y, t)


def _two_pauli_rot(p, t):
    pp = np.kron(p, p)
    return math.cos(t / 2) * np.eye(4, dtype=complex) - 1j * math.sin(t / 2) * pp


SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex) / 2


@dataclass(frozen=True)
class GateDef:
    name: str
    num_qubits: int
    num_params: int
    matrix: Callable[..., np.ndarray]
    self_inverse: bool = False


def _const(m):
    return lambda: m


GATES: dict[str, GateDef] = {}


def _reg(name, nq, npar, fn, self_inverse=False):
    GATES[name] = GateDef(name, nq, npar, fn, self_inverse)


_reg("id", 1, 0, _const(I2), True)
_reg("x", 1, 0, _const(X), True)
_reg("y", 1, 0, _const(Y), True)
_reg("z", 1, 0, _const(Z), True)
_reg("h", 1, 0, _const(H), True)
_reg("s", 1, 0, _const(_phase(math.pi / 2)))
_reg("sdg", 1, 0, _const(_phase(-math.pi / 2)))
_reg("t", 1, 0, _const(_phase(math.pi / 4)))
_reg("tdg", 1, 0, _const(_phase(-math.pi / 4)))
_reg("sx", 1, 0, _const(SX))
_reg("sxdg", 1, 0, _const(SX.conj().T))
_reg("rx", 1, 1, _rx)
_reg("ry", 1, 1, _ry)
_reg("rz", 1, 1, _rz)
_reg("p", 1, 1, _phase)
_reg("u1", 1, 1, _phase)
_reg("u2", 1, 2, lambda p, l: _u3(math.pi / 2, p, l))
_reg("u3", 1, 3, _u3)
_reg("u", 1, 3, _u3)
_reg("cx", 2, 0, _const(controlled(X)), True)
_reg("cy", 2, 0, _const(controlled(Y)), True)
_reg("cz", 2, 0, _const(controlled(Z)), True)
_reg("ch", 2, 0, _const(controlled(H)), True)
_reg("swap", 2, 0, _const(SWAP), True)
_reg("iswap", 2, 0, _const(ISWAP))
_reg("crx", 2, 1, lambda t: controlled(_rx(t)))
_reg("cry", 2, 1, lambda t: controlled(_ry(t)))
_reg("crz", 2, 1, lambda t: controlled(_rz(t)))
_reg("cp", 2, 1, lambda l: controlled(_phase(l)))
_reg("cu1", 2, 1, lambda l: controlled(_phase(l)))
_reg("rzz", 2, 1, _rzz)
_reg("rxx", 2, 1, _rxx)
_reg("ryy", 2, 1, _ryy)
_reg("ccx", 3, 0, _const(controlled(X, 2)), True)
_reg("ccz", 3, 0, _const(controlled(Z, 2)), True)
_reg("cswap", 3, 0, _const(controlled(SWAP)), True)

# Gates the generator draws from by default: supported by OpenQASM 2 qelib1
# (so Qiskit and tket can import them) and mapped by the Cirq adapter.
DEFAULT_GENERATOR_GATES = [
    "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx",
    "rx", "ry", "rz", "p", "u3",
    "cx", "cy", "cz", "ch", "swap", "crz", "cp", "rzz",
    "ccx", "cswap",
]


def gate_matrix(name: str, params=()) -> np.ndarray:
    g = GATES[name]
    if len(params) != g.num_params:
        raise ValueError(f"{name} expects {g.num_params} params, got {len(params)}")
    return g.matrix(*params)
