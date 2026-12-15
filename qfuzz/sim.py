"""Independent NumPy simulator + equivalence oracle.

The fuzzer never trusts a compiler's own simulator to judge that compiler.
Tensor convention: axis i of a state tensor is qubit i; flattening uses C
order, so qubit 0 is the most significant bit of a basis index.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .circuit import Circuit, Op


def apply_op(state: np.ndarray, op: Op, n: int) -> np.ndarray:
    """state has shape (2,)*n + extra; returns new state of same shape."""
    k = len(op.qubits)
    m = op.matrix().reshape((2,) * (2 * k))
    out = np.tensordot(m, state, axes=(list(range(k, 2 * k)), list(op.qubits)))
    # tensordot puts the k output axes first; move them back into place.
    return np.moveaxis(out, list(range(k)), list(op.qubits))


def run(circ: Circuit, state: np.ndarray) -> np.ndarray:
    """Apply circ to a flat state vector (or a (2^n, m) batch of columns)."""
    n = circ.num_qubits
    batch = state.shape[1:] if state.ndim > 1 else ()
    t = state.reshape((2,) * n + batch)
    for op in circ.ops:
        t = apply_op(t, op, n)
    return t.reshape(state.shape)


def unitary(circ: Circuit) -> np.ndarray:
    d = 2**circ.num_qubits
    return run(circ, np.eye(d, dtype=complex))


def permutation_matrix(perm: list[int]) -> np.ndarray:
    """Unitary moving the content of qubit v to qubit perm[v]."""
    n = len(perm)
    d = 2**n
    t = np.eye(d, dtype=complex).reshape((2,) * n + (d,))
    inv = [0] * n
    for v, p in enumerate(perm):
        inv[p] = v
    t = np.transpose(t, inv + [n])
    return t.reshape(d, d)


def is_identity_perm(p) -> bool:
    return p is None or list(p) == list(range(len(p)))


@dataclass
class EquivResult:
    equivalent: bool
    # min over global phase of ||U - e^{i phi} V||_F / sqrt(d): linear in the size
    # of an error (infidelity is quadratic and hides small dropped rotations).
    distance: float
    method: str                # "unitary" or "statevector"
    hint: str = ""             # triage hint, e.g. "matches up to qubit permutation (1,0,2)"


def check_equivalent(
    original: Circuit,
    compiled: Circuit,
    initial_layout: list[int] | None = None,
    final_layout: list[int] | None = None,
    tol: float = 1e-6,
    max_unitary_qubits: int = 10,
    n_probe_states: int = 4,
    rng: np.random.Generator | None = None,
) -> EquivResult:
    """Is `compiled` (on physical qubits) == original up to global phase,
    given layouts mapping virtual qubit v -> physical qubit at input/output?"""
    n = original.num_qubits
    if compiled.num_qubits != n:
        raise ValueError(
            f"compiled circuit has {compiled.num_qubits} qubits, original {n}; "
            "adapters must restrict to n physical qubits"
        )
    pi_ = permutation_matrix(initial_layout) if not is_identity_perm(initial_layout) else None
    pf_ = permutation_matrix(final_layout) if not is_identity_perm(final_layout) else None

    if n <= max_unitary_qubits:
        u = unitary(original)
        v = unitary(compiled)
        expected = u
        if pi_ is not None:
            expected = expected @ pi_.conj().T
        if pf_ is not None:
            expected = pf_ @ expected
        dist = phase_aligned_distance(expected, v) / np.sqrt(2**n)
        ok = bool(dist <= tol)
        hint = "" if ok else _triage_hint(expected, v, n)
        return EquivResult(ok, float(dist), "unitary", hint)

    rng = rng or np.random.default_rng(0)
    d = 2**n
    outs_a, outs_b = [], []
    for _ in range(n_probe_states):
        psi = rng.normal(size=d) + 1j * rng.normal(size=d)
        psi /= np.linalg.norm(psi)
        a = run(original, psi)
        if pf_ is not None:
            a = pf_ @ a
        b_in = pi_ @ psi if pi_ is not None else psi
        outs_a.append(a)
        outs_b.append(run(compiled, b_in))
    # one common phase for all probes, otherwise it isn't a *global* phase
    dist = phase_aligned_distance(np.stack(outs_a), np.stack(outs_b)) / np.sqrt(n_probe_states)
    return EquivResult(bool(dist <= tol), float(dist), "statevector")


def phase_aligned_distance(a: np.ndarray, b: np.ndarray) -> float:
    """min_phi ||a - e^{i phi} b||_F"""
    ip = np.vdot(b, a)
    phase = ip / abs(ip) if abs(ip) > 1e-300 else 1.0
    return float(np.linalg.norm(a - phase * b))


def _triage_hint(expected: np.ndarray, v: np.ndarray, n: int) -> str:
    """Cheap checks that help a human triage a mismatch."""
    d = 2**n
    if n <= 6:
        for perm in itertools.permutations(range(n)):
            if list(perm) == list(range(n)):
                continue
            p = permutation_matrix(list(perm))
            if phase_aligned_distance(p @ expected, v) / np.sqrt(d) < 1e-6:
                return f"matches up to an output qubit permutation {perm} (layout/routing bookkeeping?)"
            if phase_aligned_distance(expected @ p, v) / np.sqrt(d) < 1e-6:
                return f"matches up to an input qubit permutation {perm} (layout bookkeeping?)"
    if phase_aligned_distance(expected.conj(), v) / np.sqrt(d) < 1e-6:
        return "matches the complex conjugate (sign of an angle flipped?)"
    if phase_aligned_distance(expected.conj().T, v) / np.sqrt(d) < 1e-6:
        return "matches the inverse/adjoint (gate order reversed?)"
    return ""
