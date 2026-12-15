"""Pure-Python reference optimizer, plus deliberately buggy mutants.

`refopt` is a small but real peephole optimizer. It lets the whole pipeline
run (and be tested) without any third-party compiler installed. `mutant`
contains injected miscompilations; the test suite checks the fuzzer finds,
minimizes and reports them. `mutant` is never enabled by default.
"""
from __future__ import annotations

import json
import math

from ..circuit import Circuit, Op
from ..generator import inverse
from .base import Backend, CompileResult

_ROT = {"rx", "ry", "rz", "p", "u1"}
_ZDIAG = {"rz", "p", "u1", "z", "s", "sdg", "t", "tdg"}


def _next_on_wires(ops, i):
    """Index of the next op that shares a qubit with ops[i], or None."""
    qs = set(ops[i].qubits)
    for j in range(i + 1, len(ops)):
        if qs & set(ops[j].qubits):
            return j
    return None


def _is_inverse_pair(a: Op, b: Op) -> bool:
    if a.qubits != b.qubits:
        return False
    try:
        inv = inverse(a)
    except ValueError:
        return False
    return inv.name == b.name and all(abs(x - y) < 1e-12 for x, y in zip(inv.params, b.params))


def cancel_pairs(ops):
    changed = True
    while changed:
        changed = False
        for i in range(len(ops)):
            j = _next_on_wires(ops, i)
            # j is the first op touching any wire of ops[i]; with identical
            # qubit tuples it is therefore the next op on every one of them.
            if j is not None and _is_inverse_pair(ops[i], ops[j]):
                ops = ops[:i] + ops[i + 1 : j] + ops[j + 1 :]
                changed = True
                break
    return ops


def merge_rotations(ops, wrap=2 * math.pi, drop_below=1e-12):
    changed = True
    while changed:
        changed = False
        for i in range(len(ops)):
            a = ops[i]
            if a.name not in _ROT:
                continue
            j = _next_on_wires(ops, i)
            if j is None:
                continue
            b = ops[j]
            if b.name == a.name and b.qubits == a.qubits:
                t = a.params[0] + b.params[0]
                # rx/ry/rz have period 4*pi exactly, 2*pi up to global phase
                t = math.remainder(t, wrap)
                new = [] if abs(t) < drop_below else [Op(a.name, a.qubits, (t,))]
                ops = ops[:i] + new + ops[i + 1 : j] + ops[j + 1 :]
                changed = True
                break
        else:
            for i, a in enumerate(ops):
                if a.name in _ROT and abs(math.remainder(a.params[0], wrap)) < drop_below:
                    ops = ops[:i] + ops[i + 1 :]
                    changed = True
                    break
    return ops


def commute_through_cx(ops, through_target=False):
    """Move Z-diagonal single-qubit gates rightward past a CX on its control
    (correct), or past its *target* when `through_target` (a planted bug)."""
    for _ in range(4 * len(ops) + 1):
        moved = False
        for i in range(len(ops) - 1):
            a = ops[i]
            if a.name not in _ZDIAG:
                continue
            j = _next_on_wires(ops, i)
            if j is None:
                continue
            b = ops[j]
            role = 0 if through_target is False else 1
            if b.name == "cx" and b.qubits[role] == a.qubits[0]:
                # only safe to swap if nothing in between touches a's qubit
                ops = ops[:i] + ops[i + 1 : j + 1] + [a] + ops[j + 1 :]
                moved = True
                break
        if not moved:
            break
    return ops


def optimize(circ: Circuit, level: int, bugs: frozenset = frozenset()) -> Circuit:
    ops = list(circ.ops)
    if level >= 1:
        ops = cancel_pairs(ops)
    if level >= 2:
        wrap = math.pi if "wrap_mod_pi" in bugs else 2 * math.pi
        drop = 1e-3 if "drop_small" in bugs else 1e-12
        ops = merge_rotations(ops, wrap, drop)
    if level >= 3:
        ops = commute_through_cx(ops, through_target="rz_through_target" in bugs)
        ops = merge_rotations(ops, math.pi if "wrap_mod_pi" in bugs else 2 * math.pi,
                              1e-3 if "drop_small" in bugs else 1e-12)
        ops = cancel_pairs(ops)
    return circ.copy(ops)


class ReferenceBackend(Backend):
    name = "refopt"

    def configs(self):
        return ["O0", "O1", "O2", "O3"]

    def versions(self):
        from .. import __version__
        return {"qfuzz-refopt": __version__}

    def compile(self, circ, config, seed):
        return CompileResult(optimize(circ, int(config[1])))

    def repro_script(self, circ, config, seed):
        return (
            "from qfuzz.circuit import Circuit\n"
            "from qfuzz.backends.reference import optimize\n"
            "from qfuzz.sim import check_equivalent\n"
            f"c = Circuit.from_json({json.dumps(circ.to_json())})\n"
            f"print(check_equivalent(c, optimize(c, {int(config[1])})))\n"
        )


class MutantBackend(ReferenceBackend):
    """refopt with planted miscompilations, for testing the fuzzer itself."""

    name = "mutant"
    BUGS = {
        "rz_through_target": 3,   # commute Z rotations through a CX target
        "wrap_mod_pi": 2,         # reduce angles mod pi instead of 2*pi
        "drop_small": 2,          # drop rotations below 1e-3 rad
    }

    def configs(self):
        return list(self.BUGS)

    def compile(self, circ, config, seed):
        return CompileResult(optimize(circ, self.BUGS[config], frozenset([config])))

    def repro_script(self, circ, config, seed):
        return (
            "from qfuzz.circuit import Circuit\n"
            "from qfuzz.backends.reference import optimize\n"
            "from qfuzz.sim import check_equivalent\n"
            f"c = Circuit.from_json({json.dumps(circ.to_json())})\n"
            f"print(check_equivalent(c, optimize(c, {self.BUGS[config]}, frozenset([{config!r}]))))\n"
        )


class FaultyBackend(ReferenceBackend):
    """Harness self-test: exceptions, hangs and hard crashes on specific gates."""

    name = "faulty"

    def configs(self):
        return ["raise_on_ccx", "hang_on_cswap", "segfault_on_ch"]

    def compile(self, circ, config, seed):
        names = set(circ.gate_counts())
        if config == "raise_on_ccx" and "ccx" in names:
            raise ValueError(f"cannot decompose ccx on qubits {[o.qubits for o in circ.ops if o.name == 'ccx'][0]}")
        if config == "hang_on_cswap" and "cswap" in names:
            import time
            time.sleep(10**6)
        if config == "segfault_on_ch" and "ch" in names:
            import os
            import signal
            os.kill(os.getpid(), signal.SIGSEGV)
        return CompileResult(optimize(circ, 1))

    def repro_script(self, circ, config, seed):
        return (
            "from qfuzz.backends import get\nfrom qfuzz.circuit import Circuit\n"
            f"c = Circuit.from_json({json.dumps(circ.to_json())})\n"
            f"get('faulty').compile(c, {config!r}, {seed})\n"
        )
