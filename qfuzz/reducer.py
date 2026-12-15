"""Test-case reduction: delta debugging over gates, then simplify angles and
drop unused qubits. `still_fails(circuit) -> bool` must re-run the compiler
and report whether the *same* failure still occurs."""
from __future__ import annotations

import math
from typing import Callable

from .circuit import Circuit, Op


class Budget:
    def __init__(self, n):
        self.left = n

    def take(self):
        self.left -= 1
        return self.left >= 0


def ddmin(circ: Circuit, still_fails: Callable[[Circuit], bool], budget: Budget) -> Circuit:
    ops = list(circ.ops)
    n = 2
    while len(ops) >= 2:
        chunk = max(1, len(ops) // n)
        reduced = False
        for start in range(0, len(ops), chunk):
            candidate = ops[:start] + ops[start + chunk:]
            if not candidate:
                continue
            if not budget.take():
                return circ.copy(ops)
            if still_fails(circ.copy(candidate)):
                ops = candidate
                n = max(n - 1, 2)
                reduced = True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(ops), n * 2)
    return circ.copy(ops)


_NICE = [0.0, math.pi, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4, 1.0]


def simplify_params(circ: Circuit, still_fails, budget: Budget) -> Circuit:
    ops = list(circ.ops)
    for i, op in enumerate(ops):
        if not op.params:
            continue
        for j in range(len(op.params)):
            p = op.params[j]
            options = _NICE + [round(p / (math.pi / 4)) * math.pi / 4, round(p, 3)]
            for v in options:
                if v == p:
                    break  # already as simple as any remaining option
                ps = list(ops[i].params)
                ps[j] = v
                trial = ops[:i] + [Op(op.name, op.qubits, tuple(ps))] + ops[i + 1:]
                if not budget.take():
                    return circ.copy(ops)
                if still_fails(circ.copy(trial)):
                    ops = trial
                    break
    return circ.copy(ops)


def compact_qubits(circ: Circuit, still_fails, budget: Budget) -> Circuit:
    used = sorted({q for o in circ.ops for q in o.qubits})
    if len(used) == circ.num_qubits or not used:
        return circ
    remap = {q: i for i, q in enumerate(used)}
    cand = Circuit(len(used), [Op(o.name, tuple(remap[q] for q in o.qubits), o.params, o.mat) for o in circ.ops])
    if budget.take() and still_fails(cand):
        return cand
    return circ


def reduce(circ: Circuit, still_fails, max_tests: int = 400) -> Circuit:
    budget = Budget(max_tests)
    best = circ
    for _ in range(3):  # iterate to a fixpoint (cheap once small)
        before = (len(best), best.num_qubits)
        best = ddmin(best, still_fails, budget)
        best = compact_qubits(best, still_fails, budget)
        if (len(best), best.num_qubits) == before:
            break
    best = simplify_params(best, still_fails, budget)
    return best
