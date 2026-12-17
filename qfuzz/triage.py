"""Automatic labelling of mismatch findings.

Optimizers routinely drop rotations that are close to the identity (Qiskit at
O2/O3, tket's Clifford passes). Those are tolerance decisions, not
miscompilations, yet they show up as mismatches. Each mismatch gets a label:

  approximation  The error is no bigger than the near-special angles in the
                 circuit (amplification <= AMPLIFICATION_MAX), the failure
                 disappears when those angles are rounded to their special
                 value, AND it also disappears when their offsets are made
                 larger. So the compiler handles real rotations correctly and
                 only drops tiny ones. Status becomes "approximation"; never filed.
  tolerance-bug  Rounding the near-special angles fixes it, but the error is
                 far bigger than the offsets: the compiler turned a negligible
                 offset into a large error (e.g. treating pi - 1e-10 as pi in one
                 place and not in another). A real bug.
  miscompile     Anything else. A real bug.

"Near-special" means within NEAR of a multiple of pi/4, excluding exact ones.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .circuit import Circuit, Op

NEAR = 1e-3                 # an angle this close to k*pi/4 counts as "almost special"
AMPLIFICATION_MAX = 2.0     # dropping a rotation by eps costs at most ~eps/2 in our distance
SCALE = 100.0               # how much to enlarge offsets for the "handles real rotations" check
SCALE_CAP = 0.05            # ... but never beyond this many radians

APPROXIMATION, TOLERANCE_BUG, MISCOMPILE = "approximation", "tolerance-bug", "miscompile"
LABELS = (APPROXIMATION, TOLERANCE_BUG, MISCOMPILE)


@dataclass
class Label:
    label: str
    amplification: float | None   # error distance / largest near-special offset
    note: str


def _special(p: float) -> float:
    return round(p / (math.pi / 4)) * (math.pi / 4)


def offsets(circ: Circuit) -> list[float]:
    """Signed offsets of the near-special (but not exactly special) angles."""
    out = []
    for o in circ.ops:
        for p in o.params:
            off = p - _special(p)
            if 0 < abs(off) <= NEAR:
                out.append(off)
    return out


def _map_offsets(circ: Circuit, fn) -> Circuit:
    ops = []
    for o in circ.ops:
        ps = []
        for p in o.params:
            off = p - _special(p)
            ps.append(_special(p) + fn(off) if 0 < abs(off) <= NEAR else p)
        ops.append(Op(o.name, o.qubits, tuple(ps), o.mat))
    return Circuit(circ.num_qubits, ops)


def snapped(circ: Circuit) -> Circuit:
    """Near-special angles rounded to their special value."""
    return _map_offsets(circ, lambda off: 0.0)


def enlarged(circ: Circuit) -> Circuit:
    """Near-special offsets made SCALE times bigger (capped), keeping their sign."""
    return _map_offsets(circ, lambda off: math.copysign(min(abs(off) * SCALE, SCALE_CAP), off))


def classify(distance: float, circ: Circuit, passes: Callable[[Circuit], bool]) -> Label:
    """`passes(c)` must recompile `c` with the same backend/config and return
    True if the result is equivalent. Costs at most two extra compiles."""
    offs = offsets(circ)
    if not offs:
        return Label(MISCOMPILE, None, "no near-special angles in the minimized circuit")
    pert = max(abs(x) for x in offs)
    amp = distance / pert
    if not passes(snapped(circ)):
        return Label(MISCOMPILE, amp, "still fails with near-special angles rounded")
    if amp > AMPLIFICATION_MAX:
        return Label(TOLERANCE_BUG, amp,
                     f"an angle offset of {pert:.0e} produces an error {amp:.3g}x larger; "
                     "rounding those angles makes it pass")
    if not passes(enlarged(circ)):
        return Label(MISCOMPILE, amp, "fails on small angles and still fails when they are enlarged")
    return Label(APPROXIMATION, amp,
                 f"drops rotation(s) within {pert:.0e} rad of a special angle; error {amp:.2g}x that "
                 "offset; larger offsets compile correctly")
