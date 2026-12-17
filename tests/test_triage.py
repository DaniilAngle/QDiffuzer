"""Auto-labelling of mismatches: approximation vs tolerance-bug vs miscompile."""
import math

from qfuzz import triage
from qfuzz.backends.reference import optimize
from qfuzz.circuit import Circuit
from qfuzz.sim import check_equivalent


def circ(*ops, n=1):
    c = Circuit(n)
    for name, qs, ps in ops:
        c.append(name, qs, ps)
    return c


def compiler(drop_below=0.0, window=None):
    """A fake compiler returning `passes(c)`: drops rotations below `drop_below`;
    with `window=(lo, hi)` it also corrupts any angle whose offset from k*pi/4 is in that band."""
    def passes(c):
        for o in c.ops:
            for p in o.params:
                off = abs(p - round(p / (math.pi / 4)) * math.pi / 4)
                if 0 < abs(p) < drop_below:
                    return False
                if window and window[0] <= off <= window[1]:
                    return False
        return True
    return passes


def test_offsets_snap_enlarge():
    c = circ(("rz", [0], [1e-4]), ("rx", [0], [math.pi - 1e-10]), ("ry", [0], [0.3]), ("rz", [0], [math.pi / 2]))
    offs = triage.offsets(c)
    assert len(offs) == 2 and max(abs(x) for x in offs) == 1e-4      # 0.3 and exact pi/2 are not offsets
    s = triage.snapped(c)
    assert [o.params[0] for o in s.ops] == [0.0, math.pi, 0.3, math.pi / 2]
    e = triage.enlarged(c)
    assert e.ops[0].params[0] == 1e-2 and abs(e.ops[1].params[0] - (math.pi - 1e-8)) < 1e-15
    assert triage.enlarged(circ(("rz", [0], [-9e-4]))).ops[0].params[0] == -triage.SCALE_CAP   # capped, sign kept


def test_dropped_tiny_rotation_is_approximation():
    c = circ(("h", [0], []), ("rz", [0], [1e-4]))
    lab = triage.classify(5e-5, c, compiler(drop_below=1e-3))
    assert lab.label == triage.APPROXIMATION and abs(lab.amplification - 0.5) < 1e-9


def test_bug_that_only_involves_a_small_angle_is_not_approximation():
    # Fails for ANY non-zero rz (e.g. commuted through a CX target), so enlarging still fails.
    always = lambda c: all(not (o.name == "rz" and o.params[0] != 0) for o in c.ops)
    lab = triage.classify(5e-5, circ(("rz", [0], [1e-4])), always)
    assert lab.label == triage.MISCOMPILE


def test_amplified_offset_is_tolerance_bug():
    c = circ(("x", [0], []), ("u3", [0], [-2 * math.pi + 1e-10, 0.0, 0.56 * math.pi]))
    lab = triage.classify(0.19, c, compiler(window=(5e-11, 5e-10)))
    assert lab.label == triage.TOLERANCE_BUG and lab.amplification > 1e8


def test_no_near_special_angles_is_miscompile():
    lab = triage.classify(0.7, circ(("rx", [0], [0.3])), lambda c: False)
    assert lab.label == triage.MISCOMPILE and lab.amplification is None


def test_classify_against_real_optimizer_drop():
    # End-to-end with the reference optimizer's planted "drop_small" behaviour.
    c = circ(("rx", [0], [5e-4]))
    bugs = frozenset(["drop_small"])
    passes = lambda x: check_equivalent(x, optimize(x, 2, bugs), tol=1e-5).equivalent
    d = check_equivalent(c, optimize(c, 2, bugs)).distance
    assert triage.classify(d, c, passes).label == triage.APPROXIMATION
