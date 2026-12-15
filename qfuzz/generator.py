"""Random circuit generation, biased toward shapes that exercise optimizers.

Purely uniform random circuits rarely give an optimizer anything to do, so a
fraction of the generated material is built from patterns that trigger
rewrite rules: inverse pairs separated by commuting gates, runs of the same
rotation, angles that sum to multiples of 2*pi, tiny angles near tolerance
thresholds, and Clifford+T angles that enable exact simplifications.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .circuit import Circuit, Op
from .gates import DEFAULT_GENERATOR_GATES, GATES

_INVERSE_NAME = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
_NEGATE_PARAMS = {"rx", "ry", "rz", "p", "u1", "crx", "cry", "crz", "cp", "cu1", "rzz", "rxx", "ryy"}


def inverse(op: Op) -> Op:
    g = GATES[op.name]
    if g.self_inverse:
        return op
    if op.name in _INVERSE_NAME:
        return Op(_INVERSE_NAME[op.name], op.qubits)
    if op.name in _NEGATE_PARAMS:
        return Op(op.name, op.qubits, tuple(-p for p in op.params))
    if op.name in ("u3", "u"):
        t, p, l = op.params
        return Op(op.name, op.qubits, (-t, -l, -p))
    raise ValueError(f"no inverse rule for {op.name}")


@dataclass
class GenConfig:
    min_qubits: int = 1
    max_qubits: int = 5
    min_gates: int = 1
    max_gates: int = 40
    gates: list[str] = field(default_factory=lambda: list(DEFAULT_GENERATOR_GATES))
    pattern_prob: float = 0.4     # chance each "chunk" is a structured pattern


class Generator:
    def __init__(self, seed: int, cfg: GenConfig | None = None):
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg or GenConfig()

    # ---- angles --------------------------------------------------------
    def angle(self) -> float:
        r = self.rng.random()
        if r < 0.35:
            return float(self.rng.uniform(-2 * math.pi, 2 * math.pi))
        if r < 0.65:  # Clifford+T multiples
            return float(self.rng.integers(-8, 9) * math.pi / 4)
        if r < 0.75:  # tiny angles near tolerance thresholds
            return float(self.rng.choice([1e-12, 1e-9, -1e-9, 1e-7, 1e-5, 1e-4, -1e-4, 5e-4]))
        if r < 0.85:  # just off a special value
            base = self.rng.integers(-4, 5) * math.pi / 2
            return float(base + self.rng.choice([1e-10, -1e-10, 1e-6, -1e-6]))
        if r < 0.92:  # large angles (wrap-around handling)
            return float(self.rng.uniform(-1000, 1000))
        return 0.0

    # ---- primitives ----------------------------------------------------
    def random_op(self, n: int) -> Op:
        names = [g for g in self.cfg.gates if GATES[g].num_qubits <= n]
        name = names[self.rng.integers(len(names))]
        g = GATES[name]
        qs = tuple(int(q) for q in self.rng.choice(n, size=g.num_qubits, replace=False))
        ps = tuple(self.angle() for _ in range(g.num_params))
        return Op(name, qs, ps)

    def _commuting_filler(self, op: Op, n: int) -> list[Op]:
        """Gates on disjoint qubits (trivially commute with op)."""
        free = [q for q in range(n) if q not in op.qubits]
        out = []
        for _ in range(int(self.rng.integers(0, 3))):
            if not free:
                break
            q = int(self.rng.choice(free))
            name = str(self.rng.choice(["h", "x", "t", "rz"]))
            out.append(Op(name, (q,), (self.angle(),) if name == "rz" else ()))
        return out

    def _rot(self, choices) -> str | None:
        ok = [c for c in choices if c in self.cfg.gates]
        return str(self.rng.choice(ok)) if ok else None

    def pattern(self, n: int) -> list[Op]:
        kind = self.rng.integers(6)
        name = self._rot(["rz", "rx", "ry", "p"])
        if kind in (1, 2, 5) and name is None:
            return [self.random_op(n)]
        if kind == 0:  # inverse pair, possibly separated
            op = self.random_op(n)
            return [op, *self._commuting_filler(op, n), inverse(op)]
        if kind == 1:  # run of the same rotation on one qubit
            q = int(self.rng.integers(n))
            return [Op(name, (q,), (self.angle(),)) for _ in range(int(self.rng.integers(2, 6)))]
        if kind == 2 and n >= 2:  # rotations that cancel or sum to 2*pi*k
            q = int(self.rng.integers(n))
            a = self.angle()
            k = int(self.rng.integers(-2, 3))
            return [Op(name, (q,), (a,)), Op(name, (q,), (2 * math.pi * k - a,))]
        if kind == 3 and n >= 2:  # CX ladder and its mirror (palindrome)
            qs = [int(q) for q in self.rng.permutation(n)[: int(self.rng.integers(2, n + 1))]]
            ladder = [Op("cx", (qs[i], qs[i + 1])) for i in range(len(qs) - 1)]
            mid = [self.random_op(n)] if self.rng.random() < 0.5 else []
            return ladder + mid + ladder[::-1]
        if kind == 4:  # U ... U^dagger block
            block = [self.random_op(n) for _ in range(int(self.rng.integers(1, 4)))]
            return block + [inverse(o) for o in reversed(block)]
        if kind == 5 and n >= 2:  # rotation around a CX (commutation rules)
            c, t = (int(q) for q in self.rng.choice(n, size=2, replace=False))
            rot = self._rot(["rz", "rx", "p"]) or name
            on = c if self.rng.random() < 0.5 else t
            return [Op(rot, (on,), (self.angle(),)), Op("cx", (c, t)), Op(rot, (on,), (self.angle(),))]
        return [self.random_op(n)]

    def circuit(self) -> Circuit:
        c = self.cfg
        n = int(self.rng.integers(c.min_qubits, c.max_qubits + 1))
        target = int(self.rng.integers(c.min_gates, c.max_gates + 1))
        ops: list[Op] = []
        while len(ops) < target:
            if self.rng.random() < c.pattern_prob:
                ops.extend(self.pattern(n))
            else:
                ops.append(self.random_op(n))
        return Circuit(n, [self._restrict(o) for o in ops])

    def _restrict(self, op: Op) -> Op:
        """Patterns may produce gates outside the configured set (e.g. sxdg);
        rewrite those into allowed equivalents (up to global phase)."""
        if op.name in self.cfg.gates or op.name in ("h", "x", "t", "rz", "cx"):
            return op
        if op.name == "sxdg":
            return Op("rx", op.qubits, (-math.pi / 2,))
        if op.name == "sx":
            return Op("rx", op.qubits, (math.pi / 2,))
        phase_like = {"s": math.pi / 2, "sdg": -math.pi / 2, "t": math.pi / 4, "tdg": -math.pi / 4}
        if op.name in phase_like:
            return Op("rz", op.qubits, (phase_like[op.name],))
        if op.name in ("u1", "p"):
            return Op("rz", op.qubits, op.params)
        raise ValueError(f"generator produced disallowed gate {op.name}")
