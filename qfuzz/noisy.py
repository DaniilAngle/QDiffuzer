"""Would a finding be visible on real hardware? Noisy-simulation experiment.

For a mismatch finding this compares two device-ready circuits:

    C (control) = a CORRECT compilation of the circuit by the same compiler and pipeline
    B (bug)     = the miscompiled output

The control is the same pipeline applied to the circuit with its near-special
angles rounded (qfuzz.triage.snapped). It differs from the input by at most
the tiny offsets (typically 1e-10 rad), and for tolerance bugs it compiles
correctly, so C and B have similar gate structure and therefore similar noise.
Comparing B with the *uncompiled* original instead would mostly measure the
difference in gate count, not the bug. If no such control exists (no
near-special angles, or the rounded circuit is also miscompiled), the original
circuit is used and the result says so.

Both get the same single-qubit input/measurement rotations, chosen in
noiseless simulation to maximise the total variation distance (TVD) between
their outcome distributions: many miscompilations are pure phase errors,
invisible from |0..0> measured in Z.

They are then compiled for an IBM device's native gates with
optimization_level=0 (translation and routing only, so nothing re-optimizes the
bug away) and run on that device's recorded noise model (qiskit-aer + the fake
backends from qiskit-ibm-runtime), `repeats` times each, to compare the C-B
difference with the run-to-run noise floor; a chi-square two-sample test gives a
p-value.

Needs the optional extras: pip install -e ".[noisy]"
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from . import backends, triage
from .backends.base import CompileResult
from .circuit import Circuit
from .sim import is_identity_perm, permutation_matrix, unitary

DEFAULT_DEVICE = "fake_fez"


# ------------------------------------------------------------- unitaries ---
def virtual_unitary(res: CompileResult, n: int) -> np.ndarray:
    """The compiled circuit's action in the frame of the input's (virtual) qubits:
    undo the initial and final layouts. Equals unitary(input) if compiled correctly."""
    v = unitary(res.circuit)
    if not is_identity_perm(res.final_layout):
        v = permutation_matrix(res.final_layout).conj().T @ v
    if not is_identity_perm(res.initial_layout):
        v = v @ permutation_matrix(res.initial_layout)
    return v


def _dist(u, v) -> float:
    ip = np.vdot(v, u)
    ph = ip / abs(ip) if abs(ip) > 1e-300 else 1.0
    return float(np.linalg.norm(u - ph * v) / np.sqrt(u.shape[0]))


# ---------------------------------------------------------------- design ---
def _u3(t, p, l):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -np.exp(1j * l) * s], [np.exp(1j * p) * s, np.exp(1j * (p + l)) * c]])


def _kron(ms):
    out = np.eye(1, dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def _probs(u, pre, post):
    # pre acts on |0..0>, so only its first column matters
    return np.abs(post @ (u @ pre[:, 0])) ** 2


def tvd(p, q) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


@dataclass
class Design:
    pre: list            # per virtual qubit: (theta, phi, lambda) of a U applied before the circuit
    post: list           # per virtual qubit: (theta, phi, lambda) of a U applied before measuring
    ideal_tvd: float     # noiseless TVD between control and bug with these bases


def design(w_a: np.ndarray, w_b: np.ndarray, n: int, seed: int = 0, tries: int = 400) -> Design:
    """Product input/measurement bases (per virtual qubit) maximising the noiseless
    TVD between two virtual-frame unitaries."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)

    def score(x):
        x = x.reshape(2, n, 3)
        pre = _kron([_u3(*a) for a in x[0]])
        post = _kron([_u3(*a) for a in x[1]])
        return tvd(_probs(w_a, pre, post), _probs(w_b, pre, post))

    best_x, best = np.zeros(6 * n), score(np.zeros(6 * n))
    for _ in range(tries):
        x = rng.uniform(-np.pi, np.pi, 6 * n)
        s = score(x)
        if s > best:
            best_x, best = x, s
    res = minimize(lambda x: -score(x), best_x, method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-9})
    if -res.fun > best:
        best_x, best = res.x, -res.fun
    x = best_x.reshape(2, n, 3)
    return Design(pre=x[0].tolist(), post=x[1].tolist(), ideal_tvd=float(best))


# ------------------------------------------------------------ circuits ---
def to_qiskit(circ: Circuit):
    """qfuzz IR -> Qiskit QuantumCircuit (named gates via QASM; matrices via UnitaryGate)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    qc = QuantumCircuit(circ.num_qubits)
    run: list = []

    def flush():
        if run:
            sub = QuantumCircuit.from_qasm_str(Circuit(circ.num_qubits, list(run)).to_qasm())
            qc.compose(sub, inplace=True)
            run.clear()

    for o in circ.ops:
        if o.name == "mat":
            flush()
            # our matrices are big-endian over o.qubits; Qiskit is little-endian -> reverse the list
            qc.append(UnitaryGate(o.mat), list(reversed(o.qubits)))
        else:
            run.append(o)
    flush()
    return qc


def experiment_circuit(res: CompileResult, n: int, d: Design, name: str):
    """Wrap a compiled circuit with the designed bases. Virtual qubit v is prepared
    on physical initial[v] and measured from physical final[v] into clbit v, so the
    classical outcome is always indexed by virtual qubit."""
    from qiskit import QuantumCircuit

    init = list(res.initial_layout) if res.initial_layout else list(range(n))
    fin = list(res.final_layout) if res.final_layout else list(range(n))
    qc = QuantumCircuit(n, n, name=name)
    for v in range(n):
        qc.u(*d.pre[v], init[v])
    qc.barrier()
    qc.compose(to_qiskit(res.circuit), inplace=True)
    qc.barrier()
    for v in range(n):
        qc.u(*d.post[v], fin[v])
        qc.measure(fin[v], v)
    return qc


def _ideal_dist(qc) -> np.ndarray:
    """Noiseless outcome distribution, indexed by the classical-bit integer."""
    from qiskit.quantum_info import Statevector

    meas = {qc.find_bit(i.qubits[0]).index: qc.find_bit(i.clbits[0]).index
            for i in qc.data if i.operation.name == "measure"}
    probs = Statevector(qc.remove_final_measurements(inplace=False)).probabilities()
    out = np.zeros(2**qc.num_clbits)
    for idx, p in enumerate(probs):
        k = 0
        for w, c in meas.items():
            k |= ((idx >> w) & 1) << c
        out[k] += p
    return out


def _vec(counts: dict, n: int) -> np.ndarray:
    v = np.zeros(2**n)
    for k, c in counts.items():
        v[int(k.replace(" ", ""), 2)] += c
    return v


# ----------------------------------------------------------------- run ---
@dataclass
class NoisyResult:
    sig: str
    backend: str
    label: str | None
    n_qubits: int
    device: str
    control: str                  # what the bug is compared with
    shots: int
    repeats: int
    ideal_tvd: float              # noiseless TVD control vs bug (designed bases)
    noisy_tvd: float              # TVD control vs bug on the noisy device, all shots pooled
    noise_floor: float            # expected TVD between two pooled samples of the SAME circuit
    noise_floor_sd: float
    noise_distortion: float       # TVD between ideal and noisy control: how much the device alone moves it
    p_value: float                # chi-square two-sample test, control vs bug pooled counts
    two_qubit_gates: list         # native 2q gate count after device compilation: [control, bug]
    verdict: str                  # visible | noise-dominated | not visible

    @property
    def visible(self) -> bool:
        return self.verdict == "visible"


_DEVICES: dict = {}


def _noise_model_backend(device: str):
    """Load one fake IBM backend (e.g. fake_fez -> FakeFez) and its simulator, cached."""
    if device not in _DEVICES:
        import warnings

        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime import fake_provider

        cls = getattr(fake_provider, "".join(p.capitalize() for p in device.split("_")), None)
        if cls is None:
            raise ValueError(f"unknown fake device {device!r} (e.g. fake_fez, fake_torino, fake_brisbane)")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dev = cls()
        _DEVICES[device] = (dev, AerSimulator.from_backend(dev))
    return _DEVICES[device]


def control_for(f: dict, orig: Circuit) -> tuple[CompileResult, str]:
    """A correct compilation of (almost exactly) the same circuit with the same pipeline."""
    if triage.offsets(orig):
        snap = triage.snapped(orig)
        try:
            res = backends.get(f["backend"]).compile(snap, f["trigger_config"], f["compile_seed"])
            if _dist(unitary(snap), virtual_unitary(res, orig.num_qubits)) < 1e-8:
                off = max(abs(x) for x in triage.offsets(orig))
                return res, f"same pipeline, angles rounded by <= {off:.0e} rad"
        except Exception:  # noqa: BLE001 - fall back to the original
            pass
    return CompileResult(orig), "uncompiled original (no correct same-pipeline control)"


def run_finding(f: dict, device: str = DEFAULT_DEVICE, shots: int = 20000, repeats: int = 4,
                seed: int = 0, save_dir: str | None = None, alpha: float = 1e-3) -> NoisyResult:
    from qiskit import transpile
    from scipy.stats import chi2_contingency

    if f["kind"] != "mismatch":
        raise ValueError("noisy comparison only applies to mismatch findings")
    orig = Circuit.from_json(f["minimized"])
    n = orig.num_qubits
    bug = backends.get(f["backend"]).compile(orig, f["trigger_config"], f["compile_seed"])
    ctrl, ctrl_note = control_for(f, orig)

    d = design(virtual_unitary(ctrl, n), virtual_unitary(bug, n), n, seed=seed)
    c_qc = experiment_circuit(ctrl, n, d, "control")
    b_qc = experiment_circuit(bug, n, d, "bug")

    # Self-check: the circuits we built must show exactly the designed ideal difference.
    pc, pb = _ideal_dist(c_qc), _ideal_dist(b_qc)
    if abs(tvd(pc, pb) - d.ideal_tvd) > 1e-6:
        raise RuntimeError(f"experiment construction error: built TVD {tvd(pc, pb):.3g} "
                           f"!= designed {d.ideal_tvd:.3g}")

    dev, sim = _noise_model_backend(device)
    tc, tb = transpile([c_qc, b_qc], dev, optimization_level=0, seed_transpiler=seed)
    two_q = [sum(1 for i in t.data if i.operation.num_qubits == 2 and i.operation.name != "barrier")
             for t in (tc, tb)]

    runs_c, runs_b = [], []
    for r in range(repeats):
        result = sim.run([tc, tb], shots=shots, seed_simulator=seed * 1000 + r).result()
        runs_c.append(_vec(result.get_counts(0), n))
        runs_b.append(_vec(result.get_counts(1), n))
    tot_c, tot_b = sum(runs_c), sum(runs_b)
    noisy = tvd(tot_c / tot_c.sum(), tot_b / tot_b.sum())
    # Floor: TVD between repeats of the same circuit, scaled from `shots` to the pooled sample size.
    floors = [tvd(x[i] / shots, x[j] / shots) for x in (runs_c, runs_b)
              for i in range(repeats) for j in range(i + 1, repeats)]
    scale = 1 / np.sqrt(repeats)
    floor, floor_sd = float(np.mean(floors)) * scale, float(np.std(floors)) * scale
    distortion = tvd(pc, tot_c / tot_c.sum())
    table = np.vstack([tot_c, tot_b])
    table = table[:, table.sum(0) > 0]
    p = float(chi2_contingency(table)[1]) if table.shape[1] > 1 else 1.0
    significant = p < alpha and noisy > floor + 5 * max(floor_sd, 1e-12)
    if not significant:
        verdict = "not visible"
    elif d.ideal_tvd >= 0.5 * noisy:
        verdict = "visible"           # the miscompilation itself explains the measured difference
    else:
        # Real but mostly not the bug: control and bug accumulate different noise
        # (e.g. different native 2q gate counts), which the ideal difference can't explain.
        verdict = "noise-dominated"

    out = NoisyResult(f["sig"], f["backend"], f.get("label"), n, device, ctrl_note, shots, repeats,
                      d.ideal_tvd, noisy, floor, floor_sd, distortion, p, two_q, verdict)
    if save_dir:
        from qiskit import qpy

        os.makedirs(save_dir, exist_ok=True)
        base = os.path.join(save_dir, f"{f['backend']}-{f['sig']}")
        with open(base + ".qpy", "wb") as fh:
            qpy.dump([c_qc, b_qc], fh)
        with open(base + ".json", "w") as fh:
            json.dump({**asdict(out), "visible": out.visible, "design": asdict(d),
                       "note": "qpy holds [control, bug] logical circuits with the designed bases. "
                               "For hardware, transpile with optimization_level=0 so neither is "
                               "re-optimized; outcomes are indexed by virtual qubit."}, fh, indent=2)
    return out
