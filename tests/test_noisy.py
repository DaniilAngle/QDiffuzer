"""Noisy-simulation hardware-visibility experiment. Skipped without the [noisy] extras."""
import math

import numpy as np
import pytest

pytest.importorskip("qiskit_aer")
pytest.importorskip("qiskit_ibm_runtime")

from qfuzz import backends  # noqa: E402
from qfuzz.circuit import Circuit  # noqa: E402
from qfuzz.backends.base import CompileResult  # noqa: E402
from qfuzz.noisy import Design, _ideal_dist, experiment_circuit, run_finding, tvd  # noqa: E402


def finding(backend, config, circ, label=None):
    return dict(sig="test", backend=backend, kind="mismatch", label=label, trigger_config=config,
                compile_seed=0, minimized=circ.to_json())


def test_big_miscompile_is_visible_and_bases_matter():
    # wrap_mod_pi merges rx(2)+rx(2)=rx(4) as 4 mod pi: a large error.
    c = Circuit(1).append("rx", [0], [2.0]).append("rx", [0], [2.0])
    r = run_finding(finding("mutant", "wrap_mod_pi", c), shots=4000, repeats=3)
    assert r.ideal_tvd > 0.3 and r.visible and r.p_value < 1e-6
    assert r.control.startswith("uncompiled original")  # no near-special angles to round


def test_dropped_tiny_rotation_is_not_visible():
    c = Circuit(1).append("h", [0]).append("rx", [0], [5e-4])
    r = run_finding(finding("mutant", "drop_small", c, "approximation"), shots=4000, repeats=3)
    assert r.ideal_tvd < 1e-3 and not r.visible
    assert r.control.startswith("same pipeline")      # rounded-angle compile used as the control


def test_phase_error_needs_designed_bases():
    # A pure Z-phase error is invisible from |0> in Z; the designed bases must expose it.
    c = Circuit(1).append("rz", [0], [1.0]).append("rz", [0], [2.5])     # wrap_mod_pi: 3.5 -> 3.5 - pi
    r = run_finding(finding("mutant", "wrap_mod_pi", c), shots=4000, repeats=3)
    assert r.ideal_tvd > 0.9 and r.visible


def test_measurement_wiring_follows_compiler_permutation():
    # tket compiles this to one CX plus an implicit 3-cycle permutation; the experiment
    # circuits must then give identical distributions for ANY bases.
    if not backends.ALL["tket"].available():
        pytest.skip("tket not installed")
    c = Circuit(3).append("cx", [0, 2]).append("swap", [1, 0]).append("cx", [2, 1])
    res = backends.get("tket").compile(c, "clifford_simp", 0)
    assert res.final_layout != [0, 1, 2]
    rng = np.random.default_rng(1)
    for _ in range(3):
        d = Design(pre=rng.uniform(-math.pi, math.pi, (3, 3)).tolist(),
                   post=rng.uniform(-math.pi, math.pi, (3, 3)).tolist(), ideal_tvd=0.0)
        a = experiment_circuit(CompileResult(c), 3, d, "original")
        b = experiment_circuit(res, 3, d, "compiled")
        assert tvd(_ideal_dist(a), _ideal_dist(b)) < 1e-9
