"""End-to-end: the fuzzer must find planted bugs, survive crashes/hangs and
segfaults, deduplicate, and produce issue drafts."""
import os

from qfuzz import backends, report
from qfuzz.backends.reference import optimize
from qfuzz.circuit import Circuit
from qfuzz.executor import Executor
from qfuzz.fuzzer import FuzzConfig, Fuzzer, recheck
from qfuzz.generator import GenConfig, Generator
from qfuzz.sim import check_equivalent
from qfuzz.store import Store


def test_reference_optimizer_is_correct():
    g = Generator(123, GenConfig(max_qubits=4, max_gates=50))
    for _ in range(400):
        circ = g.circuit()
        for lvl in range(4):
            out = optimize(circ, lvl)
            assert check_equivalent(circ, out).equivalent, (lvl, circ.to_qasm())


def test_fuzzer_finds_all_planted_bugs(tmp_path):
    store = Store(str(tmp_path / "q.db"))
    cfg = FuzzConfig(backends=["refopt", "mutant"], out_dir=str(tmp_path / "f"), timeout=30)
    Fuzzer(cfg, store, seed=7).run(max_cases=300)
    findings = store.list()
    assert findings
    assert all(f["backend"] == "mutant" for f in findings), "refopt must have no false positives"
    found_bugs = {c for f in findings for c, k in f["configs"].items() if k == "mismatch"}
    assert found_bugs == set(backends.get("mutant").configs())
    # drop_small (drops rotations < 1e-3) is exactly tolerance behaviour -> one approximation
    # bucket; the two real miscompilations stay "new" and are never labelled approximation.
    approx = [f for f in findings if f["label"] == "approximation"]
    assert len(approx) == 1 and approx[0]["status"] == "approximation"
    assert approx[0]["trigger_config"] == "drop_small"
    real = [f for f in findings if f["label"] != "approximation"]
    assert {f["trigger_config"] for f in real} == {"rz_through_target", "wrap_mod_pi"}
    assert all(f["status"] == "new" for f in real)
    assert sum(f["hits"] for f in findings) > len(findings)          # dedup happened
    for f in findings:
        assert len(Circuit.from_json(f["minimized"])) <= 6
        assert os.path.exists(os.path.join(f["report_dir"], "ISSUE.md"))
        assert f["sig"] in report.body(f)
    # replay: still failing (mutant is not fixed)
    assert set(recheck(store, cfg).values()) == {"mismatch"}


def test_harness_survives_crash_hang_segfault(tmp_path):
    exe = Executor(timeout=3)
    try:
        crash = exe.run("faulty", "raise_on_ccx", Circuit(3).append("ccx", [0, 1, 2]), 0, 1e-5)
        assert crash.kind == "crash" and crash.exc_type == "ValueError"
        hang = exe.run("faulty", "hang_on_cswap", Circuit(3).append("cswap", [0, 1, 2]), 0, 1e-5)
        assert hang.kind == "timeout"
        seg = exe.run("faulty", "segfault_on_ch", Circuit(2).append("ch", [0, 1]), 0, 1e-5)
        assert seg.kind == "died"
        ok = exe.run("faulty", "segfault_on_ch", Circuit(2).append("cx", [0, 1]), 0, 1e-5)
        assert ok.kind == "ok"                      # worker restarted cleanly
    finally:
        exe.close()


def test_crash_findings_are_minimized_and_deduplicated(tmp_path):
    store = Store(str(tmp_path / "q.db"))
    cfg = FuzzConfig(backends=["faulty"], out_dir=str(tmp_path / "f"), timeout=3,
                     gen=GenConfig(min_qubits=3, max_qubits=4, max_gates=15))
    fz = Fuzzer(cfg, store, seed=1)
    fz.backends["faulty"].configs = lambda: ["raise_on_ccx"]   # keep the test fast
    fz.run(max_cases=40)
    crashes = [f for f in store.list() if f["kind"] == "crash"]
    assert len(crashes) == 1                    # differing qubit numbers in messages normalized away
    assert Circuit.from_json(crashes[0]["minimized"]).gate_counts() == {"ccx": 1}
    assert crashes[0]["hits"] > 1
