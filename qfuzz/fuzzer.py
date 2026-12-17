"""The fuzzing loop: generate -> compile everywhere -> check -> on failure
reduce, characterize, deduplicate, report (and optionally file)."""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass, field

from . import backends, report, triage
from .circuit import Circuit
from .executor import Executor, Outcome, normalize_message
from .generator import GenConfig, Generator
from .reducer import reduce
from .store import Store


@dataclass
class FuzzConfig:
    backends: list[str] = field(default_factory=lambda: list(backends.DEFAULT))
    configs_per_circuit: int = 0      # 0 = every config of every backend
    tol: float = 1e-5
    timeout: float = 60.0
    reduce_budget: int = 400
    gen: GenConfig = field(default_factory=GenConfig)
    out_dir: str = "findings"


# Gates that optimizers treat alike collapse into one family, so one root
# cause found via `t` and via `rz` gets one signature.
FAMILY = {
    **dict.fromkeys(["rz", "p", "u1", "z", "s", "sdg", "t", "tdg"], "zdiag"),
    **dict.fromkeys(["rx", "x", "sx", "sxdg"], "xrot"),
    **dict.fromkeys(["ry", "y"], "yrot"),
    **dict.fromkeys(["u", "u2", "u3", "h"], "u1q"),
    **dict.fromkeys(["cx", "cy", "cz", "ch"], "ctrl"),
    **dict.fromkeys(["cp", "cu1", "crz", "rzz"], "zz"),
    **dict.fromkeys(["crx", "cry", "rxx", "ryy"], "xx"),
    **dict.fromkeys(["ccx", "ccz", "cswap"], "3q"),
}


def signature(backend: str, out: Outcome, minimized: Circuit, failing_configs=(), label: str = "") -> str:
    fams = ",".join(sorted({FAMILY.get(g, g) for g in minimized.gate_counts()}))
    if label == triage.APPROXIMATION:
        # One bucket per compiler: these are all the same tolerance behaviour.
        key = f"{backend}|mismatch|{triage.APPROXIMATION}"
    elif out.kind == "crash":
        key = f"{backend}|crash|{out.exc_type}|{out.frame}|{normalize_message(out.detail)}"
    elif out.kind == "mismatch":
        key = f"{backend}|mismatch|{','.join(sorted(failing_configs))}|{fams}"
    else:
        key = f"{backend}|{out.kind}|{fams}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def same_failure(a: Outcome, b: Outcome) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind == "crash":
        return a.exc_type == b.exc_type and a.frame == b.frame
    return True


class Fuzzer:
    def __init__(self, cfg: FuzzConfig, store: Store, seed: int, worker: str = "w0",
                 filer=None, log=print):
        self.cfg = cfg
        self.store = store
        self.seed = seed
        self.worker = worker
        self.filer = filer
        self.log = log
        self.backends = {n: backends.get(n) for n in cfg.backends if backends.ALL[n].available()}
        if not self.backends:
            raise RuntimeError(f"none of {cfg.backends} is installed")
        self.versions = {}
        for b in self.backends.values():
            self.versions.update(b.versions())
        self.exe = Executor(cfg.timeout)
        self.rng = random.Random(seed)
        self.n_circuits = self.n_compiles = self.n_failures = 0

    # ------------------------------------------------------------------
    def case_seed(self, i: int) -> int:
        return int(hashlib.sha1(f"{self.seed}:{i}".encode()).hexdigest()[:12], 16)

    def jobs_for(self, circ: Circuit):
        jobs = []
        used = set(circ.gate_counts())
        for name, b in self.backends.items():
            sup = b.supported_gates()
            if sup is not None and not used <= sup:
                continue
            jobs += [(name, c) for c in b.configs()]
        if self.cfg.configs_per_circuit and len(jobs) > self.cfg.configs_per_circuit:
            jobs = self.rng.sample(jobs, self.cfg.configs_per_circuit)
        return jobs

    def step(self, i: int) -> list[str]:
        seed = self.case_seed(i)
        circ = Generator(seed, self.cfg.gen).circuit()
        self.n_circuits += 1
        new = []
        reported = set()
        for name, config in self.jobs_for(circ):
            out = self.exe.run(name, config, circ, seed % 2**31, self.cfg.tol)
            self.n_compiles += 1
            if out.failed:
                self.n_failures += 1
                if (name, out.kind) in reported:   # one reduction per backend/kind per circuit
                    continue
                reported.add((name, out.kind))
                sig = self.handle_failure(name, config, circ, seed, out)
                if sig:
                    new.append(sig)
        return new

    def run(self, max_cases: int | None = None, deadline: float | None = None, start: int = 0):
        i = start
        last = time.time()
        try:
            while (max_cases is None or i < start + max_cases) and (deadline is None or time.time() < deadline):
                self.step(i)
                i += 1
                if time.time() - last > 30:
                    self.store.put_stats(self.worker, self.n_circuits, self.n_compiles, self.n_failures)
                    last = time.time()
        finally:
            self.store.put_stats(self.worker, self.n_circuits, self.n_compiles, self.n_failures)
            self.exe.close()

    # ------------------------------------------------------------------
    def handle_failure(self, backend, config, circ, seed, out: Outcome) -> str | None:
        cseed = seed % 2**31
        tol = self.cfg.tol

        def still_fails(c: Circuit) -> bool:
            return same_failure(self.exe.run(backend, config, c, cseed, tol), out)

        budget = self.cfg.reduce_budget if out.kind in ("mismatch", "crash") else 25
        minimized = reduce(circ, still_fails, budget)
        final = self.exe.run(backend, config, minimized, cseed, tol)
        if not same_failure(final, out):      # flaky: keep the unreduced case
            minimized, final = circ, out
        b = self.backends[backend]
        per_config = {c: self.exe.run(backend, c, minimized, cseed, tol).kind for c in b.configs()}
        failing = [c for c, k in per_config.items() if k == final.kind]
        lab = None
        if final.kind == "mismatch":
            lab = triage.classify(final.distance, minimized,
                                  lambda c: self.exe.run(backend, config, c, cseed, tol).kind == "ok")
        sig = signature(backend, final, minimized, failing, lab.label if lab else "")
        if self.store.seen(sig):
            self.store.hit(sig)
            return None

        cross = {}
        for other, ob in self.backends.items():
            if other == backend:
                continue
            sup = ob.supported_gates()
            if sup is not None and not set(minimized.gate_counts()) <= sup:
                continue
            for c in ob.configs():
                cross[f"{other}/{c}"] = self.exe.run(other, c, minimized, cseed, tol).kind

        # Reproduce in a brand-new process before believing it.
        fresh = Executor(self.cfg.timeout)
        try:
            again = fresh.run(backend, config, minimized, cseed, tol)
        finally:
            fresh.close()
        status = "new"
        if not same_failure(again, final):
            status = "suspect"   # not reproducible in a fresh process
        elif final.kind == "mismatch":
            everything = list(per_config.values()) + list(cross.values())
            if everything and all(k == "mismatch" for k in everything):
                status = "suspect"   # every compiler 'fails': likely a fuzzer-side gate definition bug
        if status == "new" and lab and lab.label == triage.APPROXIMATION:
            status = "approximation"   # tolerance behaviour: kept for the record, never filed

        f = dict(sig=sig, backend=backend, kind=final.kind, status=status,
                 label=lab.label if lab else None,
                 amplification=lab.amplification if lab else None,
                 label_note=lab.note if lab else None,
                 detail=final.detail, hint=final.hint, configs=per_config, cross=cross,
                 versions=self.versions, seed=seed, compile_seed=cseed, trigger_config=config,
                 original=circ.to_json(), minimized=minimized.to_json())
        f["title"] = report.title(f)
        f["report_dir"] = report.write(f, self.cfg.out_dir)
        self.store.add(**f)
        tag = f" [{lab.label}]" if lab else ""
        self.log(f"[{self.worker}] NEW {status}{tag} {sig}: {f['title']}  -> {f['report_dir']}")

        if self.filer and status == "new":
            try:
                url = self.filer.file(self.store, self.store.get(sig))
                if url:
                    self.log(f"[{self.worker}] filed {url}")
            except Exception as e:  # filing problems must not stop fuzzing
                self.log(f"[{self.worker}] filing failed for {sig}: {e}")
        return sig


def relabel(store: Store, cfg: FuzzConfig, everything: bool = False, log=print) -> dict:
    """Auto-label existing mismatch findings (e.g. from before labelling existed).
    By default only unlabelled ones; `everything` redoes all. Signatures are kept;
    a "new" finding labelled approximation moves to status "approximation"."""
    exe = Executor(cfg.timeout)
    res = {}
    try:
        for f in store.list():
            if f["kind"] != "mismatch" or (f.get("label") and not everything):
                continue
            if not backends.ALL[f["backend"]].available():
                continue
            c = Circuit.from_json(f["minimized"])
            out = exe.run(f["backend"], f["trigger_config"], c, f["compile_seed"], cfg.tol)
            if out.kind != "mismatch":
                log(f"{f['sig']} no longer mismatches ({out.kind}); left unlabelled, run recheck")
                continue
            lab = triage.classify(out.distance, c, lambda x: exe.run(
                f["backend"], f["trigger_config"], x, f["compile_seed"], cfg.tol).kind == "ok")
            upd = dict(label=lab.label, amplification=lab.amplification, label_note=lab.note)
            if lab.label == triage.APPROXIMATION and f["status"] == "new":
                upd["status"] = "approximation"
            elif lab.label != triage.APPROXIMATION and f["status"] == "approximation":
                upd["status"] = "new"
            store.update(f["sig"], **upd)
            res[f["sig"]] = lab.label
            amp = f"{lab.amplification:.3g}" if lab.amplification is not None else "-"
            log(f"{f['sig']}  {f['backend']:6} {lab.label:13} amplification={amp}")
    finally:
        exe.close()
    return res


def recheck(store: Store, cfg: FuzzConfig, filer=None, log=print) -> dict:
    """Re-run open findings against the currently installed compilers."""
    exe = Executor(cfg.timeout)
    res = {}
    try:
        for f in store.list():
            if f["status"] not in ("new", "filed", "suspect"):
                continue
            b = backends.ALL[f["backend"]]
            if not b.available():
                continue
            c = Circuit.from_json(f["minimized"])
            out = exe.run(f["backend"], f["trigger_config"], c, f["compile_seed"], cfg.tol)
            versions = b().versions()
            if out.kind == "ok":
                store.update(f["sig"], status="fixed", fixed_in=str(versions))
                res[f["sig"]] = "fixed"
                log(f"{f['sig']} no longer reproduces with {versions}")
                if filer and f.get("issue_url"):
                    filer.comment(f["issue_url"], f"qfuzz: no longer reproduces with {versions}.")
            else:
                res[f["sig"]] = out.kind
    finally:
        exe.close()
    return res
