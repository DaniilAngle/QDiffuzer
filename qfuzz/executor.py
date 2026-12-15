"""Runs compile+check jobs in a child process so hangs and hard crashes
(segfaults in C++/Rust compiler cores) become findings instead of killing
the fuzzer."""
from __future__ import annotations

import multiprocessing as mp
import re
import traceback
from dataclasses import dataclass, field

from .circuit import Circuit


@dataclass
class Outcome:
    kind: str                      # ok | mismatch | crash | timeout | died
    detail: str = ""
    distance: float = 0.0
    hint: str = ""
    exc_type: str = ""
    frame: str = ""                # innermost frame inside the compiler library
    stats: dict = field(default_factory=dict)

    @property
    def failed(self):
        return self.kind != "ok"


def run_job(backend_name, config, circ_json, seed, tol) -> Outcome:
    """Executes in the worker process (also callable in-process for tests)."""
    from . import backends
    from .sim import check_equivalent

    circ = Circuit.from_json(circ_json)
    b = backends.get(backend_name)
    try:
        res = b.compile(circ, config, seed)
    except Exception as e:  # noqa: BLE001 - any compiler exception is a finding
        tb = traceback.extract_tb(e.__traceback__)
        lib = [f for f in tb if "/qfuzz/" not in f.filename.replace("\\", "/")]
        frame = f"{lib[-1].filename.split('site-packages/')[-1]}:{lib[-1].name}" if lib else ""
        text = "".join(traceback.format_exception(e))[-4000:]
        return Outcome("crash", f"{type(e).__name__}: {e}\n{text}",
                       exc_type=type(e).__name__, frame=frame)
    eq = check_equivalent(circ, res.circuit, res.initial_layout, res.final_layout, tol=tol)
    stats = {"in_ops": len(circ), "out_ops": len(res.circuit), **res.meta}
    if eq.equivalent:
        return Outcome("ok", distance=eq.distance, stats=stats)
    return Outcome("mismatch", f"phase-aligned distance {eq.distance:.3e} (tolerance {tol:g}, {eq.method} check)",
                   eq.distance, eq.hint, stats=stats)


def _serve(conn):
    while True:
        job = conn.recv()
        if job is None:
            return
        try:
            out = run_job(*job)
        except Exception as e:  # oracle/adapter failure: report, don't die
            out = Outcome("crash", f"[harness] {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}",
                          exc_type="HarnessError:" + type(e).__name__)
        conn.send(out)


class Executor:
    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout
        self.ctx = mp.get_context("spawn")
        self.proc = None
        self._start()

    def _start(self):
        self.conn, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_serve, args=(child,), daemon=True)
        self.proc.start()

    def _restart(self):
        try:
            self.proc.kill()
            self.proc.join(5)
        except Exception:
            pass
        self._start()

    def run(self, backend, config, circ: Circuit, seed: int, tol: float) -> Outcome:
        try:
            self.conn.send((backend, config, circ.to_json(), seed, tol))
            if self.conn.poll(self.timeout):
                return self.conn.recv()
            self._restart()
            return Outcome("timeout", f"no result after {self.timeout:.0f}s")
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
            code = self.proc.exitcode
            self._restart()
            return Outcome("died", f"worker process died (exit code {code})")

    def close(self):
        try:
            self.conn.send(None)
            self.proc.join(5)
        except Exception:
            self.proc.kill()


def normalize_message(msg: str) -> str:
    """Strip numbers/addresses so equal crashes share a signature."""
    first = msg.split("\n", 1)[0]
    first = re.sub(r"0x[0-9a-fA-F]+", "<addr>", first)
    first = re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "<n>", first)
    return first[:200]
