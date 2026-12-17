"""qfuzz command line."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time

from . import backends
from .fuzzer import FuzzConfig, Fuzzer, recheck, relabel
from .triage import LABELS
from .generator import GenConfig
from .store import Store


def _fuzz_cfg(a) -> FuzzConfig:
    return FuzzConfig(
        backends=a.backends.split(","),
        configs_per_circuit=a.configs_per_circuit,
        tol=a.tol,
        timeout=a.timeout,
        reduce_budget=a.reduce_budget,
        gen=GenConfig(min_qubits=a.min_qubits, max_qubits=a.max_qubits, max_gates=a.max_gates),
        out_dir=a.out,
    )


def _filer(a, dry_run=False):
    if not getattr(a, "auto_file", None):
        return None
    from .github import Filer
    return Filer(a.auto_file, labels=a.label, max_per_day=a.max_issues_per_day, dry_run=dry_run)


def _worker(idx, a, deadline):
    store = Store(a.db)
    fz = Fuzzer(_fuzz_cfg(a), store, seed=a.seed * 1000 + idx, worker=f"w{idx}", filer=_filer(a))
    fz.run(max_cases=a.cases, deadline=deadline)


def cmd_run(a):
    avail = backends.available(a.backends.split(","))
    missing = set(a.backends.split(",")) - set(avail)
    if missing:
        print(f"warning: not installed, skipping: {', '.join(sorted(missing))}", file=sys.stderr)
    if not avail:
        sys.exit("no backends available; pip install qiskit pytket cirq")
    a.backends = ",".join(avail)
    deadline = time.time() + a.hours * 3600 if a.hours else None
    Store(a.db)  # create schema once
    print(f"fuzzing {avail} with {a.workers} worker(s); findings -> {a.out}, db -> {a.db}")
    if a.workers == 1:
        _worker(0, a, deadline)
        return
    procs = [mp.get_context("spawn").Process(target=_worker, args=(i, a, deadline)) for i in range(a.workers)]
    for p in procs:
        p.start()
    try:
        while any(p.is_alive() for p in procs):
            time.sleep(60)
            c, k, f = Store(a.db).totals()
            print(f"[{time.strftime('%H:%M:%S')}] circuits={c} compiles={k} failing-compiles={f} "
                  f"findings={len(Store(a.db).list())}", flush=True)
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()


def cmd_list(a):
    for f in Store(a.db).list(a.status):
        if a.label and f.get("label") != a.label:
            continue
        print(f"{f['sig']}  {f['status']:<14} {f.get('label') or '-':<13} hits={f['hits']:<4} {f['title']}"
              + (f"  {f['issue_url']}" if f.get("issue_url") else ""))


def cmd_show(a):
    f = Store(a.db).get(a.sig)
    if not f:
        sys.exit("no unique finding with that signature prefix")
    from . import report
    print("# " + report.title(f) + "\n\n" + report.body(f))


def cmd_file(a):
    from .github import Filer
    store = Store(a.db)
    filer = Filer(a.repo, labels=a.label, max_per_day=a.max_issues_per_day, dry_run=a.dry_run)
    targets = store.list("new") if a.all_new else [store.get(s) for s in a.sig]
    for f in targets:
        if f is None:
            print("unknown signature", file=sys.stderr)
            continue
        url = filer.file(store, f)
        print(f"{f['sig']}: {url or '(not filed: dry run or daily cap reached)'}")


def cmd_recheck(a):
    a.backends = ",".join(backends.ALL)
    filer = None
    if a.comment_repo:
        from .github import Filer
        filer = Filer(a.comment_repo)
    print(recheck(Store(a.db), _fuzz_cfg(a), filer))


def cmd_relabel(a):
    from collections import Counter
    res = relabel(Store(a.db), _fuzz_cfg(a), everything=a.all)
    print(dict(Counter(res.values())) or "nothing to label")


def cmd_noisy(a):
    try:
        from .noisy import run_finding
    except ImportError as e:  # pragma: no cover
        sys.exit(f"{e}; install the extras: pip install -e \".[noisy]\"")
    store = Store(a.db)
    if a.sig:
        targets = [store.get(s) for s in a.sig]
    else:
        targets = [f for f in store.list(a.status) if f["kind"] == "mismatch"
                   and (not a.label or f.get("label") == a.label)]
    print(f"device={a.device} shots={a.shots}x{a.repeats} per circuit; bug vs control "
          f"(same pipeline on rounded angles, else the original); "
          f"visible = chi-square p < 1e-3, difference > noise floor + 5 sd, and the ideal (bug-only) "
          f"difference explains >= half of it; noise-dominated = significant but mostly gate-count noise")
    print(f"{'sig':13} {'backend':7} {'label':14} {'n':>2} {'ctrl':4} {'ideal':>7} {'noisy':>7} {'floor':>7} "
          f"{'dev.err':>7} {'p-value':>8} {'2q C/B':>7}  verdict")
    for f in targets:
        if f is None:
            print("unknown signature", file=sys.stderr)
            continue
        try:
            r = run_finding(f, a.device, a.shots, a.repeats, a.seed, a.save)
        except Exception as e:  # keep going on one bad case
            print(f"{f['sig']:13} error: {type(e).__name__}: {e}")
            continue
        ctrl = "same" if r.control.startswith("same") else "orig"
        print(f"{r.sig:13} {r.backend:7} {r.label or '-':14} {r.n_qubits:>2} {ctrl:4} {r.ideal_tvd:7.4f} "
              f"{r.noisy_tvd:7.4f} {r.noise_floor:7.4f} {r.noise_distortion:7.4f} {r.p_value:8.1e} "
              f"{r.two_qubit_gates[0]:>3}/{r.two_qubit_gates[1]:<3}  {r.verdict.upper() if r.visible else r.verdict}",
              flush=True)


def cmd_mark(a):
    s = Store(a.db)
    f = s.get(a.sig)
    if not f:
        sys.exit("unknown signature")
    s.update(f["sig"], status=a.status)


def cmd_backends(a):
    for name, cls in backends.ALL.items():
        if cls.available():
            b = cls()
            print(f"{name:8} available  {b.versions()}  configs: {', '.join(b.configs())}")
        else:
            print(f"{name:8} not installed")


def main(argv=None):
    p = argparse.ArgumentParser(prog="qfuzz", description="Differential fuzzer for quantum compilers")
    p.add_argument("--db", default="qfuzz.db")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fuzz (continuously by default)")
    r.add_argument("--backends", default=",".join(backends.DEFAULT))
    r.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    r.add_argument("--hours", type=float, default=0, help="stop after this long (0 = forever)")
    r.add_argument("--cases", type=int, default=None, help="circuits per worker (default unlimited)")
    r.add_argument("--seed", type=int, default=int(time.time()))
    r.add_argument("--min-qubits", type=int, default=1)
    r.add_argument("--max-qubits", type=int, default=5)
    r.add_argument("--max-gates", type=int, default=40)
    r.add_argument("--configs-per-circuit", type=int, default=0)
    r.add_argument("--tol", type=float, default=1e-5)
    r.add_argument("--timeout", type=float, default=60)
    r.add_argument("--reduce-budget", type=int, default=400)
    r.add_argument("--out", default="findings")
    r.add_argument("--auto-file", metavar="OWNER/REPO", help="file new findings as GitHub issues here")
    r.add_argument("--label", action="append", default=[])
    r.add_argument("--max-issues-per-day", type=int, default=3)
    r.set_defaults(fn=cmd_run)

    l = sub.add_parser("list", help="list findings")
    l.add_argument("--status")
    l.add_argument("--label", choices=LABELS)
    l.set_defaults(fn=cmd_list)

    s = sub.add_parser("show", help="print the issue draft for a finding")
    s.add_argument("sig")
    s.set_defaults(fn=cmd_show)

    f = sub.add_parser("file", help="file findings as GitHub issues (uses gh)")
    f.add_argument("sig", nargs="*")
    f.add_argument("--all-new", action="store_true")
    f.add_argument("--repo", required=True, metavar="OWNER/REPO")
    f.add_argument("--label", action="append", default=[])
    f.add_argument("--max-issues-per-day", type=int, default=10)
    f.add_argument("--dry-run", action="store_true")
    f.set_defaults(fn=cmd_file)

    c = sub.add_parser("recheck", help="replay open findings on installed versions; mark fixed ones")
    c.add_argument("--comment-repo", help="also comment on filed issues that are fixed")
    c.add_argument("--tol", type=float, default=1e-5)
    c.add_argument("--timeout", type=float, default=60)
    c.set_defaults(fn=cmd_recheck, configs_per_circuit=0, reduce_budget=0, min_qubits=1,
                   max_qubits=5, max_gates=40, out="findings")

    m = sub.add_parser("mark", help="set a finding's status")
    m.add_argument("sig")
    m.add_argument("status", choices=["new", "suspect", "approximation", "filed", "fixed",
                                      "false-positive", "wontfix"])
    m.set_defaults(fn=cmd_mark)

    rl = sub.add_parser("relabel", help="auto-label existing mismatch findings (approximation vs real bug)")
    rl.add_argument("--all", action="store_true", help="also redo findings that already have a label")
    rl.add_argument("--tol", type=float, default=1e-5)
    rl.add_argument("--timeout", type=float, default=60)
    rl.set_defaults(fn=cmd_relabel, configs_per_circuit=0, reduce_budget=0, min_qubits=1,
                    max_qubits=5, max_gates=40, out="findings", backends="qiskit")

    nz = sub.add_parser("noisy", help="would a mismatch be visible on real hardware? (noisy simulation)")
    nz.add_argument("sig", nargs="*", help="findings to test (default: all mismatches with --status)")
    nz.add_argument("--status", default="new")
    nz.add_argument("--label", choices=LABELS)
    nz.add_argument("--device", default="fake_fez", help="IBM fake backend whose noise model to use")
    nz.add_argument("--shots", type=int, default=20000)
    nz.add_argument("--repeats", type=int, default=4)
    nz.add_argument("--seed", type=int, default=0)
    nz.add_argument("--save", metavar="DIR", default="noisy",
                    help="write experiment circuits (.qpy) + results (.json) here for a later hardware run")
    nz.set_defaults(fn=cmd_noisy)

    b = sub.add_parser("backends", help="show installed compilers and configs")
    b.set_defaults(fn=cmd_backends)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
