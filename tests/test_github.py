"""Issue filing flow against a fake `gh` executable (never touches GitHub)."""
import os
import stat
import sys

import pytest

from qfuzz.fuzzer import FuzzConfig, Fuzzer
from qfuzz.github import Filer, FilingError
from qfuzz.store import Store

# A fake `gh` written in Python so it runs on POSIX and Windows alike.
FAKE_GH = """import os, random, sys
args = sys.argv[1:]
with open({log!r}, "a") as fh:
    fh.write(" ".join(args) + "\\n")
sig = os.environ.get("EXISTING_SIG", "")
if args[:2] == ["issue", "list"]:
    if sig and sig in " ".join(args):
        print("https://github.com/me/triage/issues/1")
elif args[:2] == ["issue", "create"]:
    print(f"https://github.com/me/triage/issues/{{random.randint(2, 10**6)}}")
"""


@pytest.fixture
def fake_gh(tmp_path, monkeypatch):
    log = tmp_path / "gh.log"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    script = bindir / "gh.py"
    script.write_text(FAKE_GH.format(log=str(log)))
    if os.name == "nt":
        (bindir / "gh.cmd").write_text(f'@"{sys.executable}" "%~dp0gh.py" %*\n')
    else:
        gh = bindir / "gh"
        gh.write_text(f"#!{sys.executable}\n" + script.read_text())
        gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("EXISTING_SIG", "")
    return log


def _findings(tmp_path):
    store = Store(str(tmp_path / "q.db"))
    cfg = FuzzConfig(backends=["refopt", "mutant"], out_dir=str(tmp_path / "f"))
    Fuzzer(cfg, store, seed=7).run(max_cases=80)
    assert len(store.list("new")) >= 3
    return store


def test_filing_with_cap_and_status(tmp_path, fake_gh):
    store = _findings(tmp_path)
    filer = Filer("me/triage", labels=["qfuzz"], max_per_day=2)
    urls = [filer.file(store, f) for f in store.list("new")]
    assert sum(u is not None for u in urls) == 2          # daily cap respected
    filed = store.list("filed")
    assert len(filed) == 2 and all(f["issue_url"].startswith("https://github.com/me/triage/") for f in filed)
    log = fake_gh.read_text()
    assert "--label qfuzz" in log and "--body-file" in log
    with pytest.raises(FilingError):
        filer.file(store, filed[0])                       # never files twice


def test_existing_issue_is_linked_not_duplicated(tmp_path, fake_gh, monkeypatch):
    store = _findings(tmp_path)
    f = store.list("new")[0]
    monkeypatch.setenv("EXISTING_SIG", f["sig"])
    url = Filer("me/triage").file(store, f)
    assert url == "https://github.com/me/triage/issues/1"
    assert "issue create" not in fake_gh.read_text()


def test_dry_run_files_nothing(tmp_path, fake_gh):
    store = _findings(tmp_path)
    assert Filer("me/triage", dry_run=True).file(store, store.list("new")[0]) is None
    assert not fake_gh.exists() or "issue create" not in fake_gh.read_text()
    assert not store.list("filed")
