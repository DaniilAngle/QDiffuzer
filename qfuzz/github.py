"""Opt-in issue filing through the GitHub CLI (`gh`), with duplicate checks
and a daily cap. Point it at a triage repository you own; forward confirmed
bugs upstream by hand (see README)."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time

from . import report


class FilingError(RuntimeError):
    pass


class Filer:
    def __init__(self, repo: str, labels: list[str] | None = None, max_per_day: int = 3,
                 dry_run: bool = False):
        if "/" not in repo:
            raise ValueError("repo must be OWNER/NAME")
        self.repo = repo
        self.labels = labels or []
        self.max_per_day = max_per_day
        self.dry_run = dry_run

    def _gh(self, *args) -> str:
        # shutil.which honours PATHEXT, so gh.exe / gh.cmd shims resolve on Windows too.
        gh = shutil.which("gh")
        if gh is None:
            raise FilingError("GitHub CLI `gh` not found on PATH")
        r = subprocess.run([gh, *args], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise FilingError(r.stderr.strip() or r.stdout.strip())
        return r.stdout.strip()

    def existing_issue(self, sig: str) -> str | None:
        out = self._gh("issue", "list", "--repo", self.repo, "--state", "all",
                       "--search", f'"qfuzz-signature: {sig}" in:body', "--json", "url", "--jq", ".[0].url")
        return out or None

    def file(self, store, f: dict) -> str | None:
        """File one finding; returns the issue URL (None in dry-run or if capped)."""
        if f["status"] not in ("new",):
            raise FilingError(f"finding {f['sig']} has status {f['status']}; refusing to file")
        if store.filed_since(time.time() - 86400) >= self.max_per_day:
            return None
        t, b = report.title(f), report.body(f)
        if self.dry_run:
            print(f"[dry-run] would file to {self.repo}: {t}")
            return None
        dup = self.existing_issue(f["sig"])
        if dup:
            store.update(f["sig"], status="filed", issue_url=dup)
            return dup
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as fh:
            fh.write(b)
            path = fh.name
        try:
            args = ["issue", "create", "--repo", self.repo, "--title", t, "--body-file", path]
            for lab in self.labels:
                args += ["--label", lab]
            url = self._gh(*args).splitlines()[-1]
        finally:
            os.unlink(path)
        store.update(f["sig"], status="filed", issue_url=url, filed_at=time.time())
        return url

    def comment(self, url: str, text: str):
        if self.dry_run:
            print(f"[dry-run] would comment on {url}: {text[:80]}")
            return
        self._gh("issue", "comment", url, "--body", text)
