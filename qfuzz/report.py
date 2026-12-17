"""Issue drafts: a self-contained markdown body plus a standalone repro."""
from __future__ import annotations

import json
import os

from . import backends
from .circuit import Circuit

KIND_TEXT = {
    "mismatch": "produces a circuit that is not equivalent to its input",
    "crash": "raises an exception",
    "timeout": "does not terminate within the time limit",
    "died": "kills the Python process (hard crash)",
}


def title(f: dict) -> str:
    c = Circuit.from_json(f["minimized"])
    gates = ", ".join(sorted(c.gate_counts()))
    failing = sorted(k for k, v in (f.get("configs") or {}).items() if v != "ok") or [f["trigger_config"]]
    cfg = failing[0] if len(failing) == 1 else f"{failing[0]} (+{len(failing) - 1} more)"
    what = {"mismatch": "miscompiles", "crash": "crashes on", "timeout": "hangs on", "died": "hard-crashes on"}[f["kind"]]
    return f"{f['backend']} [{cfg}] {what} {c.num_qubits}-qubit circuit with {gates}"


def body(f: dict) -> str:
    b = backends.get(f["backend"])
    c = Circuit.from_json(f["minimized"])
    repro = b.repro_script(c, f["trigger_config"], f["compile_seed"])
    versions = "\n".join(f"- {k} {v}" for k, v in (f.get("versions") or {}).items())
    cfg_rows = "\n".join(f"| `{k}` | {v} |" for k, v in sorted((f.get("configs") or {}).items()))
    cross_rows = "\n".join(f"| `{k}` | {v} |" for k, v in sorted((f.get("cross") or {}).items()))
    detail = (f.get("detail") or "").strip()
    if f["kind"] == "crash":
        detail_block = f"```\n{detail[-3000:]}\n```"
    else:
        detail_block = detail
    hint = f"\n\nTriage hint: {f['hint']}" if f.get("hint") else ""
    if f.get("label"):
        hint += f"\n\nAuto-label: **{f['label']}**" + (f" ({f['label_note']})" if f.get("label_note") else "")
    return f"""### Summary

`{f['backend']}` with configuration `{f['trigger_config']}` {KIND_TEXT[f['kind']]}.
The case below was found by differential fuzzing and automatically minimized
to {len(c)} gate(s) on {c.num_qubits} qubit(s).

### Minimal input (OpenQASM 2)

```qasm
{c.to_qasm().strip()}
```

### Reproduction (uses only the compiler's own library)

```python
{repro.strip()}
```

### Observed

{detail_block}{hint}

### Configurations tried on the minimized input

| config | outcome |
|---|---|
{cfg_rows}

### Other compilers on the same input

| compiler/config | outcome |
|---|---|
{cross_rows or '| (none run) | |'}

### Versions

{versions}

<sub>Equivalence was checked by an independent state-vector/unitary simulator, up to global phase and
accounting for the reported layout and output permutation. qfuzz-signature: {f['sig']}</sub>
"""


def write(f: dict, out_dir: str) -> str:
    d = os.path.join(out_dir, f"{f['backend']}-{f['kind']}-{f['sig']}")
    os.makedirs(d, exist_ok=True)
    c = Circuit.from_json(f["minimized"])
    b = backends.get(f["backend"])
    files = {
        "ISSUE.md": f"# {title(f)}\n\n{body(f)}",
        "repro.py": b.repro_script(c, f["trigger_config"], f["compile_seed"]),
        "minimized.qasm": c.to_qasm(),
        "original.qasm": Circuit.from_json(f["original"]).to_qasm(),
        "finding.json": json.dumps({k: v for k, v in f.items()}, indent=2, default=str),
    }
    for name, text in files.items():
        with open(os.path.join(d, name), "w") as fh:
            fh.write(text)
    return d
