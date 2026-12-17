# qfuzz: differential fuzzer for quantum compilers

qfuzz generates random quantum circuits and compiles each one with **Qiskit**, **tket** and **Cirq** under many
optimization levels and pass pipelines. It then checks with **its own simulator** that every output is still
equivalent to its input. When a check fails, it shrinks the circuit to a minimal reproducer, deduplicates it
against known findings, writes an issue draft, and can optionally file the draft on GitHub. It is built to run
unattended for weeks.

```
generate ──► compile (every backend × config, in a sandboxed worker) ──► check equivalence
                                                                             │ failure
     issue draft ◄── dedup (sqlite) ◄── characterize ◄── minimize (ddmin) ◄──┘
          │                            (which configs fail, what other compilers do,
          └─► optional: gh issue create  reproduces in a fresh process?)
```

## Quick start

```bash
pip install -e ".[compilers,dev]"
python -m pytest -q                      # run tests/test_adapters.py first on new compiler versions
qfuzz backends                           # what is installed, and the configs per compiler
qfuzz run --hours 1 --workers 4          # findings/ + qfuzz.db
qfuzz list
qfuzz show <sig>                         # the issue draft
qfuzz file <sig> --repo you/qfuzz-triage --dry-run
```

To see the whole pipeline without any compiler installed, run it against the planted-bug backend:
`qfuzz run --backends refopt,mutant --cases 300 --workers 1`.

## What is tested

| compiler | configs |
|---|---|
| Qiskit `transpile` | 4 targets × `optimization_level` 0–3. The targets are: no basis; `rz,sx,x,cx`; `u,cx`; and `rz,sx,x,cx` on a line coupling map, which exercises layout and routing. |
| tket | `RemoveRedundancies`, `CliffordSimp`, `CommuteThroughMultis`, `KAKDecomposition`, `SynthesiseTket`, `PeepholeOptimise2Q`, and `FullPeepholeOptimise` with and without swaps. Each is followed by a rebase to CX/Rz/Rx. |
| Cirq | merge to PhasedXZ, CZ gateset, √iSWAP gateset, CZ + `eject_z`/`eject_phased_paulis`, `expand_composite` + moment merging |

Findings come in four kinds: **mismatch** (miscompilation), **crash** (exception), **timeout** (hang) and
**died** (segfault or abort in the native core). Compilation runs in a child process, so hangs and hard
crashes become findings instead of killing the fuzzer.

## Design decisions worth knowing

- **Independent oracle.** Equivalence is judged by a small NumPy simulator (`qfuzz/sim.py`), never by the
  library under test. The unitary is compared for up to 10 qubits; above that, the check uses random probe
  states with a single common phase.
- **Distance, not fidelity.** The metric is min over φ of ‖U − e^{iφ}V‖_F/√d. Infidelity grows with the square
  of the error, so a compiler that silently drops a 10⁻³ rad rotation has an infidelity of only ~10⁻⁷. The
  distance metric reports ~5·10⁻⁴ for the same error. The default tolerance is 1e-5.
- **Layouts and permutations count.** Qiskit's initial and final layouts and tket's implicit wire permutation
  are applied before comparing. They are not removed by inserting swaps, so a compiler that misreports its
  permutation also gets caught. On a mismatch, the oracle also checks whether the output matches up to a qubit
  permutation, the conjugate, or the inverse, and puts the result in the issue as a triage hint.
- **Optimizer-biased generation.** About 40% of each circuit is built from patterns that trigger rewrite rules.
  These include inverse pairs separated by commuting gates, rotation runs, angles summing to 2πk, CX ladders
  and palindromes, and rotations next to a CX. Angles are a mix of Clifford+T multiples, tiny values,
  near-special values and very large values.
- **Minimization.** Delta debugging over gates, then dropping unused qubits, then rounding angles to nice
  values. "Same failure" means the same kind of failure on the same config. For crashes, it also requires the
  same exception type and the same innermost library frame.
- **Deduplication.** A crash's signature is the exception type + the innermost library frame + the message
  with numbers removed. A mismatch's signature is the set of configs that fail on the minimized case + the gate
  families in it (`t`, `s`, `p` and `rz` all count as "Z-diagonal"). Repeat hits only increase a counter.
- **False-positive guards.** Each finding is re-run in a brand-new process. If it doesn't reproduce, it is
  marked `suspect`. It is also marked `suspect` if *every* compiler and config "fails" on it, because that
  almost always means a gate-definition bug in qfuzz itself. Suspect findings are never filed automatically.
- **Auto-labelling of mismatches** (`qfuzz/triage.py`). Optimizers deliberately drop rotations that are
  almost the identity, which shows up as small mismatches. Each mismatch gets a label:
  - `approximation`: the error is at most 2× the largest near-special angle offset (an angle within 1e-3
    of a multiple of π/4), and rounding those angles makes the case pass. Enlarging the offsets (×100, at
    most 0.05 rad) must also make it pass: the compiler handles real rotations and only drops tiny ones.
    These get status `approximation`, are collected in one bucket per compiler, and are never filed.
  - `tolerance-bug`: rounding the near-special angles fixes it, but the error is far larger than the offsets
    (e.g. π − 1e-10 treated as π in one place and not another). A real bug.
  - `miscompile`: anything else.

  `qfuzz list --label tolerance-bug` filters by label. `qfuzz relabel` labels findings from older databases.
- **Repros don't need qfuzz.** Each issue includes a script that uses only the compiler's own library and its
  own equivalence check, such as `Operator.from_circuit(out).equiv(...)` for Qiskit.

## Would it show on real hardware? (noisy simulation)

`pip install -e ".[noisy]"`, then `qfuzz noisy` (all `new` mismatches) or `qfuzz noisy <sig> ...`.

For each finding it runs two circuits: the miscompiled output and a *control*, which is the same compiler
and pipeline applied to the circuit with its near-special angles rounded (a correct compilation of almost
exactly the same circuit, so the gates and the noise are similar). If no such control exists, the
uncompiled original is used. Both are wrapped in
single-qubit input and measurement rotations, chosen in simulation to make their outcome distributions as
different as possible. Many miscompilations are pure phase errors, invisible from |0…0⟩ measured in Z. Both
are compiled for an IBM device's native gates at `optimization_level=0`, so nothing re-optimizes the bug away,
and run on that device's recorded noise model (`--device fake_fez` by default). The output lists the ideal and
noisy total variation distance, the run-to-run noise floor, how far the noise alone moves the distribution, a
chi-square p-value, and a verdict. It reports `visible` only if the difference is significant and the bug
itself (the noiseless difference) explains at least half of it. It reports `noise-dominated` when the two
circuits mainly differ because their native gate counts, and so their noise, differ. The experiment
circuits are saved to `noisy/` (`.qpy`) for a real-hardware run.

## Running continuously

There are two options, and both re-check open findings against newly upgraded compiler versions each day.
Findings that stop reproducing are marked `fixed`, and the filed issue gets a comment if filing is set up.

- **Server or VM:** `docker build -t qfuzz . && docker run -d -v qfuzz-data:/data -e QFUZZ_REPO=you/qfuzz-triage -e GH_TOKEN=... qfuzz`.
  The container runs the adapter tests first, then `scripts/continuous.sh`, which loops forever: upgrade,
  recheck, then fuzz for 23.5 hours.
- **GitHub Actions:** `.github/workflows/fuzz.yml` keeps the dedup database in the Actions cache. The
  schedule is currently **off**: start a run by hand from the Actions tab (Run workflow, choose the hours).
  To run every 6 hours again, add `schedule: [{cron: "17 */6 * * *"}]` under `on:`. For issue filing,
  set the `QFUZZ_TOKEN` secret and the `QFUZZ_REPO` variable.

### Issue-filing policy (recommended)

Point `--auto-file` at a **triage repository you own**, not at the upstream projects. A human then confirms
each finding and opens the upstream issue. Some mismatches will be adapter-convention bugs in qfuzz rather
than compiler bugs, and maintainers of Qiskit, tket and Cirq generally don't want bot-filed issues. Automatic
filing is capped at 3 per day by default. It checks for existing issues by the `qfuzz-signature` embedded in
each issue body, and never files the same finding twice.

## Extending

To add a compiler, subclass `qfuzz.backends.base.Backend`. You need to implement `available`, `configs`,
`versions`, `compile` and `repro_script`, and convert the output back into a `Circuit` on physical qubits plus
its layouts. Then register the class in `qfuzz/backends/__init__.py` and add it to `tests/test_adapters.py`.
Good next candidates are BQSKit, PyZX, staq and Quartz.

Natural next steps:
- measurements and classical control, compared as output distributions
- OpenQASM 3 frontends
- routing configs for tket and Cirq
- metamorphic relations in the style of MorphQ, beyond plain equivalence
- coverage-guided generation using Python coverage of the compiler passes

Related work: *QDiff: Differential Testing of Quantum Software Stacks* (ASE 2021) and *MorphQ: Metamorphic
Testing of the Qiskit Quantum Computing Platform* (ICSE 2023).

## Layout

```
qfuzz/gates.py       gate semantics (single source of truth; first-listed qubit = MSB)
qfuzz/circuit.py     IR, JSON + QASM 2 export
qfuzz/sim.py         simulator + equivalence oracle + triage hints
qfuzz/generator.py   random/pattern circuit generation
qfuzz/backends/      qiskit, tket, cirq adapters; refopt (reference), mutant + faulty (self-tests)
qfuzz/executor.py    sandboxed worker with timeout / crash capture
qfuzz/reducer.py     delta debugging + angle simplification
qfuzz/triage.py      auto-labels mismatches: approximation / tolerance-bug / miscompile
qfuzz/fuzzer.py      loop, characterization, dedup, recheck
qfuzz/report.py      issue drafts;  qfuzz/github.py  gh-based filing
```
