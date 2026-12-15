#!/usr/bin/env bash
# Run qfuzz forever: once a day upgrade the compilers, re-check open findings
# against the new versions (marking fixed ones), then fuzz for ~a day.
#
# Environment:
#   QFUZZ_DATA        state directory (db + findings)            default ./qfuzz-data
#   QFUZZ_REPO        OWNER/REPO to file issues in (optional)   e.g. you/qfuzz-triage
#   QFUZZ_WORKERS     worker processes                            default: cores - 1
#   QFUZZ_MAX_ISSUES  issues filed per 24h                        default 3
set -uo pipefail

DATA=${QFUZZ_DATA:-./qfuzz-data}
mkdir -p "$DATA"
WORKERS=${QFUZZ_WORKERS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}

while true; do
  echo "== $(date -Is) upgrading compilers"
  pip install --quiet --upgrade qiskit pytket cirq-core || echo "upgrade failed; continuing with installed versions"
  qfuzz backends

  echo "== $(date -Is) re-checking open findings"
  if [[ -n "${QFUZZ_REPO:-}" ]]; then
    qfuzz --db "$DATA/qfuzz.db" recheck --comment-repo "$QFUZZ_REPO"
  else
    qfuzz --db "$DATA/qfuzz.db" recheck
  fi

  echo "== $(date -Is) fuzzing"
  FILE_ARGS=()
  if [[ -n "${QFUZZ_REPO:-}" ]]; then
    FILE_ARGS=(--auto-file "$QFUZZ_REPO" --label qfuzz --max-issues-per-day "${QFUZZ_MAX_ISSUES:-3}")
  fi
  qfuzz --db "$DATA/qfuzz.db" run --workers "$WORKERS" --hours 23.5 \
        --out "$DATA/findings" "${FILE_ARGS[@]}"
done
