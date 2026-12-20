#!/usr/bin/env bash
# Mechanical gate for the hard invariants in AGENTS.md (a lightweight analogue of a `cargo xtask policy`).
# Usage: scripts/policy.sh            # check
#        scripts/policy.sh --update   # regenerate scripts/policy-unwrap-baseline.txt (ratchet; may only shrink)
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=crates/kallima-core/src
BASELINE=scripts/policy-unwrap-baseline.txt
fail=0
err() { echo "policy: $*" >&2; fail=1; }

# 1. Layer 2 isolation: no concrete backend types outside `index/` (AGENTS.md 1.1).
leaks=$(grep -rnE '(tantivy|rusqlite|usearch)::' "$SRC" --include='*.rs' | grep -v "^$SRC/index/" || true)
[ -z "$leaks" ] || err "backend types leaked outside index/:"$'\n'"$leaks"

# 2. Layer 0 purity: types/error/clock/config must not import storage or index (AGENTS.md 1.1).
for f in types error clock config; do
  p="$SRC/$f.rs"
  [ -f "$p" ] || continue
  bad=$(grep -nE '^\s*use\s+(crate::(storage|index|cache|query|compact|engine)|tantivy|rusqlite|usearch|object_store)' "$p" || true)
  [ -z "$bad" ] || err "$p violates Layer 0 purity:"$'\n'"$bad"
done

# 3. No time-fragile tests: thread::sleep is forbidden outside comments (AGENTS.md 3.2).
sleeps=$(grep -rnE 'thread::sleep|std::thread::sleep' crates --include='*.rs' | grep -vE ':\s*(//|///|//!)' | grep -vE '//.*thread::sleep' || true)
[ -z "$sleeps" ] || err "thread::sleep found (inject a Clock or pass now_ms):"$'\n'"$sleeps"

# 4. Library code: no .unwrap()/.expect() on normal paths (AGENTS.md 4). Everything after the first
#    `#[cfg(test)]` in a file is test code. Existing debt is frozen in a baseline that may only shrink.
current=$(for f in $(find "$SRC" -name '*.rs' | sort); do
  awk -v f="$f" '/^#\[cfg\(test\)\]/{exit} /^\s*\/\//{next} /\.unwrap\(\)|\.expect\(/{n++} END{if(n) print f": "n}' "$f"
done)
if [ "${1:-}" = "--update" ]; then printf '%s\n' "$current" > "$BASELINE"; echo "policy: baseline updated"; exit 0; fi
touch "$BASELINE"
while IFS= read -r line; do
  [ -n "$line" ] || continue
  file=${line%%:*}; n=${line##*: }
  allowed=$(grep -F "$file:" "$BASELINE" | head -1 | sed 's/.*: //' || true)
  [ "${n}" -le "${allowed:-0}" ] || err "$file has $n unwrap/expect (baseline ${allowed:-0}); map to KallimaError instead"
done <<< "$current"

# 4b. The compiler-enforced counterpart of check 4 must not be silently removed from the library.
grep -q 'deny(clippy::unwrap_used, clippy::expect_used)' "$SRC/lib.rs" \
  || err "$SRC/lib.rs must keep #![deny(clippy::unwrap_used, clippy::expect_used)]"

# 5. Version agreement between Cargo workspace and Python package (release gate).
cv=$(grep -m1 '^version' Cargo.toml | sed 's/.*"\(.*\)"/\1/')
pv=$(grep -m1 '^version' pyproject.toml | sed 's/.*"\(.*\)"/\1/')
[ "$cv" = "$pv" ] || err "version mismatch: Cargo.toml=$cv pyproject.toml=$pv"

[ "$fail" -eq 0 ] && echo "policy: OK" || exit 1
