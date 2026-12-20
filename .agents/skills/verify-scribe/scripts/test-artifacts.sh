#!/usr/bin/env bash
# Exercise the verifier itself without building the workspace or starting services.
set -euo pipefail
verify="$(dirname "$0")/verify.sh"
unset SCRIBE_VERIFY_ARTIFACTS SCRIBE_VERIFY_RUN
umask 022
scratch="$(mktemp -d)"
trap 'rm -f "$scratch/first" "$scratch/second"; rmdir "$scratch"' EXIT

# Stub kill inside each test shell. A regression must never signal a real PID.
cleanup() {
  bash -c 'kill() { echo "unexpected kill" >&2; exit 1; }; source "$0" cleanup' "$verify"
}
directory() {
  sed -n 's/^cleanup done; evidence kept in //p' "$1"
}

cleanup > "$scratch/first" &
first=$!
cleanup > "$scratch/second" &
second=$!
wait "$first"
wait "$second"
a="$(directory "$scratch/first")"
b="$(directory "$scratch/second")"
[ -d "$a" ]
[ -d "$b" ]
[ "$a" != "$b" ]
[[ "$(ls -ld "$a")" == drwx------* ]]
[[ "$(ls -ld "$b")" == drwx------* ]]

# Reuse one run by ID, then make sure an explicit directory takes precedence.
export SCRIBE_VERIFY_RUN="${a##*/}"
cleanup > "$scratch/first"
[ "$(directory "$scratch/first")" = "$a" ]
export SCRIBE_VERIFY_ARTIFACTS="$b/explicit directory"
cleanup > "$scratch/second"
[ "$(directory "$scratch/second")" = "$SCRIBE_VERIFY_ARTIFACTS" ]
[[ "$(ls -ld "$SCRIBE_VERIFY_ARTIFACTS")" == drwx------* ]]
printf 'unrelated\n' > "$SCRIBE_VERIFY_ARTIFACTS/unrelated.pid"
cleanup > "$scratch/second"
[ "$(directory "$scratch/second")" = "$SCRIBE_VERIFY_ARTIFACTS" ]
[ "$(cat "$SCRIBE_VERIFY_ARTIFACTS/unrelated.pid")" = unrelated ]
rm "$SCRIBE_VERIFY_ARTIFACTS/unrelated.pid"
rmdir "$SCRIBE_VERIFY_ARTIFACTS" "$a" "$b"
echo 'PASS private concurrent runs, explicit overrides and inert cleanup'
