#!/usr/bin/env bash
# Run doctor in a scratch checkout against stand-ins for rustc, cargo and curl.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
scratch="$(mktemp -d "$1/doctor.XXXXXXXX")"
repo="$scratch/repo"
scripts="$repo/.agents/skills/verify-scribe/scripts"
mkdir -p "$scripts" "$scratch/bin"
cp "$here/verify.sh" "$here/models.sh" "$scripts/"
git init -q "$repo"
echo 'rust-version = "1.99"' > "$repo/Cargo.toml"
cat > "$scratch/bin/rustc" <<'STUB'
#!/bin/sh
printf 'rustc %s (0123456789 2026-01-01)\nhost: stub-host\n' "$compiler"
STUB
cat > "$scratch/bin/cargo" <<'STUB'
#!/bin/sh
[ "$1" = metadata ] || exit 1
echo '{"packages":[],"target_directory":"/from cargo/target","version":1}'
STUB
cat > "$scratch/bin/curl" <<'STUB'
#!/bin/sh
[ "$curl_version" != none ] || exit 127
echo "curl ${curl_version:-8.4.0} (stub-host) libcurl/9.9.9"
STUB
chmod +x "$scratch/bin/rustc" "$scratch/bin/cargo" "$scratch/bin/curl"

# check <case> <toolchain line> <compiler> <exit> <expected line>...
check() {
  local name="$1" rc=0 line
  echo "$2" > "$repo/rust-toolchain.toml"
  compiler="$3" PATH="$scratch/bin:$PATH" SCRIBE_VERIFY_ARTIFACTS="$scratch/$name" \
    "$scripts/verify.sh" doctor > "$scratch/$name.log" 2>&1 || rc=$?
  [ "$rc" = "$4" ] || { cat "$scratch/$name.log" >&2; echo "expected exit $4 for $name, got $rc" >&2; exit 1; }
  for line in "${@:5}"; do
    grep -Fxq -- "$line" "$scratch/$name.log" || { cat "$scratch/$name.log" >&2; echo "expected '$line' for $name" >&2; exit 1; }
  done
}
# The result line is exact, so a warning cannot count as a skip or a failure.
passed='RESULT: PASS (doctor)'
warning() { echo "  WARN toolchain $1 is not the pinned $2 (rust-toolchain.toml)"; }
check exact 'channel = "1.99.1"' 1.99.1 0 '  PASS toolchain 1.99.1 (pinned in rust-toolchain.toml)' 'target dir: /from cargo/target' "$passed"
check newer 'channel = "1.99.1"' 1.100.1 0 "$(warning 1.100.1 1.99.1)" "$passed"
check patch 'channel = "1.99.1"' 1.99.0 0 "$(warning 1.99.0 1.99.1)" "$passed"
check moved-pin 'channel = "1.100.1"' 1.100.1 0 '  PASS toolchain 1.100.1 (pinned in rust-toolchain.toml)' "$passed"
check old 'channel = "1.99.1"' 1.98.0 1 '  FAIL toolchain 1.98.0 is older than 1.99 (rust-version in Cargo.toml)'
check no-pin '[toolchain]' 1.99.1 1 '  FAIL cannot read the pinned version from rust-toolchain.toml'
# 8.10 is newer than 8.4, and the version of libcurl does not count.
curl_version=8.4.0 check oldest-curl 'channel = "1.99.1"' 1.99.1 0 '  PASS curl 8.4.0 (models fetch needs 8.4.0 or later)' "$passed"
curl_version=8.10.1 check newer-curl 'channel = "1.99.1"' 1.99.1 0 '  PASS curl 8.10.1 (models fetch needs 8.4.0 or later)' "$passed"
curl_version=8.3.0 check old-curl 'channel = "1.99.1"' 1.99.1 1 '  FAIL curl 8.3.0 is too old (models fetch needs 8.4.0 or later)'
curl_version=none check no-curl 'channel = "1.99.1"' 1.99.1 1 '  FAIL curl is missing or does not run (models fetch needs 8.4.0 or later)'
echo '[workspace]' > "$repo/Cargo.toml"
check no-minimum 'channel = "1.99.1"' 1.50.0 1 '  FAIL cannot read rust-version from Cargo.toml'
echo 'PASS doctor compares the compiler with the pin, requires a supported curl and reports the target directory'
