#!/bin/sh
# Check the runner's environment and argument handling without building.
set -eu
runner=$(cd "$(dirname "$0")/.." && pwd)/test-lean.sh
# A directory named after a config key must not affect the scan.
bin=$(mktemp -d "${TMPDIR:-/tmp}/jobs.XXXXXXXX")
trap 'rm -f "$bin/cargo" "$bin/getconf" "$bin/nproc" "$bin/config.toml"; rmdir "$bin"' EXIT
cd "$bin"
export PATH="$bin:$PATH" CARGO_HOME="$bin"
unset AGENT_TEST_WORKERS CARGO_BUILD_JOBS RUST_TEST_THREADS CARGO_ENCODED_RUSTFLAGS RUSTFLAGS
printf '#!/bin/sh\necho 8\n' > "$bin/getconf"
printf '#!/bin/sh\nexit 1\n' > "$bin/nproc"
cat > "$bin/cargo" <<'STUB'
#!/bin/sh
set -eu
test "$#" = 7
test "$1 $2 $3" = "test --profile lean"
test "$4" = "-j1"
test "$5" = "two words"
test "$6 $7" = "-- --test-threads=1"
test "$RUSTFLAGS" = "-D warnings"
echo "${CARGO_BUILD_JOBS:-unset} ${RUST_TEST_THREADS:-unset}"
STUB
chmod +x "$bin/cargo" "$bin/getconf" "$bin/nproc"

check() {
    expected=$1
    shift
    actual=$(env "$@" "$runner" -j1 "two words" -- --test-threads=1)
    if [ "$actual" != "$expected" ]; then
        echo "Expected '$expected', got '$actual' for $*" >&2
        exit 1
    fi
}

check "unset unset"
for hint in '' 0 -1 1.5 '2 ' 9 999999999999999999999999; do
    check "unset unset" AGENT_TEST_WORKERS="$hint"
done
check "1 1" AGENT_TEST_WORKERS=1
check "2 4" AGENT_TEST_WORKERS=4 CARGO_BUILD_JOBS=2
check "2 1" AGENT_TEST_WORKERS=2 RUST_TEST_THREADS=1
printf '[build]\njobs = 1\n' > "$bin/config.toml"
check "unset 4" AGENT_TEST_WORKERS=4
printf '[env]\nRUST_TEST_THREADS = "1"\n' > "$bin/config.toml"
check "4 unset" AGENT_TEST_WORKERS=4
printf '[env.RUST_TEST_THREADS]\nvalue = "1"\n' > "$bin/config.toml"
check "4 unset" AGENT_TEST_WORKERS=4
printf 'build = { target-dir = "tmp#tests", jobs = 1 }\n' > "$bin/config.toml"
check "unset 4" AGENT_TEST_WORKERS=4
printf 'env = { LABEL = "a#b", RUST_TEST_THREADS = "1" }\n' > "$bin/config.toml"
check "4 unset" AGENT_TEST_WORKERS=4
printf '#!/bin/sh\necho 1\n' > "$bin/nproc"
check "unset unset" AGENT_TEST_WORKERS=4
