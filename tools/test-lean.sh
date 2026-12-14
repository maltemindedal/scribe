#!/bin/sh
# Run from the workspace root with the usual cargo test arguments.
set -eu

# Environment variables override Cargo config. Stable Cargo can't print
# effective settings, so defer to it for matching keys or includes.
configured() {
    key=$1
    home=${CARGO_HOME:-${HOME:-}/.cargo}
    set -- "$home/config" "$home/config.toml"
    dir=$(pwd -P) || return 0
    while :; do
        set -- "$@" "$dir/.cargo/config" "$dir/.cargo/config.toml"
        [ -n "$dir" ] || break
        dir=${dir%/*}
    done
    # A quoted # can precede a key in an inline table.
    grep -hEsv '^[[:space:]]*#' "$@" | grep -Eq "$key|include"
}

# Supply defaults so -j and --test-threads still take precedence.
workers=${AGENT_TEST_WORKERS:-}
for arg do
    case "$arg" in
        --) break ;;
        --config|--config=*) workers=; break ;;
    esac
done
case "$workers" in
    ''|*[!0-9]*) ;;
    *)
        # nproc accounts for CPU affinity on Linux. macOS has getconf.
        cpus=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)
        if [ "$workers" -gt 0 ] 2>/dev/null && [ "$workers" -le "$cpus" ]; then
            if [ -z "${CARGO_BUILD_JOBS:-}" ] && ! configured jobs; then
                export CARGO_BUILD_JOBS=$workers
            fi
            if [ -z "${RUST_TEST_THREADS:-}" ] && ! configured RUST_TEST_THREADS; then
                export RUST_TEST_THREADS=$workers
            fi
        fi
        ;;
esac

# Cargo gives encoded flags precedence over RUSTFLAGS.
if [ "${CARGO_ENCODED_RUSTFLAGS+x}" ]; then
    separator=$(printf '\037')
    export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS:+$CARGO_ENCODED_RUSTFLAGS$separator}-Dwarnings"
else
    export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-D warnings"
fi
exec cargo test --profile lean "$@"
