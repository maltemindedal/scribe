#!/usr/bin/env bash
# Drive Scribe the way a contributor or API client does and keep the evidence.
set -uo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
umask 077
if [ -n "${SCRIBE_VERIFY_ARTIFACTS:-}" ]; then
  ART="$SCRIBE_VERIFY_ARTIFACTS"
  mkdir -p "$ART" || exit 1
elif [ -n "${SCRIBE_VERIFY_RUN:-}" ]; then
  ART="/tmp/scribe-verify/$SCRIBE_VERIFY_RUN"
  mkdir -p "$ART" || exit 1
else
  mkdir -p /tmp/scribe-verify || exit 1
  ART="$(mktemp -d /tmp/scribe-verify/run.XXXXXXXX)" || exit 1
fi
ART="$(cd "$ART" && pwd -P)" || exit 1
cd "$ROOT" || exit 1

# Cargo runs tests from each crate, while xtask runs from the workspace root.
# Keep both on the same files that the model preflight inspected.
case "${SCRIBE_MODELS:-}" in
  "") unset SCRIBE_MODELS ;;
  /*) ;;
  *) export SCRIBE_MODELS="$ROOT/$SCRIBE_MODELS" ;;
esac

# run <name> <cmd...>: records command, stdout, stderr and exit code under $ART/<name>.*
run() {
  local name="$1"; shift
  printf '%q ' "$@" > "$ART/$name.cmd"; echo >> "$ART/$name.cmd"
  local rc=0
  "$@" > "$ART/$name.stdout" 2> "$ART/$name.stderr" || rc=$?
  echo "$rc" > "$ART/$name.exit"
  echo "[$name] exit=$rc  ($ART/$name.*)"
  # Hosted runners are ephemeral. Print build diagnostics and test names,
  # keeping model contents, generated cards and reference logs private.
  if [ "$rc" != 0 ]; then
    case "$name" in
      fmt) head -80 "$ART/$name.stdout" ;;
      clippy|build|fixture-build|oracle-build|artifacts|doctor-check|evidence) tail -60 "$ART/$name.stderr" ;;
      test|cli-card|cli-dump-logits|cli-info|cli-tokenize|model-test|model-test-mutation)
        grep -E '^test .* FAILED$' "$ART/$name.stdout" || true
        tail -40 "$ART/$name.stderr" ;;
    esac
  fi
  return "$rc"
}

expect() {
  local desc="$1" file="$2" pattern="$3"
  if grep -qE -- "$pattern" "$file"; then echo "  PASS $desc"; else echo "  FAIL $desc (no /$pattern/ in $file)"; FAILED=1; fi
}

FAILED=0
SKIPPED=0

doctor() {
  echo "artifacts: $ART"
  echo "repo: $ROOT @ $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"
  echo "arch: $(uname -m)"
  command -v cargo >/dev/null || { echo "  FAIL cargo not on PATH"; return 1; }
  run rustc rustc -vV || return 1
  local rv; rv="$(head -1 "$ART/rustc.stdout")"
  cat "$ART/rustc.stdout"
  echo "target: ${CARGO_BUILD_TARGET:-$(sed -n 's/^host: //p' "$ART/rustc.stdout")}" | tee "$ART/target"
  local ver="${rv#rustc }" pin oldest; ver="${ver%% *}"
  pin="$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)"
  oldest="$(sed -n 's/^rust-version = "\(.*\)"$/\1/p' Cargo.toml)"
  if [ -z "$pin" ]; then echo "  FAIL cannot read the pinned version from rust-toolchain.toml"; return 1; fi
  if [ -z "$oldest" ]; then echo "  FAIL cannot read rust-version from Cargo.toml"; return 1; fi
  if [ "$(printf '%s\n' "$oldest" "$ver" | sort -V | head -1)" != "$oldest" ]; then
    echo "  FAIL toolchain $ver is older than $oldest (rust-version in Cargo.toml)"; return 1
  elif [ "$ver" = "$pin" ]; then
    echo "  PASS toolchain $ver (pinned in rust-toolchain.toml)"
  else
    # Not a failure: the scheduled job runs current stable on purpose.
    echo "  WARN toolchain $ver is not the pinned $pin (rust-toolchain.toml)"
  fi
  # Ask Cargo, because its configuration files can also move the directory.
  run metadata cargo metadata --no-deps --format-version 1 || { cat "$ART/metadata.stderr"; return 1; }
  echo "target dir: $(sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p' "$ART/metadata.stdout")"
  local curlv needs="(models fetch needs 8.4.0 or later)"
  curlv="$(curl --version 2>/dev/null | sed -n '1s/^curl \([0-9.]*\).*/\1/p')"
  if [ -z "$curlv" ]; then
    echo "  FAIL curl is missing or does not run $needs"; return 1
  elif [ "$(printf '%s\n' 8.4.0 "$curlv" | sort -V | head -1)" != 8.4.0 ]; then
    echo "  FAIL curl $curlv is too old $needs"; return 1
  fi
  echo "  PASS curl $curlv $needs"
  local dir="${SCRIBE_MODELS:-$ROOT/models}" file count=0
  for file in "$dir"/*; do
    if [ -f "$file" ]; then count=$((count+1)); fi
  done
  echo "models dir: $dir ($count files)"
}

MODEL_TESTS=(
  parses_qwen3_0_6b_q8_0 tensor_bytes_over_every_qwen3_tensor_is_a_lookup
  open_qwen3_does_not_resident_the_file owned_qwen3_holds_one_copy_of_the_file
  inspecting_qwen3_reads_only_the_header card_matches_committed_goldens
  stories260k_every_header_prefix_is_an_error info_matches_the_ci_models
  stories260k_refuses_a_token_past_its_context
  vocabularies_match_the_llama_cpp_goldens
)
# These need an optimised build.
MUTATION=seeded_header_mutations_do_not_panic
QWEN3=dump_logits_runs_the_pinned_qwen3_q8_0_file
# These need reference files that only a local command writes.
KLD=llama_cpp_logits_have_zero_kld_with_themselves_and_not_with_a_perturbed_copy
HF_DUMPS=qwen3_agrees_with_transformers_at_every_layer
HF_GREEDY=qwen3_continues_a_prompt_as_transformers_does
SPLITS=qwen3_has_the_same_bits_for_every_split
# These hold for one platform (tools/llama.cpp/README.md).
Q8_0_DUMPS=qwen3_q8_0_agrees_with_llama_cpp
Q8_0_GREEDY=qwen3_q8_0_continues_a_prompt_as_llama_cpp_does

build() { run build cargo build --locked --workspace; }

test_ws() {
  run test cargo test --locked --workspace --no-fail-fast || FAILED=1
  printf '%s\n' "${MODEL_TESTS[@]}" "$MUTATION" "$QWEN3" "$KLD" "$HF_DUMPS" "$HF_GREEDY" "$SPLITS" "$Q8_0_DUMPS" "$Q8_0_GREEDY" | sort > "$ART/expected-ignored"
  awk '/^test .* \.\.\. ignored/ {print $2}' "$ART/test.stdout" | sort > "$ART/ignored"
  echo "ignored in workspace run:"
  cat "$ART/ignored"
  if ! diff -u "$ART/expected-ignored" "$ART/ignored"; then
    echo "  FAIL unexpected skip or missing ignored test"; FAILED=1
  fi
  # Without them, the kernel tests would compare the scalar kernels with themselves.
  expect "SIMD kernels were compared with the scalar ones" "$ART/test.stdout" '^test (neon|avx2)_kernels_are_active \.\.\. ok$'
  echo "  kernels: $(sed -nE 's/^test (neon|avx2)_kernels_are_active \.\.\. ok$/\1/p' "$ART/test.stdout")"
  grep -E "^test result:" "$ART/test.stdout" > "$ART/test.summary"
  local total bad; total="$(wc -l < "$ART/test.summary")"; bad="$(grep -vc "^test result: ok" "$ART/test.summary")"
  if [ "$total" -gt 0 ] && [ "$bad" -eq 0 ] && [ "$(cat "$ART/test.exit")" = 0 ]; then echo "  PASS all $total test result lines are ok"; else echo "  FAIL $bad of $total test result lines are not ok (exit $(cat "$ART/test.exit"))"; FAILED=1; fi
  echo "  $(awk '{p+=$4; i+=$8} END {print p" passed, "i" ignored across "NR" binaries"}' "$ART/test.summary")"
}

cli() {
  build || { FAILED=1; return; }
  # Cargo reports the path, which depends on its target directory and target.
  run cli-bin cargo build --locked -p cli --message-format=json || { FAILED=1; return; }
  local bin ver name
  bin="$(sed -n 's/.*"executable":"\([^"]*\/scribe\)".*/\1/p' "$ART/cli-bin.stdout")"
  ver="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
  printf 'scribe %s\n' "$ver" > "$ART/version.expected"
  run cli-version "$bin" --version
  run cli-V "$bin" -V
  run cli-extra "$bin" --version extra
  run cli-help "$bin" --help
  run cli-h "$bin" -h
  run cli-noargs "$bin"
  for name in cli-version cli-V cli-extra cli-help cli-h cli-noargs; do
    expect "$name exits 0" "$ART/$name.exit" "^0$"
    if [ -s "$ART/$name.stderr" ]; then echo "  FAIL $name wrote stderr"; FAILED=1; fi
  done
  for name in cli-version cli-V cli-extra; do
    diff -u "$ART/version.expected" "$ART/$name.stdout" || FAILED=1
  done
  expect "--help prints usage" "$ART/cli-help.stdout" "^Usage: scribe <COMMAND>$"
  expect "--help lists help" "$ART/cli-help.stdout" '^[[:space:]]+-h, --help[[:space:]]+Print help$'
  expect "--help lists version" "$ART/cli-help.stdout" '^[[:space:]]+-V, --version[[:space:]]+Print version$'
  for name in cli-h cli-noargs; do
    diff -u "$ART/cli-help.stdout" "$ART/$name.stdout" || FAILED=1
  done
  run cli-unknown "$bin" foo
  expect "unknown command exits 1" "$ART/cli-unknown.exit" "^1$"
  if [ -s "$ART/cli-unknown.stdout" ]; then echo "  FAIL unknown command wrote stdout"; FAILED=1; fi
  { printf "error: unknown command 'foo'\n\n"; cat "$ART/cli-help.stdout"; echo; } > "$ART/unknown.expected"
  diff -u "$ART/unknown.expected" "$ART/cli-unknown.stderr" || FAILED=1

  run cli-card cargo test --locked -p gguf --test conformance -- --exact gguf_card_cli || FAILED=1
  expect "gguf-card fixture passes" "$ART/cli-card.stdout" '^test gguf_card_cli \.\.\. ok$'
  run cli-dump-logits cargo test --locked -p cli --test dump_logits || FAILED=1
  expect "dump-logits matches llama.cpp" "$ART/cli-dump-logits.stdout" '^test dumps_for_1_and_17_positions_match_llama_cpp \.\.\. ok$'
  run cli-info cargo test --locked -p cli --test info || FAILED=1
  for name in text_output_of_the_fixture json_output_of_the_fixture an_independent_reader_agrees_on_the_json \
    bad_arguments_exit_1 a_truncated_file_is_an_error a_closed_pipe_ends_the_command_quietly; do
    expect "info: $name" "$ART/cli-info.stdout" "^test $name \.\.\. ok$"
  done
  run cli-tokenize cargo test --locked -p cli --test tokenize || FAILED=1
  for name in ids_are_one_line_and_the_default pieces_are_one_line_for_each_token \
    control_characters_do_not_reach_the_terminal stdin_is_the_text_with_its_last_newline \
    bad_arguments_exit_1 a_closed_pipe_ends_the_command_quietly; do
    expect "tokenize: $name" "$ART/cli-tokenize.stdout" "^test $name \.\.\. ok$"
  done
}

source .agents/skills/verify-scribe/scripts/models.sh || exit 1

fixture() {
  run artifacts bash .agents/skills/verify-scribe/scripts/test-artifacts.sh || FAILED=1
  run doctor-check bash .agents/skills/verify-scribe/scripts/test-doctor.sh "$ART" || FAILED=1
  run evidence bash .agents/skills/verify-scribe/scripts/test-evidence.sh "$ART" || FAILED=1
  # Keep the subshell outside an if/|| list so its errexit checks stay active.
  model_fixture
  if [ "$?" != 0 ]; then FAILED=1; fi
}

# CI restores the model cache between these phases. Local pr requires
# models already on disk, while ci-models may fill a cold cache.
pr_checks() {
  run fmt cargo fmt --all --check || FAILED=1
  run clippy cargo clippy --locked --workspace --all-targets -- -D warnings || FAILED=1
  test_ws
  cli
  fixture
}

pr_models() {
  SCRIBE_VERIFY_SET=ci models "$1" || { FAILED=1; return; }
  model_test
}

required() {
  doctor || { FAILED=1; return; }
  export RUSTFLAGS="-D warnings"
  unset CARGO_ENCODED_RUSTFLAGS
  case "$1" in
    pr) pr_checks; if [ "$FAILED" = 0 ] && [ "$SKIPPED" = 0 ]; then pr_models pr; fi ;;
    ci-checks) pr_checks ;;
    ci-models) pr_models ci ;;
    oracle) oracle || FAILED=1 ;;
  esac
  if [ "$SKIPPED" != 0 ]; then echo "  FAIL unexpected skip in $1"; FAILED=1; fi
}

model_test() {
  unset SCRIBE_EAGER_READ
  run model-test cargo test --locked --workspace -- --ignored --show-output \
    --skip "$KLD" --skip "$HF_DUMPS" --skip "$HF_GREEDY" --skip "$SPLITS" --skip "$Q8_0_DUMPS" --skip "$Q8_0_GREEDY" \
    --skip "$MUTATION" --skip "$QWEN3" --exact || FAILED=1
  run model-test-mutation cargo test --locked --no-fail-fast -p gguf -p cli --test conformance --test qwen3 --profile mutation -- --ignored --show-output --exact "$MUTATION" "$QWEN3" || FAILED=1
  local test log rc=0
  for test in "${MODEL_TESTS[@]}" "$MUTATION" "$QWEN3"; do
    log="model-test"
    if [ "$test" = "$MUTATION" ] || [ "$test" = "$QWEN3" ]; then log="model-test-mutation"; fi
    if grep -Fxq "test $test ... ok" "$ART/$log.stdout"; then
      echo "  PASS $test passes"
    else
      echo "  FAIL missing passing test $test in $log"; FAILED=1
    fi
  done
  if grep -E '^test .* \.\.\. ignored|^[[:space:]]*SKIP' "$ART/model-test.stdout" "$ART/model-test-mutation.stdout"; then
    echo "  FAIL unexpected skip in model evidence"; FAILED=1
  fi
  # One report per way to open a file: GgufFile::map, GgufFile::open and GgufHeader.
  local mode
  for mode in mapped owned inspection; do
    expect "resident-set report in $mode mode" "$ART/model-test.stdout" "^rss mode=$mode vmrss_before_kib=[0-9]+ vmrss_after_open_kib=[0-9]+ "
  done
  grep '^rss ' "$ART/model-test.stdout" > "$ART/model-test.rss" || FAILED=1
  cat "$ART/model-test.rss"
  # A build failure can have the same exit code as a failed test.
  run model-test-eager env SCRIBE_EAGER_READ=1 cargo test --locked -p gguf --test resident -- --ignored --show-output --exact open_qwen3_does_not_resident_the_file || rc=$?
  if [ "$rc" = 0 ]; then
    echo "  FAIL eager populate unexpectedly succeeded"; FAILED=1
  elif [ "$rc" = 101 ] && grep -Fxq 'test open_qwen3_does_not_resident_the_file ... FAILED' "$ART/model-test-eager.stdout" &&
       grep -Eq 'open grew VmRSS by [0-9]+ KiB, limit [0-9]+ KiB' "$ART/model-test-eager.stdout"; then
    echo "  PASS eager populate of the model file fails the resident-set check"
  else
    echo "  FAIL eager control failed without the expected VmRSS assertion (exit $rc)"; FAILED=1
  fi
  # The tests name each check that the platform cannot make. Linux can make all of them.
  if grep -h '^unavailable ' "$ART/model-test.stdout" "$ART/model-test-eager.stdout" > "$ART/model-test.unavailable"; then
    sort -u "$ART/model-test.unavailable" | sed 's/^unavailable /  UNAVAILABLE /'
    if [ "$(uname -s)" = Linux ]; then echo "  FAIL a check is unavailable on Linux"; FAILED=1; fi
  fi
}

reference() {
  local models="${SCRIBE_MODELS:-$ROOT/models}" m d k t
  local inputs="$ROOT/tools/llama.cpp"
  if [ "${1:-}" = --inputs ]; then inputs="$2"; shift 2; fi
  if [ "$#" = 0 ]; then set -- stories15M-q8_0 Qwen3-0.6B-Q8_0; fi
  for t in cmake c++ git; do
    command -v "$t" >/dev/null || { echo "  SKIP reference: $t not installed (tools/llama.cpp/build.sh needs git, cmake and a C++17 compiler)"; SKIPPED=1; return; }
  done
  for m in "$@"; do
    [ -f "$models/$m.gguf" ] || { echo "  SKIP reference: $models/$m.gguf missing (run verify.sh models)"; SKIPPED=1; return; }
  done
  run reference-run bash tools/llama.cpp/run.sh --inputs "$inputs" "$@" || { FAILED=1; return; }
  for m in "$@"; do
    expect "run.sh dumped $m (17 tokens)" "$ART/reference-run.stdout" "^dumped $m len=17: "
    # llama-perplexity against its own base: the mean is float noise around 0, not exactly 0. It prints
    # with 6 decimals; three runs measured 0.000000 (stories15M) and 0.000001 +/- 0.000001 (Qwen3), max
    # 5.3e-5 per token. 1e-5 is 10x the measured mean and still far below real drift (repacking: ~4e-3).
    k="$(sed -n "s/^llama-perplexity self-KLD for $m: Mean *KLD: *\([-0-9.e]*\).*/\1/p" "$ART/reference-run.stdout")"
    if [ -n "$k" ] && awk -v k="$k" 'BEGIN { exit !(k <= 1e-5 && k >= -1e-5) }'; then
      echo "  PASS $m llama-perplexity self KLD $k is ~0"
    else
      echo "  FAIL $m llama-perplexity self KLD '$k' is not within 1e-5 of 0"; FAILED=1
    fi
    d="$models/reference/llama.cpp/$m/17"
    expect "$m dump ran with --no-repack" "$d/BUILD_INFO" "^llama_args=.* -nr"
    expect "$m dump records llama.cpp's system_info" "$d/BUILD_INFO" "^system_info: "
    expect "$m dump records the llama.cpp commit" "$d/BUILD_INFO" "^llama_cpp_commit=$(sed -n 's/^commit=//p' tools/llama.cpp/PIN)$"
    expect "$m dump records the build flags" "$d/BUILD_INFO" "^cmake_flags=.*-DGGML_METAL=OFF"
    run "reference-self-$m" cargo run --locked -q --release -p bench --bin compare -- "$d" "$d" --max-kld 0 --min-same-top 100
    expect "$m logits vs themselves: mean KLD 0" "$ART/reference-self-$m.stdout" "^check mean_kld <= 0e0: PASS$"
    expect "$m self compare exits 0" "$ART/reference-self-$m.exit" "^0$"
    expect "$m self compare says it is only a report" "$ART/reference-self-$m.stdout" "^report only: no acceptance profile was applied"
    run "reference-perturb-$m" cargo run --locked -q --release -p bench --bin compare -- "$d" - --perturb 1e-3 --max-kld 0
    expect "$m logits vs a 1e-3 perturbed copy: KLD above 0, so the check fails" "$ART/reference-perturb-$m.stdout" "^check mean_kld <= 0e0: FAIL$"
    expect "$m perturbed compare exits 1" "$ART/reference-perturb-$m.exit" "^1$"
  done
  # Determinism: a second multi-threaded run must reproduce the Qwen3 dump bit for bit.
  d="$models/reference/llama.cpp/Qwen3-0.6B-Q8_0/17"
  cp "$d/SHA256SUMS" "$ART/reference-first.sha256" || { FAILED=1; return; }
  run reference-rerun env LENGTHS=17 bash tools/llama.cpp/run.sh --inputs "$inputs" Qwen3-0.6B-Q8_0 || FAILED=1
  if cmp -s "$ART/reference-first.sha256" "$d/SHA256SUMS"; then
    echo "  PASS Qwen3-0.6B-Q8_0 rerun reproduces SHA256SUMS ($(sed -n 's/^threads=//p' "$d/BUILD_INFO") threads)"
  else
    echo "  FAIL Qwen3-0.6B-Q8_0 rerun gave different tensors; see $ART/reference-first.sha256"; FAILED=1
  fi
}

conformance() {
  if ! python3 -c 'import importlib.metadata as m, sys
try:
    sys.exit(0 if m.version("gguf") == "0.19.0" else 1)
except m.PackageNotFoundError:
    sys.exit(1)' >/dev/null 2>&1; then
    echo "  SKIP conformance: python3 cannot import gguf at version 0.19.0"
    echo "skipped: python3 cannot import gguf==0.19.0" > "$ART/conformance.skip"
    SKIPPED=1
    return
  fi
  local models="${SCRIBE_MODELS:-$ROOT/models}"
  local dest stem tmp golden
  if [ "$#" = 0 ]; then set -- stories260K.gguf stories15M-q8_0.gguf SmolLM2-135M-Instruct-Q8_0.gguf Qwen3-0.6B-Q8_0.gguf; fi
  for dest in "$@"; do
    stem="${dest%.gguf}"
    golden="$ROOT/crates/gguf/tests/golden/${stem}.json"
    if [ ! -f "$models/$dest" ]; then
      echo "  FAIL $models/$dest missing"
      FAILED=1
      return
    fi
    tmp="$(mktemp "$ART/conformance-${stem}.XXXXXX")"
    if ! run "conformance-$stem" python3 tools/gguf_dump.py "$models/$dest" --out "$tmp"; then
      FAILED=1
      continue
    fi
    if cmp -s "$tmp" "$golden"; then
      echo "  PASS $stem matches crates/gguf/tests/golden/${stem}.json"
    else
      echo "  FAIL $stem differs from crates/gguf/tests/golden/${stem}.json"
      FAILED=1
    fi
  done
}

# Keep scheduled verification independent of the tiny-llamas files, reference
# text and recorded token IDs under review in #91. Like model-fixture, compile
# xtask against a private manifest so it cannot fetch the rest of the set.
oracle() {
  local model=Qwen3-0.6B-Q8_0 tmp original="${SCRIBE_MODELS:-$ROOT/models}"
  tmp="$(mktemp -d "$ART/oracle.XXXXXXXX")" || return 1
  local -x SCRIBE_MODELS="$tmp/models"
  mkdir -p "$SCRIBE_MODELS" "$tmp/tokens" || return 1
  cp -R crates/xtask/src "$tmp/" || return 1
  awk -v dest="$model.gguf" '
    /^\[\[model\]\]/ { if (keep) print entry; entry=""; keep=0 }
    { entry=entry $0 "\n" }
    $0 == "dest = \"" dest "\"" { keep=1 }
    END { if (keep) print entry }
  ' crates/xtask/models.toml > "$tmp/models.toml" || return 1
  if [ "$(grep -c '^\[\[model\]\]' "$tmp/models.toml")" != 1 ] ||
     ! grep -Fxq 'repo = "Qwen/Qwen3-0.6B-GGUF"' "$tmp/models.toml"; then
    echo "  FAIL expected one Qwen pin"; return 1
  fi
  if [ -f "$original/$model.gguf" ]; then
    ln -s "$original/$model.gguf" "$SCRIBE_MODELS/" || return 1
  fi
  run oracle-build env CARGO_MANIFEST_DIR="$tmp" rustc --edition 2024 -O "$tmp/src/main.rs" -o "$tmp/xtask" || return 1
  run oracle-fetch "$tmp/xtask" models fetch --set ci || return 1
  grep -E '^(revision|sha256) =' "$tmp/models.toml"
  cat tools/llama.cpp/PIN
  python3 --version
  python3 -c 'from importlib.metadata import version; print("gguf", version("gguf"))' || FAILED=1
  conformance "$model.gguf"
  awk 'BEGIN { for (i=1; i<=17; i++) print i }' > "$tmp/tokens/$model-17.txt" || return 1
  awk 'BEGIN { for (i=0; i<256; i++) print i }' > "$tmp/text.txt" || return 1
  LENGTHS=17 THREADS=2 reference --inputs "$tmp" "$model"
  return "$FAILED"
}

server() {
  if grep -qE '"serve"' crates/cli/src/main.rs || grep -vE '^[[:space:]]*(//|#!\[|$)' crates/server/src/lib.rs >/dev/null; then
    echo "  FAIL server code exists now: replace this stub with a real launch/drive (see features/openai-server.md)"; FAILED=1
  else
    echo "  SKIP server: not implemented yet (issue #36). crates/server is an empty crate and 'scribe' has no serve command."
    echo "skipped: #36 not implemented" > "$ART/server.skip"; SKIPPED=1
  fi
}

cleanup() {
  # No services are started. Preserve the command for existing callers.
  echo "cleanup done; evidence kept in $ART"
}

usage() {
  local labels=() label
  while IFS= read -r label; do
    labels+=("$label")
  done < <(sed -n '/^case "\${1:-}"/,/^esac$/s/^[[:space:]]*\([a-z][^)]*\)).*/\1/p' "$0")
  local IFS='|'
  printf 'verify.sh <%s>\n' "${labels[*]}"
}

case "${1:-}" in
  doctor) doctor || FAILED=1 ;;
  build) build || FAILED=1 ;;
  test) test_ws ;;
  cli) cli ;;
  model-fixture) fixture ;;
  models) models || FAILED=1 ;;
  model-test) model_test ;;
  conformance) conformance ;;
  server) server ;;
  reference) reference ;;
  cleanup) cleanup ;;
  pr|ci-checks|ci-models|oracle) required "$1" ;;
  all) export CARGO_NET_OFFLINE=true; if doctor; then test_ws; cli; fixture; server; else FAILED=1; echo "  doctor failed: not driving this checkout"; fi; cleanup ;;
  *) usage; exit 2 ;;
esac
if [ "$FAILED" != 0 ]; then echo "RESULT: FAIL ($1)"; elif [ "$SKIPPED" != 0 ]; then echo "RESULT: PASS with SKIP ($1): skipped features are unverified"; else echo "RESULT: PASS ($1)"; fi
exit "$FAILED"
