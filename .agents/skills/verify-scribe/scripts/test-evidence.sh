#!/usr/bin/env bash
# Drive the real evidence checks with one changed result per case.
set -euo pipefail
verify="$(dirname "$0")/verify.sh"
scratch="$(mktemp -d "$1/evidence.XXXXXXXX")"
cat > "$scratch/cargo" <<'STUB'
#!/usr/bin/env bash
set -eu
if [ -n "${SCRIBE_EAGER_READ:-}" ]; then
  case "$scenario" in
    accepted) echo 'test open_qwen3_does_not_resident_the_file ... ok'; exit 0 ;;
    tool) echo 'cargo failed to compile' >&2; exit 101 ;;
  esac
  echo 'test open_qwen3_does_not_resident_the_file ... FAILED'
  echo 'open grew VmRSS by 500000 KiB, limit 38580 KiB'
  exit 101
fi
if [[ " $* " == *' --profile mutation '* ]]; then
  [ "$scenario" = missing ] || echo 'test seeded_header_mutations_do_not_panic ... ok'
  [ "$scenario" = no-qwen3 ] || echo 'test dump_logits_runs_the_pinned_qwen3_q8_0_file ... ok'
  exit 0
fi
for name in parses_qwen3_0_6b_q8_0 tensor_bytes_over_every_qwen3_tensor_is_a_lookup \
  open_qwen3_does_not_resident_the_file owned_qwen3_holds_one_copy_of_the_file \
  inspecting_qwen3_reads_only_the_header card_matches_committed_goldens \
  stories260k_every_header_prefix_is_an_error info_matches_the_ci_models \
  stories260k_refuses_a_token_past_its_context \
  vocabularies_match_the_llama_cpp_goldens; do
  echo "test $name ... ok"
done
[ "$scenario" = no-simd ] || echo 'test avx2_kernels_are_active ... ok'
[ "$scenario" != skip ] || echo 'test extra ... ignored'
for mode in mapped owned inspection; do
  [ "$scenario" = "no-$mode" ] || echo "rss mode=$mode vmrss_before_kib=100 vmrss_after_open_kib=200 vmrss_after_touch_kib=300"
done
[ "$scenario" != unavailable ] || echo 'unavailable mode=owned check=mapping: no /proc/self/smaps'
STUB
cat > "$scratch/uname" <<'STUB'
#!/usr/bin/env bash
echo "$platform"
STUB
chmod +x "$scratch/cargo" "$scratch/uname"

check() {
  local rc=0
  scenario="$1" platform="${4:-Linux}" PATH="$scratch:$PATH" SCRIBE_VERIFY_ARTIFACTS="$scratch/$1" \
    "$verify" "${5:-model-test}" > "$scratch/$1.log" 2>&1 || rc=$?
  if [ "$rc" != "$2" ] || ! grep -Fq "$3" "$scratch/$1.log"; then
    cat "$scratch/$1.log" >&2
    echo "expected exit $2 and $3 for $1" >&2
    exit 1
  fi
}
check baseline 0 'RESULT: PASS (model-test)'
check missing 1 'FAIL missing passing test seeded_header_mutations_do_not_panic'
check no-qwen3 1 'FAIL missing passing test dump_logits_runs_the_pinned_qwen3_q8_0_file'
check accepted 1 'FAIL eager populate unexpectedly succeeded'
check tool 1 'FAIL eager control failed without the expected VmRSS assertion'
check skip 1 'FAIL unexpected skip'
for mode in mapped owned inspection; do
  check "no-$mode" 1 "FAIL resident-set report in $mode mode"
done
check unavailable 0 'UNAVAILABLE mode=owned check=mapping: no /proc/self/smaps' Darwin
check unavailable 1 'FAIL a check is unavailable on Linux'
# The stub ignores no test, so this mode always fails. Only its line counts here.
check simd 1 'PASS SIMD kernels were compared with the scalar ones' Linux test
check no-simd 1 'FAIL SIMD kernels were compared with the scalar ones' Linux test
echo 'PASS model evidence and negative control diagnostics'
