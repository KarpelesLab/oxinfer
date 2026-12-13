#!/bin/sh
# Exercise both the scored and the uninstrumented path on a local Qwen MTP checkpoint.
# Usage: tools/bench/with-lock.sh tools/bench/check_greedy.sh PATH_TO_PF_CHECK MODEL [PROMPT_LENGTH...]
set -eu
check=${1:?path to the pf_check executable}
model=${2:?local Qwen MTP checkpoint}
shift 2
gpu=${OXINFER_TEST_GPU:-cuda}
case "$gpu" in
    cuda|metal) ;;
    *) echo "OXINFER_TEST_GPU must be cuda or metal" >&2; exit 2 ;;
esac
if [ "$#" -eq 0 ]; then set -- 128 512; fi
corpus=$(dirname "$0")/corpus.txt
dir=$(mktemp -d)
trap 'rm -f "$dir"/*.trace; rmdir "$dir"' EXIT
trap 'exit 1' HUP INT TERM

for length do
    for device in cpu "$gpu"; do
        trace() {
            out=$1
            shift
            "$check" "$model" "$corpus" "$dir/$device-$out.trace" \
                tokens="$length" n=32 threads=8 device="$device" lookup=0 gpu_exact=1 fast_verify=0 "$@"
        }
        echo "$device, $length prompt tokens, greedy vs MTP"
        trace plain top=20 draft=none
        trace mtp top=20 mtp=1 draft_tokens=3 draft_fixed=1 require_draft=1
        "$check" --compare "$dir/$device-plain.trace" "$dir/$device-mtp.trace" --require-same
        trace unscored top=0 mtp=1 draft_tokens=3 draft_fixed=1 require_draft=1
        "$check" --compare "$dir/$device-plain.trace" "$dir/$device-unscored.trace" --require-same
    done
    echo "CPU vs $gpu, $length prompt tokens"
    "$check" --compare "$dir/cpu-plain.trace" "$dir/$gpu-plain.trace" --require-same
done
