#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TEMP_CASE=$(mktemp -d)
trap 'rm -rf "$TEMP_CASE"' EXIT

# qwen3-tiny with explicit compute and output types: they survive a dump/load cycle.
mkdir "$TEMP_CASE/explicit" "$TEMP_CASE/f16"
cp ../qwen3-tiny/*.dat "$TEMP_CASE/explicit/"
sed "s/gate = 'softmax_topk');/gate = 'softmax_topk', compute_dt = \"f32\", out_dt = \"f32\");/" \
    ../qwen3-tiny/graph.nnef > "$TEMP_CASE/explicit/graph.nnef"
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers "$TEMP_CASE/explicit" run \
    --input-from-bundle ../qwen3-tiny/io.npz --assert-output-bundle ../qwen3-tiny/io.npz
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers "$TEMP_CASE/explicit" dump -q \
    --nnef-dir "$TEMP_CASE/dumped"
grep 'tract_moe_ffn(' "$TEMP_CASE/dumped/graph.nnef" | grep 'compute_dt = "f32"' \
    | grep -q 'out_dt = "f32"'
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers "$TEMP_CASE/explicit" --nnef-cycle run \
    --input-from-bundle ../qwen3-tiny/io.npz --assert-output-bundle ../qwen3-tiny/io.npz

# Only f32 compute is implemented: another explicit type is refused.
cp ../qwen3-tiny/*.dat "$TEMP_CASE/f16/"
sed "s/gate = 'softmax_topk');/gate = 'softmax_topk', compute_dt = \"f16\");/" \
    ../qwen3-tiny/graph.nnef > "$TEMP_CASE/f16/graph.nnef"
if $TRACT_RUN --nnef-tract-core --nnef-tract-transformers "$TEMP_CASE/f16" dump -q 2>/dev/null; then
    echo "f16 compute_dt should be refused"
    exit 1
fi
