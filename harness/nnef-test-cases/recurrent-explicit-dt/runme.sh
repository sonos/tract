#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TEMP_CASE=$(mktemp -d)
trap 'rm -rf "$TEMP_CASE"' EXIT

# Explicit compute and output types on the recurrent ops survive a dump/load cycle.
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . run --allow-random-input \
    --save-outputs-npz "$TEMP_CASE/reference.npz"
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . dump -q --nnef-dir "$TEMP_CASE/dumped"
for op in mamba2 gdn; do
    grep "tract_transformers_${op}_recurrent(" "$TEMP_CASE/dumped/graph.nnef" \
        | grep 'compute_dt = "f32"' | grep -q 'out_dt = "f32"'
done
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . --nnef-cycle run --allow-random-input \
    --assert-output-bundle "$TEMP_CASE/reference.npz"

# Only f32 compute is implemented: another explicit type is refused.
mkdir "$TEMP_CASE/f16"
sed 's/compute_dt = "f32", out_dt = "f32");$/compute_dt = "f16");/' graph.nnef > "$TEMP_CASE/f16/graph.nnef"
if $TRACT_RUN --nnef-tract-core --nnef-tract-transformers "$TEMP_CASE/f16" dump -q 2>/dev/null; then
    echo "f16 compute_dt should be refused"
    exit 1
fi
