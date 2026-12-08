#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TEMP_CASE=$(mktemp -d)
trap 'rm -rf "$TEMP_CASE"' EXIT

# A matmul einsum computing in a wider type than its inputs has no plain-matmul form: it must dump as an einsum.
$TRACT_RUN . run --allow-random-input --save-outputs-npz "$TEMP_CASE/reference.npz"
$TRACT_RUN . dump -q --nnef-dir "$TEMP_CASE/dumped"
grep -q 'tract_core_einsum(.*compute_dt = "f32"' "$TEMP_CASE/dumped/graph.nnef"
$TRACT_RUN . --nnef-cycle run --allow-random-input --assert-output-bundle "$TEMP_CASE/reference.npz"
