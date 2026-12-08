#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TEMP_CASE=$(mktemp -d)
trap 'rm -rf "$TEMP_CASE"' EXIT

# A matmul einsum without compute_dt has standard matmul semantics: it must dump as a plain matmul,
# which loads back with the compute type still unspecified.
$TRACT_RUN . run --allow-random-input --save-outputs-npz "$TEMP_CASE/reference.npz"
$TRACT_RUN . dump -q --nnef-dir "$TEMP_CASE/dumped"
grep -q ' = matmul(' "$TEMP_CASE/dumped/graph.nnef"
if grep -q 'compute_dt' "$TEMP_CASE/dumped/graph.nnef"; then
    echo "compute_dt pinned in the dump" >&2
    exit 1
fi
$TRACT_RUN . --nnef-cycle run --allow-random-input --assert-output-bundle "$TEMP_CASE/reference.npz"
