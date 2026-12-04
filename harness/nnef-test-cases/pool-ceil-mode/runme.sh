#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT

# With ceil, a 2x2 stride-2 pool over a 45-row map keeps 23 rows, and the
# flag survives an NNEF dump.
$TRACT_RUN --nnef-tract-core . run --allow-random-input -q \
    --assert-output-fact 1,3,23,40,f32 --save-outputs-npz $TMP/reference.npz
$TRACT_RUN --nnef-tract-core . dump -q --nnef-dir $TMP/cycled
grep -q 'tract_core_box(.*ceil = true' $TMP/cycled/graph.nnef
grep -q 'tract_core_max_pool(.*ceil = true' $TMP/cycled/graph.nnef
$TRACT_RUN --nnef-tract-core $TMP/cycled run --allow-random-input -q \
    --assert-output-fact 1,3,23,40,f32 --assert-output-bundle $TMP/reference.npz
