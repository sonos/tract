#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# bf16 element-wise binaries run on the linalg bf16 routines, symbolic shapes included.
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN --nnef-tract-core . run $CHECK
$TRACT_RUN --nnef-tract-core . -O run $CHECK --assert-op-count OptMulUnicast 1 \
    --assert-op-count OptAddUnicast 1 --assert-op-count OptMulByScalar 1
