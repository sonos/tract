#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# A broadcast over leading axes whose trailing block is symbolic but provably a whole number of
# vectors (S x 128) still runs as a unicast.
CHECK="--input-from-npz io.npz --assert-output-bundle io.npz -q"
$TRACT_RUN --nnef-tract-core . run $CHECK
$TRACT_RUN --nnef-tract-core . -O run $CHECK --assert-op-count OptMulUnicast 1
