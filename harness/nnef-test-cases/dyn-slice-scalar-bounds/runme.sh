#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# A dyn_slice whose bounds are clamped by scalar selects, as torch-to-nnef exports it (Parakeet's
# relative positional embedding): dropping the batch axis must not reach the scalar bounds.
$TRACT_RUN . --nnef-tract-core -O dump -q
