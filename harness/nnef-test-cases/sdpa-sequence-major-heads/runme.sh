#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx approximate -q"
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . -O run $CHECK

# The head moves fuse into the flash attention, which reads Q, K and V through their strides.
for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core --nnef-tract-transformers . $rt run $CHECK \
        --assert-op-count ${backend}FlashAttention 1 --assert-op-count GpuMoveAxis 0
done
