#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

$TRACT_RUN . -O run --input-from-npz io.npz --assert-output-bundle io.npz \
    --approx approximate -q

# CUDA folds the residual adds into its norm kernel, Metal does not.
for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) assert="--assert-op-count CudaLayerNorm 2 --assert-op-count CudaAdd 0";; *) assert=;; esac
    $TRACT_RUN . $rt run --input-from-npz io.npz --assert-output-bundle io.npz --approx approximate \
        -q $assert
    $TRACT_RUN . -t f32_to_f16 $rt run --input-from-npz io16.npz --assert-output-bundle io16.npz \
        --approx super -q $assert
done
