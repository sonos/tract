#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx approximate -q"
$TRACT_RUN --nnef-tract-core . -O run $CHECK

# The SiLU and the gate multiply run as one kernel.
for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core . $rt run $CHECK --assert-op-count ${backend}SiluMul 1 \
        --assert-op-count ${backend}Silu 0 --assert-op-count ${backend}Mul 0
done
