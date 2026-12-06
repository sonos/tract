#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN --nnef-tract-core . -O run $CHECK

# The norm, its f32 casts, the weight multiply and the residual add fold into one bf16 kernel:
# the only add left to dispatch is the next block's.
for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; --metal) backend=Metal;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core . $rt run $CHECK --assert-op-count ${backend}RmsNorm 1 \
        --assert-op-count ${backend}Add 1 --assert-op-count ${backend}Cast 0 \
        --assert-op-count ${backend}Mul 0
done
