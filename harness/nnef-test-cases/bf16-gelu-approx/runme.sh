#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx approximate -q"
$TRACT_RUN --nnef-tract-core . run $CHECK --assert-op-count GeluApproximate 2 --assert-op-count Tanh 0

for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core . $rt run $CHECK \
        --assert-op-only "${backend}GeluApproximate,DeviceSync*,Const,Source"
done
