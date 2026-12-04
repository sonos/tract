#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

$TRACT_RUN . --nnef-tract-core run --input-from-npz io.npz --assert-output-bundle io.npz -q

for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) ;; *) continue;; esac
    $TRACT_RUN . --nnef-tract-core $rt run --input-from-npz io.npz --assert-output-bundle io.npz \
        --approx very -q --assert-op-count CudaGatherQ40 1 --assert-op-count Const 1
done
