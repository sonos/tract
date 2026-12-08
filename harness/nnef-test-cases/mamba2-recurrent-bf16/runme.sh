#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . run \
    --input-from-bundle io.npz \
    --assert-output-bundle io.npz \
    --allow-float-casts --approx very

for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; --metal) backend=Metal;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core --nnef-tract-transformers . $rt run \
        --input-from-bundle io.npz \
        --assert-output-bundle io.npz \
        --allow-float-casts --approx very \
        --assert-op-count ${backend}Mamba2Recurrent 1
done
