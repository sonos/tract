#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--input-from-bundle io.npz --assert-output-bundle io.npz --allow-float-casts --approx very"
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . run $CHECK

for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; --metal) backend=Metal;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core --nnef-tract-transformers . $rt run $CHECK \
        --assert-op-count ${backend}GatedDeltaNetRecurrent 1
done
