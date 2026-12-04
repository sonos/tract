#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . -O run $CHECK

# The two casts fold into the rope kernel, which reads bf16, computes in f32 and writes bf16.
for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; *) continue;; esac
    $TRACT_RUN --nnef-tract-core --nnef-tract-transformers . $rt run $CHECK \
        --assert-op-count ${backend}ApplyRope 1 --assert-op-count ${backend}Cast 0
done
