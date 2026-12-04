#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# A scalar named weight, cast then broadcast by rank alignment. Kept lazy (eager size 0),
# declutter must leave its axis changes as ops, so the weight keeps the shape it is stored
# under; read when linked (the default), it folds like any constant.
LINK="--link-safetensors weights.safetensors"
for max in 0 65536
do
    export TRACT_EAGER_WEIGHT_MAX_BYTES=$max
    $TRACT_RUN model $LINK run --input-from-npz io.npz --assert-output-bundle io.npz -q
    $TRACT_RUN model $LINK -O run --input-from-npz io.npz --assert-output-bundle io.npz -q

    for rt in $TRACT_RUNTIMES
    do
        $TRACT_RUN model $rt $LINK run --input-from-npz io.npz --assert-output-bundle io.npz \
            --approx approximate -q
    done
done
unset TRACT_EAGER_WEIGHT_MAX_BYTES

# Decluttered without its source, the graph still declares the weight as stored, so the bundle
# it dumps links to the same file.
rm -rf bundle
$TRACT_RUN model --nnef-tract-core dump -q --nnef-dir bundle
$TRACT_RUN bundle --nnef-tract-core $LINK run --input-from-npz io.npz --assert-output-bundle io.npz -q
rm -rf bundle
