#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# A long bf16 dot product: accumulated in bf16 the sum stalls far below the f32-accumulated
# reference, so every path has to accumulate in f32.
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN model run $CHECK
$TRACT_RUN model -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt run $CHECK
done
