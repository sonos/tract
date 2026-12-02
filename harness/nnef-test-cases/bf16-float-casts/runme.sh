#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# A bf16 model fed and checked with f32 tensors: --allow-float-casts rounds the input to bf16
# and compares the bf16 output to the f32 reference with bf16 tolerances.
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN model run $CHECK
$TRACT_RUN model -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt run $CHECK
done
