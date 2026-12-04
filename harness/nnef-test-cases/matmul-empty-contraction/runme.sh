#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# Contracting over an empty axis gives zeros; the axis is symbolic so nothing folds it away.
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz -q"
$TRACT_RUN model run $CHECK
$TRACT_RUN model -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt run $CHECK
done
