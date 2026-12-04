#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# f32 probabilities times bf16 values, the shape of a decomposed bf16 attention output.
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx approximate -q"
$TRACT_RUN model run $CHECK
$TRACT_RUN model -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    case "$rt" in
        --cuda) $TRACT_RUN model $rt run $CHECK --assert-op-only "Cuda*,Gpu*,DeviceSync*,Const,Source";;
        *) $TRACT_RUN model $rt run $CHECK;;
    esac
done
