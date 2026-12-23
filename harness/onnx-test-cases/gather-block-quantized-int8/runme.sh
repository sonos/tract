#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
for case in asymmetric implicit_zero partial_block f16_scales
do
    for mode in "" "-O" "--nnef-cycle"
    do
        $TRACT_RUN "$case.onnx" $mode run --input-from-bundle "$case.npz" \
            --assert-output-bundle "$case.npz" --approx exact
    done
done
