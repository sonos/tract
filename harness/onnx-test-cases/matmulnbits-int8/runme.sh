#!/bin/sh

cd "$(dirname "$0")"
set -ex

: "${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}"

for model in symmetric asymmetric partial_block f32_scales; do
    for opt in "" "-O"; do
        $TRACT_RUN "$model.onnx" $opt run --input-from-bundle "$model.npz" \
            --assert-output-bundle "$model.npz" --approx exact
    done
done
