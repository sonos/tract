#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# Loaded lazily, the external weights are read from weights.bin when the model needs them, and
# give the outputs the eager load gives. A GPU runtime streams them to the device.
$TRACT_RUN model.onnx run --input-from-npz io.npz --assert-output-bundle io.npz -q
LAZY="--onnx-lazy-external-data"
$TRACT_RUN model.onnx $LAZY run --input-from-npz io.npz --assert-output-bundle io.npz -q
$TRACT_RUN model.onnx $LAZY -O run --input-from-npz io.npz --assert-output-bundle io.npz -q

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model.onnx $rt $LAZY run --input-from-npz io.npz --assert-output-bundle io.npz \
        --approx approximate -q
done
