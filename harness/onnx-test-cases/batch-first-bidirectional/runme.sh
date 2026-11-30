#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for opt in '' '-O'; do
    $TRACT_RUN model.onnx $opt run --input-from-bundle io.npz --assert-output-bundle io.npz --approx approximate
    for case in lstm-states gru-states; do
        $TRACT_RUN $case.onnx $opt run --input-from-bundle $case.npz --assert-output-bundle $case.npz --approx approximate
    done
done
