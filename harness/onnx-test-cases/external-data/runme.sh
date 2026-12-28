#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for load in '' '--onnx-lazy-external-data'
do
    for optimize in '' '-O'
    do
        $TRACT_RUN model.onnx $load $optimize \
            run --input-from-bundle io.npz --assert-output-bundle io.npz
    done
done
