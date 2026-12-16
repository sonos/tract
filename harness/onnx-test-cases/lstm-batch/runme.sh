#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for opt in '' '-O'; do
    for case in forward-batch2 forward-batch4 reverse-batch2 reverse-batch4; do
        $TRACT_RUN $case.onnx $opt run --input-from-bundle $case.npz --assert-output-bundle $case.npz --approx approximate
    done
done
