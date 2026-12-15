#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for opt in '' '-O'; do
    for io in io-*.npz; do
        $TRACT_RUN model.onnx $opt run --input-from-bundle "$io" \
            --assert-output-bundle "$io" --approx approximate
    done
    $TRACT_RUN cached.onnx $opt --set T=K+P run --input-from-bundle cached.npz \
        --assert-output-bundle cached.npz --approx approximate
done
