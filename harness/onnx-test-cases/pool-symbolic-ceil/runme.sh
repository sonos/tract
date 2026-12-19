#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for optimize in '' '-O'
do
    for N in 3 4
    do
        $TRACT_RUN model.onnx $optimize run \
            --input-from-bundle io-$N.npz --assert-output-bundle io-$N.npz
    done
done
