#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for dtype in f32 f16
do
    for optimize in '' '-O'
    do
        $TRACT_RUN "$dtype.onnx" $optimize \
            -i "x:4,$dtype=0,-30,-100,-1" run --assert-sane-floats \
            --assert-output "y:4,$dtype=-0.3132617,-30.3132617,-100.3132617,-1.3132617" --approx approximate
    done
done
