#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for optimize in '' '-O'
do
    $TRACT_RUN f32.onnx $optimize \
        -i 'a:2,1,f32=-7,7' run \
        --assert-output 'y:2,3,f32=-1,-1,-1,1,1,1'
    $TRACT_RUN i64.onnx $optimize \
        -i 'a:2,1,i64=-7,7' run \
        --assert-output 'y:2,3,i64=2,-1,1,1,-2,1'
done
