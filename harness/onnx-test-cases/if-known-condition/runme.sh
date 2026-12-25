#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}
for opt in '' '-O'; do
    $TRACT_RUN then.onnx $opt -i 'x:2,3,f32=1,2,3,4,5,6' run --assert-output 'y:2,1,3,f32=1,2,3,4,5,6'
    $TRACT_RUN else.onnx $opt -i 'x:2,3,f32=1,2,3,4,5,6' run --assert-output 'y:2,3,f32=1,2,3,4,5,6'
done
