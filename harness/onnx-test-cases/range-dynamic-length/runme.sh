#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
for optimize in '' '-O'
do
    $TRACT_RUN model.onnx $optimize -i "limit:i64=4" run --assert-output "y:4,i64=1,2,3,4"
done
