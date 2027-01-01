#!/bin/sh
cd "$(dirname "$0")"
set -eu
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
for rt in "" -O ${TRACT_RUNTIMES:-}; do
    $TRACT_RUN . $rt --input x:1,3,1,2,f32=1,1,1,1,1,1 run --assert-output y:1,3,1,2,f32=2,2,2,2,2,2 --approx exact
done
