#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
check() {
    for opt in '' '-O'; do
        $TRACT_RUN "$1.onnx" $opt -i 'x:2,3,2,f32=8,8,8,8,8,8,8,8,8,8,8,8' \
            -i 'w:2,f32=2,4' run --assert-output "y:2,3,2,f32=$2,$2,$2,$2,$2,$2,$3,$3,$3,$3,$3,$3"
    done
}
check add 10 12
check sub 6 4
check mul 16 32
check div 4 2
