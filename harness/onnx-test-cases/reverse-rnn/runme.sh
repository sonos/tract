#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}
# With unit weights, h[t] = tanh(x[t] + h[t+1]) and h[3] = 0.
$TRACT_RUN reverse.onnx -i 'x:3,1,1,f32=1,2,3' run \
    --assert-output 'y:3,1,1,1,f32=0.96367303,0.99500572,0.99505475' --assert-output 'last:1,1,1,f32=0.96367303'
