#!/bin/sh

cd "$(dirname "$0")"
set -eu

: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"

for rt in "" -O ${TRACT_RUNTIMES:-}; do
    $TRACT_RUN . --nnef-tract-onnx $rt \
        --input scale:3,f32=1,1,0.5 --constantize scale \
        --set N=4 --set R=2 run \
        --input-from-npz n4.npz --assert-output-bundle n4.npz --approx approximate
    $TRACT_RUN . --nnef-tract-onnx $rt \
        --input scale:3,f32=1,1,0.5 --constantize scale \
        --set N=6 --set R=3 run \
        --input-from-npz n6.npz --assert-output-bundle n6.npz --approx approximate
done

log=$(mktemp)
trap 'rm -f "$log"' EXIT
if $TRACT_RUN . --nnef-tract-onnx \
    --input scale:3,f32=1,1,0.5 --constantize scale \
    --set N=4 --set R=3 dump -q >"$log" 2>&1; then
    echo "Expected inconsistent Resize symbol binding to fail"
    exit 1
fi
grep -F 'Resize output axis 2 resolves to 2, but symbol R is bound to 3' "$log"
