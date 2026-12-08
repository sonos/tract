#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

$TRACT_RUN . run --input-from-npz io.npz --assert-output-bundle io.npz --approx approximate -q

for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) ;; *) continue;; esac
    $TRACT_RUN . -t f32_to_f16 $rt run --input-from-npz io16.npz --assert-output-bundle io16.npz \
        --approx super -q --assert-op-count CudaAdd 0
    $TRACT_RUN . -t 'float_precision(from:"f32",to:"bf16")' $rt run --input-from-npz io.npz \
        --assert-output-bundle io.npz --allow-float-casts --approx very -q --assert-op-count CudaAdd 0
done
