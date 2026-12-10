#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

$TRACT_RUN --nnef-tract-core . run --input-from-bundle io.npz --assert-output-bundle io.npz \
    --approx approximate

for rt in $TRACT_RUNTIMES
do
    case "$rt" in --cuda) backend=Cuda;; --metal) backend=Metal;; *) continue;; esac
    for dt in f32 f16 bf16
    do
        $TRACT_RUN --nnef-tract-core . -t "float_precision(from:\"f32\",to:\"$dt\")" $rt run \
            --input-from-bundle io.npz --assert-output-bundle io.npz --allow-float-casts \
            --approx very --assert-op-count ${backend}ClampedSwiGlu 1
    done
done
