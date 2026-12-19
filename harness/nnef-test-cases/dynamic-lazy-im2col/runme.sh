#!/bin/sh
set -ex
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

TRACT_ENABLE_DYNAMIC_LAZY_IM2COL=true $TRACT_RUN . -O run \
    --input-from-bundle io.npz --assert-output-bundle io.npz \
    --assert-op-count DynamicLazyIm2col 4 --approx exact

TRACT_ENABLE_DYNAMIC_LAZY_IM2COL=true TRACT_ENABLE_DYNAMIC_CONV_DISPATCH=true $TRACT_RUN . -O run \
    --input-from-bundle io.npz --assert-output-bundle io.npz \
    --assert-op-count DynamicLazyIm2col 4 --approx exact

TRACT_ENABLE_DYNAMIC_LAZY_IM2COL=false $TRACT_RUN . -O run \
    --input-from-bundle io.npz --assert-output-bundle io.npz \
    --assert-op-count DynamicLazyIm2col 0 --approx exact

TRACT_ENABLE_DYNAMIC_LAZY_IM2COL=true $TRACT_RUN . -t f32_to_f16 -O run \
    --input-from-bundle io-f16.npz --assert-output-bundle io-f16.npz \
    --assert-op-count DynamicLazyIm2col 4 --approx exact
