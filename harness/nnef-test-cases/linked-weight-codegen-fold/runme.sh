#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# A linked weight too large to be read when linked stays lazy through declutter, its transpose
# left as an op. Codegen reads it: the transpose and the packing of the weight fold into a
# constant, and only the input is packed at run time.
LINK="--link-safetensors weights.safetensors"
$TRACT_RUN model $LINK -O dump -q --assert-op-count OptMatMulPack 1
$TRACT_RUN model $LINK -O run --input-from-npz io.npz --assert-output-bundle io.npz \
    --approx approximate -q

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt $LINK run --input-from-npz io.npz --assert-output-bundle io.npz \
        --approx approximate -q
done
