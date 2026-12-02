#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# One bf16 weight comes from a .dat file, the other from a safetensors file.
LINK="--link-safetensors weights.safetensors"
$TRACT_RUN model $LINK run --input-from-npz io.npz --assert-output-bundle io.npz -q
$TRACT_RUN model $LINK -O run --input-from-npz io.npz --assert-output-bundle io.npz -q

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt $LINK run --input-from-npz io.npz --assert-output-bundle io.npz -q
done

# Dumped back to NNEF, the bf16 weights survive the round trip.
rm -rf dumped
$TRACT_RUN model $LINK dump --nnef-dir dumped
$TRACT_RUN dumped $LINK run --input-from-npz io.npz --assert-output-bundle io.npz -q
rm -rf dumped
