#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# Constant bf16 weights against bf16 activations, the shape of a bf16 LLM projection.
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN model run $CHECK
$TRACT_RUN model -O run $CHECK

# Where a bf16 panel extractor exists, the weights stay bf16 and feed the f32 kernel through it.
if [ "`uname -m`" = x86_64 ] && grep -qw avx2 /proc/cpuinfo 2>/dev/null
then
    $TRACT_RUN model -O dump --audit-json | grep -q packed_32_bf16_to_f32
fi

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt run $CHECK
done
