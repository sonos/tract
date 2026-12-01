#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

tmp=`mktemp -d`
trap "rm -rf $tmp" EXIT

# Each model hands an op two operands of different datum types: a string and a
# float to OneHot, f32 gates and a u8 state or gate operand to the epilogues.
for model in one-hot lstm-epilogue gru-epilogue
do
    if $TRACT_RUN $model dump -q 2> $tmp/stderr.txt
    then
        echo "$model: operands of different datum types should have been refused" >&2
        exit 1
    fi
    grep -q "datum type" $tmp/stderr.txt
done
