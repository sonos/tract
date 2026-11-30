#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

tmp=`mktemp -d`
trap "rm -rf $tmp" EXIT

# Both models quantize an 8-bit tensor into a 32-bit output type.

if $TRACT_RUN element-wise run --allow-random-input 2> $tmp/stderr.txt
then
    echo "an 8-bit tanh with a 32-bit output type should have been refused" >&2
    exit 1
fi
grep -q "can not turn quantized" $tmp/stderr.txt

if $TRACT_RUN softmax run --allow-random-input 2> $tmp/stderr.txt
then
    echo "an 8-bit softmax with a 32-bit output type should have been refused" >&2
    exit 1
fi
grep -q "8-bit types" $tmp/stderr.txt
