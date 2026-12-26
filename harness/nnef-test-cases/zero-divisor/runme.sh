#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

tmp=`mktemp -d`
trap "rm -rf $tmp" EXIT

for case in "assert:Failed to parse" "pool:Strides must be positive" \
    "conv:Strides must be positive" "slice:Downsample stride must not be zero"
do
    model=${case%%:*}
    if $TRACT_RUN $model -O dump 2> $tmp/stderr.txt
    then
        echo "$model has a zero divisor and should have failed to load" >&2
        exit 1
    fi
    ! grep -q panicked $tmp/stderr.txt
    grep -q "${case#*:}" $tmp/stderr.txt
done
