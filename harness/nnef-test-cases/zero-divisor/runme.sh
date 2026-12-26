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

for opt in '' '-O'
do
    if $TRACT_RUN div $opt -i 'a:4,i64=6,8,10,12' -i 'b:4,i64=2,0,5,3' run 2> $tmp/stderr.txt
    then
        echo "dividing by a zero input should have failed" >&2
        exit 1
    fi
    ! grep -q panicked $tmp/stderr.txt
    grep -q "Division by zero" $tmp/stderr.txt
done
