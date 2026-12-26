#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

if $TRACT_RUN . dump -q 2> stderr.txt
then
    echo "loaded a negative axis into an unsigned argument"
    exit 1
fi
grep -q "Expected a non-negative integer, got -1" stderr.txt
! grep -q "panicked" stderr.txt
rm stderr.txt
