#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

tmp=`mktemp -d`
trap "rm -rf $tmp" EXIT

if $TRACT_RUN . run --input-from-bundle io.npz 2> $tmp/stderr.txt
then
    echo "matmul of a [3, 2] by a [5, 4] should have failed" >&2
    exit 1
fi
grep -q "do not fit" $tmp/stderr.txt
