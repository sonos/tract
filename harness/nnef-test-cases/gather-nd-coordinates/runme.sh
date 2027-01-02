#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}

for opt in '--pass load' '-O'
do
    count=3
    if [ "$opt" = '-O' ]; then count=1; fi
    $TRACT_RUN --nnef-tract-core . $opt run --input-from-bundle io.npz \
        --assert-output-bundle io.npz --assert-op-count GatherNd "$count" -q
done
