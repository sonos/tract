#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# io.npz holds the inputs, for S=3, and what numpy computes from them.
for rt in ${TRACT_RUNTIMES:--O}
do
    case "$rt" in
        --cuda) assert="--assert-op-count GpuMoveAxis 0";;
        *) assert="";;
    esac
    $TRACT_RUN --nnef-tract-core . $rt run --input-from-npz io.npz --assert-output-bundle io.npz \
        --approx close -q $assert
done
