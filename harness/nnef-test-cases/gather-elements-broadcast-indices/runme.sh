#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# io.npz holds the inputs, for S=3, and the output of numpy.take_along_axis.
CHECK="--input-from-npz io.npz --assert-output-bundle io.npz -q"

for rt in ${TRACT_RUNTIMES:--O}
do
    case "$rt" in
        --cuda) assert="--assert-op-count CudaGatherElements 1 --assert-op-count GpuMultiBroadcastTo 0";;
        *) assert="";;
    esac
    $TRACT_RUN --nnef-tract-core . $rt run $CHECK $assert
done
