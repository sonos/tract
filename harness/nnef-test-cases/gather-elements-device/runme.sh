#!/bin/sh
set -eu
cd "$(dirname "$0")"
: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

INPUTS="-i data:2,3,5,f32=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29
    -i last_indices:2,2,4,i64=0,4,-1,2,3,-5,1,1,4,4,-2,0,2,1,0,-3
    -i middle_indices:1,2,5,i64=2,0,-1,1,-3,0,1,2,-2,0"
CHECK="--assert-output last:2,2,4,f32=0,4,4,2,8,5,6,6,19,19,18,15,22,21,20,22
    --assert-output middle:1,2,5,f32=10,1,12,8,4,0,6,12,8,4"

for rt in ${TRACT_RUNTIMES:--O}
do
    case "$rt" in
        --cuda) backend=Cuda;;
        --metal) backend=Metal;;
        --runtime=wgpu) backend=Wgpu;;
        *) $TRACT_RUN --nnef-tract-core . $rt $INPUTS run $CHECK; continue;;
    esac
    $TRACT_RUN --nnef-tract-core . $rt $INPUTS run $CHECK \
        --assert-op-count ${backend}GatherElements 2
done
