#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

tmp=`mktemp -d`
trap "rm -rf $tmp" EXIT

# model.onnx is a TreeEnsembleClassifier over two classes whose only leaf votes
# for class 1048576.
if $TRACT_RUN model.onnx dump -q 2> $tmp/stderr.txt
then
    echo "a leaf voting for a class the ensemble does not have should have been refused" >&2
    exit 1
fi
grep -q "class id" $tmp/stderr.txt
