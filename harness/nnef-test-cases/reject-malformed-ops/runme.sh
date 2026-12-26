#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

for case in */
do
    if $TRACT_RUN $case dump -q 2> stderr.txt
    then
        echo "loaded malformed $case"
        exit 1
    fi
    grep -q ModelBuildingError stderr.txt
    ! grep -q panicked stderr.txt
done
rm stderr.txt
