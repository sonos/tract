#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

reference=`mktemp -d`
trap "rm -rf $reference" EXIT
$TRACT_RUN . --pass load run --allow-random-input --save-outputs-npz $reference/io.npz
$TRACT_RUN . -O run --allow-random-input --assert-output-bundle $reference/io.npz --approx approximate --assert-op-count IntoShape 3
