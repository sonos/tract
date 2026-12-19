#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--input-from-npz io.npz --assert-output-bundle io.npz --approx very -q"
$TRACT_RUN --nnef-tract-core . -O run $CHECK

case `uname -m` in
    arm64|aarch64) $TRACT_RUN --nnef-tract-core . -O run $CHECK --assert-op-count WinogradF16Conv 1 ;;
esac
