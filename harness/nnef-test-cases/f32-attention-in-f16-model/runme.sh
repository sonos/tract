#!/bin/sh
set -ex
cd "$(dirname "$0")"

: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
RUN="--nnef-tract-core --nnef-tract-transformers . --set S=37"

$TRACT_RUN $RUN run --allow-random-input --save-outputs-npz "$TMP/reference.npz"
CHECK="run --allow-random-input --assert-output-bundle $TMP/reference.npz --approx approximate -q"
$TRACT_RUN $RUN -O $CHECK

# The attention runs in f16: no value is widened on its way to it, nor after it.
for rt in ${TRACT_RUNTIMES:-}
do
    case "$rt" in --cuda) ;; *) continue;; esac
    $TRACT_RUN $RUN $rt $CHECK --assert-op-count CudaFlashAttention 1 --assert-op-count CudaCast 0
done
