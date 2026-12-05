#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TEMP_CASE=$(mktemp -d)
trap 'rm -rf "$TEMP_CASE"' EXIT
$TRACT_RUN . run --allow-random-input --save-outputs-npz "$TEMP_CASE/reference.npz"
for rt in ${TRACT_RUNTIMES:-}; do
    case "$rt" in
        --metal) assert="--assert-op-count MetalGgmlGemm 1" ;;
        -O | --cuda | --runtime=wgpu) assert= ;;
        *) continue ;;
    esac
    $TRACT_RUN . $rt run --allow-random-input --assert-output-bundle "$TEMP_CASE/reference.npz" --approx very $assert
done
