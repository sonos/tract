#!/bin/sh

cd "$(dirname "$0")"
set -eu

case " ${TRACT_RUNTIMES:-} " in
    *" --metal "*) ;;
    *) echo "Skipped (requires Metal)"; exit 0 ;;
esac

: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"

$TRACT_RUN covered --metal dump -q --assert-op-count MetalSin 1
$TRACT_RUN host-prologue --metal dump -q --assert-op-count IsNan 1 --assert-op-count MetalNot 1
$TRACT_RUN fallback --metal dump -q --assert-op-count IsNan 1 --assert-op-count MetalSin 1
