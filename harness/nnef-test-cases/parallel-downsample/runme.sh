#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

trap 'rm -f ref.npz' EXIT

# --allow-random-input is seeded from a fixed constant, so both runs below get
# byte-identical input without committing a bundle.
$TRACT_RUN . -O run --allow-random-input --save-outputs ref.npz

# A default build has no multithread-mm, so `--threads` bails; drive this case
# with a multithread-mm TRACT_RUN to exercise the parallel leg.
if $TRACT_RUN --threads 2 . dump -q >/dev/null 2>&1; then
    $TRACT_RUN --threads 8 --threading-threshold 0 . -O run \
        --allow-random-input --assert-output-bundle ref.npz --approx exact
else
    echo "WARNING: TRACT_RUN has no multithread-mm; parallel bit-identity leg NOT run." >&2
fi
