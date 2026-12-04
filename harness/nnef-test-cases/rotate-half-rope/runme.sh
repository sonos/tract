#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${TRACT_RUN:=cargo run -p tract-cli ${CARGO_OPTS:-} --}"
TEMP_CASE=$(mktemp -d)
trap 'rm -rf "$TEMP_CASE"' EXIT
# Fused and unfused graphs round bf16 intermediates at different points.
for dt in bf16 f32; do
    [ $dt = bf16 ] && approx=very || approx=approximate
    mkdir "$TEMP_CASE/$dt"
    sed "s/'bf16'/'$dt'/g" graph.nnef > "$TEMP_CASE/$dt/graph.nnef"
    for length in 1 17; do
        $TRACT_RUN "$TEMP_CASE/$dt" --opl --set S="$length" run --allow-random-input \
            --save-outputs-npz "$TEMP_CASE/ref.npz"
        CHECK="--allow-random-input --assert-output-bundle $TEMP_CASE/ref.npz --approx $approx"
        $TRACT_RUN "$TEMP_CASE/$dt" --opl --set S="$length" -t detect_apply_rope run $CHECK \
            --assert-op-count ApplyRope 1
        for rt in ${TRACT_RUNTIMES:-}; do
            case "$rt" in
                --cuda) $TRACT_RUN "$TEMP_CASE/$dt" --opl --set S="$length" -t detect_apply_rope $rt run $CHECK \
                    --assert-op-count CudaApplyRope 1;;
            esac
        done
    done
done
