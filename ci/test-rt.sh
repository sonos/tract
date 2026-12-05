#!/bin/sh

WHITE='\033[1;37m'
NC='\033[0m' # No Color

set -x

ROOT=$(dirname $0)/..
. $ROOT/ci/ci-system-setup.sh

set -e

if [ `arch` = "x86_64" -a "$RUST_VERSION" = "stable" ]
then
    ALL_FEATURES=--all-features
fi

set +x

cd $ROOT
for c in test-rt/test*; do
    case "$c" in
        test-rt/test-tflite)
            echo "$WHITE ### $c ### IGNORED $NC"
            continue
            ;;
        test-rt/test-metal|test-rt/test-metal-bf16)
            if [ "$(uname)" != "Darwin" ] || [ -n "$CI" ]; then
                echo "$WHITE ### $c ### IGNORED $NC"
                continue
            fi
            ;;
        test-rt/test-wgpu)
            # No GPU on a CI runner: wgpu finds no adapter and every case panics.
            if [ -n "$CI" ]; then
                echo "$WHITE ### $c ### IGNORED $NC"
                continue
            fi
            ;;
        test-rt/test-cuda|test-rt/test-cuda-bf16)
            if ! command -v nvcc >/dev/null; then
                echo "$WHITE ### $c ### IGNORED $NC"
                continue
            fi
            ;;
    esac

    echo
    echo "$WHITE ### $c ### $NC"
    echo
    (cd "$c" && cargo test -q $CARGO_EXTRA)

    if [ -n "$CI" ]; then
        df -h
        cargo clean
    fi
done

