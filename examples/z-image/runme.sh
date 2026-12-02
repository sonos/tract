#!/bin/bash

set -ex

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

# Hugging Face id or a local copy of Tongyi-MAI/Z-Image-Turbo
MODEL=${MODEL:-Tongyi-MAI/Z-Image-Turbo}

if [ ! -e .venv ]; then
    if python3 -m venv .venv 2>/dev/null; then
        true
    else
        ../../api/py/.venv/bin/virtualenv .venv
    fi
fi
source .venv/bin/activate

pip install -q torch "diffusers>=0.36" transformers accelerate onnxscript onnx Pillow protobuf

mkdir -p assets
python export.py --model "$MODEL"
python reference.py --model "$MODEL"

TRACT=../../target/opt-no-lto/tract
if [ ! -x "$TRACT" ]; then
    cargo build --profile opt-no-lto -p tract-cli
fi

if nvidia-smi > /dev/null 2>&1; then
    RUNTIME="--cuda"
else
    RUNTIME="-O"
fi

for model in text_encoder transformer vae_decoder
do
    $TRACT assets/$model.onnx --transform transformers_detect_all $RUNTIME run \
        --input-from-bundle assets/$model.io.npz \
        --assert-output-bundle assets/$model.io.npz --approx-custom 0.2,0.1,0.02
done

cargo run -p z-image --bin z-image --profile opt-no-lto -- -p "a photo of a cat" -o assets/test_output.png --assets assets

test -f assets/test_output.png
echo "CI passed: test_output.png generated"

rm -rf assets .venv
