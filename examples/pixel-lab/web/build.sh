#!/bin/sh
# Builds the deployable site into dist/: the wasm, the page and build.json. MediaPipe and the
# fp32 RVM come from Hugging Face. prepare-models.py fetches the webcam MODNet, the
# PP-HumanSegV2 slice and the five Longpipe landscape mattes, and writes the fp16 RVM and the
# MediaPipe multiclass mask.
#
# Needs the wasm32-unknown-unknown target and a wasm-bindgen CLI of the version Cargo.lock pins.

set -e
cd `dirname $0`
ROOT=`git rev-parse --show-toplevel`

want=`grep -A1 '^name = "wasm-bindgen"$' $ROOT/Cargo.lock | sed -n 's/^version = "\(.*\)"/\1/p'`
have=`wasm-bindgen --version | cut -d' ' -f2`
if [ "$want" != "$have" ]
then
    echo "wasm-bindgen $have found, Cargo.lock wants $want: cargo install wasm-bindgen-cli --version $want" >&2
    exit 1
fi

cargo build --release -p pixel-lab-web --lib --target wasm32-unknown-unknown

rm -rf dist
mkdir -p dist/pkg
cp site/*.html site/*.js site/*.mjs dist/
cp -r site/backgrounds dist/
mkdir -p dist/models
PYTHON=python3
if ! python3 -c 'import onnx' 2>/dev/null
then
    venv=${CARGO_TARGET_DIR:-$ROOT/target}/pixel-lab-venv
    [ -x $venv/bin/python ] || python3 -m venv $venv
    $venv/bin/pip install -q onnx==1.23.2
    PYTHON=$venv/bin/python
fi
$PYTHON -B prepare-models.py dist/models
rm -f dist/*.test.mjs
wasm-bindgen --target web --out-dir dist/pkg ${CARGO_TARGET_DIR:-$ROOT/target}/wasm32-unknown-unknown/release/pixel_lab_web.wasm

commit=`git rev-parse HEAD`
version=`sed -n 's/^version = "\(.*\)"$/\1/p' $ROOT/api/rs/Cargo.toml`
dirty=false
git diff --quiet HEAD -- $ROOT || dirty=true
printf '{"version":"%s","commit":"%s","dirty":%s,"date":"%s"}\n' $version $commit $dirty `date -u +%Y-%m-%d` > dist/build.json
echo "dist/ ready: $(du -sh dist | cut -f1), commit ${commit%${commit#?????????}}$($dirty && echo +dirty)"
