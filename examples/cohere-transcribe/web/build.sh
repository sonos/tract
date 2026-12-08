#!/bin/sh
# Builds the deployable site into dist/: the wasm, the page, the graphs and build.json.
#
#   GRAPHS_DIR=<dir>   take each model's graph tars from <dir>/<model>/ (export.sh writes them)
#   GRAPHS_URL=<url>   where the published graph tars live, in cohere-transcribe-2-<model>-web/v1/
#
# Needs the wasm32-unknown-unknown target and a wasm-bindgen CLI of the version Cargo.lock pins.

set -e
cd `dirname $0`
ROOT=`git rev-parse --show-toplevel`
: ${GRAPHS_URL:=https://tract-test-assets.tract.rs/asr}

want=`grep -A1 '^name = "wasm-bindgen"$' $ROOT/Cargo.lock | sed -n 's/^version = "\(.*\)"/\1/p'`
have=`wasm-bindgen --version | cut -d' ' -f2`
if [ "$want" != "$have" ]
then
    echo "wasm-bindgen $have found, Cargo.lock wants $want: cargo install wasm-bindgen-cli --version $want" >&2
    exit 1
fi

cargo build --release -p cohere-transcribe-web --lib --target wasm32-unknown-unknown

rm -rf dist
mkdir -p dist/pkg
cp site/* dist/
wasm-bindgen --target web --out-dir dist/pkg ${CARGO_TARGET_DIR:-$ROOT/target}/wasm32-unknown-unknown/release/cohere_transcribe_web.wasm

for m in nano 2b
do
    mkdir -p dist/models/$m
    for g in preprocessor encoder decoder
    do
        if [ -n "$GRAPHS_DIR" ]
        then
            cp $GRAPHS_DIR/$m/$g.nnef.tar dist/models/$m/
        else
            curl -fsSL $GRAPHS_URL/cohere-transcribe-2-$m-web/v1/$g.nnef.tar -o dist/models/$m/$g.nnef.tar
        fi
    done
done

commit=`git rev-parse HEAD`
version=`sed -n 's/^version = "\(.*\)"$/\1/p' $ROOT/api/rs/Cargo.toml`
dirty=false
git diff --quiet HEAD -- $ROOT || dirty=true
printf '{"version":"%s","commit":"%s","dirty":%s,"date":"%s"}\n' $version $commit $dirty `date -u +%Y-%m-%d` > dist/build.json
echo "dist/ ready: $(du -sh dist | cut -f1), commit ${commit%${commit#?????????}}$($dirty && echo +dirty)"
