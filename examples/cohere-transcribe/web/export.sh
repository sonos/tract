#!/bin/sh
# The graph tars the demo loads for one model, from ../export.py's export of it
# (CohereLabs/cohere-transcribe-2.0-nano as ../ci.sh makes it, in assets/model, or
# CohereLabs/cohere-transcribe-2.0) and its Hugging Face model.safetensors at the revision
# site/manifest.json pins:
#
#   ./export.sh <export dir> <model.safetensors> <out dir>
#
# export.py rewrites each archive so its weights are tract_core_named_weight references to the
# safetensors tensors; under 1 MB of them, which the safetensors file does not hold as such, stay
# in the tars.

set -e
EXPORT=`realpath $1`
ST=`realpath $2`
OUT=`realpath -m $3`
cd `dirname $0`
python3 export.py $ST $OUT $EXPORT/preprocessor.nnef.tgz $EXPORT/encoder.nnef.tgz $EXPORT/decoder.nnef.tgz
ls -l $OUT
