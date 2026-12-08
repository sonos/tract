#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# Constant bf16 weights against bf16 activations (output), the shape of a bf16 LLM projection,
# and against f32 activations (mixed).
CHECK="--allow-float-casts --input-from-npz io.npz --assert-output-bundle io.npz --approx close -q"
$TRACT_RUN model run $CHECK
$TRACT_RUN model -O run $CHECK

# Where the kernels exist, the weights stay bf16: bf16 activations run on the VDPBF16PS
# kernels, which store bf16 themselves, f32 ones on an f32 kernel through the bf16 panel
# extractor.
if [ "`uname -m`" = x86_64 ]
then
    $TRACT_RUN model -O dump --audit-json > dump.json
    if grep -qw avx512_bf16 /proc/cpuinfo 2>/dev/null
    then
        grep -q avx512bf16_mmm_f32 dump.json
        grep -q 'c_shape:5,96,BF16' dump.json
    fi
    if grep -qw avx2 /proc/cpuinfo 2>/dev/null
    then
        grep -q packed_32_bf16_to_f32 dump.json
    fi
    rm dump.json
fi

# arm64 bf16 kernels (BFDOT, SVE, SME, Apple AMX) store bf16 themselves too.
case "`uname -m`" in
    arm64|aarch64)
        if [ "`sysctl -n hw.optional.arm.FEAT_BF16 2>/dev/null`" = 1 ] \
            || grep -qw bf16 /proc/cpuinfo 2>/dev/null
        then
            $TRACT_RUN model -O dump --audit-json > dump.json
            grep -q 'c_shape:5,96,BF16' dump.json
            rm dump.json
        fi
        ;;
esac

for rt in $TRACT_RUNTIMES
do
    $TRACT_RUN model $rt run $CHECK
done
