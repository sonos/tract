#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

# Loaded lazily from the directory or from an uncompressed tar, the weights are read from their
# .dat when the model needs them, and give the outputs the eager load gives. A GPU runtime
# streams them to the device.
rm -f model.tar
tar cf model.tar graph.nnef w.dat b.dat
LAZY="--nnef-lazy-weights"
ASSERT="--input-from-bundle io.npz --assert-output-bundle io.npz --approx approximate -q"
$TRACT_RUN . run $ASSERT
for model in . model.tar
do
    for max in 0 65536
    do
        export TRACT_EAGER_WEIGHT_MAX_BYTES=$max
        $TRACT_RUN $model $LAZY run $ASSERT
        $TRACT_RUN $model $LAZY -O run $ASSERT

        for rt in $TRACT_RUNTIMES
        do
            $TRACT_RUN $model $rt $LAZY run $ASSERT
        done
    done
    unset TRACT_EAGER_WEIGHT_MAX_BYTES

    # The 128 KB weight stays known by its label, the bias, under the eager size, loads as usual,
    # and without the option neither is.
    $TRACT_RUN $model $LAZY dump -q --nnef-graph found
    grep -q 'tract_core_named_weight(label = "w"' found
    test `grep -c 'tract_core_named_weight(label = "b"' found` = 0
    $TRACT_RUN $model dump -q --nnef-graph found
    test `grep -c tract_core_named_weight found` = 0
done
rm -f model.tar found
