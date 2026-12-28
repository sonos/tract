import numpy
import pytest
import tract

GRAPH = """version 1.0;
extension tract_symbol T;
graph arithmetic(x) -> (y) {
  x = external<scalar>(shape = [T]);
  squared = mul(x, x);
  y = add(squared, x);
}
"""


def model(tmp_path):
    (tmp_path / "graph.nnef").write_text(GRAPH)
    return tract.nnef().load(tmp_path)


@pytest.mark.parametrize(
    "name,value",
    [
        ("TRACT_NO_SUCH_KNOB", 1),
        ("TRACT_KEPT_PACK_BYTES", 0),
        ("TRACT_EAGER_WEIGHT_MAX_BYTES", 0),
        ("TRACT_DISABLE_DIRECT_SPATIAL", "maybe"),
    ],
)
def test_run_options_refuse_bad_knobs(tmp_path, name, value):
    options = tract.RunOptions().knob(name, value)
    with pytest.raises(tract.TractError):
        tract.runtime_for_name("default").prepare(model(tmp_path), options)


def test_set_global_knob():
    tract.set_global_knob("TRACT_KEPT_PACK_BYTES", 64 << 20)
    tract.set_global_knob("TRACT_KEPT_PACK_BYTES", 64 << 20)
    for name, value in [
        ("TRACT_KEPT_PACK_BYTES", 1),
        ("TRACT_KEPT_PACK_BYTES", "many"),
        ("TRACT_NO_SUCH_KNOB", 1),
    ]:
        with pytest.raises(tract.TractError):
            tract.set_global_knob(name, value)


def test_run_options_threads(tmp_path):
    runtime = tract.runtime_for_name("default")
    runnable = runtime.prepare(model(tmp_path), tract.RunOptions(threads=1))
    output = runnable.run([numpy.full(3, 0.5, dtype=numpy.float32)])[0].to_numpy()
    assert numpy.allclose(output, numpy.full(3, 0.75))
    with pytest.raises(tract.TractError):
        runtime.prepare(model(tmp_path), tract.RunOptions().threads(0))


def test_run_options_knobs(tmp_path):
    options = tract.RunOptions(knobs={"TRACT_DISABLE_DIRECT_SPATIAL": True})
    runnable = tract.runtime_for_name("default").prepare(model(tmp_path), options)
    output = runnable.run([numpy.full(3, 0.5, dtype=numpy.float32)])[0].to_numpy()
    assert numpy.allclose(output, numpy.full(3, 0.75))
