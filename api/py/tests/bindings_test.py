import re
from pathlib import Path

import numpy
import pytest
import tract
from tract.bindings import lib


def test_every_called_symbol_is_exported():
    package = Path(tract.__file__).parent
    called = set()
    for source in package.glob("*.py"):
        called.update(re.findall(r"\blib\.(tract_\w+)", source.read_text()))
    assert called
    missing = sorted(name for name in called if not hasattr(lib, name))
    assert missing == []


def test_zero_divisor_is_a_parse_error(tmp_path):
    (tmp_path / "graph.nnef").write_text(
        "version 1.0;\ngraph copy(x) -> (y) { x = external<scalar>(shape = [1]); y = copy(x); }\n"
    )
    model = tract.nnef().load(tmp_path)
    with pytest.raises(tract.TractError, match="Failed to parse") as error:
        model.parse_fact("1/0,f32")
    assert "panicked" not in str(error.value)


def test_runnable_serves_after_a_failed_run(tmp_path):
    (tmp_path / "graph.nnef").write_text(
        """version 1.0;
extension tract_registry tract_core;
graph divide(a, b) -> (y) {
  a = tract_core_external(shape = [2], datum_type = "i64");
  b = tract_core_external(shape = [2], datum_type = "i64");
  y = div(a, b);
}
"""
    )
    runnable = tract.nnef().load(tmp_path).into_runnable()
    a = numpy.array([6, 8])
    for _ in range(3):
        with pytest.raises(tract.TractError, match="Division by zero") as error:
            runnable.run([a, numpy.array([2, 0])])
        assert "panicked" not in str(error.value)
        [y] = runnable.run([a, numpy.array([2, 4])])
        assert y.to_numpy().tolist() == [3, 2]
