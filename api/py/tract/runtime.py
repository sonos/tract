import json
from ctypes import *
from typing import Dict, List, Optional, Union # after ctypes so that Union is overriden
import numpy
from .runnable import Runnable
from .model import Model
from .bindings import TractError, check, lib

def runtime_for_name(name: str):
    """Look up a runtime by name and return a ``Runtime`` instance.

    Available runtimes depend on the build and the platform: ``"default"`` for
    CPU, ``"metal"`` on Apple Silicon Macs, ``"cuda"`` on systems with NVIDIA
    GPUs.
    """
    runtime = c_void_p()
    check(lib.tract_runtime_for_name(str(name).encode("utf-8"), byref(runtime)))
    return Runtime(runtime)

def _knob_value(value: Union[str, int, float, bool]) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)

def set_global_knob(name: str, value: Union[str, int, float, bool]) -> None:
    """
    Set knob ``name`` to ``value`` for the whole process.

    The environment variable of the same name and a deployment config (``TRACT_CONFIG``) still
    win over it, so a deployer can retune what the application chose. Set it before preparing any
    model: some knobs are read once. A name no knob carries, a value that does not parse as the
    knob's type, or a second value for a knob already set raises. For a knob that tunes one
    model, prefer :meth:`RunOptions.knob`. Knob names are not part of the stable API.
    """
    check(lib.tract_set_global_knob(str(name).encode("utf-8"), _knob_value(value).encode("utf-8")))

class RunOptions:
    """
    Options for :meth:`Runtime.prepare`.

    Mirrors ``RunOptions`` in the Rust API and serializes to the same JSON.

    .. code-block:: python

        # size GPU memory for sequences of 512, without fixing the input shape
        options = tract.RunOptions().memory_sizing_hint("S", 512)
        runnable = tract.runtime_for_name("metal").prepare(model, options)
    """

    def __init__(
        self,
        *,
        memory_sizing_hints: Optional[Dict[str, int]] = None,
        knobs: Optional[Dict[str, Union[str, int, float, bool]]] = None,
        threads: Optional[int] = None,
    ):
        self._memory_sizing_hints = dict(memory_sizing_hints) if memory_sizing_hints else {}
        self._knobs = {}
        for name, value in (knobs or {}).items():
            self.knob(name, value)
        self._threads = threads

    def memory_sizing_hint(self, name: str, value: int) -> "RunOptions":
        """
        Size memory for symbol ``name`` taking ``value``. Returns self for chaining.

        Hints only steer memory planning: inputs above or below them still run. ``name`` must be a
        symbol of the prepared model and ``value`` nonnegative.
        """
        self._memory_sizing_hints[name] = value
        return self

    def knob(self, name: str, value: Union[str, int, float, bool]) -> "RunOptions":
        """
        Set knob ``name`` to ``value`` while the model is prepared. Returns self for chaining.

        Only knobs read at that time are accepted: preparing fails on a name no knob carries, a
        knob that only takes a process-wide value, one read when the model is loaded, or a value
        that does not parse as the knob's type. Set a knob read at load with
        :func:`set_global_knob`. Knob names are not part of the stable API.
        """
        self._knobs[name] = _knob_value(value)
        return self

    def threads(self, threads: int) -> "RunOptions":
        """
        Let a run of the model use ``threads`` CPU threads. Returns self for chaining.

        The threads belong to the prepared model, and its concurrent runs share them. More than
        one takes a libtract built with the ``multithread`` feature. On a GPU runtime they only
        serve the operators left on the CPU.
        """
        self._threads = threads
        return self

    def to_json(self) -> str:
        """Serialize to the JSON the runtime expects."""
        options = {"memory_sizing_hints": self._memory_sizing_hints, "knobs": self._knobs}
        if self._threads is not None:
            options["threads"] = self._threads
        return json.dumps(options)

class Runtime:
    """
    A hardware/software backend that can execute a ``Model``.

    Calling ``Model.into_runnable()`` implicitly uses the default CPU runtime.
    To run on a GPU, obtain a ``Runtime`` via :func:`runtime_for_name` —
    ``"metal"`` on Apple Silicon Macs, ``"cuda"`` on NVIDIA systems — then
    call :meth:`prepare` to produce a ``Runnable`` optimized for that backend.
    """
    def __init__(self, ptr):
        self.ptr = ptr

    def __del__(self):
        check(lib.tract_runtime_release(byref(self.ptr)))

    def _valid(self):
        if self.ptr == None:
            raise TractError("invalid runtime (maybe already consumed ?)")
   
    def name(self) -> str:
        """Return the name of this Runtime."""
        self._valid()
        ptr = c_char_p()
        check(lib.tract_runtime_name(self.ptr, byref(ptr)))
        result = ptr.value.decode("utf-8")
        lib.tract_free_cstring(ptr)
        return result

    def prepare(self, model:Model, options: Union[RunOptions, str, None] = None) -> Runnable:
        """Prepare a model for execution on the Runtime.

        ``options`` is a :class:`RunOptions` or the JSON for one.

        NB: The passed model is invalidated by this call.
        """
        self._valid()
        runnable = c_void_p()
        if options is None:
            check(lib.tract_runtime_prepare(self.ptr, byref(model.ptr), byref(runnable)))
        else:
            if isinstance(options, RunOptions):
                options = options.to_json()
            check(lib.tract_runtime_prepare_with_options(
                self.ptr, byref(model.ptr), options.encode("utf-8"), byref(runnable)))
        model.ptr = None
        return Runnable(runnable)

    
