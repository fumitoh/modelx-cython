"""A module that names no memoryview type gets a function that names one.

Every module of a translated model sees the classes of all the others: its
``.pxd`` file cimports ``_mx_sys`` from the package, whose ``__init__.pxd``
cimports the classes of the model, and each module cimports the modules of
its child spaces.  So the C file of a module has the struct of a class that
caches an array in a memoryview, whether the module uses the class or not,
and that struct needs the C type of a memoryview, ``__Pyx_memviewslice``.

Cython declares the type in a module that names a memoryview itself.  A
module that names none should get it from the ``.pxd`` file that names
one, and a bug in Cython loses it on the way (seen in 3.0.12 to 3.3.2,
reported as https://github.com/cython/cython/issues/8330).
Cython keeps the ``.pxd`` files that it loads under the names by which
they are cimported, not under their full names, and ``from . cimport
_mx_classes`` in each ``__init__.pxd`` gives the files of all the modules
of a model the same name.  So each file replaces the one loaded before it,
and the C declarations that the replaced file needs are lost.  Only the
file loaded last is left, beside the module's own.  Where that file names
no memoryview, the C compiler stops::

    error: unknown type name '__Pyx_memviewslice'

Two shapes that did not build, with a default export:

* ``Data`` caches an array, and ``A`` has ``B`` below it, which has ``C``.
  The module of ``B`` loads that of ``C`` last, and stopped.  With ``A``
  and ``B`` alone the model built.
* ``Holder.Data`` caches an array, and ``A`` has ``B`` below it.  The module
  of the model and that of ``B`` name no memoryview, and neither got the
  type.

So the ``.pxd`` file of a module that names no memoryview type gets a
function that names one, in a model where another module has one.

The tests here translate and do not compile.  ``test_item_cap`` in
``test_samples.py`` compiles a model with the first shape: a space that
caches an array, and spaces three levels deep.
"""
import os
import subprocess
import sys

import pytest

from modelx_cython.consts import MX_MEMVIEW_DECL

HELPER = ("\ncdef inline bint _mx_memview_decl(const double[:] x) "
          "noexcept:\n    return True\n")


def translate(path, name, data_in, levels, by_element=True):
    """Export and translate a model, and return its ``.pxd`` files.

    ``data_in`` is the space that gets ``Data``, which caches an array, or
    ``None`` for a space of the model.  ``A`` has ``levels - 1`` spaces
    below it, one below the other.  With ``by_element``, ``Data.first``
    reads an element of the array, so the array is cached in a memoryview;
    without it ``Data.first`` passes the array on, and no class has one.
    """
    import numpy as np
    import modelx as mx

    m = mx.new_model(name)
    parent = m if data_in is None else m.new_space(data_in)
    data = parent.new_space("Data")
    data.np = np
    data.new_cells("curve", formula="lambda: np.array([1.0, 2.0, 3.0])")
    data.new_cells("first", formula=(
        "lambda: curve()[0]" if by_element else "lambda: np.sum(curve())"))
    space, calls = m.new_space("A"), ["m.A"]
    space.new_cells("val", formula="lambda: 1")
    for child in "BC"[:levels - 1]:
        space = space.new_space(child)
        space.new_cells("val", formula="lambda: 1")
        calls.append(calls[-1] + "." + child)
    m.export(path / (name + "_nomx"))
    m.close()

    data_path = "m.Data" if data_in is None else "m.%s.Data" % data_in
    (path / "sample.py").write_text(
        "from %s_nomx import mx_model as m\n" % name
        + "%s.curve(); %s.first()\n" % (data_path, data_path)
        + "".join(call + ".val()\n" for call in calls))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython", str(path / (name + "_nomx")),
         "--sample", str(path / "sample.py"), "--no-spec",
         "--translate-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    package = path / (name + "_nomx_cy")
    return {
        pxd.parent.relative_to(package).as_posix(): pxd.read_text(
            encoding="utf-8")
        for pxd in sorted(package.rglob("_mx_classes.pxd"))}


@pytest.mark.parametrize("data_in, levels, named_in", [
    # an array in a space of the model, and spaces three levels deep
    (None, 3, "."),
    # the same with two levels, which built before as well
    (None, 2, "."),
    # an array in a child space, and another space with a child space
    ("Holder", 2, "_m_Holder"),
])
def test_a_module_names_a_memoryview_type_where_the_model_has_one(
        tmp_path, data_in, levels, named_in):
    """In its ``.pxd`` file, unless it names one already."""
    assert MX_MEMVIEW_DECL == "_mx_memview_decl"
    pxds = translate(tmp_path, "MemView", data_in, levels)
    assert set(pxds) == {".", "_m_A", "_m_A/_m_B", "_m_Holder"} - (
        {"_m_A/_m_B"} if levels == 2 else set()) - (
        {"_m_Holder"} if data_in is None else set())

    # the module of Data caches the array in a memoryview
    assert "    cdef const double[:] _v_curve\n" in pxds[named_in]
    assert "_mx_memview_decl" not in pxds[named_in]
    # no other module names one, so each gets the function, once, at its
    # end: it builds then whichever .pxd file Cython is left with
    for module, pxd in pxds.items():
        if module == named_in:
            continue
        assert "[:" not in pxd.replace(HELPER, ""), module
        assert pxd.endswith(HELPER), module
        assert pxd.count("_mx_memview_decl") == 1, module


def test_a_model_without_a_memoryview_gets_no_such_function(tmp_path):
    """No module of it needs the type."""
    pxds = translate(tmp_path, "NoMemView", None, 3, by_element=False)
    assert set(pxds) == {".", "_m_A", "_m_A/_m_B"}
    for module, pxd in pxds.items():
        assert "[:" not in pxd, module
        assert "_mx_memview_decl" not in pxd, module
