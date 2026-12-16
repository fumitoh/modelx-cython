"""The ``_has_`` flags of a compiled model are one byte each.

A cells that modelx-cython caches in a typed variable or in a C array has
a flag, or an array of flags, that says which of its values are filled.
The flag was ``bint``, which is a C ``int``, so the flags of an array of
``double`` took half as much memory as the values themselves.  It is
``unsigned char`` now.  The type is ``CY_FLAG_T`` in the ``.pxd`` file and
``CY_FLAG_T_P``, an attribute of the ``cython`` module, in the class of
the ``.py`` file.

The flags of a locked space are read and written through the two
accessors of ``_mx_sys.pxd``, which take a pointer to the same type.

``test_flag_size`` in ``test_samples.py`` compiles a model and measures
the flags.
"""
import os
import re
import subprocess
import sys

import cython

from modelx_cython.typedefs import CY_BOOL_T, CY_FLAG_T, CY_FLAG_T_P


SAMPLE = '''\
from FlagType_nomx import mx_model as m

for s in (m.S, m.L):
    s.one()
    for t in range(5):
        s.vec(t)
        s.big(t)
    for i in range(3):
        for j in range(4):
            s.mat(i, j)
    s.tag("a")
'''


def build_model(path, name="FlagType"):
    """Export a model that has a cells of each kind of cache.

    ``S`` is a plain space and ``L`` a locked one.  ``one`` has no
    parameter and is cached in a typed variable with one flag.  ``vec``,
    ``mat`` and ``big`` take integers and are cached in arrays, each with
    an array of flags of the same shape; the values of ``big`` are
    booleans.  ``tag`` takes a string and is cached in a dict, which needs
    no flag.
    """
    import modelx as mx

    m = mx.new_model(name)
    for space in ("S", "L"):
        s = m.new_space(space)
        s.new_cells("one", formula="lambda: 1.5")
        s.new_cells("vec", formula="lambda t: 0.5 * t")
        s.new_cells("mat", formula="lambda i, j: i + 10 * j")
        s.new_cells("big", formula="lambda t: t > 2")
        s.new_cells("tag", formula='lambda name: "<" + name + ">"')
    m.export(path / (name + "_nomx"), locked_spaces=["L"])
    m.close()
    (path / "sample.py").write_text(SAMPLE)


def class_text(src, cls):
    """The text of class ``cls`` in ``src``, up to the next class."""
    return src.split("class %s(" % cls)[1].split("\nclass ")[0].split(
        "\ncdef class ")[0]


def test_the_type():
    """One byte, in both spellings, and not the type of a boolean value."""
    assert CY_FLAG_T == "unsigned char"
    assert CY_FLAG_T_P == "uchar"
    assert hasattr(cython, CY_FLAG_T_P)
    assert CY_FLAG_T != CY_BOOL_T


def test_generated_declarations(tmp_path):
    """Every flag is declared with the type, in the ``.pxd`` and the ``.py``.

    The model is translated, not compiled, so that the test costs seconds.
    """
    build_model(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython",
         str(tmp_path / "FlagType_nomx"),
         "--sample", str(tmp_path / "sample.py"), "--no-spec",
         "--translate-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    out = tmp_path / "FlagType_nomx_cy"
    pxd = (out / "_mx_classes.pxd").read_text(encoding="utf-8")
    src = (out / "_mx_classes.py").read_text(encoding="utf-8")

    for cls in ("_c_S", "_c_L"):
        decl = class_text(pxd, cls)
        # a typed variable has one flag
        assert "    cdef double _v_one\n" in decl
        assert "    cdef unsigned char _has_one\n" in decl
        # an array has an array of flags of its shape
        assert "    cdef double[5] _v_vec\n" in decl
        assert "    cdef unsigned char[5] _has_vec\n" in decl
        assert "    cdef long long[3][4] _v_mat\n" in decl
        assert "    cdef unsigned char[3][4] _has_mat\n" in decl
        # boolean values keep their type; only the flags change
        assert "    cdef bint[5] _v_big\n" in decl
        assert "    cdef unsigned char[5] _has_big\n" in decl
        # a dict needs no flag
        assert "    cdef dict _v_tag\n" in decl
        assert "_has_tag" not in decl

        # the class of the .py file declares the same, in its own spelling
        body = class_text(src, cls).split("    def __init__(")[0]
        assert "    _has_one: _mx_cy.uchar\n" in body
        assert "    _has_vec: _mx_cy.uchar[5]\n" in body
        assert "    _has_mat: _mx_cy.uchar[3][4]\n" in body
        assert "    _v_big: _mx_cy.bint[5]\n" in body
        assert "    _has_big: _mx_cy.uchar[5]\n" in body
        assert "_has_tag" not in body

    # no flag of the package has another type
    flags = re.findall(r"^ *cdef (.+) _has_\w+$", pxd, re.M)
    assert len(flags) == 8
    assert all(re.fullmatch(re.escape(CY_FLAG_T) + r"(\[\d+\])*", f)
               for f in flags), flags
    flags = re.findall(r"^ *_has_\w+: (.+)$", src, re.M)
    assert len(flags) == 8
    assert all(re.fullmatch(r"_mx_cy\." + CY_FLAG_T_P + r"(\[\d+\])*", f)
               for f in flags), flags

    # the accessors of the flags of a locked space take a pointer to the
    # type, and on a free-threaded build they are the accessors of one byte
    sys_pxd = (out / "_mx_sys.pxd").read_text(encoding="utf-8")
    assert ('bint _mx_load_flag "__MX_LOAD_FLAG" (%s *p) noexcept nogil\n'
            % CY_FLAG_T) in sys_pxd
    assert ('void _mx_store_flag "__MX_STORE_FLAG" (%s *p, bint v) '
            'noexcept nogil\n' % CY_FLAG_T) in sys_pxd
    assert "_Py_atomic_load_uint8(" in sys_pxd
    assert "_Py_atomic_store_uint8(" in sys_pxd
    assert "_Py_atomic_load_int" not in sys_pxd
    assert "_Py_atomic_store_int" not in sys_pxd
    # the locked space goes through them, the plain one does not
    locked = class_text(src, "_c_L")
    assert "_mx_sys._mx_load_flag(_mx_cy.address(_self._has_one))" in locked
    assert ("_mx_sys._mx_load_flag(_mx_cy.address(_self._has_vec[t]))"
            in locked)
    assert ("_mx_sys._mx_store_flag(_mx_cy.address(_self._has_mat[i][j]), True)"
            in locked)
    assert "_mx_load_flag" not in class_text(src, "_c_S")
