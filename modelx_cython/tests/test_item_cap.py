"""A model that modelx exported with the cap code is translated.

modelx can generate, for each parameterized space that is not locked, the
code of a cap on its ItemSpaces: a run sets the cap with
``space._mx_set_item_cap(n)``, and each thread then holds no more than
``n`` ItemSpaces of the space, giving the object of the oldest one to the
next key.  The code is generated only when the ``Exporter`` is given
``use_item_cap``.

modelx-cython recognises such a class by the assignment of
``_self._mx_cap`` in its ``__init__``, and does two things for it:

* it declares the fields of the cap, in the ``.pxd`` file and in the class
  of the ``.py`` file (``CAP_FIELDS``);
* it writes ``_mx_clear``, which empties the caches of one object, for the
  caches of the compiled class.  The exported body assigns each cache as
  ``__init__`` does, which does not fit a C array or a typed variable.

The rest of the cap code is compiled as modelx exported it, and the class
of the handles that a capped space returns stays a plain Python class.

The tests here translate and do not compile, so they cost seconds.
``test_item_cap`` and ``test_basicterm_sc_item_cap`` in ``test_samples.py``
compile a capped model and run it.
"""
import ast
import inspect
import os
import subprocess
import sys

import pytest

from modelx_cython.consts import (
    MX_CAP, MX_GEN, MX_IN_USE, MX_TLS, MX_ORDER, MX_CLEAR, MX_ITEMSPACES)
from modelx_cython.parser import ModuleVisitor
from modelx_cython.typedefs import CAP_FIELDS


def export_has_item_cap():
    """Whether modelx is new enough to export the cap code"""
    from modelx.export.exporter import Exporter
    return "use_item_cap" in inspect.signature(Exporter.__init__).parameters


pytestmark = pytest.mark.skipif(
    not export_has_item_cap(),
    reason="the Exporter of modelx has no use_item_cap parameter")


CALLS = '''\
for i in range(1, 4):
    p = m.P[i]
    p.one(); p.text()
    for t in range(5):
        p.vec(t)
    for t in range(3):
        for u in range(4):
            p.mat(t, u)
    p.tag("a"); p.raw(2)
m.Q[1].val(); m.Q[2, 3].val()
m.Flat.one()
m.L[3].val()
'''

CAPS = '''\
m.P._mx_set_item_cap(2)
m.Q._mx_set_item_cap(1)
'''


def build_model(path):
    """Export one model with the cap code and without it.

    ``P[i]`` and ``Q[a, b]`` get the cap code.  ``P`` has a cells for each
    kind of cache: ``one`` and ``text`` have no parameter, and are a C
    double and a str; ``vec`` and ``mat`` take integers and are cached in
    C arrays; ``tag`` takes a string and is cached in a dict; ``raw`` has
    no cache; and the sample calls neither ``idle`` nor ``idle_at``, so
    they have no types.  ``Flat`` has no parameters and ``L[x]`` is locked,
    so neither gets the cap code.
    """
    import modelx as mx
    from modelx.export.exporter import Exporter

    m = mx.new_model("Cap")
    p = m.new_space("P", formula="lambda i: None")
    p.new_cells("one", formula="lambda: 1.5 * i")
    p.new_cells("text", formula='lambda: "<%d>" % i')
    p.new_cells("vec", formula="lambda t: 0.5 * t * i")
    p.new_cells("mat", formula="lambda t, u: t + 10 * u + i")
    p.new_cells("tag", formula="lambda name: name + str(i)")
    p.new_cells("raw", formula="lambda t: t * i")
    p.raw.is_cached = False
    p.new_cells("idle", formula="lambda: 2 * i")
    p.new_cells("idle_at", formula="lambda t: 2 * i + t")
    q = m.new_space("Q", formula="lambda a, b=2: None")
    q.new_cells("val", formula="lambda: a * b")
    m.new_space("Flat").new_cells("one", formula="lambda: 1")
    m.new_space("L", formula="lambda x: None").new_cells(
        "val", formula="lambda: 2 * x")
    Exporter(m, path / "Cap_nomx",
             use_item_cap=True, locked_spaces=["L"]).export()
    Exporter(m, path / "Plain_nomx", locked_spaces=["L"]).export()
    m.close()
    (path / "sample.py").write_text(
        "from Cap_nomx import mx_model as m\n" + CALLS)
    (path / "sample_capped.py").write_text(
        "from Cap_nomx import mx_model as m\n" + CAPS + CALLS)
    (path / "sample_plain.py").write_text(
        "from Plain_nomx import mx_model as m\n" + CALLS)


def translate(path, package, sample):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython", str(path / package),
         "--sample", str(path / sample), "--no-spec", "--translate-only"],
        env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="module")
def work_dir(tmp_path_factory):
    """Both exports, translated.

    ``Cap_nomx_cy`` is translated with the sample that sets caps, and
    ``Cap_nomx_cy_BAK1``, which mx2cy keeps of the run before, with the
    sample that sets none.
    """
    path = tmp_path_factory.mktemp("item_cap")
    build_model(path)
    translate(path, "Cap_nomx", "sample.py")
    translate(path, "Cap_nomx", "sample_capped.py")
    translate(path, "Plain_nomx", "sample_plain.py")
    return path


def read(path):
    return path.read_text(encoding="utf-8")


def class_text(src, cls):
    """The text of class ``cls`` in ``src``, up to the next class."""
    return src.split("class %s(" % cls)[1].split("\nclass ")[0].split(
        "\ncdef class ")[0].split("\n# What ")[0]


def classes(src):
    """The classes of a module, by name."""
    return {node.name: node for node in ast.parse(src).body
            if isinstance(node, ast.ClassDef)}


def method(class_node, name):
    return next(node for node in class_node.body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def test_capped_classes_are_recognised(work_dir):
    """By the assignment of ``_mx_cap``, as a locked one is by its lock."""
    visitor = ModuleVisitor(
        module="Cap_nomx._mx_classes",
        source=read(work_dir / "Cap_nomx" / "_mx_classes.py"))
    assert visitor.capped_classes == {"_c_P", "_c_Q"}
    assert visitor.locked_classes == {"_c_L"}
    # the fields are not taken for child spaces, and the handle classes
    # are not taken for spaces
    assert visitor.spaces == {}
    assert set(visitor.classes) == {"_c_P", "_c_Q", "_c_Flat", "_c_L"}
    assert set(visitor.cells_info["_c_P"]) == {
        "one", "text", "vec", "mat", "tag", "raw", "idle", "idle_at",
        "__call__"}

    plain = ModuleVisitor(
        module="Plain_nomx._mx_classes",
        source=read(work_dir / "Plain_nomx" / "_mx_classes.py"))
    assert plain.capped_classes == set()
    assert plain.locked_classes == {"_c_L"}


def test_the_fields_of_the_cap():
    assert [field[0] for field in CAP_FIELDS] == [
        MX_GEN, MX_IN_USE, MX_CAP, MX_TLS, MX_ORDER] == [
        "_mx_gen", "_mx_in_use", "_mx_cap", "_mx_tls", "_mx_order"]


def test_fields_are_declared(work_dir):
    """In the ``.pxd`` file and in the class, for a capped class only."""
    pxd = read(work_dir / "Cap_nomx_cy" / "_mx_classes.pxd")
    src = read(work_dir / "Cap_nomx_cy" / "_mx_classes.py")
    declared = (
        "    cdef public long long _mx_gen\n"
        "    cdef public bint _mx_in_use\n"
        "    cdef readonly long long _mx_cap\n"
        "    cdef object _mx_tls\n"
        "    cdef tuple _mx_order\n")
    annotated = (
        "    _mx_gen: _mx_cy.longlong\n"
        "    _mx_in_use: _mx_cy.bint\n"
        "    _mx_cap: _mx_cy.longlong\n"
        "    _mx_tls: object\n"
        "    _mx_order: tuple\n")
    for cls in ("_c_P", "_c_Q"):
        assert declared in class_text(pxd, cls)
        assert annotated in class_text(src, cls).split("    def __init__(")[0]
    for cls in ("_c_Flat", "_c_L"):
        for name, _, _, _ in CAP_FIELDS:
            assert name not in class_text(pxd, cls)
            assert name not in class_text(src, cls)
    # after the caches, before the parameters and the references
    decl = class_text(pxd, "_c_P")
    assert (decl.index("_has_one") < decl.index(declared)
            < decl.index("cdef public long long i\n"))

    # every field that __init__ of a capped class assigns is declared, by
    # the class or by its base in _mx_sys.pxd.  modelx-cython has to follow
    # when modelx gives the cap code another field
    sys_pxd = read(work_dir / "Cap_nomx_cy" / "_mx_sys.pxd")
    for cls in ("_c_P", "_c_Q"):
        init = method(classes(src)[cls], "__init__")
        assigned = {
            node.targets[0].attr for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Attribute)}
        assert {"_mx_gen", "_mx_in_use", "_mx_cap", "_mx_tls",
                "_mx_order", "_mx_itemspaces"} <= assigned
        for name in assigned:
            assert (" %s\n" % name in class_text(pxd, cls)
                    or " %s\n" % name in sys_pxd), (cls, name)


def test_clear_is_written_for_the_compiled_caches(work_dir):
    """Each cache is emptied in the way that fits it, and no other."""
    exported = read(work_dir / "Cap_nomx" / "_mx_classes.py")
    src = read(work_dir / "Cap_nomx_cy" / "_mx_classes.py")

    # as modelx exported it: the statements of __init__
    body = class_text(exported, "_c_P").split(
        "    def _mx_clear(_self):\n")[1].split("\n\n")[0]
    assert body == (
        "        _self._mx_gen += 1\n"
        "        _self._v_one = None\n"
        "        _self._has_one = False\n"
        "        _self._v_text = None\n"
        "        _self._has_text = False\n"
        "        _self._v_vec = {}\n"
        "        _self._v_mat = {}\n"
        "        _self._v_tag = {}\n"
        "        _self._v_idle = None\n"
        "        _self._has_idle = False\n"
        "        _self._v_idle_at = {}")

    body = class_text(src, "_c_P").split(
        "    def _mx_clear(_self):\n")[1].split("\n\n")[0]
    assert body == (
        # the generation, as exported
        "        _self._mx_gen += 1\n"
        # a C number: the flag
        "        _self._has_one = False\n"
        # a str: the flag, and the value is dropped
        "        _self._has_text = False\n"
        "        _self._v_text = None\n"
        # C arrays: the flags, in one go
        "        _mx_sys._mx_clear_flags("
        "_self._has_vec, _mx_cy.sizeof(_self._has_vec))\n"
        "        _mx_sys._mx_clear_flags("
        "_self._has_mat, _mx_cy.sizeof(_self._has_mat))\n"
        # a dict: dropped, and made again at the next call
        "        _self._v_tag = None\n"
        # no types: an object and a dict.  Nothing for raw, which has no cache
        "        _self._has_idle = False\n"
        "        _self._v_idle = None\n"
        "        _self._v_idle_at = None")

    body = class_text(src, "_c_Q").split(
        "    def _mx_clear(_self):\n")[1].split("\n\n")[0]
    assert body == (
        "        _self._mx_gen += 1\n"
        "        _self._has_val = False")

    # the dict that is dropped is made again by the cells
    assert "if _self._v_tag is None:\n            _self._v_tag = {}" in (
        class_text(src, "_c_P"))
    # __init__ assigns no cache, as for any class
    init = class_text(src, "_c_P").split("    def __init__(")[1].split(
        "    def ")[0]
    assert "_self._v_" not in init and "_self._has_" not in init
    assert "_self._mx_order = (0,)" in init


def test_the_rest_of_the_cap_code_is_as_exported(work_dir):
    """Method by method, and the class of the handles as a whole."""
    exported = classes(read(work_dir / "Cap_nomx" / "_mx_classes.py"))
    translated = classes(read(work_dir / "Cap_nomx_cy" / "_mx_classes.py"))
    assert set(exported) == set(translated) == {
        "_c_P", "_c_Q", "_c_Flat", "_c_L", "_h_P", "_h_Q"}

    as_exported = ["_mx_new_item", "_mx_item_cap", "_mx_set_item_cap",
                   "_mx_item_order", "_mx_set_item_order", "_mx_clear_items",
                   "__getitem__", "__delitem__", "_mx_copy_params",
                   "_mx_assign_params"]
    for cls in ("_c_P", "_c_Q"):
        for name in as_exported:
            assert ast.dump(method(translated[cls], name)) == ast.dump(
                method(exported[cls], name)), (cls, name)
        # __call__ gets the types of its parameters, and nothing else
        assert [ast.dump(stmt) for stmt in
                method(translated[cls], "__call__").body] == [
            ast.dump(stmt) for stmt in method(exported[cls], "__call__").body]
        # _mx_clear is the one that is written anew
        assert ast.dump(method(translated[cls], MX_CLEAR)) != ast.dump(
            method(exported[cls], MX_CLEAR))

    # the class of the handles: a plain Python class, with its slots
    for cls in ("_h_P", "_h_Q"):
        assert ast.dump(translated[cls]) == ast.dump(exported[cls])
        assert not translated[cls].decorator_list
        assert "__slots__" in ast.unparse(translated[cls])
    for cls in ("_c_P", "_c_Q", "_c_Flat", "_c_L"):
        assert ast.unparse(translated[cls].decorator_list[0]) == (
            "_mx_cy.cclass")
        assert "__slots__" not in ast.unparse(translated[cls])
    # and it is in no .pxd file
    pxd = read(work_dir / "Cap_nomx_cy" / "_mx_classes.pxd")
    assert "_h_P" not in pxd and "_h_Q" not in pxd


def test_mx_sys_pxd(work_dir):
    """What the compiled cap code needs of the hand-written declarations."""
    sys_pxd = read(work_dir / "Cap_nomx_cy" / "_mx_sys.pxd")
    assert "from libc.string cimport memset as _mx_c_memset\n" in sys_pxd
    assert ("cdef inline void _mx_clear_flags(void *flags, size_t size) "
            "noexcept nogil:\n") in sys_pxd
    assert "    _mx_c_memset(flags, 0, size)\n" in sys_pxd
    # the cap code empties the dict of an object through an untyped variable
    assert "    cdef public dict %s\n" % MX_ITEMSPACES in sys_pxd
    # the same file whatever the export
    assert sys_pxd == read(work_dir / "Plain_nomx_cy" / "_mx_sys.pxd")


def test_spaces_without_the_cap_code_are_as_before(work_dir):
    """The same text as in the translation of the export without it."""
    for name in ("_mx_classes.py", "_mx_classes.pxd"):
        capped = read(work_dir / "Cap_nomx_cy" / name).replace(
            "Cap_nomx_cy", "Plain_nomx_cy")
        plain = read(work_dir / "Plain_nomx_cy" / name)
        for cls in ("_c_Flat", "_c_L"):
            assert class_text(capped, cls) == class_text(plain, cls)
        # and no export without the cap code gets any of it
        for word in ("_mx_gen", "_mx_in_use", "_mx_cap", "_mx_tls",
                     "_mx_order", "_mx_clear", "_h_P"):
            assert word not in plain, (name, word)


def test_a_sample_that_sets_a_cap(work_dir):
    """It gives the translation that the sample without a cap gives.

    Under a cap a space keeps its ItemSpaces for the thread, not in its
    dictionary, which is where mx2cy read the arguments of a space from.
    """
    for name in ("_mx_classes.py", "_mx_classes.pxd"):
        assert read(work_dir / "Cap_nomx_cy" / name) == read(
            work_dir / "Cap_nomx_cy_BAK1" / name)
    pxd = read(work_dir / "Cap_nomx_cy" / "_mx_classes.pxd")
    assert "    cdef public long long i\n" in class_text(pxd, "_c_P")
    decl = class_text(pxd, "_c_Q")
    assert "    cdef public long long a\n" in decl
    assert "    cdef public long long b\n" in decl
