"""A model that modelx exported with the cap code is translated.

modelx can generate, for each parameterized space that is not locked, the
code of a cap on its ItemSpaces: a run sets the cap with
``space._mx_set_item_cap(n)``, and each thread then holds no more than
``n`` ItemSpaces of the space, giving the object of the oldest one to the
next key.  The code is generated only when the ``Exporter`` is given
``use_item_cap``.

modelx-cython recognises such a class by the assignment of
``_self._mx_cap`` in its ``__init__``, and does four things for it:

* it declares the fields of the cap, in the ``.pxd`` file and in the class
  of the ``.py`` file (``CAP_FIELDS``);
* it writes ``_mx_clear``, which empties the caches of one object, for the
  caches of the compiled class.  The exported body assigns each cache as
  ``__init__`` does, which does not fit a C array or a typed variable;
* it declares the local variables of ``__call__``, the path of every
  request for an ItemSpace, with C types, and those of
  ``_mx_clear_items``;
* it makes the class of the handles that the space returns under a cap an
  extension class, whose field for the object of the ItemSpace has the
  space class for its type, and gives it a property for each name that a
  handle reads from the object.

The rest of the cap code is compiled as modelx exported it.
``_mx_sys.pxd`` declares what a thread holds of a capped space, the class
``ThreadItems`` of ``_mx_sys.py``, an extension class.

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
    MX_CAP, MX_GEN, MX_IN_USE, MX_TLS, MX_ORDER, MX_CLEAR, MX_ITEMSPACES,
    MX_ROOT, MX_THREAD_ITEMS_CLS, MX_ITEMS, MX_WAY, MX_KEY, MX_LAST,
    MX_HANDLE, MX_CLEAR_ITEMS, MX_STALE, HANDLE_PREF, HANDLE_FORWARDED)
from modelx_cython.parser import ModuleVisitor
from modelx_cython.typedefs import CAP_FIELDS, HANDLE_FIELDS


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
m.S["a"].val(); m.S["b"].val()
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

    ``S[name]`` takes a string, and the sample asks for no ItemSpace of
    ``U[n]``, so its parameter has no type.  ``scale`` is a reference of
    the model, which every space has.
    """
    import modelx as mx
    from modelx.export.exporter import Exporter

    m = mx.new_model("Cap")
    m.scale = 3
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
    m.new_space("S", formula="lambda name: None").new_cells(
        "val", formula="lambda: name + name")
    m.new_space("U", formula="lambda n: None").new_cells(
        "val", formula="lambda: n + 100")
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
    assert visitor.capped_classes == {"_c_P", "_c_Q", "_c_S", "_c_U"}
    assert visitor.handle_classes == {"_h_P", "_h_Q", "_h_S", "_h_U"}
    assert visitor.locked_classes == {"_c_L"}
    # the fields are not taken for child spaces, and the handle classes
    # are not taken for spaces
    assert visitor.spaces == {}
    assert set(visitor.classes) == {
        "_c_P", "_c_Q", "_c_S", "_c_U", "_c_Flat", "_c_L"}
    assert set(visitor.cells_info["_c_P"]) == {
        "one", "text", "vec", "mat", "tag", "raw", "idle", "idle_at",
        "__call__"}

    plain = ModuleVisitor(
        module="Plain_nomx._mx_classes",
        source=read(work_dir / "Plain_nomx" / "_mx_classes.py"))
    assert plain.capped_classes == set()
    assert plain.handle_classes == set()
    assert plain.locked_classes == {"_c_L"}


def test_the_fields_of_the_cap():
    assert [field[0] for field in CAP_FIELDS] == [
        MX_GEN, MX_IN_USE, MX_CAP, MX_TLS, MX_ORDER] == [
        "_mx_gen", "_mx_in_use", "_mx_cap", "_mx_tls", "_mx_order"]
    # those of a handle, as modelx lists them in its __slots__
    assert [field[0] for field in HANDLE_FIELDS] == [
        MX_ROOT, MX_GEN, MX_KEY] == ["_mx_root", "_mx_gen", "_mx_key"]


def test_fields_are_declared(work_dir):
    """In the ``.pxd`` file and in the class, for a capped class only."""
    pxd = read(work_dir / "Cap_nomx_cy" / "_mx_classes.pxd")
    src = read(work_dir / "Cap_nomx_cy" / "_mx_classes.py")
    # a script reads whether an object is in use and what the cap is, and
    # sets neither.  The generation is read by the compiled code only
    declared = (
        "    cdef long long _mx_gen\n"
        "    cdef readonly bint _mx_in_use\n"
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
        "_c_P", "_c_Q", "_c_S", "_c_U", "_c_Flat", "_c_L",
        "_h_P", "_h_Q", "_h_S", "_h_U"}

    as_exported = ["_mx_new_item", "_mx_item_cap", "_mx_set_item_cap",
                   "_mx_item_order", "_mx_set_item_order",
                   "__getitem__", "__delitem__", "_mx_copy_params",
                   "_mx_assign_params"]
    for cls in ("_c_P", "_c_Q", "_c_S", "_c_U"):
        for name in as_exported:
            assert ast.dump(method(translated[cls], name)) == ast.dump(
                method(exported[cls], name)), (cls, name)
        # __call__ gets the types of its parameters and of its local
        # variables, which are declared at its top, and nothing else.
        # _mx_clear_items gets declarations too
        for name in ("__call__", MX_CLEAR_ITEMS):
            body = [stmt for stmt in method(translated[cls], name).body
                    if not is_declaration(stmt)]
            assert [ast.dump(stmt) for stmt in body] == [
                ast.dump(stmt) for stmt in method(exported[cls], name).body]
        # _mx_clear is the one that is written anew
        assert ast.dump(method(translated[cls], MX_CLEAR)) != ast.dump(
            method(exported[cls], MX_CLEAR))

    for cls in ("_c_P", "_c_Q", "_c_S", "_c_U", "_c_Flat", "_c_L"):
        assert ast.unparse(translated[cls].decorator_list[0]) == (
            "_mx_cy.cclass")
        assert "__slots__" not in ast.unparse(translated[cls])


def is_declaration(stmt):
    """Whether ``stmt`` declares a variable and gives it no value."""
    return isinstance(stmt, ast.AnnAssign) and stmt.value is None


def declared_locals(class_node, name="__call__"):
    """The variables that the method ``name`` declares at its top, with
    their types, in the order of the declarations."""
    body = method(class_node, name).body
    count = next(n for n, stmt in enumerate(body) if not is_declaration(stmt))
    # no declaration further down
    assert not any(isinstance(node, ast.AnnAssign)
                   for stmt in body[count:] for node in ast.walk(stmt))
    return {stmt.target.id: ast.unparse(stmt.annotation)
            for stmt in body[:count]}


def test_the_locals_of_call_are_declared(work_dir):
    """With C types, by what the space takes for its key."""
    exported = classes(read(work_dir / "Cap_nomx" / "_mx_classes.py"))
    translated = classes(read(work_dir / "Cap_nomx_cy" / "_mx_classes.py"))
    assert (MX_CAP, MX_ITEMS, MX_ROOT, MX_WAY, MX_KEY, MX_LAST) == (
        "_mx_cap", "_mx_items", "_mx_root", "_mx_way", "_mx_key", "_mx_last")
    assert MX_THREAD_ITEMS_CLS == "ThreadItems"

    assert (MX_HANDLE, MX_CLEAR_ITEMS) == ("_mx_handle", "_mx_clear_items")

    def common(cls):
        return {"_mx_cap": "_mx_cy.longlong",
                "_mx_items": "_mx_sys.ThreadItems",
                "_mx_root": cls,
                "_mx_handle": cls.replace("_c_", "_h_")}

    # one parameter that is a C integer: the ordering check on C integers
    assert declared_locals(translated["_c_P"]) == dict(
        common("_c_P"), _mx_way="_mx_cy.int",
        _mx_key="_mx_cy.longlong", _mx_last="_mx_cy.longlong")
    assert ast.unparse(method(translated["_c_P"], "__call__").args) == (
        "_self, i: _mx_cy.longlong")
    # one parameter that is a string: the key stays a Python object
    assert declared_locals(translated["_c_S"]) == dict(
        common("_c_S"), _mx_way="_mx_cy.int")
    assert ast.unparse(method(translated["_c_S"], "__call__").args) == (
        "_self, name: str")
    # one parameter that the sample gave no type: the same
    assert declared_locals(translated["_c_U"]) == dict(
        common("_c_U"), _mx_way="_mx_cy.int")
    assert ast.unparse(method(translated["_c_U"], "__call__").args) == (
        "_self, n")
    # several parameters: the key is a tuple, and the ordering check is a
    # function of _mx_sys, which gives a list for the directions
    assert declared_locals(translated["_c_Q"]) == common("_c_Q")
    assert ast.unparse(method(translated["_c_Q"], "__call__").args) == (
        "_self, a: _mx_cy.longlong, b: _mx_cy.longlong=2")

    # a class without the cap code gets none
    for cls in ("_c_L",):
        assert declared_locals(translated[cls]) == {}

    # _mx_clear_items walks the handles that the thread holds: with their
    # class for its variable, it reads the fields of each object in C
    for cls in ("_c_P", "_c_Q", "_c_S", "_c_U"):
        assert declared_locals(translated[cls], MX_CLEAR_ITEMS) == {
            "_mx_items": "_mx_sys.ThreadItems",
            "_mx_handle": cls.replace("_c_", "_h_")}
        assigned = {
            node.id for node in ast.walk(method(exported[cls], MX_CLEAR_ITEMS))
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        assert {"_mx_items", "_mx_handle"} <= assigned, cls

    # every variable that is declared is one that the exported body
    # assigns.  modelx-cython has to follow when modelx renames one
    for cls in ("_c_P", "_c_Q", "_c_S", "_c_U"):
        assigned = {
            target.id
            for node in ast.walk(method(exported[cls], "__call__"))
            if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name)}
        assert set(declared_locals(translated[cls])) <= assigned, cls
        # the object: from the dict of the space, from the handle of the
        # oldest one, and from the method that makes a new one
        assert "_mx_root" in assigned and "_mx_items" in assigned
    # the direction is a number in the form for one parameter only
    one = ast.unparse(method(exported["_c_P"], "__call__"))
    several = ast.unparse(method(exported["_c_Q"], "__call__"))
    assert "_mx_way = 0\n" in one and "_mx_last = next(reversed(" in one
    assert "_mx_way = _mx_sys.check_item_order(" in several
    assert "_mx_last" not in several


def test_the_handles_are_an_extension_class(work_dir):
    """With the space class for the type of the object, and a property
    for each name that a handle reads from it."""
    exported = classes(read(work_dir / "Cap_nomx" / "_mx_classes.py"))
    translated = classes(read(work_dir / "Cap_nomx_cy" / "_mx_classes.py"))
    pxd = read(work_dir / "Cap_nomx_cy" / "_mx_classes.pxd")
    assert (HANDLE_PREF, MX_STALE) == ("_h_", "_mx_stale")
    assert HANDLE_FORWARDED == ("_parent", "_model", "_name")

    # the names of the object, beside those of modelx: the reference of
    # the model, and the parameters that the sample gave
    forwarded = {"_h_P": ["scale", "i"], "_h_Q": ["scale", "a", "b"],
                 "_h_S": ["scale", "name"], "_h_U": ["scale"]}
    assert set(forwarded) == {
        name for name in set(exported) | set(translated)
        if name.startswith("_h_")}

    for handle, names in forwarded.items():
        cls = handle.replace("_h_", "_c_")
        old, new = exported[handle], translated[handle]

        # as exported: a plain class with its slots
        assert not old.decorator_list
        assert ast.unparse(old.body[0]) == (
            "__slots__ = ('_mx_root', '_mx_gen', '_mx_key')")
        # translated: an extension class, with the fields declared
        assert [ast.unparse(node) for node in new.decorator_list] == [
            "_mx_cy.cclass"]
        assert "__slots__" not in ast.unparse(new)
        assert [ast.unparse(stmt) for stmt in new.body[:3]] == [
            "_mx_root: %s" % cls, "_mx_gen: _mx_cy.longlong",
            "_mx_key: object"]
        assert ("cdef class %s:\n\n"
                "    cdef readonly %s _mx_root\n"
                "    cdef long long _mx_gen\n"
                "    cdef object _mx_key\n" % (handle, cls)) in pxd
        # after the space class, which is the type of a field
        assert pxd.index("cdef class %s(" % cls) < pxd.index(
            "cdef class %s:" % handle)

        # the methods and the two properties of modelx stay as exported,
        # but for the type of the object that __init__ is given
        old_members = old.body[1:]
        new_members = new.body[3:3 + len(old_members)]
        assert [node.name for node in new_members] == [
            node.name for node in old_members]
        for was, now in zip(old_members, new_members):
            if was.name == "__init__":
                assert ast.unparse(was.args) == "_self, root, key"
                assert ast.unparse(now.args) == "_self, root: %s, key" % cls
                assert [ast.dump(stmt) for stmt in now.body] == [
                    ast.dump(stmt) for stmt in was.body]
            else:
                assert ast.dump(now) == ast.dump(was), (handle, was.name)
        assert {"_mx_stale", "__getattr__", "_space", "_cells"} <= {
            node.name for node in new_members}

        # then a property for each name that a handle reads from the object
        added = new.body[3 + len(old_members):]
        assert [node.name for node in added] == [
            "_parent", "_model", "_name"] + names
        for node in added:
            assert ast.unparse(node) == (
                "@property\n"
                "def %s(_self):\n"
                "    if _self._mx_root._mx_gen != _self._mx_gen:\n"
                "        raise _self._mx_stale()\n"
                "    return _self._mx_root.%s" % (node.name, node.name))
            # a public field of the object, in its class or in its base
            assert (" %s\n" % node.name in class_text(pxd, cls)
                    or node.name in HANDLE_FORWARDED)
        # the check of each is the one that modelx writes for _space
        space = next(node for node in old_members if node.name == "_space")
        assert ast.unparse(space.body[0]) == ast.unparse(added[0].body[0])

    # a space without the cap code has no such class
    for cls in ("_c_Flat", "_c_L"):
        assert cls.replace("_c_", "_h_") not in translated
        assert "cdef class %s:" % cls.replace("_c_", "_h_") not in pxd


def test_mx_sys_pxd(work_dir):
    """What the compiled cap code needs of the hand-written declarations."""
    sys_pxd = read(work_dir / "Cap_nomx_cy" / "_mx_sys.pxd")
    assert "from libc.string cimport memset as _mx_c_memset\n" in sys_pxd
    assert ("cdef inline void _mx_clear_flags(void *flags, size_t size) "
            "noexcept nogil:\n") in sys_pxd
    assert "    _mx_c_memset(flags, 0, size)\n" in sys_pxd
    # the dict of a space is no more public than without the cap code: the
    # cap code reaches it through a variable of the class
    assert "    cdef dict %s\n" % MX_ITEMSPACES in sys_pxd
    assert "public dict %s" % MX_ITEMSPACES not in sys_pxd
    # what a thread holds of a capped space, an extension class, and the
    # function that gives the thread its own, a C function
    record = sys_pxd.split("cdef class %s:\n" % MX_THREAD_ITEMS_CLS)[1].split(
        "\ncpdef ")[0]
    assert [line.strip() for line in record.splitlines()
            if line.strip() and not line.strip().startswith("#")] == [
        "cdef public dict held", "cdef public object way"]
    assert "\ncpdef ThreadItems thread_items(object store)\n" in sys_pxd
    # _mx_sys.py of modelx has both, with these members
    exported = classes(read(work_dir / "Cap_nomx" / "_mx_sys.py"))
    assert ast.unparse(exported["ThreadItems"]).count(
        "__slots__ = ('held', 'way')") == 1
    functions = {node.name: node for node in ast.parse(
        read(work_dir / "Cap_nomx" / "_mx_sys.py")).body
        if isinstance(node, ast.FunctionDef)}
    assert ast.unparse(functions["thread_items"].args) == "store"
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
                     "_mx_order", "_mx_clear", "_h_", "_mx_handle"):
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
