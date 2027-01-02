"""A model that modelx exported with the cap code is translated.

modelx can generate, for each parameterized space that is not locked, the
code of a cap on its ItemSpaces: a run sets the cap with
``space._mx_set_item_cap(n)``, and each thread then holds no more than
``n`` ItemSpaces of the space, giving the object of the oldest one to the
next key.  The code is generated only when the model is exported with
``use_item_cap=True``, an option of ``Model.export``.

modelx-cython recognises such a class by the assignment of
``_self._mx_cap`` in its ``__init__``, and does four things for it:

* it declares the fields of the cap, in the ``.pxd`` file and in the class
  of the ``.py`` file (``CAP_FIELDS``);
* it writes ``_mx_clear``, which empties the caches of one object, for the
  caches of the compiled class, and makes it a C method.  The exported
  body assigns each cache as ``__init__`` does, which does not fit a C
  array or a typed variable;
* it declares the local variables of ``__call__``, the path of every
  request for an ItemSpace, with C types, and those of
  ``_mx_clear_items``.  Where ``__call__`` gives an object to another
  key, it assigns the new arguments in place, as C fields;
* it makes the class of the handles that the space returns under a cap an
  extension class, whose field for the object of the ItemSpace has the
  space class for its type, and gives it a property for each name that a
  handle reads from the object.

The rest of the cap code is compiled as modelx exported it.
``_mx_sys.pxd`` declares what a thread holds of a capped space, the class
``ThreadItems`` of ``_mx_sys.py``, an extension class.

A capped space can have child spaces, which are a part of each of its
ItemSpaces and go to the next key with it.  The class of each space below
a capped space has ``_mx_clear`` as well, and a class of handles of its
own: a child space that is read from a handle is a handle.  Both are
translated as those of the capped class are, and the handle of a space
below has the classes above it for the types of its fields.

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
    MX_HANDLE, MX_CLEAR_ITEMS, MX_STALE, HANDLE_PREF, HANDLE_FORWARDED,
    MX_ASSIGN_PARAMS, MX_UP, MX_SPACE, MX_MEMVIEW_DECL)
from modelx_cython.parser import ModuleVisitor
from modelx_cython.typedefs import (
    CAP_FIELDS, HANDLE_FIELDS, BELOW_HANDLE_FIELDS)


def export_has_item_cap():
    """Whether modelx is new enough to export the cap code"""
    from modelx.core.model import Model
    return "use_item_cap" in inspect.signature(Model.export).parameters


pytestmark = pytest.mark.skipif(
    not export_has_item_cap(),
    reason="Model.export of modelx has no use_item_cap parameter")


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
    m.export(path / "Cap_nomx", use_item_cap=True, locked_spaces=["L"])
    m.export(path / "Plain_nomx", locked_spaces=["L"])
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

    # a C method, which __call__ calls through a variable of the class
    pxd = read(work_dir / "Cap_nomx_cy" / "_mx_classes.pxd")
    translated = classes(src)
    for cls in ("_c_P", "_c_Q", "_c_S", "_c_U"):
        assert [ast.unparse(node) for node in method(
            translated[cls], MX_CLEAR).decorator_list] == ["_mx_cy.ccall"]
        assert "    cpdef _mx_clear(%s _self)\n" % cls in class_text(pxd, cls)
    for cls in ("_c_Flat", "_c_L"):
        assert "_mx_clear" not in class_text(pxd, cls)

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
        # variables, which are declared at its top.  Where it gives an
        # object to another key, the arguments are assigned in place,
        # unless the sample gave no ItemSpace of the space, as for U,
        # whose parameter then has no field.  Nothing else changes.
        # _mx_clear_items gets declarations only
        for name in ("__call__", MX_CLEAR_ITEMS):
            body = [stmt for stmt in method(translated[cls], name).body
                    if not is_declaration(stmt)]
            was = method(exported[cls], name)
            if name == "__call__" and cls != "_c_U":
                assert MX_ASSIGN_PARAMS in ast.unparse(was)
                was = in_place(was)
                assert MX_ASSIGN_PARAMS not in ast.unparse(was)
            assert [ast.dump(stmt) for stmt in body] == [
                ast.dump(stmt) for stmt in was.body], (cls, name)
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


def in_place(funcdef):
    """``funcdef`` with each call ``_self._mx_assign_params(obj, *args)``
    replaced by ``obj.<arg> = <arg>`` for each argument, which is what the
    method of modelx does for a space: its parameters are the attributes.
    """
    class InPlace(ast.NodeTransformer):

        def visit_Expr(self, node):
            call = node.value
            if not (isinstance(call, ast.Call) and ast.unparse(call.func)
                    == "_self." + MX_ASSIGN_PARAMS):
                return node
            obj = ast.unparse(call.args[0])
            return [
                ast.parse("%s.%s = %s" % (obj, name, name)).body[0]
                for name in (ast.unparse(arg) for arg in call.args[1:])]

    return ast.fix_missing_locations(InPlace().visit(
        ast.parse(ast.unparse(funcdef)).body[0]))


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


# -- a capped space with child spaces

TREE_CALLS = '''\
for i in range(1, 4):
    t = m.T[i]
    t.val()
    a = t.A
    a.val(); a.text(); a.tag("a"); a.raw(2)
    for u in range(4):
        a.vec(u)
    a.B.val()
    t.C.at(2); t.C.tag("a")
    t.E
m.Q[1].val(); m.Q[1].K.val(); m.Q[2, 3].K.val()
m.Box.Item[4].val(); m.Box.Item[4].Part.val()
m.L[3].val(); m.L[3].M.val()
m.D.curve(); m.D.first()
'''

TREE_CAPS = '''\
m.T._mx_set_item_cap(2)
m.Q._mx_set_item_cap(1)
m.Box.Item._mx_set_item_cap(1)
'''

# each space below a capped space: its module, the class of the handles of
# the space above it, and the capped class, each from the package
BELOW = {
    "_c_A": ("_m_T", "._mx_classes._h_T", "._mx_classes._c_T"),
    "_c_C": ("_m_T", "._mx_classes._h_T", "._mx_classes._c_T"),
    "_c_E": ("_m_T", "._mx_classes._h_T", "._mx_classes._c_T"),
    "_c_B": ("_m_T/_m_A", "._m_T._mx_classes._h_A", "._mx_classes._c_T"),
    "_c_K": ("_m_Q", "._mx_classes._h_Q", "._mx_classes._c_Q"),
    "_c_Part": ("_m_Box/_m_Item", "._m_Box._mx_classes._h_Item",
                "._m_Box._mx_classes._c_Item"),
    "_c_V": ("_m_U", "._mx_classes._h_U", "._mx_classes._c_U"),
}
TREE_CAPPED = {"_c_T": "", "_c_Q": "", "_c_U": "", "_c_Item": "_m_Box"}
TREE_MODULES = ("", "_m_T", "_m_T/_m_A", "_m_Q", "_m_Box", "_m_Box/_m_Item",
                "_m_U", "_m_L")


def build_tree(path):
    """Export a model in which capped spaces have child spaces.

    ``T[i]`` has the child spaces ``A``, ``C`` and ``E``, and ``B`` is
    below ``A``.  ``A`` has a cells for each kind of cache, ``C`` is
    locked, and ``E`` has no cells.  ``Q[a, b]`` has the child space ``K``,
    and ``Box.Item[n]``, which is in a module of its own, has ``Part``.
    The sample asks for no ItemSpace of ``U[n]``, so the parameter has no
    type in ``U`` or in its child space ``V``.  ``L[x]`` is locked: it has
    no cap code, and neither has its child space ``M``.  ``D`` caches an
    array in a memoryview.
    """
    import warnings
    import numpy as np
    import modelx as mx

    m = mx.new_model("Tree")
    m.scale = 3
    t = m.new_space("T", formula="lambda i: None")
    t.new_cells("val", formula="lambda: 10 * i")
    a = t.new_space("A")
    a.new_cells("val", formula="lambda: i + 1")
    a.new_cells("text", formula='lambda: "<%d>" % i')
    a.new_cells("vec", formula="lambda t: 0.5 * t * i")
    a.new_cells("tag", formula="lambda name: name + str(i)")
    a.new_cells("raw", formula="lambda t: t * i")
    a.raw.is_cached = False
    a.new_space("B").new_cells("val", formula="lambda: 100 * i")
    c = t.new_space("C")
    c.a = a
    c.new_cells("at", formula="lambda t: a.val() * t")
    c.new_cells("tag", formula='lambda name: name + "/" + str(i)')
    t.new_space("E")
    q = m.new_space("Q", formula="lambda a, b=2: None")
    q.new_cells("val", formula="lambda: a * b")
    q.new_space("K").new_cells("val", formula="lambda: a + b")
    item = m.new_space("Box").new_space("Item", formula="lambda n: None")
    item.new_cells("val", formula="lambda: n + 1")
    item.new_space("Part").new_cells("val", formula="lambda: 2 * n")
    u = m.new_space("U", formula="lambda n: None")
    u.new_cells("val", formula="lambda: n + 100")
    u.new_space("V").new_cells("val", formula="lambda: n")
    lk = m.new_space("L", formula="lambda x: None")
    lk.new_cells("val", formula="lambda: 2 * x")
    lk.new_space("M").new_cells("val", formula="lambda: 3 * x")
    d = m.new_space("D")
    d.np = np
    d.new_cells("curve", formula="lambda: np.array([1.0, 2.0, 3.0])")
    d.new_cells("first", formula="lambda: curve()[0]")
    with warnings.catch_warnings():
        # modelx warns that T.C is locked below a space that is not
        warnings.simplefilter("ignore", UserWarning)
        m.export(path / "Tree_nomx", use_item_cap=True,
                 locked_spaces=["L", "T.C"])
    m.close()
    (path / "sample.py").write_text(
        "from Tree_nomx import mx_model as m\n" + TREE_CALLS)
    (path / "sample_capped.py").write_text(
        "from Tree_nomx import mx_model as m\n" + TREE_CAPS + TREE_CALLS)


@pytest.fixture(scope="module")
def tree_dir(tmp_path_factory):
    """The export with child spaces, translated.

    ``Tree_nomx_cy`` is translated with the sample that sets caps, and
    ``Tree_nomx_cy_BAK1``, which mx2cy keeps of the run before, with the
    sample that sets none.
    """
    path = tmp_path_factory.mktemp("item_cap_tree")
    build_tree(path)
    translate(path, "Tree_nomx", "sample.py")
    translate(path, "Tree_nomx", "sample_capped.py")
    return path


def tree_module(tree_dir, module, name="_mx_classes.py", package="Tree_nomx_cy"):
    return read(tree_dir / package / module / name)


def test_the_classes_of_a_tree_are_recognised(tree_dir):
    """A capped class by its marker, and a class below one by where its
    module is."""
    from modelx_cython.builder import ClassInfo, ModuleInfo, link_classes

    visitors = {}
    for module in TREE_MODULES:
        name = ".".join(["Tree_nomx"] + module.split("/") * bool(module)
                        + ["_mx_classes"])
        visitors[name] = ModuleVisitor(
            module=name,
            source=tree_module(tree_dir, module, package="Tree_nomx"))

    top = visitors["Tree_nomx._mx_classes"]
    assert top.capped_classes == {"_c_T", "_c_Q", "_c_U"}
    assert top.handle_classes == {"_h_T", "_h_Q", "_h_U"}
    assert top.clear_classes == top.capped_classes
    below = visitors["Tree_nomx._m_T._mx_classes"]
    # no marker: a space below has no cap of its own.  It has _mx_clear
    # and a class of handles all the same
    assert below.capped_classes == set()
    assert below.locked_classes == {"_c_C"}
    assert below.clear_classes == {"_c_A", "_c_C", "_c_E"}
    assert below.handle_classes == {"_h_A", "_h_C", "_h_E"}
    assert visitors["Tree_nomx._m_L._mx_classes"].clear_classes == set()
    assert visitors["Tree_nomx._m_L._mx_classes"].handle_classes == set()
    # what _mx_assign_params assigns: a parameter of the space each
    assert top.param_assigns == {
        "_c_T": (["i"], [("i", "i")]),
        "_c_Q": (["a", "b"], [("a", "a"), ("b", "b")]),
        "_c_U": (["n"], [("n", "n")]),
        "_c_L": (["x"], [("x", "x")])}
    assert (MX_ASSIGN_PARAMS, MX_UP, MX_SPACE) == (
        "_mx_assign_params", "_mx_up", "_mx_space")

    class NoTraces:
        cells_info, ref_info, param_info, modules = {}, {}, {}, ()

    class NoSpec:
        def get_spec(self, name):
            return {}

    infos = {name: ModuleInfo(name, visitor, NoTraces(), NoSpec())
             for name, visitor in visitors.items()}
    classes_ = {cls: info for module in infos.values()
                for cls, info in module.classes.items()}
    # before the classes are linked, a class knows no class above it
    assert classes_["_c_A"].parent is None
    assert classes_["_c_A"].cap_root is None
    assert classes_["_c_A"].handle_name is None
    assert classes_["_c_T"].handle_name == "_h_T"
    link_classes(infos)

    assert {cls: info.parent.name for cls, info in classes_.items()
            if info.parent is not None} == {
        "_c_A": "_c_T", "_c_C": "_c_T", "_c_E": "_c_T", "_c_B": "_c_A",
        "_c_K": "_c_Q", "_c_Item": "_c_Box", "_c_Part": "_c_Item",
        "_c_V": "_c_U", "_c_M": "_c_L"}
    assert {cls: sorted(info.children) for cls, info in classes_.items()
            if info.children} == {
        "_c_T": ["A", "C", "E"], "_c_A": ["B"], "_c_Q": ["K"],
        "_c_Box": ["Item"], "_c_Item": ["Part"], "_c_U": ["V"],
        "_c_L": ["M"]}
    assert classes_["_c_T"].children["A"] is classes_["_c_A"]

    roots = {cls: info.cap_root.name for cls, info in classes_.items()
             if info.cap_root is not None}
    assert roots == {
        "_c_T": "_c_T", "_c_A": "_c_T", "_c_C": "_c_T", "_c_E": "_c_T",
        "_c_B": "_c_T", "_c_Q": "_c_Q", "_c_K": "_c_Q", "_c_U": "_c_U",
        "_c_V": "_c_U", "_c_Item": "_c_Item", "_c_Part": "_c_Item"}
    assert {cls for cls, info in classes_.items()
            if info.is_below_capped} == set(BELOW)
    assert {cls for cls, info in classes_.items() if info.is_capped} == set(
        TREE_CAPPED)
    # a class of handles for each of them, and for no other class
    assert {cls: info.handle_name for cls, info in classes_.items()
            if info.handle_name} == {
        cls: cls.replace("_c_", "_h_")
        for cls in set(BELOW) | set(TREE_CAPPED)}
    assert {cls for cls, info in classes_.items() if info.has_clear} == (
        set(BELOW) | set(TREE_CAPPED))
    assert not classes_["_c_M"].is_below_capped
    assert classes_["_c_M"].handle_fields == []

    # the fields of a handle, each with its type
    assert BELOW_HANDLE_FIELDS == (
        ("_mx_up", None, None, ""),
        ("_mx_space", None, None, "readonly"),
        ("_mx_root", None, None, "readonly"),
        ("_mx_gen", "long long", "_mx_cy.longlong", ""))
    assert classes_["_c_T"].handle_fields == [
        ("_mx_root", "_c_T", "_c_T", "readonly"),
        ("_mx_gen", "long long", "_mx_cy.longlong", ""),
        ("_mx_key", "object", "object", "")]
    assert classes_["_c_B"].handle_fields == [
        ("_mx_up", "Tree_nomx._m_T._mx_classes._h_A",
         "Tree_nomx._m_T._mx_classes._h_A", ""),
        ("_mx_space", "_c_B", "_c_B", "readonly"),
        ("_mx_root", "Tree_nomx._mx_classes._c_T",
         "Tree_nomx._mx_classes._c_T", "readonly"),
        ("_mx_gen", "long long", "_mx_cy.longlong", "")]
    assert (classes_["_c_T"].handle_object, classes_["_c_B"].handle_object
            ) == ("_mx_root", "_mx_space")
    # the modules that the .pxd file of each module has to cimport for them
    assert {name: module.cimports for name, module in infos.items()
            if module.cimports} == {
        "Tree_nomx._m_T._mx_classes": ["Tree_nomx._mx_classes"],
        "Tree_nomx._m_T._m_A._mx_classes": [
            "Tree_nomx._m_T._mx_classes", "Tree_nomx._mx_classes"],
        "Tree_nomx._m_Q._mx_classes": ["Tree_nomx._mx_classes"],
        "Tree_nomx._m_U._mx_classes": ["Tree_nomx._mx_classes"],
        "Tree_nomx._m_Box._m_Item._mx_classes": [
            "Tree_nomx._m_Box._mx_classes"]}


def test_what_assign_params_assigns_is_read_from_its_body():
    """Only from a method that assigns a parameter to an attribute of the
    object in each of its statements."""
    import textwrap

    def assigns(body, params="_mx_space, i, j"):
        source = (
            "class _c_X:\n\n"
            "    @staticmethod\n"
            "    def _mx_assign_params(%s):\n%s"
            % (params, textwrap.indent(body, " " * 8)))
        return ModuleVisitor(
            module="M._mx_classes", source=source).param_assigns.get("_c_X")

    # as modelx writes it, under its comment
    assert assigns(
        "# Parameter assignment\n_mx_space.i = i\n_mx_space.j = j\n") == (
        ["i", "j"], [("i", "i"), ("j", "j")])
    assert assigns("_mx_space.k = i\n_mx_space.j = j\n") == (
        ["i", "j"], [("k", "i"), ("j", "j")])
    # any other statement, target or value
    for body in ("_mx_space.i = i\nprint(i)\n",
                 "_mx_space.i = i + 1\n_mx_space.j = j\n",
                 "other.i = i\n", "_mx_space.i = k\n",
                 "_mx_space.i, _mx_space.j = i, j\n",
                 "_mx_space.i = _mx_space.j = i\n",
                 "_mx_space.x.i = i\n", "i = _mx_space\n", "pass\n"):
        assert assigns(body) is None, body
    # any other kind of parameter, and no parameter for the object
    for params in ("_mx_space, i, j=1", "_mx_space, i, *j", "_mx_space, *, i",
                   "_mx_space, i, **j", "_mx_space, i, /, j", ""):
        assert assigns("_mx_space.i = i\n", params) is None, params


def test_clear_of_a_class_below_a_capped_space(tree_dir):
    """Written for the compiled caches too, and a C method."""
    assert set(TREE_MODULES) >= {module for module, _, _ in BELOW.values()}
    for cls, (module, _, _) in list(BELOW.items()) + [
            (cls, (module, None, None))
            for cls, module in TREE_CAPPED.items()]:
        node = classes(tree_module(tree_dir, module))[cls]
        assert [ast.unparse(deco) for deco in method(
            node, MX_CLEAR).decorator_list] == ["_mx_cy.ccall"], cls
        pxd = tree_module(tree_dir, module, "_mx_classes.pxd")
        assert "    cpdef _mx_clear(%s _self)\n" % cls in class_text(pxd, cls)
        body = ast.unparse(method(node, MX_CLEAR))
        # the generation is that of the ItemSpace: a space below has none
        assert ("_mx_gen += 1" in body) is (cls in TREE_CAPPED), cls
        assert "{}" not in body.replace("_self._v_tag = {}", ""), cls

    def body(module, cls):
        return class_text(tree_module(tree_dir, module), cls).split(
            "    def _mx_clear(_self):\n")[1].split("\n\n")[0]

    exported = class_text(
        tree_module(tree_dir, "_m_T", package="Tree_nomx"), "_c_A").split(
        "    def _mx_clear(_self):\n")[1].split("\n\n")[0]
    assert exported == (
        "        _self._v_val = None\n"
        "        _self._has_val = False\n"
        "        _self._v_text = None\n"
        "        _self._has_text = False\n"
        "        _self._v_vec = {}\n"
        "        _self._v_tag = {}")
    assert body("_m_T", "_c_A") == (
        "        _self._has_val = False\n"
        "        _self._has_text = False\n"
        "        _self._v_text = None\n"
        "        _mx_sys._mx_clear_flags("
        "_self._has_vec, _mx_cy.sizeof(_self._has_vec))\n"
        "        _self._v_tag = None")
    # a locked class keeps its dict: its cells do not make one
    assert body("_m_T", "_c_C") == (
        "        _mx_sys._mx_clear_flags("
        "_self._has_at, _mx_cy.sizeof(_self._has_at))\n"
        "        _self._v_tag = {}")
    locked = class_text(tree_module(tree_dir, "_m_T"), "_c_C")
    assert "if _self._v_tag is None:" not in locked
    assert "        _self._v_tag = {}\n" in locked.split(
        "    def __init__(")[1].split("    def ")[0]
    # a class without a cache
    assert body("_m_T", "_c_E") == "        pass"
    assert body("_m_T/_m_A", "_c_B") == "        _self._has_val = False"

    # the child space of a locked space has no such method
    assert "_mx_clear" not in tree_module(tree_dir, "_m_L")
    assert "_mx_clear" not in tree_module(tree_dir, "_m_L", "_mx_classes.pxd")


def test_the_reuse_of_a_tree_sets_c_fields(tree_dir):
    """Each space below is cleared by a C method, and gets the new
    arguments by assignments to its fields."""
    exported = classes(tree_module(tree_dir, "", package="Tree_nomx"))
    translated = classes(tree_module(tree_dir, ""))

    def reuse(node):
        """The statements that give an object to another key."""
        text = ast.unparse(method(node, "__call__"))
        return text.split("del _mx_items.held[_mx_old]\n")[1].split(
            "\n        else:")[0].replace("            ", "").splitlines()

    assert reuse(exported["_c_T"]) == [
        "_mx_root._mx_clear()",
        "_mx_root._mx_itemspaces.clear()",
        "_self._mx_assign_params(_mx_root, i)",
        "_mx_root.A._mx_clear()",
        "_self._mx_assign_params(_mx_root.A, i)",
        "_mx_root.C._mx_clear()",
        "_self._mx_assign_params(_mx_root.C, i)",
        "_mx_root.E._mx_clear()",
        "_self._mx_assign_params(_mx_root.E, i)",
        "_mx_root.A.B._mx_clear()",
        "_self._mx_assign_params(_mx_root.A.B, i)"]
    assert reuse(translated["_c_T"]) == [
        "_mx_root._mx_clear()",
        "_mx_root._mx_itemspaces.clear()",
        "_mx_root.i = i",
        "_mx_root.A._mx_clear()",
        "_mx_root.A.i = i",
        "_mx_root.C._mx_clear()",
        "_mx_root.C.i = i",
        "_mx_root.E._mx_clear()",
        "_mx_root.E.i = i",
        "_mx_root.A.B._mx_clear()",
        "_mx_root.A.B.i = i"]
    assert reuse(translated["_c_Q"]) == [
        "_mx_root._mx_clear()",
        "_mx_root._mx_itemspaces.clear()",
        "_mx_root.a = a",
        "_mx_root.b = b",
        "_mx_root.K._mx_clear()",
        "_mx_root.K.a = a",
        "_mx_root.K.b = b"]
    # the sample asked for no ItemSpace of U, so n is no field of U or of
    # V: the calls stay, and raise AttributeError when they run
    assert reuse(translated["_c_U"]) == reuse(exported["_c_U"]) == [
        "_mx_root._mx_clear()",
        "_mx_root._mx_itemspaces.clear()",
        "_self._mx_assign_params(_mx_root, n)",
        "_mx_root.V._mx_clear()",
        "_self._mx_assign_params(_mx_root.V, n)"]

    # each object that is assigned to is reached through typed fields
    top = tree_module(tree_dir, "", "_mx_classes.pxd")
    below = tree_module(tree_dir, "_m_T", "_mx_classes.pxd")
    assert "    _mx_root: _c_T\n" in tree_module(tree_dir, "")
    for name in ("A", "C", "E"):
        assert "    cdef public _m_T._mx_classes._c_%s %s\n" % (
            name, name) in class_text(top, "_c_T")
        assert "    cdef public long long i\n" in class_text(
            below, "_c_" + name)
    assert "    cdef public _m_A._mx_classes._c_B B\n" in class_text(
        below, "_c_A")

    # the rest of __call__ is as exported, in every capped class, and the
    # method that makes a new ItemSpace still calls _mx_assign_params
    for cls, module in TREE_CAPPED.items():
        old = classes(tree_module(tree_dir, module, package="Tree_nomx"))[cls]
        new = classes(tree_module(tree_dir, module))[cls]
        body = [stmt for stmt in method(new, "__call__").body
                if not is_declaration(stmt)]
        was = method(old, "__call__") if cls == "_c_U" else in_place(
            method(old, "__call__"))
        assert [ast.dump(stmt) for stmt in body] == [
            ast.dump(stmt) for stmt in was.body], cls
        for name in ("_mx_new_item", MX_ASSIGN_PARAMS):
            assert ast.dump(method(new, name)) == ast.dump(method(old, name))


def test_what_is_put_in_place_is_the_body_of_assign_params(
        tree_dir, tmp_path):
    """Statement by statement, with the arguments of the call, and under
    the comment that the call had."""
    import shutil

    shutil.copytree(tree_dir / "Tree_nomx", tmp_path / "Tree_nomx")
    shutil.copy(tree_dir / "sample.py", tmp_path / "sample.py")
    source = tmp_path / "Tree_nomx" / "_mx_classes.py"
    head, tail = read(source).split("class _c_Q(", 1)
    # a method that assigns its parameters the other way round, and a
    # comment above the call for the child space
    old_body = "        _mx_space.a = a\n        _mx_space.b = b\n"
    old_call = "                _self._mx_assign_params(_mx_root.K, a, b)\n"
    assert tail.count(old_body) >= 1 and tail.count(old_call) >= 1
    tail = tail.replace(
        old_body, "        _mx_space.a = b\n        _mx_space.b = a\n", 1)
    tail = tail.replace(
        old_call, "                # the arguments of K\n" + old_call, 1)
    # and in T, a call that passes more than a name: it is left as it is
    old_call = "                _self._mx_assign_params(_mx_root.A, i)\n"
    new_call = "                _self._mx_assign_params(_mx_root.A, i + 0)\n"
    assert head.count(old_call) == 1
    source.write_text(
        head.replace(old_call, new_call) + "class _c_Q(" + tail,
        encoding="utf-8")
    translate(tmp_path, "Tree_nomx", "sample.py")

    text = class_text(
        read(tmp_path / "Tree_nomx_cy" / "_mx_classes.py"), "_c_Q")
    assert ("                _mx_root.a = b\n"
            "                _mx_root.b = a\n") in text
    assert ("                _mx_root.K._mx_clear()\n"
            "                # the arguments of K\n"
            "                _mx_root.K.a = b\n"
            "                _mx_root.K.b = a\n") in text
    text = class_text(
        read(tmp_path / "Tree_nomx_cy" / "_mx_classes.py"), "_c_T")
    assert ("                _mx_root.i = i\n" in text
            and "                _mx_root.C.i = i\n" in text)
    assert new_call in text and "_mx_root.A.i = " not in text


def test_the_handles_of_the_spaces_below_are_extension_classes(tree_dir):
    """With the classes above for the types of their fields, and a
    property for each name that a handle reads from the object."""
    forwarded = {"_c_A": ["scale", "i"], "_c_B": ["scale", "i"],
                 "_c_C": ["scale", "a", "i"], "_c_E": ["scale", "i"],
                 "_c_K": ["scale", "a", "b"], "_c_Part": ["scale", "n"],
                 "_c_V": ["scale"]}
    assert set(forwarded) == set(BELOW)

    for cls, (module, up, root) in BELOW.items():
        handle = cls.replace("_c_", "_h_")
        up, root = "Tree_nomx_cy" + up, "Tree_nomx_cy" + root
        old = classes(tree_module(tree_dir, module, package="Tree_nomx"))[
            handle]
        new = classes(tree_module(tree_dir, module))[handle]
        pxd = tree_module(tree_dir, module, "_mx_classes.pxd")

        # as exported: a plain class with its slots
        assert not old.decorator_list
        assert ast.unparse(old.body[0]) == (
            "__slots__ = ('_mx_up', '_mx_space', '_mx_root', '_mx_gen')")
        # translated: an extension class, with the fields declared
        assert [ast.unparse(node) for node in new.decorator_list] == [
            "_mx_cy.cclass"]
        assert "__slots__" not in ast.unparse(new)
        assert [ast.unparse(stmt) for stmt in new.body[:4]] == [
            "_mx_up: " + up, "_mx_space: " + cls, "_mx_root: " + root,
            "_mx_gen: _mx_cy.longlong"]
        assert ("cdef class %s:\n\n"
                "    cdef %s _mx_up\n"
                "    cdef readonly %s _mx_space\n"
                "    cdef readonly %s _mx_root\n"
                "    cdef long long _mx_gen\n" % (handle, up, cls, root)
                ) in pxd
        assert pxd.index("cdef class %s(" % cls) < pxd.index(
            "cdef class %s:" % handle)
        # the modules of the classes above are cimported
        for path in (up, root):
            assert "cimport %s\n" % path.rsplit(".", 1)[0] in pxd

        # the members of modelx stay as exported, but for the types of
        # what __init__ is given
        old_members = old.body[1:]
        new_members = new.body[4:4 + len(old_members)]
        assert [node.name for node in new_members] == [
            node.name for node in old_members]
        for was, now in zip(old_members, new_members):
            if was.name == "__init__":
                assert ast.unparse(was.args) == "_self, up, space"
                assert ast.unparse(now.args) == (
                    "_self, up: %s, space: %s" % (up, cls))
                assert [ast.dump(stmt) for stmt in now.body] == [
                    ast.dump(stmt) for stmt in was.body]
            else:
                assert ast.dump(now) == ast.dump(was), (handle, was.name)
        names = [node.name for node in new_members]
        assert names[:6] == ["__init__", "_mx_stale", "__getattr__",
                             "_space", "_parent", "_cells"]

        # then a property for each name that a handle reads from the
        # object of its space.  _parent is not one of them: modelx writes
        # it, and it is the handle above
        added = new.body[4 + len(old_members):]
        assert [node.name for node in added] == (
            ["_model", "_name"] + forwarded[cls])
        for node in added:
            assert ast.unparse(node) == (
                "@property\n"
                "def %s(_self):\n"
                "    if _self._mx_root._mx_gen != _self._mx_gen:\n"
                "        raise _self._mx_stale()\n"
                "    return _self._mx_space.%s" % (node.name, node.name))
        # no name is defined twice
        defined = [node.name for node in new.body
                   if isinstance(node, ast.FunctionDef)]
        assert len(defined) == len(set(defined)), handle

    # the handle of an ItemSpace keeps the property that modelx writes for
    # each child space, and gets none of its own for it
    for cls, children in (("_c_T", ["A", "C", "E"]), ("_c_Q", ["K"]),
                          ("_c_U", ["V"])):
        handle = cls.replace("_c_", "_h_")
        old = classes(tree_module(tree_dir, "", package="Tree_nomx"))[handle]
        new = classes(tree_module(tree_dir, ""))[handle]
        for child in children:
            made = [node for node in new.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == child]
            assert len(made) == 1
            assert ast.dump(made[0]) == ast.dump(method(old, child))
            assert ast.unparse(made[0].body[-1]) == (
                "return _m_%s._mx_classes._h_%s(_self, _self._mx_root.%s)"
                % (cls[len("_c_"):], child, child))
        defined = [node.name for node in new.body
                   if isinstance(node, ast.FunctionDef)]
        assert len(defined) == len(set(defined)), handle
        assert defined[-1] not in children

    # a child handle of the child space of a capped space in a module of
    # its own, and no class of handles below a locked space
    assert "_h_" not in tree_module(tree_dir, "_m_L")
    assert "cdef class _h_" not in tree_module(
        tree_dir, "_m_L", "_mx_classes.pxd")


def test_a_name_that_modelx_defines_gets_no_property(tree_dir, tmp_path):
    """What modelx writes for a name of a handle is not written over."""
    import shutil

    shutil.copytree(tree_dir / "Tree_nomx", tmp_path / "Tree_nomx")
    shutil.copy(tree_dir / "sample.py", tmp_path / "sample.py")
    source = tmp_path / "Tree_nomx" / "_mx_classes.py"
    text = read(source)
    # a property of the handle for a reference, as modelx could write one
    marker = "    @property\n    def _space(_self):\n"
    written = (
        "    @property\n"
        "    def scale(_self):\n"
        "        return 2 * _self._mx_root.scale\n\n")
    head, tail = text.split("class _h_T:", 1)
    assert tail.count(marker) >= 1
    source.write_text(
        head + "class _h_T:" + tail.replace(marker, written + marker, 1),
        encoding="utf-8")
    translate(tmp_path, "Tree_nomx", "sample.py")

    def scales(path, handle):
        node = classes(read(path / "Tree_nomx_cy" / "_mx_classes.py"))[handle]
        return [ast.unparse(member.body[-1]) for member in node.body
                if isinstance(member, ast.FunctionDef)
                and member.name == "scale"]

    assert scales(tmp_path, "_h_T") == ["return 2 * _self._mx_root.scale"]
    # the handle of a space where modelx writes none gets the property
    assert scales(tmp_path, "_h_Q") == ["return _self._mx_root.scale"]
    assert scales(tree_dir, "_h_T") == ["return _self._mx_root.scale"]


def test_a_module_names_a_memoryview_type_where_the_model_has_one(
        tree_dir, work_dir):
    """Each module of such a model, in its ``.pxd`` file."""
    assert MX_MEMVIEW_DECL == "_mx_memview_decl"
    helper = ("\ncdef inline bint _mx_memview_decl(const double[:] x) "
              "noexcept:\n    return True\n")

    # D caches an array that a cells reads by element: a memoryview
    top = tree_module(tree_dir, "", "_mx_classes.pxd")
    assert "    cdef const double[:] _v_curve\n" in class_text(top, "_c_D")
    assert "_mx_memview_decl" not in top
    # no other module names one, so each of them gets the function
    for module in TREE_MODULES[1:]:
        pxd = tree_module(tree_dir, module, "_mx_classes.pxd")
        assert "[:" not in pxd.replace(helper, "")
        assert pxd.endswith(helper) and pxd.count("_mx_memview_decl") == 1
    # nothing in the .py files, and nothing in a model without one
    for module in TREE_MODULES:
        assert "_mx_memview_decl" not in tree_module(tree_dir, module)
    for package in ("Cap_nomx_cy", "Plain_nomx_cy"):
        assert "[:" not in read(work_dir / package / "_mx_classes.pxd")
        assert "_mx_memview_decl" not in read(
            work_dir / package / "_mx_classes.pxd")


def test_a_sample_that_sets_a_cap_on_a_tree(tree_dir):
    """It gives the translation that the sample without a cap gives.

    Under a cap the sample reads every child space through a handle.
    """
    for module in TREE_MODULES:
        for name in ("_mx_classes.py", "_mx_classes.pxd"):
            assert tree_module(tree_dir, module, name) == tree_module(
                tree_dir, module, name, package="Tree_nomx_cy_BAK1")
    pxd = tree_module(tree_dir, "_m_T/_m_A", "_mx_classes.pxd")
    assert "    cdef public long long i\n" in class_text(pxd, "_c_B")
    pxd = tree_module(tree_dir, "_m_Q", "_mx_classes.pxd")
    assert "    cdef public long long a\n" in class_text(pxd, "_c_K")
    assert "    cdef public long long b\n" in class_text(pxd, "_c_K")

