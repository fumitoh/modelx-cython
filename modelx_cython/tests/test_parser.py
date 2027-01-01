import textwrap

from modelx_cython.parser import ModuleVisitor


SOURCE = textwrap.dedent('''\
    from . import _mx_sys


    class _c_Data(_mx_sys.BaseSpace):

        def __init__(_self, parent):
            _self._space = _self
            _self._parent = parent
            _self._model = parent._model
            _self._name = "Data"
            _self.Child = _m_Data._mx_classes._c_Child(_self)
            _self._mx_spaces = {'Child': _self.Child}
            _self._mx_roots = []
            # Lock shared by the locked Spaces
            _self._mx_lock = _self._model._mx_lock
            # Cache variables
            _self._v_rate = {}

        def _f_rate(_self, t):
            return t

        def rate(_self, t):
            if t in _self._v_rate:
                return _self._v_rate[t]
            with _self._mx_lock:
                if t in _self._v_rate:
                    return _self._v_rate[t]
                _mx_val = _self._f_rate(t)
                _self._v_rate[t] = _mx_val
                return _mx_val


    class _c_Projection(_mx_sys.BaseSpace):

        def __init__(_self, parent):
            _self._space = _self
            _self._parent = parent
            _self._model = parent._model
            _self._name = "Projection"
            _self._mx_roots = []
            _self._v_pv = {}

        def _f_pv(_self, t):
            return t

        def pv(_self, t):
            if t in _self._v_pv:
                return _self._v_pv[t]
            else:
                _mx_val = _self._f_pv(t)
                _self._v_pv[t] = _mx_val
                return _mx_val
    ''')


def test_locked_classes():
    visitor = ModuleVisitor(module="M._mx_classes", source=SOURCE)

    assert visitor.locked_classes == {"_c_Data"}
    # the lock is not mistaken for a child space, and nothing else changes
    assert visitor.spaces == {"_c_Data": ["Child"]}
    assert set(visitor.cells_info["_c_Data"]) == {"rate"}
    assert set(visitor.cells_info["_c_Projection"]) == {"pv"}
    assert visitor.closure_funcs == {}
    assert visitor.kwarg_called_names == set()


CAPPED_SOURCE = textwrap.dedent('''\
    from . import _mx_sys


    class _c_P(_mx_sys.BaseSpace):

        def __init__(_self, parent):
            _self._space = _self
            _self._parent = parent
            _self._model = parent._model
            _self._name = "P"
            _self._mx_itemspaces = {}
            _self._mx_gen = 0
            _self._mx_in_use = False
            _self._mx_cap = 0
            _self._mx_tls = None
            _self._mx_order = (0,)
            _self._mx_roots = []
            _self._v_val = None
            _self._has_val = False

        def _f_val(_self):
            return _self.i

        def val(_self):
            if _self._has_val:
                return _self._v_val
            else:
                _mx_val = _self._v_val = _self._f_val()
                _self._has_val = True
                return _mx_val

        def __call__(_self, i):
            return _h_P(_self._mx_new_item(i), i)

        def _mx_clear(_self):
            _self._mx_gen += 1
            _self._v_val = None
            _self._has_val = False


    class _h_P:

        __slots__ = ('_mx_root', '_mx_gen', '_mx_key')

        def __init__(_self, root, key):
            _self._mx_root = root
            _self._mx_gen = root._mx_gen
            _self._mx_key = key

        def val(_self):
            return _self._mx_root.val()


    class _c_Flat(_mx_sys.BaseSpace):

        def __init__(_self, parent):
            _self._space = _self
            _self._parent = parent
            _self._model = parent._model
            _self._name = "Flat"
            _self._mx_roots = []
    ''')


def test_capped_classes():
    """A class that assigns ``_self._mx_cap`` has the cap code of modelx."""
    visitor = ModuleVisitor(module="M._mx_classes", source=CAPPED_SOURCE)

    assert visitor.capped_classes == {"_c_P"}
    assert visitor.locked_classes == set()
    # the fields of the cap are not mistaken for child spaces
    assert visitor.spaces == {}
    # the class of the handles is not a space class: its methods are no
    # cells, although one has the name of a cells.  It is recorded apart
    assert visitor.classes == ["_c_P", "_c_Flat"]
    assert visitor.handle_classes == {"_h_P"}
    assert set(visitor.cells_info) == {"_c_P"}
    assert set(visitor.cells_info["_c_P"]) == {"val", "__call__"}
    assert visitor.formula_defs == {"_c_P": {"val"}}

    # only a top-level class with the prefix is one
    more = ModuleVisitor(
        module="M._mx_classes", source=CAPPED_SOURCE
        + "\n\nclass Other:\n\n    class _h_Nested:\n        pass\n")
    assert more.handle_classes == {"_h_P"}

    # a model without the cap code has none
    plain = ModuleVisitor(module="M._mx_classes", source=SOURCE)
    assert plain.capped_classes == set()
    assert plain.handle_classes == set()


# --------------------------------------------------------------------
# Parameters a formula binds again

import libcst as cst
import pytest

from modelx_cython.parser import collect_param_rebinds


def rebinds(body, params=("t", "x")):
    src = f"def _f_f(_self, {', '.join(params)}):\n" + "".join(
        "    " + line + "\n" for line in body.splitlines())
    result = collect_param_rebinds(cst.parse_statement(src), params)
    return {p: [cst.Module([]).code_for_node(v)
                if isinstance(v, cst.BaseExpression) else v for v in vals]
            for p, vals in result.items()}


@pytest.mark.parametrize("body, expected", [
    ("return t + x", {}),
    ("t = t - 1\nreturn t", {"t": ["t - 1"]}),
    ("t = x = 2\nreturn t", {"t": ["2"], "x": ["2"]}),
    ("t += 1\nt /= 2\nreturn t", {"t": ["t + 1", "t / 2"]}),
    ("x **= 0.5\nreturn x", {"x": ["x ** 0.5"]}),
    ("t <<= 1\nreturn t", {"t": ["an augmented assignment"]}),
    ("if (t := t * 2) > 3:\n    pass\nreturn t", {"t": ["t * 2"]}),
    ("t: float = 1.0\nreturn t", {"t": ["an annotated assignment"]}),
    ("t, y = 1, 2\nreturn t", {"t": ["unpacking"]}),
    ("[t, *x] = [1, 2]\nreturn t", {"t": ["unpacking"], "x": ["unpacking"]}),
    ("for t in range(3):\n    pass\nreturn t", {"t": ["a for loop"]}),
    ("with open(x) as t:\n    pass\nreturn t", {"t": ["a with statement"]}),
    ("try:\n    pass\nexcept Exception as t:\n    pass\nreturn 1",
     {"t": ["an except clause"]}),
    ("import t\nreturn t", {"t": ["an import"]}),
    ("import os as x\nreturn x", {"x": ["an import"]}),
    ("del t\nreturn 1", {"t": ["a del statement"]}),
    ("def t():\n    return 1\nreturn t()", {"t": ["a nested def"]}),
    # comprehensions bind their own names, conservatively unknown
    ("return [t for t in range(3)]", {"t": ["a comprehension"]}),
    ("return [(t := i) for i in range(3)]", {"t": ["an assignment expression"]}),
    # a nested scope's bindings are its own, unless nonlocal
    ("def g(t):\n    t = 2.5\n    return t\nreturn g(t)", {}),
    ("g = lambda t: t\nreturn g(1)", {}),
    ("def g():\n    nonlocal t\n    t = 2.5\ng()\nreturn t",
     {"t": ["a nonlocal statement"]}),
    # attributes and subscripts bind no name
    ("_self.t = 1\nx[0] = 1\nreturn t", {}),
])
def test_collect_param_rebinds(body, expected):
    assert rebinds(body) == expected


def test_visitor_records_rebinds_of_formulas_and_uncached_cells():
    src = '''
class _c_Space1:

    def _f_cached(_self, t):
        t = t / 2
        return t

    def cached(_self, t):
        return _self._f_cached(t)

    def uncached(_self, rate, k=0.5):
        rate = rate / 100
        return rate * k
'''
    visitor = ModuleVisitor("Pkg_cy._mx_classes", src)
    got = visitor.param_rebinds["_c_Space1"]
    assert set(got) == {"_f_cached", "uncached"}
    assert list(got["_f_cached"]) == ["t"] and list(got["uncached"]) == ["rate"]
    info = visitor.cells_info["_c_Space1"]["uncached"]
    assert info.params_with_defaults == ["k"]
    assert cst.Module([]).code_for_node(info.param_defaults["k"]) == "0.5"
