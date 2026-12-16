"""The generated cache methods keep the value in ``_mx_val``.

The method that caches the values of a cells calls the formula on a miss
and keeps the result in a local variable before it stores it.  The variable
was named ``val``, so with a parameter named ``val`` the result replaced
the argument: the value was stored at the result, not at the argument, and
a later call whose argument equalled an earlier result returned that result
(fumitoh/modelx#298).  In a compiled cells cached in an array, the bounds
were checked with the argument and the array was then written at the
result.

modelx-cython writes the methods of the cells it caches in arrays, and the
locked forms of them, from templates of its own.  The others keep the body
that modelx exports, which has the same name.  The name is ``MX_VAL``.
"""
import os
import re
import subprocess
import sys

from modelx_cython.consts import MX_VAL


SAMPLE = '''\
from ValParam_nomx import mx_model as m

for s in (m.S, m.L):
    for i in range(1, 10):
        s.twice(i)
        s.prod(3, i)
        s.fib(i)
    s.tag("a")
    s.tag("<a>")
'''


def build_model(path, name="ValParam"):
    """Export a model whose cells have a parameter named ``val``.

    ``S`` is a plain space and ``L`` a locked one.  ``twice``, ``prod`` and
    ``fib`` take integers and are cached in arrays; ``tag`` takes a string
    and is cached in a dict.
    """
    import modelx as mx

    m = mx.new_model(name)
    for space in ("S", "L"):
        s = m.new_space(space)
        s.new_cells("twice", formula="lambda val: 2 * val")
        s.new_cells("prod", formula="lambda t, val: t * val")
        s.new_cells("fib", formula=(
            "lambda val: val if val < 2 else fib(val - 1) + fib(val - 2)"))
        s.new_cells("tag", formula='lambda val: "<" + val + ">"')
    m.export(path / (name + "_nomx"), locked_spaces=["L"])
    m.close()
    (path / "sample.py").write_text(SAMPLE)


def method(src, cls, name):
    """The source of method ``name`` of class ``cls`` in ``src``."""
    start = "    def %s(" % name
    lines = (start + src.split("class %s(" % cls)[1].split(start)[1]).split("\n")
    body = [lines[0]]
    for line in lines[1:]:
        if line.strip() and not line.startswith(" " * 8):
            break
        body.append(line)
    return "\n".join(body).rstrip() + "\n"


def test_the_name():
    assert MX_VAL == "_mx_val"


def test_generated_methods(tmp_path):
    """The templates of modelx-cython, and the bodies it keeps from modelx.

    The model is translated, not compiled, so that the test costs seconds.
    """
    build_model(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython",
         str(tmp_path / "ValParam_nomx"),
         "--sample", str(tmp_path / "sample.py"), "--no-spec",
         "--translate-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    src = (tmp_path / "ValParam_nomx_cy" / "_mx_classes.py").read_text(
        encoding="utf-8")

    # cached in an array: the template of modelx-cython
    assert method(src, "_c_S", "twice") == (
        "    def twice(_self, val: _mx_cy.longlong) -> _mx_cy.longlong:\n"
        "        if (0 <= val < 10):\n"
        "            if _self._has_twice[val]:\n"
        "                return _self._v_twice[val]\n"
        "            else:\n"
        "                _mx_val = _self._f_twice(val)\n"
        "                _self._v_twice[val] = _mx_val\n"
        "                _self._has_twice[val] = True\n"
        "                return _mx_val\n"
        "        else:\n"
        '            raise IndexError("array index out of range")\n')

    # the same in a locked space: the other template of modelx-cython
    assert method(src, "_c_L", "twice") == (
        "    def twice(_self, val: _mx_cy.longlong) -> _mx_cy.longlong:\n"
        "        if (0 <= val < 10):\n"
        "            if _mx_sys._mx_load_flag("
        "_mx_cy.address(_self._has_twice[val])):\n"
        "                return _self._v_twice[val]\n"
        "            with _self._mx_lock:\n"
        "                if _self._has_twice[val]:\n"
        "                    return _self._v_twice[val]\n"
        "                _mx_val = _self._f_twice(val)\n"
        "                _self._v_twice[val] = _mx_val\n"
        "                _mx_sys._mx_store_flag("
        "_mx_cy.address(_self._has_twice[val]), True)\n"
        "                return _mx_val\n"
        "        else:\n"
        '            raise IndexError("array index out of range")\n')

    # cached in a dict: the body that modelx exports
    assert method(src, "_c_S", "tag") == (
        "    def tag(_self, val: str) -> str:\n"
        "        if _self._v_tag is None:\n"
        "            _self._v_tag = {}\n"
        "        if val in _self._v_tag:\n"
        "            return _self._v_tag[val]\n"
        "        else:\n"
        "            _mx_val = _self._f_tag(val)\n"
        "            _self._v_tag[val] = _mx_val\n"
        "            return _mx_val\n")

    # no method of the module binds the name of the parameter
    assert not re.search(r"^\s+val\s*=[^=]", src, re.M)
    assert not re.search(r"\bfor val\b|\bas val\b", src)
