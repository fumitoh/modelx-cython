"""The instance of the exported methods is named ``_self``.

modelx names the instance of the methods it exports ``_self``
(fumitoh/modelx#299), so that a formula can use the name ``self`` for a
parameter or a local variable.  modelx-cython looks for that name,
``MX_SELF``, where it parses, traces and rewrites the exported code, and
writes it in the code and the declarations it generates.
"""
import os
import re
import subprocess
import sys

from modelx_cython.consts import MX_SELF


SAMPLE = '''\
from SelfName_nomx import mx_model as m

for i in range(1, 4):
    m.S.param(i)
    m.S.local_var(i)
    m.S.reads_self(i)
    m.P[i].twice()
'''


def test_the_name():
    assert MX_SELF == "_self"


def test_formulas_that_use_self_and__self(tmp_path):
    """``self`` as a parameter and as a local variable, and ``_self`` read.

    The model is translated, not compiled, so that the test costs seconds.
    The instance is ``_self`` in every method and in every declaration, and
    the parameter named ``self`` is typed like any other parameter.
    """
    import modelx as mx

    m = mx.new_model("SelfName")
    s = m.new_space("S")
    s.new_cells("a", formula="lambda x: 10.0 * x")
    s.new_cells("param", formula="lambda self: a(self) + self")
    s.new_cells("local_var", formula=(
        "def local_var(x):\n"
        "    self = x + 1\n"
        "    return a(self)"))
    s.new_cells("reads_self", formula="lambda x: _self.a(x) + 1")
    p = m.new_space("P", formula="lambda self: None")
    p.new_cells("twice", formula="lambda: 2 * self")
    m.export(tmp_path / "SelfName_nomx")
    m.close()
    (tmp_path / "sample.py").write_text(SAMPLE)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "modelx_cython",
         str(tmp_path / "SelfName_nomx"),
         "--sample", str(tmp_path / "sample.py"), "--no-spec",
         "--translate-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    out = tmp_path / "SelfName_nomx_cy"
    src = (out / "_mx_classes.py").read_text(encoding="utf-8")
    pxd = (out / "_mx_classes.pxd").read_text(encoding="utf-8")

    # the formulas
    assert ("    def _f_param(_self, self: _mx_cy.longlong) -> _mx_cy.double:\n"
            "        return _self.a(self) + self\n") in src
    assert ("    def _f_local_var(_self, x: _mx_cy.longlong) -> _mx_cy.double:\n"
            "        self = x + 1\n"
            "        return _self.a(self)\n") in src
    assert ("    def _f_reads_self(_self, x: _mx_cy.longlong) -> _mx_cy.double:\n"
            "        return _self.a(x) + 1\n") in src
    # a parameter of a Space named self
    assert "    def __call__(_self, self: _mx_cy.longlong):\n" in src

    # the declarations
    assert "    cdef double _f_param(_c_S _self, long long self)\n" in pxd
    assert "    cpdef double param(_c_S _self, long long self)\n" in pxd
    assert "    cpdef long long twice(_c_P _self)\n" in pxd
    assert ("    cpdef _mx_copy_refs(_c_S _self, object base, "
            "object base_root)\n") in pxd

    # no method and no declaration is left with self as its instance
    assert not re.search(r"def \w+\(self\b", src)
    assert set(re.findall(r"\(_c_\w+ (\w+)", pxd)) == {"_self"}
