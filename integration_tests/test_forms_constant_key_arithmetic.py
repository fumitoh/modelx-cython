"""Numpy's arithmetic on a read whose key is a constant (``T.loc[20.0, "q"]``, ``S.loc["a", "q"]``), a local bound to
one, or a key chosen at run time: a division, floor division or modulo by zero, a fractional power of a negative base,
``0.0 ** -1.0`` and an overflowing power give live's inf, nan or 0, in a C-typed cell and in an object one."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"q": [-2.0, 0.0, 1e300]}, index=pd.Index([20, 21, 22], name="k"))',
          'S': 'pd.DataFrame({"q": [-2.0, 0.0, 1e300]}, index=pd.Index(["a", "b", "c"], name="k"))'}
CELLS = {
    'div': ('t', 'return data.T().loc[20.0, "q"] / 0.0 + t'),
    'floordiv': ('t', 'return data.T().loc[20.0, "q"] // 0.0 + t'),
    'mod': ('t', 'return data.T().loc[20.0, "q"] % 0.0 + t'),
    'neg_pow': ('t', 'return data.T().loc[20.0, "q"] ** 0.5 + t'),
    'zero_pow': ('t', 'return data.T().loc[21.0, "q"] ** -1.0 + t'),
    'big_pow': ('t', 'return data.T().loc[22.0, "q"] ** 2.0 + t'),
    'text_div': ('t', 'return data.S().loc["a", "q"] / 0.0 + t'),
    'text_zero_pow': ('t', 'return data.S().loc["b", "q"] ** -1.0 + t'),
    'obj_div': ('t', 'return repr(data.T().loc[20.0, "q"] / 0.0)'),
    'local_div': ('t', 'x = data.T().loc[20.0, "q"]\nreturn x / 0.0 + t'),
    'var_key_div': ('t', 'k = (20.0, 21.0)[t % 2]\nreturn data.T().loc[k, "q"] / 0.0'),
    'tuple_div': ('t', 'return (data.T().loc[20, "q"] / 0.0, t)'),
}


def test_arithmetic_on_a_constant_key_read_is_numpys(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1,))
    assert not failures, '\n'.join(failures)
