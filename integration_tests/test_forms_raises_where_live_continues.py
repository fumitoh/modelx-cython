"""The documented limit: where a native read's C type cannot hold what live returns, the compiled cell raises and
never returns another value. The extreme of an empty int index is NaN live (``T.index.max()`` of no rows); the
compiled read is a C integer, so the call raises ValueError. A non-empty index reads as live."""
from forms_probe import compare

FRAMES = {'E': 'pd.DataFrame({"x": pd.Series([], dtype=float)}, index=pd.Index([], dtype="int64", name="k"))',
          'T': 'pd.DataFrame({"x": [1.0, 2.0]}, index=pd.Index([3, 5], name="k"))'}
CELLS = {
    'empty_max': ('t', 'return float(data.E().index.max()) + t'),
    'empty_min_cmp': ('t', 'return 1.0 if data.E().index.min() > t else 0.0'),
    'max': ('t', 'return float(data.T().index.max()) + t'),
}


def test_an_empty_extreme_raises_and_never_returns_another_value(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1,))
    assert all(".empty_" in line and "compiled ['raise', " in line for line in failures), '\n'.join(failures)
    assert any(".empty_max(" in line for line in failures), failures     # live returns nan, compiled raises
