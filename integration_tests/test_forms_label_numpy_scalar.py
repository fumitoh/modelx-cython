"""An index label or extreme read natively keeps numpy's rules where its use differs from a C integer's: pandas gives
``numpy.int64`` for ``T.index[0]``, ``T.index.max()``, ``T.index.min()`` and ``sub.index.asof(t)``. A negative
integer power of it raises ValueError, as live; its type is numpy's. Where the use does not differ (a comparison, a
key, ``int()``), the read stays a C integer; ``int()`` of it is
Python's int, as live. A part of a MultiIndex's extreme is numpy.int64 when the index is monotonic increasing (pandas
returns its end row's labels) and a Python int otherwise (pandas' tuple of Python ints)."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([2, 4, 6], name="k"))',
          'M': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.MultiIndex.from_tuples([(0, 2), (0, 4), (1, 6)], '
               'names=["s", "t"]))',
          'G': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.MultiIndex.from_tuples([("A", 2), ("A", 4), ("B", 6)], '
               'names=["p", "t"]))',
          'U': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.MultiIndex.from_tuples([("A", 2), ("A", 4), ("B", 6)], '
               'names=["p", "t"])).iloc[[2, 0, 1]]'}
CELLS = {
    'first_power': ('t', 'return float(data.T().index[0] ** -1) + t'),
    'max_power': ('t', 'return float(data.T().index.max() ** -2) + t'),
    'min_type': ('', 'return type(data.T().index.min()).__name__'),
    'asof_power': ('t', 'sub = data.M().loc[policy_id % 2]\nreturn float(sub.index.asof(t + 4) ** -1)'),
    'first_type': ('', 'return type(data.T().index[0]).__name__'),
    'max_compare': ('t', 'return 1.0 if data.T().index.max() > t else 0.0'),
    'first_int': ('t', 'return int(data.T().index[0]) * 2 + t'),
    'first_int_type': ('', 'return type(int(data.T().index[0])).__name__'),
    'max_int_type': ('', 'return type(int(data.T().index.max())).__name__'),
    'view_labels': ('t', 'sub = data.M().loc[policy_id % 2]\n'
                         'return repr((int(sub.index[0]), int(sub.index[-1]), sub.index[t % len(sub.index)]))'),
    'builtin_extremes': ('t', 'T = data.T()\nreturn repr((max(T.index), min(T.index), T.index.max(), T.index.min() + t))'),
    'part_extremes': ('t', 'T = data.M()\nreturn repr((T.index.max()[1], T.index.min()[1] + t, T.index.max()[0]))'),
    'part_extremes_mixed': ('t', 'T = data.G()\nreturn repr((T.index.max()[1], T.index.min()[1] + t, T.index.max()[0]))'),
    'part_extremes_unordered': ('t', 'T = data.U()\nreturn repr((T.index.max()[1], T.index.min()[1] + t, T.index.max()[0]))'),
    'walk_extreme': ('t', 'T = data.M()\nreturn repr((max(b for a, b in T.index), min(b for a, b in T.index) - t))'),
}


def test_a_label_read_keeps_numpys_rules(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2))
    assert not failures, '\n'.join(failures)
