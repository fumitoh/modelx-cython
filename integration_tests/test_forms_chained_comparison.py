"""A chained comparison compiles to the result and error of live: Cython does not check the truth test of the first
pair of a chain of Python objects, so ``T["x"] > 0.5 not in T.index`` (a Series has no truth value) returned a value
with the ValueError pending (SystemError) or freed the Series twice (a crash at a later garbage collection). Each
operand is evaluated once and in order, and a false pair ends the chain before the next operand is evaluated."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="k"))'}
CELLS = {
    'series_chain': ('t', 'T = data.T()\nreturn T["x"] > 0.5 not in T.index'),
    'array_chain': ('t', 'return np.array([1.0, 2.0]) < t < 3'),
    'number_chain': ('t', 'return 0 <= t < 2 <= 2'),
    'evaluated_once': ('t', 'seen = []\nreturn repr((0 <= (seen.append(1) or t) < 2, len(seen)))'),
    'short_circuit': ('t', 'return 5 < t < data.T().loc[99, "x"]'),
    'read_in_chain': ('t', 'T = data.T()\nreturn float(T["x"].sum()) if 0.0 <= T.loc[t, "x"] < 2.5 else -1.0'),
}


def test_a_chained_comparison_is_live(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2))
    assert not failures, '\n'.join(failures)
