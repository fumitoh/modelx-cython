"""A key part that pandas takes as list-like selects rows: a range, an ExtensionArray (pd.array), a Categorical, a
dict view, a frozenset, a generator's list. The read is then pandas' own (a selection), not a lookup of one label, and
the value or error is live's."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="k"))'}
KEY = ('', 'return [range(2), pd.array([0, 1]), pd.Categorical([0, 1]), {0: "a", 1: "b"}.keys(), '
           '{0: "a"}.values(), frozenset([0]), np.array([1, 2]), 1][policy_id]')
CELLS = {
    'key': KEY,
    'read': ('', 'return data.T().loc[key(), "x"]'),
    'read_sum': ('', 'return float(data.T().loc[key(), "x"].sum())'),
}


def test_a_list_like_key_selects_rows_as_live(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=tuple(range(8)))
    assert not failures, '\n'.join(failures)
