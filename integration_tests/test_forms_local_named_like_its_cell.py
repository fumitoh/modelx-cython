"""A frame local named like the Cell it is bound from (``M = data.M()``): the pandas branch of a lowered read puts the
Cell call in place of the local, and must not also rename the Cell's attribute (``self.data.M()`` became
``self.data.self.data.M()()``, which stopped the build with an AttributeError)."""
from forms_probe import compare

FRAMES = {'M': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.MultiIndex.from_tuples([(0, 2), (0, 4), (1, 6)], '
               'names=["s", "t"]))'}
CELLS = {
    'part': ('t', 'M = data.M()\nreturn M.index.max()[1] + t'),
    'walk': ('t', 'M = data.M()\nreturn max(b for a, b in M.index) - t'),
    'read': ('t', 'M = data.M()\nreturn M.loc[(0, 2 + 2 * (t % 2)), "x"]'),
}


def test_a_local_named_like_its_cell_compiles_as_live(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1,))
    assert not failures, '\n'.join(failures)
