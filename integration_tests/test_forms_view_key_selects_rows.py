"""A key part of a view's read or of a view's prefix that is not one label (an index, a list, an array) is pandas' own:
the read selects rows or raises as live, never a lookup of the value as a label (an unhashable key raised TypeError
where live raises KeyError, or selects rows). The test of a prefix binds no name: a walk evaluates the prefix in a
comprehension's iterable."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"q": [float(i) for i in range(8)]}, index=pd.MultiIndex.from_product('
               '[["A", "B"], [20, 21, 22, 23]], names=["plan", "age"]))'}
CELLS = {
    'read_by_index': ('t', 'T = data.T()\nsub = T.loc[("A", "B")[t % 2]]\nreturn sub.loc[T.index, "q"]'),
    'read_by_list': ('t', 'T = data.T()\nsub = T.loc[("A", "B")[t % 2]]\nreturn float(sub.loc[[20, 21 + t], "q"].sum())'),
    'read_by_array': ('t', 'T = data.T()\nsub = T.loc["A"]\nreturn float(sub.loc[np.array([20, 22]), "q"].sum()) + t'),
    'prefix_list': ('t', 'T = data.T()\nsub = T.loc[["A", "B"][: 1 + t % 2]]\nreturn float(sub.loc[("A", 20), "q"])'),
    'prefix_inline_list': ('t', 'T = data.T()\nreturn float(T.loc[["A", "B"][: 1 + t % 2]].loc[("A", 21), "q"])'),
    'prefix_label': ('t', 'T = data.T()\nsub = T.loc[("A", "B")[t % 2]]\nreturn float(sub.loc[20 + t, "q"])'),
    'walk_prefix': ('t', 'T = data.T()\nreturn repr([k for k in T.loc[("A", "B")[t % 2]].index])'),
    'walk_list_prefix': ('t', 'T = data.T()\nreturn repr([k for k in T.loc[["A", "B"][: 1 + t % 2]].index])'),
}


def test_a_view_key_that_selects_rows_is_live(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2))
    assert not failures, '\n'.join(failures)
