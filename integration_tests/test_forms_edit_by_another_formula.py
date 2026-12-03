"""A table that is a cell's value is assumed fixed once it is first read: a formula that edits
one in place is the model's error, not followed by the other cells' compiled reads. The build warns about it, naming
the cell and the table, and the editing formula's own reads of the table stay pandas, so that it sees its own edit."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="k"))'}
CELLS = {
    'a_mut': ('t', 'df = data.T()\ndf.loc[policy_id % 3, "x"] = 100.0 + t\nreturn df.loc[policy_id % 3, "x"]'),
    'b_read': ('t', 'return data.T().loc[(policy_id + 1) % 3, "x"] + t'),
}


def test_an_edit_of_a_cells_table_is_warned_about_and_seen_by_its_formula(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, {'a_mut': CELLS['a_mut']}, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)        # the editing formula reads its own edit, as live
    log = (tmp_path / 'build.log').read_text(encoding='utf-8')
    assert 'P.a_mut edits a table in place (self.data.T())' in log, log


def test_an_edit_through_a_reference_is_warned_about(tmp_path):
    cells = {'a_mut': ('', 'data.raw_T.loc[policy_id % 3, "x"] = 200.0\nreturn 0.0'), 'b_read': CELLS['b_read']}
    compare(tmp_path, FRAMES, cells, ids=(1,))
    log = (tmp_path / 'build.log').read_text(encoding='utf-8')
    assert 'P.a_mut edits a table in place (an object it cannot name' in log, log
