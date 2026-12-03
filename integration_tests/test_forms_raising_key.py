"""A key that raises when it is evaluated raises in a membership test and in a read, as live: the hold of a key part
fixed per item remembers that its evaluation raised (not that the label is absent), and the test then runs on pandas,
which evaluates the key again and raises its error."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=pd.Index([-3, -2, 2, 6], name="k"))',
          'U': 'pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=pd.MultiIndex.from_tuples('
               '[(-3, 0), (-2, 0), (2, 1), (6, 1)], names=["k", "s"]))'}
CELLS = {
    'key2': ('', 'return 6 // (policy_id - 3)'),
    'listed': ('', 'return [policy_id]'),
    'member': ('t', 'return 1.0 if key2() in data.T().index else 2.0 + t'),
    'member_not': ('t', 'return 1.0 if key2() not in data.T().index else 2.0 + t'),
    'member_pair': ('t', 'return 1.0 if (key2(), t % 2) in data.U().index else 2.0'),
    'member_prefix': ('t', 'return 1.0 if key2() in data.U().index else 2.0 + t'),
    'read': ('t', 'return data.T().loc[key2(), "x"] + t'),
    'member_list': ('t', 'return 1.0 if listed() in data.T().index else 2.0 + t'),
}


def test_a_key_that_raises_raises_as_live(tmp_path):
    # policy_id 3: key2() divides by zero; listed() is never hashable
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3, 6), sample_ids=(1, 2))
    assert not failures, '\n'.join(failures)
