"""A frame cell of the Data space read by the items is shared by every item, also when an item cell has the same name.

The scaffold renames a frame cell (and publishes its prepared table) only when no other class of the module has a
member of that name. ``Data.lapse_last_year`` here shares its name with ``P.lapse_last_year``, so it is not renamed;
its reads from the items are still reads of a shared frame: looked up by identity, prepared once, never held back as
a frame an item computes itself (that needs the sample to evaluate the read many times per item). The keyed reads and
the walk over its index are native, and the values are live's.
"""
from forms_probe import compare, lowered

FRAMES = {'lapse_last_year': 'pd.DataFrame({"last_year": [5, 7, 9]}, index=pd.Index([0, 1, 2], name="cell"))'}
CELLS = {
    'lapse_last_year': ('t', 'return data.lapse_last_year().loc[policy_id % 2, "last_year"] + t'),
    'other': ('t', 'return data.lapse_last_year().loc[(policy_id + 1) % 2, "last_year"] * t'),
    'walk': ('t', 'T = data.lapse_last_year()\nreturn sum(int(c) for c in T.index) + t'),
}


def test_a_shared_frame_named_like_an_item_cell_is_read_natively(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3), sample_ids=(1, 2))
    assert not failures, '\n'.join(failures)
    assert lowered(reads, 'lapse_last_year', '.loc[self.policy_id % 2, "last_year"]'), reads
    assert lowered(reads, 'other', '.loc[(self.policy_id + 1) % 2, "last_year"]'), reads
    assert lowered(reads, 'walk', 'for c in T.index'), reads
