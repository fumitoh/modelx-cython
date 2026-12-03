"""On a float64 index level pandas finds only a number (an int or a float, numpy's included, not a bool): a complex,
Decimal or Fraction key equal to a label is absent (KeyError, ``in`` False), and so it is for the native reads."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [1.0, 1.5, 2.0]}, index=pd.Index([0.5, 1.0, 2.0], name="f"))',
          'M': 'pd.DataFrame({"x": [1.0, 1.5, 2.0]}, index=pd.MultiIndex.from_tuples('
               '[(0.5, 0), (1.0, 0), (2.0, 1)], names=["f", "s"]))'}
KEY = ('', 'import decimal, fractions\n'
           'return [1, 1.0, np.int64(1), np.float32(1), True, 1 + 0j, np.complex128(1), decimal.Decimal(1), '
           'fractions.Fraction(1), fractions.Fraction(1, 2), "1"][policy_id]')
CELLS = {
    'key': KEY,
    'read': ('t', 'return data.T().loc[key(), "x"] + t'),
    'member': ('t', 'return 1.0 + t if key() in data.T().index else 0.0'),
    'read_pair': ('t', 'return data.M().loc[(key(), 0), "x"] + t'),
    'member_pair': ('t', 'return 1.0 + t if (key(), 0) in data.M().index else 0.0'),
}


def test_a_key_that_only_equals_a_float_label_is_absent(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=tuple(range(11)))
    assert not failures, '\n'.join(failures)
