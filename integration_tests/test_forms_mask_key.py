"""A key part that is a comparison or a boolean mask selects rows by a condition: the read is pandas' own, from its
text alone. The sample never reaches these reads (policies 3 and 4 only), so nothing but the text decides."""
from forms_probe import compare, lowered

FRAMES = {
    'F': 'pd.DataFrame({"sa": [100.0, 200.0, 300.0, 400.0], "rate": [0.01, 0.02, 0.03, 0.04]}, '
         'index=pd.Index([1, 2, 3, 4], name="policy_id"))',
    'G': 'pd.DataFrame({"rate": [0.1, 0.2, 0.3, 0.4]}, '
         'index=pd.MultiIndex.from_tuples([(1, 0), (1, 1), (2, 0), (2, 1)], names=["k", "s"]))',
}
CELLS = {
    'masked': ('t', 'T = data.F()\nif policy_id < 3:\n    return T.loc[policy_id, "rate"]\n'
                    'return float(T.loc[T["sa"] > 100.0 * t, "rate"].sum())'),
    'both': ('t', 'T = data.F()\nif policy_id < 3:\n    return T.loc[policy_id, "rate"]\n'
                  'return float(T.loc[(T["sa"] > 100.0) & ~(T["rate"] > 0.035), "rate"].sum())'),
    'part': ('t', 'G = data.G()\nif policy_id < 3:\n    return G.loc[(1, t % 2), "rate"]\n'
                  'return float(G.loc[(G.index.get_level_values(0) > 1, slice(None)), "rate"].sum())'),
    'plain': ('t', 'return data.F().loc[policy_id, "rate"] * t'),
}


def test_a_masked_key_is_pandas_from_its_text(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3, 4), sample_ids=(1, 2))
    assert not failures, '\n'.join(failures)
    for cell, text in (('masked', 'T["sa"] > 100.0 * t'), ('both', '~(T["rate"] > 0.035)'),
                       ('part', 'get_level_values(0) > 1')):
        assert not lowered(reads, cell, text), (cell, reads)
        assert any(text in entry['expression'] and entry.get('reason') == 'a key part selects several rows'
                   for name, entries in reads.items() if name.endswith('.' + cell) for entry in entries), (cell, reads)
    assert lowered(reads, 'plain', 'loc[self.policy_id, "rate"]'), reads
