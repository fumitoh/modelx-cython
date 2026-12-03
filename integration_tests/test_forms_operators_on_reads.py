"""A cell value read natively is numpy's scalar live (numpy.float64, numpy.int64): every operator on it gives numpy's
result, exactly, also where Python's float or int would differ: a fractional power (C pow, not Cython's complex
path: no 1-ulp difference; NaN for a negative base), a division, floor division or modulo by zero (inf, nan or 0
with numpy's warning, not ZeroDivisionError), comparisons with NaN."""
from forms_probe import compare

FRAMES = {'T': 'pd.DataFrame({"x": [3.0, -3.0, 0.0, float("nan"), 2.5], "n": [3, -3, 0, 7, 2]}, '
               'index=pd.Index([0, 1, 2, 3, 4], name="k"))'}
X = 'data.T().loc[policy_id, "x"]'
N = 'data.T().loc[policy_id, "n"]'
CELLS = {
    'pow_half': ('', f'return {X} ** 0.5'),
    'pow_half_local': ('', f'v = {X} ** 0.5\nreturn v + 0.0'),
    'pow_third_sum': ('t', f'return {X} ** (1.0 / 3.0) + t'),
    'pow_neg': ('', f'return {X} ** -1.0'),
    'div_by': ('', f'return 1.0 / {X}'),
    'div': ('', f'return {X} / 2.0'),
    'floordiv_by': ('', f'return 7.0 // {X}'),
    'mod_by': ('', f'return 7.0 % {X}'),
    'mod': ('', f'return {X} % 2.0'),
    'gt_nan': ('', f'return 1.0 if {X} > 0.0 else 0.0'),
    'ne_self': ('', f'return 1.0 if {X} != {X} else 0.0'),
    'int_floordiv_by': ('', f'return 7 // {N}'),
    'int_mod_by': ('', f'return 7 % {N}'),
    'int_div_by': ('', f'return 7 / {N}'),
}


def test_operators_on_a_read_give_numpys_results(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(0, 1, 2, 3, 4))
    assert not failures, '\n'.join(failures)
