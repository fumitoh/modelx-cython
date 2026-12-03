"""Inside one formula, a read that follows an in-place edit of the same frame object sees the edit, exactly as live
(the rule for edits within a formula). Each cell edits its own table (a cell's frame, through an alias) in
one of the ways the scan of edits (FrameReads._mutated) must follow, then reads it; compiled equals live, exactly."""
import math

from forms_probe import compare

CASES = {
    'loop_read_then_edit': 'total = 0.0\nfor i in range(3):\n    total += df.loc[0, "x"]\n    df.loc[0, "x"] = df.loc[0, "x"] + 1.0\nreturn total',
    'comprehension_setitem': '[df.loc.__setitem__((0, "x"), 7.0) for _ in range(1)]\nreturn df.loc[0, "x"]',
    'column_view': 'col = df["x"]\ncol.iloc[0] = 9.0\nreturn df.loc[0, "x"]',
    'chained_assignment': 'df["x"][0] = 9.0\nreturn df.loc[0, "x"]',
    'augmented': 'df.loc[0, "x"] += 5.0\nreturn df.loc[0, "x"]',
    'inplace_method': 'df.rename(index={0: 2, 2: 0}, inplace=True)\nreturn df.loc[0, "x"]',
    'update': 'df.update(df * 3.0)\nreturn df.loc[1, "x"]',
    'pop_insert': 'y = df.pop("y")\ndf.insert(0, "y", y * 2.0)\nreturn df.loc[1, "y"]',
    'del_column': 'del df["y"]\nreturn float(len(df.columns)) + df.loc[1, "x"]',
    'to_numpy_view': 'df.to_numpy()[0, 0] = 5.0\nreturn df.loc[0, "x"]',
    'values_view': 'arr = df.values\narr[0, 0] = 5.0\nreturn df.loc[0, "x"]',
    'container_alias': 'held = [df]\nheld[0].loc[0, "x"] = 7.0\nreturn df.loc[0, "x"]',
    'dict_alias': 'held = {"t": df}\nheld["t"].loc[1, "x"] = 8.0\nreturn df.loc[1, "x"]',
    'pipe_callee': 'df.pipe(lambda d: d.loc.__setitem__((0, "x"), 11.0))\nreturn df.loc[0, "x"]',
    'callee_setitem': 'setter = df.loc.__setitem__\nsetter((0, "x"), 12.0)\nreturn df.loc[0, "x"]',
    'numpy_out': 'np.multiply(df["x"].to_numpy(), 2.0, out=df["x"].to_numpy())\nreturn df.loc[0, "x"]',
    'unbound_setitem': 'type(df).__setitem__(df, "x", df["x"] * 2.0)\nreturn df.loc[1, "x"]',
    'conditional_edit': 'if policy_id % 2:\n    df.loc[0, "x"] = 4.0\nreturn df.loc[0, "x"]',
}
FRAMES = {f'T{i}': 'pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]}, index=pd.Index([0, 1, 2], name="k"))'
          for i in range(len(CASES))}
CELLS = {name: ('', f'df = data.T{i}()\n' + body) for i, (name, body) in enumerate(CASES.items())}


def test_a_read_after_an_edit_in_the_same_formula_sees_it(tmp_path):
    reads, failures = compare(tmp_path, FRAMES, CELLS, ids=(1, 2, 3))
    assert not failures, '\n'.join(failures)
