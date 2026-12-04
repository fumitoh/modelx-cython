# Table reads

A model that keeps its tables in pandas DataFrames reads them in its formulas, often once per cell call:
`rates.loc[(plan, age), "q"]`. mx2cy compiles such reads to native reads of a *prepared table*. This is an index of
the frame's labels and a copy of its number columns, made once per frame when the frame is first read. The pandas
expression stays in the compiled code as the fallback, so a frame that does not fit the compiled read is read by
pandas.

## What is compiled

The frame is a Cell's value or a Reference: a DataFrame or Series with a unique index of int, float or text labels.
The reads are:
- a keyed read: `T.loc[key, "col"]`, `T.at[key, "col"]`, `T["col"][key]`, with a key of one label per level (up to six
  levels), and a float64, int64 or object column;
- a row read: `row = T.loc[key]` followed by `row["col"]`;
- membership: `key in T.index`;
- a step lookup: `T.index.asof(x)`;
- an index label or extreme: `T.index[i]`, `T.index.max()`, `T.index.min()`, `T.index.max()[k]`;
- a sub-table: `sub = T.loc[prefix]`, then reads, membership and walks over `sub.index`;
- walks over an index: `for k in T.index`, a comprehension over `T.index`, and `max(...)` or `min(...)` of one.

A read that selects several rows (a list, an array, a mask, a slice or any list-like key) is pandas' own. The build
report `_mx_table_reads.json` in the compiled package lists each read, its form, and the run-time conditions under
which it falls back to pandas. Reads left on pandas in a cell with arguments are warned about.

## Switches

The spec's `policy` section:
- `prepared_tables` (default true): compile table reads as described here. False leaves every read on pandas and
  writes no build report.
- `typed_table_reads` (default true): allow inlining a row Cell (`return T.loc[key]`) into the field reads of its
  callers.
- `strict_tables` (default false; true with the environment variable `MX_CY_STRICT_TABLES=1`): a table read left on
  pandas in a cell with arguments stops the build instead of being warned about.
- `strict_lowering` (default false): an internal error of the read compiler stops the build. By default the formula
  is compiled as written, with its reads on pandas, and the build report says so.

pandas 2.2.2 or later is required (the `tables` extra).

## Limits

A compiled read gives the value and the type that the same read gives in modelx, or it raises. These cases raise or
differ:
- **int64 arithmetic wraps.** A native int64 read is a C `long long`. Arithmetic on it wraps past 2**63, as numpy's
  int64 does, where a Python int would grow.
- **Tables are assumed fixed.** A table that is a Cell's value or a Reference is prepared once and read natively
  from then on.
  - A formula that edits such a table in place (`T.loc[k, "q"] = x`, `T.sort_values(inplace=True)`, ...) is warned
    about at build time: other cells' compiled reads do not see the edit.
  - A formula's own copy (`T.copy()`, a filter or merge result, `pd.DataFrame(...)`) may be edited freely.
- **A typed read raises where pandas returns NaN or an object.**
  - The int extreme of an empty index (`T.index.max()` of no rows) raises ValueError where pandas returns NaN.
  - The same holds for a column or level whose kind at run time differs from the kind the sample saw.
- **Edits that are not followed.** These in-place edits inside one formula are not detected:
  - an edit through `setattr` or `getattr`, `exec` or `eval`;
  - an edit through an object that holds the table and is shared between cells;
  - a write through the numpy array of `.values` or `.to_numpy()`.
- **Chained comparisons.** Cython does not check the truth test inside a chained comparison of Python objects
  (`a < b < c` where `a < b` is a Series). mx2cy rewrites every chain into `and` of its pairs, except one whose inner
  operand is neither a name nor a literal inside a comprehension's iterable, where Python forbids the rewrite.
