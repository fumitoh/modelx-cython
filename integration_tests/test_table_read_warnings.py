"""The reporting contract of table reads, from the model text (no sample decides it):

(i) a read left on pandas in a per-step Cell (one with arguments) warns at build time, naming the Cell, and is in
the read audit; strict table mode turns it into a build failure. A read left on pandas in a per-policy Cell is only
in the audit. Pandas operations (a column selection, ``.index``, a method) are listed apart.
(ii) a read compiled behind a run-time test (native path and pandas fallback) is listed in the build report of
lowered reads, with its Cell, and gives no warning.
(iii) nothing is counted at run time.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

MODEL = '''\
import modelx as mx
import pandas as pd

FRAME = pd.DataFrame({"sa": [100.0, 200.0, 300.0, 400.0], "rate": [0.01, 0.02, 0.03, 0.04]},
                     index=pd.Index([1, 2, 3, 4], name="policy_id"))


def build():
    model = mx.new_model("Warn")
    data = model.new_space("Data")
    data.raw = FRAME
    data.new_cells("points", "def points():\\n    return raw.copy()\\n")
    proj = model.new_space("Projection", refs={"data": data})
    proj.new_cells("masked", "def masked(t):\\n    T = data.points()\\n"
                             "    return float(T.loc[T['sa'] > 100.0 * t, 'rate'].sum())\\n")
    proj.new_cells("once", "def once():\\n    T = data.points()\\n"
                           "    return float(T.loc[T['sa'] > 150.0, 'rate'].sum())\\n")
    proj.new_cells("nested_key", "def nested_key(t):\\n    T = data.points()\\n"
                                 "    return T.loc[T.index.get_loc(t) + 1, 'rate']\\n")
    return model
'''


@pytest.mark.parametrize('strict_tables', [False, True], ids=['warning', 'strict'])
def test_mask_read_in_a_per_step_cell_warns(tmp_path, strict_tables):
    (tmp_path / 'warn_model.py').write_text(MODEL, encoding='utf-8')
    (tmp_path / 'build_model.py').write_text(textwrap.dedent('''\
        from warn_model import build
        m = build()
        m.export("warn_nomx", locked_spaces=["Data"])
        m.close()
        '''), encoding='utf-8')
    (tmp_path / 'sample.py').write_text(
        'from warn_nomx import mx_model\nfor t in range(3):\n    mx_model.Projection.masked(t)\n'
        '    mx_model.Projection.nested_key(t + 1)\n'
        'mx_model.Projection.once()\n', encoding='utf-8')

    def run(*args, env=None):
        return subprocess.run([sys.executable, *args], cwd=tmp_path, env=env, timeout=1200,
                              capture_output=True, text=True)

    built = run('build_model.py')
    assert built.returncode == 0, built.stdout + built.stderr
    env = {**os.environ, 'MX_CY_STRICT_TABLES': '1' if strict_tables else '0'}
    done = run('-m', 'modelx_cython', 'warn_nomx', '--sample', 'sample.py', '--no-spec', '--translate-only', env=env)
    log = done.stdout + done.stderr
    if strict_tables:
        assert done.returncode != 0, log
        diagnostics = [line for line in log.splitlines()
                       if line.startswith('modelx_cython.cli.HandlerError: strict_tables:')]
        assert len(diagnostics) == 1, log
        assert "Projection.masked: T.loc[T['sa'] > 100.0 * t, 'rate']" in diagnostics[0], log
        assert 'Projection.once' not in diagnostics[0] and 'Projection.nested_key' not in diagnostics[0], log
        return

    assert done.returncode == 0, log
    warnings = [line for line in log.splitlines() if 'table read left on pandas in a per-step cell' in line]
    assert len(warnings) == 1 and 'masked' in warnings[0] and "T['sa'] > 100.0 * t" in warnings[0], log[-4000:]
    compiled = tmp_path / 'warn_nomx_cy'
    audit = json.loads((compiled / '_mx_read_audit.json').read_text(encoding='utf-8'))
    lowered = json.loads((compiled / '_mx_table_reads.json').read_text(encoding='utf-8'))
    entries = {cell.rsplit('.', 1)[-1]: es for cell, es in audit.items() if cell != '_summary'}
    for cell, per_step in [('masked', True), ('once', False)]:
        reads = [entry for entry in entries[cell] if not entry.get('pandas_operation')]
        assert [(entry['per_step'], entry['reason']) for entry in reads] == [
            (per_step, 'a key part selects several rows')], audit
        assert "T.loc[T['sa'] > " in reads[0]['expression'], audit
        operations = [entry for entry in entries[cell] if entry.get('pandas_operation')]
        assert [(entry['expression'], entry['per_step']) for entry in operations] == [("T['sa']", per_step)], audit
    assert 'evaluations' not in json.dumps(audit) and 'sample' not in json.dumps(audit['_summary']), audit
    assert audit['_summary'] == {'lowered': 1, 'left_on_pandas_per_step': 1, 'left_on_pandas_per_policy': 1,
                                 'pandas_operations_per_step': 2, 'pandas_operations_per_policy': 2}, audit
    # Data.points copies its Reference (a per-policy pandas operation of a sub-table cell)
    assert [entry['expression'] for entry in entries['points']] == ['self.raw.copy()'], audit
    # (ii) the guarded read of nested_key: in the build report of lowered reads, not in the audit, no warning
    guarded = [read for cell, reads in lowered.items() if cell.endswith('.nested_key') for read in reads]
    assert [read['form'] for read in guarded] == ['L1'] and guarded[0].get('pandas_when'), lowered
    assert [(entry['expression'], entry.get('pandas_operation')) for entry in entries['nested_key']] == [
        ('T.index.get_loc(t)', True)], audit
