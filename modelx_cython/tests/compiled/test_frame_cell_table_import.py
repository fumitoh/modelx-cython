"""A frame cell read by row is bound through the table runtime: the compiled module imports it.

The prepared table of a Data frame cell is published with ``_mx_table_cells.bind_frame``, a call added by
table_cells.finish, the last pass. The module must import the table runtime for that call; the model builds
and its values equal live.
"""
import json
import subprocess
import sys
import textwrap

import modelx as mx
import pandas as pd
import pytest

from modelx_cython.frame_reads import PREPARE_MIN_EVALUATIONS, PROVIDER
from modelx_cython.helpers import module_name

PROBE = textwrap.dedent('''\
    import json
    from exported_cy import mx_model as m
    print(json.dumps([[m.Projection[i].sa(), m.Projection[i].rate(t)] for i in (1, 2, 3, 4) for t in range(3)]))
''')


def test_a_frame_cell_read_by_row_imports_the_table_runtime(tmp_path):
    frame = pd.DataFrame({"sa": [100.0, 200.0, 300.0, 400.0], "rate": [0.01, 0.02, 0.03, 0.04]},
                         index=pd.Index([1, 2, 3, 4], name="policy_id"))
    model = mx.new_model("FrameImport")
    try:
        data = model.new_space("Data", refs={"pd": pd})
        data.FRAME = frame
        data.new_cells("points", "def points():\n    return FRAME.copy()\n")
        proj = model.new_space("Projection", formula="lambda policy_id: None", refs={"data": data})
        proj.new_cells("sa", 'lambda: data.points().loc[policy_id, "sa"]')
        proj.new_cells("rate", 'lambda t: data.points().loc[policy_id, "rate"] * (1 + t % 2)')
        live = [[float(proj[i].sa()), float(proj[i].rate(t))] for i in (1, 2, 3, 4) for t in range(3)]
        model.export(tmp_path / "exported")
    finally:
        model.close()
    (tmp_path / "sample.py").write_text(
        "from exported import mx_model as m\n"
        "for i in (1, 2, 3, 4):\n    m.Projection[i].sa()\n    for t in range(3):\n        m.Projection[i].rate(t)\n",
        encoding="utf-8")
    subprocess.run([sys.executable, "-m", "modelx_cython", "exported", "--sample", "sample.py", "--no-spec"],
                   cwd=tmp_path, check=True, capture_output=True)
    source = (tmp_path / "exported_cy" / "_mx_classes.py").read_text(encoding="utf-8")
    assert "_mx_table_cells.bind_frame(" in source, "the model does not exercise the frame-cell bind"
    out = json.loads(subprocess.run([sys.executable, "-c", PROBE], cwd=tmp_path, check=True,
                                    capture_output=True, text=True).stdout)
    assert out == live


CROSS_MODULE_PROBE = textwrap.dedent('''\
    import json
    from exported_cy import mx_model as m
    from modelx_cython.runtime import table_cells

    package = "exported_cy"
    bind = table_cells._binders[package]
    renew = table_cells._renewers[package]
    bound, renewed = [], []

    def record_bind(frame):
        result = bind(frame)
        bound.append((frame, result))
        return result

    def record_renew():
        renew()
        renewed.append(True)

    table_cells.register_prepared(record_bind, package, record_renew)
    frame = m.Data.points()
    assert bound[-1][0] is frame and bound[-1][1] is not None
    assert m.Data.points() is frame
    first = [m.Policies.Projection[i].rate(t) for i in (1, 2) for t in (0, 1)]

    other = type(m)()
    assert renewed
    other_frame = other.Data.points()
    assert bound[-1][0] is other_frame and bound[-1][1] is not None
    assert other_frame is not frame
    second = [other.Policies.Projection[i].rate(t) for i in (1, 2) for t in (0, 1)]
    import pandas as pd
    fallback = type(m)()
    fallback.Data.FRAME = pd.DataFrame({'rate': [3.0, 4.0]}, index=[1, 2], dtype='float32')
    fallback_frame = fallback.Data.points()
    pandas_loc, pandas_reads = pd.DataFrame.loc, []

    def record_loc(frame):
        if frame is fallback_frame:
            pandas_reads.append(True)
        return pandas_loc.__get__(frame, type(frame))

    pd.DataFrame.loc = property(record_loc)
    third = [fallback.Policies.Projection[i].rate(t) for i in (1, 2) for t in (0, 1)]
    assert pandas_reads
    print(json.dumps([first, second, third]))
''')


NO_PROVIDER_PROBE = textwrap.dedent('''\
    import json
    from exported_cy import mx_model as m
    from modelx_cython.runtime import table_cells

    assert "exported_cy" not in table_cells._binders
    frame = m.Data.points()
    assert m.Data.points[()] is frame
    assert frame.loc[2, "rate"] == 0.02
    print(json.dumps([m.Policies.Projection[i].rate(t) for i in (1, 2) for t in (0, 1)]))
''')


@pytest.mark.parametrize('keyed_read', [False, True])
def test_prepared_provider_requires_a_reader_in_the_package(tmp_path, keyed_read):
    frame = pd.DataFrame({'rate': [0.01, 0.02]}, index=pd.Index([1, 2], name='policy_id'))
    model = mx.new_model('FrameProvider')
    try:
        data = model.new_space('Data')
        data.FRAME = frame
        data.new_cells('points', 'lambda: FRAME.copy()')
        data.new_cells('scalar', 'lambda: 1')
        policies = model.new_space('Policies')
        projection = policies.new_space('Projection', formula='lambda policy_id: None', refs={'data': data})
        formula = 'lambda t: data.points().loc[policy_id, "rate"] * (1 + t)' if keyed_read else 'lambda t: t + 1'
        projection.new_cells('rate', formula)
        live = [projection[i].rate(t) for i in (1, 2) for t in (0, 1)]
        model.export(tmp_path / 'exported')
    finally:
        model.close()
    (tmp_path / 'sample.py').write_text(
        'from exported import mx_model as m\n'
        'm.Data.points()\n'
        'm.Data.scalar()\n'
        'for i in (1, 2):\n'
        f'    for t in range({PREPARE_MIN_EVALUATIONS}):\n'
        '        m.Policies.Projection[i].rate(t)\n', encoding='utf-8')
    command = [sys.executable, '-m', 'modelx_cython', 'exported', '--sample', 'sample.py', '--no-spec']
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)

    package = tmp_path / 'exported_cy'
    alias = module_name(PROVIDER)
    setup = (tmp_path / 'setup.py').read_text(encoding='utf-8')
    producer = (package / '_mx_classes.py').read_text(encoding='utf-8')
    reader = (package / '_m_Policies' / '_mx_classes.py').read_text(encoding='utf-8')
    assert '_mx_table_cells.bind_frame(' in producer
    report = json.loads((package / '_mx_table_reads.json').read_text(encoding='utf-8'))
    assert ('Data.points' in report['_prepared_at_bind']) is keyed_read
    if not keyed_read:
        assert not report['_prepared_at_bind']
    assert (f'{alias}.pyx' in setup) is keyed_read
    for suffix in ('.pyx', '.pxd'):
        assert (package / (alias + suffix)).is_file() is keyed_read
    assert (f'from cython.cimports.exported_cy import {alias}' in producer) is keyed_read
    assert (f'{alias}.' in reader) is keyed_read
    probe = CROSS_MODULE_PROBE if keyed_read else NO_PROVIDER_PROBE
    output = subprocess.run([sys.executable, '-c', probe], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert json.loads(output.stdout) == ([live, live, [3.0, 6.0, 4.0, 8.0]] if keyed_read else live)
