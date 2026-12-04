"""A frame cell of a child space of an item space is computed per item (each item has its own child space), although
the child's class has no items of its own: its reads are not those of a frame every item shares. A formula evaluated
fewer than PREPARE_MIN_EVALUATIONS times per item reads it on pandas (the preparation per item would not pay), and the
values are live's."""
import json
import subprocess
import sys
import textwrap

MODEL = '''\
import modelx as mx
import pandas as pd


def build():
    model = mx.new_model("ChildOfItem")
    p = model.new_space("P", formula="lambda policy_id: None")
    c = p.new_space("C")
    c.pd = pd
    c.new_cells("T", "def T():\\n    return pd.DataFrame({'x': [policy_id * 1.0, 2.0]}, index=pd.Index([0, 1], name='k'))\\n")
    p.new_cells("read", "def read(t):\\n    return C.T().loc[t % 2, 'x'] + t\\n")
    return model
'''


def test_a_frame_of_a_child_of_an_item_is_read_per_item(tmp_path):
    (tmp_path / 'child_model.py').write_text(MODEL, encoding='utf-8')
    (tmp_path / 'build_model.py').write_text(
        'from child_model import build\nm = build()\nm.export("child_nomx")\nm.close()\n', encoding='utf-8')
    (tmp_path / 'sample.py').write_text(textwrap.dedent('''\
        from child_nomx import mx_model as m
        for i in (1, 2, 3):
            for t in range(3):          # fewer evaluations per item than PREPARE_MIN_EVALUATIONS
                m.P[i].read(t)
        '''), encoding='utf-8')
    (tmp_path / 'spec.py').write_text(repr({'parallel_workers': 1, 'strict_lowering': True}), encoding='utf-8')
    (tmp_path / 'checks.py').write_text(textwrap.dedent('''\
        import json
        from child_model import build
        import child_nomx_cy as c
        compiled, live = type(c.mx_model)(), build()
        print(json.dumps([[compiled.P[i].read(t), live.P[i].read(t)] for i in (1, 2, 3, 4) for t in range(3)]))
        '''), encoding='utf-8')

    def run(*args):
        done = subprocess.run([sys.executable, *args], cwd=tmp_path, timeout=1200, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-6000:]
        return done
    run('build_model.py')
    run('-m', 'modelx_cython', 'child_nomx', '--sample', 'sample.py', '--spec', 'spec.py')
    pairs = json.loads(run('checks.py').stdout.strip().splitlines()[-1])
    assert all(a == b for a, b in pairs), pairs
    reads = json.loads((tmp_path / 'child_nomx_cy' / '_mx_table_reads.json').read_text(encoding='utf-8'))
    lowered = [entry for entries in reads.values() if isinstance(entries, list) for entry in entries
               if isinstance(entry, dict) and 'C.T()' in entry.get('receiver', '') and entry.get('form') != 'pandas']
    assert not lowered, lowered     # read as a frame every item shares
