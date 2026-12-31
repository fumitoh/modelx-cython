"""Build the ItemCap model and export it with the cap code.

``P[i]`` is the Space that the test puts a cap on.  Under a cap the object
of one ItemSpace is given to the next ``i``, so ``P`` has a Cells cached in
each way that modelx-cython caches one: a value left behind by the ``i``
before would show in the values of the next.  ``val`` and ``at`` record
their runs in ``log``, which shows what was calculated again.

Some formulas ask ``P`` itself for ItemSpaces, as ``_space._parent``: for
the next ``i``, for the ``n`` that follow, and for their own.  ``Q[a, b]``
has two parameters, ``Box.Item[n]`` is in a module of its own, ``Empty[n]``
has no Cells, and ``L[x]`` is locked, so it gets no cap code.  ``S[name]``
takes a string: its key is a Python object in the compiled ``__call__``,
where the key of ``P`` is a C integer.

The cap code is generated only when the ``Exporter`` is given
``use_item_cap``, which ``Model.export`` does not have yet.
"""
import pathlib

import numpy as np
import modelx as mx
from modelx.export.exporter import Exporter

work_dir = pathlib.Path(__file__).parent

m = mx.new_model('ItemCap')
m.log = []

data = m.new_space('Data')
data.new_cells('rate', formula='lambda t: 0.01 * t')

p = m.new_space('P', formula='lambda i: None')
p.data = data
p.np = np

# without parameters: a C integer, a C double, a str, a list, an array that
# the script reads, and an array that another Cells reads by element
p.new_cells('val', formula='lambda: log.append(("val", i)) or 10 * i')
p.new_cells('ratio', formula='lambda: i / 4')
p.new_cells('label', formula='lambda: "point %d" % i')
p.new_cells('series', formula='lambda: [i * t for t in range(4)]')
p.new_cells('curve', formula='lambda: np.array([0.5 * i * t for t in range(4)])')
p.new_cells('weights', formula='lambda: np.array([0.1, 0.2, 0.3, 0.4]) * i')

# with integer parameters: C arrays of integers, doubles and booleans, and
# one of two dimensions
p.new_cells('at', formula='lambda t: log.append(("at", i, t)) or i + t')
p.new_cells('pv', formula=(
    'lambda t: 0.0 if t >= 5 else '
    'at(t) * (1.0 - data.rate(t)) + pv(t + 1)'))
p.new_cells('flag', formula='lambda t: (i + t) % 2 == 0')
p.new_cells('both', formula='lambda t, u=1: 0.5 * i * t * u')
p.new_cells('weighted', formula='lambda t: weights()[t] + 1.0')

# in a dict: a parameter that is no integer, and a value that is no number
p.new_cells('tag', formula='lambda name: name + str(i)')
p.new_cells('pair', formula='lambda t: (i, t)')

# without a cache
p.new_cells('raw', formula='lambda t: i * t')
p.raw.is_cached = False

# never called by the sample, so modelx-cython has no types for them
p.new_cells('idle', formula='lambda: 3 * i')
p.new_cells('idle_at', formula='lambda t: 3 * i + t')

# formulas that ask P for ItemSpaces
p.new_cells('next_val', formula='lambda: _space._parent[i + 1].val()')
p.new_cells('chain', formula=(
    'lambda n: 0 if n == 0 else '
    'chain(n - 1) + _space._parent[i + n].val()'))
p.new_cells('own', formula='lambda: _space._parent[i].val() + 1')
p.new_cells('fails', formula='lambda: 1 // (i - i)')
p.new_cells('clears', formula='lambda: _space._parent._mx_clear_items()')
# whether the object is marked as in use, read while it is calculated
p.new_cells('marked', formula='lambda: _space._mx_in_use')
p.marked.is_cached = False

q = m.new_space('Q', formula='lambda a, b=2: None')
q.new_cells('val', formula='lambda: a * b')
q.new_cells('far', formula='lambda: _space._parent[a + 1, b].val()')

box = m.new_space('Box')
item = box.new_space('Item', formula='lambda n: None')
item.new_cells('val', formula='lambda: n + 1')

m.new_space('Empty', formula='lambda n: None')

# a key that is no integer
s = m.new_space('S', formula='lambda name: None')
s.new_cells('val', formula='lambda: name + name')
s.new_cells('after', formula='lambda: _space._parent[name + "~"].val()')

lk = m.new_space('L', formula='lambda x: None')
lk.new_cells('val', formula='lambda: 2 * x')

Exporter(m, work_dir / 'ItemCap_nomx',
         use_item_cap=True, locked_spaces=['L']).export()
m.close()
