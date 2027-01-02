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

``T[i]`` is a tree: it has the child Spaces ``A``, ``C`` and ``E``, and
``B`` below ``A``.  They are a part of each ItemSpace of ``T``, and go to
the next ``i`` with it.  ``A`` has a Cells cached in each way again, ``C``
is locked, and ``E`` has no Cells.  Under a cap a child Space that is read
from a handle is a handle too.  ``Box.Item[n]`` has the child Space
``Part``, and ``L[x]``, which has no cap code, the child Space ``M``.

The cap code is generated only when the model is exported with
``use_item_cap=True``, an option of ``Model.export``.
"""
import pathlib

import numpy as np
import modelx as mx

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
item.new_space('Part').new_cells('val', formula='lambda: 2 * n')

m.new_space('Empty', formula='lambda n: None')

# a key that is no integer
s = m.new_space('S', formula='lambda name: None')
s.new_cells('val', formula='lambda: name + name')
s.new_cells('after', formula='lambda: _space._parent[name + "~"].val()')

lk = m.new_space('L', formula='lambda x: None')
lk.new_cells('val', formula='lambda: 2 * x')
lk.new_space('M').new_cells('val', formula='lambda: 3 * x')

# a tree
t = m.new_space('T', formula='lambda i: None')
t.new_cells('val', formula='lambda: log.append(("T.val", i)) or 7 * i')
t.new_cells('total', formula=(
    'lambda: val() + A.val() + A.rate(2) + A.B.up(1) + C.at(3)'))

a = t.new_space('A')
a.np = np
# a C integer, C arrays of doubles and of integers, a str, an array, a dict
# and no cache
a.new_cells('val', formula='lambda: log.append(("A.val", i)) or i + 1')
a.new_cells('rate', formula='lambda t: 0.5 * i * t')
a.new_cells('count', formula='lambda t: i + 10 * t')
a.new_cells('label', formula='lambda: "<%d>" % i')
a.new_cells('curve', formula='lambda: np.array([1.5 * i * t for t in range(3)])')
a.new_cells('tag', formula='lambda name: name + str(i)')
a.new_cells('raw', formula='lambda t: i * t')
a.raw.is_cached = False
a.new_cells('idle', formula='lambda: 5 * i')
# formulas that go up the tree: to the ItemSpace, and to T itself for the
# next i, whose child Space is then read from a handle
a.new_cells('up', formula='lambda: _space._parent.val() + 1')
a.new_cells('next_val', formula=(
    'lambda: _space._parent._parent[i + 1].A.val()'))
a.new_cells('marked', formula='lambda: _space._parent._mx_in_use')
a.marked.is_cached = False
a.new_cells('fails', formula='lambda: 1 // (i - i)')

b = a.new_space('B')
b.new_cells('val', formula='lambda: 1000 * i')
b.new_cells('up', formula='lambda t: _space._parent.rate(t) + 0.25')

c = t.new_space('C')
c.a = a
c.new_cells('at', formula='lambda t: a.val() * t')
c.new_cells('tag', formula='lambda name: name + "/" + str(i)')

t.new_space('E')

m.export(work_dir / 'ItemCap_nomx', use_item_cap=True,
         locked_spaces=['L', 'T.C'])
m.close()
