# A cap on ItemSpaces

A run over many model points asks a parameterized space for one ItemSpace
after another, such as `Projection[i]` for each model point `i`.  A model
keeps every ItemSpace that it creates, so the memory of the run grows with
the number of points.  A script that deletes each ItemSpace after use
keeps the memory down, but then an object is created and released for each
model point, and in a compiled model that object is large: an ItemSpace of
`Projection` in lifelib's `BasicTerm_SC` takes about 38 KB, most of it the
C arrays that cache the values of its cells.

From v0.34.0, modelx can export a model with the code of a *cap*: a limit
on the number of ItemSpaces that a space holds, which a script sets when it
runs the model.  At its cap a space creates no object for the next
ItemSpace.  It clears the object of its oldest one and gives that object
the new arguments.  `mx2cy` compiles such an export, and the compiled model
takes a cap in the same way.

## Exporting and compiling

Pass `use_item_cap=True` to modelx's `Model.export`:

```python
import modelx as mx

m = mx.read_model("BasicTerm_SC")
m.export("BasicTerm_SC_nomx", use_item_cap=True)
```

Then translate and compile the export with `mx2cy` as usual.  There is no
option for the cap: `mx2cy` compiles the cap code when the exported package
has it.

```console
$ mx2cy BasicTerm_SC_nomx --sample sample.py --spec spec.py
```

The sample script is written as for any other model.  It does not have to
set a cap, and it may.

## Running under a cap

The cap is a setting of the run.  A space has none until a script sets
one, and without one it works as the space of any compiled model does:

```python
from BasicTerm_SC_nomx_cy import BasicTerm_SC as model

proj = model.Projection
proj._mx_set_item_cap(1)            # before any calculation

total = 0.0
for i in range(10000):
    total += proj[i].pv_net_cf()
```

Under a cap the compiled model does what the exported model does, and the
documentation of `modelx.export_model` has the rules in full.  In short:

* Each thread holds at most as many ItemSpaces of the space as the cap,
  and finds only its own.  Arguments that the thread does not hold take
  the object of the ItemSpace that the thread created first, which is
  then *discarded*.
* `proj[i]` returns a *handle* of the ItemSpace, which has the cells as its
  methods and gives the parameters and the references.  Once its ItemSpace
  is discarded, the handle raises `ItemDiscardedError`, where the object
  would answer for other arguments.
* A thread asks for the ItemSpaces of a space in one direction.  Arguments
  that it does not hold, and that do not lie beyond those of the ItemSpace
  it created last, raise `ItemDiscardedError`, where the ItemSpace would
  be calculated again without notice.  `space._mx_set_item_order(order)`
  sets which parameters are checked, or turns the check off.
* `del space[args]` does nothing under a cap, so a script that deletes
  each ItemSpace after use runs unchanged.  `space._mx_clear_items()`
  discards what the calling thread holds.
* The cap and the ordering check are set before any calculation.

The two errors are classes of the `_mx_sys` module of the compiled
package:

```python
from BasicTerm_SC_nomx_cy._mx_sys import ItemDiscardedError, ItemInUseError
```

## With threads

Under a cap each thread has its own ItemSpaces of the space, so a space
that takes a cap is not locked.  The spaces that every thread reads are
locked, as {doc}`freethreading` says.  In `BasicTerm_SC` that is `Data`:

```python
m.export("BasicTerm_SC_nomx", use_item_cap=True, locked_spaces=["Data"])
```

A pool of four threads then calculates blocks of model points, and the
script adds the values in the order of the model points, so the total is
that of a loop on one thread, bit for bit:

```python
from concurrent.futures import ThreadPoolExecutor

from BasicTerm_SC_nomx_cy import BasicTerm_SC as model

proj = model.Projection
proj._mx_set_item_cap(1)            # one ItemSpace for each thread
n_points = 10000

def values(start):                  # runs on a thread of the pool
    stop = min(start + 64, n_points)
    return [proj[i].pv_net_cf() for i in range(start, stop)]

total = 0.0
with ThreadPoolExecutor(4) as pool:
    for block in pool.map(values, range(0, n_points, 64)):
        for value in block:
            total += value
```

The cap is set before the threads start.  Each thread of the pool takes
its blocks in rising order, so the ordering check passes, and with a cap
of 1 four ItemSpaces exist at a time.  On a free-threaded CPython 3.14 with
four cores, the pool went through the 10,000 model points 2.6 times as fast
as a loop on one thread.

## A space with child spaces

A space that takes a cap can have child spaces, at any depth, such as a
`Projection[i]` with `Assumptions` and `Policy` below it.  A child space is
a part of each ItemSpace.  At the cap, the objects of the child spaces go
to the next arguments with the object of their ItemSpace, cleared in the
same way.

```python
proj = model.Projection
proj._mx_set_item_cap(1)

total = 0.0
for i in range(10000):
    point = proj[i]
    total += point.pv_net_cf() + point.Assumptions.lapse_rate(0)
```

* A child space that is read from a handle is a handle as well.
  `proj[i].Assumptions` raises `ItemDiscardedError` once `proj[i]` is
  discarded, where the object of the child space would answer for other
  arguments.  Its `_parent` is the handle it was read from.
* A cells of a child space that is called through its handle marks the
  ItemSpace as in use, as a cells of the ItemSpace does.
* A reference that refers to a space or to a cells of the same ItemSpace
  is read from a handle as the object itself, which nothing checks.  Read
  a child space by its name to keep it.
* The cap counts ItemSpaces, and each one has the size of its whole tree.
* A locked space below a space that takes a cap is compiled as a locked
  space, and is cleared with its ItemSpace like the others.

## What it saves and what it costs

lifelib's `BasicTerm_SC` compiled on CPython 3.13, over 2,000 model points
with `Projection[i].pv_net_cf()` for each.  The release notes of modelx
v0.34.0 have these figures beside those of the exported model:

| | Time per point | Memory held at the end |
| --- | ---: | ---: |
| Exported without the option, each point deleted after use | 94 µs | |
| Exported without the option, no point deleted | | 75.8 MB |
| A cap of 1 | 84 µs | 0.1 MB |
| A cap of 10 | 84 µs | 0.5 MB |
| A cap of 1,000 | 96 µs | 38.1 MB |

* The memory is the cap times the number of threads times the size of an
  ItemSpace.  So the smallest cap that the formulas need is the one to
  choose, which is 1 for a run that finishes each model point before it
  asks for the next.
* With the cap code and no cap, a model point takes what it takes without
  the code: 92 µs with each point deleted after use.
* A request for arguments that the thread does not hold takes longer as
  the cap grows: 0.7 µs at a cap of 1, 1.5 µs at 1,000 and 6.1 µs at
  10,000.
* A cells that a script calls through a handle takes about 30 ns more than
  on the object.  Inside a model point the cells call each other on the
  object, as without a cap.
* The build is larger with the cap code, mostly by the class of the
  handles, which has a method for each cells.  For `BasicTerm_SC` the
  translated module has 2,100 lines where it has 1,433 without the cap
  code, and the compiled module takes 4.1 MB where it takes 3.1 MB.
* Child spaces add little to a request.  In a test model, a request that
  gives the objects of a tree of five spaces to the next arguments takes
  0.28 µs, against 0.26 µs for a space without child spaces, and 3.8 µs
  to create the tree and release it.  Each space below a space with the
  cap code has a class of handles of its own in the build.
* Through the handle of a child space a cells takes what it takes through
  the handle of its ItemSpace.  Reading the child space from a handle
  takes about 30 ns more each time, so keep it in a variable inside a
  loop.

## Limits

* modelx does not export a parameterized space that is below another
  parameterized space with `use_item_cap`.
* A locked space takes no cap.  It is exported and compiled without the
  cap code.
* On a space that has no cap to set, `_mx_set_item_cap()` raises
  `RuntimeError`.  That is a space without parameters, a locked space, and
  every space of a model exported without `use_item_cap`.

{ref}`capped-spaces` in {doc}`architecture` describes how the cap code is
translated.
