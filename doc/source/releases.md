# Release Notes

## Unreleased

This version translates the packages that modelx v0.34.0 exports, and
compiles a model that is exported with the option that version adds,
`use_item_cap`.  It requires modelx v0.34.0 or later and Python 3.10 or
later: see *Requirements* at the end of this section.

### A model exported with the cap code is translated

modelx v0.34.0 can generate the code of a cap on the ItemSpaces of a
parameterized space, when a model is exported with
`Model.export(path, use_item_cap=True)`.  A run sets the cap with
`space._mx_set_item_cap(n)`, and each thread then holds at most `n`
ItemSpaces of the space, giving the object of the oldest one to the next
key.  A run over many model points then stays within the memory of the
cap, and no object is created and released for each model point.
{doc}`itemcap` describes how to export, compile and run such a model, and
what it saves and costs.

* `mx2cy` translates and compiles a package that has the cap code, with no
  new option.  It recognises a class that has it, declares the fields of
  the cap, and writes `_mx_clear`, which empties the caches of one object,
  for the caches of the compiled class.
* The compiled model gives the values of the exported model without a cap
  and under one, and raises the same errors.
* The path of a request for an ItemSpace is typed.  `__call__` of a class
  with the cap code gets C types for its local variables, and
  `ThreadItems`, the class of `_mx_sys.py` for what one thread holds of a
  space, is an extension class.
* The handle that a space returns under a cap is an object of an
  extension class.  Its methods call the cells of the ItemSpace in C, and
  it has a property for each parameter and each reference of the space,
  and for `_parent`, `_model` and `_name`.
* A space with the cap code can have child spaces, at any depth.  Their
  objects go to the next key with their ItemSpace, and a child space that
  is read from a handle is a handle of an extension class as well, whose
  methods call the cells of the child space in C.  A locked space below
  such a space is compiled as a locked space.
* Where an object is given to another key, its values are cleared by a C
  method and the new arguments are set as C fields, for the object and
  for each space below it.  A request that gives a tree of five spaces to
  the next arguments takes 0.28 µs in a test model, and 0.26 µs for a
  space without child spaces.
* A sample script may set a cap.
* A package without the cap code is translated as before.
* This version translates only packages exported by a modelx that has the
  cap code in `_mx_sys.py`, which is modelx v0.34.0 or later.
  `_mx_sys.pxd` declares `ThreadItems` and `thread_items`, so on a package
  exported earlier the build stops with `Non-extern C function
  'thread_items' declared but not defined`.  Export the package again.

### A model that caches an array and has spaces three levels deep

A model did not build when a class cached an array in a memoryview, as
one does whose array is read by element, and the model had one of these
shapes.  The C compiler stopped with `unknown type name
'__Pyx_memviewslice'`.

* A space of the model caches the array, and another space has a child
  space that has a child space of its own: `Data`, and `A` with `B` and
  `C` below it.  With `A` and `B` alone the model built.
* A child space caches the array, and another space has a child space:
  `Holder.Data`, and `A` with `B` below it.

Every module of a translated model has the struct of each class of the
model in its C file, and that of a class with a memoryview needs the C
type of a memoryview.  A module that names no memoryview should get the
type from the `.pxd` file of that class, and a bug in Cython loses it on
the way: Cython keeps the `.pxd` files that it loads under the names by
which they are cimported, which is `_mx_classes` for every module of a
model, so each file replaces the one loaded before it
({ref}`memoryview-declaration`).  The `.pxd` file of a module that names
no memoryview type now names one, in a model where another module has
one.

* A model without a memoryview is translated as before.
* It needs neither parameters nor references, and not the cap code.
* Cython 3.0.12 to 3.3.2 have the bug
  ([cython/cython#8330](https://github.com/cython/cython/issues/8330)).

### The instance of the exported methods is `_self`

modelx now names the instance of the methods it exports `_self`, where it
named it `self`, so that a formula can use the name `self` for a parameter
or a local variable
([fumitoh/modelx#299](https://github.com/fumitoh/modelx/issues/299)).
modelx-cython follows: it looks for `_self` in the exported package, and
the code and the declarations it generates name the instance `_self` too.

* This version translates only packages exported by a modelx that has
  the change, which is modelx v0.34.0 or later.  On a package exported by
  modelx v0.33.0 or earlier, which names the instance `self`, `mx2cy`
  stops with `KeyError: '_self'`.
* An earlier modelx-cython cannot translate a package exported with the
  change.  Update modelx and modelx-cython together.
* The compiled model returns the same values.

### A cells with a parameter named `val`

A cells that has a parameter named `val` returned wrong values in the
compiled model, with no error
([fumitoh/modelx#298](https://github.com/fumitoh/modelx/issues/298)).
The method that caches its values kept the result of the formula in a
local variable named `val` before storing it, so the result replaced the
argument.  A later call whose argument equalled an earlier result returned
that result: for `lambda val: 2 * val` asked for 1 and then 2, the compiled
model returned 2 and 2.  A cells cached in an array checked the bounds of
the array with the argument and then wrote at the result, which can lie
outside the array.

The variable is now named `_mx_val`, which no parameter can have, because
modelx refuses a parameter that starts with an underscore.

* modelx-cython writes the methods of the cells it caches in arrays, and
  their forms for locked spaces, from templates of its own.  Those are
  fixed here.
* A cells cached in a dict keeps the body that modelx exports, which is
  fixed in modelx v0.34.0.

### The flags of the caches take one byte

A cells cached in a typed variable or in a C array has a `_has_` flag for
each value, which says whether the value is filled.  The flags were
declared `bint`, which is a C `int` of four bytes, so the flags of an array
of `double` took half as much memory as its values.  They are declared
`unsigned char` now, one byte each.

* A space is smaller by three bytes for each entry of each of its C
  arrays.  An ItemSpace of `Projection` in lifelib's `BasicTerm_SC`, which
  has 17 arrays of 241 entries, takes 37,472 bytes where it took 49,712
  (CPython 3.13 on Linux).
* The flag of a cells without parameters is one byte as well, but the
  alignment of the field after it usually takes the three bytes back.
* The compiled model returns the same values, and no difference in speed
  was measured.
* In a locked Space the flags are read through `_mx_load_flag` and written
  through `_mx_store_flag`.  On a free-threaded build these are now
  `_Py_atomic_load_uint8` and `_Py_atomic_store_uint8`, the sequentially
  consistent load and store of CPython's `pyatomic.h`, which has no acquire
  and release pair for one byte.  They order at least as strongly as the
  pair they replace.

### Uncached cells are typed

Cells that modelx exports as uncached have no `_f_` formula method: their
public method is the formula itself.  The tracer recorded `_f_` methods
only, so such a cells compiled as `cpdef object name(self, object ...)`,
with its body running on Python objects, and every compiled caller paid
for a Python call.  The tracer now records the public methods of uncached
cells too, and they get argument and return types by the same rules as
cached cells and a typed `cpdef` without a cache, which compiled callers
call through the vtable with C arguments.  The existing fallbacks apply
to them: keyword calls and closures keep a plain Python method, and an
untraced uncached cells stays `object`.  A trace that changes nothing
that the type summary derives from the traces kept so far is now dropped
as it arrives, so that uncached cells, which run on every call, do not
grow the memory of the sample run; the types and the messages logged are
those all the traces give.

Typing an uncached cells changes what Python callers of it get, as it
does for a cached cells:

* An `int` passed to a parameter the sample passed only floats to
  arrives as a `float`, so `f(2, 3)` can return `6.0` where the exported
  model returns `6`; and an uncached cells that returned both integers
  and floats in the sample now returns `float`.
* A `float` passed to a parameter the sample passed only integers to, or
  returned where the sample saw only integers, is converted to a C
  `long long`, which Cython truncates silently.
* A real array returned by an uncached cells whose only uses inside the
  model are element access is now a memoryview, as it is for a cached
  cells.  One that no formula of the model uses is still returned as the
  array.

### Type inference

* A parameter is typed `object` when its default value is not a literal
  of its traced type (`y=None` for a `double`, `k=0.5` for a
  `long long`), or when the formula binds it to a value not provably of
  that type (`rate = rate / 100` for a `long long`, `t /= 2`).  Before,
  the first two and the third failed to compile, and the last compiled
  and truncated the quotient.  For a cached cells the parameter is
  `object` in its `_f_` formula only, and the cache keeps its C array.
  Each such parameter is logged at `INFO` level.

See {doc}`architecture`.

### Requirements

* modelx v0.34.0 or later is required.  `mx2cy` translates only packages
  exported by such a modelx, for the two reasons above: the instance of
  the exported methods is named `_self`, and `_mx_sys.py` has the classes
  that `_mx_sys.pxd` declares.  A package exported by an earlier modelx has
  to be exported again.
* Python 3.10 or later is required, as it is by modelx v0.34.0.  The
  declared minimum was Python 3.8.

## v0.1.0 (5 September 2026)

This release supports the two export options that
[modelx v0.33.0](https://github.com/fumitoh/modelx/releases) adds to
`Model.export`: Space classes that declare `__slots__`, which is how modelx
exports a model by default from that version, and Spaces exported as
*locked*, so that the compiled model can be called from several threads on a
free-threaded build of Python.

### Exports that declare `__slots__`

From v0.33.0, modelx declares `__slots__` on the Space classes it generates,
and the `use_slots` parameter of `Model.export` defaults to `True`.  The
tracer now reads the References of a traced Space from the slots along its
MRO as well as from its `__dict__`, so `mx2cy` translates either style of
export, and the `__slots__` statement is dropped from the classes that
become `cdef` classes, whose attributes are C struct fields rather than
named slots.  The two styles translate to the same Cython sources.

With modelx-cython v0.0.9 and earlier, tracing such an export fails on the
first Space of the model, and the model has to be exported with
`export(path, use_slots=False)`
([#40](https://github.com/fumitoh/modelx-cython/issues/40)).

### Locked Spaces and free-threaded Python

modelx v0.33.0 also adds the `locked_spaces` parameter of `Model.export`,
which exports the Spaces that threads share with a model-wide lock: their
cells calculate each cached value at most once, and a cache hit is returned
without taking the lock.  `mx2cy` now translates such classes, keeping the
double-checked locking of the export:

* the `_has_` flag of a cells cached in a typed variable or a C array is
  read through `_mx_load_flag` and written through `_mx_store_flag`, an
  acquire load and a release store on a free-threaded build and plain
  accesses elsewhere, so that a thread that sees the flag set without
  holding the lock also sees the value stored before it;
* the dict of a dict-cached cells is created in `__init__` rather than on
  first use, which several threads could otherwise do at once;
* the generated `setup.py` sets the Cython directive
  `freethreading_compatible`, so that importing the compiled package on a
  free-threaded build (`python3.13t`, `python3.14t`) does not re-enable the
  GIL.

Unlocked Spaces translate exactly as before.  {doc}`freethreading` describes
how to export, compile and run such a model, and what the compiled model
guarantees.  modelx-cython v0.0.9 and earlier cannot compile a locked
export.

### Benchmark

[Model Points Per Second](https://claude.ai/code/artifact/54f9f8b4-285a-4c24-9b1d-39a74d43d5db)
measures both changes on lifelib's `BasicTerm_SC`, comparing modelx v0.32.0
with modelx-cython v0.0.9 against the commits released here:

* the pure-Python export runs 1.26&times; faster with `__slots__`;
* through `mx2cy` that change is worth nothing (&minus;0.8%, inside the
  noise), because cythonization turns the cache variables into `cdef` fields
  either way &mdash; but the compiled model runs 14.3&times; the export;
* exported with `locked_spaces` and compiled, the model reaches 5.38&times;
  on eight threads of a free-threaded CPython 3.14, or 78,309 model points a
  second.

### Requirements

Cython v3.2.0 or later is now required, for the `freethreading_compatible`
directive, and the declared minimum Python version is 3.8.  Python versions
up to 3.14 are listed in the package metadata.

## Earlier releases

Releases before v0.1.0 are listed on the
[GitHub releases page](https://github.com/fumitoh/modelx-cython/releases).
