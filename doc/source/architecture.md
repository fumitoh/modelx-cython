# Architecture

This page describes how `mx2cy` works internally.  It is aimed at
contributors and at users who want to understand what the tool does to
their models.

## Overview

An exported modelx model is a pure-Python package in which every modelx
*space* is a class and every *cells* is a method of its space class, cached
by memoization.  modelx-cython keeps that structure and adds static C types
to it: each space class becomes a Cython extension type (`cdef class`), and
each cells formula becomes a typed C method, with per-cells caches turned
into C arrays where possible.

![From Cython to native code](images/cython-to-nativecode.png)

Because the exported source carries no type information, `mx2cy` collects
it at runtime: it runs a user-supplied sample script under a profiling
tracer and records the concrete argument and return types of every cells
call.  The translation is therefore only as complete as the sample —
anything the sample does not reach stays dynamically typed.

## Pipeline

Running `mx2cy Model_nomx` executes the following phases, orchestrated by
{py:func}`modelx_cython.cli.main_handler`:

1. **Copy** — `Model_nomx` is copied to `Model_nomx_cy` (backing up any
   existing copy), and the static declaration file `_mx_sys.pxd` is placed
   into the copy.

2. **Trace** — the sample script runs with
   {py:func}`sys.setprofile` set to
   {py:class}`~modelx_cython.tracer.MxCallTracer`, a tracer derived from
   [MonkeyType](https://github.com/Instagram/MonkeyType) that records
   *values* rather than types
   ({py:class}`~modelx_cython.monkeytype_tracing.CallTrace`) of the
   formula methods (`_f_*`), of the public methods of uncached cells
   ({ref}`uncached-cells`) and of the spaces' `__call__`.  A trace that
   changes nothing that the type summary below derives from the traces
   kept so far — no new argument type, no larger integer argument, no
   change to the merged return type and no new fallback to log — is
   dropped as it arrives, so a function called many times keeps only a
   few traces alive, and the summary, its log messages included, is the
   one all the traces give.  When
   tracing finishes, {py:class}`~modelx_cython.tracer.MxCallTraceLogger`
   condenses the traces into per-cells type summaries
   ({py:class}`~modelx_cython.tracer.RuntimeCellsInfo`), reference-value
   types read off the traced `_self` from either its `__dict__` or its
   slots, and space parameter types, and records the maximum observed
   value of every integer argument.

3. **Parse** — every model module is parsed with
   [libcst](https://libcst.readthedocs.io/), and
   {py:class}`~modelx_cython.parser.ModuleVisitor` collects the lexical
   structure: space classes, their cells methods and parameters
   (including their default values, and what each formula binds to
   its parameters), their refs, and
   their child spaces.  All space modules are included even when the
   sample never exercised their cells, since other modules may
   reference their classes; an `_mx_model` module is included only
   when the sample traced cells in it.

4. **Build** — {py:class}`~modelx_cython.builder.ModuleInfo` merges the
   three information sources — lexical structure, runtime traces, and the
   user's spec ({py:class}`~modelx_cython.config.TransSpec`) — into one
   object graph.  {py:class}`~modelx_cython.builder.CombinedCellsInfo`
   decides each cells' C return and argument types, and
   {py:class}`~modelx_cython.builder.ClassInfo` computes cache array
   sizes from the spec and the observed argument maxima.

5. **Analyze usage** — {py:mod}`modelx_cython.usage` statically scans all
   call sites of cells whose sampled return value is a real-valued NumPy
   array.  A cells consumed only through element subscripting keeps a
   typed-memoryview return type; any other use makes it fall back to
   `object` (see {ref}`memoryview-analysis`).  With every return type
   now final, the parameters that a formula binds to values not
   provably of their C types fall back to `object`
   ({ref}`parameter-fallbacks`).

6. **Transform** — {py:class}`~modelx_cython.transformer.ModuleTransformer`
   rewrites each module's CST in Cython's pure Python mode:
   `@cython.cclass` on space classes, `@cython.ccall`/`@cython.cfunc` on
   cells and formula methods, typed parameters and return annotations,
   class-level declarations for cache variables, refs and child spaces
   in place of the `__slots__` the export declares, and C-array-backed
   caching bodies for cells with integer parameters.  It is also where
   {py:mod}`modelx_cython.powers` replaces the `**` operations whose
   operands are provably real with a call to `_mx_sys._mx_pow`, so that
   Cython compiles them to C `pow` rather than to complex arithmetic.
   In parallel, {py:class}`~modelx_cython.transformer.PXDGenerator` emits
   a `.pxd` declaration file per module so that modules can `cimport`
   each other.  Methods Cython cannot compile at the C level are left
   as plain Python methods: cells whose bodies contain closures
   (nested functions, lambdas, generator expressions or `yield`),
   formulas containing `yield`, and cells called with keyword
   arguments anywhere in the model, since C-level calls are
   positional-only.

7. **Compile** — {py:func}`modelx_cython.cli.create_setup` writes a
   `setup.py` that cythonizes all translated modules, and
   {py:func}`modelx_cython.cli.compile_main` runs it with
   `build_ext --inplace` in a subprocess.

## Naming conventions

The exported model code and the translator use reserved name prefixes,
defined in {py:mod}`modelx_cython.consts`:

| Prefix / name | Meaning |
|---------------|---------|
| `_mx_`        | System files, globals and methods (`_mx_sys.py`, `_mx_model.py`, `_mx_classes.py`, `_mx_assign_refs`, ...) |
| `_m_`         | Sub-package of a space containing its child spaces |
| `_c_`         | Space class (for example `_c_Projection`) |
| `_f_`         | Formula method backing a cells (`_f_pv_net_cf`) |
| `_v_`         | Cache variable holding computed cells values |
| `_has_`       | Flag variable marking which cache entries are filled |
| `_mx_lock`    | The `threading.RLock` shared by the locked spaces of a model; its assignment in `__init__` marks a space class as locked |
| `_mx_cap`     | The cap on the ItemSpaces of a parameterized space, 0 for none; its assignment in `__init__` marks a space class as capped |

Names without a leading underscore are user-defined members: cells, refs,
and child spaces.

## Type inference rules

The runtime type summaries follow a few widening rules, implemented in
{py:class}`~modelx_cython.tracer.RuntimeCellsInfo` and
{py:mod}`modelx_cython.typedefs`:

* Booleans map to C `bint`, integers to `long long`, and other real
  numbers to `double`.
* A return value observed with several integer types widens to a common
  integer, and mixing integer and float returns widens to real; anything
  else falls back to `object`.
* An argument observed with several integer types widens to a common
  integer, and one observed with several `str` types collapses to `str`;
  any other mixture — including integers mixed with floats — falls back
  to `object`.
* NumPy array returns keep their dtype and dimension count; when the
  dtype varies between calls the element type widens by the same rules
  as scalar returns.  Dtypes that cannot be widened, arrays whose ndim
  varies, and cells that sometimes return arrays and sometimes scalars,
  fall back to `object`.
* Real-valued array returns are typed as `const` memoryviews (for
  example, `const double[:]`) subject to the usage analysis; the `const`
  element type lets read-only arrays, such as those produced by pandas
  under copy-on-write, be coerced.

Most fallback decisions — conflicting argument or return types,
usage-analysis fallbacks, parameter fallbacks, spec sizes overridden by
observed maxima, and cells demoted to plain Python methods — are logged
at `INFO` level (run `mx2cy` with `--log-level INFO` to see them).

(memoryview-declaration)=
### A module that names no memoryview type

A class that caches an array in a memoryview has a field of that type,
and every module of the model has the struct of the class in its C file,
whether it uses the class or not: each module cimports `_mx_sys` from the
package, whose `__init__.pxd` cimports the classes of the model, and so on
down.  That struct needs the C type of a memoryview.

Cython declares the type in a module that names a memoryview.  A module
that names none should get it from the `.pxd` file that names one, and a
bug in Cython loses it on the way.  Cython keeps the `.pxd` files that it
loads for a module under the names by which they are cimported, and not
under their full names.  Each `__init__.pxd` reads `from . cimport
_mx_classes`, so the files of all the modules of a model get the same
name.  Each one replaces the one loaded before it, and the C declarations
that the replaced file needs are lost.  Only the file loaded last is left,
beside the module's own file, which Cython keeps under its full name.

The module of a space that has child spaces loads the file of their module
last.  So a model with spaces three levels deep, beside a space that
caches an array, stopped in the C compiler with `unknown type name
'__Pyx_memviewslice'`.  Every version of Cython that was tried does this,
from 3.0.12 to 3.3.2.

So in a model where a module names a memoryview type, the `.pxd` file of
every module that names none gets a function that names one, which nothing
calls ({py:attr}`PXDGenerator.memview_template <modelx_cython.transformer.PXDGenerator.memview_template>`):

```cython
cdef inline bint _mx_memview_decl(const double[:] x) noexcept:
    return True
```

The module then names the type in its own file, which is not lost.  The
function can go when every supported version of Cython keeps the files
under their full names.  The bug is reported as
[cython/cython#8330](https://github.com/cython/cython/issues/8330).

(parameter-fallbacks)=
### Parameters typed `object` whatever was traced

A parameter is declared with the C type of the values the sample passed,
but Cython also compiles the formula's own uses of the name, and two of
them can contradict that type.  `mx2cy` types such a parameter `object`,
and logs it:

* **A default value not of the type.**  `y=None` for a `double`
  parameter fails with "Signature not compatible with previous
  declaration", and `k=0.5` for a `long long` one with "Cannot assign
  type 'double' to 'long long'".  Only a literal of the type is taken
  to fit it ({py:func}`~modelx_cython.builder.default_fits`): an
  integer literal for `long long`, an integer or float literal for
  `double`, `True` or `False` for `bint`, a string literal or `None` for
  `str`.  The parameter is then `object` in the public method and in the
  formula.
* **A value bound to it in the formula that is not provably of the
  type.**  `rate = rate / 100` for a `long long` `rate` fails with
  "Cannot assign type 'double' to 'long long'", and `t /= 2` compiles
  and truncates the quotient.  Every binding of the name in the formula
  is collected ({py:func}`~modelx_cython.parser.collect_param_rebinds`):
  an assignment, an augmented assignment (`t += 1` binds `t + 1`) or an
  assignment expression binds a value, and any other binding (a `for`
  loop, unpacking, `del`, a `with` or `except` target, an import, a
  comprehension, a `nonlocal` declaration in a nested function) binds an
  unknown one.
  {py:func}`~modelx_cython.powers.demote_rebound_params` keeps the type
  only if every value is provably of it by the classifier of
  {ref}`real-valued-powers`: an integer expression without `**` for
  `long long` (`2 ** -t` is a double in Cython), and an integer or
  floating expression for `double`; nothing for `bint` or `str`.  The
  check is repeated until no parameter changes, since a parameter typed
  `object` is unknown to the classifier.  For a cached cells, the
  parameter is `object` in the `_f_` formula only: the public method,
  which looks up the cache, keeps the C type, and the cache keeps its C
  array.  For an uncached cells, whose public method is the formula, the
  parameter is `object`.

(real-valued-powers)=
## Real-valued `**`

Cython gives `**` the semantics of Python's, so a `double` base raised
to a fractional exponent has to be able to return a complex number.
Unless the power is coerced to a C floating type directly, Cython
evaluates it on `double complex` and narrows the result back, which is
slower than a `pow` call and does not compile at all once the result is
compared: a formula such as
`max((1 + rate(t)) ** (1 / 12) - 1, floor())` is rejected with "complex
types are unordered".

{py:mod}`modelx_cython.powers` rewrites the affected powers to
`_mx_sys._mx_pow`, a `cdef inline` wrapper around C `pow` declared in
`_mx_sys.pxd`.  Cython reaches the complex path if and only if the
exponent is a C floating type, and integer arithmetic if and only if
the exponent is an integer, so a power is rewritten only when its
exponent is *provably* floating — which is why `2 ** -t` keeps Python's
value while `(1 + rate(t)) ** (1 / 12)` does not have to.

The proof is a conservative classifier over the formula's syntax tree.
An operand is known to be floating or integral only when it is a
numeric literal, a parameter or reference mx2cy has already typed (a
parameter keeps its C type in the formula only if every value the
formula binds to it is provably of that type, see
{ref}`parameter-fallbacks`), a call to a cells the resolver reaches, or
arithmetic over those; true
division counts as floating, which is what makes the `1 / 12` idiom
work.  Everything else — local variables, subscripts, module
attributes, and anything inside a construct that binds names of its own
— a comprehension, a lambda, a nested `def` or `class` — where a name
can shadow a parameter, is unknown, and an unknown operand leaves the
power exactly as modelx exported it.  Every power left alone that could
still be on the complex path is logged at `INFO` level; such a power
behaves as it would without this pass, so one in an ordering context
still fails to compile rather than returning a wrong number.

`_mx_pow` raises rather than returning the value C `pow` would in the
two cases where it disagrees with Python: a negative base with a
fractional exponent (`nan`) and `0.0` to a negative power (`inf`).

## Cells caching in the compiled model

A cells with no parameters is cached in a single typed variable plus a
`_has_` flag.  A cells whose parameters are all integers and whose value
is a numeric scalar (not an array) is cached in a fixed-size C array
indexed by its parameters,
with a parallel array of `_has_` flags; the array sizes come from
the spec and the observed argument maxima (see {doc}`spec`).  A flag is
an `unsigned char`, one byte, so the flags of an array of `double` add an
eighth to its size.  All other cells fall back to a per-cells Python dict
keyed by the argument tuple.
Cells that modelx exports as *uncached* have no `_f_` formula method —
their public method is the formula itself — and get no cache storage
in the compiled model either.

(uncached-cells)=
### Uncached cells

The tracer records an uncached cells through its public method:
{py:class}`~modelx_cython.tracer.MxCodeFilter` admits a method of a space
class with a user-defined name whose code does not call `_self._f_<name>`,
which is what the public method of a *cached* cells does (see
{py:func}`~modelx_cython.tracer.is_uncached_cells_code`).  The public
methods of cached cells are not traced: they run on every cache hit, and
their `_f_` formulas carry the types.  The builder looks the uncached
cells up under the public method's name
({py:attr}`~modelx_cython.parser.LexicalCellsInfo.method_fqname`), so it
gets argument and return types by the same rules as a cached one, and
the method becomes a typed `cpdef` without a cache:

```python
@_mx_cy.ccall
def scale(_self, x: _mx_cy.double) -> _mx_cy.double:
    return x * 2.0
```

A compiled caller then calls it through the vtable with C arguments, and
the body runs on typed parameters.  Its integer arguments do not size
any cache array.  The rules for cached cells apply unchanged: an
uncached cells called with keyword arguments anywhere in the model, or
whose body has a closure, stays a plain Python method; one the sample
never called is `object` throughout; and a parameter whose default, or
a value the formula binds to it, is not of its traced type is `object`
({ref}`parameter-fallbacks`).  One rule differs: a real array returned
by an uncached cells that no compiled caller uses is returned as the
array (`object`), as before uncached cells were typed, not as the
memoryview {py:data}`~modelx_cython.builder.MEMORYVIEW_FOR_EXTERNAL_ONLY_ARRAYS`
gives a cached cells.

Typing an uncached cells changes what a Python caller gets in the same
ways as for a cached one: an `int` passed to a parameter traced with
floats only arrives as a `float`, and an int/float return mixture
returns `double`.  Conversely, a `float` passed to a parameter traced
with integers only, or returned where only integers were traced, is
converted to a C `long long`, which Cython 3.2 does by truncating it
silently: the sample must cover the types the model is used with.

### Locked spaces

A space that modelx exported with `locked_spaces` (see
{doc}`freethreading`) assigns `_self._mx_lock = _self._model._mx_lock` in
its `__init__`; {py:class}`~modelx_cython.parser.ModuleVisitor` records
such classes in `locked_classes`, and
{py:attr}`ClassInfo.is_locked <modelx_cython.builder.ClassInfo.is_locked>`
and
{py:attr}`CombinedCellsInfo.is_locked <modelx_cython.builder.CombinedCellsInfo.is_locked>`
expose it.  The lock itself is declared once, as
`cdef public object _mx_lock` on `BaseParent` in `_mx_sys.pxd`, so that
the model class (which stays a plain Python subclass of the compiled
`BaseModel`) can assign it and every compiled space reads it as a C field.

The cells of a locked class keep the double-checked locking of the
export.  For a cells cached in a typed variable or a C array the
transformer regenerates the body, because the `_has_` flag is a C field
whose plain load and store carry no ordering:

```python
@_mx_cy.ccall
def scale(_self) -> _mx_cy.double:
    if _mx_sys._mx_load_flag(_mx_cy.address(_self._has_scale)):
        return _self._v_scale
    with _self._mx_lock:
        if _self._has_scale:
            return _self._v_scale
        _mx_val = _self._f_scale()
        _self._v_scale = _mx_val
        _mx_sys._mx_store_flag(_mx_cy.address(_self._has_scale), True)
        return _mx_val
```

`_mx_load_flag` and `_mx_store_flag` are declared in `_mx_sys.pxd` by a
verbatim C block: on a free-threaded build they are
`_Py_atomic_load_uint8` and `_Py_atomic_store_uint8` from
CPython's `pyatomic.h`, elsewhere plain accesses.  `pyatomic.h` has no
acquire and release pair for one byte, so these are its sequentially
consistent load and store, which order at least as strongly.  The value
is stored before the flag, so a reader that sees the flag without the
lock sees the value.
A dict-cached cells keeps the exported body, whose dict operations
CPython synchronizes on its own, and `remove_cache_assigns` leaves its
`_self._v_<name> = {}` in `__init__` instead of the lazy initialization
that unlocked classes get in `_add_dict_assign`.  `__call__` keeps the
exported body as well.  The generated `setup.py` always sets the Cython
directive `freethreading_compatible`, so that importing a compiled model
on a free-threaded build does not re-enable the GIL.

(capped-spaces)=
### Capped spaces

modelx can give the class of a parameterized space the code of a cap on
its ItemSpaces.  A run sets the cap with `space._mx_set_item_cap(n)`.
Each thread then holds at most `n` ItemSpaces of the space, and a key that
the thread does not hold is given the object of the oldest one, with its
values cleared.  modelx generates the code only when the model is exported
with `use_item_cap=True`, an option of `Model.export` from modelx v0.34.0,
and never for a locked space.  {doc}`itemcap` describes how to export,
compile and run such a model.

A class with the cap code assigns `_self._mx_cap = 0` in its `__init__`.
{py:class}`~modelx_cython.parser.ModuleVisitor` records such classes in
`capped_classes`, and
{py:attr}`ClassInfo.is_capped <modelx_cython.builder.ClassInfo.is_capped>`
exposes it.  The transformer does four things for a capped class, and
the same for the classes of the spaces below it, which are described
after them.

**It declares the fields of the cap**, which are listed in
{py:data}`~modelx_cython.typedefs.CAP_FIELDS`, after the caches:

| Field        | Declared as                 | What it holds |
|--------------|-----------------------------|---------------|
| `_mx_gen`    | `cdef long long`            | The generation of the object, which goes up when its values are cleared |
| `_mx_in_use` | `cdef readonly bint`        | Whether a cells of the object is being calculated for a caller outside it.  A script may read it |
| `_mx_cap`    | `cdef readonly long long`   | The cap, 0 for none.  `_mx_set_item_cap` checks the value, so the field is read-only |
| `_mx_tls`    | `cdef object`               | The `threading.local` in which each thread keeps the ItemSpaces it holds |
| `_mx_order`  | `cdef tuple`                | The parameters that the ordering check covers |

**It writes `_mx_clear` for the compiled caches.**  The method empties the
values of the cells of one object, so that the object can be given to
another ItemSpace.  The exported body does that with the statements that
`__init__` assigns the caches with, such as `_self._v_vec = {}`, which
do not fit a C array or a typed variable.  Each is replaced by what
empties the compiled cache, and the other statements of the body stay.
The method becomes a C method, which the `.pxd` file declares `cpdef`:

```python
@_mx_cy.ccall
def _mx_clear(_self):
    _self._mx_gen += 1                  # as exported
    _self._has_one = False              # a C number without parameters
    _self._has_text = False             # an object without parameters:
    _self._v_text = None                # the value is dropped as well
    _mx_sys._mx_clear_flags(            # a C array: all its flags at once
        _self._has_vec, _mx_cy.sizeof(_self._has_vec))
    _self._v_tag = None                 # a dict: made again at the next call
```

`_mx_clear_flags` is declared in `_mx_sys.pxd` and is a `memset`.  The
values of an array need nothing, because they are read only where the
flag is set.  An uncached cells has nothing to empty.  A cells of a
locked class that is cached in a dict keeps an empty dict, as its
`__init__` gives it one: it does not make the dict at its next call.

**It declares the local variables of `__call__` with C types.**
`__call__` is the path of every request for an ItemSpace, `space[args]`.
Without a cap it looks the ItemSpace up in the dict of the space.  Under a
cap it looks it up in the dict of the calling thread, and a key that the
thread does not hold is given the object of the oldest one.  The body is
compiled as modelx exported it, under declarations at its top:

```python
def __call__(_self, i: _mx_cy.longlong):
    _mx_cap: _mx_cy.longlong            # the cap
    _mx_items: _mx_sys.ThreadItems      # what the calling thread holds
    _mx_root: _c_P                      # the object of the ItemSpace
    _mx_way: _mx_cy.int                 # the direction of the ordering check
    _mx_key: _mx_cy.longlong            # the key asked for, and the key of the
    _mx_last: _mx_cy.longlong           # ItemSpace that the thread created last
    _mx_handle: _h_P                    # the handle that is returned
    _mx_key = i                         # from here on, as exported
    ...
```

| Variable               | Declared for                              | What the type gives |
|------------------------|-------------------------------------------|---------------------|
| `_mx_cap`              | Every capped class                        | The cap is compared as a C integer |
| `_mx_items`            | Every capped class                        | The dict of the thread is read as a C field, and a key is looked up in it without a method call |
| `_mx_root`             | Every capped class                        | The fields of the object, `_mx_in_use` and its dict among them, are read as C fields.  Cython cannot infer this type: the value comes out of a dict, or from a method without a return type |
| `_mx_way`              | A space with one parameter                | The direction is a C `int` |
| `_mx_key`, `_mx_last`  | A space whose one parameter is a C integer | The ordering check compares two C integers |
| `_mx_handle`           | Every capped class                        | The handle has the class of the handles (below) |

A space with several parameters has its key in a tuple, and its ordering
check in `check_item_order` of `_mx_sys.py`, which gives a list for the
directions, so it gets the first three declarations and the last.
`_mx_clear_items`, which walks the handles that the calling thread holds,
gets `_mx_items` and `_mx_handle` declared in the same way, and reads the
fields of each object in C.

Where `__call__` gives the object of an ItemSpace to another key, the
exported code clears the object and assigns the new arguments to it with
a call of the static method `_mx_assign_params`, which takes the object
without a type.  The transformer puts the statements of that method in
place of the call, on the variable that it has typed, so the arguments
are set as C fields, and `_mx_clear` is called in C:

```python
    _mx_root._mx_clear()
    _mx_root._mx_itemspaces.clear()
    _mx_root.i = i                      # _self._mx_assign_params(_mx_root, i)
```

A call stays as modelx exported it unless the method has nothing but
statements of the form `<object>.<attribute> = <parameter>`
({py:attr}`ClassInfo.param_assigns <modelx_cython.builder.ClassInfo.param_assigns>`),
the call passes plain names, and the class declares each attribute.  The
parameters of a space that the sample never asked for have no field, and
the exported call then raises `AttributeError` when it runs, where an
assignment would stop the build.

`ThreadItems`, the class of `_mx_sys.py` for what one thread holds of one
capped space, is an extension class: `_mx_sys.pxd` declares it, with its
dict typed `dict`.  The same file declares `thread_items`, which gives the
calling thread its own `ThreadItems`, a `cpdef` function, so that
`__call__` reaches it without a Python call.  Both have to be in
`_mx_sys.py` of the package, or Cython stops at `_mx_sys.pxd`: a package
exported by a modelx that is older than the cap code
([fumitoh/modelx#330](https://github.com/fumitoh/modelx/pull/330)) is
exported again.

**It makes the class of the handles an extension class.**  Under a cap
`space[args]` returns a handle, an object of a class `_h_<Space>` that
modelx generates beside `_c_<Space>`, in place of the ItemSpace, whose
object the next key may be given.  A handle has the object, the
generation that the object had when the handle was made, and the key.  It
has a method for each cells, which checks the generation, marks the
object as in use, and calls the cells of the object.  Any other name goes
through `__getattr__`, which checks the generation and reads the name
from the object.

{py:class}`~modelx_cython.parser.ModuleVisitor` records the classes
prefixed `_h_` in `handle_classes`, and
{py:attr}`ClassInfo.handle_name <modelx_cython.builder.ClassInfo.handle_name>`
gives the one of a capped space class.  The transformer decorates it with
`@_mx_cy.cclass` and declares its three attributes
({py:data}`~modelx_cython.typedefs.HANDLE_FIELDS`) in place of its
`__slots__`, with the space class for the type of the object:

```python
@_mx_cy.cclass
class _h_P:

    _mx_root: _c_P                      # cdef readonly _c_P _mx_root
    _mx_gen: _mx_cy.longlong            # cdef long long _mx_gen
    _mx_key: object                     # cdef object _mx_key

    def __init__(_self, root: _c_P, key):
        ...

    def val(_self):                     # as exported
        _mx_root = _self._mx_root
        if _mx_root._mx_gen != _self._mx_gen:
            raise _self._mx_stale()
        _mx_in_use = _mx_root._mx_in_use
        _mx_root._mx_in_use = True
        try:
            return _mx_root.val()       # a call in C
        finally:
            _mx_root._mx_in_use = _mx_in_use
```

The methods stay as modelx exported them.  Cython infers the space class
for the variable that each reads the object into, so the fields of the
object are read as C fields, and the cells of the object is called in C.
The methods are plain `def` methods, which take keyword arguments as the
exported ones do, and need no declaration in the `.pxd` file.

The class also gets a read-only property for each name that a handle
reads from the object and that the translation knows: `_parent`, `_model`
and `_name`, and the references and the parameters of the space
({py:attr}`ClassInfo.forwarded_names <modelx_cython.builder.ClassInfo.forwarded_names>`).
A name that the exported class defines itself gets none, because the
property would come later in the class and take the place of what modelx
wrote: modelx writes the one for a child space, below.

```python
    @property
    def i(_self):
        if _self._mx_root._mx_gen != _self._mx_gen:
            raise _self._mx_stale()
        return _self._mx_root.i
```

Each does what `__getattr__` does for its name.  An extension class finds
a property at once.  It reaches `__getattr__` only after the lookup has
made an `AttributeError`, which takes several times as long as the
`__getattr__` of a plain Python class.  `__getattr__` stays for any other
name.

The rest of the cap code is compiled as modelx exported it: `__delitem__`
and the methods that set and read the cap and the ordering check.

**Spaces below a capped space.**  A capped space can have child spaces,
at any depth.  Their objects are a part of each ItemSpace and go to the
next key with it, so modelx gives the class of each of them `_mx_clear`
too, and a class of handles of its own: a child space that is read from
a handle is a handle, which goes stale with its ItemSpace.

Such a class has no marker: it has no cap of its own.  It is told from
the class above it.  modelx exports the classes of the child spaces of
`<Space>` into the package `_m_<Space>`, so
{py:func}`~modelx_cython.builder.link_classes` gives each class the class
above it from the name of its module, once every module is read, and
{py:attr}`ClassInfo.cap_root <modelx_cython.builder.ClassInfo.cap_root>`
is the capped class whose ItemSpaces an object of the class is a part of.

The capped `__call__` clears each space below and assigns it the new
arguments, by two statements for each that modelx writes out.  With
`_mx_clear` a C method and the arguments assigned in place, both are done
in C, through the typed fields of the child spaces:

```python
    _mx_root.A._mx_clear()
    _mx_root.A.i = i
    _mx_root.A.B._mx_clear()
    _mx_root.A.B.i = i
```

A handle of a space below is made from the handle it is read from.  It
has that handle, the object of its own space, and the object of the
ItemSpace with the generation that the handle above had
({py:data}`~modelx_cython.typedefs.BELOW_HANDLE_FIELDS`).  Its class
becomes an extension class as that of a capped space does, with the
classes above for the types of its fields
({py:attr}`ClassInfo.handle_fields <modelx_cython.builder.ClassInfo.handle_fields>`):

```python
@_mx_cy.cclass
class _h_A:

    _mx_up: Model_nomx_cy._mx_classes._h_P      # the handle it was read from
    _mx_space: _c_A                             # the object of its own space
    _mx_root: Model_nomx_cy._mx_classes._c_P    # the object of the ItemSpace
    _mx_gen: _mx_cy.longlong

    def __init__(_self, up: Model_nomx_cy._mx_classes._h_P, space: _c_A):
        _self._mx_up = up
        _self._mx_space = space
        _self._mx_root = up._mx_root
        _self._mx_gen = up._mx_gen              # a C field of the handle above
```

The generation of a handle is not reached from Python, so the handle
above has to have its class for its type, and a method of the handle
reads the generation of the object of the ItemSpace and sets its mark as
C fields, so that object has the capped class.  Both classes are in the
modules above, which the `.pxd` file of the module cimports by name.  The
methods stay as modelx exported them, and the properties that the class
gets read the names from the object of its own space.

A sample that sets a cap is translated as one that sets none.  mx2cy reads
the arguments of a space from the ItemSpaces that the sample left, and
under a cap those are not in the dictionary of the space but with the
thread that ran the sample, where
{py:class}`~modelx_cython.tracer.MxCallTraceLogger` reads them too.
