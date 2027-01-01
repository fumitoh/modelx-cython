from libc.math cimport (
    pow as _mx_c_pow, floor as _mx_c_floor, isfinite as _mx_c_isfinite)
from libc.string cimport memset as _mx_c_memset


cdef inline double _mx_pow(double b, double e) except? -1.0:
    """``**`` between operands mx2cy has typed as C numbers.

    Cython would otherwise evaluate a fractional power on
    ``double complex``, which is slower and does not compile at all
    where the result is compared.  Only powers whose exponent is
    provably floating are rewritten to this, so integer arithmetic is
    unaffected; see :mod:`modelx_cython.powers`.

    Raises rather than returning the ``nan`` or ``inf`` C ``pow``
    gives for the two inputs a model should not have produced: a
    negative base under a fractional exponent, where Python returns a
    complex number the compiled model has no type for, and ``0.0`` to
    a negative power, where Python itself raises.  Both guards are
    limited to finite operands, because CPython disposes of an
    infinite base or exponent before either case applies and C ``pow``
    already agrees with it there.  Other divergences from Python's
    ``float.__pow__`` are left alone, notably overflow, on which
    Python raises and every C double in the generated model saturates.
    """
    if _mx_c_isfinite(b) and _mx_c_isfinite(e):
        if b < 0.0 and e != _mx_c_floor(e):
            raise ValueError(
                "a negative number cannot be raised to a fractional power")
        if b == 0.0 and e < 0.0:
            raise ZeroDivisionError("0.0 cannot be raised to a negative power")
    return _mx_c_pow(b, e)


cdef inline void _mx_clear_flags(void *flags, size_t size) noexcept nogil:
    """Take off the ``_has_`` flags of a cells cached in a C array.

    ``flags`` is the array of the flags and ``size`` its size in bytes.
    ``_mx_clear`` of a space class that modelx exported with the cap
    code calls it for each such cells, to make the cells calculate
    again when the object is given to another ItemSpace.  The object
    belongs to one thread then, so no ordering is needed, and a locked
    space has no cap.
    """
    _mx_c_memset(flags, 0, size)


cdef extern from *:
    """
    /* Atomic accessors for the _has_ flags of locked Spaces.
       The writer stores the cached value, then the flag, under the model
       lock; a reader that sees the flag is therefore guaranteed to see the
       value, without taking the lock. A flag is one byte, and pyatomic.h has
       no acquire/release pair for a byte, so the load and the store are the
       sequentially consistent ones, which order at least as strongly.
       pyatomic.h is included by Python.h from CPython 3.13, the first
       version with a free-threaded build; a build with the GIL needs no
       ordering, and neither does an older version of Python. */
    #if defined(Py_GIL_DISABLED)
    #define __MX_LOAD_FLAG(p)      _Py_atomic_load_uint8((const uint8_t *)(p))
    #define __MX_STORE_FLAG(p, v)  _Py_atomic_store_uint8((uint8_t *)(p), (uint8_t)(v))
    #else
    #define __MX_LOAD_FLAG(p)      (*(p))
    #define __MX_STORE_FLAG(p, v)  ((void)(*(p) = (unsigned char)(v)))
    #endif
    """
    bint _mx_load_flag "__MX_LOAD_FLAG" (unsigned char *p) noexcept nogil
    void _mx_store_flag "__MX_STORE_FLAG" (unsigned char *p, bint v) noexcept nogil

cdef class BaseMxObject:
    pass

cdef class BaseParent(BaseMxObject):

    cdef public dict  _mx_spaces
    cdef public BaseParent _parent
    cdef public BaseModel _model
    cdef public str _name
    # The threading.RLock shared by the locked Spaces of the model, or None.
    # Declared on the common base of the model and of the Spaces: a locked
    # Space reads it through its typed _model field and through itself.
    cdef public object _mx_lock

cdef class BaseModel(BaseParent):
    pass

cdef class BaseSpace(BaseParent):

    cdef bint _mx_is_cells_set
    cdef dict _mx_cells

    cdef BaseSpace _space
    cdef dict _mx_itemspaces
    cdef public list _mx_roots


# What one thread holds of one Space with a cap: the cap code of modelx
# keeps one for each thread in the threading.local of the Space.  An
# extension class, so that __call__ of a capped class, which declares its
# variable of this type, reads the dict as a C field.
cdef class ThreadItems:

    # key -> handle, in the order of creation.  Public, as way is, for
    # check_item_order() of _mx_sys.py, which is given a ThreadItems
    # without a type
    cdef public dict held
    # The direction of the ordering check: a number for a Space with one
    # parameter, and a list for one with several
    cdef public object way


# A C function for the modules of the package, so that a request for an
# ItemSpace under a cap makes no Python call for it
cpdef ThreadItems thread_items(object store)
