# Copyright (c) 2023-2025 Fumito Hamamura <fumito.ham@gmail.com>

# This library is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation version 3.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library.  If not, see <http://www.gnu.org/licenses/>.

"""Naming conventions shared across the mx2cy translation pipeline.

A modelx model exported with ``Model.export()`` is a pure-Python
package whose generated names follow fixed prefixes.  This module
centralizes those prefixes and the well-known names derived from
them, so that the tracer, parser, builder, and transformer all agree
on how to recognize and generate names.

Attributes
----------
FILE_PREF : str
    ``"_mx_"``.  Prefix of generated module file names
    (``_mx_model``, ``_mx_classes``, ``_mx_sys``).
GLOBAL_PREF : str
    ``"_mx_"``.  Prefix of generated system-level method, global,
    and alias names (``_mx_assign_refs``, ``_mx_cy``, ...).
MODULE_PREF : str
    ``"_m_"``.  Prefix of subpackage names holding child spaces; a
    child space ``Foo`` lives in subpackage ``_m_Foo``.
HANDLE_PREF : str
    ``"_h_"``.  Prefix of the classes of the handles.  modelx's cap code
    gives each capped space class ``_c_<Space>`` a class
    ``_h_<Space>`` beside it: under a cap the space returns an object of
    it for an ItemSpace, in place of the ItemSpace.
SPACE_PREF : str
    ``"_c_"``.  Prefix of the class name generated for a space;
    space ``Foo`` becomes class ``_c_Foo``.
FORMULA_PREF : str
    ``"_f_"``.  Prefix of the methods holding cells formulas;
    cells ``bar`` is implemented by method ``_f_bar``.
VAR_PREF : str
    ``"_v_"``.  Prefix of instance attributes caching cells values.
HAS_PREF : str
    ``"_has_"``.  Prefix of the instance attributes, one-byte flags,
    recording whether the corresponding ``_v_`` cache entry holds a
    value.
MX_SELF : str
    ``"_self"``.  Name of the instance parameter in generated
    methods.
MX_MODEL_MOD : str
    ``"_mx_model"``.  Module defining the model class.
MX_SPACE_MOD : str
    ``"_mx_classes"``.  Module defining the space classes of a
    (sub)package.
MX_SYS_MOD : str
    ``"_mx_sys"``.  System module providing base classes.
MX_ASSIGN_REFS : str
    ``"_mx_assign_refs"``.  Name of the generated method assigning
    refs to a space.
MX_COPY_REFS : str
    ``"_mx_copy_refs"``.  Name of the generated method copying refs
    from a base space.
MX_LOCK : str
    ``"_mx_lock"``.  Attribute holding the ``threading.RLock`` shared
    by the locked spaces of a model.  Its assignment in a space's
    ``__init__`` marks the space class as locked.
MX_VAL : str
    ``"_mx_val"``.  Local variable in which a generated cache method
    keeps the value of the formula before it stores it.  It has the
    prefix so that no parameter of the cells can have its name.
MX_CAP : str
    ``"_mx_cap"``.  Attribute holding the cap on the ItemSpaces of a
    parameterized space, 0 for none.  modelx generates it, with the
    rest of the cap code, only when it exports with ``use_item_cap``.
    Its assignment in a space's ``__init__`` marks the space class as
    capped.
MX_GEN, MX_IN_USE, MX_TLS, MX_ORDER : str
    ``"_mx_gen"``, ``"_mx_in_use"``, ``"_mx_tls"`` and ``"_mx_order"``.
    The other attributes of a capped space class: the generation of
    the object, which goes up when its values are cleared; whether one
    of its cells is being calculated for a caller outside it; the
    ``threading.local`` in which each thread keeps the ItemSpaces it
    holds; and the parameters that the ordering check covers.
MX_CLEAR : str
    ``"_mx_clear"``.  Method of a capped space class that empties the
    values of the cells of one object, so that the object can be given
    to another ItemSpace.
MX_ASSIGN_PARAMS : str
    ``"_mx_assign_params"``.  Static method of a parameterized space
    class that assigns the arguments of an ItemSpace to one object of
    its tree.  The capped ``__call__`` calls it for each object that
    it gives to another key.
MX_ITEMSPACES : str
    ``"_mx_itemspaces"``.  Attribute holding the ItemSpaces of a
    parameterized space that has no cap.
MX_THREAD_ITEMS, MX_HELD, MX_ROOT : str
    ``"items"``, ``"held"`` and ``"_mx_root"``.  Where a thread keeps
    the ItemSpaces it holds under a cap: ``space._mx_tls.items.held``
    maps each key to a handle, whose ``_mx_root`` is the ItemSpace.
    ``_mx_root`` is also the local variable of the capped ``__call__``
    for the object of the ItemSpace that it returns.
MX_THREAD_ITEMS_CLS : str
    ``"ThreadItems"``.  Class of ``_mx_sys`` for what one thread holds
    of one capped space.  ``_mx_sys.pxd`` declares it an extension
    class.
MX_ITEMS, MX_WAY, MX_KEY, MX_LAST : str
    ``"_mx_items"``, ``"_mx_way"``, ``"_mx_key"`` and ``"_mx_last"``.
    Local variables of the capped ``__call__`` that the translation
    declares with C types, as it does the cap, under the name of
    :data:`MX_CAP`, and the object, under that of :data:`MX_ROOT`: the
    ``ThreadItems`` of the calling thread, the direction of the
    ordering check, the key asked for, and the key of the ItemSpace
    that the thread created last.  ``_mx_key`` is also the attribute
    of a handle for the key it was made for, as ``_mx_gen`` is the one
    for the generation that the object had then.
MX_HANDLE : str
    ``"_mx_handle"``.  Local variable of the capped ``__call__`` and of
    ``_mx_clear_items`` for a handle, declared with the class of the
    handles.
MX_CLEAR_ITEMS : str
    ``"_mx_clear_items"``.  Method of every space that discards its
    ItemSpaces.  The one of a capped space class walks the handles
    that the calling thread holds.
MX_STALE : str
    ``"_mx_stale"``.  Method of a handle that makes the error for an
    ItemSpace that was discarded.
MX_UP, MX_SPACE : str
    ``"_mx_up"`` and ``"_mx_space"``.  Attributes of a handle of a
    space below a capped space, which modelx generates for each child
    space of an ItemSpace, at any depth: the handle it was read from,
    and the object of its own space.  Such a handle has ``_mx_root``
    and ``_mx_gen`` as well, taken from the handle it was read from.
MX_MEMVIEW_DECL : str
    ``"_mx_memview_decl"``.  Function that the ``.pxd`` file of a module
    declares to name a memoryview type, in a model where a class of
    another module has a member of such a type
    (see :attr:`~modelx_cython.transformer.PXDGenerator.memview_template`).
HANDLE_FORWARDED : tuple of str
    ``("_parent", "_model", "_name")``.  The names of modelx that a
    handle reads from its ItemSpace, beside the parameters and the
    references of the space.
BASE_MODEL : str
    ``"BaseModel"``.  Name of the model base class defined in
    ``_mx_sys``.
SPACE_PARAMS : str
    ``"_v_space_params"``.  Prefix of module-level globals listing
    the parameter names of a parametrized space
    (``_v_space_params_<SpaceName>``).
CY_MOD : str
    ``"_mx_cy"``.  Alias under which the ``cython`` module is
    imported in translated modules.
NP_MOD : str
    ``"_mx_np"``.  Reserved alias for ``numpy`` (currently unused).
PD_MOD : str
    ``"_mx_pd"``.  Reserved alias for ``pandas`` (currently unused).
"""

import ctypes

FILE_PREF = "_mx_"
GLOBAL_PREF = "_mx_"
MODULE_PREF = "_m_"
SPACE_PREF = "_c_"
HANDLE_PREF = "_h_"
FORMULA_PREF = "_f_"
VAR_PREF = "_v_"
HAS_PREF = "_has_"
MX_SELF = "_self"

MX_MODEL_MOD = FILE_PREF + "model"
MX_SPACE_MOD = FILE_PREF + "classes"
MX_SYS_MOD = FILE_PREF + "sys"

MX_ASSIGN_REFS = GLOBAL_PREF + "assign_refs"
MX_COPY_REFS = GLOBAL_PREF + "copy_refs"
MX_LOCK = GLOBAL_PREF + "lock"
MX_VAL = GLOBAL_PREF + "val"
MX_CAP = GLOBAL_PREF + "cap"
MX_GEN = GLOBAL_PREF + "gen"
MX_IN_USE = GLOBAL_PREF + "in_use"
MX_TLS = GLOBAL_PREF + "tls"
MX_ORDER = GLOBAL_PREF + "order"
MX_CLEAR = GLOBAL_PREF + "clear"
MX_ASSIGN_PARAMS = GLOBAL_PREF + "assign_params"
MX_ITEMSPACES = GLOBAL_PREF + "itemspaces"
MX_THREAD_ITEMS = "items"
MX_HELD = "held"
MX_ROOT = GLOBAL_PREF + "root"
MX_THREAD_ITEMS_CLS = "ThreadItems"
MX_ITEMS = GLOBAL_PREF + "items"
MX_WAY = GLOBAL_PREF + "way"
MX_KEY = GLOBAL_PREF + "key"
MX_LAST = GLOBAL_PREF + "last"
MX_HANDLE = GLOBAL_PREF + "handle"
MX_CLEAR_ITEMS = GLOBAL_PREF + "clear_items"
MX_STALE = GLOBAL_PREF + "stale"
MX_UP = GLOBAL_PREF + "up"
MX_SPACE = GLOBAL_PREF + "space"
MX_MEMVIEW_DECL = GLOBAL_PREF + "memview_decl"
HANDLE_FORWARDED = ("_parent", "_model", "_name")
MX_POW = GLOBAL_PREF + "pow"
BASE_MODEL = "BaseModel"
SPACE_PARAMS = VAR_PREF + "space_params"
CY_MOD = GLOBAL_PREF + "cy"
NP_MOD = GLOBAL_PREF + "np"
PD_MOD = GLOBAL_PREF + "pd"



def is_user_defined(name: str):
    """Return True if *name* is a user-defined modelx name.

    Any name starting with an underscore is treated as
    system-generated (this covers all the ``_mx_``/``_m_``/``_c_``/
    ``_f_``/``_v_``/``_has_`` prefixes above) and yields False;
    every other name yields True.
    """
    if name[:1] == "_":
        return False
    else:
        return True


