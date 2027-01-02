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

"""Rewrite exported model modules for Cython and emit .pxd declarations.

This module implements the code-generation stage of mx2cy. Given the
combined lexical and runtime information in a
:class:`~modelx_cython.builder.ModuleInfo`, it provides:

* :class:`PXDGenerator`, which renders a Cython ``.pxd`` declaration
  file for a model module from string templates.
* :class:`ModuleTransformer`, a libcst transformer that rewrites the
  module source into Cython pure-Python mode by injecting cimports,
  decorating space classes and methods, declaring cache variables and
  typed attributes in place of the exported ``__slots__``, replacing
  arrayable cells' method bodies with C-array cache lookups, and
  prepending dict-cache initialization to the other cells with
  parameters.

Methods that Cython cannot compile at the C level are left as plain
Python methods and omitted from the ``.pxd`` declarations: public
cells methods whose bodies contain closures (nested functions,
lambdas, generator expressions or ``yield``), ``_f_`` formulas
containing ``yield``, and cells called with keyword arguments
anywhere in the model (C-level calls are positional-only; their
``_f_`` formulas stay compiled).  Uncached cells, whose public
method is the formula itself and which have no ``_f_`` method, keep
their body and get no cache storage.

A space class that modelx exported with the cap code
(:attr:`~modelx_cython.builder.ClassInfo.is_capped`) gets the fields of
the cap declared, its ``_mx_clear`` method written for the compiled
caches and made a C method, and C types for the local variables of its
``__call__``, which is the path of every request for an ItemSpace.
Where ``__call__`` gives an object to another key, the new arguments
are assigned in place, as C fields.  The class of the handles that the
space returns under a cap becomes an extension class too, with a typed
field for the object of the ItemSpace, so that its methods call the
cells of the object in C.  It also gets a property for each name that
it reads from the object.  The rest of the cap code is compiled as
modelx exported it.

The class of a space below a capped space
(:attr:`~modelx_cython.builder.ClassInfo.is_below_capped`) has
``_mx_clear`` and a class of handles as well, which are translated in
the same way.  A handle of such a space is made from the handle above
it, and its fields have the classes above for their types.

The Cython decorators are written through the module's cython import
alias ``_mx_cy`` (for example ``@_mx_cy.cclass`` for
``cython.cclass``), which :meth:`ModuleTransformer.leave_Module`
injects as ``import cython as _mx_cy``.
"""

from typing import Union, Sequence, Mapping
try:
    from types import NoneType
except ImportError: # Python -3.9
    NoneType = type(None)

import textwrap
from functools import cached_property
import libcst as cst
from libcst._flatten_sentinel import FlattenSentinel
from libcst._nodes.module import Module
from libcst._nodes.statement import BaseStatement, ClassDef
from libcst._removal_sentinel import RemovalSentinel
import libcst.matchers as m
from libcst.metadata import ParentNodeProvider, ScopeProvider, GlobalScope, ClassScope

from modelx_cython.parser import ParentScopeAddin
from modelx_cython.builder import ModuleInfo, CombinedCellsInfo
from modelx_cython.powers import rewrite_powers

from modelx_cython.consts import (
    FORMULA_PREF,
    CY_MOD,
    GLOBAL_PREF,
    VAR_PREF,
    HAS_PREF,
    SPACE_PREF,
    MODULE_PREF,
    MX_SELF,
    MX_SYS_MOD,
    MX_SPACE_MOD,
    MX_ASSIGN_REFS,
    MX_COPY_REFS,
    MX_LOCK,
    MX_VAL,
    MX_CLEAR,
    MX_CAP,
    MX_ROOT,
    MX_THREAD_ITEMS_CLS,
    MX_ITEMS,
    MX_WAY,
    MX_KEY,
    MX_LAST,
    MX_GEN,
    MX_HANDLE,
    MX_CLEAR_ITEMS,
    MX_STALE,
    MX_UP,
    MX_ASSIGN_PARAMS,
    MX_MEMVIEW_DECL,
    is_user_defined,
)

from modelx_cython.typedefs import (
    CY_BOOL_T, CY_INT_T, CY_INT_T_P, CY_FLOAT_T, CY_FLAG_T, CY_FLAG_T_P,
    CAP_FIELDS)

class PXDGenerator:
    """Generate a Cython ``.pxd`` declaration file for a model module.

    Renders the textual content of the ``.pxd`` file matching the
    ``.py`` module produced by :class:`ModuleTransformer`. For each
    space class (``_c_``-prefixed) in the module, a ``cdef class``
    block deriving from ``_mx_sys.BaseSpace`` is emitted, declaring
    cache variables, public refs and child-space attributes, and
    ``cdef``/``cpdef`` method signatures.

    Parameters
    ----------
    module : ModuleInfo
        Combined lexical and runtime information for the module to
        declare.

    Attributes
    ----------
    pxd_template : str
        Template for the whole file: cmodule cimports, the ``_mx_sys``
        cimport, child-space cimports, then class definitions.
    cls_template : str
        Template for one ``cdef class`` block, including the
        ``_mx_copy_refs`` declaration, and that of ``_mx_clear`` for a
        class that has the method.
    handle_template : str
        Template for the ``cdef class`` block of the handles of a
        space class.
    memview_template : str
        A function that names a memoryview type, for a module that
        names none (see :attr:`declare_memview`).
    module : ModuleInfo
        The module being declared.
    declare_memview : bool
        Whether a class of another module of the model has a member of
        a memoryview type.  The ``.pxd`` file of a module that names no
        such type itself then gets ``memview_template``.  Set by
        :func:`modelx_cython.cli.main_handler` once the declarations of
        every module are known; False until then.
    """

    pxd_template = textwrap.dedent("""\
    {cmodule_imports}
    from {package} cimport {MX_SYS_MOD}
    {child_cimports}

    {class_defs}
    """)

    cls_template = textwrap.dedent("""\
    cdef class {class_name}({MX_SYS_MOD}.BaseSpace):

    {private_var_defs}
    {public_var_defs}

        cpdef {MX_COPY_REFS}({class_name} {MX_SELF}, object base, object base_root)
    {clear_def}
    {private_meth_defs}
    {public_meth_defs}
    """)

    handle_template = textwrap.dedent("""\
    cdef class {handle_name}:

    {field_defs}
    """)

    # Every module of a model sees the classes of all the others: each
    # cimports _mx_sys from the package, whose __init__.pxd cimports the
    # classes of the model, and so on down.  So the C file of a module has
    # the struct of a class that caches an array in a memoryview, whether
    # the module uses the class or not, and that struct needs the C type of
    # a memoryview.  Cython declares the type in a module that names a
    # memoryview itself.  A module that names none should get it from the
    # .pxd file that names one, and a bug in Cython loses it on the way
    # (seen in 3.0.12 to 3.3.2).  Cython keeps the .pxd files that it loads
    # under the names by which they are cimported, not under their full
    # names, and "from . cimport _mx_classes" in each __init__.pxd gives
    # the files of all the modules of a model the same name.  So each file
    # replaces the one loaded before it, and the C declarations that the
    # replaced file needs are lost.  Only the file loaded last is left,
    # beside the module's own, which is kept under its full name.  The
    # module of a space that has child spaces loads the file of their
    # module last.  So a model with spaces three levels deep, and an array
    # cached in a space of the model, stops in the C compiler with "unknown
    # type name '__Pyx_memviewslice'".  A function that names the type in
    # the module's own .pxd file makes Cython declare it there whatever was
    # lost.  Nothing calls it.  It can go when every supported version of
    # Cython keeps the files under their full names.  Reported as
    # https://github.com/cython/cython/issues/8330
    memview_template = textwrap.dedent("""\

    cdef inline bint {name}(const double[:] x) noexcept:
        return True
    """)

    def __init__(self, module: ModuleInfo):
        """Store the ``ModuleInfo`` to generate declarations for."""
        self.module = module
        self.declare_memview = False

    @cached_property
    def package(self) -> str:
        """Top-level package name.

        The first dotted component of the module's fully qualified
        name.
        """
        return self.module.fqname.split(".")[0]

    @cached_property
    def cmodule_imports(self) -> str:
        """``cimport`` statements for external C modules.

        One ``cimport <name>`` line per entry in the module's
        ``cimports`` (modules that provide declared ref types), joined
        with newlines.
        """
        stmts = []
        for ci in self.module.cimports:
            stmts.append(f"cimport {ci}")
        return "\n".join(stmts)

    @cached_property
    def code(self):
        """Full text of the ``.pxd`` file.

        Fills ``pxd_template`` with the package name, cmodule
        cimports, child-space cimports and the class definitions.  A
        module that names no memoryview type, in a model that has one
        elsewhere, gets ``memview_template`` at its end (see
        :attr:`declare_memview`).
        """
        code = self.pxd_template.format(
            package=self.package,
            cmodule_imports=self.cmodule_imports,
            MX_SYS_MOD=MX_SYS_MOD,
            child_cimports=self.child_cimports,
            class_defs=self.class_defs
        )
        if self.declare_memview and not self.names_memoryview:
            code += self.memview_template.format(name=MX_MEMVIEW_DECL)
        return code

    @cached_property
    def names_memoryview(self):
        """Whether a declaration of the module names a memoryview type,
        as that of a cells that caches an array does: ``const
        double[:]``.  A C array is declared with its size, ``double[8]``,
        so the colon tells the two apart."""
        return "[:" in self.class_defs

    @cached_property
    def class_defs(self):
        """``cdef class`` blocks for every class in the module.

        One block per class, rendered by :meth:`a_class_def` and
        joined by blank lines.  The block of a capped space class, and
        of a class below a capped space, is followed by that of its
        handles (:meth:`a_handle_def`), which names the space class as
        the type of a field.
        """
        stmts = []
        for cls in self.module.classes.keys():
            stmts.append(self.a_class_def(cls))
            if self.module.classes[cls].handle_name:
                stmts.append(self.a_handle_def(cls))
        return "\n\n".join(stmts)

    def a_handle_def(self, name):
        """Render the ``cdef class`` block of the handles of a space
        class.

        The fields are those of
        :attr:`~modelx_cython.builder.ClassInfo.handle_fields`: the
        object of the space has the space class for its type, and a
        handle of a space below a capped space names the capped class
        and the class of the handles above as well.  The methods of the
        class are plain ``def`` methods and need no declaration.

        Parameters
        ----------
        name : str
            Name of the space class (``_c_``-prefixed).
        """
        fields = "".join(
            f"cdef {visibility + ' ' if visibility else ''}"
            f"{c_type} {field}\n"
            for field, c_type, _, visibility
            in self.module.classes[name].handle_fields)
        return self.handle_template.format(
            handle_name=self.module.classes[name].handle_name,
            field_defs=textwrap.indent(fields, ' ' * 4))

    def a_class_def(self, name):
        """Render the ``cdef class`` block for one space class.

        Parameters
        ----------
        name : str
            Name of the class (``_c_``-prefixed).

        Returns
        -------
        str
            ``cls_template`` filled with the class's variable and
            method declarations, indented for the class body.
        """
        return self.cls_template.format(
            class_name=name,
            MX_SYS_MOD=MX_SYS_MOD,
            private_var_defs=textwrap.indent(
                self.private_var_defs(name) + self.cap_var_defs(name), ' ' * 4),
            public_var_defs=textwrap.indent(self.public_var_defs(name), ' ' * 4),
            MX_COPY_REFS=MX_COPY_REFS,
            MX_SELF=MX_SELF,
            clear_def=textwrap.indent(self.clear_def(name), ' ' * 4),
            private_meth_defs=textwrap.indent(self.private_meth_defs(name), ' ' * 4),
            public_meth_defs=textwrap.indent(self.public_meth_defs(name), ' ' * 4)
        )

    @cached_property
    def child_cimports(self):
        """``cimport`` lines for child-space submodules.

        One ``from cython.cimports.<parent> import <child>`` line per
        submodule, where ``<parent>`` is the module's parent package.
        """
        # cimports for child spaces
        parent = ".".join(self.module.fqname.split(".")[:-1])
        stmts = []
        for child in self.module.sub_modules:
            stmts.append(f"from cython.cimports.{parent} import {child}\n")

        return "".join(stmts)

    def private_var_defs(self, cls_name):
        """``cdef`` declarations for a class's cells cache variables.

        For each non-special cells with a ``_f_`` formula method: a
        cells with parameters gets a C-array value cache ``_v_<name>``
        and a flag array ``_has_<name>`` when typed and arrayable, or a
        single ``cdef dict _v_<name>`` otherwise; a cells without
        parameters gets a scalar ``_v_<name>`` of its return type plus
        a flag ``_has_<name>``.  A flag is one byte
        (:data:`~modelx_cython.typedefs.CY_FLAG_T`).  Uncached cells
        (no ``_f_`` method) get no cache storage.

        Parameters
        ----------
        cls_name : str
            Name of the class whose cells caches are declared.

        Returns
        -------
        str
            Concatenated declaration lines.
        """

        cls_info = self.module.classes[cls_name]
        decl_stmts = []
        for cells in cls_info.cells.values():

            assert cells.module == self.module.fqname
            assert cells.cls == cls_name

            if cells.is_special():
                continue

            if not cells.has_formula_def:
                # uncached cells: the public method is the formula itself
                # and no cache storage exists
                continue

            if cells.has_args():
                if cells.has_typeinfo() and cells.is_arrayable():

                    var_name = VAR_PREF + cells.name
                    var_type = cells.get_array_decl_expr(c_style=True)
                    decl_stmts.append(f"cdef {var_type} {var_name}\n")

                    has_name = HAS_PREF + cells.name
                    has_type = cells.get_array_decl_expr(
                                rettype_expr=CY_FLAG_T, c_style=True)
                    decl_stmts.append(f"cdef {has_type} {has_name}\n")

                else:
                    decl_stmts.append(f"cdef dict {VAR_PREF + cells.name}\n")
            else:
                rettype = cells.get_rettype_expr(c_style=True)
                decl_stmts.append(f"cdef {rettype} {VAR_PREF + cells.name}\n")
                decl_stmts.append(f"cdef {CY_FLAG_T} {HAS_PREF + cells.name}\n")

        return "".join(decl_stmts)

    def cap_var_defs(self, cls_name):
        """``cdef`` declarations for the fields of the cap.

        One line per entry of
        :data:`~modelx_cython.typedefs.CAP_FIELDS` for a capped class
        (see :attr:`~modelx_cython.builder.ClassInfo.is_capped`), and
        nothing for any other class.

        Parameters
        ----------
        cls_name : str
            Name of the class whose fields are declared.

        Returns
        -------
        str
            Concatenated declaration lines.
        """
        if not self.module.classes[cls_name].is_capped:
            return ""
        return "".join(
            f"cdef {visibility + ' ' if visibility else ''}{c_type} {name}\n"
            for name, c_type, _, visibility in CAP_FIELDS)

    def clear_def(self, cls_name):
        """``cpdef`` declaration of ``_mx_clear``.

        For a class that defines the method
        (see :attr:`~modelx_cython.builder.ClassInfo.has_clear`): a
        capped class, and the class of a space below a capped space.
        The capped ``__call__`` then calls it in C for each object that
        it gives to another key.  Nothing for any other class.
        """
        if not self.module.classes[cls_name].has_clear:
            return ""
        return f"cpdef {MX_CLEAR}({cls_name} {MX_SELF})\n"

    def public_var_defs(self, cls_name):
        """``cdef public`` declarations for refs and child spaces.

        Emits one typed ``cdef public`` line per ref (skipping refs
        that name a child space, which are declared below), followed
        by one line per child space typed as
        ``<module>._mx_classes._c_<space>``, where ``<module>`` is the
        class's own submodule (``_m_`` plus the class name suffix).

        Parameters
        ----------
        cls_name : str
            Name of the class whose attributes are declared.

        Returns
        -------
        str
            Concatenated declaration lines.
        """

        decl_stmts = []
        for ref in self.module.classes[cls_name].refs.values():

            assert ref.module == self.module.fqname and ref.cls == cls_name

            if ref.name in self.module.classes[cls_name].spaces:
                # declared below as a child space
                continue

            stmt = f"cdef public {ref.get_type_expr(c_style=True)} {ref.name}\n"
            decl_stmts.append(stmt)

        # Declare child spaces
        for space in self.module.classes[cls_name].spaces:
            mod_name = MODULE_PREF + cls_name[len(SPACE_PREF):]  # Replace prefix for submodule
            rel_path = mod_name + "." + MX_SPACE_MOD + "." + SPACE_PREF + space

            stmt = f"cdef public {rel_path} {space}\n"
            decl_stmts.append(stmt)

        return "".join(decl_stmts)

    def _add_param_type_hints(
        self, cls_name: str, cells_name: str, formula=False
    ) -> str:
        """Build the C-style parameter list for a cells method.

        Starts with ``<cls_name> _self``; parameter types come from the
        traced type info when available, otherwise ``object``; with
        ``formula``, they are the types of the ``_f_`` method (see
        :meth:`~modelx_cython.builder.CombinedCellsInfo.arg_type`).
        Parameters with default values are suffixed with ``=*``, as
        required in ``.pxd`` declarations.
        """

        cells = self.module.classes[cls_name].cells[cells_name]
        params = [f"{cls_name} {MX_SELF}"]  # add _self first

        # Add parameter type hints. Parameters with default values are
        # marked with '=*' as required for pxd declarations.
        if cells and cells.has_typeinfo() and cells.has_args():
            for param in cells.params:
                type_ = cells.get_argtype_expr(
                    param, c_style=True, formula=formula)
                default = "=*" if param in cells.params_with_defaults else ""
                params.append(f"{type_} {param}{default}")
        else:
            for p in cells.params:
                default = "=*" if p in cells.params_with_defaults else ""
                params.append(f"object {p}{default}")

        return ", ".join(params)

    def private_meth_defs(self, cls_name):
        """``cdef`` declarations for ``_f_``-prefixed formula methods.

        One declaration per non-special cells; the return type comes
        from the traced type info when available, otherwise
        ``object``.  Cells without a ``_f_`` method (uncached) and
        formulas containing ``yield`` (kept as plain Python methods)
        are omitted.

        Parameters
        ----------
        cls_name : str
            Name of the class whose formula methods are declared.

        Returns
        -------
        str
            Concatenated declaration lines.
        """

        decl_stmts = []
        for cells in self.module.classes[cls_name].cells.values():

            if cells.is_special():
                continue

            if not cells.has_formula_def or cells.formula_is_generator:
                # no _f_ method exists, or it stays a plain Python method
                continue

            if cells and cells.has_typeinfo():
                rettype = cells.get_rettype_expr(c_style=True)
                parameters = self._add_param_type_hints(
                    cls_name=cls_name, cells_name=cells.name, formula=True
                )
                decl_stmts.append(
                    f"cdef {rettype} {FORMULA_PREF + cells.name}({parameters})\n"
                )
            else:
                parameters = self._add_param_type_hints(
                    cls_name=cls_name, cells_name=cells.name, formula=True
                )
                decl_stmts.append(
                    f"cdef object {FORMULA_PREF + cells.name}({parameters})\n"
                )

        return "".join(decl_stmts)

    def public_meth_defs(self, cls_name):
        """``cpdef`` declarations for public cells methods.

        One declaration per non-special cells, mirroring
        :meth:`private_meth_defs` but without the ``_f_`` prefix.
        Cells whose bodies contain closures and cells called with
        keyword arguments are omitted: their public methods stay
        plain Python methods.

        Parameters
        ----------
        cls_name : str
            Name of the class whose cells methods are declared.

        Returns
        -------
        str
            Concatenated declaration lines.
        """

        decl_stmts = []
        for cells in self.module.classes[cls_name].cells.values():

            if cells.is_special():
                continue

            if cells.body_has_closure or cells.called_with_kwargs:
                # stays a plain Python method
                continue

            if cells and cells.has_typeinfo():
                rettype = cells.get_rettype_expr(c_style=True)
                parameters = self._add_param_type_hints(
                    cls_name=cls_name, cells_name=cells.name
                )
                decl_stmts.append(
                    f"cpdef {rettype} {cells.name}({parameters})\n"
                )
            else:
                parameters = self._add_param_type_hints(
                    cls_name=cls_name, cells_name=cells.name
                )
                decl_stmts.append(
                    f"cpdef object {cells.name}({parameters})\n"
                )

        return "".join(decl_stmts)


class ModuleTransformer(m.MatcherDecoratableTransformer, ParentScopeAddin):
    """Rewrite a model module into Cython pure-Python mode.

    A libcst transformer that injects cimports of ``_mx_sys`` and
    child-space modules, decorates space classes with
    ``@_mx_cy.cclass`` (``cython.cclass`` via the module's cython
    alias), declares cache variables, refs and child spaces as
    class-level annotations, strips cache initialization from
    ``__init__``, and rewrites methods with Cython decorators, type
    annotations and caching bodies.  The class of the handles of a
    capped space, and of a space below one, becomes an extension class
    as well (see :meth:`_handle_class`).

    Parameters
    ----------
    source : str
        Source code of the module to transform.
    module : ModuleInfo
        Combined lexical and runtime information for the module.

    Attributes
    ----------
    wrapper : libcst.metadata.MetadataWrapper
        Metadata wrapper around the parsed source module.
    module : ModuleInfo
        The module information passed to the constructor.
    package : str
        Top-level package name of the module.
    """

    METADATA_DEPENDENCIES = (ScopeProvider, ParentNodeProvider)

    def __init__(
        self,
        source: str,
        module: ModuleInfo,
        resolver=None,
        cells_kinds=None,
        ref_kinds=None,
    ) -> None:
        """Parse ``source`` and record the module info and package.

        ``resolver``, ``cells_kinds`` and ``ref_kinds`` are the
        model-wide inputs of :mod:`modelx_cython.powers`; without them
        no ``**`` is rewritten and every formula body is emitted as
        modelx exported it.
        """
        super().__init__()
        self.wrapper = cst.metadata.MetadataWrapper(cst.parse_module(source))
        self._module_node = self.wrapper.module
        self.module = module
        self.package = module.fqname.split(".")[0]
        self._resolver = resolver
        self._cells_kinds = cells_kinds or {}
        self._ref_kinds = ref_kinds or {}
        # the classes of the handles, each with its space class: that of
        # a capped space, or of a space below one
        self._handles = {
            cls_info.handle_name: cls_info
            for cls_info in module.classes.values() if cls_info.handle_name}

    def _rewrite_powers(self, node, cls_info, cells):
        """Rewrite the provably real ``**`` of one formula body.

        See :mod:`modelx_cython.powers`; the node is returned unchanged
        when no operand pair can be typed.
        """
        return rewrite_powers(
            node, self._resolver, self._cells_kinds, self._ref_kinds,
            cls_info.fqname, cells,
        )

    @property   # cannot use cached_property in Transformer
    def transformed(self):
        """Transformed module tree.

        Each access re-runs the transformation by visiting the
        wrapped module with this transformer.
        """
        return self.wrapper.visit(self)

    def leave_Module(self, original_node: Module, updated_node: Module) -> Module:
        """Prepend cimports of ``_mx_sys`` and each child-space module,
        plus ``import cython as _mx_cy``, to the module body."""

        # cimports for child spaces
        parent = ".".join(self.module.fqname.split(".")[:-1])
        stmts = []
        for child in self.module.sub_modules:
            stmts.append(cst.parse_statement(
                f"from cython.cimports.{parent} import {child}",
                config=updated_node.config_for_parsing,
            ))

        return updated_node.with_changes(
            body=(
                cst.parse_statement(
                    f"from cython.cimports.{self.package} import {MX_SYS_MOD}",
                    config=updated_node.config_for_parsing,
                ),
                *stmts,
                cst.parse_statement(
                    f"import cython as {CY_MOD}", config=updated_node.config_for_parsing
                ),
                *updated_node.body,
            )
        )

    def leave_ClassDef(
        self, original_node: ClassDef, updated_node: ClassDef
    ) -> Union[BaseStatement, FlattenSentinel[BaseStatement], RemovalSentinel]:
        """Add ``@_mx_cy.cclass`` to top-level space classes and
        prepend class-level annotations for cells cache variables
        (skipping uncached cells, which have none), refs (skipping
        those also declared as child spaces) and child-space
        attributes; a class of handles is rewritten by
        :meth:`_handle_class`; other classes pass through unchanged."""
        cls_name: str = original_node.name.value
        if cls_name in self._handles and isinstance(
            self.get_metadata(ScopeProvider, original_node), GlobalScope
        ):
            return self._handle_class(updated_node, self._handles[cls_name])

        if cls_name[: len(SPACE_PREF)] == SPACE_PREF and isinstance(
            self.get_metadata(ScopeProvider, original_node), GlobalScope
        ):
            cls_info = self.module.classes[cls_name]
            decl_stmts = []
            for cells in cls_info.cells.values():

                assert cells.module == self.module.fqname
                assert cells.cls == cls_name

                if cells.is_special():
                    continue

                if not cells.has_formula_def:
                    # uncached cells: the public method is the formula itself
                    # and no cache storage exists
                    continue

                if cells.has_args():
                    if cells.has_typeinfo() and cells.is_arrayable():
                        decl_stmts.append(
                            cst.parse_statement(
                                VAR_PREF
                                + cells.name
                                + ": "
                                + cells.get_array_decl_expr(),
                                config=self._module_node.config_for_parsing,
                            )
                        )
                        decl_stmts.append(
                            cst.parse_statement(
                                HAS_PREF
                                + cells.name
                                + ": "
                                + cells.get_array_decl_expr(
                                    rettype_expr=f"{CY_MOD}.{CY_FLAG_T_P}",
                                ),
                                config=self._module_node.config_for_parsing,
                            )
                        )
                    else:
                        decl_stmts.append(
                            cst.parse_statement(
                                VAR_PREF + cells.name + ": dict",
                                config=self._module_node.config_for_parsing,
                            )
                        )
                else:
                    rettype = cells.get_rettype_expr()
                    decl_stmts.append(
                        cst.parse_statement(
                            VAR_PREF + cells.name + ": " + rettype,
                            config=self._module_node.config_for_parsing,
                        )
                    )

                    decl_stmts.append(
                        cst.parse_statement(
                            HAS_PREF + cells.name + ": " + CY_MOD + "." + CY_FLAG_T_P,
                            config=self._module_node.config_for_parsing,
                        )
                    )

            if cls_info.is_capped:
                # the fields of the cap, which __init__ assigns
                for name, _, py_type, _ in CAP_FIELDS:
                    decl_stmts.append(
                        cst.parse_statement(
                            name + ": " + py_type,
                            config=self._module_node.config_for_parsing,
                        )
                    )

            is_first = True
            for ref in self.module.classes[cls_name].refs.values():

                assert ref.module == self.module.fqname and ref.cls == cls_name

                if ref.name in self.module.classes[cls_name].spaces:
                    # declared below as a child space
                    continue

                stmt = cst.parse_statement(
                    f"{ref.name}: {ref.get_type_expr()}",
                    config=self._module_node.config_for_parsing,
                )
                if is_first:
                    stmt = stmt.with_changes(
                        leading_lines=tuple(stmt.leading_lines) + (cst.EmptyLine(),)
                    )
                    is_first = False

                decl_stmts.append(stmt)

            # Declare child spaces
            is_first = True
            for space in self.module.classes[cls_name].spaces:

                mod_name = MODULE_PREF + cls_name[len(SPACE_PREF):]  # Replace prefix for submodule
                rel_path = mod_name + "." + MX_SPACE_MOD + "." + SPACE_PREF + space

                stmt = cst.parse_statement(
                    f"{space}: {rel_path}",
                    config=self._module_node.config_for_parsing,
                )
                if is_first:
                    stmt = stmt.with_changes(
                        leading_lines=tuple(stmt.leading_lines) + (cst.EmptyLine(),)
                    )
                    is_first = False

                decl_stmts.append(stmt)

            decorator = cst.Decorator(
                decorator=cst.Attribute(value=cst.Name(CY_MOD), attr=cst.Name("cclass"))
            )

            if decl_stmts:
                # Add blank lines below classdef
                decl_stmts[0] = decl_stmts[0].with_changes(
                    leading_lines=tuple(decl_stmts[0].leading_lines) + (cst.EmptyLine(),)
                )
                indented_block = cst.ensure_type(
                    updated_node.body, cst.IndentedBlock
                ).with_changes(body=tuple(decl_stmts) + updated_node.body.body)
                return updated_node.with_changes(
                    decorators=(decorator,), body=indented_block
                )
            else:
                return updated_node.with_changes(decorators=(decorator,))
        else:
            return updated_node

    @m.call_if_inside(m.ClassDef())
    @m.call_if_inside(m.FunctionDef(name=cst.Name("__init__")))
    @m.leave(m.SimpleStatementLine())
    def remove_cache_assigns(self, original_node, updated_node):
        """Remove ``_self._v_*`` and ``_self._has_*`` assignments from
        the ``__init__`` body of a space class.

        The dict caches of a locked class are the exception: their
        ``_self._v_<name> = {}`` stays, so that the dict exists before any
        thread calls the cells, instead of being created lazily on first
        use by :meth:`_add_dict_assign`, which several threads could do
        at once."""
        funcdef = self.get_parent(original_node, level=2)
        clsdef = self.get_parent(funcdef, level=2)
        if (
            m.matches(funcdef, m.FunctionDef(name=cst.Name("__init__")))
            and m.matches(clsdef, m.ClassDef())
            and clsdef.name.value[: len(SPACE_PREF)] == SPACE_PREF
            and m.matches(original_node, m.SimpleStatementLine(body=(m.Assign(),)))
            and m.matches(
                original_node.body[0],
                m.Assign(
                    targets=(m.AssignTarget(target=m.Attribute(value=m.Name(MX_SELF))),)
                ),
            )
            and (
                original_node.body[0].targets[0].target.attr.value[: len(HAS_PREF)]
                == HAS_PREF
                or original_node.body[0].targets[0].target.attr.value[: len(VAR_PREF)]
                == VAR_PREF
            )
        ):
            attr = original_node.body[0].targets[0].target.attr.value
            cls_info = self.module.classes.get(clsdef.name.value)
            if (cls_info is not None and cls_info.is_locked
                    and attr[: len(VAR_PREF)] == VAR_PREF):
                cells = cls_info.cells.get(attr[len(VAR_PREF):])
                if cells is not None and cells.uses_dict_cache:
                    return updated_node
            return cst.RemoveFromParent()

        return updated_node

    @m.call_if_inside(m.ClassDef())
    @m.leave(m.SimpleStatementLine())
    def remove_slots_decl(self, original_node, updated_node):
        """Remove the ``__slots__`` declaration from a space class body.

        ``@_mx_cy.cclass`` stores the attributes of a space in C struct
        fields, so a ``__slots__`` tuple carried over from the export
        creates no storage.  Cython keeps it as a plain class
        attribute, where it would name members that ``getattr`` cannot
        reach and make :func:`copyreg._slotnames` report attributes the
        object does not have.

        The statement is removed only from the body of a top-level
        space class, which is the same condition under which
        :meth:`leave_ClassDef` attaches the decorator, and from that of
        a class of handles, which becomes an extension class too."""
        if (self.is_space_scope(original_node)
                or self._is_handle_scope(original_node)) and m.matches(
            original_node,
            m.SimpleStatementLine(
                body=(
                    m.Assign(targets=(m.AssignTarget(target=m.Name("__slots__")),)),
                )
            ),
        ):
            return cst.RemoveFromParent()

        return updated_node

    def _add_param_type_hints(
        self, funcdef: cst.FunctionDef, cls_name: str
    ) -> Union[cst.Parameters, NoneType]:
        """Return ``funcdef``'s parameters with type annotations from
        the traced types (falling back to ``object`` when no type
        information was sampled) added to the parameters other than ``_self``,
        looking up the cells by the method name with any ``_f_``
        prefix stripped; an ``_f_`` method gets the types of the
        formula (see
        :meth:`~modelx_cython.builder.CombinedCellsInfo.arg_type`)."""
        param_list = list(funcdef.params.params + funcdef.params.posonly_params)[
            1:
        ]  # remove _self

        name = funcdef.name.value
        formula = name[:len(FORMULA_PREF)] == FORMULA_PREF
        if formula:
            name = name[len(FORMULA_PREF):]

        cells = self.module.classes[cls_name].cells[name]

        # Add parameter type hints
        updated_params = [funcdef.params.params[0]]  # add _self first
        for param in param_list:
            param_name = param.name.value
            type_expr = cells.get_argtype_expr(param_name, formula=formula)
            if type_expr:
                updated_params.append(
                    param.with_changes(
                        annotation=cst.Annotation(
                            annotation=cst.parse_expression(
                                type_expr,
                                config=self._module_node.config_for_parsing,
                            )
                        )
                    )
                )
            else:
                updated_params.append(param)

        return funcdef.params.with_changes(params=tuple(updated_params))

    @m.call_if_inside(m.ClassDef())
    @m.call_if_inside(m.FunctionDef(name=cst.Name(MX_COPY_REFS)))
    @m.call_if_inside(m.SimpleStatementLine())
    @m.call_if_inside(m.Assign())
    @m.call_if_inside(m.Attribute())
    @m.leave(m.Name(value="base"))
    def rename_base(self, original_node, updated_node):
        """Rename ``base`` to ``base_`` in attribute assignments inside
        ``_mx_copy_refs`` method bodies."""
        return updated_node.with_changes(value="base_")

    @m.call_if_inside(m.ClassDef())
    @m.leave(m.FunctionDef())
    def update_method(self, original_node, updated_node):
        """Rewrite space-class methods: ``_f_*`` formulas to typed
        ``@_mx_cy.cfunc``, ``_mx_copy_refs`` to ``@_mx_cy.ccall`` with
        a cast of ``base``, ``__call__`` parameter hints, and cells to
        typed ``@_mx_cy.ccall`` with array- or dict-cache bodies.  The
        ``__call__`` of a capped class also gets its local variables
        declared (see :meth:`_declare_call_locals`).

        Cells Cython cannot compile at the C level fall back to plain
        Python: ``_f_`` formulas containing ``yield`` and public
        methods containing closures are returned unchanged, and cells
        called with keyword arguments get type annotations but no
        ``@_mx_cy.ccall`` decorator.  Uncached cells (no ``_f_``
        method) get the decorator and annotations but keep their
        original body, since it is the formula itself.

        The cells of a locked class (see
        :attr:`~modelx_cython.builder.CombinedCellsInfo.is_locked`)
        keep the double-checked locking of the export: the ``_has_``
        flags are C fields here, so their bodies are regenerated with
        the atomic accessors of ``_mx_sys.pxd`` on the flag, and the
        model lock on the miss path (see :meth:`_locked_body`).
        Dict-cached cells keep the exported body, whose dict operations
        need no ordering, without the lazy dict initialization.

        In a class of handles only ``__init__`` changes.  Its
        parameter for the object of the space gets the space class for
        its type.  That of a space below a capped space is made from
        the handle above, whose parameter gets the class of the handles
        of the space above: the generation that ``__init__`` copies
        from it is a C field."""

        if self._is_handle_scope(original_node):
            if original_node.name.value == "__init__":
                cls_name = cst.ensure_type(
                    self.get_parent(original_node, level=2),
                    cst.ClassDef,
                ).name.value
                cls_info = self._handles[cls_name]
                # the types of the parameters after _self: the object of
                # the space, and before it the handle above for a space
                # below a capped space
                fields = {
                    name: py_type
                    for name, _, py_type, _ in cls_info.handle_fields}
                types = [fields[cls_info.handle_object]]
                if not cls_info.is_capped:
                    types.insert(0, fields[MX_UP])
                params = list(updated_node.params.params)
                for i, type_ in enumerate(types, start=1):
                    params[i] = params[i].with_changes(
                        annotation=cst.Annotation(
                            annotation=cst.parse_expression(
                                type_,
                                config=self._module_node.config_for_parsing)))
                return updated_node.with_changes(
                    params=updated_node.params.with_changes(
                        params=tuple(params)))
            return updated_node

        if self.is_space_scope(original_node):
            cls_name = cst.ensure_type(
                self.get_parent(original_node, level=2),
                cst.ClassDef,
            ).name.value

            meth_name = original_node.name.value
            cls_info = self.module.classes[cls_name]

            if meth_name[: len(FORMULA_PREF)] == FORMULA_PREF:
                # _f_ methods
                cells = cls_info.cells.get(meth_name[len(FORMULA_PREF):])

                if cells.formula_is_generator:
                    # yield is not supported inside cdef functions;
                    # leave as a plain Python method
                    return updated_node

                updated_node = self._rewrite_powers(
                    updated_node, cls_info, cells)

                decorators = [
                    cst.Decorator(
                        decorator=cst.Attribute(
                            value=cst.Name(CY_MOD), attr=cst.Name("cfunc")
                        )
                    )
                ]
                returns = cst.Annotation(
                    annotation=cst.parse_expression(
                        cells.get_rettype_expr(),
                        config=self._module_node.config_for_parsing,
                    )
                )
                if cells.has_args():
                    parameters = self._add_param_type_hints(
                        updated_node, cls_name=cls_name
                    )
                    return updated_node.with_changes(
                        decorators=decorators, params=parameters, returns=returns
                    )
                else:
                    return updated_node.with_changes(decorators=decorators, returns=returns)


            elif meth_name == MX_COPY_REFS:
                decorators = [
                    cst.Decorator(
                        decorator=cst.Attribute(
                            value=cst.Name(CY_MOD), attr=cst.Name("ccall")
                        )
                    )
                ]

                decl_stmt = cst.parse_statement(
                    f"base_: {cls_name} = {CY_MOD}.cast({cls_name}, base)",
                    config=self._module_node.config_for_parsing,
                )
                decl_stmt = decl_stmt.with_changes(leading_lines=(cst.EmptyLine(),))
                stmts = list(cst.ensure_type(updated_node.body, cst.IndentedBlock).body)
                stmts.insert(0, decl_stmt)
                indented_block = updated_node.body.with_changes(body=stmts)

                return updated_node.with_changes(
                    decorators=decorators, body=indented_block
                )

            elif meth_name == MX_CLEAR:
                # of a capped class, and of a class below a capped space
                return self._clear_method(updated_node, cls_info)

            elif (meth_name == MX_CLEAR_ITEMS and cls_info.is_capped
                    and cls_info.handle_name):
                # the handles that the calling thread holds, whose objects
                # the method looks at and whose generation it raises
                return self._declare_locals(updated_node, {
                    MX_ITEMS: f"{MX_SYS_MOD}.{MX_THREAD_ITEMS_CLS}",
                    MX_HANDLE: cls_info.handle_name})

            elif meth_name[: len(GLOBAL_PREF)] == GLOBAL_PREF:
                # other _mx_ methods
                return updated_node

            elif meth_name == "__call__":
                # Special methods
                cells = cls_info.cells[meth_name]

                if cells and cells.has_typeinfo() and cells.has_args():
                    parameters = self._add_param_type_hints(
                        updated_node, cls_name=cls_name
                    )
                    updated_node = updated_node.with_changes(params=parameters)

                if cls_info.is_capped:
                    updated_node = self._declare_call_locals(
                        updated_node, cls_info, cells)
                    updated_node = self._assign_params_in_place(
                        updated_node, cls_info)

                return updated_node

            elif meth_name[:2] == "__":
                # Special methods
                pass

            else:
                # cells
                cells: CombinedCellsInfo = cls_info.cells[meth_name]

                if cells.body_has_closure:
                    # closures cannot be compiled inside cpdef functions;
                    # leave as a plain Python method
                    return updated_node

                if not cells.has_formula_def:
                    # uncached cells: the body is the formula itself
                    updated_node = self._rewrite_powers(
                        updated_node, cls_info, cells)

                if cells.called_with_kwargs:
                    # C-level calls are positional-only, so a cells called
                    # with keyword arguments keeps a plain Python public
                    # method (its _f_ formula stays compiled)
                    decorators = []
                else:
                    decorators = [
                        cst.Decorator(
                            decorator=cst.Attribute(
                                value=cst.Name(CY_MOD), attr=cst.Name("ccall")
                            )
                        )
                    ]
                # Return type
                returns = cst.Annotation(
                    annotation=cst.parse_expression(
                        cells.get_rettype_expr(),
                        config=self._module_node.config_for_parsing,
                    )
                )
                if cells.has_args():
                    # Add parameter type hints
                    parameters = self._add_param_type_hints(
                        updated_node, cls_name=cls_name
                    )
                    if not cells.has_formula_def:
                        # uncached cells: the body is the formula itself;
                        # leave it untouched
                        return updated_node.with_changes(
                            decorators=decorators,
                            params=parameters,
                            returns=returns,
                        )
                    if cells.has_typeinfo() and cells.is_arrayable():

                        # Construct indented_block to replace the original one
                        c_idx_expr = ''.join([f"[{p}]" for p in cells.params])
                        param_expr = f"{', '.join([p for p in cells.params])}"

                        has_expr = f"{MX_SELF}.{HAS_PREF}{meth_name}{c_idx_expr}"
                        v_expr = f"{MX_SELF}.{VAR_PREF}{meth_name}{c_idx_expr}"
                        f_expr = f"{MX_SELF}.{FORMULA_PREF}{meth_name}({param_expr})"

                        args = tuple(cells.params)
                        size = cls_info.cells_arg_sizes[args]

                        idx_range = " and ".join(
                            [f"(0 <= {p} < {i})" for p, i in zip(args, size)])

                        if cells.is_locked:
                            cache_body = self._locked_body(
                                has_expr, v_expr, f_expr, indent=4)
                        else:
                            cache_body = textwrap.dedent(f"""\
                                if {has_expr}:
                                    return {v_expr}
                                else:
                                    {MX_VAL} = {f_expr}
                                    {v_expr} = {MX_VAL}
                                    {has_expr} = True
                                    return {MX_VAL}
                                """)
                        if_stmt = (
                            f"if {idx_range}:\n"
                            + textwrap.indent(cache_body, " " * 4)
                            + "else:\n"
                            + '    raise IndexError("array index out of range")\n')
                        if_node = cst.parse_statement(
                            if_stmt, config=self._module_node.config_for_parsing
                        )
                        indented_block = cst.ensure_type(
                            updated_node.body, cst.IndentedBlock
                        ).with_changes(body=(if_node,))

                        return updated_node.with_changes(
                            decorators=decorators,
                            params=parameters,
                            returns=returns,
                            body=indented_block,
                        )
                    else:
                        if cells.is_locked:
                            # the exported body is already double-checked
                            # and the dict is created in __init__
                            body = updated_node.body
                        else:
                            body = self._add_dict_assign(meth_name, updated_node)
                        return updated_node.with_changes(
                            decorators=decorators,
                            params=parameters,
                            returns=returns,
                            body=body
                        )
                else:   # No type info, no arg
                    if cells.is_locked:
                        stmts = cst.parse_module(
                            self._locked_body(
                                f"{MX_SELF}.{HAS_PREF}{meth_name}",
                                f"{MX_SELF}.{VAR_PREF}{meth_name}",
                                f"{MX_SELF}.{FORMULA_PREF}{meth_name}()"),
                            config=self._module_node.config_for_parsing
                        ).body
                        return updated_node.with_changes(
                            decorators=decorators,
                            returns=returns,
                            body=cst.ensure_type(
                                updated_node.body, cst.IndentedBlock
                            ).with_changes(body=tuple(stmts))
                        )
                    return updated_node.with_changes(
                        decorators=decorators,
                        returns=returns
                    )


        return updated_node

    def _declare_call_locals(self, updated_node, cls_info, cells):
        """Declare the local variables of a capped ``__call__`` with C
        types.

        modelx's cap code gives the class of a parameterized space a
        ``__call__`` with two paths.  Without a cap it looks the
        ItemSpace up in the dict of the space.  Under a cap it looks it
        up in the dict of the calling thread, and a key that the thread
        does not hold is given the object of the oldest one.  The body
        is compiled as modelx exported it.  Declarations at its top give
        these of its local variables their types:

        * the cap: a C integer;
        * the ``ThreadItems`` of the calling thread, which
          ``_mx_sys.pxd`` declares an extension class: its dict is then
          read as a C field;
        * the object of the ItemSpace: the class itself, so that the
          fields and the dict of the object are read as C fields.  For
          this variable Cython has no type to infer, because what
          gives it its value is a dict or a method without a return
          type;
        * for a space with one parameter, the direction of the ordering
          check: a C ``int``.  Where the parameter is a C integer, the
          key and the key of the ItemSpace that the thread created last
          are C integers too, and the check compares them in C;
        * the handle: the class of the handles of the space.

        A space with several parameters has its key in a tuple and its
        ordering check in a function of ``_mx_sys``, so it gets the
        first three and the handle only.

        Parameters
        ----------
        updated_node : cst.FunctionDef
            ``__call__`` of a capped class, with its parameter hints.
        cls_info : ClassInfo
            The class.
        cells : CombinedCellsInfo
            The entry of ``__call__``, which has the types of the
            parameters of the space where the sample gave them.
        """
        c_int = f"{CY_MOD}.{CY_INT_T_P}"
        types = {
            MX_CAP: c_int,
            MX_ITEMS: f"{MX_SYS_MOD}.{MX_THREAD_ITEMS_CLS}",
            MX_ROOT: cls_info.name,
        }
        params = [
            param.name.value for param in
            updated_node.params.params + updated_node.params.posonly_params
        ][1:]   # without _self
        if len(params) == 1:
            types[MX_WAY] = f"{CY_MOD}.int"
            if cells.get_argtype_expr(params[0]) == c_int:
                types[MX_KEY] = types[MX_LAST] = c_int
        if cls_info.handle_name:
            types[MX_HANDLE] = cls_info.handle_name
        return self._declare_locals(updated_node, types)

    def _assign_params_in_place(self, updated_node, cls_info):
        """Assign the arguments of a reused ItemSpace in place, in a
        capped ``__call__``.

        Where the capped ``__call__`` gives the object of an ItemSpace
        to another key, it assigns the new arguments to the object and
        to each space below it, each by a call of the static method
        ``_mx_assign_params``::

            _self._mx_assign_params(_mx_root, i)
            _self._mx_assign_params(_mx_root.A, i)

        The method assigns the attributes of an object that it takes
        without a type, so each call is a Python call that sets Python
        attributes.  Here such a call is replaced by the statements of
        the method, on the object that the call names::

            _mx_root.i = i
            _mx_root.A.i = i

        ``_mx_root`` has the capped class for its type, and the field of
        a child space has the class of that space, so each statement
        sets a C field.

        A call stays as modelx exported it unless all of this holds:

        * the method has nothing but statements ``<object>.<attribute>
          = <parameter>``
          (:attr:`~modelx_cython.builder.ClassInfo.param_assigns`);
        * the call passes ``_mx_root``, or a child space reached from it
          by names, and then a plain name for each parameter;
        * the class of that object is known, and declares each of the
          attributes.  The parameters of a space that the sample never
          asked for have no field, and the exported call then raises
          ``AttributeError`` when it runs, where an assignment would
          stop the build.
        """
        if cls_info.param_assigns is None:
            return updated_node
        params, assigns = cls_info.param_assigns
        if not assigns:
            return updated_node
        config = self._module_node.config_for_parsing
        module = self._module_node
        a_call = m.SimpleStatementLine(body=(m.Expr(value=m.Call(
            func=m.Attribute(
                value=m.Name(MX_SELF), attr=m.Name(MX_ASSIGN_PARAMS)))),))

        def class_of(expr):
            """The class of ``_mx_root`` or of ``_mx_root.<names>``."""
            names = []
            while isinstance(expr, cst.Attribute):
                names.append(expr.attr.value)
                expr = expr.value
            if not (isinstance(expr, cst.Name) and expr.value == MX_ROOT):
                return None
            info = cls_info
            for name in reversed(names):
                info = info.children.get(name)
                if info is None:
                    return None
            return info

        class InPlace(cst.CSTTransformer):

            def leave_SimpleStatementLine(self, original_node, updated_node):
                if not m.matches(updated_node, a_call):
                    return updated_node
                args = updated_node.body[0].value.args
                if (len(args) != len(params) + 1
                        or any(arg.keyword is not None or arg.star
                               for arg in args)
                        or not all(isinstance(arg.value, cst.Name)
                                   for arg in args[1:])):
                    return updated_node
                info = class_of(args[0].value)
                if info is None or any(
                        attr not in info.refs for attr, _ in assigns):
                    return updated_node
                obj = module.code_for_node(args[0].value)
                values = dict(zip(params, (arg.value.value for arg in args[1:])))
                stmts = [
                    cst.parse_statement(
                        f"{obj}.{attr} = {values[param]}", config=config)
                    for attr, param in assigns]
                stmts[0] = stmts[0].with_changes(
                    leading_lines=updated_node.leading_lines)
                return cst.FlattenSentinel(stmts)

        return updated_node.visit(InPlace())

    def _declare_locals(self, updated_node, types):
        """Put a declaration ``<name>: <type>`` for each entry of
        ``types`` at the top of the body of a method."""
        decls = tuple(
            cst.parse_statement(
                f"{name}: {type_}",
                config=self._module_node.config_for_parsing)
            for name, type_ in types.items())
        block = cst.ensure_type(updated_node.body, cst.IndentedBlock)
        return updated_node.with_changes(
            body=block.with_changes(body=decls + tuple(block.body)))

    def _is_handle_scope(self, node, level=0):
        """Whether the scope of ``node`` is the body of a class of
        handles of this module: that of a capped space, or of a space
        below one."""
        scope = self._get_scope(node, level)
        return bool(
            isinstance(scope, ClassScope)
            and scope.name in self._handles
            and isinstance(scope.parent, GlobalScope)
        )

    def _handle_class(self, updated_node, cls_info):
        """Make a class of handles an extension class.

        Under a cap ``space[args]`` returns a handle, an object of the
        class ``_h_<Space>`` that modelx generates beside
        ``_c_<Space>``.  The handle has the object of the ItemSpace and
        the generation that the object had when the handle was made, a
        method for each cells that calls the cells of the object, a
        property for each child space, and ``__getattr__`` for every
        other name.

        The class of each space below a capped space has a class of
        handles too, at any depth.  The property of a handle for a child
        space gives an object of it, made from the handle itself.  Such
        a handle has the handle it was made from, the object of its own
        space, and the object of the ItemSpace with the generation that
        the handle above had.

        Here the class gets ``@_mx_cy.cclass`` and declarations of its
        attributes (:attr:`~modelx_cython.builder.ClassInfo.handle_fields`)
        in place of ``__slots__``, which :meth:`remove_slots_decl`
        takes out.  The attribute for the object of the space has the
        space class for its type.  Cython infers that type for the
        variable that each method reads the attribute into, so the
        methods stay as modelx exported them and call the cells of the
        object in C.  In a handle of a space below, the object of the
        ItemSpace has the capped class for its type, so that its
        generation and its mark are read and set as C fields.

        The class also gets a read-only property for each of the names
        that a handle reads from the object of its space and that the
        translation knows
        (:attr:`~modelx_cython.builder.ClassInfo.forwarded_names`).
        Each does what ``__getattr__`` does for its name.  An extension
        class finds a property at once, and reaches ``__getattr__``
        only through an ``AttributeError`` that it has to make first,
        which takes several times as long.  ``__getattr__`` stays for
        any other name.  A name that the exported class defines itself
        gets no such property: it would come later in the class and
        take the place of what modelx wrote, such as ``_parent`` of a
        handle of a space below, which is the handle above.
        """
        config = self._module_node.config_for_parsing
        decls = [
            cst.parse_statement(f"{field}: {py_type}", config=config)
            for field, _, py_type, _ in cls_info.handle_fields]
        decls[0] = decls[0].with_changes(leading_lines=(cst.EmptyLine(indent=False),))

        block = cst.ensure_type(updated_node.body, cst.IndentedBlock)
        exported = {
            stmt.name.value for stmt in block.body
            if isinstance(stmt, cst.FunctionDef)}
        obj = cls_info.handle_object
        props = [
            cst.parse_statement(
                textwrap.dedent(f"""\
                    @property
                    def {name}({MX_SELF}):
                        if {MX_SELF}.{MX_ROOT}.{MX_GEN} != {MX_SELF}.{MX_GEN}:
                            raise {MX_SELF}.{MX_STALE}()
                        return {MX_SELF}.{obj}.{name}
                    """), config=config
            ).with_changes(leading_lines=(cst.EmptyLine(indent=False),))
            for name in cls_info.forwarded_names if name not in exported]
        if props:
            props[0] = props[0].with_changes(leading_lines=(
                cst.EmptyLine(indent=False),
                cst.EmptyLine(comment=cst.Comment(
                    "# The names that a handle reads from the object, each as "
                    "a property")),
                cst.EmptyLine(comment=cst.Comment(
                    "# that does what __getattr__ does for it")),
                cst.EmptyLine(indent=False),
            ))

        decorator = cst.Decorator(
            decorator=cst.Attribute(value=cst.Name(CY_MOD), attr=cst.Name("cclass"))
        )
        return updated_node.with_changes(
            decorators=(decorator,),
            body=block.with_changes(
                body=tuple(decls) + tuple(block.body) + tuple(props)))

    def _clear_method(self, updated_node, cls_info):
        """Write ``_mx_clear`` of a class for the compiled caches.

        modelx's cap code gives the class of a parameterized space the
        method ``_mx_clear``, which empties the values of the cells of
        one object so that the object can be given to another ItemSpace.
        The class of each space below such a space has the method too:
        the objects of the child spaces of an ItemSpace go to the next
        key with it, and the capped ``__call__`` clears each of them.
        The exported body does that with the statements that ``__init__``
        assigns the caches with, such as ``_self._v_x = {}``.  They do not
        fit the caches of the compiled class, which are C fields, and
        :meth:`remove_cache_assigns` takes them out of ``__init__`` for
        the same reason.  Here they are replaced, one cells after the
        other, by what empties the compiled cache
        (:meth:`_clear_stmts`).  Every other statement of the body stays
        where it is, such as the one that raises the generation of a
        capped class.  A class without a cache keeps ``pass``.

        The method becomes a C method (``@_mx_cy.ccall``), which the
        ``.pxd`` file declares (see :meth:`PXDGenerator.clear_def`).
        The capped ``__call__`` calls it through a variable that has
        the class for its type, and through the fields of that object
        for the spaces below, so each of those calls is a C call.
        """
        block = cst.ensure_type(updated_node.body, cst.IndentedBlock)
        kept = [stmt for stmt in block.body
                if self._cache_assign_target(stmt) is None]
        clears = [
            cst.parse_statement(
                stmt, config=self._module_node.config_for_parsing)
            for stmt in self._clear_stmts(cls_info)]
        decorator = cst.Decorator(
            decorator=cst.Attribute(value=cst.Name(CY_MOD), attr=cst.Name("ccall"))
        )
        return updated_node.with_changes(
            decorators=(decorator,),
            body=block.with_changes(body=tuple(kept) + tuple(clears)))

    @staticmethod
    def _cache_assign_target(stmt):
        """The attribute that ``stmt`` assigns, if it is the statement
        ``_self._v_<name> = ...`` or ``_self._has_<name> = ...``, else
        ``None``."""
        if not m.matches(stmt, m.SimpleStatementLine(body=(m.Assign(
                targets=(m.AssignTarget(
                    target=m.Attribute(value=m.Name(MX_SELF))),)),))):
            return None
        attr = stmt.body[0].targets[0].target.attr.value
        if (attr[: len(VAR_PREF)] == VAR_PREF
                or attr[: len(HAS_PREF)] == HAS_PREF):
            return attr
        return None

    @staticmethod
    def _clear_stmts(cls_info):
        """The statements that empty the caches of a compiled class.

        One cells after the other, in the order of their declarations
        (see :meth:`PXDGenerator.private_var_defs`):

        * a cells cached in a C array: its flags are set to zero in one
          go.  The values need nothing: they are read only where the flag
          is set;
        * a cells cached in a dict: the dict is dropped.  The cells makes
          a new one at its next call (see :meth:`_add_dict_assign`).  A
          cells of a locked class does not, so it is given an empty dict,
          as its ``__init__`` gives it one (see
          :meth:`remove_cache_assigns`).  A locked class is not capped,
          but one below a capped space is cleared with its ItemSpace;
        * a cells without parameters: its flag is taken off, and its
          value is dropped unless it is a C number, so that an object it
          holds is released;
        * an uncached cells has nothing to empty.

        Returns
        -------
        list of str
            The statements as source.
        """
        stmts = []
        for cells in cls_info.cells.values():
            if cells.is_special() or not cells.has_formula_def:
                continue
            v_expr = f"{MX_SELF}.{VAR_PREF}{cells.name}"
            has_expr = f"{MX_SELF}.{HAS_PREF}{cells.name}"
            if cells.uses_dict_cache:
                stmts.append(
                    f"{v_expr} = {{}}" if cls_info.is_locked
                    else f"{v_expr} = None")
            elif cells.has_args():
                stmts.append(
                    f"{MX_SYS_MOD}._mx_clear_flags("
                    f"{has_expr}, {CY_MOD}.sizeof({has_expr}))")
            else:
                stmts.append(f"{has_expr} = False")
                if cells.get_rettype_expr(c_style=True) not in (
                        CY_BOOL_T, CY_INT_T, CY_FLOAT_T):
                    stmts.append(f"{v_expr} = None")
        return stmts

    @staticmethod
    def _locked_body(has_expr: str, v_expr: str, f_expr: str, indent=0) -> str:
        """The body of a cached cells of a locked class.

        The same double-checked locking as the export: the flag is read
        without the lock, and on a miss the model lock is taken, the flag
        checked again and the formula run. The flag is a C field, so it
        is read through ``_mx_load_flag`` (an atomic load on a
        free-threaded build) and written through ``_mx_store_flag`` (an
        atomic store) after the value, which is what lets a reader that
        sees the flag see the value as well. The re-check under the lock
        needs no ordering of its own.

        Returns the statements as source, indented by ``indent`` spaces.
        """
        load = f"{MX_SYS_MOD}._mx_load_flag({CY_MOD}.address({has_expr}))"
        store = f"{MX_SYS_MOD}._mx_store_flag({CY_MOD}.address({has_expr}), True)"
        body = textwrap.dedent(f"""\
            if {load}:
                return {v_expr}
            with {MX_SELF}.{MX_LOCK}:
                if {has_expr}:
                    return {v_expr}
                {MX_VAL} = {f_expr}
                {v_expr} = {MX_VAL}
                {store}
                return {MX_VAL}
            """)
        return textwrap.indent(body, " " * indent)

    def _add_dict_assign(self, meth_name: str, updated_node) -> cst.IndentedBlock:
        """Add dict assignment in method

        Example:
            if _self._v_meth is None:
                _self._v_meth = {}
        """
        init_stmt = cst.parse_statement(
            f"if {MX_SELF}.{VAR_PREF}{meth_name} is None:\n    {MX_SELF}.{VAR_PREF}{meth_name} = {{}}",
            config=self._module_node.config_for_parsing
        )

        return cst.ensure_type(
            updated_node.body, cst.IndentedBlock
        ).with_changes(body=(init_stmt,) + updated_node.body.body)

