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

"""Lexical analysis of exported modelx modules using libcst.

This module parses the source code of the modules that make up an
exported modelx model and records their lexical (static) structure:
which classes are space classes (names prefixed ``_c_``), which methods
of those classes are cells, which names are refs assigned in
``_mx_assign_refs``, and which child spaces each space creates in its
``__init__``.

:class:`ModuleVisitor` performs the traversal and stores the results as
:class:`LexicalCellsInfo` and :class:`LexicalRefInfo` objects, which the
builder later combines with runtime trace information to produce the
typing information used by the Cython transformer.
"""

from abc import ABC, abstractmethod
from typing import Union, Sequence, Mapping

try:
    from types import NoneType
except ImportError:  # Python -3.9
    NoneType = type(None)

from functools import cached_property
import libcst as cst
import libcst.matchers as m
from libcst.metadata import ParentNodeProvider, ScopeProvider, GlobalScope, ClassScope

from modelx_cython.consts import (
    FORMULA_PREF,
    GLOBAL_PREF,
    SPACE_PREF, HANDLE_PREF,
    MX_SELF,
    MX_ASSIGN_REFS,
    MX_LOCK,
    MX_CAP,
    MX_CLEAR,
    MX_ASSIGN_PARAMS,
    is_user_defined,
)


class LexicalBaseMemberInfo:
    """Base class for lexical information on a space class member.

    Identifies a member (a cells method or a ref) of a space class by
    the module, class, and member name found in the source code.

    Attributes
    ----------
    module : str
        Name of the module the member is defined in.
    cls : str
        Name of the space class the member belongs to.
    name : str
        Name of the member itself.
    """

    module: str
    cls: str
    name: str

    def __init__(self, module, cls, name):
        """Store the module, class, and member names."""
        self.module: str = module
        self.cls: str = cls
        self.name: str = name

    @cached_property
    @abstractmethod
    def fqname(self):
        """Fully-qualified name of the member.

        Abstract cached property; subclasses build the dotted name from
        ``module``, ``cls``, and ``name``.
        """
        pass


class LexicalCellsInfo(LexicalBaseMemberInfo):
    """Lexical information on a cells method of a space class.

    Attributes
    ----------
    params : Sequence[str]
        Parameter names as collected from the formula signature
        (positional parameters, excluding ``_self``).
    params_with_defaults : Sequence[str]
        Names of the parameters in ``params`` that have default
        values in the formula signature.
    param_defaults : Mapping[str, cst.BaseExpression]
        The default value expression of each parameter in
        ``params_with_defaults``, as parsed.
    """

    params: Sequence[str]
    params_with_defaults: Sequence[str]
    param_defaults: Mapping[str, cst.BaseExpression]

    def __init__(self, module, cls, name, params, params_with_defaults=(),
                 param_defaults=None) -> None:
        """Store identifying names and the parameter name lists."""
        super().__init__(module, cls, name)
        self.params: Sequence[str] = params
        self.params_with_defaults: Sequence[str] = params_with_defaults
        self.param_defaults: Mapping[str, cst.BaseExpression] = (
            param_defaults or {})

    def is_special(self):
        """Return whether the cells name is a special (dunder) name.

        Returns
        -------
        bool
            ``True`` if ``name`` both starts and ends with ``"__"``
            (e.g. ``__call__``), ``False`` otherwise.
        """
        return self.name[:2] == self.name[-2:] == "__"

    @cached_property
    def fqname(self):
        """Fully-qualified name of the cells' formula method.

        Returns ``"<module>.<cls>._f_<name>"``, where the ``_f_``
        (:data:`FORMULA_PREF`) prefix is omitted for special (dunder)
        names such as ``__call__``.
        """
        pref = "" if self.is_special() else FORMULA_PREF
        result = self.module + "." + self.cls + "." + pref + self.name
        return result

    @cached_property
    def method_fqname(self):
        """Fully-qualified name of the cells' public method.

        Returns ``"<module>.<cls>.<name>"``.  For an uncached cells,
        which has no ``_f_`` method, this is the method that holds the
        formula and that the tracer records.
        """
        return self.module + "." + self.cls + "." + self.name


class LexicalRefInfo(LexicalBaseMemberInfo):
    """Lexical information on a ref assigned in ``_mx_assign_refs``."""

    @cached_property
    def fqname(self):
        """Fully-qualified name: ``"<module>.<cls>.<name>"``."""
        return self.module + "." + self.cls + "." + self.name


class ParentScopeAddin:
    """Mixin adding parent-node and scope queries to a libcst visitor.

    Relies on the host visitor's ``get_metadata`` with
    :class:`ParentNodeProvider` and :class:`ScopeProvider` resolved.
    """

    def get_parent(self, node, level=0):
        """Return the ancestor of ``node`` that is ``level`` parents up.

        ``level=0`` returns ``node`` itself; each increment walks one
        step up via :class:`ParentNodeProvider`.
        """
        while level:
            node = self.get_metadata(ParentNodeProvider, node)
            level -= 1
        return node

    def _get_scope(self, node, level=0):
        """Return the scope of the ancestor ``level`` parents above
        ``node``."""
        return self.get_metadata(ScopeProvider, self.get_parent(node, level=level))

    def is_space_scope(self, node, level=0):
        """Return whether the node's scope is a space class body.

        Checks the scope of the ancestor ``level`` parents above
        ``node``.

        Returns
        -------
        bool
            ``True`` if that scope is a :class:`ClassScope` whose name
            starts with ``_c_`` (:data:`SPACE_PREF`) and whose parent
            scope is the module's :class:`GlobalScope`, i.e. the body
            of a top-level space class.
        """
        scope = self._get_scope(node, level)
        return bool(
            isinstance(scope, ClassScope)
            and scope.name[: len(SPACE_PREF)] == SPACE_PREF
            and isinstance(scope.parent, GlobalScope)
        )


class ModuleVisitor(m.MatcherDecoratableVisitor, ParentScopeAddin):
    """Collect the lexical structure of one exported modelx module.

    Parses ``source`` with libcst and visits it immediately on
    construction, so all attributes below are fully populated when
    ``__init__`` returns.  Cells, refs, and child spaces are collected
    only from top-level space classes (names prefixed ``_c_``), while
    the ``classes`` list records every ``_c_``-prefixed class found
    anywhere in the module.

    Attributes
    ----------
    module : str
        Name of the module being parsed.
    source : str
        Source code of the module.
    cells_info : dict
        Maps each space class name to a dict mapping cells names to
        :class:`LexicalCellsInfo` objects.
    ref_info : dict
        Maps each space class name to a dict mapping ref names to
        :class:`LexicalRefInfo` objects.
    classes : list of str
        Names of all classes prefixed ``_c_`` found in the module.
    spaces : dict
        Maps each space class name to the list of child space names
        assigned to ``_self`` in its ``__init__``.
    cimports : list
        Always left empty by this visitor.
    formula_defs : dict
        Maps each space class name to the set of cells names for
        which a ``_f_<name>`` formula method exists in the source.
        Cells that modelx exports as uncached have no ``_f_`` method.
    closure_funcs : dict
        Maps each space class name to the set of cells method names
        whose bodies contain a construct Cython compiles as a closure
        (nested function, lambda, generator expression or yield).
    generator_funcs : dict
        Maps each space class name to the set of ``_f_`` method names
        containing a ``yield``.
    param_rebinds : dict
        Maps each space class name to a dict mapping the name of each
        cells method (``_f_<name>`` or the public ``<name>``) whose body
        binds one of its parameters again to a dict mapping that
        parameter to what the body binds to it, as collected by
        :func:`collect_param_rebinds`.
    locked_classes : set of str
        Names of the classes whose ``__init__`` assigns ``_self._mx_lock``:
        the spaces that modelx exported with ``locked_spaces``, whose
        cells run their formulas under the model lock.  The generated
        model class assigns the lock too, so it is listed when its module
        is parsed.
    capped_classes : set of str
        Names of the classes whose ``__init__`` assigns ``_self._mx_cap``:
        the parameterized spaces that modelx exported with the cap code
        (``use_item_cap``), whose ItemSpaces a run can cap.  A locked
        space is never one of them.
    handle_classes : set of str
        Names of the top-level classes prefixed ``_h_``: the classes of
        the handles, one beside each capped space class and each class
        of a space below a capped space.
    clear_classes : set of str
        Names of the space classes that define ``_mx_clear``: the capped
        classes, and the classes of the spaces below a capped space.
    param_assigns : dict
        Maps the name of a space class to what its static method
        ``_mx_assign_params`` does, as ``(params, assigns)``: the
        parameters after the object, and a list of ``(attribute,
        parameter)`` for each statement ``<object>.<attribute> =
        <parameter>`` of its body.  A class whose method has any other
        statement has no entry.
    kwarg_called_names : set of str
        Names of functions/methods called with keyword arguments
        anywhere in the module, collected after the visit by
        :meth:`_collect_kwarg_called_names`.
    wrapper : cst.metadata.MetadataWrapper
        Metadata wrapper around the parsed module.
    """

    METADATA_DEPENDENCIES = (ScopeProvider, ParentNodeProvider)

    def __init__(self, module, source):
        """Parse ``source`` and visit it to collect member info."""
        super().__init__()
        self.module = module
        self.source = source
        self.cells_info = {}
        self.ref_info = {}  # {class_name: {name: CombinedRefInfo}}
        self.classes = []
        self.spaces = {}  # Parent class name to list of child space names
        self.cimports = []
        self.formula_defs = {}  # {class_name: set of cells names with _f_ defs}
        self.closure_funcs = {}  # {class_name: set of method names containing closures}
        self.generator_funcs = {}  # {class_name: set of method names containing yield}
        self.param_rebinds = {}  # {class_name: {method name: {param: [binding]}}}
        self.locked_classes = set()  # classes whose __init__ assigns _self._mx_lock
        self.capped_classes = set()  # classes whose __init__ assigns _self._mx_cap
        self.handle_classes = set()  # top-level classes named _h_<Space>
        self.clear_classes = set()  # space classes that define _mx_clear
        self.param_assigns = {}  # {class_name: (params, [(attr, param)])}
        self.wrapper = cst.metadata.MetadataWrapper(cst.parse_module(source))
        self.wrapper.visit(self)
        self.kwarg_called_names = self._collect_kwarg_called_names()

    def _collect_kwarg_called_names(self):
        """Names of functions/methods called with keyword arguments anywhere
        in the module. Cython compiles C-level calls as positional-only, so
        cells called with keyword arguments must stay plain Python methods."""
        names = set()
        for call in m.findall(self.wrapper.module, m.Call()):
            if any(a.keyword is not None or a.star == "**" for a in call.args):
                func = call.func
                if isinstance(func, cst.Attribute):
                    names.add(func.attr.value)
                elif isinstance(func, cst.Name):
                    names.add(func.value)
        return names

    _closure_matcher = (
        m.FunctionDef() | m.Lambda() | m.GeneratorExp() | m.Yield())

    def _has_closure(self, funcdef: cst.FunctionDef) -> bool:
        """True if the function body contains a construct that Cython
        compiles as a closure (nested function, lambda, generator
        expression or yield), which is not supported inside cpdef
        (ccall) functions. cdef (cfunc) functions support closures."""
        return bool(m.findall(funcdef.body, self._closure_matcher))

    def _is_generator(self, funcdef: cst.FunctionDef) -> bool:
        """True if the function body contains a yield, which is not
        supported inside either cdef or cpdef functions. A yield inside
        a nested def is a rare false positive; the resulting fallback to
        a plain Python method is safe."""
        return bool(m.findall(funcdef.body, m.Yield()))

    @m.leave(m.ClassDef())
    def collect_classes(self, original_node):
        """Record every class whose name starts with ``_c_`` in
        ``self.classes``, and every top-level class whose name starts
        with ``_h_`` in ``self.handle_classes``.  A space class that
        defines ``_mx_clear`` goes into ``self.clear_classes``, and what
        its ``_mx_assign_params`` assigns into ``self.param_assigns``."""
        name = original_node.name.value
        if name[:len(SPACE_PREF)] == SPACE_PREF:
            self.classes.append(name)
            for stmt in cst.ensure_type(
                    original_node.body, cst.IndentedBlock).body:
                if not isinstance(stmt, cst.FunctionDef):
                    continue
                if stmt.name.value == MX_CLEAR:
                    self.clear_classes.add(name)
                elif stmt.name.value == MX_ASSIGN_PARAMS:
                    assigns = self._param_assigns(stmt)
                    if assigns is not None:
                        self.param_assigns[name] = assigns
        elif name[:len(HANDLE_PREF)] == HANDLE_PREF and isinstance(
                self.get_metadata(ScopeProvider, original_node), GlobalScope):
            self.handle_classes.add(name)

    @staticmethod
    def _param_assigns(funcdef):
        """What ``_mx_assign_params`` assigns, or ``None``.

        modelx writes the method as ``(object, *parameters)`` with one
        statement ``<object>.<attribute> = <parameter>`` for each
        parameter of the space.  Returned as ``(params, assigns)``:
        the names of the parameters after the object, and ``(attribute,
        parameter)`` for each statement.  ``None`` if the method has
        any other statement, or another kind of parameter.
        """
        parameters = funcdef.params
        if (parameters.posonly_params or parameters.kwonly_params
                or isinstance(parameters.star_arg, cst.Param)
                or parameters.star_kwarg is not None
                or not parameters.params
                or any(param.default is not None
                       for param in parameters.params)):
            return None
        names = [param.name.value for param in parameters.params]
        obj, params = names[0], names[1:]
        assigns = []
        for stmt in cst.ensure_type(funcdef.body, cst.IndentedBlock).body:
            if not m.matches(stmt, m.SimpleStatementLine(body=(m.Assign(
                    targets=(m.AssignTarget(target=m.Attribute(
                        value=m.Name(obj), attr=m.Name())),),
                    value=m.Name()),))):
                return None
            assign = stmt.body[0]
            if assign.value.value not in params:
                return None
            assigns.append(
                (assign.targets[0].target.attr.value, assign.value.value))
        return params, assigns

    @m.call_if_inside(m.ClassDef())
    @m.call_if_inside(m.FunctionDef(name=cst.Name("__init__")))
    @m.leave(m.SimpleStatementLine())
    def collect_space_info(self, original_node):
        """Record child spaces from ``_self.<name>`` assignments in a
        space class's ``__init__``, for names without a leading
        underscore, into ``self.spaces``; and the class into
        ``self.locked_classes`` when it assigns ``_self._mx_lock``, or
        into ``self.capped_classes`` when it assigns ``_self._mx_cap``."""
        if self.is_space_scope(original_node, level=2):
            # SimpleStatement in IndentedBlock in FunctionDef in IndentedBlock in ClassDef
            node = original_node

            # Retrieve class node
            cls_node = original_node
            for _ in range(4):
                cls_node = self.get_metadata(ParentNodeProvider, cls_node)
            cls_name = cst.ensure_type(cls_node, cst.ClassDef).name.value

            try:
                target = cst.ensure_type(node.body[0], cst.Assign).targets[0].target
            except Exception:
                return

            if target.value.value == MX_SELF and target.attr.value == MX_LOCK:
                self.locked_classes.add(cls_name)
                return

            if target.value.value == MX_SELF and target.attr.value == MX_CAP:
                self.capped_classes.add(cls_name)
                return

            # Assuming all member assignments in __init__ to names without prefix "_" are child spaces
            # TODO: Rewrite to a robuster condition. Make modelx.export output child space list
            if (target.value.value == MX_SELF and is_user_defined(target.attr.value)):
                self.spaces.setdefault(cls_name, []).append(target.attr.value)

    @m.call_if_inside(m.ClassDef())
    @m.call_if_inside(m.FunctionDef(name=cst.Name(MX_ASSIGN_REFS)))
    @m.leave(m.SimpleStatementLine())
    def collect_refs_info(self, original_node):
        """Record a :class:`LexicalRefInfo` in ``self.ref_info`` for
        each attribute assignment in a space class's
        ``_mx_assign_refs`` method; non-assignments are ignored."""

        if self.is_space_scope(original_node, level=2):
            # SimpleStatement in IndentedBlock in FunctionDef in IndentedBlock in ClassDef

            # Retrieve class node
            cls_node = original_node
            for _ in range(4):
                cls_node = self.get_metadata(ParentNodeProvider, cls_node)
            cls_name = cst.ensure_type(cls_node, cst.ClassDef).name.value

            try:
                name = cst.ensure_type(
                    cst.ensure_type(original_node.body[0], cst.Assign).targets[0],
                    cst.AssignTarget,
                ).target.attr.value
            except Exception:  # igonore other than assignments, such as 'pass'
                return

            self.ref_info.setdefault(cls_name, {})[name] = LexicalRefInfo(
                self.module,
                cls_name,
                name
            )

    @m.call_if_inside(m.ClassDef())
    @m.visit(m.FunctionDef())
    def collect_methods(self, original_node):
        """Record a :class:`LexicalCellsInfo` in ``self.cells_info``
        for each cells method of a space class, skipping ``_f_`` and
        ``_mx_`` prefixed methods and any method whose name starts
        with ``__`` other than ``__call__``.  Also records, for each
        ``_f_`` method, the corresponding cells name in
        ``formula_defs`` (and the ``_f_``-prefixed method name in
        ``generator_funcs`` when it contains ``yield``), cells whose
        bodies contain closures in ``closure_funcs``, parameters
        with default values in the cells' ``params_with_defaults``
        and ``param_defaults``, and, for ``_f_`` and cells methods, the
        parameters their bodies bind again in ``param_rebinds``."""

        if self.is_space_scope(original_node):
            cls_name = cst.ensure_type(
                self.get_parent(original_node, level=2),
                cst.ClassDef,
            ).name.value

            if original_node.name.value[: len(FORMULA_PREF)] == FORMULA_PREF:
                # _f_ methods
                name = original_node.name.value
                self.formula_defs.setdefault(cls_name, set()).add(
                    name[len(FORMULA_PREF):])
                if self._is_generator(original_node):
                    self.generator_funcs.setdefault(cls_name, set()).add(name)
                self._collect_rebinds(cls_name, original_node)
            elif original_node.name.value[: len(GLOBAL_PREF)] == GLOBAL_PREF:
                # _mx_ methods
                pass
            elif (
                    original_node.name.value[:2] == "__"
                    and original_node.name.value != "__call__"
            ):
                # Special methods
                pass
            else:
                # cells
                name = original_node.name.value
                param_nodes = [
                    p
                    for p in original_node.params.params
                             + original_node.params.posonly_params
                    if p.name.value != MX_SELF
                ]
                params = [p.name.value for p in param_nodes]
                params_with_defaults = [
                    p.name.value for p in param_nodes if p.default is not None
                ]
                if self._has_closure(original_node):
                    self.closure_funcs.setdefault(cls_name, set()).add(name)
                self._collect_rebinds(cls_name, original_node)

                ci = LexicalCellsInfo(
                    module=self.module,
                    cls=cls_name,
                    name=name,
                    params=params,
                    params_with_defaults=params_with_defaults,
                    param_defaults={p.name.value: p.default
                                    for p in param_nodes
                                    if p.default is not None},
                )
                self.cells_info.setdefault(cls_name, {})[name]  = ci

        return False

    def _collect_rebinds(self, cls_name, funcdef: cst.FunctionDef):
        """Record in ``param_rebinds`` what the body of ``funcdef``
        binds to its parameters, if anything."""
        params = [p.name.value
                  for p in funcdef.params.params + funcdef.params.posonly_params
                  if p.name.value != MX_SELF]
        rebinds = collect_param_rebinds(funcdef, params)
        if rebinds:
            self.param_rebinds.setdefault(cls_name, {})[
                funcdef.name.value] = rebinds


# ---------------------------------------------------------------------------
# Parameters a formula binds again
#
# A cells parameter is declared with the C type of the values the sample
# passed to it.  If the formula then binds the parameter to a value of
# another type -- ``rate = rate / 100`` for an integer ``rate`` --
# Cython rejects the formula ("Cannot assign type 'double' to 'long
# long'"), or, for ``t /= 2``, silently truncates the result.  The
# builder therefore types such a parameter ``object`` in the formula
# unless every value bound to it is provably of its C type (see
# :func:`modelx_cython.powers.demote_rebound_params`); this collects the
# bindings.

_AUG_OPS = {
    cst.AddAssign: cst.Add,
    cst.SubtractAssign: cst.Subtract,
    cst.MultiplyAssign: cst.Multiply,
    cst.DivideAssign: cst.Divide,
    cst.FloorDivideAssign: cst.FloorDivide,
    cst.ModuloAssign: cst.Modulo,
    cst.PowerAssign: cst.Power,
}


class _ParamRebinds(cst.CSTVisitor):
    """Collect the bindings of a function body to the names in
    ``params``.  See :func:`collect_param_rebinds`."""

    def __init__(self, params):
        super().__init__()
        self.params = frozenset(params)
        self.rebinds = {}
        self._nested = 0    # inside a nested def, class or lambda
        self._comp = 0      # inside a comprehension

    def _bind(self, name, value):
        if name in self.params:
            self.rebinds.setdefault(name, []).append(value)

    def _bind_target(self, target, value, what):
        """Record what ``target`` binds: ``value`` for a name bound
        to a value the formula's own scope evaluates, else ``what``."""
        if self._nested:
            return  # the name is local to the nested scope
        if isinstance(target, cst.Name):
            if value is None or self._comp:
                value = what
            self._bind(target.value, value)
        elif isinstance(target, (cst.Tuple, cst.List)):
            for element in target.elements:
                self._bind_target(element.value, None, "unpacking")
        elif isinstance(target, cst.StarredElement):
            self._bind_target(target.value, None, "unpacking")
        # an attribute or a subscript binds no name

    # nested scopes: their own bindings do not rebind the parameters

    def visit_FunctionDef(self, node):
        if not self._nested:
            self._bind(node.name.value, "a nested def")
        self._nested += 1

    def leave_FunctionDef(self, original_node):
        self._nested -= 1

    def visit_ClassDef(self, node):
        if not self._nested:
            self._bind(node.name.value, "a nested class")
        self._nested += 1

    def leave_ClassDef(self, original_node):
        self._nested -= 1

    def visit_Lambda(self, node):
        self._nested += 1

    def leave_Lambda(self, original_node):
        self._nested -= 1

    def _enter_comp(self, node):
        self._comp += 1

    def _leave_comp(self, original_node):
        self._comp -= 1

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = (
        _enter_comp)
    leave_ListComp = leave_SetComp = leave_DictComp = leave_GeneratorExp = (
        _leave_comp)

    # bindings

    def visit_Assign(self, node):
        for target in node.targets:
            self._bind_target(target.target, node.value, "an assignment")

    def visit_AnnAssign(self, node):
        self._bind_target(node.target, None, "an annotated assignment")

    def visit_AugAssign(self, node):
        op = _AUG_OPS.get(type(node.operator))
        value = None
        if op is not None and isinstance(node.target, cst.Name):
            value = cst.BinaryOperation(
                left=cst.Name(node.target.value), operator=op(),
                right=node.value)
        self._bind_target(node.target, value, "an augmented assignment")

    def visit_NamedExpr(self, node):
        self._bind_target(node.target, node.value, "an assignment expression")

    def visit_For(self, node):
        self._bind_target(node.target, None, "a for loop")

    def visit_CompFor(self, node):
        self._bind_target(node.target, None, "a comprehension")

    def visit_WithItem(self, node):
        if node.asname is not None:
            self._bind_target(node.asname.name, None, "a with statement")

    def visit_ExceptHandler(self, node):
        if node.name is not None:
            self._bind_target(node.name.name, None, "an except clause")

    def visit_ExceptStarHandler(self, node):
        if node.name is not None:
            self._bind_target(node.name.name, None, "an except clause")

    def visit_ImportAlias(self, node):
        if node.asname is not None:
            target = node.asname.name
        else:
            target = node.name
            while isinstance(target, cst.Attribute):
                target = target.value
        self._bind_target(target, None, "an import")

    def visit_Del(self, node):
        self._bind_target(node.target, None, "a del statement")

    def visit_Global(self, node):
        for item in node.names:
            self._bind(item.name.value, "a global statement")

    def visit_Nonlocal(self, node):
        for item in node.names:
            self._bind(item.name.value, "a nonlocal statement")

    def visit_MatchAs(self, node):
        if node.name is not None:
            self._bind_target(node.name, None, "a match pattern")

    def visit_MatchStar(self, node):
        if node.name is not None:
            self._bind_target(node.name, None, "a match pattern")

    def visit_MatchMapping(self, node):
        if node.rest is not None:
            self._bind_target(node.rest, None, "a match pattern")


def collect_param_rebinds(funcdef: cst.FunctionDef, params):
    """What the body of ``funcdef`` binds to the names in ``params``.

    Parameters
    ----------
    funcdef : libcst.FunctionDef
        A formula method.
    params : iterable of str
        Its parameters, without ``_self``.

    Returns
    -------
    dict
        Each parameter the body binds again, mapped to a list with one
        item per binding: the value expression for a plain or augmented
        assignment, or an assignment expression, in the formula's own
        scope (``t += 1`` gives ``t + 1``), or else a phrase naming the
        kind of binding (``"a for loop"``, ``"unpacking"``, ...), whose
        value is not known.  A binding inside a comprehension is never
        known; one inside a nested def, class or lambda does not bind
        the parameter, unless it is declared ``nonlocal`` there.
    """
    visitor = _ParamRebinds(params)
    funcdef.body.visit(visitor)
    return visitor.rebinds
