"""Python access to compiled table cells .

Generated members, per Space class, by name only (no ``__getattribute__``/``__setattr__``
override is added):

- a zero-argument cell whose value is a table (a pandas frame, or a native table) keeps its cached
  value; its C entry is renamed ``_mx_cell_<name>`` and every call of it in the module is
  renamed with it, so native code calls the C entry directly. Cython requires each C member of a
  cclass to be declared in the ``.pxd`` and rejects a Python property of the same name, and an
  extension type is immutable, so the public name is freed by the rename. The property of the
  public name returns a ``runtime.table_cells.TableCell``, whose call gives the value;
- a name is renamed only when no other class of the module has a member of that name.

As upstream modelx-cython, a compiled model has no clear and no table-cell assignment; its References are
plain ``cdef public`` attributes (integer References keep their generated ``__setattr__``).

The runtime side is ``modelx_cython.runtime.table_cells``.
"""

import re
import types

import libcst as cst

from modelx_cython.consts import CY_MOD, MX_SYS_MOD, SPACE_PREF, MODULE_PREF

RUNTIME = '_mx_table_cells'
IMPORT = f'from modelx_cython.runtime import table_cells as {RUNTIME}\n'


def table_cells(cls_info):
    """Names of the zero-argument cells whose value is bound to a native table."""
    result = {}
    for name, cells in cls_info.cells.items():
        if (cells.is_special() or cells.has_args() or not cells.has_formula_def
                or cells.body_has_closure or cells.called_with_kwargs or cells.formula_is_generator):
            continue
        if frame_cell(cls_info, cells):
            result[name] = cells
    return result


class _BindFrame(cst.CSTTransformer):
    """In the C entry of a frame cell, prepare the computed frame where it is stored (``self._v_<name> =
    val``), under the cell's lock, and publish the prepared table in ``_mx_ptable_<name>`` (then its flag
    ``_mx_ptready_<name>``, released as the cell's own ``_has_`` flag is): a table is prepared when it is bound,
    and an item binds it with one field read (``_mx_prepared_<name>``)."""

    def __init__(self, name, locked):
        super().__init__()
        self.name, self.locked = name, locked
        self.target = f'self._v_{name}'

    def leave_IndentedBlock(self, original, updated):
        body = []
        for statement in updated.body:
            if (isinstance(statement, cst.SimpleStatementLine) and len(statement.body) == 1
                    and isinstance(statement.body[0], cst.Assign)
                    and cst.Module(body=()).code_for_node(statement.body[0].targets[0].target) == self.target):
                body.extend(_statements(_publish(self.name, 'val', self.locked), cst.Module(body=()).config_for_parsing))
            body.append(statement)
        return updated.with_changes(body=body)


def _publish(name, value, locked):
    """Statements that prepare ``value`` and publish it as the frame cell's prepared table."""
    flag = (f'{MX_SYS_MOD}._mx_store_flag({CY_MOD}.address(self._mx_ptready_{name}), True)' if locked
            else f'self._mx_ptready_{name} = True')
    return f'self._mx_ptable_{name} = {RUNTIME}.bind_frame(self, {value})\n{flag}\n'


def _prepared_method(name, mapping, locked):
    """``_mx_prepared_<name>()``: the prepared table of a frame cell for the items that read it. The fast
    path reads the published flag (acquire) and the field; else the cell is computed, which publishes it."""
    if locked:
        ready = f'{MX_SYS_MOD}._mx_load_flag({CY_MOD}.address(self._mx_ptready_{name}))'
        return (f'@{CY_MOD}.cfunc\n'
                f'def _mx_prepared_{name}(self) -> object:\n'
                f'    if {ready}:\n'
                f'        table = self._mx_ptable_{name}     # read once: a clear may reset the field meanwhile\n'
                f'        if table is not None:\n'
                f'            return table\n'
                f'    value = self.{mapping[name]}()\n'
                f'    with self._mx_lock:\n'
                f'        if not self._mx_ptready_{name}:      # cleared since it was bound: bind the frame again\n'
                f'            ' + _publish(name, 'value', True).replace('\n', '\n            ').rstrip() + '\n'
                f'        return self._mx_ptable_{name}\n')
    return (f'@{CY_MOD}.cfunc\n'
            f'def _mx_prepared_{name}(self) -> object:\n'
            f'    if not self._mx_ptready_{name}:\n'
            f'        value = self.{mapping[name]}()\n'
            f'        if not self._mx_ptready_{name}:\n'
            f'            ' + _publish(name, 'value', False).replace('\n', '\n            ').rstrip() + '\n'
            f'    return self._mx_ptable_{name}\n')


def data_frame_cells(cls_info):
    """The frame cells of a class without items whose prepared table is held in the class (renamed cells)."""
    if cls_info.name in cls_info.visitor.itemspace_classes:
        return {}
    mapping = module_renames(cls_info.module)[cls_info.name]
    return {n: c for n, c in table_cells(cls_info).items() if n in mapping and frame_cell(cls_info, c)}


def item_frame_cells(cls_info):
    """The frame cells of an item class (a frame each item computes for itself)."""
    if cls_info.name not in cls_info.visitor.itemspace_classes:
        return {}
    mapping = module_renames(cls_info.module)[cls_info.name]
    return {n: c for n, c in table_cells(cls_info).items() if n in mapping and frame_cell(cls_info, c)}


def pxd_declarations(cls_info):
    """The .pxd lines of the prepared-table members of a class."""
    lines = []
    for name in data_frame_cells(cls_info):
        lines += [f'cdef object _mx_ptable_{name}\n', f'cdef bint _mx_ptready_{name}\n',
                  f'cdef object _mx_prepared_{name}(self)\n']
    return lines


def frame_cell(cls_info, cells):
    """A zero-argument cell whose traced value is a pandas DataFrame or Series, compiled with prepared
    tables: it is a table cell whose value is the frame itself (assigned as it is, never converted)."""
    policy = getattr(getattr(getattr(cls_info, 'module', None), 'spec', None), 'policy', None)
    return (bool(getattr(policy, 'prepared_tables', False))
            and getattr(getattr(cells, '_rt', None), 'frame_schema', None) is not None)




def path_of(cls_info, name):
    owners = [part[len(MODULE_PREF):] for part in cls_info.module.fqname.split('.')[1:-1]]
    owners.append(cls_info.name[len(SPACE_PREF):])
    return '.'.join((*owners, name))


CELL_PREF, REF_PREF = '_mx_cell_', '_mx_ref_'




def _members(cls_info):
    return set(cls_info.cells) | set(cls_info.refs) | set(cls_info.spaces)




def renames(module):
    """``{class name: {member: renamed C member}}`` for the module, conflicts left out."""
    owners = {}
    for cls_name, cls_info in module.classes.items():
        for name in _members(cls_info):
            owners.setdefault(name, set()).add(cls_name)
    result = {}
    for cls_name, cls_info in module.classes.items():
        mapping = {}
        for name in table_cells(cls_info):
            if owners[name] == {cls_name}:
                mapping[name] = CELL_PREF + name
        result[cls_name] = mapping
    return result


def module_renames(module):
    cached = getattr(module, '_mx_table_renames', None)
    if cached is None:
        cached = module._mx_table_renames = renames(module)
    return cached




def _statements(text, config):
    return cst.parse_module(text, config=config).body


def _renew_on_new_model(cls_info, init, config):
    """In a Space class without items of a model that reads frames: its ``__init__``, when the Space is a top-level
    Space of a new model (its parent is the model), starts a new generation of prepared tables (runtime
    ``table_cells.new_model``)."""
    params = [p.name.value for p in init.params.params]
    if (cls_info.name in cls_info.visitor.itemspace_classes or params[:2] != ['self', 'parent']
            or not any(frame_cell(c, cells) for c in cls_info.module.classes.values()
                       for cells in table_cells(c).values())):
        return init
    hook = _statements(f'if parent is self._model:\n    {RUNTIME}.new_model(self)\n', config)
    return init.with_changes(body=init.body.with_changes(body=(*init.body.body, *hook)))


def rewrite_class(cls_info, node, config):
    """Add the members described in the module docstring to a generated Space class."""
    mapping = module_renames(cls_info.module)[cls_info.name]
    tables = {n: c for n, c in table_cells(cls_info).items() if n in mapping}
    body = []
    init_names = set()
    for statement in node.body.body:
        if isinstance(statement, cst.FunctionDef):
            name = statement.name.value
            if name in tables:
                statement = statement.with_changes(name=cst.Name(mapping[name]))
                if (name in tables and frame_cell(cls_info, tables[name])
                        and cls_info.name not in cls_info.visitor.itemspace_classes):
                    # prepared when bound (Data-like); published for the items that read it
                    statement = statement.visit(_BindFrame(name, tables[name].is_locked))
            elif name == '__init__':
                for line in statement.body.body:
                    if not isinstance(line, cst.SimpleStatementLine):
                        continue
                    for small in line.body:
                        if isinstance(small, cst.Assign) and isinstance(small.targets[0].target, cst.Attribute):
                            init_names.add(small.targets[0].target.attr.value)
                statement = _renew_on_new_model(cls_info, statement, config)
        body.append(statement)

    lines = []
    for name, cells in tables.items():
        path = path_of(cls_info, name)
        if frame_cell(cls_info, cells) and cls_info.name not in cls_info.visitor.itemspace_classes:
            lines.append(_prepared_method(name, mapping, cells.is_locked))
        lines.append(
            f'@property\n'
            f'def {name}(self):\n'
            f'    return {RUNTIME}.TableCell(self, {name!r}, {path!r})\n')
    if tables:
        get = ['def _mx_table_cell_value(self, name):']
        for name, cells in tables.items():
            get += [f'    if name == {name!r}:', f'        return self.{mapping[name]}()']
        get.append('    raise KeyError(name)')
        lines.append('\n'.join(get) + '\n')
    added = []
    for text in lines:
        for statement in _statements(text, config):
            added.append(statement.with_changes(leading_lines=(cst.EmptyLine(),)))
    return node.with_changes(body=node.body.with_changes(body=(*body, *added)))



class RenameMembers(cst.CSTTransformer):
    """Rename the C members of table cells and table References in a whole generated module.

    The last pass over a generated module: it also adds the members of ``rewrite_class`` to each
    Space class, after every other pass has run on the cells under their public names.

    ``x.<cell>(...)`` becomes ``x._mx_cell_<cell>(...)`` and ``x.<ref>`` becomes
    ``x._mx_ref_<ref>`` only where the receiver ``x`` is known to be an instance of the class
    that owns the member: ``self`` in its class, a parameter or local annotated or cast to the
    class (``base_: _c_X``, ``self: _mx_private_receiver[_c_X]``, ``_mx_cy.cast(_c_X, ...)``), or
    a Reference to a Space declared with that class (``self.data`` with ``data: _c_Data``),
    recursively. Any other receiver keeps the public name (a Python attribute: the property).
    Class-body annotations of the References are renamed with them.
    """

    def __init__(self, module, config=None):
        self.module = module
        self.config = config
        self.mapping = module_renames(module)
        self._classes = []          # enclosing generated class names
        self._locals = []           # per function: {local name: class name}
        self._functions = []        # enclosing FunctionDef nodes

    # ---------------------------------------------------------------- receivers
    @staticmethod
    def _class_name(expr):
        if isinstance(expr, cst.Name):
            return expr.value
        if isinstance(expr, cst.Attribute):
            return expr.attr.value
        if isinstance(expr, cst.Subscript) and len(expr.slice) == 1:
            element = expr.slice[0].slice
            if isinstance(element, cst.Index):
                return RenameMembers._class_name(element.value)
        if isinstance(expr, cst.SimpleString):
            return expr.value.strip('\'"').rsplit('.', 1)[-1]
        return None

    def _known(self, name):
        return name if name in self.module.classes else None

    def _ref_class(self, cls_name, attr):
        cls_info = self.module.classes.get(cls_name)
        ref = cls_info.refs.get(attr) if cls_info is not None else None
        decl = getattr(ref, 'decl_type_expr', None)
        return self._known(decl.rsplit('.', 1)[-1]) if decl else None

    def _cast_class(self, call):
        func = call.func
        if (isinstance(func, cst.Attribute) and func.attr.value == 'cast'
                and isinstance(func.value, cst.Name) and func.value.value == CY_MOD and call.args):
            return self._known(self._class_name(call.args[0].value))
        return None

    def _receiver(self, expr):
        if isinstance(expr, cst.Name):
            if self._locals and expr.value in self._locals[-1]:
                return self._locals[-1][expr.value]
            if expr.value == 'self' and self._classes:
                return self._classes[-1]
            return None
        if isinstance(expr, cst.Attribute):
            owner = self._receiver(expr.value)
            return self._ref_class(owner, expr.attr.value) if owner else None
        if isinstance(expr, cst.Call):
            return self._cast_class(expr)
        return None

    # ---------------------------------------------------------------- scopes
    def visit_ClassDef(self, node):
        self._classes.append(node.name.value if node.name.value in self.module.classes else None)

    def leave_ClassDef(self, original, updated):
        name = self._classes.pop()
        if name is not None and self.config is not None and not self._classes:
            # the last pass: every earlier pass has seen the cells under their own names
            cls_info = self.module.classes[name]
            updated = rewrite_class(cls_info, updated, self.config)
        return updated

    def visit_FunctionDef(self, node):
        types_ = {}
        for param in (*node.params.params, *node.params.posonly_params, *node.params.kwonly_params):
            if param.annotation is not None:
                cls = self._known(self._class_name(param.annotation.annotation))
                if cls:
                    types_[param.name.value] = cls
        lines = node.body.body if isinstance(node.body, cst.IndentedBlock) else (node.body,)
        for line in lines:
            if not isinstance(line, (cst.SimpleStatementLine, cst.SimpleStatementSuite)):
                continue
            for small in line.body:
                if isinstance(small, cst.AnnAssign) and isinstance(small.target, cst.Name):
                    cls = self._known(self._class_name(small.annotation.annotation))
                    if cls is None and isinstance(small.value, cst.Call):
                        cls = self._cast_class(small.value)
                    if cls:
                        types_[small.target.value] = cls
                elif (isinstance(small, cst.Assign) and len(small.targets) == 1
                      and isinstance(small.targets[0].target, cst.Name) and isinstance(small.value, cst.Call)):
                    cls = self._cast_class(small.value)
                    if cls:
                        types_[small.targets[0].target.value] = cls
        self._locals.append(types_)
        self._functions.append(node)

    def leave_FunctionDef(self, original, updated):
        self._locals.pop()
        self._functions.pop()
        return updated

    # ---------------------------------------------------------------- renames
    def _new(self, receiver, name, prefix):
        owner = self._receiver(receiver)
        new = self.mapping.get(owner, {}).get(name) if owner else None
        return new if new is not None and new.startswith(prefix) else None

    def leave_Call(self, original, updated):
        func = original.func
        if isinstance(func, cst.Attribute):
            new = self._new(func.value, func.attr.value, CELL_PREF)
            if new:
                updated = updated.with_changes(func=updated.func.with_changes(attr=cst.Name(new)))
        return updated


    def leave_Attribute(self, original, updated):
        new = self._new(original.value, original.attr.value, REF_PREF)
        if new:
            return updated.with_changes(attr=cst.Name(new))
        return updated

    def leave_AnnAssign(self, original, updated):
        target = updated.target
        if (self._classes and self._classes[-1] and not self._locals and isinstance(target, cst.Name)):
            new = self.mapping.get(self._classes[-1], {}).get(target.value)
            if new and new.startswith(REF_PREF):
                return updated.with_changes(target=cst.Name(new))
        return updated




def finish(syntax, module):
    """The last pass over a generated module (after entry lowering and the formula passes):
    rename the members of table cells and table References, add the Python members."""
    rename = RenameMembers(module, syntax.config_for_parsing)
    result = cst.MetadataWrapper(syntax, unsafe_skip_copy=True).visit(rename)
    return without_unused_runtime(result)


def without_unused_runtime(syntax):
    """``syntax`` without the table runtime import when no statement reads the runtime: a compiled model
    without table Cells runs without modelx_cython installed. Run after every pass that can add a use
    (the frame-cell binds of this pass included)."""
    from modelx_cython.syntax import walk
    imports = [stmt for stmt in syntax.body if isinstance(stmt, cst.SimpleStatementLine)
               and len(stmt.body) == 1 and isinstance(stmt.body[0], cst.ImportFrom)
               and any(alias.asname is not None and alias.asname.name.value == RUNTIME
                       for alias in stmt.body[0].names)]
    if not imports or any(isinstance(part, cst.Name) and part.value == RUNTIME
                          for stmt in syntax.body if stmt not in imports for part in walk(stmt)):
        return syntax
    return syntax.with_changes(body=tuple(stmt for stmt in syntax.body if stmt not in imports))
