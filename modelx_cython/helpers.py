"""Bind module math members to the math provider without freezing exported References.

Providers supply a .pyx/.pxd pair. Their Cython functions receive the current
module or callable and must preserve its behavior when it is replaced.
"""
from importlib import resources     # read through native_sources.read_resource
from io import StringIO
import re
import tokenize

import libcst as cst

from .native_sources import module_name, read_resource
from .scopes import FormulaTransformer


def borrowed_namespace(reference):
    """diag-mt2: the module Reference as the provider's borrowed ``void*`` (no reference taken)."""
    return cst.Call(cst.Attribute(cst.Name('_mx_cy'), cst.Name('cast')),
                    (cst.Arg(cst.Attribute(cst.Name('_mx_cy'), cst.Name('p_void'))), cst.Arg(reference)))


class HelperCalls(FormulaTransformer):
    def __init__(self, refs, used, cells=(), current=None):
        super().__init__()
        self.refs = refs
        self.used = used
        self.operations = set()
        self.cells = cells
        self.current = current          # the formula's cells (argument kinds), when known
        self.math_native = 0            # W1.4: module math members bound at build time
        self.math_untyped = []

    # ---------------------------------------------------------------- math branch (W1.4)
    def module_math(self, original, updated):
        """``self.<ref>.<fn>(x)`` on a module Reference: the provider gets the Reference.

        Returns the new call, ``updated`` itself to keep the Python call (listed in the
        admission report), or None when the call is no module math member.
        """
        from .helper_members import MATH_PROVIDER, argument_kind
        func = updated.func
        if not (isinstance(func, cst.Attribute) and isinstance(func.value, cst.Attribute)
                  and isinstance(func.value.value, cst.Name) and func.value.value.value == 'self'):
            return None
        ref = self.refs.get(func.value.attr.value)
        if not getattr(ref, 'is_math', False):
            return None
        members = getattr(ref, 'helper_members', {})
        if not any(getattr(member, 'module_math', None) or hasattr(member, 'module_constant')
                   for member in members.values()):
            return None
        name = getattr(members.get(func.attr.value), 'module_math', None)
        if not name:
            self.decline(original, f'math.{func.attr.value} has no native form; runs as a Python call')
            return updated
        from .native_math import NAMES
        if (name in NAMES
                and getattr(self.refs.get(func.value.attr.value), 'is_math', False)
                and len(updated.args) == 1 and updated.args[0].keyword is None and updated.args[0].star == ''):
            return updated      # lowered by native_math.py, after the formula passes
        if name == 'isclose':
            return self.module_isclose(original, updated, func)
        if len(updated.args) != 1 or updated.args[0].keyword or updated.args[0].star:
            self.decline(original, f'math.{name} with {len(updated.args)} arguments or keywords; '
                         'runs as a Python call')
            return updated
        operation = 'm_' + name
        if name in ('floor', 'ceil'):
            kind = argument_kind(original.args[0].value, self.current, self.cells, self.refs, self.formula_name)
            if kind in ('double', 'longlong'):
                operation += '_ll'
        self.used.add(MATH_PROVIDER)
        self.operations.add(MATH_PROVIDER + '.' + operation)
        self.math_native += 1
        return updated.with_changes(
            func=cst.Attribute(cst.Name(module_name(MATH_PROVIDER)), cst.Name(operation)),
            args=(cst.Arg(borrowed_namespace(func.value)), cst.Arg(updated.args[0].value)))

    def module_isclose(self, original, updated, func):
        """W1.8: ``self.<math>.isclose(a, b[, rel_tol=r][, abs_tol=t])`` ->
        ``m_isclose(self.<math>, a, b, r, t, given)`` (defaults 1e-09 and 0.0; ``given``
        records which keywords were written and their order, for a replaced Reference). The tolerances
        must be read without running code (literals, typed References or parameters), so
        evaluating them in the C call's order keeps the original order."""
        from .helper_members import MATH_PROVIDER, argument_kind
        args = updated.args
        positional = [arg for arg in args if arg.keyword is None]
        keywords = {arg.keyword.value: arg.value for arg in args if arg.keyword is not None}
        if (any(arg.star for arg in args) or len(positional) != 2
                or any(arg.keyword is None for arg in args[2:])
                or set(keywords) - {'rel_tol', 'abs_tol'} or len(keywords) != len(args) - 2):
            self.decline(original, 'math.isclose with other than two positional arguments and '
                         'rel_tol/abs_tol keywords; runs as a Python call')
            return updated
        defaults = {'rel_tol': cst.Float('1e-09'), 'abs_tol': cst.Float('0.0')}
        values = []
        for name in ('rel_tol', 'abs_tol'):
            value = keywords.get(name)
            if value is None:
                values.append(defaults[name])
                continue
            plain = (isinstance(value, (cst.Float, cst.Integer))
                     or isinstance(value, cst.UnaryOperation) and isinstance(value.expression, (cst.Float, cst.Integer))
                     or isinstance(value, cst.Name)
                     or isinstance(value, cst.Attribute) and isinstance(value.value, cst.Name)
                     and value.value.value == 'self')
            written = next(arg.value for arg in original.args if arg.keyword is not None and arg.keyword.value == name)
            if not plain or argument_kind(written, self.current, self.cells, self.refs,
                                          self.formula_name) not in ('double', 'longlong'):
                self.decline(original, f'math.isclose {name} is not a float or integer literal, '
                             'typed Reference or parameter; runs as a Python call')
                return updated
            values.append(value)
        given = ('rel_tol' in keywords) + 2 * ('abs_tol' in keywords)
        if tuple(keywords) == ('abs_tol', 'rel_tol'):
            given |= 4
        self.used.add(MATH_PROVIDER)
        self.operations.add(MATH_PROVIDER + '.m_isclose')
        self.math_native += 1
        return updated.with_changes(
            func=cst.Attribute(cst.Name(module_name(MATH_PROVIDER)), cst.Name('m_isclose')),
            args=(cst.Arg(borrowed_namespace(func.value)), cst.Arg(positional[0].value), cst.Arg(positional[1].value),
                  cst.Arg(values[0]), cst.Arg(values[1]), cst.Arg(cst.Integer(str(given)))))

    def module_constant(self, updated):
        """``self.<ref>.inf`` (``nan``, ``pi``, ``e``, ``tau``) of the math module."""
        from .helper_members import MATH_PROVIDER
        if not (isinstance(updated.value, cst.Attribute) and isinstance(updated.value.value, cst.Name)
                  and updated.value.value.value == 'self'):
            return None
        members = getattr(self.refs.get(updated.value.attr.value), 'helper_members', {})
        index = getattr(members.get(updated.attr.value), 'module_constant', None)
        if index is None:
            return None
        self.used.add(MATH_PROVIDER)
        self.operations.add(MATH_PROVIDER + '.m_constant')
        self.math_native += 1
        return cst.Call(cst.Attribute(cst.Name(module_name(MATH_PROVIDER)), cst.Name('m_constant')),
                        (cst.Arg(borrowed_namespace(updated.value)), cst.Arg(cst.Integer(str(index)))),
                        lpar=updated.lpar, rpar=updated.rpar)

    def formula_name(self, node):
        """``node`` (a Name) is the formula's own parameter; the base binder knows no scopes."""
        return True

    def decline(self, node, reason):
        from .admission import untyped_entry
        self.math_untyped.append(untyped_entry(getattr(self, 'line_of', None), node, 'math', reason))

    def leave_Call(self, original, updated):
        math = self.module_math(original, updated)
        return updated if math is None else math

    def rewrite(self, formula):
        """Bind registered symbols across lexical scopes, without body analysis.

        ScopeProvider identifies the actual receiver parameter. A lambda that
        shadows it, or a formula that rebinds it, retains its ordinary call.
        """
        binder = _ScopedHelperCalls(self.refs, self.used, self.cells, self.current)
        wrapper = cst.MetadataWrapper(cst.Module(body=(formula,)))
        result = wrapper.visit(binder).body[0]
        self.operations.update(binder.operations)
        self.math_native += binder.math_native
        self.math_untyped.extend(binder.math_untyped)
        return result


class _ScopedHelperCalls(HelperCalls):
    METADATA_DEPENDENCIES = (cst.metadata.ScopeProvider, cst.metadata.ParentNodeProvider,
                             cst.metadata.ExpressionContextProvider, cst.metadata.PositionProvider)

    def __init__(self, refs, used, cells, current=None):
        super().__init__(refs, used, cells, current)
        self.receiver = None
        self.first_line = None
        self.formula_params = frozenset()   # ids of the formula's parameter nodes

    def formula_name(self, node):
        """``node`` is read where its only binding is a parameter of the formula itself: a lambda or
        comprehension name that shadows a typed parameter has another type."""
        scope = self.get_metadata(cst.metadata.ScopeProvider, node, None)
        if scope is None:
            return False
        assignments = tuple(scope[node.value])
        return bool(assignments) and all(id(a.node) in self.formula_params for a in assignments)

    def line_of(self, node):
        position = self.get_metadata(cst.metadata.PositionProvider, node, None)
        if position is None or self.first_line is None:
            return 0
        return position.start.line - self.first_line + 1

    def on_visit(self, node):
        if self.receiver is None and isinstance(node, cst.FunctionDef):
            parameters = (*node.params.posonly_params, *node.params.params)
            if parameters and parameters[0].name.value == 'self':
                self.receiver = parameters[0]
            self.formula_params = frozenset(id(p) for p in (*parameters, *node.params.kwonly_params))
            position = self.get_metadata(cst.metadata.PositionProvider, node.name, None)
            self.first_line = position.start.line if position is not None else None
        return cst.CSTTransformer.on_visit(self, node)

    def on_leave(self, original_node, updated_node):
        return cst.CSTTransformer.on_leave(self, original_node, updated_node)

    def _owns_receiver(self, expression):
        while isinstance(expression, cst.Attribute):
            expression = expression.value
        if not isinstance(expression, cst.Name) or expression.value != 'self':
            return False
        scope = self.get_metadata(cst.metadata.ScopeProvider, expression, None)
        assignments = tuple(scope['self']) if scope is not None else ()
        return (len(assignments) == 1 and self.receiver is not None
                and assignments[0].node is self.receiver)

    def leave_Attribute(self, original, updated):
        if (isinstance(original.value, cst.Attribute) and self._owns_receiver(original)
                and self.get_metadata(cst.metadata.ExpressionContextProvider, original, None)
                is cst.metadata.ExpressionContext.LOAD):
            parent = self.get_metadata(cst.metadata.ParentNodeProvider, original)
            if not (isinstance(parent, cst.Call) and parent.func is original):
                constant = self.module_constant(updated)
                if constant is not None:
                    return constant
        return updated

    def leave_Call(self, original, updated):
        function = original.func
        if not self._owns_receiver(function):
            return updated
        return super().leave_Call(original, updated)


_BUILTIN_PROVIDERS = {
    'modelx_cython._numeric_cache', 'modelx_cython._wide_numeric_cache', 'modelx_cython._mx_native_collect',
    'modelx_cython.runtime._native_math',
}
_SHIPPED_HEADERS = {'modelx_cython._rounding'}
_CYTHON_HEADERS = {
    'cython', 'libc.limits', 'libc.math', 'libc.stddef', 'libc.stdint', 'libc.stdlib', 'libc.string',
    'cpython.bool', 'cpython.complex', 'cpython.float', 'cpython.long', 'cpython.mem', 'cpython.number',
    'cpython.object', 'cpython.ref', 'cpython.unicode', 'cpython.version',
}
_FROM_CIMPORT = re.compile(r'from ([\w.]+) (cimport|import) (.+)')


def _known_native_edges(source, parent, modules, packages, *, native=False, shipped=False):
    """Accept the compiler's cimport forms and audited Cython headers; retain on any unknown edge."""
    if re.search(rb'(?m)^\s*#\s*distutils\s*:', source):
        return False
    includes = re.findall(rb'(?m)^\s*#\s*include\s*(.*)', source)
    if includes and (not shipped or any(header.strip() != b'<limits.h>' for header in includes)):
        return False
    try:
        text = source.decode('utf-8-sig')
        tokens = tokenize.generate_tokens(StringIO(text).readline)
        for token in tokens:
            if token.type != tokenize.NAME:
                continue
            edge = token.string
            if native and edge in {'include', 'extern'}:
                line = token.line.strip()
                if edge == 'include' or not shipped or line not in ('cdef extern from *:', 'cdef extern from "Python.h":'):
                    return False
            if edge not in {'cimport', 'cimports'}:
                continue
            line = ' '.join(token.line.split('#', 1)[0].split())
            if ';' in line:
                return False
            if match := _FROM_CIMPORT.fullmatch(line):
                module, operation, member = match.groups()
                if operation == 'import' and not module.startswith('cython.cimports.'):
                    return False
                module = module.removeprefix('cython.cimports.')
                if module in modules:
                    continue
                owner = parent if module == '.' else module
                if owner in packages and f'{owner}.{member}' in modules | packages:
                    continue
            elif line.startswith('cimport ') and line[8:] in modules:
                continue
            return False
    except (UnicodeError, tokenize.TokenError, IndentationError):
        return False
    return True


def omit_unused_prepared_tables(providers, model_path, cimports):
    """Omit the prepared-table provider when its only references are provisional cimports.

    Decide for the whole package before changing any import. If another module
    uses the provider, imports in other modules may still order its initialization.
    This inspects compiler-managed native dependencies. The provider alias and
    the binder registry are private implementation details.
    """
    from modelx_cython.frame_reads import PROVIDER as provider

    other_providers = providers - {provider}
    if not cimports or not other_providers <= _BUILTIN_PROVIDERS:
        return
    alias = module_name(provider).encode()
    source_name = provider.rsplit('.', 1)[-1].encode()
    import_line = f'from cython.cimports.{model_path.name} import '.encode() + alias
    rewrites = {}
    sources = {}
    for path in model_path.rglob('*'):
        if path.suffix not in {'.py', '.pyx', '.pxd', '.pxi'} or not path.is_file():
            continue
        try:
            source = path.read_bytes()
        except OSError:
            return
        sources[path] = source
        if source_name in source:
            return
        if alias not in source:
            continue
        if path not in cimports or source.count(alias) != 1:
            return
        lines = source.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.rstrip(b'\r\n') == import_line:
                # Keep subsequent generated line numbers and diagnostics stable.
                lines[i] = line[len(import_line):]
                rewrites[path] = b''.join(lines)
                break
    if rewrites.keys() != cimports:
        return

    # Audit the closed set of shipped provider resources and their imported headers.
    modules = _CYTHON_HEADERS | _SHIPPED_HEADERS
    packages = {model_path.name}
    for path in sources:
        if path.suffix != '.pxd':
            continue
        owner = '.'.join((model_path.name, *path.relative_to(model_path).parent.parts))
        if path.stem == '__init__':
            packages.add(owner)
        else:
            modules.add(f'{owner}.{path.stem}')
    modules.update(f'{model_path.name}.{module_name(dep)}' for dep in other_providers)
    for path, source in sources.items():
        owner = '.'.join((model_path.name, *path.relative_to(model_path).parent.parts))
        if not _known_native_edges(rewrites.get(path, source), owner, modules, packages,
                                   native=path.suffix != '.py', shipped=path.name == '_mx_sys.pxd'
                                   and path.parent == model_path):
            return
    for dependency in sorted(other_providers | _SHIPPED_HEADERS):
        package, _, name = dependency.rpartition('.')
        header = dependency in _SHIPPED_HEADERS
        for suffix in ('.pxd',) if header else ('.pxd', '.pyx'):
            try:
                source = read_resource(package, name + suffix)
            except (OSError, ImportError):
                return
            if (alias in source or source_name in source
                    or not _known_native_edges(source, package, modules, packages, native=True, shipped=True)):
                return

    for path, source in rewrites.items():
        path.write_bytes(source)
    providers.remove(provider)


def install(providers, model_path):
    """Copy each provider's .pyx/.pxd pair into the model package; returns the .pyx paths to compile.
    A provider with only a .pxd is a header: the .pxd is copied and nothing is compiled for it."""
    modules = []
    for provider in sorted(providers):
        package, _, name = provider.rpartition('.')
        if not package:
            raise ValueError('helper provider must belong to a package')
        alias = module_name(provider)
        try:
            sources = {'.pyx': read_resource(package, name + '.pyx')}
        except FileNotFoundError:
            # a header: inline functions only, compiled into the modules that cimport it
            (model_path / (alias + '.pxd')).write_bytes(read_resource(package, name + '.pxd'))
            continue
        sources['.pxd'] = read_resource(package, name + '.pxd')
        for suffix, payload in sources.items():
            (model_path / (alias + suffix)).write_bytes(payload)
        modules.append(model_path.relative_to(model_path.parent)
                       / (alias + '.pyx'))
    return modules
