"""Chained comparisons as ``and`` of their pairs, the last pass over the text a module is compiled from.

Cython (3.2.4 to 3.3.2 at least) compiles ``a < b < c`` on Python objects without checking the truth test of
``a < b``: when it raises (a numpy array or a pandas Series has no truth value) the function goes on with an
exception set, takes a reference it already released, and returns a value with the exception pending (SystemError)
or frees an object twice (a crash at a later garbage collection). ``a < b and b < c`` checks the truth test.

``a op1 b op2 c`` is evaluated as Python does: each operand once and in order, the first false pair's result or the
last pair's. An inner operand that is not a name or a literal is bound to a fresh ``_mx_cmp_<n>`` local by an
assignment expression. In a comprehension's iterable, where Python forbids that binding, only the chains whose inner
operands are names or literals are split.
"""
import libcst as cst

PREFIX = '_mx_cmp_'
_PLAIN = (cst.Name, cst.Integer, cst.Float, cst.Imaginary, cst.SimpleString, cst.ConcatenatedString)


def _plain(node):
    return isinstance(node, _PLAIN) or (isinstance(node, cst.UnaryOperation) and isinstance(node.operator, cst.Minus)
                                        and isinstance(node.expression, (cst.Integer, cst.Float)))


class _Split(cst.CSTTransformer):
    def __init__(self, counter, bind=True):
        self.counter, self.bind = counter, bind

    def visit_CompFor(self, node):
        return False            # rebuilt in leave_CompFor: its iterable binds nothing

    def leave_CompFor(self, original, updated):
        inner = original.inner_for_in.visit(self) if original.inner_for_in is not None else None
        return updated.with_changes(
            target=original.target.visit(self), iter=original.iter.visit(_Split(self.counter, bind=False)),
            ifs=[test.visit(self) for test in original.ifs], inner_for_in=inner)

    def leave_Comparison(self, original, updated):
        if len(updated.comparisons) < 2:
            return updated
        middles = [target.comparator for target in updated.comparisons[:-1]]
        if not self.bind and not all(_plain(middle) for middle in middles):
            return updated
        pairs, left = [], updated.left
        for position, target in enumerate(updated.comparisons):
            right = target.comparator
            if position < len(updated.comparisons) - 1 and not _plain(right):
                self.counter[0] += 1
                name = cst.Name(f'{PREFIX}{self.counter[0]}')
                bound = cst.NamedExpr(name, right, lpar=(cst.LeftParen(),), rpar=(cst.RightParen(),))
                pairs.append(cst.Comparison(left, [target.with_changes(comparator=bound)]))
                left = name
            else:
                pairs.append(cst.Comparison(left, [target]))
                left = right
        result = pairs[-1]
        for pair in reversed(pairs[:-1]):
            result = cst.BooleanOperation(pair, cst.And(), result)
        return result.with_changes(lpar=(cst.LeftParen(), *updated.lpar), rpar=(*updated.rpar, cst.RightParen()))


def split_chains(module):
    """``module`` with every chained comparison split into ``and`` of its pairs."""
    return module.visit(_Split([0]))
