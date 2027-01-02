"""Run the compiled ItemCap model and the exported one through one script.

Each step of ``scenario`` gives a value, or the error it raised.  Exit
status 0 when the compiled model gives what the exported model gives at
every step, what a thread holds and the handles are objects of extension
classes in the compiled model, and, on a free-threaded build, importing
the compiled package did not re-enable the GIL.  modelx tests the exported
model itself.

The steps use only what a script has in both models: the Cells, the
parameters and the References of an ItemSpace, the five members that every
Space has for the cap, and the two errors.  What a thread holds is told
from which of the handles it kept still answer.

``T[i]`` is a tree.  Its child Spaces go to the next key with each of its
ItemSpaces, and under a cap a child Space that is read from a handle is a
handle as well: the steps on it read every Space of the tree through
handles, keep them, and use them after their ItemSpace is discarded.
"""
import copy
import importlib
import math
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import ItemCap_nomx

gil = getattr(sys, '_is_gil_enabled', lambda: True)
gil_before = gil()
import ItemCap_nomx_cy
gil_after = gil()

N_THREADS, N_POINTS, CHUNK = 8, 96, 8


def scenario(package):
    """The steps, as a list of ``(label, outcome)``."""
    model = package.ItemCap
    mx_sys = importlib.import_module(package.__name__ + '._mx_sys')
    discarded, in_use = mx_sys.ItemDiscardedError, mx_sys.ItemInUseError
    P, Q, item, empty, locked = (
        model.P, model.Q, model.Box.Item, model.Empty, model.L)
    S = model.S
    steps = []

    def outcome(call):
        try:
            return call()
        except (discarded, in_use, ValueError, RuntimeError) as error:
            # the errors of the cap, which say the same in both models
            return type(error).__name__ + ': ' + str(error)
        except Exception as error:      # of Python, worded by the class
            return type(error).__name__

    def step(label, call):
        steps.append((label, outcome(call)))

    def every_value(p):
        """Each Cells of an ItemSpace, cached in each way."""
        return [
            p.i, p.val(), p.ratio(), p.label(), p.series(),
            [float(x) for x in p.curve()], [float(x) for x in p.weights()],
            [p.at(t) for t in range(7)], p.pv(0), p.pv(3),
            [p.flag(t) for t in range(5)], p.both(2), p.both(3, 4),
            [p.weighted(t) for t in range(4)],
            p.tag('a'), p.tag('b'), p.pair(2), p.raw(4),
            p.idle(), p.idle_at(2), p.own()]

    def fresh(cap=None, order=True):
        P._mx_clear_items()
        P._mx_set_item_cap(cap)
        P._mx_set_item_order(order)
        del model.log[:]

    # -- what every Space answers, and a Space without a cap
    for space, name in ((P, 'P'), (Q, 'Q'), (item, 'Item'), (empty, 'Empty'),
                        (S, 'S'),
                        (locked, 'L'), (model.Data, 'Data')):
        step(name + ' cap and order', lambda: (
            space._mx_item_cap, space._mx_item_order))
    step('errors', lambda: (
        issubclass(discarded, LookupError), issubclass(in_use, RuntimeError),
        issubclass(discarded, (KeyError, IndexError, AttributeError))))

    fresh()
    step('no cap, values', lambda: [every_value(P[i]) for i in range(4)])
    step('no cap, the ItemSpace itself', lambda: (
        type(P[1]).__name__, P[1] is P[1], P[1] is P(1), P[1]._parent is P))
    step('no cap, calculated once', lambda: sorted(model.log))
    del model.log[:]
    step('no cap, del', lambda: [P.__delitem__(1), P[1].val(), model.log[:]])
    step('no cap, del of none', lambda: P.__delitem__(99))
    step('no cap, clear', lambda: [
        P._mx_clear_items(), P[1].val(), P[2].val(), sorted(model.log)])

    # -- the setting of the cap
    for value in (0, -1, True, False, 1.5, '1', [1]):
        step('cap %r' % (value,), lambda: P._mx_set_item_cap(value))
    step('cap after refusals', lambda: P._mx_item_cap)
    for value in (3, 1, None, 7):
        step('cap %r stored' % (value,), lambda: (
            P._mx_set_item_cap(value), P._mx_item_cap))
    for space in (locked, model.Data):
        step('no cap to set', lambda: space._mx_set_item_cap(1))
        step('no order to set', lambda: space._mx_set_item_order(True))
    step('locked, as today', lambda: [
        type(locked[3]).__name__, locked[3].val(), locked[3] is locked[3],
        locked.__delitem__(3), locked._mx_clear_items()])

    # -- caps: every value is that of its key, whatever object it is in
    for cap in (1, 3, 50):
        fresh(cap)
        handles = []

        def run_keys():
            out = []
            for key in range(12):
                p = P[key]
                handles.append(p)
                out.append((every_value(p), type(p).__name__, P[key] is p))
            return out
        step('cap %d, values' % cap, run_keys)
        step('cap %d, calculated once' % cap, lambda: sorted(model.log))
        # which of the handles still answer says what the thread holds
        step('cap %d, held' % cap, lambda: [
            outcome(p.val) for p in handles])
        step('cap %d, held ones are found' % cap, lambda: [
            P[key] is handles[key] for key in range(max(12 - cap, 0), 12)])
        step('cap %d, back' % cap, lambda: P[0].val())
        step('cap %d, on' % cap, lambda: [P[12].val(), P[11].val()])

    # -- an object that is given to another key keeps nothing of the first
    fresh(1, order=False)
    step('reuse, both ways', lambda: [
        every_value(P[key]) for key in (5, 2, 5, 9, 2)])
    step('reuse, a Cells of one key only', lambda: [
        P[7].tag('x'), P[7].pair(1), P[7].idle(), P[3].both(1, 1),
        P[3].tag('x'), P[3].pair(1), P[3].idle(), P[7].both(1, 1),
        P[3].at(6), P[7].at(6), P[7].flag(1), P[3].flag(1)])

    # -- the ordering check
    fresh(1)
    step('order, up', lambda: [outcome(lambda: P[key].val())
                               for key in (1, 2, 3, 2, 3, 5, 4, 5, 9)])
    fresh(1)
    step('order, down', lambda: [outcome(lambda: P[key].val())
                                 for key in (5, 3, 4, 3, 1, 2)])
    fresh(2)
    step('order, a held one', lambda: [outcome(lambda: P[key].val())
                                       for key in (1, 2, 1, 3, 2, 1)])
    fresh(1)
    step('order, off', lambda: [
        P._mx_set_item_order(False), P._mx_item_order,
        [P[key].val() for key in (3, 1, 2, 1)]])
    for value in ('i', (), ('i', 'i'), ('x',), 1, None, 0):
        step('order %r' % (value,), lambda: P._mx_set_item_order(value))
    for value in (True, ('i',), ['i'], False):
        step('order %r stored' % (value,), lambda: (
            P._mx_set_item_order(value), P._mx_item_order))
    fresh(1)
    step('order, keys that have no order', lambda: [
        P[1].val(), outcome(lambda: P['a']), P[2].val()])

    # -- del, which does nothing under a cap, and _mx_clear_items()
    fresh(3)
    kept = [P[key] for key in (1, 2, 3)]
    step('del, nothing', lambda: [
        [p.val() for p in kept], P.__delitem__(2), P.__delitem__(9),
        P.__delitem__('x'), [P[key] is p for key, p in zip((1, 2, 3), kept)],
        [p.val() for p in kept], model.log[:]])
    step('clear, the handles', lambda: [
        P._mx_clear_items(), [outcome(p.val) for p in kept],
        [outcome(lambda: p.i) for p in kept]])
    step('clear, again from the start', lambda: [
        P[3].val(), P[1].val(), outcome(lambda: P[2].val()), model.log[:]])

    # -- the handle
    fresh(1)
    h = P[4]
    step('handle, what it gives', lambda: [
        type(h).__name__, h.i, h.data is model.Data, h.log is model.log,
        h._name, h._parent is P, h._model is model, h._space is h,
        list(h._cells), h._cells['val'](), h._cells['at'](2),
        h._cells['val'].__self__ is h, h.val(), h.at(t=3), h.both(2, u=3),
        h.both(u=3, t=2), hasattr(h, 'nosuch'), getattr(h, 'nosuch', 5),
        # names that the compiled handle has no property for
        h._mx_item_cap, h._mx_item_order, h._mx_clear_items()])
    step('handle, no such attribute', lambda: h.nosuch)
    step('handle, wrong arguments', lambda: [
        outcome(lambda: h.val(1)), outcome(lambda: h.at())])
    step('handle, not an ItemSpace', lambda: [
        callable(h), outcome(lambda: h[5]), outcome(lambda: h(5)),
        outcome(lambda: h.__getitem__), hasattr(h, '__dict__')])
    step('handle, no assignment', lambda: [
        outcome(lambda: setattr(h, name, 1))
        for name in ('i', 'data', 'another', 'val', '_space')])
    twin = copy.copy(h)
    step('handle, a copy', lambda: [
        twin is h, type(twin) is type(h), twin.val(), twin.i])
    P[5]
    step('handle, discarded', lambda: [
        outcome(call) for call in (
            h.val, lambda: h.at(1), lambda: h.raw(1), lambda: h.i,
            lambda: h.data, lambda: h._name, lambda: h._space,
            lambda: h._cells, lambda: hasattr(h, 'i'),
            lambda: getattr(h, 'i', 0), lambda: hasattr(h, 'val'),
            twin.val, lambda: twin.i)])
    step('handle, the next one works', lambda: [P[5].i, P[5].val()])
    P._mx_set_item_order(False)
    step('handle, asked for again', lambda: [
        P[4] is h, P[4].val(), outcome(h.val)])

    # -- an ItemSpace in use
    fresh(1)
    step('in use, by the cap', lambda: [
        outcome(P[1].next_val), P[1].val(), outcome(P[1].next_val),
        P[2].val(), model.log[:]])
    for cap in (1, 2, 3, 7):
        fresh(cap)
        step('in use, chain under %d' % cap, lambda: [
            P[1].chain(cap - 1), outcome(lambda: P[1].chain(cap)),
            P[1].val(), P[cap + 1].val(), outcome(lambda: P[1].val())])
    fresh(7)
    step('in use, every point', lambda: [
        outcome(lambda: P[key].chain(9)) for key in range(12)])
    fresh(10)
    step('in use, a cap that holds them', lambda: [
        P[key].chain(9) for key in range(12)])
    fresh(3)
    kept = {key: P[key] for key in (1, 2, 3)}
    step('in use, by clear', lambda: [
        [outcome(kept[key].clears) for key in (3, 1, 2)],
        [kept[key].val() for key in (1, 2, 3)],
        P._mx_clear_items(), [outcome(kept[key].val) for key in (1, 2, 3)]])
    fresh(2)
    step('in use, the mark', lambda: [
        P[1].marked(), P[1].own(), P[1].marked(), outcome(P[1].fails),
        P[1].marked(), P[1].next_val(), P[1].val(), P[2].val()])
    fresh(1)
    step('in use, the direction is left', lambda: [
        outcome(P[5].next_val), P[4].val(), outcome(lambda: P[5].val())])

    # -- two parameters, one by its default, and a Space in a module of its own
    Q._mx_clear_items()
    Q._mx_set_item_cap(1)
    step('Q', lambda: [
        Q[1].val(), Q[1] is Q[1, 2], type(Q[1]).__name__, (Q[1].a, Q[1].b),
        Q[1, 5].val(), outcome(lambda: Q[1, 3]), Q[2, 0].val(), Q[2, 4].val(),
        outcome(lambda: Q[1, 9]), outcome(Q[2, 4].far), Q._mx_item_order])
    Q._mx_clear_items()
    step('Q, the order of the run', lambda: [
        Q._mx_set_item_order(('b', 'a')), Q._mx_item_order,
        [outcome(lambda: Q[key].val())
         for key in ((1, 1), (2, 1), (1, 2), (2, 2), (1, 1), (3, 2))]])
    Q._mx_clear_items()
    step('Q, one parameter ordered', lambda: [
        Q._mx_set_item_order(('a',)), Q._mx_item_order,
        [outcome(lambda: Q[key].val())
         for key in ((1, 5), (1, 3), (1, 5), (2, 0), (1, 5))]])
    Q._mx_clear_items()
    Q._mx_set_item_order(True)
    Q._mx_set_item_cap(2)
    step('Q, a cap of 2', lambda: [Q[1, 5].far(), Q[2, 5].val()])
    item._mx_set_item_cap(1)
    step('Item', lambda: [
        type(item[6]).__name__, item[6].val(), item[8].val(),
        outcome(lambda: item[6]), item[8]._parent is item])
    empty._mx_set_item_cap(1)
    step('Empty', lambda: [
        type(empty[1]).__name__, empty[1].n, empty[2].n, empty[2]._cells])

    # -- a key that is a string: the ordering check compares objects
    step('S, no cap', lambda: [
        type(S['b']).__name__, S['b'].val(), S['a'].val(), S['b'] is S['b'],
        S['a'].after()])
    S._mx_clear_items()
    S._mx_set_item_cap(2)
    kept = {}
    step('S, a cap of 2', lambda: [
        type(S['a']).__name__,
        [kept.setdefault(key, S[key]).val() for key in ('a', 'b', 'c', 'd')],
        [outcome(kept[key].val) for key in ('a', 'b', 'c', 'd')],
        S['c'] is kept['c'], S['d'].name, outcome(lambda: S['b']),
        outcome(lambda: S['d'].after()), outcome(lambda: S['d~'].after())])
    S._mx_clear_items()
    step('S, downwards', lambda: [
        [outcome(lambda: S[key].val()) for key in ('m', 'k', 'f', 'm', 'e')],
        S._mx_item_order])
    S._mx_clear_items()
    S._mx_set_item_order(False)
    step('S, no ordering check', lambda: [
        outcome(lambda: S[key].val()) for key in ('c', 'a', 'b', 'a', 'c')])
    S._mx_clear_items()
    S._mx_set_item_order(True)
    S._mx_set_item_cap(1)
    step('S, in use', lambda: [
        outcome(S['x'].after), S['x'].val(), outcome(lambda: S['w'].val())])

    # -- random steps with every handle kept: a handle answers for its own
    # key or raises, and never gives the value of the key that has its object
    for cap in (1, 2, 3, 5):
        fresh(cap, order=False)
        rng = random.Random(cap)
        handles, trace = [], []
        for _ in range(1500):
            kind = rng.random()
            if kind < 0.55:
                key = rng.randrange(10)
                p = P[key]
                handles.append((key, p))
                trace.append((p.i, p.val(), p.at(key % 5), p.tag('k')))
            elif kind < 0.65:
                P.__delitem__(rng.randrange(10))
            elif kind < 0.68:
                P._mx_clear_items()
                trace.append('cleared')
            elif handles:
                key, p = rng.choice(handles[-3 * cap:])
                got = outcome(lambda: (p.i, p.val(), p.pair(1)))
                trace.append(got if isinstance(got, str) else (key, got))
        step('random steps under %d' % cap, lambda: trace)

    # -- threads: each has its own ItemSpaces and handles
    def chunk(k):
        total, kept = 0.0, []
        for i in range(k * CHUNK, (k + 1) * CHUNK):
            p = P[i]
            kept.append(p)
            total += p.val() * 0.1 + p.both(3) + p.at(2) + p.pv(1)
            total += p.next_val() + len(p.tag('t'))
        answers = [not isinstance(outcome(p.val), str) for p in kept]
        return total, answers

    for cap in (2, 3):
        fresh(cap)
        mine = P[1000]
        with ThreadPoolExecutor(N_THREADS) as pool:
            futures = [pool.submit(chunk, k) for k in range(N_POINTS // CHUNK)]
            results = [future.result(timeout=120) for future in futures]
        step('threads under %d' % cap, lambda: [
            results, mine.val(), P[1000] is mine])

    # -- a tree: the child Spaces of an ItemSpace go to the next key with
    # it, and a child Space that is read from a handle is a handle too
    T = model.T

    def tree_values(t):
        """Each Cells of each Space of the tree, cached in each way."""
        a, b, c = t.A, t.A.B, t.C
        return [
            t.i, t.val(), t.total(), a.i, a.val(),
            [a.rate(u) for u in range(6)], [a.count(u) for u in range(6)],
            a.label(), [float(x) for x in a.curve()], a.tag('a'), a.tag('b'),
            a.raw(4), a.idle(), a.up(), b.i, b.val(),
            [b.up(u) for u in range(4)], c.i, [c.at(u) for u in range(5)],
            c.tag('x'), t.E.i, list(t.E._cells)]

    def fresh_tree(cap=None, order=True):
        T._mx_clear_items()
        T._mx_set_item_cap(cap)
        T._mx_set_item_order(order)
        del model.log[:]

    fresh_tree()
    step('tree, no cap, values', lambda: [
        tree_values(T[key]) for key in range(4)])
    step('tree, no cap, the objects', lambda: [
        type(x).__name__ for x in (T[1], T[1].A, T[1].A.B, T[1].C, T[1].E)
    ] + [T[1].A is T[1].A, T[1].A._parent is T[1],
         T[1].A.B._parent is T[1].A])
    step('tree, no cap, calculated once', lambda: sorted(model.log))
    for cap in (1, 3, 50):
        fresh_tree(cap)
        step('tree, cap %d, values' % cap, lambda: [
            tree_values(T[key]) for key in range(10)])
        step('tree, cap %d, calculated once' % cap, lambda: sorted(model.log))

    # an object that is given to another key keeps nothing of the first,
    # in any Space of its tree
    fresh_tree(1, order=False)
    step('tree, reuse both ways', lambda: [
        tree_values(T[key]) for key in (5, 2, 5, 9, 2)])
    step('tree, a Cells of one key only', lambda: [
        T[7].A.tag('x'), T[7].A.rate(7), T[7].A.count(9), T[7].A.idle(),
        T[7].C.tag('y'), T[7].C.at(9), T[7].A.B.up(5),
        T[3].A.tag('z'), T[3].A.rate(1), T[3].A.count(2), T[3].A.label(),
        T[3].C.tag('w'), T[3].C.at(1), T[3].A.B.up(8), T[7].A.B.up(8),
        T[7].A.rate(1), T[7].C.at(1), T[3].A.rate(7), T[3].C.at(9)])

    # the handle of a child Space
    fresh_tree(1)
    h = T[4]
    a, b, c, e = h.A, h.A.B, h.C, h.E
    step('child handle, what it gives', lambda: [
        [type(x).__name__ for x in (h, a, b, c, e)],
        h.A is a, type(h.A) is type(a), a._parent is h,
        b._parent._parent is h, a._space is a, b._space is b,
        a.i, b.i, c.i, e.i, a._name, b._name, c._name, e._name,
        a._model is model, a.log is model.log, a.np is not None,
        sorted(a._cells), a._cells['val'](), a._cells['rate'](2),
        a._cells['val'].__self__ is a, a.val(), a.rate(t=3), b.up(2),
        c.at(3), c.tag('q'), list(e._cells),
        hasattr(a, 'nosuch'), getattr(a, 'nosuch', 5),
        # a Reference to a Space of the same ItemSpace is the object
        type(c.a).__name__, c.a.val()])
    step('child handle, no such attribute', lambda: a.nosuch)
    step('child handle, wrong arguments', lambda: [
        outcome(lambda: a.val(1)), outcome(lambda: a.rate())])
    step('child handle, not an ItemSpace', lambda: [
        callable(a), outcome(lambda: a[5]), outcome(lambda: a(5)),
        outcome(lambda: a.__getitem__), hasattr(a, '__dict__')])
    step('child handle, no assignment', lambda: [
        outcome(lambda: setattr(a, name, 1))
        for name in ('i', 'np', 'another', 'val', 'B', '_parent', '_space')])
    twin = copy.copy(a)
    step('child handle, a copy', lambda: [
        twin is a, type(twin) is type(a), twin.val(), twin.i,
        twin._parent is h])
    T[5]
    step('child handle, discarded', lambda: [
        outcome(call) for call in (
            a.val, lambda: a.rate(1), lambda: a.raw(1), lambda: a.i,
            lambda: a.np, lambda: a._name, lambda: a._space,
            lambda: a._parent, lambda: a._cells, lambda: a.B,
            lambda: hasattr(a, 'i'), lambda: getattr(a, 'i', 0),
            lambda: hasattr(a, 'val'), b.val, lambda: b.up(1),
            lambda: b._parent, lambda: c.at(1), lambda: c.a, lambda: e.i,
            twin.val, lambda: h.A, lambda: h.C, lambda: h.E)])
    step('child handle, the next one works', lambda: [
        T[5].A.i, T[5].A.val(), T[5].A.B.val(), T[5].C.at(2)])

    # a Cells of a child Space that is called through its handle marks the
    # ItemSpace as in use
    fresh_tree(1)
    step('tree, in use by the cap', lambda: [
        outcome(T[1].A.next_val), T[1].A.val(), outcome(T[1].A.next_val),
        T[2].A.val(), model.log[:]])
    fresh_tree(2)
    step('tree, the mark', lambda: [
        T[1].A.marked(), T[1].A.up(), T[1].A.marked(),
        outcome(T[1].A.fails), T[1].A.marked(), T[1].A.next_val(),
        T[1].A.val(), T[2].A.val(), T[2].A.B.val()])

    # _mx_clear_items() discards the trees that the thread holds
    fresh_tree(3)
    kept = [T[key].A for key in (1, 2, 3)]
    step('tree, clear', lambda: [
        [k.val() for k in kept], T._mx_clear_items(),
        [outcome(k.val) for k in kept], [outcome(lambda: k.B) for k in kept],
        T[3].A.val(), T[1].A.val(), outcome(lambda: T[2].A.val()),
        model.log[:]])

    # a capped Space in a module of its own with a child Space, and the
    # child Space of a locked Space, which has no cap code
    item._mx_clear_items()
    item._mx_set_item_cap(1)
    step('Item.Part', lambda: [
        type(item[6].Part).__name__, item[6].Part.val(), item[8].Part.val(),
        item[8].Part.n, outcome(lambda: item[6]),
        item[8].Part._parent is item[8], item[8].Part._name])
    step('L.M', lambda: [
        type(locked[3].M).__name__, locked[3].M.val(),
        locked[3].M is locked[3].M, locked[3].M._parent is locked[3]])

    # random steps with every child handle kept
    for cap in (1, 2, 4):
        fresh_tree(cap, order=False)
        rng = random.Random(100 + cap)
        handles, trace = [], []
        for _ in range(800):
            kind = rng.random()
            if kind < 0.6:
                key = rng.randrange(8)
                t = T[key]
                a = t.A
                handles.append((key, a, a.B, t.C))
                trace.append((a.i, a.val(), a.rate(key % 4), a.tag('k'),
                              a.B.val(), t.C.at(2)))
            elif kind < 0.64:
                T._mx_clear_items()
                trace.append('cleared')
            elif handles:
                key, a, b, c = rng.choice(handles[-3 * cap:])
                got = outcome(lambda: (a.i, a.val(), b.up(1), c.tag('t')))
                trace.append(got if isinstance(got, str) else (key, got))
        step('tree, random steps under %d' % cap, lambda: trace)

    # threads: each has its own trees, and the handles of their child Spaces
    def tree_chunk(k):
        total, kept = 0.0, []
        for i in range(k * CHUNK, (k + 1) * CHUNK):
            t = T[i]
            a = t.A
            kept.append(a)
            total += t.total() + a.rate(3) + a.B.up(2) + t.C.at(1)
            total += a.next_val() + len(a.tag('t')) + len(t.C.tag('t'))
        answers = [not isinstance(outcome(a.val), str) for a in kept]
        return total, answers

    for cap in (2, 3):
        fresh_tree(cap)
        mine = T[1000].A
        with ThreadPoolExecutor(N_THREADS) as pool:
            futures = [pool.submit(tree_chunk, k)
                       for k in range(N_POINTS // CHUNK)]
            results = [future.result(timeout=120) for future in futures]
        step('tree, threads under %d' % cap, lambda: [
            results, mine.val(), T[1000].A.B.val()])
    fresh_tree()
    step('tree, cap taken off', lambda: [
        type(T[1].A).__name__, T[1].A.val(), T[1].A is T[1].A])

    # -- a cap that is taken off: the ItemSpace itself again
    fresh()
    step('cap taken off', lambda: [
        type(P[1]).__name__, P[1].val(), P[1] is P[1]])
    return steps


def same(a, b):
    """Whether two outcomes are the same, floats to a relative 1e-12."""
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


if __name__ == "__main__":
    expected = scenario(ItemCap_nomx)
    got = scenario(ItemCap_nomx_cy)

    ok = len(expected) == len(got)
    for (label, want), (label_cy, have) in zip(expected, got):
        if label != label_cy or not same(want, have):
            ok = False
            print('%s differs\n  exported: %.600r\n  compiled: %.600r'
                  % (label, want, have))
    # the scenario itself: that the cap was at work in it
    outcomes = dict(expected)
    checks = [
        outcomes['cap 1, held'][:11] == [
            'ItemDiscardedError: P[%d] is discarded: it was obtained before '
            'the cap or _mx_clear_items() discarded it, and can no longer '
            'be used' % key for key in range(11)],
        outcomes['cap 1, held'][11] == 110,
        outcomes['in use, by the cap'][0] == (
            'ItemInUseError: P[1] would be discarded to make room for P[2] '
            'while it is being calculated: the cap is 1'),
        outcomes['no cap, the ItemSpace itself'][0] == '_c_P',
        outcomes['cap 3, values'][0][1] == '_h_P',
        outcomes['locked, as today'][0] == '_c_L',
        outcomes['S, a cap of 2'][:2] == ['_h_S', ['aa', 'bb', 'cc', 'dd']],
        outcomes['S, a cap of 2'][2][:2] == [
            "ItemDiscardedError: S['%s'] is discarded: it was obtained "
            "before the cap or _mx_clear_items() discarded it, and can no "
            "longer be used" % key for key in 'ab'],
        outcomes['S, a cap of 2'][2][2:] == ['cc', 'dd'],
        outcomes['S, downwards'][0] == [
            'mm', 'kk', 'ff',
            "ItemDiscardedError: S['m'] is discarded or was skipped: this "
            "thread has moved on to ['f']", 'ee'],
        outcomes['S, in use'][0] == (
            "ItemInUseError: S['x'] would be discarded to make room for "
            "S['x~'] while it is being calculated: the cap is 1"),
        # the tree: objects without a cap, and a handle for every Space of
        # it under one
        outcomes['tree, no cap, the objects'] == [
            '_c_T', '_c_A', '_c_B', '_c_C', '_c_E', True, True, True],
        outcomes['child handle, what it gives'][0] == [
            '_h_T', '_h_A', '_h_B', '_h_C', '_h_E'],
        outcomes['child handle, what it gives'][1:6] == [
            False, True, True, True, True],
        outcomes['child handle, what it gives'][-2:] == ['_c_A', 5],
        # whatever a child handle is asked once its ItemSpace is
        # discarded, but for a method of its own class, which is found
        set(outcomes['child handle, discarded']) == {
            'ItemDiscardedError: T[4] is discarded: it was obtained before '
            'the cap or _mx_clear_items() discarded it, and can no longer '
            'be used', True},
        outcomes['child handle, discarded'].count(True) == 1,
        outcomes['tree, in use by the cap'][0] == (
            'ItemInUseError: T[1] would be discarded to make room for T[2] '
            'while it is being calculated: the cap is 1'),
        outcomes['tree, the mark'][:3] == [True, 8, True],
        outcomes['Item.Part'][:3] == ['_h_Part', 12, 16],
        outcomes['L.M'][0] == '_c_M',
    ]
    if not all(checks):
        ok = False
        print('the scenario is not what it was written for:', checks)

    # what only the compiled package has: the record of a thread is an
    # object of an extension class, whose dict is a C field, and the dict
    # of a Space is not reached from a script, as without the cap code
    record = importlib.import_module('ItemCap_nomx_cy._mx_sys').ThreadItems()
    try:
        record.held = [1]
        typed = False
    except TypeError:
        typed = True
    compiled = [
        not hasattr(record, '__dict__'), record.held == {}, record.way == 0,
        typed,
        hasattr(ItemCap_nomx.ItemCap.P, '_mx_itemspaces'),
        not hasattr(ItemCap_nomx_cy.ItemCap.P, '_mx_itemspaces'),
    ]

    # the handle is an object of an extension class too.  A script reads
    # its object, and whether the object is in use, and sets neither.
    # The generations and the key are for the compiled code only
    def refused(call):
        try:
            call()
        except AttributeError:
            return True
        return False

    for package, is_compiled in ((ItemCap_nomx, False), (ItemCap_nomx_cy, True)):
        space = package.ItemCap.P
        space._mx_clear_items()
        space._mx_set_item_cap(1)
        handle = space[1]
        root = handle._mx_root
        compiled += [
            type(handle).__name__ == '_h_P', type(root).__name__ == '_c_P',
            root._mx_in_use is False, handle.val() == 10,
            refused(lambda: setattr(root, '_mx_in_use', True)) is is_compiled,
            refused(lambda: setattr(handle, '_mx_root', root)) is is_compiled,
            refused(lambda: root._mx_gen) is is_compiled,
            refused(lambda: handle._mx_gen) is is_compiled,
            refused(lambda: handle._mx_key) is is_compiled,
        ]
        if not is_compiled:
            root._mx_in_use = False     # the exported model took the mark
        space._mx_clear_items()
        space._mx_set_item_cap(None)
    # the handle of a child Space is an object of an extension class as
    # well.  A script reads the object of its Space and that of the
    # ItemSpace, and sets neither; the handle above and the generation are
    # for the compiled code only
    for package, is_compiled in ((ItemCap_nomx, False), (ItemCap_nomx_cy, True)):
        space = package.ItemCap.T
        space._mx_clear_items()
        space._mx_set_item_cap(1)
        handle = space[1]
        child, below = handle.A, handle.A.B
        compiled += [
            type(child).__name__ == '_h_A', type(below).__name__ == '_h_B',
            not hasattr(child, '__dict__'),
            type(child._mx_space).__name__ == '_c_A',
            type(below._mx_space).__name__ == '_c_B',
            child._mx_root is handle._mx_root,
            below._mx_root is handle._mx_root,
            child._mx_space is handle._mx_root.A, child.val() == 2,
            refused(lambda: child._mx_gen) is is_compiled,
            refused(lambda: child._mx_up) is is_compiled,
            refused(lambda: setattr(below, '_mx_space', None)) is is_compiled,
            refused(lambda: setattr(below, '_mx_root', None)) is is_compiled,
        ]
        space._mx_clear_items()
        space._mx_set_item_cap(None)
    if not all(compiled):
        ok = False
        print('the compiled package is not as expected:', compiled)
    if not gil_before and gil_after:
        ok = False
        print('importing the compiled package re-enabled the GIL')
    print('gil enabled:', gil_after, '| steps:', len(expected), '| ok:', ok)
    sys.exit(not int(ok))
