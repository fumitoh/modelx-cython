"""Run the compiled BasicTerm_SC without a cap and under caps of 1 and 10.

For a BasicTerm_SC that modelx exported with the cap code.  Exit status 0
when, in each of the three runs, every model point has the value that the
exported model gives without a cap, and under a cap:

* ``Projection[i]`` is a handle, and what was kept of a model point that
  the cap has discarded raises instead of answering for the model point
  that has its object now;
* a model point that was discarded is not calculated again without notice.
"""
import math
import sys

from BasicTerm_SC_nomx import BasicTerm_SC as nomx_model
from BasicTerm_SC_nomx._mx_sys import ItemDiscardedError as NomxDiscarded
from BasicTerm_SC_nomx_cy import BasicTerm_SC as cy_model
from BasicTerm_SC_nomx_cy._mx_sys import ItemDiscardedError

N_POINTS = 200


def raises(call):
    try:
        call()
    except ItemDiscardedError as error:
        return str(error)
    return None


if __name__ == "__main__":
    plain = nomx_model.Projection
    expected = [plain[i].pv_net_cf() for i in range(1, N_POINTS + 1)]

    ok = True
    proj = cy_model.Projection
    for cap in (None, 1, 10):
        proj._mx_clear_items()
        proj._mx_set_item_cap(cap)
        # each model point once and in order, as a run under a cap asks
        # for them.  What the Space returned for each is kept
        handles, values = [], []
        for i in range(1, N_POINTS + 1):
            handles.append(proj[i])
            values.append(handles[-1].pv_net_cf())
        if not all(math.isclose(a, b, rel_tol=1e-11)
                   for a, b in zip(values, expected)):
            print('cap %s: values differ' % cap); ok = False
        kind = type(proj[N_POINTS]).__name__
        if cap is None:
            if kind != '_c_Projection':
                print('no cap: Projection[i] is a', kind); ok = False
            if not math.isclose(
                    handles[0].pv_net_cf(), expected[0], rel_tol=1e-11):
                print('no cap: a model point that was kept differs')
                ok = False
        else:
            if kind != '_h_Projection':
                print('cap %d: Projection[i] is a' % cap, kind); ok = False
            stale = raises(handles[0].pv_net_cf)
            if stale is None or not stale.startswith(
                    'Projection[1] is discarded: '):
                print('cap %d: a discarded model point answered' % cap, stale)
                ok = False
            back = raises(lambda: proj[1])
            if back != ('Projection[1] is discarded or was skipped: this '
                        'thread has moved on to [%d]' % N_POINTS):
                print('cap %d: a discarded model point was calculated again'
                      % cap, back)
                ok = False
        print('cap %s: Projection[i] is a %s' % (cap, kind))

    # the two errors are those of the compiled package, as LookupErrors
    if (ItemDiscardedError is NomxDiscarded
            or not issubclass(ItemDiscardedError, LookupError)):
        print('the error class is not the one of the package'); ok = False
    print('ok:', ok)
    sys.exit(not int(ok))
