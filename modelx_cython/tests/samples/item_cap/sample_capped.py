from ItemCap_nomx import ItemCap as m

# The run of sample.py under caps.  A Space then keeps its ItemSpaces for
# the thread, not in its dictionary, and mx2cy has to find their arguments
# there.
m.P._mx_set_item_cap(3)
m.Q._mx_set_item_cap(3)
m.Box.Item._mx_set_item_cap(1)
m.Empty._mx_set_item_cap(1)
m.S._mx_set_item_cap(2)

for i in range(1, 6):
    p = m.P[i]
    p.val(); p.ratio(); p.label(); p.series(); p.curve(); p.weights()
    for t in range(6):
        p.at(t); p.flag(t)
    for t in range(4):
        p.weighted(t)
    p.pv(0)
    p.both(2); p.both(2, 3)
    p.tag("a"); p.pair(2); p.raw(4)
    p.next_val(); p.chain(2); p.own(); p.marked()

m.Q[1].val(); m.Q[2, 3].val(); m.Q[1].far()
m.Box.Item[4].val()
m.Empty[1]
m.S['a'].val(); m.S['a'].after(); m.S['b'].val()
m.L[3].val()
