from ItemCap_nomx import ItemCap as m

# The run of sample.py under caps.  A Space then keeps its ItemSpaces for
# the thread, not in its dictionary, and mx2cy has to find their arguments
# there.
m.P._mx_set_item_cap(3)
m.Q._mx_set_item_cap(3)
m.Box.Item._mx_set_item_cap(1)
m.Empty._mx_set_item_cap(1)
m.S._mx_set_item_cap(2)
m.T._mx_set_item_cap(5)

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

# the tree: through the ItemSpace, which is a handle under a cap, and so
# are its child Spaces then
for i in range(1, 5):
    t = m.T[i]
    t.val(); t.total()
    a = t.A
    a.val(); a.label(); a.curve(); a.tag("a"); a.raw(3); a.up(); a.marked()
    for u in range(5):
        a.rate(u); a.count(u)
    a.B.val(); a.B.up(2)
    t.C.at(2); t.C.tag("a")
    t.E
m.T[1].A.next_val()
m.Box.Item[4].Part.val()
m.L[3].M.val()
