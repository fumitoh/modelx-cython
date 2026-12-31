from ItemCap_nomx import ItemCap as m

# No cap is set here: the sample is for the types.  sample_capped.py is
# the same run under caps.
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
