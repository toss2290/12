"""Bool Anchor, live (Ryuu, 2026-11-02: "make these edges run from the middle of the edges, not from the corners.
Because the corners are the problem" ... "Anchor could be for both ... live and not live ... So one toggle"): MW Clean
Corners builds a flat face split round its cuts again, each cut joined by connectors from the middles of its sides
(bridges.py plans them since VERSION 7, every region; _anchor_group's one line through a one-hole region's middle
takes only a region it doesn't; Apply and Clean Mesh write these same lines in, ot._bake_anchor). The connectors' ends are new verts
where they fall mid-edge; _insert_group builds the regions' faces and puts the new verts into every other face along
their edges (the pocket's walls, the part's sides), so nothing opens, in one go: corners.build's own (v3) pass runs
after only where some region got none."""
from . import corners as cc

_CLEAN_ANGLE = 0.0008726646259971648   # ot._CLEAN_ANGLE (0.05 deg): a point turning less is in line with its sides
_CORNER = 0.3490658503988659           # 20 deg: a sharper turn is a corner, no line ends on it
_SQUARE = 0.02                         # |cos| under which a line meets an edge square (~1.1 deg)
_ROUND_TURN = 0.7853981633974483       # a ring turns gentler than 45 deg at every one of its 12+ points
_BIG = cc._BIG
_BIGI = cc._BIGI
# the line's four ends: 0 / 1 on the hole (+ / - along the axis), 2 / 3 on the outline, 2 out from 0 and 3 from 1
_ENDS = range(4)
_RF = 512   # a region's faces' fill groups in _insert_group: nf + _RF x region + its face (bridges: up to _RF a face)


def _offset(T, k):
    o = T.node('GeometryNodeOffsetPointInCurve')
    T.put(o.inputs['Point Index'], T.index())
    o.inputs['Offset'].default_value = k
    return o.outputs['Point Index']


def _cz(T, a, b):
    '''The z of a x b: the 2D cross product in the layout plane.'''
    return T.sep(T.vmath('CROSS_PRODUCT', a, b))[2]


def _clamp01(T, x):
    nd = T.node('ShaderNodeMath', operation='ADD', use_clamp=True)
    T.put(nd.inputs[0], x)
    nd.inputs[1].default_value = 0.0
    return nd.outputs[0]


def _lerp(T, a, b, s):
    return T.vmath('ADD', a, T.vmath('SCALE', T.vmath('SUBTRACT', b, a), scale=s))


def _curve_fields(T):
    cop = T.node('GeometryNodeCurveOfPoint')
    T.put(cop.inputs['Point Index'], T.index())
    return cop.outputs['Curve Index'], cop.outputs['Index in Curve']


def _point_of(T, curve, k):
    '''The index of curve `curve`'s k-th point, and how many points it has.'''
    poc = T.node('GeometryNodePointsOfCurve')
    T.put(poc.inputs['Curve Index'], curve)
    T.put(poc.inputs['Sort Index'], k)
    return poc.outputs['Point Index'], poc.outputs['Total']


def _iswitch(T, dtype, i, values):
    nd = T.node('GeometryNodeIndexSwitch', data_type=dtype)
    while len(nd.index_switch_items) < len(values):
        nd.index_switch_items.new()
    T.put(nd.inputs['Index'], i)
    for k, v in enumerate(values):
        T.put(nd.inputs[k + 1], v)
    return nd.outputs[0]


def _vx(T, v):
    '''(-v.y, v.x, 0): v turned a quarter round z.'''
    c = T.sep(v)
    return T.xyz(T.math('MULTIPLY', c[1], -1.0), c[0], 0.0)


def _host(T, G, r, pre, j, s_name, eps, round_, a, hit):
    '''Where a line meets an outline — segment j (its start point's index: a field the same on all the region's
       points), at hit (layout) — stored on G as end r: on a vert there when within eps of one, a ring's own vert when the outline is round and it fell off one (ring_vert: the nearer end of its side,
       a tie the one left of the axis a), else mid-edge. Under {pre}{name}{r}: e (on an edge), s (along it),
       p the 3D place, va / vb the input verts: the vert's, or the segment's ends), place (layout), tan (the
       outline's way there), cor (a corner vert). What feeds several stores is stored once and read back (a field
       feeding seven stores ran seven times over); what is cheap is worked out where it's used.'''
    A = T.attr

    def n(nm):
        return F'{pre}{nm}{r}'

    def o(nm):
        '''(What the step reads past the plan: kept, the plan's working attributes dropped.)'''
        return F'.mwe_{nm}{r}'
    G = T.store(G, n('_sj'), _clamp01(T, T.at(A(s_name, 'FLOAT'), j, 'FLOAT', 'POINT')), 'FLOAT', 'POINT')
    G = T.store(G, n('_jn'), T.at(A('.mwac_nx', 'INT'), j, 'INT', 'POINT'), 'INT', 'POINT')
    sjA, jnA = A(n('_sj'), 'FLOAT'), A(n('_jn'), 'INT')
    lj = T.at(A('.mwac_len', 'FLOAT'), j, 'FLOAT', 'POINT')

    def near_ends():
        na = T.cmp('LESS_EQUAL', T.math('MULTIPLY', sjA, lj), eps)
        nb = T.cmp('LESS_EQUAL', T.math('MULTIPLY', T.math('SUBTRACT', 1.0, sjA), lj), eps)
        return T.b_or(na, nb), T.switch('INT', na, jnA, j)
    vtx, vk = near_ends()
    G = T.store(G, n('_ring'), T.b_and(round_, T.b_or(T.b_not(vtx), T.b_not(
        T.at(A('.mwac_turn', 'BOOLEAN'), vk, 'BOOLEAN', 'POINT')))), 'BOOLEAN', 'POINT')
    ringA = A(n('_ring'), 'BOOLEAN')
    lay = A('.mwcc_lay', 'FLOAT_VECTOR')
    pa = T.at(lay, j, 'FLOAT_VECTOR', 'POINT')
    pb = T.at(lay, jnA, 'FLOAT_VECTOR', 'POINT')
    da = T.vmath('DISTANCE', hit, pa)
    db = T.vmath('DISTANCE', hit, pb)
    ab = T.sep(T.vmath('SUBTRACT', pa, pb))
    ac = T.sep(a)
    left = T.cmp('GREATER_THAN', T.math('ADD', T.math('MULTIPLY', ab[0], T.math('MULTIPLY', ac[1], -1.0)),
                                         T.math('MULTIPLY', ab[1], ac[0])), 0.0)
    rk = T.switch('INT', T.cmp('GREATER_THAN', T.math('ABSOLUTE', T.math('SUBTRACT', da, db)),
                               T.math('MULTIPLY', eps, 2.0)),
                  T.switch('INT', left, jnA, j), T.switch('INT', T.cmp('LESS_THAN', da, db), jnA, j))
    vtx, vk = near_ends()
    G = T.store(G, n('_hv'), T.switch('INT', ringA, vk, rk), 'INT', 'POINT')
    vtx, _vk = near_ends()
    G = T.store(G, o('e'), T.b_not(T.b_or(vtx, ringA)), 'BOOLEAN', 'POINT')
    hvA, eA = A(n('_hv'), 'INT'), A(o('e'), 'BOOLEAN')
    G = T.store(G, o('s'), T.switch('FLOAT', eA, 0.0, sjA), 'FLOAT', 'POINT')
    G = T.store(G, n('cor'), T.b_and(T.b_not(eA), T.at(A('.mwac_cor', 'BOOLEAN'), hvA, 'BOOLEAN', 'POINT')),
                'BOOLEAN', 'POINT')
    G = T.store(G, n('place'), T.switch('VECTOR', eA, T.at(lay, hvA, 'FLOAT_VECTOR', 'POINT'), hit),
                'FLOAT_VECTOR', 'POINT')
    p3 = A('.mwcc_p', 'FLOAT_VECTOR')
    G = T.store(G, o('p'), T.switch('VECTOR', eA, T.at(p3, hvA, 'FLOAT_VECTOR', 'POINT'),
                                    _lerp(T, T.at(p3, j, 'FLOAT_VECTOR', 'POINT'), T.at(p3, jnA, 'FLOAT_VECTOR', 'POINT'),
                                          sjA)), 'FLOAT_VECTOR', 'POINT')
    dn, din = A('.mwac_dn', 'FLOAT_VECTOR'), A('.mwac_din', 'FLOAT_VECTOR')
    G = T.store(G, n('tan'), T.switch('VECTOR', eA,
                                      T.vmath('NORMALIZE', T.vmath('ADD', T.at(din, hvA, 'FLOAT_VECTOR', 'POINT'),
                                                                   T.at(dn, hvA, 'FLOAT_VECTOR', 'POINT'))),
                                      T.at(dn, j, 'FLOAT_VECTOR', 'POINT')), 'FLOAT_VECTOR', 'POINT')
    ovi = A('.mwcc_ovi', 'INT')
    G = T.store(G, o('va'), T.at(ovi, T.switch('INT', eA, hvA, j), 'INT', 'POINT'), 'INT', 'POINT')
    G = T.store(G, o('vb'), T.at(ovi, jnA, 'INT', 'POINT'), 'INT', 'POINT')
    return G


def _cand_group():
    '''The candidate lines, every region's tried along every axis at once: the outlines come in one copy per axis
       (.mwac_ax, .mwac_en: that copy's axis and whether it is tried; .mwac_gk: its region and axis, the group of every
       reduction here). Each copy's line through the hole's middle along its axis, its ends found on the outlines in
       stages (each stage stored, its reductions run once), and how good it is: .mwacx_ok (valid), .mwacx_bent (bent
       ends), .mwacx_l (its two connectors' length).'''
    ng = cc._sub('anchor line')
    s = ng.interface
    s.new_socket('Curve', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Curve', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    G = gin.outputs['Curve']
    A = T.attr
    a = A('.mwac_ax', 'FLOAT_VECTOR')
    lay = A('.mwcc_lay', 'FLOAT_VECTOR')
    d = A('.mwac_d', 'FLOAT_VECTOR')
    outer = A('.mwcc_outer', 'BOOLEAN')
    gk = A('.mwac_gk', 'INT')
    eps = A('.mwe_eps', 'FLOAT')
    neps = T.math('MULTIPLY', eps, -1.0)
    tie = T.math('MULTIPLY', eps, 1e-3)

    def crossing(G, tag, origin, axis, which):
        '''Stored: t (along axis from origin), s (along the segment) and whether `which` outline's segment there is
           crossed at all. (Names of their own: .mwacx_tf0 is the region's nearest crossing, stored after — one name
           for both read the nearest back as every segment's t, and the far end took the first segment crossed.)'''
        den = _cz(T, axis, d)
        w = T.vmath('SUBTRACT', lay, origin)
        G = T.store(G, F'.mwacx_ct{tag}', T.math('DIVIDE', _cz(T, w, d), den), 'FLOAT', 'POINT')
        G = T.store(G, F'.mwacx_cs{tag}', T.math('DIVIDE', _cz(T, w, axis), den), 'FLOAT', 'POINT')
        s_ = A(F'.mwacx_cs{tag}', 'FLOAT')
        G = T.store(G, F'.mwacx_cx{tag}', T.b_and(which, T.cmp('GREATER_EQUAL', T.math('ABSOLUTE', den), 1e-12),
                                                  T.cmp('GREATER_EQUAL', s_, -1e-7), T.cmp('LESS_EQUAL', s_, 1.0 + 1e-7)),
                    'BOOLEAN', 'POINT')
        return G, A(F'.mwacx_ct{tag}', 'FLOAT'), A(F'.mwacx_cx{tag}', 'BOOLEAN')

    # ── 1. the line through the hole's middle: where it leaves the hole each way (the farthest crossing each side) ──
    c = A('.mwac_c', 'FLOAT_VECTOR')
    G, t, hit = crossing(G, 'h', c, a, T.b_not(outer))
    plus = T.b_and(hit, T.cmp('GREATER_THAN', t, eps))
    minus = T.b_and(hit, T.cmp('LESS_THAN', t, neps))
    G = T.store(G, '.mwacx_t0', T.minmax(T.switch('FLOAT', plus, -_BIG, t), gk, 'FLOAT', 'POINT', 'Max'), 'FLOAT', 'POINT')
    G = T.store(G, '.mwacx_t1', T.minmax(T.switch('FLOAT', minus, _BIG, t), gk, 'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    tp_a, tm_a = A('.mwacx_t0', 'FLOAT'), A('.mwacx_t1', 'FLOAT')
    G = T.store(G, '.mwacx_j0', T.minmax(T.switch('INT', T.b_and(plus, T.cmp('GREATER_EQUAL', t, T.math(
        'SUBTRACT', tp_a, tie))), -1, T.index()), gk, 'INT', 'POINT', 'Max'), 'INT', 'POINT')
    G = T.store(G, '.mwacx_j1', T.minmax(T.switch('INT', T.b_and(minus, T.cmp('LESS_EQUAL', t, T.math(
        'ADD', tm_a, tie))), -1, T.index()), gk, 'INT', 'POINT', 'Max'), 'INT', 'POINT')

    # ── 2. each hole end: a vert, a ring's vert or mid-side (never on a corner unless the hole is round) ──
    rh = A('.mwac_rh', 'BOOLEAN')
    ro = A('.mwac_ro', 'BOOLEAN')
    for r in (0, 1):
        tt = A(F'.mwacx_t{r}', 'FLOAT')
        G = _host(T, G, r, '.mwacx_', A(F'.mwacx_j{r}', 'INT'), '.mwacx_csh', eps, rh, a,
                  T.vmath('ADD', c, T.vmath('SCALE', a, scale=tt)))

    # ── 3. out from each hole end, away from the hole along the axis: the first crossing of the outer outline ──
    for r, sign in ((0, 1.0), (1, -1.0)):
        o = A(F'.mwacx_place{r}', 'FLOAT_VECTOR')
        G, t2, hit2 = crossing(G, F'f{r}', o, T.vmath('SCALE', a, scale=sign), outer)
        hit2 = T.b_and(hit2, T.cmp('GREATER_THAN', t2, eps))
        G = T.store(G, F'.mwacx_tf{r}', T.minmax(T.switch('FLOAT', hit2, _BIG, t2), gk, 'FLOAT', 'POINT', 'Min'),
                    'FLOAT', 'POINT')
        tf_a = A(F'.mwacx_tf{r}', 'FLOAT')
        G = T.store(G, F'.mwacx_jf{r}', T.minmax(T.switch('INT', T.b_and(hit2, T.cmp('LESS_EQUAL', t2, T.math(
            'ADD', tf_a, tie))), _BIGI, T.index()), gk, 'INT', 'POINT', 'Min'), 'INT', 'POINT')

    # ── 4. each outer end: a vert, a ring's vert (a round outline) or mid-side ──
    for r, sign in ((0, 1.0), (1, -1.0)):
        o = A(F'.mwacx_place{r}', 'FLOAT_VECTOR')
        G = _host(T, G, r + 2, '.mwacx_', A(F'.mwacx_jf{r}', 'INT'), F'.mwacx_csf{r}', eps, ro, a,
                  T.vmath('ADD', o, T.vmath('SCALE', T.vmath('SCALE', a, scale=sign), scale=A(F'.mwacx_tf{r}', 'FLOAT'))))

    # ── 5. how good: valid (both ways out of the hole, neither end on a corner of it, both reaching the outline),
    # its bent ends (an end not square to its edge, a ring's vert off the line), its length ──
    def bent_end(r, round_):
        return T.switch('INT', T.b_and(T.b_not(round_), T.cmp('GREATER_EQUAL', T.math('ABSOLUTE', T.vmath(
            'DOT_PRODUCT', A(F'.mwacx_tan{r}', 'FLOAT_VECTOR'), a)), _SQUARE)), 0, 1)

    def length(r):
        return T.vmath('DISTANCE', A(F'.mwacx_place{r + 2}', 'FLOAT_VECTOR'), A(F'.mwacx_place{r}', 'FLOAT_VECTOR'))

    def off_axis(r):
        ln = length(r)
        q = T.vmath('SUBTRACT', A(F'.mwacx_place{r + 2}', 'FLOAT_VECTOR'), A(F'.mwacx_place{r}', 'FLOAT_VECTOR'))
        return T.switch('INT', T.b_and(T.cmp('GREATER_THAN', ln, eps), T.cmp('GREATER_EQUAL', T.math(
            'DIVIDE', T.math('ABSOLUTE', _cz(T, q, a)), ln), _SQUARE)), 0, 1)
    G = T.store(G, '.mwacx_ok', T.b_and(
        A('.mwac_en', 'BOOLEAN'), T.cmp('GREATER_THAN', A('.mwacx_t0', 'FLOAT'), eps),
        T.cmp('LESS_THAN', A('.mwacx_t1', 'FLOAT'), neps),
        T.b_not(T.b_and(A('.mwacx_cor0', 'BOOLEAN'), T.b_not(rh))),
        T.b_not(T.b_and(A('.mwacx_cor1', 'BOOLEAN'), T.b_not(rh))),
        T.cmp('LESS_THAN', A('.mwacx_tf0', 'FLOAT'), _BIG * 0.5),
        T.cmp('LESS_THAN', A('.mwacx_tf1', 'FLOAT'), _BIG * 0.5)), 'BOOLEAN', 'POINT')
    G = T.store(G, '.mwacx_bent', T.imath('ADD', T.imath('ADD', T.imath('ADD', bent_end(0, rh), bent_end(1, rh)),
                                                         T.imath('ADD', bent_end(2, ro), bent_end(3, ro))),
                                          T.imath('ADD', off_axis(0), off_axis(1))), 'INT', 'POINT')
    G = T.store(G, '.mwacx_l', T.math('ADD', length(0), length(1)), 'FLOAT', 'POINT')
    T.put(gout.inputs[0], G)
    return ng


def _anchor_group():
    '''Each one-hole region's line, on the outlines C of corners.build's sections C/D (their layout and attributes):
       out, the outlines of the regions that got one, with (.mwacx_*) per end r — 0 / 1 on the hole, 2 / 3 out on
       the outline — e on an edge, s along it, p its 3D place, va / vb the input verts. Tried along the outline's
       longest side and square to it, and along the hole's and square to it where those differ (a cut drawn square to
       its face has the same two; never a round hole's) — all four at once on a copy each (_cand_group); kept: valid,
       then fewer bent ends, then clearly shorter, a near tie the earlier axis.'''
    ng = cc._sub('anchor')
    s = ng.interface
    s.new_socket('Curve', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Curve', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    C = gin.outputs['Curve']
    lay = T.attr('.mwcc_lay', 'FLOAT_VECTOR')
    C = T.store(C, '.mwac_nx', _offset(T, 1), 'INT', 'POINT')
    layn = T.at(lay, T.attr('.mwac_nx', 'INT'), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwac_d', T.vmath('SUBTRACT', layn, lay), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwac_dr', T.vmath('SUBTRACT', lay, T.at(lay, _offset(T, -1), 'FLOAT_VECTOR', 'POINT')),
                'FLOAT_VECTOR', 'POINT')
    d, dinr = T.attr('.mwac_d', 'FLOAT_VECTOR'), T.attr('.mwac_dr', 'FLOAT_VECTOR')
    C = T.store(C, '.mwac_len', T.vmath('LENGTH', d), 'FLOAT', 'POINT')
    C = T.store(C, '.mwac_dn', T.vmath('NORMALIZE', d), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwac_din', T.vmath('NORMALIZE', dinr), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwac_ang', T.math('ABSOLUTE', T.math('ARCTAN2', _cz(T, dinr, d), T.vmath('DOT_PRODUCT', dinr, d))),
                'FLOAT', 'POINT')
    ang_a = T.attr('.mwac_ang', 'FLOAT')
    C = T.store(C, '.mwac_turn', T.cmp('GREATER_THAN', ang_a, _CLEAN_ANGLE), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwac_cor', T.cmp('GREATER_THAN', ang_a, _CORNER), 'BOOLEAN', 'POINT')
    # sides: the runs between turning points (an in-line point — a line split there — doesn't break one)
    ci, kin = _curve_fields(T)
    turn = T.attr('.mwac_turn', 'BOOLEAN')
    tf = T.switch('INT', turn, 0, 1)
    C = T.store(C, '.mwac_pre', T.acc(tf, ci, 'INT', 'POINT', 'Leading'), 'INT', 'POINT')
    C = T.store(C, '.mwac_nt', T.acc(tf, ci, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    pre, nt = T.attr('.mwac_pre', 'INT'), T.attr('.mwac_nt', 'INT')
    side = T.switch('INT', T.cmp('GREATER_THAN', pre, 0, 'INT'), nt, pre)
    skey = T.imath('ADD', T.imath('MULTIPLY', ci, 65536), side)
    C = T.store(C, '.mwac_sl', T.acc(T.attr('.mwac_len', 'FLOAT'), skey, 'FLOAT', 'POINT', 'Total'), 'FLOAT', 'POINT')
    sl = T.attr('.mwac_sl', 'FLOAT')
    C = T.store(C, '.mwac_smax', T.minmax(T.switch('FLOAT', turn, 0.0, sl), ci, 'FLOAT', 'POINT', 'Max'), 'FLOAT', 'POINT')
    smax = T.attr('.mwac_smax', 'FLOAT')
    smin = T.minmax(T.switch('FLOAT', turn, _BIG, sl), ci, 'FLOAT', 'POINT', 'Min')
    amax = T.minmax(T.switch('FLOAT', turn, 0.0, ang_a), ci, 'FLOAT', 'POINT', 'Max')
    # a ring: 12+ turning points, every turn under 45 deg, its sides near one length (a box with rounded corners has
    # long straight sides and is none)
    C = T.store(C, '.mwac_rnd', T.b_and(T.cmp('GREATER_EQUAL', nt, 12, 'INT'), T.cmp('LESS_THAN', amax, _ROUND_TURN),
                                        T.cmp('LESS_EQUAL', smax, T.math('MULTIPLY', smin, 3.0))), 'BOOLEAN', 'POINT')
    arg = T.minmax(T.switch('INT', T.b_and(turn, T.cmp('GREATER_EQUAL', sl, T.math('MULTIPLY', smax, 1.0 - 1e-6))),
                            _BIGI, kin), ci, 'INT', 'POINT', 'Min')
    C = T.store(C, '.mwac_el', T.at(T.attr('.mwac_dn', 'FLOAT_VECTOR'), _point_of(T, ci, arg)[0], 'FLOAT_VECTOR',
                                    'POINT'), 'FLOAT_VECTOR', 'POINT')
    # the region's: its hole's and its outline's (first points), the hole's middle, its scale
    ci, kin = _curve_fields(T)
    gp = T.attr('.mwcc_gp', 'INT')
    outer = T.attr('.mwcc_outer', 'BOOLEAN')
    hole = T.b_not(outer)
    hci = T.minmax(T.switch('INT', hole, _BIGI, ci), gp, 'INT', 'POINT', 'Min')
    oci = T.minmax(T.switch('INT', outer, _BIGI, ci), gp, 'INT', 'POINT', 'Min')
    C = T.store(C, '.mwac_h0', _point_of(T, hci, 0)[0], 'INT', 'POINT')
    C = T.store(C, '.mwac_o0', _point_of(T, oci, 0)[0], 'INT', 'POINT')
    h0, o0 = T.attr('.mwac_h0', 'INT'), T.attr('.mwac_o0', 'INT')
    rnd_a, el_a = T.attr('.mwac_rnd', 'BOOLEAN'), T.attr('.mwac_el', 'FLOAT_VECTOR')
    cr = _cz(T, lay, layn)
    l1, l2 = T.sep(lay), T.sep(layn)
    C = T.store(C, '.mwac_a2', T.acc(T.switch('FLOAT', hole, 0.0, cr), gp, 'FLOAT', 'POINT', 'Total'), 'FLOAT', 'POINT')
    a2 = T.attr('.mwac_a2', 'FLOAT')
    sx = T.acc(T.switch('FLOAT', hole, 0.0, T.math('MULTIPLY', T.math('ADD', l1[0], l2[0]), cr)), gp, 'FLOAT', 'POINT',
               'Total')
    sy = T.acc(T.switch('FLOAT', hole, 0.0, T.math('MULTIPLY', T.math('ADD', l1[1], l2[1]), cr)), gp, 'FLOAT', 'POINT',
               'Total')
    a3 = T.math('MULTIPLY', a2, 3.0)
    C = T.store(C, '.mwac_span', T.minmax(T.vmath('LENGTH', lay), gp, 'FLOAT', 'POINT', 'Max'), 'FLOAT', 'POINT')
    span = T.attr('.mwac_span', 'FLOAT')
    C = T.store(C, '.mwac_c', T.xyz(T.math('DIVIDE', sx, a3), T.math('DIVIDE', sy, a3), 0.0), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwe_eps', T.math('MAXIMUM', T.math('MULTIPLY', span, 2e-5), 1e-6), 'FLOAT', 'POINT')
    C = T.store(C, '.mwac_rh', T.at(rnd_a, h0, 'BOOLEAN', 'POINT'), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwac_ro', T.at(rnd_a, o0, 'BOOLEAN', 'POINT'), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwac_eo', T.at(el_a, o0, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwac_eh', T.at(el_a, h0, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwac_go', T.b_and(T.attr('.mwcc_two', 'BOOLEAN'), T.cmp('GREATER_THAN', T.math('ABSOLUTE', a2),
                T.math('MULTIPLY', T.math('MULTIPLY', span, span), 1e-9))), 'BOOLEAN', 'POINT')
    go_a = T.attr('.mwac_go', 'BOOLEAN')
    eo, eh = T.attr('.mwac_eo', 'FLOAT_VECTOR'), T.attr('.mwac_eh', 'FLOAT_VECTOR')
    # the hole's own axes, where they aren't the outline's (a round hole has none)
    dif = T.b_and(go_a, T.b_not(T.attr('.mwac_rh', 'BOOLEAN')),
                  T.cmp('LESS_THAN', T.math('ABSOLUTE', T.vmath('DOT_PRODUCT', eh, eo)), 0.9999),
                  T.cmp('LESS_THAN', T.math('ABSOLUTE', T.vmath('DOT_PRODUCT', eh, _vx(T, eo))), 0.9999))
    # ── one copy of every region's outlines per axis: its axis, whether it's tried, its group (region x 4 + axis) ──
    dup = T.node('GeometryNodeDuplicateElements', domain='SPLINE')
    T.put(dup.inputs['Geometry'], C)
    dup.inputs['Amount'].default_value = 4
    D = T.store(dup.outputs['Geometry'], '.mwac_k', dup.outputs['Duplicate Index'], 'INT', 'CURVE')
    k = T.attr('.mwac_k', 'INT')
    D = T.store(D, '.mwac_nx', _offset(T, 1), 'INT', 'POINT')   # (the copies' own indices)
    D = T.store(D, '.mwac_gk', T.imath('ADD', T.imath('MULTIPLY', gp, 4), k), 'INT', 'POINT')
    D = T.store(D, '.mwac_ax', _iswitch(T, 'VECTOR', k, [_vx(T, eo), eo, _vx(T, eh), eh]), 'FLOAT_VECTOR', 'POINT')
    D = T.store(D, '.mwac_en', _iswitch(T, 'BOOLEAN', k, [go_a, go_a, dif, dif]), 'BOOLEAN', 'POINT')
    cand = T.node('GeometryNodeGroup')
    cand.node_tree = _cand_group()
    T.put(cand.inputs['Curve'], D)
    D = cand.outputs[0]
    # each region's best copy: valid, then fewer bent ends, then shorter (by more than 2 eps: a near tie stays with
    # the earlier axis) — one whole number, its smallest kept
    bucket = T.node('FunctionNodeFloatToInt', rounding_mode='FLOOR')
    T.put(bucket.inputs[0], T.math('MINIMUM', T.math('DIVIDE', T.attr('.mwacx_l', 'FLOAT'),
                                                     T.math('MULTIPLY', T.attr('.mwe_eps', 'FLOAT'), 2.0)), 1048575.0))
    key = T.imath('ADD', T.imath('ADD', T.switch('INT', T.attr('.mwacx_ok', 'BOOLEAN'), 1 << 28, 0),
                                 T.imath('MULTIPLY', T.imath('MINIMUM', T.attr('.mwacx_bent', 'INT'), 15), 1 << 23)),
                  T.imath('ADD', T.imath('MULTIPLY', bucket.outputs[0], 4), k))
    D = T.store(D, '.mwac_key', key, 'INT', 'POINT')
    key_a = T.attr('.mwac_key', 'INT')
    D = T.store(D, '.mwe_best', T.b_and(T.attr('.mwacx_ok', 'BOOLEAN'), T.cmp(
        'EQUAL', key_a, T.minmax(key_a, T.attr('.mwcc_gp', 'INT'), 'INT', 'POINT', 'Min'), 'INT')), 'BOOLEAN', 'POINT')
    # (the plan's ~100 working attributes dropped first: each later step copied every one of them)
    rm = T.node('GeometryNodeRemoveAttribute')
    T.put(rm.inputs['Geometry'], D)
    rm.inputs['Pattern Mode'].default_value = 'Wildcard'
    rm.inputs['Name'].default_value = '.mwac*'
    D = T.geo('GeometryNodeSeparateGeometry', rm.outputs[0], T.attr('.mwe_best', 'BOOLEAN'),
              domain='CURVE').outputs['Selection']
    T.put(gout.inputs[0], D)
    return ng


def _points_group():
    '''The lines' new verts, from the outlines _anchor_group kept (one copy per region, its best line): each end
       mid-edge, at its 3D place, with the edge it splits (.mwq_a / .mwq_b, input verts), how far along it from a
       (.mwq_s) and the end it is (.mwq_r: 0 / 1 on the hole, 2 / 3 on the outline). An end on a vert already needs
       none: _insert_group finds it by its vert.'''
    ng = cc._sub('anchor points')
    s = ng.interface
    s.new_socket('Curve', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Points', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    C = gin.outputs['Curve']
    ci, kin = _curve_fields(T)
    C = T.store(C, '.mwq_rep', T.b_and(T.b_not(T.attr('.mwcc_outer', 'BOOLEAN')), T.cmp('EQUAL', kin, 0, 'INT')),
                'BOOLEAN', 'POINT')
    P = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(P.inputs['Curve'], C)
    R = T.geo('GeometryNodeSeparateGeometry', P.outputs['Points'], T.attr('.mwq_rep', 'BOOLEAN'),
              domain='POINT').outputs['Selection']
    dup = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dup.inputs['Geometry'], R)
    dup.inputs['Amount'].default_value = 4
    D = dup.outputs['Geometry']
    D = T.store(D, '.mwq_r', dup.outputs['Duplicate Index'], 'INT', 'POINT')
    r = T.attr('.mwq_r', 'INT')

    def per(nm, dt):
        tp = {'BOOLEAN': 'BOOLEAN', 'INT': 'INT', 'FLOAT': 'FLOAT', 'FLOAT_VECTOR': 'VECTOR'}[dt]
        return _iswitch(T, tp, r, [T.attr(F'.mwe_{nm}{k}', dt) for k in _ENDS])
    D = T.geo('GeometryNodeSeparateGeometry', D, per('e', 'BOOLEAN'), domain='POINT').outputs['Selection']
    D = T.store(D, '.mwq_a', per('va', 'INT'), 'INT', 'POINT')
    D = T.store(D, '.mwq_b', per('vb', 'INT'), 'INT', 'POINT')
    D = T.store(D, '.mwq_s', per('s', 'FLOAT'), 'FLOAT', 'POINT')
    sp = T.node('GeometryNodeSetPosition')
    T.put(sp.inputs['Geometry'], D)
    T.put(sp.inputs['Position'], per('p', 'FLOAT_VECTOR'))
    T.put(gout.inputs['Points'], sp.outputs[0])
    return ng


def _mix(T, dtype, t, a, b):
    '''a to b by t: a float / vector / colour mixed, a whole number or true/false the nearer one's.'''
    if dtype in ('FLOAT', 'FLOAT_VECTOR', 'FLOAT_COLOR'):
        nd = T.node('ShaderNodeMix', data_type={'FLOAT': 'FLOAT', 'FLOAT_VECTOR': 'VECTOR',
                                                 'FLOAT_COLOR': 'RGBA'}[dtype])
        ins = [s_ for s_ in nd.inputs if s_.enabled]
        fac = next(s_ for s_ in ins if s_.name == 'Factor')
        sa = next(s_ for s_ in ins if s_.name == 'A')
        sb = next(s_ for s_ in ins if s_.name == 'B')
        T.put(fac, t)
        T.put(sa, a)
        T.put(sb, b)
        return next(s_ for s_ in nd.outputs if s_.enabled)
    return T.switch(dtype, T.cmp('GREATER_EQUAL', t, 0.5), a, b)


def _carry_mix_group(domain):
    '''cc._carry_group, the value mixed from two of Source's elements (A to B by Factor): a new vert's value from
       its edge's two ends, a new corner's from the face's corners there.'''
    ng = cc._sub(F'carry mix {domain.lower()}')
    s = ng.interface
    for nm, kind in (('Geometry', 'Geometry'), ('Source', 'Geometry'), ('Name', 'String'), ('Type', 'Int'),
                     ('Index A', 'Int'), ('Index B', 'Int'), ('Factor', 'Float'), ('Selection', 'Bool')):
        s.new_socket(nm, in_out='INPUT', socket_type=F'NodeSocket{kind}')
    s.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    src, name, kind = gin.outputs['Source'], gin.outputs['Name'], gin.outputs['Type']
    probe = T.node('GeometryNodeInputNamedAttribute', data_type='FLOAT')
    T.put(probe.inputs['Name'], name)
    ok = T.b_and(T.sample(src, probe.outputs['Exists'], 0, 'BOOLEAN', domain),
                 T.cmp('GREATER_EQUAL', kind, 1, 'INT'), T.cmp('LESS_EQUAL', kind, len(cc.TYPES), 'INT'))
    sw = T.node('GeometryNodeIndexSwitch', data_type='GEOMETRY')
    while len(sw.index_switch_items) < len(cc.TYPES) + 1:
        sw.index_switch_items.new()
    T.put(sw.inputs['Index'], T.switch('INT', T.cmp('EQUAL', name, '', 'STRING'), T.switch('INT', ok, 0, kind), 0))
    T.put(sw.inputs[1], gin.outputs['Geometry'])
    reads = {}
    for code, (dtype, rtype) in enumerate(cc.TYPES, 1):
        if rtype not in reads:
            na = T.node('GeometryNodeInputNamedAttribute', data_type=rtype)
            T.put(na.inputs['Name'], name)
            va = T.sample(src, na.outputs['Attribute'], gin.outputs['Index A'], rtype, domain)
            vb = T.sample(src, na.outputs['Attribute'], gin.outputs['Index B'], rtype, domain)
            reads[rtype] = _mix(T, rtype, gin.outputs['Factor'], va, vb)
        st = T.node('GeometryNodeStoreNamedAttribute', data_type=dtype, domain=domain)
        T.put(st.inputs['Geometry'], gin.outputs['Geometry'])
        T.put(st.inputs['Selection'], gin.outputs['Selection'])
        T.put(st.inputs['Name'], name)
        T.put(st.inputs['Value'], reads[rtype])
        T.put(sw.inputs[code + 1], st.outputs[0])
    T.put(gout.inputs[0], sw.outputs[0])
    return ng


def _slot_mix_nodes(T, gin, geo, domain, src, ia, ib, fac, select):
    '''Each slot of `domain` on geo through _carry_mix_group (a slot with no name never enters it).'''
    sub_ = _carry_mix_group(domain)
    label, n = next((lb, n_) for d_, lb, n_ in cc.SLOTS if d_ == domain)
    for i in range(n):
        nd = T.node('GeometryNodeGroup')
        nd.node_tree = sub_
        T.put(nd.inputs['Geometry'], geo)
        T.put(nd.inputs['Source'], src)
        T.put(nd.inputs['Name'], gin.outputs[F'{label} {i + 1}'])
        T.put(nd.inputs['Type'], gin.outputs[F'{label} {i + 1} Type'])
        T.put(nd.inputs['Index A'], ia)
        T.put(nd.inputs['Index B'], ib)
        T.put(nd.inputs['Factor'], fac)
        T.put(nd.inputs['Selection'], select)
        geo = T.switch('GEOMETRY', T.cmp('EQUAL', gin.outputs[F'{label} {i + 1}'], '', 'STRING'), nd.outputs[0], geo)
    return geo


# true / false edge marks the split halves keep from the edge they came from (no slot carries a true/false edge: the
# weld keeps any copy's true, and a half has no old copy to keep it from)
_EDGE_MARKS = ('sharp_edge', 'uv_seam', cc.KNIFE_TAG, cc.KNIFE_SEAM, cc.CONNECTOR)


def _insert_group():
    '''Every line's two faces built at once, with every face its new verts touch, so the mesh comes out finished
       (corners.build has nothing left to redo). Each region of Plan (the outlines _anchor_group kept, one line each)
       built again as its line's two faces — outer arc end 2 -> 3 then hole 1 -> 0, outer 3 -> 2 then hole 0 -> 1 —
       and every other face along an edge a new vert splits (Points: each on the input edge .mwq_a - .mwq_b, .mwq_s
       along it from a, at its place) built again with it in; two lines' verts in one place are one vert. All of
       them as curves (each laid flat in its own frame, filled), welded back onto their own old verts — every old vert
       where it was, bit for bit — and what the old faces, corners, verts and edges carried put back (a new vert's
       and corner's mixed from its edge's ends, a half's from the edge it split); the lines tagged as Apply's are.
       Multi: the faces round several holes (bridges._faces_group: a curve each, its connectors' new verts among
       Points by .mwb_qi), filled and welded with the rest. Region: the input's faces round one hole (or several), as
       corners.build separated them. Changed: it was built. Done: and every region round one hole (Regions) got its line. Any face that won't fill
       cleanly, or a region its two faces don't cover: the mesh as it came, for corners.build's own pass.'''
    ng = cc._sub('insert')
    s = ng.interface
    s.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Points', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Plan', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Multi', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Region', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Regions', in_out='INPUT', socket_type='NodeSocketInt')
    cc._slot_sockets(s, unlisted=False)
    s.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Changed', in_out='OUTPUT', socket_type='NodeSocketBool')
    s.new_socket('Done', in_out='OUTPUT', socket_type='NodeSocketBool')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    M0, Q0, Pl = gin.outputs['Geometry'], gin.outputs['Points'], gin.outputs['Plan']
    A = T.attr
    msz = T.node('GeometryNodeAttributeDomainSize', component='MESH')
    T.put(msz.inputs['Geometry'], M0)
    nv, nf = msz.outputs['Point Count'], msz.outputs['Face Count']
    ovi = A('.mwcc_ovi', 'INT')   # (corners.build's sections A-D: each input vert's index; the regions' marks too)
    gp = A('.mwcc_gp', 'INT')
    qa_f, qb_f, qs_f = A('.mwq_a', 'INT'), A('.mwq_b', 'INT'), A('.mwq_s', 'FLOAT')

    def pair(a, b):
        return T.key2(T.imath('MINIMUM', a, b), T.imath('MAXIMUM', a, b))

    # ── the new verts: two in one place (two regions' lines ending on their shared edge at one spot — a box with
    # centred pockets on two sides) are one, the lower's: .mwq_k, its key (nv + its index); the other isn't put in.
    # (An edge has two faces: two at most on it, each the other's nearest in a frame of their own edge) ──
    lo, hi = T.imath('MINIMUM', qa_f, qb_f), T.imath('MAXIMUM', qa_f, qb_f)
    ion = T.node('GeometryNodeIndexOfNearest')
    T.put(ion.inputs['Position'], T.xyz(hi, T.math('MULTIPLY', T.switch('FLOAT', T.cmp('LESS_THAN', qa_f, qb_f, 'INT'),
                                                                         T.math('SUBTRACT', 1.0, qs_f), qs_f), 0.25), 0.0))
    T.put(ion.inputs['Group ID'], lo)
    oth = ion.outputs['Index']
    eps = A('.mwe_eps', 'FLOAT')
    pq = T.position()
    one = T.b_and(ion.outputs['Has Neighbor'], T.cmp('EQUAL', T.at(hi, oth, 'INT', 'POINT'), hi, 'INT'),
                  T.cmp('LESS_EQUAL', T.vmath('DISTANCE', pq, T.at(pq, oth, 'FLOAT_VECTOR', 'POINT')),
                        T.math('MAXIMUM', eps, T.at(eps, oth, 'FLOAT', 'POINT'))))
    Q = T.store(Q0, '.mwq_k', T.imath('ADD', nv, T.switch('INT', one, T.index(), T.imath('MINIMUM', T.index(), oth))),
                'INT', 'POINT')
    kq_a = A('.mwq_k', 'INT')

    # ── the plan's outlines as points: place along their outline (.mwi_w), its point count, the next point's vert ──
    ci, kin = _curve_fields(T)
    poc = T.node('GeometryNodePointsOfCurve')
    T.put(poc.inputs['Curve Index'], ci)
    Pc = T.store(Pl, '.mwi_w', kin, 'FLOAT', 'POINT')
    Pc = T.store(Pc, '.mwi_n', poc.outputs['Total'], 'INT', 'POINT')
    Pc = T.store(Pc, '.mwi_on', T.at(ovi, _offset(T, 1), 'INT', 'POINT'), 'INT', 'POINT')
    Pc = T.store(Pc, '.mwcc_n', A('.mwcc_nr', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', 'POINT')
    Pc = T.store(Pc, '.mwi_isr', True, 'BOOLEAN', 'POINT')
    c2p = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(c2p.inputs['Curve'], Pc)
    Pr = c2p.outputs['Points']
    # one point per region (its hole's first): the regions rebuilt (GK), and, four times, its ends on a vert already
    Rp = T.geo('GeometryNodeSeparateGeometry', Pr, T.b_and(T.b_not(A('.mwcc_outer', 'BOOLEAN')),
                                                           T.cmp('EQUAL', A('.mwi_w', 'FLOAT'), 0.0)),
               domain='POINT').outputs['Selection']
    gk = T.node('GeometryNodeSetPosition')
    T.put(gk.inputs['Geometry'], Rp)
    T.put(gk.inputs['Position'], T.xyz(gp, 0.0, 0.0))
    GK = gk.outputs[0]
    # ... and every region round several holes (Multi: its faces, a curve each)
    Mu = gin.outputs['Multi']
    mup = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(mup.inputs['Curve'], Mu)
    gkm = T.node('GeometryNodeSetPosition')
    T.put(gkm.inputs['Geometry'], mup.outputs['Points'])
    T.put(gkm.inputs['Position'], T.xyz(gp, 0.0, 0.0))
    gkj = T.node('GeometryNodeJoinGeometry')
    T.put(gkj.inputs[0], gkm.outputs[0])
    T.put(gkj.inputs[0], GK)
    GK = gkj.outputs[0]
    d4 = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(d4.inputs['Geometry'], Rp)
    d4.inputs['Amount'].default_value = 4
    Rv = T.store(d4.outputs['Geometry'], '.mwq_r', d4.outputs['Duplicate Index'], 'INT', 'POINT')
    rr = A('.mwq_r', 'INT')
    Rv = T.geo('GeometryNodeSeparateGeometry', Rv, T.b_not(_iswitch(T, 'BOOLEAN', rr, [A(F'.mwe_e{k}', 'BOOLEAN')
                                                                                      for k in _ENDS])),
               domain='POINT').outputs['Selection']
    # each region's ends by key (region, vert): the vert it is on, or its new vert's key
    kv = T.node('GeometryNodeSetPosition')
    T.put(kv.inputs['Geometry'], Rv)
    T.put(kv.inputs['Position'], T.key2(gp, _iswitch(T, 'INT', rr, [A(F'.mwe_va{k}', 'INT') for k in _ENDS])))
    kq = T.node('GeometryNodeSetPosition')
    T.put(kq.inputs['Geometry'], Q)
    T.put(kq.inputs['Position'], T.key2(gp, kq_a))
    ekj = T.node('GeometryNodeJoinGeometry')
    T.put(ekj.inputs[0], kq.outputs[0])
    T.put(ekj.inputs[0], kv.outputs[0])
    EKc = ekj.outputs[0]

    # ── the mesh: the regions' faces (rf), the faces along an edge a new vert splits — all of them go, their verts
    # welded. Both found on the regions' faces alone (Region: the input's faces round one hole, separated in its own
    # order — a running count over the mesh reads each one back): searched for on the whole mesh, a 20k-face part
    # paid a search per edge and per face ──
    QK = T.node('GeometryNodeSetPosition')
    T.put(QK.inputs['Geometry'], Q)
    T.put(QK.inputs['Position'], pair(qa_f, qb_f))
    ev = T.node('GeometryNodeInputMeshEdgeVertices')
    Rg = T.store(gin.outputs['Region'], '.mwi_af', T.cmp('GREATER_THAN', cc._look(
        T, GK, T.xyz(A('.mwcc_g', 'INT'), 0.0, 0.0)), 0, 'INT'), 'BOOLEAN', 'FACE')
    Rg = T.store(Rg, '.mwi_qs', T.cmp('GREATER_THAN', cc._look(T, QK.outputs[0], pair(
        T.at(ovi, ev.outputs['Vertex Index 1'], 'INT', 'POINT'), T.at(ovi, ev.outputs['Vertex Index 2'], 'INT', 'POINT'))),
        0, 'INT'), 'BOOLEAN', 'EDGE')
    r_m = A('.mwcc_r', 'BOOLEAN')
    M = T.store(M0, '.mwi_rf', T.b_and(r_m, T.sample(Rg, A('.mwi_af', 'BOOLEAN'), T.acc(
        T.switch('INT', r_m, 0, 1), 0, 'INT', 'FACE', 'Trailing'), 'BOOLEAN', 'FACE')), 'BOOLEAN', 'FACE')
    rf = A('.mwi_rf', 'BOOLEAN')
    # (each flag made on its own domain, then spread: an edge's index averaged onto a face as a whole number came out
    # 0 on a face with one split edge of four, and the edge's deletion took that face with it)
    near_r = T.cmp('GREATER_THAN', T.on(T.switch('FLOAT', r_m, 0.0, 1.0), 'FLOAT', 'FACE'), 0.0)   # (an edge of Region's)
    split = T.b_and(near_r, T.sample(Rg, A('.mwi_qs', 'BOOLEAN'), T.acc(T.switch('INT', near_r, 0, 1), 0, 'INT', 'EDGE',
                                                                        'Trailing'), 'BOOLEAN', 'EDGE'))
    fq = T.cmp('GREATER_THAN', T.on(T.switch('FLOAT', split, 0.0, 1.0), 'FLOAT', 'EDGE'), 0.0)
    M = T.store(M, '.mwi_del', T.b_or(rf, fq), 'BOOLEAN', 'FACE')
    dl = A('.mwi_del', 'BOOLEAN')
    M = T.store(M, '.mwi_vrb', T.cmp('GREATER_THAN', T.on(T.switch('FLOAT', dl, 0.0, 1.0), 'FLOAT', 'FACE'), 0.0),
                'BOOLEAN', 'POINT')
    M = T.store(M, '.mwi_f', T.index(), 'INT', 'FACE')
    S = T.geo('GeometryNodeSeparateGeometry', M, dl, domain='FACE').outputs['Selection']
    # the old corners (point i = corner i) at (vert, owner: the old face, a rebuilt region's nf + region) and the old
    # edges (point i = edge i) at their verts: a new corner finds its old one by them, an edge its own. (Looked up
    # among the faces that go alone: a cloud of the whole mesh's corners, built every step, cost more than all the
    # rest on a 20k-face part)
    ck = T.node('GeometryNodeMeshToPoints', mode='CORNERS')
    T.put(ck.inputs['Mesh'], S)
    T.put(ck.inputs['Position'], T.key2(ovi, T.switch('INT', rf, A('.mwi_f', 'INT'),
                                                      T.imath('ADD', nf, A('.mwcc_g', 'INT')))))
    CK = ck.outputs[0]
    eo = T.node('GeometryNodeInputMeshEdgeVertices')
    ek = T.node('GeometryNodeMeshToPoints', mode='EDGES')
    T.put(ek.inputs['Mesh'], S)
    T.put(ek.inputs['Position'], pair(T.at(ovi, eo.outputs['Vertex Index 1'], 'INT', 'POINT'),
                                      T.at(ovi, eo.outputs['Vertex Index 2'], 'INT', 'POINT')))
    EK = ek.outputs[0]
    # the other faces, a point per corner (each in its face's own order): its old face (.mwi_f), its place in it,
    # the next corner's vert
    fc = T.node('GeometryNodeFaceOfCorner')
    T.put(fc.inputs['Corner Index'], T.index())
    Sa = T.store(S, '.mwi_w', fc.outputs['Index in Face'], 'FLOAT', 'CORNER')
    o1c = T.node('GeometryNodeOffsetCornerInFace')
    T.put(o1c.inputs['Corner Index'], T.index())
    o1c.inputs['Offset'].default_value = 1
    vn = T.node('GeometryNodeVertexOfCorner')
    T.put(vn.inputs['Corner Index'], o1c.outputs['Corner Index'])
    Sa = T.store(Sa, '.mwi_on', T.at(ovi, vn.outputs['Vertex Index'], 'INT', 'POINT'), 'INT', 'CORNER')
    pa = T.node('GeometryNodeMeshToPoints', mode='CORNERS')
    T.put(pa.inputs['Mesh'], Sa)
    T.put(pa.inputs['Selection'], T.b_not(rf))
    j0 = T.node('GeometryNodeJoinGeometry')
    T.put(j0.inputs[0], Pr)
    T.put(j0.inputs[0], pa.outputs[0])
    PC0 = j0.outputs[0]
    sk = T.node('GeometryNodeSetPosition')
    T.put(sk.inputs['Geometry'], PC0)
    T.put(sk.inputs['Position'], T.key2(ovi, A('.mwi_on', 'INT')))
    SegK = sk.outputs[0]

    # ── each new vert twice, once for each face along its edge (the one running a -> b, the one running b -> a),
    # at its place along that face's outline ──
    Qk = T.geo('GeometryNodeSeparateGeometry', Q, T.cmp('EQUAL', kq_a, T.imath('ADD', nv, T.index()), 'INT'),
               domain='POINT').outputs['Selection']
    d2 = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(d2.inputs['Geometry'], Qk)
    d2.inputs['Amount'].default_value = 2
    rev = T.cmp('EQUAL', d2.outputs['Duplicate Index'], 1, 'INT')
    Qc = T.store(d2.outputs['Geometry'], '.mwi_sg', T.imath('SUBTRACT', cc._look(
        T, SegK, T.switch('VECTOR', rev, T.key2(qa_f, qb_f), T.key2(qb_f, qa_f))), 1), 'INT', 'POINT')
    Qc = T.store(Qc, '.mwi_fr', T.switch('FLOAT', rev, qs_f, T.math('SUBTRACT', 1.0, qs_f)), 'FLOAT', 'POINT')
    sg = A('.mwi_sg', 'INT')
    Qc = T.geo('GeometryNodeSeparateGeometry', Qc, T.cmp('GREATER_EQUAL', sg, 0, 'INT'), domain='POINT').outputs['Selection']
    for name, dt in (('.mwi_f', 'INT'), ('.mwcc_n', 'FLOAT_VECTOR'), ('.mwcc_gp', 'INT'), ('.mwcc_outer', 'BOOLEAN'),
                     ('.mwi_n', 'INT'), ('.mwcc_ap', 'FLOAT'), ('.mwi_isr', 'BOOLEAN')):
        Qc = T.store(Qc, name, T.sample(PC0, A(name, dt), sg, dt, 'POINT'), dt, 'POINT')
    Qc = T.store(Qc, '.mwi_w', T.math('ADD', T.sample(PC0, A('.mwi_w', 'FLOAT'), sg, 'FLOAT', 'POINT'),
                                      A('.mwi_fr', 'FLOAT')), 'FLOAT', 'POINT')
    Qc = T.store(Qc, '.mwcc_ovi', kq_a, 'INT', 'POINT')
    j1 = T.node('GeometryNodeJoinGeometry')
    T.put(j1.inputs[0], Qc)
    T.put(j1.inputs[0], PC0)
    PC = j1.outputs[0]

    # ── on a region's outlines: each end's place (.mwi_u0 - 3, found by its key), each point's face(s) ──
    isr = A('.mwi_isr', 'BOOLEAN')
    hit = cc._look(T, EKc, T.key2(gp, ovi))
    PC = T.store(PC, '.mwi_role', T.switch('INT', T.b_and(isr, T.cmp('GREATER_THAN', hit, 0, 'INT')), -1,
                                           T.sample(EKc, A('.mwq_r', 'INT'), T.imath('SUBTRACT', hit, 1), 'INT',
                                                    'POINT')), 'INT', 'POINT')
    role = A('.mwi_role', 'INT')
    grp = T.switch('INT', isr, -1, gp)
    u = A('.mwi_w', 'FLOAT')
    for r in _ENDS:
        PC = T.store(PC, F'.mwi_u{r}', T.minmax(T.switch('FLOAT', T.cmp('EQUAL', role, r, 'INT'), _BIG, u), grp,
                                                'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    U = [A(F'.mwi_u{r}', 'FLOAT') for r in _ENDS]
    outer = A('.mwcc_outer', 'BOOLEAN')
    nn = A('.mwi_n', 'INT')

    def along(a):
        '''How far along its outline from a (one way round, 0 .. its point count).'''
        return T.math('FLOORED_MODULO', T.math('SUBTRACT', u, a), nn)

    def arcs():
        '''Face 1's arc start, face 2's (face 1: outer 2 -> 3, hole 1 -> 0; face 2 the rest of each).'''
        return T.switch('FLOAT', outer, U[1], U[2]), T.switch('FLOAT', outer, U[0], U[3])
    a1, a2 = arcs()
    for f, (a, b) in enumerate(((a1, a2), (a2, a1)), 1):   # (one face's arc ends where the other's starts)
        PC = T.store(PC, F'.mwi_in{f}', T.cmp('LESS_EQUAL', along(a), T.math('FLOORED_MODULO', T.math('SUBTRACT', b, a),
                                                                              nn)), 'BOOLEAN', 'POINT')
    miss = T.b_and(isr, T.cmp('GREATER_EQUAL', T.math('MAXIMUM', T.math('MAXIMUM', U[0], U[1]),
                                                      T.math('MAXIMUM', U[2], U[3])), _BIG * 0.5))
    nmiss = T.sample(PC, T.acc(T.switch('INT', miss, 0, 1), 0, 'INT', 'POINT'), 0, 'INT', 'POINT')
    # a point in both faces (an end) twice; each face a curve of its own: a region's (nf + 2 x region + face), or
    # the old face's own (its index)
    in1, in2 = A('.mwi_in1', 'BOOLEAN'), A('.mwi_in2', 'BOOLEAN')
    both = T.b_and(isr, in1, in2)
    dd = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dd.inputs['Geometry'], PC)
    T.put(dd.inputs['Selection'], T.b_or(T.b_not(isr), T.b_or(in1, in2)))
    T.put(dd.inputs['Amount'], T.switch('INT', both, 1, 2))
    D = T.store(dd.outputs['Geometry'], '.mwi_f2', T.b_and(isr, T.switch('BOOLEAN', both, T.b_not(in1), T.cmp(
        'EQUAL', dd.outputs['Duplicate Index'], 1, 'INT'))), 'BOOLEAN', 'POINT')
    f2 = A('.mwi_f2', 'BOOLEAN')
    D = T.store(D, '.mwi_fg', T.switch('INT', isr, A('.mwi_f', 'INT'), T.imath('ADD', nf, T.imath(
        'ADD', T.imath('MULTIPLY', gp, _RF), T.switch('INT', f2, 0, 1)))), 'INT', 'POINT')
    a1, a2 = arcs()
    p2c = T.node('GeometryNodePointsToCurves')
    T.put(p2c.inputs['Points'], D)
    T.put(p2c.inputs['Curve Group ID'], A('.mwi_fg', 'INT'))
    T.put(p2c.inputs['Weight'], T.switch('FLOAT', isr, u, T.math('ADD', T.switch('FLOAT', outer, 4194304.0, 0.0),
                                                                along(T.switch('FLOAT', f2, a1, a2)))))
    cyc = T.node('GeometryNodeSetSplineCyclic')
    T.put(cyc.inputs['Curve'], p2c.outputs['Curves'])
    cyc.inputs['Cyclic'].default_value = True
    # the faces round several holes in with them: a new vert's key as the new verts' here (its own among Points by
    # .mwb_qi), the region's turn, a fill group per face (nf + _RF x region + its face)
    qm = T.node('GeometryNodeSetPosition')
    T.put(qm.inputs['Geometry'], Q)
    T.put(qm.inputs['Position'], T.switch('VECTOR', A('.mwb_my', 'BOOLEAN'), T.xyz(-1.0, -1.0, -1.0),
                                          T.key3(A('.mwb_qi', 'INT'))))
    mine = cc._look(T, qm.outputs[0], T.key3(A('.mwb_qi', 'INT')))
    Mu2 = T.store(Mu, '.mwcc_ovi', T.switch('INT', A('.mwb_new', 'BOOLEAN'), ovi, T.sample(
        Q, kq_a, T.imath('SUBTRACT', mine, 1), 'INT', 'POINT')), 'INT', 'POINT')
    Mu2 = T.store(Mu2, '.mwcc_n', A('.mwcc_nr', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', 'POINT')
    Mu2 = T.store(Mu2, '.mwi_fk', T.imath('SUBTRACT', T.acc(1, T.on(gp, 'INT', 'CURVE'), 'INT', 'CURVE', 'Leading'), 1),
                  'INT', 'CURVE')
    Mu2 = T.store(Mu2, '.mwi_fg', T.imath('ADD', nf, T.imath('ADD', T.imath('MULTIPLY', gp, _RF), A('.mwi_fk', 'INT'))),
                  'INT', 'POINT')
    for pat in ('.mwb_*', '.mwt_*', '.mwq_*'):
        rmb = T.node('GeometryNodeRemoveAttribute')
        T.put(rmb.inputs['Geometry'], Mu2)
        rmb.inputs['Pattern Mode'].default_value = 'Wildcard'
        rmb.inputs['Name'].default_value = pat
        Mu2 = rmb.outputs[0]
    lj = T.node('GeometryNodeJoinGeometry')
    T.put(lj.inputs[0], Mu2)
    T.put(lj.inputs[0], cyc.outputs[0])
    L = T.store(lj.outputs[0], '.mwi_p', T.position(), 'FLOAT_VECTOR', 'POINT')
    # each laid flat in its own frame (its normal onto Z, round its own middle), filled one by one
    ci2, _k2 = _curve_fields(T)
    rot = T.node('FunctionNodeAlignRotationToVector', axis='Z')
    T.put(rot.inputs['Vector'], A('.mwcc_n', 'FLOAT_VECTOR'))
    inv = T.node('FunctionNodeInvertRotation')
    T.put(inv.inputs['Rotation'], rot.outputs[0])
    rv = T.node('FunctionNodeRotateVector')
    T.put(rv.inputs['Vector'], T.vmath('SUBTRACT', T.position(), T.mean(T.position(), ci2, 'FLOAT_VECTOR', 'POINT')))
    T.put(rv.inputs['Rotation'], inv.outputs[0])
    lx = T.sep(rv.outputs[0])
    spl = T.node('GeometryNodeSetPosition')
    T.put(spl.inputs['Geometry'], L)
    T.put(spl.inputs['Position'], T.xyz(lx[0], lx[1], 0.0))
    L = spl.outputs[0]
    fill = T.node('GeometryNodeFillCurve')
    T.put(fill.inputs['Curve'], L)
    T.put(fill.inputs['Group ID'], T.on(A('.mwi_fg', 'INT'), 'INT', 'CURVE'))
    fill.inputs['Mode'].default_value = 'N-gons'
    F = fill.outputs['Mesh']
    # each vertex's own curve point, and the fill as clean as corners.build's section F wants it (one piece per curve,
    # as many vertices as points, each where its point is, one face through them all)
    isl = T.node('GeometryNodeInputMeshIsland')
    piece = isl.outputs['Island Index']
    poc_l = T.node('GeometryNodePointsOfCurve')
    T.put(poc_l.inputs['Curve Index'], T.index())
    npts = T.sample(L, poc_l.outputs['Total'], piece, 'INT', 'CURVE')
    first_v = T.minmax(T.index(), piece, 'INT', 'POINT', 'Min')
    F = T.store(F, '.mwi_li', T.imath('ADD', T.sample(L, poc_l.outputs['Point Index'], piece, 'INT', 'CURVE'),
                                      T.imath('SUBTRACT', T.index(), first_v)), 'INT', 'POINT')
    li = A('.mwi_li', 'INT')
    ncv = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
    T.put(ncv.inputs['Geometry'], L)
    F = T.store(F, '.mwi_okv', T.b_and(T.cmp('EQUAL', isl.outputs['Island Count'], ncv.outputs['Spline Count'], 'INT'),
                                       T.cmp('EQUAL', T.acc(1, piece, 'INT', 'POINT'), npts, 'INT'),
                                       T.cmp('EQUAL', T.position(), T.sample(L, T.position(), li, 'FLOAT_VECTOR',
                                                                             'POINT'), 'VECTOR')), 'BOOLEAN', 'POINT')
    # (Fill Curve keeps none of a curve's attributes: each read back off its point)
    for name, dt in (('.mwcc_ovi', 'INT'), ('.mwi_p', 'FLOAT_VECTOR'), ('.mwcc_n', 'FLOAT_VECTOR'), ('.mwi_fg', 'INT'),
                     ('.mwcc_ap', 'FLOAT')):
        F = T.store(F, name, T.sample(L, A(name, dt), li, dt, 'POINT'), dt, 'POINT')
    # a region's two faces must cover just its area (section C's, measured here at the layout as corners.build does)
    fg_f = T.on(A('.mwi_fg', 'INT'), 'INT', 'FACE')
    isreg = T.cmp('GREATER_EQUAL', fg_f, nf, 'INT')
    rid = T.switch('INT', isreg, -1, T.imath('DIVIDE_FLOOR', T.imath('SUBTRACT', fg_f, nf), _RF))
    newa = T.acc(T.node('GeometryNodeInputMeshFaceArea').outputs['Area'], rid, 'FLOAT', 'FACE')
    olda = T.on(A('.mwcc_ap', 'FLOAT'), 'FLOAT', 'FACE')
    okp = T.b_and(T.on(A('.mwi_okv', 'BOOLEAN'), 'BOOLEAN', 'FACE'),
                  T.cmp('EQUAL', T.node('GeometryNodeInputMeshFaceNeighbors').outputs['Vertex Count'], npts, 'INT'),
                  T.b_or(T.b_not(isreg), T.cmp('LESS_EQUAL', T.math('ABSOLUTE', T.math('SUBTRACT', newa, olda)),
                                               T.math('ADD', T.math('MULTIPLY', olda, 1e-5), 1e-10))))
    nfn = T.node('GeometryNodeAttributeDomainSize', component='MESH')
    T.put(nfn.inputs['Geometry'], F)
    bad = T.sample(F, T.acc(T.switch('INT', okp, 1, 0), 0, 'INT', 'FACE'), 0, 'INT', 'FACE')
    all_ok = T.b_and(T.cmp('EQUAL', bad, 0, 'INT'), T.cmp('EQUAL', nfn.outputs['Face Count'], ncv.outputs['Spline Count'],
                                                          'INT'), T.cmp('EQUAL', nmiss, 0, 'INT'))
    back = T.node('GeometryNodeSetPosition')
    T.put(back.inputs['Geometry'], F)
    T.put(back.inputs['Position'], A('.mwi_p', 'FLOAT_VECTOR'))
    F = back.outputs[0]
    wrong = T.cmp('LESS_THAN', T.vmath('DOT_PRODUCT', T.node('GeometryNodeInputNormal').outputs['Normal'],
                                       T.on(A('.mwcc_n', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', 'FACE')), 0.0)
    F = T.geo('GeometryNodeFlipFaces', F, wrong).outputs[0]
    # each new corner's old corner (an old face's own; a region's at the same vert in either of its old faces); a new
    # vert's two, at its edge's ends
    vc2 = T.node('GeometryNodeVertexOfCorner')
    T.put(vc2.inputs['Corner Index'], T.index())
    cv = vc2.outputs['Vertex Index']
    fg_c = T.at(A('.mwi_fg', 'INT'), cv, 'INT', 'POINT')
    F = T.store(F, '.mwi_own', T.switch('INT', T.cmp('LESS_THAN', fg_c, nf, 'INT'), T.imath(
        'ADD', nf, T.imath('DIVIDE_FLOOR', T.imath('SUBTRACT', fg_c, nf), _RF)), fg_c), 'INT', 'CORNER')
    own = A('.mwi_own', 'INT')
    ov_c = T.at(ovi, cv, 'INT', 'POINT')
    qx_c = T.imath('SUBTRACT', ov_c, nv)

    def old_corner(vert):
        return T.imath('SUBTRACT', cc._look(T, CK, T.key2(vert, own)), 1)
    F = T.store(F, '.mwi_oc', old_corner(ov_c), 'INT', 'CORNER')
    F = T.store(F, '.mwi_oa', old_corner(T.sample(Q, qa_f, qx_c, 'INT', 'POINT')), 'INT', 'CORNER')
    F = T.store(F, '.mwi_ob', old_corner(T.sample(Q, qb_f, qx_c, 'INT', 'POINT')), 'INT', 'CORNER')
    F = T.store(F, '.mwi_tc', T.sample(Q, qs_f, qx_c, 'FLOAT', 'POINT'), 'FLOAT', 'CORNER')
    F = T.store(F, '.mwi_insc', T.cmp('GREATER_EQUAL', ov_c, nv, 'INT'), 'BOOLEAN', 'CORNER')
    oc, oa, ob = A('.mwi_oc', 'INT'), A('.mwi_oa', 'INT'), A('.mwi_ob', 'INT')
    insc = A('.mwi_insc', 'BOOLEAN')
    # its old face: its own; a region's, the old face of its first corner that has an old one
    fcf = T.node('GeometryNodeFaceOfCorner')
    T.put(fcf.inputs['Corner Index'], T.index())
    ocmin = T.minmax(T.switch('INT', T.cmp('GREATER_EQUAL', oc, 0, 'INT'), _BIGI, oc), fcf.outputs['Face Index'], 'INT',
                     'CORNER', 'Min')
    fcs = T.node('GeometryNodeFaceOfCorner')
    T.put(fcs.inputs['Corner Index'], T.index())
    fo_r = T.sample(S, A('.mwi_f', 'INT'), T.sample(S, fcs.outputs['Face Index'], T.on(ocmin, 'INT', 'CORNER'), 'INT',
                                                    'CORNER'), 'INT', 'FACE')
    F = T.store(F, '.mwi_fo', T.switch('INT', isreg, fg_f, fo_r), 'INT', 'FACE')
    F = T.store(F, '.mwi_rg1', T.switch('INT', isreg, 0, T.imath('ADD', rid, 1)), 'INT', 'FACE')
    F = T.store(F, '.mwi_newf', True, 'BOOLEAN', 'FACE')
    F = T.store(F, '.mwi_new', True, 'BOOLEAN', 'POINT')
    fo = A('.mwi_fo', 'INT')
    # the old face's material (written after the join, as corners.build does) and smooth flag
    mi = T.node('GeometryNodeInputNamedAttribute', data_type='INT')
    mi.inputs['Name'].default_value = 'material_index'
    F = T.store(F, '.mwi_mat', T.sample(M0, mi.outputs['Attribute'], fo, 'INT', 'FACE'), 'INT', 'FACE')
    sf = T.node('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    sf.inputs['Name'].default_value = 'sharp_face'
    F_s = T.store(F, 'sharp_face', T.sample(M0, sf.outputs['Attribute'], fo, 'BOOLEAN', 'FACE'), 'BOOLEAN', 'FACE')
    no_sf = T.node('GeometryNodeRemoveAttribute')
    T.put(no_sf.inputs['Geometry'], F)
    no_sf.inputs['Name'].default_value = 'sharp_face'
    F = T.switch('GEOMETRY', T.sample(M0, sf.outputs['Exists'], 0, 'BOOLEAN', 'FACE'), no_sf.outputs[0], F_s)
    # face values from the old face; a corner's from its old corner, a new vert's corner mixed from its edge's ends'
    F = cc._slot_nodes(T, gin, F, ('FACE',), {'FACE': (M0, fo, True)})
    F = cc._slot_nodes(T, gin, F, ('CORNER',), {'CORNER': (S, oc, T.b_and(T.b_not(insc),
                                                                           T.cmp('GREATER_EQUAL', oc, 0, 'INT')))})
    F = _slot_mix_nodes(T, gin, F, 'CORNER', S, oa, ob, A('.mwi_tc', 'FLOAT'),
                        T.b_and(insc, T.cmp('GREATER_EQUAL', oa, 0, 'INT'), T.cmp('GREATER_EQUAL', ob, 0, 'INT')))
    # the old faces go, and every edge all of whose faces go (the edges split, the regions' joins; one kept between two
    # of them comes back with the new faces, its values with it) — one deletion: each old face has such an edge; the
    # new faces welded onto the old verts (corners.build's whole-number keys)
    Mr = T.geo('GeometryNodeDeleteGeometry', M, T.b_and(
        T.cmp('GREATER_THAN', T.node('GeometryNodeInputMeshEdgeNeighbors').outputs['Face Count'], 0, 'INT'),
        T.cmp('GREATER_THAN', T.on(T.switch('FLOAT', dl, 0.0, 1.0), 'FLOAT', 'FACE'), 0.999)),
        domain='EDGE', mode='EDGE_FACE').outputs[0]
    J = T.node('GeometryNodeJoinGeometry')
    T.put(J.inputs[0], F)
    T.put(J.inputs[0], Mr)   # (linked last: first in the join, its material list kept)
    sel = T.b_or(A('.mwi_new', 'BOOLEAN'), A('.mwi_vrb', 'BOOLEAN'))
    inn = T.node('GeometryNodeSetPosition')
    T.put(inn.inputs['Geometry'], J.outputs[0])
    T.put(inn.inputs['Selection'], sel)
    T.put(inn.inputs['Position'], T.key3(ovi))
    mbd = T.node('GeometryNodeMergeByDistance')
    T.put(mbd.inputs['Geometry'], inn.outputs[0])
    T.put(mbd.inputs['Selection'], sel)
    mbd.inputs['Mode'].default_value = 'All'
    mbd.inputs['Distance'].default_value = 0.25
    R = T.store(mbd.outputs[0], '.mwi_ovr', T.unkey3(T.position()), 'INT', 'POINT', sel=sel)
    ovr = A('.mwi_ovr', 'INT')
    isnew = T.cmp('GREATER_EQUAL', ovr, nv, 'INT')
    qx2 = T.imath('SUBTRACT', ovr, nv)
    b2 = T.node('GeometryNodeSetPosition')
    T.put(b2.inputs['Geometry'], R)
    T.put(b2.inputs['Selection'], sel)
    T.put(b2.inputs['Position'], T.switch('VECTOR', isnew, T.sample(M0, T.position(), ovr, 'FLOAT_VECTOR', 'POINT'),
                                          T.sample(Q, T.position(), qx2, 'FLOAT_VECTOR', 'POINT')))
    R = b2.outputs[0]
    # the material on the rebuilt faces, where the input has the attribute (as corners.build's section H)
    mi_in = T.sample(M0, mi.outputs['Exists'], 0, 'BOOLEAN', 'FACE')
    mi_now = T.sample(R, mi.outputs['Exists'], 0, 'BOOLEAN', 'FACE')
    mst = T.node('GeometryNodeStoreNamedAttribute', data_type='INT', domain='FACE')
    T.put(mst.inputs['Geometry'], R)
    T.put(mst.inputs['Selection'], A('.mwi_newf', 'BOOLEAN'))
    T.put(mst.inputs['Name'], T.switch('STRING', mi_in, '', 'material_index'))
    T.put(mst.inputs['Value'], A('.mwi_mat', 'INT'))
    no_mi = T.node('GeometryNodeRemoveAttribute')
    T.put(no_mi.inputs['Geometry'], mst.outputs[0])
    no_mi.inputs['Name'].default_value = 'material_index'
    R = T.switch('GEOMETRY', T.b_and(T.b_not(mi_in), mi_now), mst.outputs[0], no_mi.outputs[0])
    # vert values: a welded vert's own; a new one's mixed from its edge's ends
    R = cc._slot_nodes(T, gin, R, ('POINT',), {'POINT': (M0, ovr, T.b_and(sel, T.b_not(isnew)))})
    R = _slot_mix_nodes(T, gin, R, 'POINT', M0, T.sample(Q, qa_f, qx2, 'INT', 'POINT'),
                        T.sample(Q, qb_f, qx2, 'INT', 'POINT'), T.sample(Q, qs_f, qx2, 'FLOAT', 'POINT'),
                        T.b_and(sel, isnew))
    # the lines: an edge between a region's two new faces (tagged as Apply's are: an Apply keeps them, and the step
    # leaves them) — looked at only where both verts were welded, as the edge values below
    er = T.node('GeometryNodeInputMeshEdgeVertices')
    r1, r2 = er.outputs['Vertex Index 1'], er.outputs['Vertex Index 2']
    bw = T.b_and(T.at(sel, r1, 'BOOLEAN', 'POINT'), T.at(sel, r2, 'BOOLEAN', 'POINT'))
    c0 = T.node('GeometryNodeCornersOfEdge')
    T.put(c0.inputs['Edge Index'], T.index())
    c1 = T.node('GeometryNodeCornersOfEdge')
    T.put(c1.inputs['Edge Index'], T.index())
    c1.inputs['Sort Index'].default_value = 1
    f0n = T.node('GeometryNodeFaceOfCorner')
    T.put(f0n.inputs['Corner Index'], c0.outputs['Corner Index'])
    f1n = T.node('GeometryNodeFaceOfCorner')
    T.put(f1n.inputs['Corner Index'], c1.outputs['Corner Index'])
    rg1 = A('.mwi_rg1', 'INT')
    g0 = T.at(rg1, f0n.outputs['Face Index'], 'INT', 'FACE')
    R = T.store(R, '.mwi_al', T.b_and(T.cmp('EQUAL', T.node('GeometryNodeInputMeshEdgeNeighbors').outputs['Face Count'],
                                            2, 'INT'), T.cmp('GREATER_THAN', g0, 0, 'INT'),
                                      T.cmp('EQUAL', g0, T.at(rg1, f1n.outputs['Face Index'], 'INT', 'FACE'), 'INT')),
                'BOOLEAN', 'EDGE', sel=bw)
    al = A('.mwi_al', 'BOOLEAN')
    # edge values: the old edge between the same two verts; a half's (or a part's, two new verts on one edge), the
    # edge it split — a line from a new vert to anywhere else is new
    o_1, o_2 = T.at(ovr, r1, 'INT', 'POINT'), T.at(ovr, r2, 'INT', 'POINT')
    new1, new2 = T.cmp('GREATER_EQUAL', o_1, nv, 'INT'), T.cmp('GREATER_EQUAL', o_2, nv, 'INT')
    qa1 = T.sample(Q, qa_f, T.imath('SUBTRACT', o_1, nv), 'INT', 'POINT')
    qb1 = T.sample(Q, qb_f, T.imath('SUBTRACT', o_1, nv), 'INT', 'POINT')
    qa2 = T.sample(Q, qa_f, T.imath('SUBTRACT', o_2, nv), 'INT', 'POINT')
    qb2 = T.sample(Q, qb_f, T.imath('SUBTRACT', o_2, nv), 'INT', 'POINT')
    ka = T.switch('INT', new1, T.switch('INT', new2, o_1, qa2), qa1)
    kb = T.switch('INT', new1, T.switch('INT', new2, o_2, qb2), qb1)

    def is_end(v, a, b):
        return T.b_or(T.cmp('EQUAL', v, a, 'INT'), T.cmp('EQUAL', v, b, 'INT'))
    part = T.switch('BOOLEAN', new1, T.switch('BOOLEAN', new2, True, is_end(o_1, qa2, qb2)),
                    T.switch('BOOLEAN', new2, is_end(o_2, qa1, qb1), T.b_and(
                        T.cmp('EQUAL', T.imath('MINIMUM', qa1, qb1), T.imath('MINIMUM', qa2, qb2), 'INT'),
                        T.cmp('EQUAL', T.imath('MAXIMUM', qa1, qb1), T.imath('MAXIMUM', qa2, qb2), 'INT'))))
    R = T.store(R, '.mwi_re1', T.switch('INT', part, 0, cc._look(T, EK, pair(ka, kb))), 'INT', 'EDGE',
                sel=T.b_and(bw, T.b_not(al)))   # (+1: 0, none — what an edge not looked at keeps)
    re1 = A('.mwi_re1', 'INT')
    re_ = T.imath('SUBTRACT', re1, 1)
    eb = T.cmp('GREATER_THAN', re1, 0, 'INT')
    R = cc._slot_nodes(T, gin, R, ('EDGE',), {'EDGE': (S, re_, eb)})
    for mark in _EDGE_MARKS:
        na = T.node('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
        na.inputs['Name'].default_value = mark
        st = T.store(R, mark, T.sample(S, na.outputs['Attribute'], re_, 'BOOLEAN', 'EDGE'), 'BOOLEAN', 'EDGE', sel=eb)
        R = T.switch('GEOMETRY', T.sample(M0, na.outputs['Exists'], 0, 'BOOLEAN', 'EDGE'), R, st)
    R = T.store(R, cc.CONNECTOR, True, 'BOOLEAN', 'EDGE', sel=al)
    rm = T.node('GeometryNodeRemoveAttribute')
    T.put(rm.inputs['Geometry'], R)
    rm.inputs['Pattern Mode'].default_value = 'Wildcard'
    rm.inputs['Name'].default_value = '.mwi_*'
    # (no region planned: the mesh as it came, nothing past here run — a single value, unlike all_ok, which needs
    # the fill)
    ncn = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
    T.put(ncn.inputs['Geometry'], Pl)
    ncur = ncn.outputs['Spline Count']
    nmu = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
    T.put(nmu.inputs['Geometry'], Mu)
    some = T.b_or(T.cmp('GREATER_THAN', ncur, 0, 'INT'), T.cmp('GREATER_THAN', nmu.outputs['Spline Count'], 0, 'INT'))
    T.put(gout.inputs['Geometry'], T.switch('GEOMETRY', some, M0, T.switch('GEOMETRY', all_ok, M0, rm.outputs[0])))
    T.put(gout.inputs['Changed'], T.switch('BOOLEAN', some, False, all_ok))
    # (every region pass 1 took rebuilt: Plan's two outlines a region, Multi's first face of each)
    nmr = T.sample(Mu2, T.acc(T.switch('INT', T.cmp('EQUAL', A('.mwi_fk', 'INT'), 0, 'INT'), 0, 1), 0, 'INT', 'CURVE'), 0,
                   'INT', 'CURVE')
    T.put(gout.inputs['Done'], T.switch('BOOLEAN', some, False, T.b_and(all_ok, T.cmp(
        'EQUAL', T.imath('ADD', T.imath('DIVIDE_FLOOR', ncur, 2), nmr), gin.outputs['Regions'], 'INT'))))
    return ng
