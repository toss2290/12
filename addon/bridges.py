"""Bool Anchor (live) for every flat face round cuts (Ryuu, 2026-11-02: "connect the edge to the nearest edge ... the
shortest connection possible", "an edge-to-edge basically, not from corner to corner", "they need to go to literally
an opposite side of where the cut is"; then, with circles: "you gotta do the same for all cuts, circle could be run
from the vert that is the closest to the edge", "connect the shortest route", a cut landing on a connector moves it):
every cut gets two connectors, from two opposite sides of it (two sides a quarter turn apart where no opposite pair is
left). A side's starts away from the cut's corners (the middle, or a little off it), runs square to the side and stops
at the nearest edge in front of it — the part's outline or another cut — landing there away from the corners too; one
that meets a circle comes straight in to the circle's vert it lands on instead (its start slid along the side). A
circle's leaves one of its verts straight out from the circle's middle, along the vert's own normal: at 90 deg to the
line across the vert (Ryuu, 2026-11-04: "that line going away from it should be at 90 degrees to that line ... the
least possible way to distort any bevels") — the vert whose line meets the edge it runs to soonest, meeting it no
steeper than _EDGE_SLANT off square; to another circle, vert to vert, the pair whose line is the most nearly at 90 deg
at both ends ("balanced ... as close to 90 degrees on both circles as possible"). A corner's zone is the lesser of a
quarter of the side and Margin (MeshWorks sets it from the level's bevel). Two cuts' connectors the two ways along one
line count once (a circle's kept). Two that cross or end on one spot: the longer goes and its cut takes its next best,
up to _ROUNDS plans.
_plan_group plans them on corners.build's outlines (each region round its holes); _faces_group walks the region's
outline with the connectors' ends put in and comes out with its faces, one curve each, ready for the fill."""
import math

try:
    from . import anchors as an
    from . import corners as cc
except ImportError:   # (a bench: the scratch copy next to the installed add-on)
    from MeshWorks.addon import anchors as an
    from MeshWorks.addon import corners as cc

K = 9                                  # start points tried along each side of a cut
_SECTORS = 8                           # which way a connector leaves its cut, in eighths: opposite ways are 4 apart
_COS_FACE = 0.7                        # two circles' verts joined only with the line between them within ~45 deg of
                                       # both verts' own normals
_EDGE_SLANT = 45.0                     # a line from (or to) a circle meets a straight edge no steeper than this off
                                       # square (Ryuu, 2026-11-04: "it will not distort the bevel unless it's really,
                                       # really ... steep. There should be angle limit on these")
_COS_EDGE = math.cos(math.radians(_EDGE_SLANT))
_ANTI = -0.9                           # two cuts' connectors between them this near opposite ways: one connection
_ROUNDS = 4                            # plans tried, each without the longer of two connectors that cross or meet
# (2026-12-06: every circle vert tried to every edge of its face, and every line and ray checked against every edge,
# ran Blender out of memory on a plate with 8 x 8 round holes in one face — 2.4M copies, then 6M. Now a cut's circle
# verts are still tried to every outline of its face, as before — none left out for being far — but only those that
# can still come out best: each outline by the verts that face it, at the points that face the cut back, to a circle
# only those as square as a first pair already joined (on a round cut: a run of them round it); two circles with a
# third standing squarely between them, every try of theirs through its middle, not tried at all. A line's way and a
# ray's first edge are looked for only among the outlines whose bounding circle it passes near: a line through the
# middle of a round cut stopped there at once, its own convex cut and the convex circle it comes in to not looked
# through. The same lines as before: every try that can win or tie still tried, every line that can be picked checked)
_FLOOR = 1e-4                          # (a circle's tries: kept down to the first pair's cosine less this — rounding)
_FIRST = 16                            # a line's way (a ray's first edge) looked for first among this many outlines
                                       # nearest its cut, then among the rest it can reach, if it needs to; a cut that
                                       # stops a line at once, or stands between two circles, among as many
_SEARCH = 12                           # halvings in counting a cut's outlines within reach: up to 4095 in a region
_OUT = 0.1                             # a line leaves (comes in to) a convex cut this far outward of its sides there
                                       # at least (a cosine): it can't meet that cut anywhere else
_CLEAN_ANGLE = an._CLEAN_ANGLE
_CORNER = an._CORNER
_ROUND_TURN = an._ROUND_TURN
_BIG = cc._BIG
_BIGI = cc._BIGI


def _region_fields(T, C):
    '''On the outlines C, per point: its segment to the next point (.mwb_d, .mwb_len, .mwb_b / .mwb_pb / .mwb_vb /
       .mwb_cpb: the far end's layout place, 3D place, input vert, point), the face side of it (.mwb_n; .mwb_nr the
       one before; .mwb_vn the point's own, between them), the turn there (.mwb_turn; .mwb_cor a corner, .mwb_corn
       the far end one), its side (.mwb_sk), whether its outline is a ring (.mwb_rnd), its curve and place there
       (.mwb_ci, .mwb_kin), and per region: eps, how many holes (.mwb_nh), every outline closed (.mwb_cyc).'''
    A = T.attr
    lay = A('.mwcc_lay', 'FLOAT_VECTOR')
    gp = A('.mwcc_gp', 'INT')
    C = T.store(C, '.mwb_nx', an._offset(T, 1), 'INT', 'POINT')
    nx = A('.mwb_nx', 'INT')
    C = T.store(C, '.mwb_b', T.at(lay, nx, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_pb', T.at(A('.mwcc_p', 'FLOAT_VECTOR'), nx, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_vb', T.at(A('.mwcc_ovi', 'INT'), nx, 'INT', 'POINT'), 'INT', 'POINT')
    C = T.store(C, '.mwb_cpb', nx, 'INT', 'POINT')
    C = T.store(C, '.mwb_d', T.vmath('SUBTRACT', A('.mwb_b', 'FLOAT_VECTOR'), lay), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_dr', T.vmath('SUBTRACT', lay, T.at(lay, an._offset(T, -1), 'FLOAT_VECTOR', 'POINT')),
                'FLOAT_VECTOR', 'POINT')
    d, dr = A('.mwb_d', 'FLOAT_VECTOR'), A('.mwb_dr', 'FLOAT_VECTOR')
    C = T.store(C, '.mwb_len', T.vmath('LENGTH', d), 'FLOAT', 'POINT')
    C = T.store(C, '.mwb_n', an._vx(T, T.vmath('NORMALIZE', d)), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_nr', an._vx(T, T.vmath('NORMALIZE', dr)), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_vn', T.vmath('NORMALIZE', T.vmath('ADD', A('.mwb_n', 'FLOAT_VECTOR'), A('.mwb_nr', 'FLOAT_VECTOR'))),
                'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_vnb', T.at(A('.mwb_vn', 'FLOAT_VECTOR'), nx, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
    C = T.store(C, '.mwb_ang', T.math('ABSOLUTE', T.math('ARCTAN2', an._cz(T, dr, d), T.vmath('DOT_PRODUCT', dr, d))),
                'FLOAT', 'POINT')
    ang = A('.mwb_ang', 'FLOAT')
    C = T.store(C, '.mwb_turn', T.cmp('GREATER_THAN', ang, _CLEAN_ANGLE), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwb_cor', T.cmp('GREATER_THAN', ang, _CORNER), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwb_corn', T.at(A('.mwb_cor', 'BOOLEAN'), nx, 'BOOLEAN', 'POINT'), 'BOOLEAN', 'POINT')
    # sides (anchors._anchor_group's): the runs between turning points
    ci, kin = an._curve_fields(T)
    turn = A('.mwb_turn', 'BOOLEAN')
    tf = T.switch('INT', turn, 0, 1)
    C = T.store(C, '.mwb_pre', T.acc(tf, ci, 'INT', 'POINT', 'Leading'), 'INT', 'POINT')
    C = T.store(C, '.mwb_nt', T.acc(tf, ci, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    pre, nt = A('.mwb_pre', 'INT'), A('.mwb_nt', 'INT')
    side = T.switch('INT', T.cmp('GREATER_THAN', pre, 0, 'INT'), nt, pre)
    C = T.store(C, '.mwb_sk', T.imath('ADD', T.imath('MULTIPLY', ci, 65536), side), 'INT', 'POINT')
    C = T.store(C, '.mwb_sl', T.acc(A('.mwb_len', 'FLOAT'), A('.mwb_sk', 'INT'), 'FLOAT', 'POINT', 'Total'),
                'FLOAT', 'POINT')
    # the side's middle (its one turning point, where it starts, and the far end of its last segment, where it ends):
    # a side an in-line vert splits still has its middle there, not its pieces'
    sk_ = A('.mwb_sk', 'INT')
    s0 = T.acc(T.switch('VECTOR', turn, T.xyz(0.0, 0.0, 0.0), lay), sk_, 'FLOAT_VECTOR', 'POINT', 'Total')
    s1 = T.acc(T.switch('VECTOR', T.at(turn, nx, 'BOOLEAN', 'POINT'), T.xyz(0.0, 0.0, 0.0), A('.mwb_b', 'FLOAT_VECTOR')),
               sk_, 'FLOAT_VECTOR', 'POINT', 'Total')
    C = T.store(C, '.mwb_sm', T.vmath('SCALE', T.vmath('ADD', s0, s1), scale=0.5), 'FLOAT_VECTOR', 'POINT')
    sl = A('.mwb_sl', 'FLOAT')
    smax = T.minmax(T.switch('FLOAT', turn, 0.0, sl), ci, 'FLOAT', 'POINT', 'Max')
    smin = T.minmax(T.switch('FLOAT', turn, _BIG, sl), ci, 'FLOAT', 'POINT', 'Min')
    amax = T.minmax(T.switch('FLOAT', turn, 0.0, ang), ci, 'FLOAT', 'POINT', 'Max')
    C = T.store(C, '.mwb_rnd', T.b_and(T.cmp('GREATER_EQUAL', nt, 12, 'INT'), T.cmp('LESS_THAN', amax, _ROUND_TURN),
                                       T.cmp('LESS_EQUAL', smax, T.math('MULTIPLY', smin, 3.0))), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwb_ci', ci, 'INT', 'POINT')
    C = T.store(C, '.mwb_kin', kin, 'INT', 'POINT')
    span = T.minmax(T.vmath('LENGTH', lay), gp, 'FLOAT', 'POINT', 'Max')
    C = T.store(C, '.mwb_eps', T.math('MAXIMUM', T.math('MULTIPLY', span, 2e-5), 1e-6), 'FLOAT', 'POINT')
    hole0 = T.b_and(T.b_not(A('.mwcc_outer', 'BOOLEAN')), T.cmp('EQUAL', kin, 0, 'INT'))
    C = T.store(C, '.mwb_nh', T.acc(T.switch('INT', hole0, 0, 1), gp, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    cyc = T.node('GeometryNodeInputSplineCyclic').outputs[0]
    C = T.store(C, '.mwb_cyc', T.cmp('EQUAL', T.minmax(T.switch('INT', cyc, 0, 1), gp, 'INT', 'POINT', 'Min'), 1, 'INT'),
                'BOOLEAN', 'POINT')
    return C


def _ring_fields(T, C):
    '''A round array's face (Ryuu, 2026-12-15: "for arrays, whenever a radial array is enabled, you need to switch to a
       different algo"; "the connection between the circles is going to be circular going around, and only two circles
       going to be connected to the edge"): on the outlines C, per point — .mwb_rk its hole's copy in the array (the
       highest cc.RING_MARK of its points': the pocket's walls carry the cutter's; -1 off a ring and on the face's
       outline), .mwb_rn its region's holes, and .mwb_ring: every hole of its region one array's, each copy once, 3 or
       more (a copy lost to the outline or merged with another, or two arrays in one face: planned as any other).'''
    A = T.attr
    gp = A('.mwcc_gp', 'INT')
    crg = T.minmax(A('.mwcc_rg', 'INT'), A('.mwb_ci', 'INT'), 'INT', 'POINT', 'Max')
    hole = T.b_not(A('.mwcc_outer', 'BOOLEAN'))
    mk = T.b_and(hole, T.cmp('GREATER_THAN', crg, 0, 'INT'))
    C = T.store(C, '.mwb_rk', T.switch('INT', mk, -1, T.imath('FLOORED_MODULO', T.imath('SUBTRACT', crg, 1),
                                                                 cc.RING_BASE)), 'INT', 'POINT')
    C = T.store(C, '.mwb_rc', T.switch('INT', mk, 0, T.imath('DIVIDE_FLOOR', crg, cc.RING_BASE)), 'INT', 'POINT')
    rk, rc, nh = A('.mwb_rk', 'INT'), A('.mwb_rc', 'INT'), A('.mwb_nh', 'INT')
    first = T.b_and(hole, T.cmp('EQUAL', A('.mwb_kin', 'INT'), 0, 'INT'))   # (each hole once)

    def tot(v):
        return T.acc(T.switch('INT', first, 0, v), gp, 'INT', 'POINT', 'Total')
    n1 = T.imath('SUBTRACT', nh, 1)
    w1 = T.imath('DIVIDE_FLOOR', T.imath('MULTIPLY', nh, n1), 2)   # 0 + 1 + ... + (n - 1), and their squares'
    w2 = T.imath('DIVIDE_FLOOR', T.imath('MULTIPLY', T.imath('MULTIPLY', nh, n1),
                                         T.imath('SUBTRACT', T.imath('MULTIPLY', nh, 2), 1)), 6)
    ring = T.b_and(T.cmp('GREATER_EQUAL', nh, 3, 'INT'),
                   T.cmp('EQUAL', tot(T.switch('INT', T.cmp('GREATER_EQUAL', rk, 0, 'INT'), 0, 1)), nh, 'INT'),
                   T.cmp('EQUAL', T.minmax(T.switch('INT', first, _BIGI, rc), gp, 'INT', 'POINT', 'Min'), nh, 'INT'),
                   T.cmp('EQUAL', T.minmax(T.switch('INT', first, -1, rc), gp, 'INT', 'POINT', 'Max'), nh, 'INT'),
                   T.cmp('EQUAL', tot(rk), w1, 'INT'), T.cmp('EQUAL', tot(T.imath('MULTIPLY', rk, rk)), w2, 'INT'))
    C = T.store(C, '.mwb_ring', ring, 'BOOLEAN', 'POINT')
    return T.store(C, '.mwb_rn', nh, 'INT', 'POINT')


def _target_attrs(T, G, P):
    '''On G (each with .mwb_g: a point of P, the segment there), that segment's values as .mwt_*.'''
    A = T.attr
    g = A('.mwb_g', 'INT')
    for name, dt in (('.mwb_ci', 'INT'), ('.mwb_len', 'FLOAT'), ('.mwb_cor', 'BOOLEAN'), ('.mwb_corn', 'BOOLEAN'),
                     ('.mwb_rnd', 'BOOLEAN'), ('.mwcc_ovi', 'INT'), ('.mwb_vb', 'INT'), ('.mwcc_p', 'FLOAT_VECTOR'),
                     ('.mwb_pb', 'FLOAT_VECTOR'), ('.mwb_cp', 'INT'), ('.mwb_cpb', 'INT'), ('.mwb_kin', 'INT'),
                     ('.mwcc_lay', 'FLOAT_VECTOR'), ('.mwb_b', 'FLOAT_VECTOR')):
        G = T.store(G, '.mwt_' + name.split('_', 1)[1], T.sample(P, A(name, dt), g, dt, 'POINT'), dt, 'POINT')
    return G


def _clear_at(T, s_, margin, tv=None):
    '''Is s_ along the segment (.mwt_*; tv: its values as fields instead — len, rnd, cor, corn) clear of its corners'
       zones (a ring's anywhere)?'''
    A = T.attr
    l2, r2, c2, cn2 = tv or (A('.mwt_len', 'FLOAT'), A('.mwt_rnd', 'BOOLEAN'), A('.mwt_cor', 'BOOLEAN'),
                             A('.mwt_corn', 'BOOLEAN'))
    z2 = T.math('MINIMUM', T.math('MULTIPLY', l2, 0.25), margin)
    sa, sb = T.math('MULTIPLY', s_, l2), T.math('MULTIPLY', T.math('SUBTRACT', 1.0, s_), l2)
    return T.b_or(r2, T.b_and(T.b_or(T.b_not(c2), T.cmp('GREATER_EQUAL', sa, z2)),
                              T.b_or(T.b_not(cn2), T.cmp('GREATER_EQUAL', sb, z2))))


def _land_q(T, s_, l2, r2, eps, hitp, ta, tb_):
    '''_land's end place as a field: s_ along a segment l2 long (r2 a ring's), from ta to tb_, hitp mid-edge.'''
    sa, sb = T.math('MULTIPLY', s_, l2), T.math('MULTIPLY', T.math('SUBTRACT', 1.0, s_), l2)
    tv = T.b_or(r2, T.b_or(T.cmp('LESS_EQUAL', sa, eps), T.cmp('LESS_EQUAL', sb, eps)))
    tb = T.switch('BOOLEAN', r2, T.cmp('LESS_EQUAL', sb, eps), T.cmp('GREATER_EQUAL', s_, 0.5))
    return T.switch('VECTOR', tv, hitp, T.switch('VECTOR', tb, ta, tb_))


def _land(T, G, s_, hitp):
    '''Where each of G ends on its segment (.mwt_*) at s_ (stored, .mwb_s): a ring's nearer vert, a vert within eps,
       else mid-edge at hitp — .mwb_tv (on a vert), .mwb_tb (the segment's far one), .mwb_q (its place).'''
    A = T.attr
    eps = A('.mwb_eps', 'FLOAT')
    G = T.store(G, '.mwb_s', s_, 'FLOAT', 'POINT')
    s_ = A('.mwb_s', 'FLOAT')
    l2, r2 = A('.mwt_len', 'FLOAT'), A('.mwt_rnd', 'BOOLEAN')
    sa, sb = T.math('MULTIPLY', s_, l2), T.math('MULTIPLY', T.math('SUBTRACT', 1.0, s_), l2)
    G = T.store(G, '.mwb_tv', T.b_or(r2, T.b_or(T.cmp('LESS_EQUAL', sa, eps), T.cmp('LESS_EQUAL', sb, eps))),
                'BOOLEAN', 'POINT')
    G = T.store(G, '.mwb_tb', T.switch('BOOLEAN', r2, T.cmp('LESS_EQUAL', sb, eps), T.cmp('GREATER_EQUAL', s_, 0.5)),
                'BOOLEAN', 'POINT')
    tv, tb = A('.mwb_tv', 'BOOLEAN'), A('.mwb_tb', 'BOOLEAN')
    G = T.store(G, '.mwb_q', T.switch('VECTOR', tv, hitp, T.switch('VECTOR', tb, A('.mwt_lay', 'FLOAT_VECTOR'),
                                                                   A('.mwt_b', 'FLOAT_VECTOR'))), 'FLOAT_VECTOR', 'POINT')
    return G


def _radial_in(T, H, P, margin):
    '''Each of H (a side's ray, landed by _land) that met a circle: the line turned to come straight in to the ring's
       vert it lands on, along that vert's own normal (at 90 deg to the line across the vert; Ryuu, 2026-11-04) —
       .mwb_o / .mwb_f its start slid along its own segment to where that line meets it, .mwb_dir its way, .mwb_mid
       how far it starts from its side's middle; .mwb_ok off where that start is off the segment or in a corner's
       zone, or the line meets the side steeper than _EDGE_SLANT off square. The rest as they were.'''
    A = T.attr
    g = A('.mwb_g', 'INT')
    lay, ln, eps = A('.mwcc_lay', 'FLOAT_VECTOR'), A('.mwb_len', 'FLOAT'), A('.mwb_eps', 'FLOAT')
    ring = A('.mwt_rnd', 'BOOLEAN')
    H = T.store(H, '.mwb_vq', T.switch('VECTOR', A('.mwb_tb', 'BOOLEAN'),
                                        T.sample(P, A('.mwb_vn', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT'),
                                        T.sample(P, A('.mwb_vnb', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT')),
                'FLOAT_VECTOR', 'POINT')
    vq, nside, q_ = A('.mwb_vq', 'FLOAT_VECTOR'), A('.mwb_n', 'FLOAT_VECTOR'), A('.mwb_q', 'FLOAT_VECTOR')
    # (hc: how square the vert's normal meets this side, a cosine; hh: how far in front of it the vert is)
    H = T.store(H, '.mwb_hc', T.math('MULTIPLY', T.vmath('DOT_PRODUCT', vq, nside), -1.0), 'FLOAT', 'POINT')
    H = T.store(H, '.mwb_hh', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', q_, lay), nside), 'FLOAT', 'POINT')
    hc, hh = A('.mwb_hc', 'FLOAT'), A('.mwb_hh', 'FLOAT')
    H = T.store(H, '.mwb_o2', T.vmath('ADD', q_, T.vmath('SCALE', vq, scale=T.math('DIVIDE', hh, T.math('MAXIMUM', hc,
                                                                                                         1e-6)))),
                'FLOAT_VECTOR', 'POINT')
    o2 = A('.mwb_o2', 'FLOAT_VECTOR')
    H = T.store(H, '.mwb_f2', T.math('DIVIDE', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', o2, lay), A('.mwb_d', 'FLOAT_VECTOR')),
                                     T.math('MAXIMUM', T.math('MULTIPLY', ln, ln), 1e-30)), 'FLOAT', 'POINT')
    f2 = A('.mwb_f2', 'FLOAT')
    u2 = T.math('MULTIPLY', f2, ln)
    v2 = T.math('SUBTRACT', ln, u2)
    zone = T.math('MINIMUM', T.math('MULTIPLY', ln, 0.25), margin)
    e4 = T.math('MULTIPLY', eps, 4.0)
    ok2 = T.b_and(T.cmp('GREATER_EQUAL', hc, _COS_EDGE), T.cmp('GREATER_THAN', hh, eps),
                  T.cmp('GREATER_THAN', u2, e4), T.cmp('GREATER_THAN', v2, e4),
                  T.b_or(T.b_not(A('.mwb_cor', 'BOOLEAN')), T.cmp('GREATER_EQUAL', u2, zone)),
                  T.b_or(T.b_not(A('.mwb_corn', 'BOOLEAN')), T.cmp('GREATER_EQUAL', v2, zone)))
    H = T.store(H, '.mwb_ok', T.b_and(A('.mwb_ok', 'BOOLEAN'), T.b_or(T.b_not(ring), ok2)), 'BOOLEAN', 'POINT')
    H = T.store(H, '.mwb_o', T.switch('VECTOR', ring, A('.mwb_o', 'FLOAT_VECTOR'), o2), 'FLOAT_VECTOR', 'POINT')
    H = T.store(H, '.mwb_f', T.switch('FLOAT', ring, A('.mwb_f', 'FLOAT'), f2), 'FLOAT', 'POINT')
    H = T.store(H, '.mwb_dir', T.switch('VECTOR', ring, A('.mwb_dir', 'FLOAT_VECTOR'), T.vmath('SCALE', vq, scale=-1.0)),
                'FLOAT_VECTOR', 'POINT')
    return T.store(H, '.mwb_mid', T.vmath('DISTANCE', A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_sm', 'FLOAT_VECTOR')),
                   'FLOAT', 'POINT')


def _crossing(T, Q, P, pre='.mwb_'):
    '''Each of Q (a ray from .mwb_o along .mwb_dir, against the segment of P at .mwb_g), under {pre}: t how far
       along the ray it is met, s where along the segment, hit met at all (ahead, within the segment).'''
    A = T.attr
    g = A('.mwb_g', 'INT')
    o, dr_ = A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_dir', 'FLOAT_VECTOR')
    a2 = T.sample(P, A('.mwcc_lay', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT')
    e2 = T.sample(P, A('.mwb_d', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT')
    Q = T.store(Q, pre + 'den', an._cz(T, dr_, e2), 'FLOAT', 'POINT')
    den = A(pre + 'den', 'FLOAT')
    w = T.vmath('SUBTRACT', a2, o)
    Q = T.store(Q, pre + 't', T.math('DIVIDE', an._cz(T, w, e2), den), 'FLOAT', 'POINT')
    Q = T.store(Q, pre + 's', T.math('DIVIDE', an._cz(T, w, dr_), den), 'FLOAT', 'POINT')
    t, s_ = A(pre + 't', 'FLOAT'), A(pre + 's', 'FLOAT')
    hit = T.b_and(T.cmp('GREATER_EQUAL', T.math('ABSOLUTE', den), 1e-12), T.cmp('GREATER_EQUAL', s_, -1e-7),
                  T.cmp('LESS_EQUAL', s_, 1.0 + 1e-7), T.cmp('GREATER_THAN', t, A('.mwb_eps', 'FLOAT')))
    return T.store(Q, pre + 'hit', hit, 'BOOLEAN', 'POINT')


def _dup(T, G, amount):
    d = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(d.inputs['Geometry'], G)
    T.put(d.inputs['Amount'], amount)
    return d.outputs['Geometry'], d.outputs['Duplicate Index']


def _sorted(T, G, weight, group=None):
    srt = T.node('GeometryNodeSortElements', domain='POINT')
    T.put(srt.inputs['Geometry'], G)
    if group is not None:
        T.put(srt.inputs['Group ID'], group)
    T.put(srt.inputs['Sort Weight'], weight)
    return srt.outputs[0]


def _sep(T, G, sel):
    return T.geo('GeometryNodeSeparateGeometry', G, sel, domain='POINT').outputs['Selection']


def _slim(T, G, names):
    '''A copy of G's points with only the named values (each point where it was in G; no place): what a step that
       copies every point many times takes, without the rest of G's values in every copy.'''
    n = T.node('GeometryNodeAttributeDomainSize', component='POINTCLOUD')
    T.put(n.inputs['Geometry'], G)
    pts = T.node('GeometryNodePoints')
    T.put(pts.inputs['Count'], n.outputs['Point Count'])
    S = pts.outputs['Points']
    for name, dt in names:
        S = T.store(S, name, T.sample(G, T.attr(name, dt), T.index(), dt, 'POINT'), dt, 'POINT')
    return S


def _outlines(T, P):
    '''The outlines of P (the regions' points, by region, each outline's together), each as one point, O: its
       bounding circle in the layout (.mwo_c its middle, .mwo_r the farthest of its points from there — every segment
       of it lies inside), its points (.mwo_np, the first .mwb_c0), its region's first outline and how many (.mwo_st,
       .mwo_n); on P each point's outline (.mwb_oi). Then per cut (a hole of a closed region) every outline of its
       region, nearest first — AL: .mwl_a the cut, .mwl_c the outline, .mwl_key how near its circle comes to the
       cut's middle (|cC - cA| - rC: an outline met within d of the cut's middle has a key of d at most), .mwl_self
       the cut itself; on O its first in AL and how many (.mwo_al, .mwo_aln) — and KL, the outlines its circle verts
       are tried to: every one of its region but itself (a cut with circle verts or gentle turns). On O too: its
       circle verts and gentle turns (step 3's Verts: the first .mwo_vs, how many .mwo_vn), and how far its middle is
       inside every one of its sides' lines, the least (.mwo_ir: a cut's middle within all of them — a round cut's —
       has a circle that big all inside the cut; else 0 or less), and whether it turns one way only (.mwo_cv: convex,
       all of it on one side of each of its sides' lines), the least turn from one point's normal to the next's
       (.mwo_tm); and the turn of its first point's normal (.mwo_a0) and which way its normals turn from there
       (.mwo_sg: 1 / -1). Out: P, O, AL, KL.'''
    A = T.attr
    ci, gp = A('.mwb_ci', 'INT'), A('.mwcc_gp', 'INT')
    lay = A('.mwcc_lay', 'FLOAT_VECTOR')
    first = T.cmp('EQUAL', T.index(), A('.mwb_c0', 'INT'), 'INT')
    P = T.store(P, '.mwb_oi', T.imath('SUBTRACT', T.acc(T.switch('INT', first, 0, 1), 0, 'INT', 'POINT', 'Leading'), 1),
                'INT', 'POINT')
    P = T.store(P, '.mwo_c', T.mean(lay, ci, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
    P = T.store(P, '.mwo_r', T.minmax(T.vmath('DISTANCE', lay, A('.mwo_c', 'FLOAT_VECTOR')), ci, 'FLOAT', 'POINT', 'Max'),
                'FLOAT', 'POINT')
    P = T.store(P, '.mwo_np', T.acc(1, ci, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    # (step 3's Verts, as _plan_group picks them: their place there — the points before, the first of each outline's)
    vsrc = T.b_and(T.b_not(A('.mwcc_outer', 'BOOLEAN')), A('.mwb_cyc', 'BOOLEAN'), A('.mwb_turn', 'BOOLEAN'),
                   T.b_or(A('.mwb_rnd', 'BOOLEAN'), T.b_not(A('.mwb_cor', 'BOOLEAN'))))
    vs1 = T.switch('INT', vsrc, 0, 1)
    P = T.store(P, '.mwo_vs', T.acc(vs1, 0, 'INT', 'POINT', 'Trailing'), 'INT', 'POINT')
    P = T.store(P, '.mwo_vn', T.acc(vs1, ci, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    P = T.store(P, '.mwo_ir', T.minmax(T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', lay, A('.mwo_c', 'FLOAT_VECTOR')),
                                                A('.mwb_n', 'FLOAT_VECTOR')), ci, 'FLOAT', 'POINT', 'Min'),
                'FLOAT', 'POINT')
    vn_, vnb = A('.mwb_vn', 'FLOAT_VECTOR'), A('.mwb_vnb', 'FLOAT_VECTOR')
    P = T.store(P, '.mwo_tm', T.minmax(T.math('ARCTAN2', T.math('ABSOLUTE', an._cz(T, vn_, vnb)), T.vmath(
        'DOT_PRODUCT', vn_, vnb)), ci, 'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    cz = an._cz(T, A('.mwb_dr', 'FLOAT_VECTOR'), A('.mwb_d', 'FLOAT_VECTOR'))
    P = T.store(P, '.mwo_cv', T.b_or(T.cmp('GREATER_EQUAL', T.minmax(cz, ci, 'FLOAT', 'POINT', 'Min'), 0.0),
                                     T.cmp('LESS_EQUAL', T.minmax(cz, ci, 'FLOAT', 'POINT', 'Max'), 0.0)), 'BOOLEAN', 'POINT')
    O = _sep(T, P, T.cmp('EQUAL', T.index(), A('.mwb_c0', 'INT'), 'INT'))
    rm = T.node('GeometryNodeRemoveAttribute')   # (P as it was, but for .mwb_oi)
    T.put(rm.inputs['Geometry'], P)
    rm.inputs['Pattern Mode'].default_value = 'Wildcard'
    rm.inputs['Name'].default_value = '.mwo_*'
    P = rm.outputs[0]
    O = T.store(O, '.mwo_i', T.index(), 'INT', 'POINT')
    vn0 = T.sep(A('.mwb_vn', 'FLOAT_VECTOR'))
    O = T.store(O, '.mwo_a0', T.math('ARCTAN2', vn0[1], vn0[0]), 'FLOAT', 'POINT')
    vn1 = T.sample(P, A('.mwb_vn', 'FLOAT_VECTOR'), T.imath('ADD', A('.mwb_c0', 'INT'), 1), 'FLOAT_VECTOR', 'POINT')
    O = T.store(O, '.mwo_sg', T.switch('FLOAT', T.cmp('LESS_THAN', an._cz(T, A('.mwb_vn', 'FLOAT_VECTOR'), vn1), 0.0), 1.0,
                                       -1.0), 'FLOAT', 'POINT')
    O = T.store(O, '.mwo_st', T.minmax(T.index(), gp, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    O = T.store(O, '.mwo_n', T.acc(1, gp, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    src = T.b_and(T.b_not(A('.mwcc_outer', 'BOOLEAN')), A('.mwb_cyc', 'BOOLEAN'))
    O = T.store(O, '.mwo_aln', T.switch('INT', src, 0, A('.mwo_n', 'INT')), 'INT', 'POINT')
    aln = A('.mwo_aln', 'INT')
    O = T.store(O, '.mwo_al', T.imath('SUBTRACT', T.acc(aln, 0, 'INT', 'POINT', 'Leading'), aln), 'INT', 'POINT')
    # AL: each cut once per outline of its region, then nearest first (sorted by the key, then — keeping that order —
    # by the cut)
    OA = _slim(T, _sep(T, O, T.cmp('GREATER_THAN', aln, 0, 'INT')),
               (('.mwo_i', 'INT'), ('.mwo_c', 'FLOAT_VECTOR'), ('.mwo_st', 'INT'), ('.mwo_n', 'INT')))
    AL, jd = _dup(T, OA, A('.mwo_n', 'INT'))
    AL = T.store(AL, '.mwl_a', A('.mwo_i', 'INT'), 'INT', 'POINT')
    AL = T.store(AL, '.mwl_c', T.imath('ADD', A('.mwo_st', 'INT'), jd), 'INT', 'POINT')
    c, a = A('.mwl_c', 'INT'), A('.mwl_a', 'INT')
    to_c = T.vmath('SUBTRACT', T.sample(O, A('.mwo_c', 'FLOAT_VECTOR'), c, 'FLOAT_VECTOR', 'POINT'),
                   A('.mwo_c', 'FLOAT_VECTOR'))
    AL = T.store(AL, '.mwl_key', T.math('SUBTRACT', T.vmath('LENGTH', to_c),
                                        T.sample(O, A('.mwo_r', 'FLOAT'), c, 'FLOAT', 'POINT')), 'FLOAT', 'POINT')
    AL = T.store(AL, '.mwl_self', T.cmp('EQUAL', c, a, 'INT'), 'BOOLEAN', 'POINT')
    key = A('.mwl_key', 'FLOAT')
    AL = _sorted(T, _sorted(T, AL, key), a)
    # KL: the outlines a cut's circle verts are tried to — every one of its region but itself, as before (a cut
    # without circle verts or gentle turns: none)
    KL = _sep(T, AL, T.b_and(T.b_not(A('.mwl_self', 'BOOLEAN')), T.cmp('GREATER_THAN', T.sample(
        O, A('.mwo_vn', 'INT'), a, 'INT', 'POINT'), 0, 'INT')))
    return P, O, AL, KL


def _new_sub(tag, ins, outs):
    '''A helper group of the plan's (each made once a build, used where it's needed: a big tree costs more a link):
       its inputs and outputs, (name, socket kind) each. Out: the group, its writer, its input and output nodes.'''
    ng = cc._sub(tag)
    s = ng.interface
    for nm, kind in ins:
        s.new_socket(nm, in_out='INPUT', socket_type='NodeSocket' + kind)
    for nm, kind in outs:
        s.new_socket(nm, in_out='OUTPUT', socket_type='NodeSocket' + kind)
    T = cc._T(ng)
    return ng, T, T.node('NodeGroupInput'), T.node('NodeGroupOutput')


def _call(T, ng, ins):
    '''A node of helper group ng, its inputs from ins: its outputs.'''
    nd = T.node('GeometryNodeGroup')
    nd.node_tree = ng
    for k, v in ins.items():
        T.put(nd.inputs[k], v)
    return nd.outputs


def _reach_group():
    '''Within: how many of AL's Count keys from Start on (a cut's outlines, nearest first) are within Reach — halving
       the count, _SEARCH times.'''
    ng, T, gin, gout = _new_sub('multi reach', (('AL', 'Geometry'), ('Start', 'Int'), ('Count', 'Int'),
                                                ('Reach', 'Float')), (('Within', 'Int'),))
    AL, st, n, reach = (gin.outputs[k] for k in ('AL', 'Start', 'Count', 'Reach'))
    lo = 0
    for k in reversed(range(_SEARCH)):
        j = T.imath('ADD', lo, 1 << k)
        ok = T.b_and(T.cmp('LESS_EQUAL', j, n, 'INT'), T.cmp('LESS_EQUAL', T.sample(
            AL, T.attr('.mwl_key', 'FLOAT'), T.imath('ADD', st, T.imath('SUBTRACT', j, 1)), 'FLOAT', 'POINT'), reach))
        lo = T.switch('INT', ok, lo, j)
    T.put(gout.inputs['Within'], lo)
    return ng


def _near_line(T, o, dr_, ln, cen, rad, eps):
    '''Does the line from o along dr_, ln long, come within rad (and a little) of cen?'''
    tc = T.math('MINIMUM', T.math('MAXIMUM', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', cen, o), dr_), 0.0), ln)
    gap = T.vmath('DISTANCE', cen, T.vmath('ADD', o, T.vmath('SCALE', dr_, scale=tc)))
    return T.cmp('LESS_EQUAL', gap, T.math('ADD', T.math('MULTIPLY', rad, 1.0001), T.math('MULTIPLY', eps, 8.0)))


def _near_group():
    '''Copies: each of Lines (a line from .mwb_o along .mwb_dir, Length long; .mwl_st its cut's first in AL) once
       per outline of its cut's AL from From on (Count of them) whose circle its line comes near — only those can
       meet it; but for the two it is known not to meet, .mwl_xa / .mwl_xb (an outline's index + 1; none: 0) — then
       once per segment of that outline (.mwb_g its point in Points), met as _crossing meets it.'''
    ng, T, gin, gout = _new_sub('multi near', (('Lines', 'Geometry'), ('AL', 'Geometry'), ('Outlines', 'Geometry'),
                                               ('Points', 'Geometry'), ('From', 'Int'), ('Count', 'Int'),
                                               ('Length', 'Float')), (('Copies', 'Geometry'),))
    A = T.attr
    AL, O = gin.outputs['AL'], gin.outputs['Outlines']
    X, jd = _dup(T, gin.outputs['Lines'], gin.outputs['Count'])
    X = T.store(X, '.mwl_c', T.sample(AL, A('.mwl_c', 'INT'), T.imath('ADD', A('.mwl_st', 'INT'), T.imath(
        'ADD', gin.outputs['From'], jd)), 'INT', 'POINT'), 'INT', 'POINT')
    c = A('.mwl_c', 'INT')
    c1 = T.imath('ADD', c, 1)
    X = _sep(T, X, T.b_and(_near_line(T, A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_dir', 'FLOAT_VECTOR'), gin.outputs['Length'],
                                      T.sample(O, A('.mwo_c', 'FLOAT_VECTOR'), c, 'FLOAT_VECTOR', 'POINT'),
                                      T.sample(O, A('.mwo_r', 'FLOAT'), c, 'FLOAT', 'POINT'), A('.mwb_eps', 'FLOAT')),
                           T.cmp('NOT_EQUAL', c1, A('.mwl_xa', 'INT'), 'INT'), T.cmp('NOT_EQUAL', c1, A('.mwl_xb', 'INT'), 'INT')))
    X, kd = _dup(T, X, T.sample(O, A('.mwo_np', 'INT'), c, 'INT', 'POINT'))
    X = T.store(X, '.mwb_g', T.imath('ADD', T.sample(O, A('.mwb_c0', 'INT'), c, 'INT', 'POINT'), kd), 'INT', 'POINT')
    T.put(gout.inputs['Copies'], _crossing(T, X, gin.outputs['Points']))
    return ng


def _per_group(dtype, how, none):
    '''Each: on the lines (each with .mwb_rid, its index), what Copies of it (each with its .mwb_rid) come to —
       how ('Total' or 'Min') of Value — none for a line with no copy.'''
    kind = 'Int' if dtype == 'INT' else 'Float'
    ng, T, gin, gout = _new_sub(F'multi per {how.lower()}', (('Copies', 'Geometry'), ('Value', kind)),
                                (('Each', kind),))
    A = T.attr
    rid, value = A('.mwb_rid', 'INT'), gin.outputs['Value']
    agg = (T.acc(value, rid, dtype, 'POINT', 'Total') if how == 'Total'
           else T.minmax(value, rid, dtype, 'POINT', how))
    X = T.store(gin.outputs['Copies'], '.mwb_agg', agg, dtype, 'POINT')
    X1 = _sep(T, X, T.cmp('EQUAL', T.index(), T.minmax(T.index(), rid, 'INT', 'POINT', 'Min'), 'INT'))
    kp = T.node('GeometryNodeSetPosition')
    T.put(kp.inputs['Geometry'], X1)
    T.put(kp.inputs['Position'], T.xyz(rid, 0.0, 0.0))
    hit = cc._look(T, kp.outputs[0], T.xyz(T.index(), 0.0, 0.0))
    T.put(gout.inputs['Each'], T.switch(dtype, T.cmp('GREATER_THAN', hit, 0, 'INT'), none, T.sample(
        kp.outputs[0], A('.mwb_agg', dtype), T.imath('SUBTRACT', hit, 1), dtype, 'POINT')))
    return ng


def _with_cut(T, Qy, O):
    '''Qy (each with .mwb_oi, its cut) with its index (.mwb_rid), its cut's first in AL and how many (.mwl_st,
       .mwl_n), and how far its start is from its cut's middle (.mwl_d0).'''
    A = T.attr
    oi = A('.mwb_oi', 'INT')
    Qy = T.store(Qy, '.mwb_rid', T.index(), 'INT', 'POINT')
    Qy = T.store(Qy, '.mwl_st', T.sample(O, A('.mwo_al', 'INT'), oi, 'INT', 'POINT'), 'INT', 'POINT')
    Qy = T.store(Qy, '.mwl_n', T.sample(O, A('.mwo_aln', 'INT'), oi, 'INT', 'POINT'), 'INT', 'POINT')
    return T.store(Qy, '.mwl_d0', T.vmath('DISTANCE', A('.mwb_o', 'FLOAT_VECTOR'), T.sample(
        O, A('.mwo_c', 'FLOAT_VECTOR'), oi, 'FLOAT_VECTOR', 'POINT')), 'FLOAT', 'POINT')


def _reach(T, ln):
    '''The key (AL's) an outline that a line ln long from Qy's start meets can have at most.'''
    return T.math('ADD', T.math('ADD', T.attr('.mwl_d0', 'FLOAT'), ln), T.math('MULTIPLY', T.attr('.mwb_eps', 'FLOAT'),
                                                                              8.0))


def _blocked_group(near, per, reach):
    '''Lines (each from .mwb_o along .mwb_dir, .mwb_l long; .mwb_oi its cut) with .mwb_bk: none (0) when it meets no
       edge before its end (as _crossing meets them: ahead, short of its end by 4 eps), else more — looked for among
       its cut's _FIRST nearest outlines first: one it surely goes in and out of stops it at once (a cut with a
       circle all inside it round its middle, .mwo_ir, that the line passes well inside of, both its ends outside the
       cut's bounding circle: it meets that cut's edges between its ends); else the edges of those it comes near;
       then, none met there, those of the rest within its reach.'''
    ng, T, gin, gout = _new_sub('multi blocked', (('Lines', 'Geometry'), ('AL', 'Geometry'), ('Outlines', 'Geometry'),
                                                  ('Points', 'Geometry')), (('Lines', 'Geometry'),))
    A = T.attr
    AL, O, P = gin.outputs['AL'], gin.outputs['Outlines'], gin.outputs['Points']
    LS = _with_cut(T, gin.outputs['Lines'], O)
    L, eps = A('.mwb_l', 'FLOAT'), A('.mwb_eps', 'FLOAT')
    LS = T.store(LS, '.mwl_m', _call(T, reach, {'AL': AL, 'Start': A('.mwl_st', 'INT'), 'Count': A('.mwl_n', 'INT'),
                                                'Reach': _reach(T, L)})['Within'], 'INT', 'POINT')
    m = A('.mwl_m', 'INT')
    first = T.imath('MINIMUM', m, _FIRST)
    o, dr_, st = A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_dir', 'FLOAT_VECTOR'), A('.mwl_st', 'INT')
    e8 = T.math('MULTIPLY', eps, 8.0)
    end = T.vmath('ADD', o, T.vmath('SCALE', dr_, scale=L))
    deep = False
    for j in range(_FIRST):
        c = T.sample(AL, A('.mwl_c', 'INT'), T.imath('ADD', st, j), 'INT', 'POINT')
        cen = T.sample(O, A('.mwo_c', 'FLOAT_VECTOR'), c, 'FLOAT_VECTOR', 'POINT')
        ir = T.sample(O, A('.mwo_ir', 'FLOAT'), c, 'FLOAT', 'POINT')
        out_r = T.math('ADD', T.math('MULTIPLY', T.sample(O, A('.mwo_r', 'FLOAT'), c, 'FLOAT', 'POINT'), 1.0001), e8)
        tc = T.math('MINIMUM', T.math('MAXIMUM', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', cen, o), dr_), 0.0), L)
        gap = T.vmath('DISTANCE', cen, T.vmath('ADD', o, T.vmath('SCALE', dr_, scale=tc)))
        deep = T.b_or(deep, T.b_and(T.cmp('LESS_THAN', j, first, 'INT'), T.cmp('GREATER_THAN', ir, 0.0),
                                    T.cmp('LESS_THAN', gap, T.math('SUBTRACT', T.math('MULTIPLY', ir, 1.0 - 1e-3), e8)),
                                    T.cmp('GREATER_THAN', T.vmath('DISTANCE', o, cen), out_r),
                                    T.cmp('GREATER_THAN', T.vmath('DISTANCE', end, cen), out_r)))
    LS = T.store(LS, '.mwb_bk', T.switch('INT', deep, 0, 1), 'INT', 'POINT')
    bk = A('.mwb_bk', 'INT')
    blk = T.switch('INT', T.b_and(A('.mwb_hit', 'BOOLEAN'), T.cmp('LESS_THAN', A('.mwb_t', 'FLOAT'), T.math(
        'SUBTRACT', L, T.math('MULTIPLY', eps, 4.0)))), 0, 1)
    X1 = _call(T, near, {'Lines': LS, 'AL': AL, 'Outlines': O, 'Points': P, 'From': 0, 'Length': L,
                         'Count': T.switch('INT', T.cmp('GREATER_THAN', bk, 0, 'INT'), first, 0)})['Copies']
    LS = T.store(LS, '.mwb_bk', T.imath('ADD', bk, _call(T, per, {'Copies': X1, 'Value': blk})['Each']), 'INT', 'POINT')
    X2 = _call(T, near, {'Lines': LS, 'AL': AL, 'Outlines': O, 'Points': P, 'From': _FIRST, 'Length': L,
                         'Count': T.switch('INT', T.cmp('GREATER_THAN', bk, 0, 'INT'), T.imath(
                             'MAXIMUM', T.imath('SUBTRACT', m, _FIRST), 0), 0)})['Copies']
    T.put(gout.inputs['Lines'], T.store(LS, '.mwb_bk', T.imath('ADD', bk, _call(T, per, {'Copies': X2, 'Value': blk})[
        'Each']), 'INT', 'POINT'))
    return ng


def _first_group(near, per, reach):
    '''Copies: each of Rays (from .mwb_o along .mwb_dir, no end; .mwb_oi its cut) against every segment it can meet
       first — of its cut's _FIRST nearest outlines those it passes near (the outer outline, round them all, among
       them), then of the rest those within reach of the nearest met there — as _crossing meets them (.mwb_den /
       .mwb_t / .mwb_s / .mwb_hit, .mwb_g the segment, .mwb_rid the ray). Every edge a ray meets nearest is in.'''
    ng, T, gin, gout = _new_sub('multi first', (('Rays', 'Geometry'), ('AL', 'Geometry'), ('Outlines', 'Geometry'),
                                                ('Points', 'Geometry')), (('Copies', 'Geometry'),))
    A = T.attr
    AL, O, P = gin.outputs['AL'], gin.outputs['Outlines'], gin.outputs['Points']
    RS = _with_cut(T, gin.outputs['Rays'], O)
    X1 = _call(T, near, {'Lines': RS, 'AL': AL, 'Outlines': O, 'Points': P, 'From': 0,
                         'Count': T.imath('MINIMUM', A('.mwl_n', 'INT'), _FIRST), 'Length': _BIG})['Copies']
    tmin = T.switch('FLOAT', A('.mwb_hit', 'BOOLEAN'), _BIG, A('.mwb_t', 'FLOAT'))
    RS = T.store(RS, '.mwb_t1', T.math('ADD', _call(T, per, {'Copies': X1, 'Value': tmin})['Each'],
                                       A('.mwb_eps', 'FLOAT')), 'FLOAT', 'POINT')
    t1 = A('.mwb_t1', 'FLOAT')
    m = _call(T, reach, {'AL': AL, 'Start': A('.mwl_st', 'INT'), 'Count': A('.mwl_n', 'INT'),
                         'Reach': _reach(T, t1)})['Within']
    X2 = _call(T, near, {'Lines': RS, 'AL': AL, 'Outlines': O, 'Points': P, 'From': _FIRST, 'Length': t1,
                         'Count': T.imath('MAXIMUM', T.imath('SUBTRACT', m, _FIRST), 0)})['Copies']
    jn = T.node('GeometryNodeJoinGeometry')
    T.put(jn.inputs[0], X2)
    T.put(jn.inputs[0], X1)   # (linked last: first in the join)
    T.put(gout.inputs['Copies'], jn.outputs[0])
    return ng


def _outlines_group():
    '''_outlines as a group: Points in; Points (with .mwb_oi), Outlines, AL, KL out.'''
    ng, T, gin, gout = _new_sub('multi outlines', (('Points', 'Geometry'),),
                                (('Points', 'Geometry'), ('Outlines', 'Geometry'), ('AL', 'Geometry'), ('KL', 'Geometry')))
    for k, v in zip(('Points', 'Outlines', 'AL', 'KL'), _outlines(T, gin.outputs['Points'])):
        T.put(gout.inputs[k], v)
    return ng


def _tries_group():
    '''Picked: step 3's best try of each cut to each edge (each circle), as _plan_group's step 3 picks it, to every
       outline of the cut's region (KL) — on slim copies, entry by entry (a cut and one outline): only the cut's verts
       (Verts: its circle verts and gentle turns) that can reach the outline (a circle whose circle comes within the
       vert's cone, _COS_FACE; an outline ahead of it along its own normal: only there can it land), only at the
       outline's points a try from the cut can land on (a circle's verts that turn and face the cut back, within
       _COS_FACE and the reach of its circle; an edge whose line the cut's circle reaches the face side of). To a
       circle a first pair is joined at once (the cut's vert and the circle's point whose normals face the other's
       middle the most): when it can join, the best pair is at least as square at both ends, so only the verts and
       points that can still come that near square (less _FLOOR) are tried — on a convex circle a run of them round
       the first pair's, the only ones whose normals turn that near the other outline — and none where a third
       circle stands squarely between the two (each try through its middle: the best would be stopped there). Each
       entry's tries in order — its verts in order, each one's points in order — so every tie breaks as it did
       against every point of the face. The tries to circles and to edges each worked out apart; then each cut's to
       each edge (circle) together, the cheapest of each:
       .mwb_vi its vert, .mwb_g its point (.mwcc_lay, .mwb_vn, .mwb_eps, .mwb_ci, .mwb_oi its vert's), in the order of
       their cut and edge.'''
    ng, T, gin, gout = _new_sub('multi tries', (('Verts', 'Geometry'), ('Points', 'Geometry'), ('Outlines', 'Geometry'),
                                                ('KL', 'Geometry'), ('Margin', 'Float')), (('Picked', 'Geometry'),))
    A = T.attr
    V, P, O, KL, margin = (gin.outputs[k] for k in ('Verts', 'Points', 'Outlines', 'KL', 'Margin'))
    lay, eps, ci, g = A('.mwcc_lay', 'FLOAT_VECTOR'), A('.mwb_eps', 'FLOAT'), A('.mwb_ci', 'INT'), A('.mwb_g', 'INT')
    vi, e_ = A('.mwb_vi', 'INT'), A('.mwl_e', 'INT')
    a_, c_ = A('.mwl_a', 'INT'), A('.mwl_c', 'INT')
    lim0 = math.acos(_COS_FACE) + 1e-3

    def at_g(name, dt):
        return T.sample(P, A(name, dt), g, dt, 'POINT')

    def at_v(name, dt):
        return T.sample(V, A(name, dt), vi, dt, 'POINT')

    def at_o(name, dt, i):
        return T.sample(O, A(name, dt), i, dt, 'POINT')

    def reach(i, eps_):
        return T.math('ADD', T.math('MULTIPLY', at_o('.mwo_r', 'FLOAT', i), 1.0001), T.math('MULTIPLY', eps_, 8.0))

    def slack(nv_, to_c, rr):
        '''How far off nv_ (a point's normal) a line from the point to a circle (to_c to its middle, rr its radius and a
           little) turns at least: an angle (-1 from inside the circle).'''
        dc = T.vmath('LENGTH', to_c)
        across = T.math('ABSOLUTE', an._cz(T, nv_, to_c))
        along = T.vmath('DOT_PRODUCT', nv_, to_c)
        off = T.math('SUBTRACT', T.math('ARCTAN2', across, along),
                     T.math('ARCSINE', T.math('MINIMUM', T.math('DIVIDE', rr, dc), 1.0)))
        return T.switch('FLOAT', T.cmp('LESS_EQUAL', dc, rr), off, -1.0)

    # KS: KL's entries, slim (.mwl_e each one's index, .mwl_r its outline a circle, .mwl_g0 its first in GD)
    KS = _slim(T, KL, (('.mwl_a', 'INT'), ('.mwl_c', 'INT')))
    KS = T.store(KS, '.mwl_e', T.index(), 'INT', 'POINT')
    KS = T.store(KS, '.mwl_r', at_o('.mwb_rnd', 'BOOLEAN', c_), 'BOOLEAN', 'POINT')
    rnd_e = A('.mwl_r', 'BOOLEAN')
    npc, nva = at_o('.mwo_np', 'INT', c_), at_o('.mwo_vn', 'INT', a_)
    # (to a circle: a first pair joined as step 3 joins them — the cut's vert and the circle's point whose normals,
    # by their turn round each outline from its first, face the other's middle the most; when it can join, its worse
    # cosine is a floor for the best pair's: verts and points that can't reach it can't make the best, nor tie with it)

    def facing(i, toward, n_, first):
        '''Of outline i's n_ points from first on (in order), the one whose normal faces toward the most, reckoned by
           its turn round the outline (a round one's: a guess elsewhere — a pair that can't join floors nothing).'''
        tw_ = T.sep(toward)
        da = T.math('SUBTRACT', T.math('ARCTAN2', tw_[1], tw_[0]), at_o('.mwo_a0', 'FLOAT', i))
        step = T.math('DIVIDE', T.math('MULTIPLY', at_o('.mwo_sg', 'FLOAT', i), 2.0 * math.pi), n_)
        k = T.node('FunctionNodeFloatToInt', rounding_mode='ROUND')
        T.put(k.inputs[0], T.math('DIVIDE', da, step))
        return T.imath('ADD', first, T.imath('FLOORED_MODULO', k.outputs[0], T.imath('MAXIMUM', n_, 1)))
    ab = T.vmath('SUBTRACT', at_o('.mwo_c', 'FLOAT_VECTOR', c_), at_o('.mwo_c', 'FLOAT_VECTOR', a_))
    KS = T.store(KS, '.mwl_i0', facing(a_, ab, nva, at_o('.mwo_vs', 'INT', a_)), 'INT', 'POINT')
    KS = T.store(KS, '.mwl_j0', facing(c_, T.vmath('SCALE', ab, scale=-1.0), npc, at_o('.mwb_c0', 'INT', c_)), 'INT',
                 'POINT')
    i0, j0 = A('.mwl_i0', 'INT'), A('.mwl_j0', 'INT')
    to_r0 = T.vmath('SUBTRACT', T.sample(P, A('.mwcc_lay', 'FLOAT_VECTOR'), j0, 'FLOAT_VECTOR', 'POINT'),
                    T.sample(V, A('.mwcc_lay', 'FLOAT_VECTOR'), i0, 'FLOAT_VECTOR', 'POINT'))
    dir_r0 = T.vmath('NORMALIZE', to_r0)
    ca0 = T.vmath('DOT_PRODUCT', T.sample(V, A('.mwb_vn', 'FLOAT_VECTOR'), i0, 'FLOAT_VECTOR', 'POINT'), dir_r0)
    cb0 = T.math('MULTIPLY', T.vmath('DOT_PRODUCT', T.sample(P, A('.mwb_vn', 'FLOAT_VECTOR'), j0, 'FLOAT_VECTOR', 'POINT'),
                                     dir_r0), -1.0)
    ok0 = T.b_and(rnd_e, T.sample(P, A('.mwb_turn', 'BOOLEAN'), j0, 'BOOLEAN', 'POINT'),
                  T.cmp('GREATER_THAN', T.vmath('LENGTH', to_r0), T.sample(V, eps, i0, 'FLOAT', 'POINT')),
                  T.cmp('GREATER_EQUAL', ca0, _COS_FACE), T.cmp('GREATER_EQUAL', cb0, _COS_FACE))
    floor = T.switch('FLOAT', ok0, 0.0, T.math('MINIMUM', ca0, cb0))
    KS = T.store(KS, '.mwl_lim', T.math('ADD', T.math('ARCCOSINE', T.math('MAXIMUM', T.math('SUBTRACT', floor, _FLOOR),
                                                                          _COS_FACE)), 1e-3), 'FLOAT', 'POINT')
    lim = T.sample(KS, A('.mwl_lim', 'FLOAT'), e_, 'FLOAT', 'POINT')
    sl, ok = A('.mwl_sl', 'FLOAT'), A('.mwl_ok', 'BOOLEAN')
    keep = T.b_and(ok, T.b_or(T.b_not(rnd_e), T.cmp('LESS_EQUAL', sl, lim)))
    # (to a convex circle only a run of each outline's points can be kept: one whose try can make the best faces the
    # other outline within lim and that outline's reach seen from anywhere on its own — its normal turned that near
    # the way between their middles — so within a run round the first pair's, its normals turning .mwo_tm a step at
    # least; elsewhere every point)
    dab = T.vmath('LENGTH', ab)
    lim_k = A('.mwl_lim', 'FLOAT')
    eps0 = T.sample(V, eps, i0, 'FLOAT', 'POINT')

    def window(i, n_, k0, nv0, toward, rr_other, tag):
        '''On KS: the run of outline i's n_ points (from its first) a try can be kept at — .mwl_{tag}o where it
           starts, .mwl_{tag}k how many, .mwl_{tag}r how many of them wrap round to the start (they come first: the
           run in order) — every one but on a convex circle; .mwl_{tag}w how far off the way between the middles a
           kept one's normal can turn.'''
        rs = at_o('.mwo_r', 'FLOAT', i)
        gapd = T.math('SUBTRACT', dab, rs)
        wth = T.math('ADD', T.math('ADD', lim_k, T.math('ARCSINE', T.math('MINIMUM', T.math(
            'DIVIDE', rr_other, T.math('MAXIMUM', gapd, 1e-30)), 1.0))), T.math('ARCSINE', T.math('MINIMUM', T.math(
                'DIVIDE', rs, T.math('MAXIMUM', dab, 1e-30)), 1.0)))
        span = T.math('ADD', wth, T.math('ARCTAN2', T.math('ABSOLUTE', an._cz(T, nv0, toward)),
                                         T.vmath('DOT_PRODUCT', nv0, toward)))
        tm = at_o('.mwo_tm', 'FLOAT', i)
        KS0 = T.store(KS, F'.mwl_{tag}w', wth, 'FLOAT', 'POINT')
        wf = T.node('FunctionNodeFloatToInt', rounding_mode='FLOOR')
        T.put(wf.inputs[0], T.math('MULTIPLY', T.math('DIVIDE', span, T.math('MAXIMUM', tm, 1e-6)), 1.0 + 1e-6))
        w = T.imath('ADD', wf.outputs[0], 1)
        cnt = T.imath('ADD', T.imath('MULTIPLY', w, 2), 1)
        full = T.b_or(T.b_or(T.b_not(rnd_e), T.b_not(at_o('.mwo_cv', 'BOOLEAN', i))), T.b_or(
            T.b_or(T.cmp('LESS_EQUAL', tm, 1e-6), T.cmp('LESS_EQUAL', gapd, rr_other)),
            T.b_or(T.cmp('GREATER_EQUAL', span, math.pi - 1e-6), T.cmp('GREATER_EQUAL', cnt, n_, 'INT'))))
        KS_ = T.store(KS0, F'.mwl_{tag}k', T.switch('INT', full, cnt, n_), 'INT', 'POINT')
        KS_ = T.store(KS_, F'.mwl_{tag}o', T.switch('INT', full, T.imath('FLOORED_MODULO', T.imath('SUBTRACT', k0, w),
                                                                         T.imath('MAXIMUM', n_, 1)), 0), 'INT', 'POINT')
        return T.store(KS_, F'.mwl_{tag}r', T.imath('MAXIMUM', T.imath('SUBTRACT', T.imath(
            'ADD', A(F'.mwl_{tag}o', 'INT'), A(F'.mwl_{tag}k', 'INT')), n_), 0), 'INT', 'POINT')
    KS = window(a_, nva, T.imath('SUBTRACT', i0, at_o('.mwo_vs', 'INT', a_)),
                T.sample(V, A('.mwb_vn', 'FLOAT_VECTOR'), i0, 'FLOAT_VECTOR', 'POINT'), ab, reach(c_, eps0), 'v')
    KS = window(c_, npc, T.imath('SUBTRACT', j0, at_o('.mwb_c0', 'INT', c_)),
                T.sample(P, A('.mwb_vn', 'FLOAT_VECTOR'), j0, 'FLOAT_VECTOR', 'POINT'), T.vmath('SCALE', ab, scale=-1.0),
                reach(a_, eps0), 'g')
    # (no try to a circle can be clear when another circle stands between the two so far inside the way every try of
    # theirs takes that each goes through its middle (both its ends outside it): a kept vert (point) of a convex
    # outline lies where its normal points — within its bounding circle and outside its inner one, its normal within
    # .mwl_vw (.mwl_gw) of the way between the middles — so within h of the line between them; then none is tried,
    # the best of them would be stopped there. Looked for among the cut's _FIRST nearest outlines)
    KS = T.store(KS, '.mwl_s0', T.minmax(T.index(), a_, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    ca_, cc_ = at_o('.mwo_c', 'FLOAT_VECTOR', a_), at_o('.mwo_c', 'FLOAT_VECTOR', c_)
    u_ = T.vmath('NORMALIZE', ab)
    e8 = T.math('MULTIPLY', eps0, 8.0)

    def h_of(i, wth_):
        r_, ir_ = at_o('.mwo_r', 'FLOAT', i), T.math('MAXIMUM', at_o('.mwo_ir', 'FLOAT', i), 0.0)
        hw = T.math('ADD', T.math('MULTIPLY', r_, T.math('SINE', T.math('MINIMUM', wth_, math.pi / 2.0))), T.math(
            'SQRT', T.math('MAXIMUM', T.math('SUBTRACT', T.math('MULTIPLY', r_, r_), T.math('MULTIPLY', ir_, ir_)), 0.0)))
        return T.switch('FLOAT', at_o('.mwo_cv', 'BOOLEAN', i), r_, T.math('MINIMUM', r_, hw))
    hmax = T.math('MAXIMUM', h_of(a_, A('.mwl_vw', 'FLOAT')), h_of(c_, A('.mwl_gw', 'FLOAT')))
    ra_, rb_ = at_o('.mwo_r', 'FLOAT', a_), at_o('.mwo_r', 'FLOAT', c_)
    nk = T.imath('SUBTRACT', at_o('.mwo_aln', 'INT', a_), 1)
    shut = False
    for j in range(_FIRST):
        cj = T.sample(KS, c_, T.imath('ADD', A('.mwl_s0', 'INT'), j), 'INT', 'POINT')
        cen = at_o('.mwo_c', 'FLOAT_VECTOR', cj)
        irj, rj = at_o('.mwo_ir', 'FLOAT', cj), T.math('MULTIPLY', at_o('.mwo_r', 'FLOAT', cj), 1.0001)
        dj = T.vmath('SUBTRACT', cen, ca_)
        xc = T.vmath('DOT_PRODUCT', dj, u_)
        shut = T.b_or(shut, T.b_and(
            T.cmp('LESS_THAN', j, nk, 'INT'), T.cmp('GREATER_THAN', irj, 0.0),
            T.cmp('GREATER_THAN', xc, T.math('ADD', ra_, e8)),
            T.cmp('LESS_THAN', xc, T.math('SUBTRACT', T.math('SUBTRACT', dab, rb_), e8)),
            T.cmp('GREATER_THAN', T.vmath('LENGTH', dj), T.math('ADD', T.math('ADD', ra_, rj), e8)),
            T.cmp('GREATER_THAN', T.vmath('DISTANCE', cen, cc_), T.math('ADD', T.math('ADD', rb_, rj), e8)),
            T.cmp('LESS_THAN', T.math('ADD', T.math('ABSOLUTE', an._cz(T, u_, dj)), hmax),
                  T.math('SUBTRACT', T.math('MULTIPLY', irj, 1.0 - 1e-3), e8))))
    shut = T.b_and(rnd_e, shut)
    KS = T.store(KS, '.mwl_vk', T.switch('INT', shut, A('.mwl_vk', 'INT'), 0), 'INT', 'POINT')
    KS = T.store(KS, '.mwl_gk', T.switch('INT', shut, A('.mwl_gk', 'INT'), 0), 'INT', 'POINT')
    gk = A('.mwl_gk', 'INT')
    KS = T.store(KS, '.mwl_g0', T.acc(gk, 0, 'INT', 'POINT', 'Trailing'), 'INT', 'POINT')

    def run_at(jd_, tag):
        '''The run's jd_-th point (from its outline's first), in order.'''
        r_ = A(F'.mwl_{tag}r', 'INT')
        return T.switch('INT', T.cmp('LESS_THAN', jd_, r_, 'INT'), T.imath('SUBTRACT', T.imath(
            'ADD', A(F'.mwl_{tag}o', 'INT'), jd_), r_), jd_)
    # GD: each entry once per point of its run, in order — those a try can land on and that can still make the best
    # kept (GL; .mwl_gs each entry's first there, .mwl_gn how many, by running counts)
    GD, kd = _dup(T, KS, gk)
    GD = T.store(GD, '.mwb_g', T.imath('ADD', at_o('.mwb_c0', 'INT', c_), run_at(kd, 'g')), 'INT', 'POINT')
    geps = at_g('.mwb_eps', 'FLOAT')
    to_a = T.vmath('SUBTRACT', at_o('.mwo_c', 'FLOAT_VECTOR', a_), at_g('.mwcc_lay', 'FLOAT_VECTOR'))
    ra = reach(a_, geps)
    GD = T.store(GD, '.mwl_sl', slack(at_g('.mwb_vn', 'FLOAT_VECTOR'), to_a, ra), 'FLOAT', 'POINT')
    edge_ok = T.cmp('GREATER_THAN', T.math('ADD', T.vmath('DOT_PRODUCT', to_a, at_g('.mwb_n', 'FLOAT_VECTOR')), ra), geps)
    GD = T.store(GD, '.mwl_ok', T.switch('BOOLEAN', rnd_e, edge_ok, T.b_and(at_g('.mwb_turn', 'BOOLEAN'), T.cmp(
        'LESS_EQUAL', sl, lim0))), 'BOOLEAN', 'POINT')
    GD = T.store(GD, '.mwl_k', keep, 'BOOLEAN', 'POINT')
    k1 = T.switch('INT', A('.mwl_k', 'BOOLEAN'), 0, 1)
    GD = T.store(GD, '.mwl_px', T.acc(k1, 0, 'INT', 'POINT', 'Trailing'), 'INT', 'POINT')
    g0 = A('.mwl_g0', 'INT')
    KS = T.store(KS, '.mwl_gs', T.sample(GD, A('.mwl_px', 'INT'), g0, 'INT', 'POINT'), 'INT', 'POINT')
    KS = T.store(KS, '.mwl_gn', T.imath('SUBTRACT', T.sample(GD, T.imath('ADD', A('.mwl_px', 'INT'), k1), T.imath(
        'SUBTRACT', T.imath('ADD', g0, gk), 1), 'INT', 'POINT'), A('.mwl_gs', 'INT')), 'INT', 'POINT')
    gn = A('.mwl_gn', 'INT')
    GL = _sep(T, GD, A('.mwl_k', 'BOOLEAN'))
    # VB: each entry once per vert of its cut's run, in order — those that can reach its outline and can still make
    # the best kept, each with its vert's values
    VD, jd = _dup(T, KS, A('.mwl_vk', 'INT'))
    VD = T.store(VD, '.mwb_vi', T.imath('ADD', at_o('.mwo_vs', 'INT', a_), run_at(jd, 'v')), 'INT', 'POINT')
    lay_v, nv_v, eps_v = at_v('.mwcc_lay', 'FLOAT_VECTOR'), at_v('.mwb_vn', 'FLOAT_VECTOR'), at_v('.mwb_eps', 'FLOAT')
    to_c = T.vmath('SUBTRACT', at_o('.mwo_c', 'FLOAT_VECTOR', c_), lay_v)
    rr = reach(c_, eps_v)
    VD = T.store(VD, '.mwl_sl', slack(nv_v, to_c, rr), 'FLOAT', 'POINT')
    ahead = T.b_or(T.cmp('LESS_EQUAL', T.vmath('LENGTH', to_c), rr), T.b_and(
        T.cmp('GREATER_THAN', T.vmath('DOT_PRODUCT', nv_v, to_c), 0.0),
        T.cmp('LESS_EQUAL', T.math('ABSOLUTE', an._cz(T, nv_v, to_c)), rr)))
    VD = T.store(VD, '.mwl_ok', T.switch('BOOLEAN', rnd_e, ahead, T.cmp('LESS_EQUAL', sl, lim0)), 'BOOLEAN', 'POINT')
    VB = _sep(T, VD, keep)
    for name, dt in (('.mwcc_lay', 'FLOAT_VECTOR'), ('.mwb_vn', 'FLOAT_VECTOR'), ('.mwb_eps', 'FLOAT'),
                     ('.mwb_ci', 'INT'), ('.mwb_oi', 'INT')):
        VB = T.store(VB, name, at_v(name, dt), dt, 'POINT')
    nv = A('.mwb_vn', 'FLOAT_VECTOR')
    split = T.geo('GeometryNodeSeparateGeometry', VB, rnd_e, domain='POINT')

    def tries(VX):
        '''Each of VX once per point of GL its entry has: .mwb_g that point.'''
        W_, kd_ = _dup(T, VX, T.sample(KS, gn, e_, 'INT', 'POINT'))
        return T.store(W_, '.mwb_g', T.sample(GL, g, T.imath('ADD', T.sample(KS, A('.mwl_gs', 'INT'), e_, 'INT', 'POINT'),
                                                             kd_), 'INT', 'POINT'), 'INT', 'POINT')
    ta = at_g('.mwcc_lay', 'FLOAT_VECTOR')
    # (to a circle: its vert g; ca / cb as _plan_group works them out on the picked)
    WR = tries(split.outputs['Selection'])
    to_r = T.vmath('SUBTRACT', ta, lay)
    dir_r = T.vmath('NORMALIZE', to_r)
    ca = T.vmath('DOT_PRODUCT', nv, dir_r)
    cb = T.math('MULTIPLY', T.vmath('DOT_PRODUCT', at_g('.mwb_vn', 'FLOAT_VECTOR'), dir_r), -1.0)
    # (a round array's copy to its face's round outline only outward, to the near side — Ryuu, 2026-12-15: "two
    # connectors from whichever circle to the edge of the circle on which they've been cut in", "vert to vert always":
    # the squarest pair runs from its inner side across the face, through the other copies, and only the best of each
    # is kept — then stopped there, that copy had no way out at all)
    across = T.b_and(at_v('.mwb_ring', 'BOOLEAN'), at_g('.mwcc_outer', 'BOOLEAN'), T.cmp('LESS_EQUAL', T.vmath(
        'DOT_PRODUCT', dir_r, T.vmath('SUBTRACT', at_o('.mwo_c', 'FLOAT_VECTOR', a_), at_o('.mwo_c', 'FLOAT_VECTOR', c_))),
        0.0))
    WR = _sep(T, WR, T.b_and(T.cmp('GREATER_THAN', T.vmath('LENGTH', to_r), eps), T.cmp('GREATER_EQUAL', ca, _COS_FACE),
                             T.cmp('GREATER_EQUAL', cb, _COS_FACE), T.b_not(across)))
    WR = T.store(WR, '.mwt_key', at_g('.mwb_c0', 'INT'), 'INT', 'POINT')
    WR = T.store(WR, '.mwb_cost', T.math('SUBTRACT', 1.0, T.math('MINIMUM', ca, cb)), 'FLOAT', 'POINT')
    WR = T.store(WR, '.mwb_tol', 1e-7, 'FLOAT', 'POINT')
    # (to an edge: straight out along the vert's normal to the edge's line; ft, fc, hp, sf, the end, as on the picked)
    WE = tries(split.outputs['Inverted'])
    tn, te, tl = at_g('.mwb_n', 'FLOAT_VECTOR'), at_g('.mwb_d', 'FLOAT_VECTOR'), at_g('.mwb_len', 'FLOAT')
    dist = T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', lay, ta), tn)
    fc = T.math('MULTIPLY', T.vmath('DOT_PRODUCT', nv, tn), -1.0)
    hp = T.vmath('ADD', lay, T.vmath('SCALE', nv, scale=T.math('DIVIDE', dist, T.math('MAXIMUM', fc, 1e-6))))
    sf = T.math('DIVIDE', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', hp, ta), te),
                T.math('MAXIMUM', T.math('MULTIPLY', tl, tl), 1e-30))
    sfc = an._clamp01(T, sf)
    WE = _sep(T, WE, T.b_and(T.cmp('GREATER_THAN', dist, eps), T.cmp('GREATER_EQUAL', fc, _COS_EDGE),
                             T.cmp('GREATER_EQUAL', sf, -1e-7), T.cmp('LESS_EQUAL', sf, 1.0 + 1e-7),
                             _clear_at(T, sfc, margin, (tl, False, at_g('.mwb_cor', 'BOOLEAN'),
                                                        at_g('.mwb_corn', 'BOOLEAN')))))
    WE = T.store(WE, '.mwt_key', at_g('.mwb_s0', 'INT'), 'INT', 'POINT')
    q_ = _land_q(T, sfc, tl, False, eps, hp, ta, at_g('.mwb_b', 'FLOAT_VECTOR'))
    WE = T.store(WE, '.mwb_cost', T.vmath('DISTANCE', q_, lay), 'FLOAT', 'POINT')
    WE = T.store(WE, '.mwb_tol', T.math('MULTIPLY', eps, 1e-3), 'FLOAT', 'POINT')
    # the best to each edge (each circle): each cut's tries at one together (sorted), the cheapest of each run
    jn = T.node('GeometryNodeJoinGeometry')
    T.put(jn.inputs[0], WE)
    T.put(jn.inputs[0], WR)
    W = _sorted(T, jn.outputs[0], A('.mwt_key', 'INT'), ci)
    key = A('.mwt_key', 'INT')
    prev = T.imath('SUBTRACT', T.index(), 1)
    start = T.b_or(T.cmp('EQUAL', T.index(), 0, 'INT'), T.b_or(
        T.cmp('NOT_EQUAL', ci, T.at(ci, prev, 'INT', 'POINT'), 'INT'),
        T.cmp('NOT_EQUAL', key, T.at(key, prev, 'INT', 'POINT'), 'INT')))
    W = T.store(W, '.mwb_run', T.acc(T.switch('INT', start, 0, 1), 0, 'INT', 'POINT', 'Leading'), 'INT', 'POINT')
    run = A('.mwb_run', 'INT')
    cost = A('.mwb_cost', 'FLOAT')
    W = T.store(W, '.mwb_lm', T.minmax(cost, run, 'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    W = T.store(W, '.mwb_pk', T.minmax(T.switch('INT', T.cmp('LESS_EQUAL', cost, T.math(
        'ADD', A('.mwb_lm', 'FLOAT'), A('.mwb_tol', 'FLOAT'))), _BIGI, T.index()), run, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    T.put(gout.inputs['Picked'], _sep(T, W, T.cmp('EQUAL', T.index(), A('.mwb_pk', 'INT'), 'INT')))
    return ng


def _back(T, V, S, carry=()):
    '''Each of S (slim, in its order; .mwb_vi a point of V, .mwb_g) as a whole copy of that point of V — every value
       it carries — with S's .mwb_g and the values carry names, in S's order.'''
    A = T.attr
    S = T.store(S, '.mwb_si', T.index(), 'INT', 'POINT')
    vi = A('.mwb_vi', 'INT')
    Sv = _sorted(T, S, vi)
    Sv = T.store(Sv, '.mwb_sn', T.acc(1, vi, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    kp = T.node('GeometryNodeSetPosition')
    T.put(kp.inputs['Geometry'], Sv)
    T.put(kp.inputs['Position'], T.xyz(vi, 0.0, 0.0))
    hit = cc._look(T, kp.outputs[0], T.xyz(T.index(), 0.0, 0.0))
    F, _d = _dup(T, V, T.switch('INT', T.cmp('GREATER_THAN', hit, 0, 'INT'), 0, T.sample(
        kp.outputs[0], A('.mwb_sn', 'INT'), T.imath('SUBTRACT', hit, 1), 'INT', 'POINT')))
    # (V's copies in V's order, each run as long as its point's in Sv: one for one with Sv)
    for name, dt in (('.mwb_si', 'INT'), ('.mwb_g', 'INT')) + tuple(carry):
        F = T.store(F, name, T.sample(Sv, A(name, dt), T.index(), dt, 'POINT'), dt, 'POINT')
    return _sorted(T, F, A('.mwb_si', 'INT'))


def _sector(T, G):
    '''.mwb_sec: which eighth of a turn each of G's connectors leaves its cut by.'''
    dc = T.sep(T.attr('.mwb_dir', 'FLOAT_VECTOR'))
    sec = T.node('FunctionNodeFloatToInt', rounding_mode='FLOOR')
    T.put(sec.inputs[0], T.math('DIVIDE', T.math('ADD', T.math('ARCTAN2', dc[1], dc[0]), math.pi + math.pi / _SECTORS),
                                2.0 * math.pi / _SECTORS))
    return T.store(G, '.mwb_sec', T.imath('FLOORED_MODULO', sec.outputs[0], _SECTORS), 'INT', 'POINT')


def _pick(T, SB):
    '''One plan: each cut's two of SB's candidates (those not .mwb_blk) from two opposite ways (the opposite eighth,
       then the next each side; a quarter turn apart where no such pair is left), the shortest pair; two cuts'
       connectors the two ways along one line once (a circle's kept, else the lower curve's). Out: the connectors,
       .mwb_rgok on each (its region: every cut got its two), a round array's face its ring (see below), .mwb_lose (it crosses, or ends where, a shorter one of
       its region), .mwb_rx (its region has such a one); and the losers alone, each at (its candidate, 0, 0).'''
    A = T.attr
    ci, q, L = A('.mwb_ci', 'INT'), A('.mwb_sec', 'INT'), A('.mwb_l', 'FLOAT')
    eps, gp = A('.mwb_eps', 'FLOAT'), A('.mwcc_gp', 'INT')
    live = T.b_not(A('.mwb_blk', 'BOOLEAN'))
    tiny = T.math('MULTIPLY', eps, 1e-3)
    best = []
    for j in range(_SECTORS):
        SB = T.store(SB, F'.mwb_b{j}', T.minmax(T.switch('FLOAT', T.b_and(live, T.cmp('EQUAL', q, j, 'INT')), _BIG, L), ci,
                                                'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
        best.append(A(F'.mwb_b{j}', 'FLOAT'))

    def b_at(sec, k):
        return an._iswitch(T, 'FLOAT', T.imath('FLOORED_MODULO', T.imath('ADD', sec, k), _SECTORS), best)
    SB = T.store(SB, '.mwb_p0', T.math('MINIMUM', b_at(q, 4), T.math('MINIMUM', b_at(q, 3), b_at(q, 5))), 'FLOAT', 'POINT')
    SB = T.store(SB, '.mwb_p1', T.math('MINIMUM', b_at(q, 2), b_at(q, 6)), 'FLOAT', 'POINT')
    p0, p1 = A('.mwb_p0', 'FLOAT'), A('.mwb_p1', 'FLOAT')
    SB = T.store(SB, '.mwb_h0', T.cmp('LESS_THAN', T.minmax(T.switch('FLOAT', live, _BIG, T.math('ADD', L, p0)), ci, 'FLOAT',
                                                            'POINT', 'Min'), _BIG * 0.5), 'BOOLEAN', 'POINT')
    h0 = A('.mwb_h0', 'BOOLEAN')
    SB = T.store(SB, '.mwb_tot', T.switch('FLOAT', live, _BIG, T.math('ADD', L, T.switch('FLOAT', h0, p1, p0))),
                 'FLOAT', 'POINT')
    tot = A('.mwb_tot', 'FLOAT')
    SB = T.store(SB, '.mwb_tmin', T.minmax(tot, ci, 'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    tie = T.b_and(live, T.cmp('LESS_EQUAL', tot, T.math('ADD', A('.mwb_tmin', 'FLOAT'), T.math('MULTIPLY', eps, 2.0))))
    SB = T.store(SB, '.mwb_qs', T.minmax(T.switch('INT', tie, 99, q), ci, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    qs = A('.mwb_qs', 'INT')
    # its partner's way: the opposite first, then the next each side (a quarter turn each side, with no such pair)
    s4, s3, s5, s2, s6 = (b_at(qs, k) for k in (4, 3, 5, 2, 6))
    m0 = T.math('ADD', T.math('MINIMUM', s4, T.math('MINIMUM', s3, s5)), tiny)
    k0 = T.switch('INT', T.cmp('LESS_EQUAL', s4, m0), T.switch('INT', T.cmp('LESS_EQUAL', s3, m0), 5, 3), 4)
    k1 = T.switch('INT', T.cmp('LESS_EQUAL', s2, T.math('ADD', s6, tiny)), 6, 2)
    SB = T.store(SB, '.mwb_qo', T.imath('FLOORED_MODULO', T.imath('ADD', qs, T.switch('INT', h0, k1, k0)), _SECTORS),
                 'INT', 'POINT')
    qo = A('.mwb_qo', 'INT')

    def pick(sector):
        b = an._iswitch(T, 'FLOAT', sector, best)
        return T.minmax(T.switch('INT', T.b_and(live, T.cmp('EQUAL', q, sector, 'INT'), T.cmp('LESS_EQUAL', L, T.math(
            'ADD', b, tiny))), _BIGI, T.index()), ci, 'INT', 'POINT', 'Min')
    SB = T.store(SB, '.mwb_pa', pick(qs), 'INT', 'POINT')
    SB = T.store(SB, '.mwb_po', pick(qo), 'INT', 'POINT')
    has = T.cmp('LESS_THAN', A('.mwb_tmin', 'FLOAT'), _BIG * 0.5)
    keep = T.b_and(live, has, T.b_or(T.cmp('EQUAL', T.index(), A('.mwb_pa', 'INT'), 'INT'),
                                     T.cmp('EQUAL', T.index(), A('.mwb_po', 'INT'), 'INT')))
    # ── a round array's face (.mwb_ring, _ring_fields) — Ryuu, 2026-12-15: "they should be going in a circular manner,
    # and only 2 cutters should be connected to the edge of the cylinder, not all of them", "vert to vert always":
    # each copy joined to the next round the ring by its best try to it (circle to circle the pair the most nearly at
    # 90 deg at both ends, vert to vert; a side's, the shortest), and two copies out to the face's outline, the two
    # with the shortest way out (a tie, within 2 eps: the lower copies). Where some copy has no way to the next left,
    # or there are fewer than two ways out, the face is planned as any other ──
    rk, rn = A('.mwb_rk', 'INT'), A('.mwb_rn', 'INT')
    ring = T.b_and(live, A('.mwb_ring', 'BOOLEAN'))

    def best_of(sel, name):
        '''Each cut's first of sel the shortest (within tiny): .mwb_{name}l / .mwb_{name}i; True on it.'''
        nonlocal SB
        SB = T.store(SB, F'.mwb_{name}l', T.minmax(T.switch('FLOAT', sel, _BIG, L), ci, 'FLOAT', 'POINT', 'Min'),
                     'FLOAT', 'POINT')
        top = T.b_and(sel, T.cmp('LESS_EQUAL', L, T.math('ADD', A(F'.mwb_{name}l', 'FLOAT'), tiny)))
        SB = T.store(SB, F'.mwb_{name}i', T.minmax(T.switch('INT', top, _BIGI, T.index()), ci, 'INT', 'POINT', 'Min'),
                     'INT', 'POINT')
        return T.b_and(sel, T.cmp('EQUAL', T.index(), A(F'.mwb_{name}i', 'INT'), 'INT'))
    to_next = best_of(T.b_and(ring, T.cmp('EQUAL', A('.mwb_trk', 'INT'), T.imath('FLOORED_MODULO', T.imath(
        'ADD', rk, 1), rn), 'INT')), 'rs')
    way_out = best_of(T.b_and(ring, A('.mwb_tout', 'BOOLEAN')), 'ro')
    near2 = T.math('MULTIPLY', eps, 2.0)
    for nm, sel in (('r1', way_out), ('r2', T.b_and(way_out, T.cmp('NOT_EQUAL', rk, A('.mwb_r1', 'INT'), 'INT')))):
        SB = T.store(SB, F'.mwb_{nm}l', T.minmax(T.switch('FLOAT', sel, _BIG, L), gp, 'FLOAT', 'POINT', 'Min'),
                     'FLOAT', 'POINT')
        SB = T.store(SB, F'.mwb_{nm}', T.minmax(T.switch('INT', T.b_and(sel, T.cmp('LESS_EQUAL', L, T.math(
            'ADD', A(F'.mwb_{nm}l', 'FLOAT'), near2))), _BIGI, rk), gp, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    SB = T.store(SB, '.mwb_rkj', to_next, 'BOOLEAN', 'POINT')
    SB = T.store(SB, '.mwb_rko', T.b_and(way_out, T.b_or(T.cmp('EQUAL', rk, A('.mwb_r1', 'INT'), 'INT'),
                                                          T.cmp('EQUAL', rk, A('.mwb_r2', 'INT'), 'INT'))),
                 'BOOLEAN', 'POINT')
    kj, ko = A('.mwb_rkj', 'BOOLEAN'), A('.mwb_rko', 'BOOLEAN')
    SB = T.store(SB, '.mwb_rok', T.b_and(
        T.cmp('EQUAL', T.acc(T.switch('INT', kj, 0, 1), gp, 'INT', 'POINT', 'Total'), rn, 'INT'),
        T.cmp('EQUAL', T.acc(T.switch('INT', ko, 0, 1), gp, 'INT', 'POINT', 'Total'), 2, 'INT')), 'BOOLEAN', 'POINT')
    rok = A('.mwb_rok', 'BOOLEAN')
    CN = T.geo('GeometryNodeSeparateGeometry', SB, T.switch('BOOLEAN', rok, keep, T.b_or(kj, ko)),
               domain='POINT').outputs['Selection']
    # a region where every cut got its two (a round array's face: each copy its way to the next, and two ways out)
    n_ = T.acc(1, gp, 'INT', 'POINT', 'Total')
    CN = T.store(CN, '.mwb_rgok', T.switch('BOOLEAN', rok,
                                           T.cmp('EQUAL', n_, T.imath('MULTIPLY', A('.mwb_nh', 'INT'), 2), 'INT'),
                                           T.cmp('EQUAL', n_, T.imath('ADD', rn, 2), 'INT')), 'BOOLEAN', 'POINT')
    # (one from cut A to B, one from B to A, the two ways along one line: the same connection — a circle's kept, which
    # leaves its own vert straight out; else the lower curve's)
    tci, vs = A('.mwt_ci', 'INT'), A('.mwb_vs', 'BOOLEAN')
    dr_ = A('.mwb_dir', 'FLOAT_VECTOR')
    kk = T.node('GeometryNodeSetPosition')
    T.put(kk.inputs['Geometry'], CN)
    T.put(kk.inputs['Position'], T.key2(ci, tci))
    back = T.imath('SUBTRACT', cc._look(T, kk.outputs[0], T.key2(tci, ci)), 1)
    anti = T.cmp('LESS_THAN', T.vmath('DOT_PRODUCT', dr_, T.sample(CN, dr_, back, 'FLOAT_VECTOR', 'POINT')), _ANTI)
    ovs = T.sample(CN, vs, back, 'BOOLEAN', 'POINT')
    same_kind = T.node('FunctionNodeBooleanMath', operation='XNOR')
    T.put(same_kind.inputs[0], vs)
    T.put(same_kind.inputs[1], ovs)
    drop = T.b_or(T.b_and(ovs, T.b_not(vs)), T.b_and(same_kind.outputs[0], T.cmp('GREATER_THAN', ci, tci, 'INT')))
    twice = T.b_and(T.cmp('GREATER_EQUAL', back, 0, 'INT'), anti, drop)
    CN = T.geo('GeometryNodeSeparateGeometry', CN, T.b_not(twice), domain='POINT').outputs['Selection']
    # ── two of a region's that cross, or end in one place: the longer loses (a tie: the later) ──
    srt = T.node('GeometryNodeSortElements', domain='POINT')
    T.put(srt.inputs['Geometry'], CN)
    T.put(srt.inputs['Group ID'], gp)
    T.put(srt.inputs['Sort Weight'], T.index())
    CN = srt.outputs[0]
    CN = T.store(CN, '.mwb_cn', T.index(), 'INT', 'POINT')
    CN = T.store(CN, '.mwb_cs', T.minmax(T.index(), gp, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    CN = T.store(CN, '.mwb_cc', T.acc(1, gp, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    # (each against every other of its region on slim copies — only its ends, length and place: 2026-12-06, every
    # value of every connector copied once per connector of its region was 400 MB a round at 20 x 20 holes)
    XS = _slim(T, CN, (('.mwb_o', 'FLOAT_VECTOR'), ('.mwb_q', 'FLOAT_VECTOR'), ('.mwb_l', 'FLOAT'), ('.mwb_eps', 'FLOAT'),
                       ('.mwb_cn', 'INT'), ('.mwb_cs', 'INT'), ('.mwb_cc', 'INT')))
    dx = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dx.inputs['Geometry'], XS)
    T.put(dx.inputs['Amount'], A('.mwb_cc', 'INT'))
    X = T.store(dx.outputs['Geometry'], '.mwb_j', T.imath('ADD', A('.mwb_cs', 'INT'), dx.outputs['Duplicate Index']),
                'INT', 'POINT')
    X = T.store(X, '.mwb_xdd', dx.outputs['Duplicate Index'], 'INT', 'POINT')
    jx, me = A('.mwb_j', 'INT'), A('.mwb_cn', 'INT')
    o1, q1 = A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_q', 'FLOAT_VECTOR')
    o2, q2 = T.sample(XS, o1, jx, 'FLOAT_VECTOR', 'POINT'), T.sample(XS, q1, jx, 'FLOAT_VECTOR', 'POINT')
    d1, d2 = T.vmath('SUBTRACT', q1, o1), T.vmath('SUBTRACT', q2, o2)
    X = T.store(X, '.mwb_xd', an._cz(T, d1, d2), 'FLOAT', 'POINT')
    xd = A('.mwb_xd', 'FLOAT')
    wx = T.vmath('SUBTRACT', o2, o1)
    tt, uu = T.math('DIVIDE', an._cz(T, wx, d2), xd), T.math('DIVIDE', an._cz(T, wx, d1), xd)

    def inside(v):
        return T.b_and(T.cmp('GREATER_THAN', v, 1e-4), T.cmp('LESS_THAN', v, 1.0 - 1e-4))
    cross = T.b_and(T.cmp('GREATER_THAN', T.math('ABSOLUTE', xd), 1e-12), inside(tt), inside(uu))
    meet = T.cmp('LESS_EQUAL', T.math('MINIMUM', T.math('MINIMUM', T.vmath('DISTANCE', o1, o2), T.vmath('DISTANCE', o1, q2)),
                                      T.math('MINIMUM', T.vmath('DISTANCE', q1, o2), T.vmath('DISTANCE', q1, q2))),
                 T.math('MULTIPLY', eps, 2.0))
    L2 = T.sample(XS, L, jx, 'FLOAT', 'POINT')
    longer = T.b_or(T.cmp('GREATER_THAN', L, T.math('ADD', L2, tiny)),
                    T.b_and(T.cmp('LESS_EQUAL', T.math('ABSOLUTE', T.math('SUBTRACT', L, L2)), tiny),
                            T.cmp('GREATER_THAN', me, jx, 'INT')))
    lose = T.b_and(T.cmp('NOT_EQUAL', jx, me, 'INT'), T.b_or(cross, meet), longer)
    X = T.store(X, '.mwb_lz', T.acc(T.switch('INT', lose, 0, 1), me, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    X = T.geo('GeometryNodeSeparateGeometry', X, T.cmp('EQUAL', A('.mwb_xdd', 'INT'), 0, 'INT'),
              domain='POINT').outputs['Selection']
    for name, dt in (('.mwb_j', 'INT'), ('.mwb_xdd', 'INT'), ('.mwb_xd', 'FLOAT'), ('.mwb_lz', 'INT')):
        CN = T.store(CN, name, T.sample(X, A(name, dt), T.index(), dt, 'POINT'), dt, 'POINT')
    CN = T.store(CN, '.mwb_lose', T.cmp('GREATER_THAN', A('.mwb_lz', 'INT'), 0, 'INT'), 'BOOLEAN', 'POINT')
    lz = A('.mwb_lose', 'BOOLEAN')
    CN = T.store(CN, '.mwb_rx', T.cmp('GREATER_THAN', T.minmax(T.switch('INT', lz, 0, 1), gp, 'INT', 'POINT', 'Max'), 0,
                                      'INT'), 'BOOLEAN', 'POINT')
    LS = T.geo('GeometryNodeSeparateGeometry', CN, lz, domain='POINT').outputs['Selection']
    lp = T.node('GeometryNodeSetPosition')
    T.put(lp.inputs['Geometry'], LS)
    T.put(lp.inputs['Position'], T.xyz(A('.mwb_sbi', 'INT'), 0.0, 0.0))
    return CN, lp.outputs[0]


def _pick_group():
    '''_pick as a group of its own (Candidates in; Connectors, Losers out): the plan's rounds each one node of it.'''
    ng = cc._sub('multi pick')
    s = ng.interface
    s.new_socket('Candidates', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Connectors', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Losers', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    CN, LS = _pick(T, gin.outputs['Candidates'])
    T.put(gout.inputs['Connectors'], CN)
    T.put(gout.inputs['Losers'], LS)
    return ng


def _plan_group():
    '''The connectors of every region on Curve (corners.build's outlines, regions round their holes): Points — each
       end mid-edge, a new vert at its 3D place, with the edge it splits (.mwq_a / .mwq_b, input verts, .mwq_s along
       it from a) and where it goes in its outline (.mwb_ci its curve, .mwb_w its place: the segment's index + how
       far along); Ends — each end on a vert already (.mwb_cp its point in Curve, .mwq_v the input vert); both with
       their connector (.mwb_bid, from 1) and their region's values; Conns — one point per connector (debug: .mwb_o /
       .mwb_q its two ends in the layout). A region where some cut gets no two connectors, or two still cross after
       _ROUNDS plans, gets none.'''
    ng = cc._sub('multi plan')
    s = ng.interface
    s.new_socket('Curve', in_out='INPUT', socket_type='NodeSocketGeometry')
    mg = s.new_socket('Margin', in_out='INPUT', socket_type='NodeSocketFloat')
    mg.default_value = 0.05
    for nm in ('Points', 'Ends', 'Conns'):
        s.new_socket(nm, in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    margin = gin.outputs['Margin']
    A = T.attr
    C = _ring_fields(T, _region_fields(T, gin.outputs['Curve']))
    lay = A('.mwcc_lay', 'FLOAT_VECTOR')
    gp = A('.mwcc_gp', 'INT')
    eps = A('.mwb_eps', 'FLOAT')
    ln = A('.mwb_len', 'FLOAT')
    rnd = A('.mwb_rnd', 'BOOLEAN')
    turn = A('.mwb_turn', 'BOOLEAN')
    ci = A('.mwb_ci', 'INT')
    hole = T.b_not(A('.mwcc_outer', 'BOOLEAN'))
    cyc = A('.mwb_cyc', 'BOOLEAN')

    # ── 1. the segments, every region's together (sorted by region: its first and how many); a side's first and
    # an outline's (an edge's key in 3) ──
    cp = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(cp.inputs['Curve'], C)
    P = T.store(cp.outputs['Points'], '.mwb_cp', T.index(), 'INT', 'POINT')
    srt = T.node('GeometryNodeSortElements', domain='POINT')
    T.put(srt.inputs['Geometry'], P)
    T.put(srt.inputs['Group ID'], gp)
    T.put(srt.inputs['Sort Weight'], T.index())
    P = srt.outputs[0]
    P = T.store(P, '.mwb_st', T.minmax(T.index(), gp, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    P = T.store(P, '.mwb_cnt', T.acc(1, gp, 'INT', 'POINT', 'Total'), 'INT', 'POINT')
    P = T.store(P, '.mwb_s0', T.minmax(T.index(), A('.mwb_sk', 'INT'), 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    P = T.store(P, '.mwb_c0', T.minmax(T.index(), ci, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    # (each outline as one point, its bounding circle; per cut every outline of its region, nearest first: AL — and
    # the ones its circle verts are tried to: KL)
    oo = _call(T, _outlines_group(), {'Points': P})
    P, O, AL, KL = oo['Points'], oo['Outlines'], oo['AL'], oo['KL']
    # (the searches below, each a group made once: a line's way, a ray's first edge — the helper groups they use
    # shared)
    reach_ng, near_ng = _reach_group(), _near_group()
    first_ng = _first_group(near_ng, _per_group('FLOAT', 'Min', _BIG), reach_ng)
    blocked_ng = _blocked_group(near_ng, _per_group('INT', 'Total', 0), reach_ng)

    # ── 2. a cut's sides (a circle's are its verts, in 3): K rays along each, none within a corner's zone, square to
    # it into the face; each to the first edge it meets — another outline (never its own cut), clear of that side's
    # corners — and there: a ring's vert, a vert within eps, else mid-edge ──
    long_ = T.cmp('GREATER_THAN', ln, T.math('MULTIPLY', eps, 4.0 * K))
    dup = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dup.inputs['Geometry'], P)
    T.put(dup.inputs['Amount'], T.switch('INT', T.b_and(hole, cyc, long_, T.b_not(rnd)), 0, K))
    R = T.store(dup.outputs['Geometry'], '.mwb_f', T.math('DIVIDE', T.math('ADD', dup.outputs['Duplicate Index'], 0.5),
                                                          float(K)), 'FLOAT', 'POINT')
    f = A('.mwb_f', 'FLOAT')
    R = T.store(R, '.mwb_o', T.vmath('ADD', lay, T.vmath('SCALE', A('.mwb_d', 'FLOAT_VECTOR'), scale=f)),
                'FLOAT_VECTOR', 'POINT')
    R = T.store(R, '.mwb_dir', A('.mwb_n', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', 'POINT')
    u = T.math('MULTIPLY', f, ln)
    zone = T.math('MINIMUM', T.math('MULTIPLY', ln, 0.25), margin)
    clear = T.b_and(T.b_or(T.b_not(A('.mwb_cor', 'BOOLEAN')), T.cmp('GREATER_EQUAL', u, zone)),
                    T.b_or(T.b_not(A('.mwb_corn', 'BOOLEAN')), T.cmp('GREATER_EQUAL', T.math('SUBTRACT', ln, u), zone)))
    R = T.store(R, '.mwb_mid', T.vmath('DISTANCE', A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_sm', 'FLOAT_VECTOR')),
                'FLOAT', 'POINT')
    R = T.geo('GeometryNodeSeparateGeometry', R, clear, domain='POINT').outputs['Selection']
    R = T.store(R, '.mwb_rid', T.index(), 'INT', 'POINT')
    rid = A('.mwb_rid', 'INT')
    # (each ray against the edges it can meet first — _first_group: the outlines it passes near, not every edge of
    # its region — on slim copies; the first met: the nearest, of two as near the lower segment)
    Q = _call(T, first_ng, {'Rays': _slim(T, R, (('.mwb_o', 'FLOAT_VECTOR'), ('.mwb_dir', 'FLOAT_VECTOR'),
                                                 ('.mwb_eps', 'FLOAT'), ('.mwb_oi', 'INT'))),
                            'AL': AL, 'Outlines': O, 'Points': P})['Copies']
    hit, t = A('.mwb_hit', 'BOOLEAN'), A('.mwb_t', 'FLOAT')
    g = A('.mwb_g', 'INT')
    Q = T.store(Q, '.mwb_tm', T.minmax(T.switch('FLOAT', hit, _BIG, t), rid, 'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    near_ = T.b_and(hit, T.cmp('LESS_EQUAL', t, T.math('ADD', A('.mwb_tm', 'FLOAT'), T.math('MULTIPLY', eps, 1e-3))))
    Q = T.store(Q, '.mwb_gm', T.minmax(T.switch('INT', near_, _BIGI, g), rid, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    HS = _sorted(T, _sep(T, Q, T.b_and(hit, T.cmp('EQUAL', g, A('.mwb_gm', 'INT'), 'INT'))), rid)
    # (the rays that met one, whole, in their order, each with its first edge's values)
    hk = T.node('GeometryNodeSetPosition')
    T.put(hk.inputs['Geometry'], HS)
    T.put(hk.inputs['Position'], T.xyz(rid, 0.0, 0.0))
    H = _sep(T, R, T.cmp('GREATER_THAN', cc._look(T, hk.outputs[0], T.xyz(T.index(), 0.0, 0.0)), 0, 'INT'))
    for name, dt in (('.mwb_g', 'INT'), ('.mwb_den', 'FLOAT'), ('.mwb_t', 'FLOAT'), ('.mwb_s', 'FLOAT'),
                     ('.mwb_hit', 'BOOLEAN'), ('.mwb_tm', 'FLOAT'), ('.mwb_gm', 'INT')):
        H = T.store(H, name, T.sample(HS, A(name, dt), T.index(), dt, 'POINT'), dt, 'POINT')
    H = T.store(H, '.mwb_dd', T.imath('SUBTRACT', g, A('.mwb_st', 'INT')), 'INT', 'POINT')
    H = _target_attrs(T, H, P)
    s_c = an._clamp01(T, A('.mwb_s', 'FLOAT'))
    H = T.store(H, '.mwb_ok', T.b_and(_clear_at(T, s_c, margin), T.cmp('NOT_EQUAL', A('.mwt_ci', 'INT'), ci, 'INT')),
                'BOOLEAN', 'POINT')
    o, dr_ = A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_dir', 'FLOAT_VECTOR')
    H = _land(T, H, s_c, T.vmath('ADD', o, T.vmath('SCALE', dr_, scale=t)))
    # (a circle met: straight in to its vert, at 90 deg to the line across it — never at a slant to it)
    H = _radial_in(T, H, P, margin)
    H = T.store(H, '.mwb_l', T.vmath('DISTANCE', A('.mwb_q', 'FLOAT_VECTOR'), o), 'FLOAT', 'POINT')
    H = T.geo('GeometryNodeSeparateGeometry', H, A('.mwb_ok', 'BOOLEAN'), domain='POINT').outputs['Selection']
    # each side's best: the shortest, then the one nearest the middle of its side
    sk = A('.mwb_sk', 'INT')
    L = A('.mwb_l', 'FLOAT')
    H = T.store(H, '.mwb_lm', T.minmax(L, sk, 'FLOAT', 'POINT', 'Min'), 'FLOAT', 'POINT')
    short = T.cmp('LESS_EQUAL', L, T.math('ADD', A('.mwb_lm', 'FLOAT'), T.math('MULTIPLY', eps, 2.0)))
    H = T.store(H, '.mwb_mm', T.minmax(T.switch('FLOAT', short, _BIG, A('.mwb_mid', 'FLOAT')), sk, 'FLOAT', 'POINT', 'Min'),
                'FLOAT', 'POINT')
    mid_ok = T.b_and(short, T.cmp('LESS_EQUAL', A('.mwb_mid', 'FLOAT'),
                                  T.math('ADD', A('.mwb_mm', 'FLOAT'), T.math('MULTIPLY', eps, 1e-3))))
    H = T.store(H, '.mwb_pk', T.minmax(T.switch('INT', mid_ok, _BIGI, T.index()), sk, 'INT', 'POINT', 'Min'), 'INT', 'POINT')
    SS = T.geo('GeometryNodeSeparateGeometry', H, T.cmp('EQUAL', T.index(), A('.mwb_pk', 'INT'), 'INT'),
               domain='POINT').outputs['Selection']
    SS = T.store(SS, '.mwb_vs', False, 'BOOLEAN', 'POINT')

    # ── 3. a circle's verts (and the gentle turns of a cut round in part): each straight out along its own normal (at
    # 90 deg to the line across it) to each edge it faces, meeting it no steeper than _EDGE_SLANT off square (landing
    # as in 2), the shortest to each edge; to another circle, vert to vert, the pair whose line is the most nearly at
    # 90 deg at both ends — the best to each edge (to each circle) alone, and only with nothing in the way ──
    vsrc = T.b_and(hole, cyc, turn, T.b_or(rnd, T.b_not(A('.mwb_cor', 'BOOLEAN'))))
    V = T.geo('GeometryNodeSeparateGeometry', P, vsrc, domain='POINT').outputs['Selection']
    # (tried on slim copies, to every outline of its face, but each only by the verts that face it, at its points that
    # face the cut, and to a circle by those that can still come out best, none where a third circle stands squarely
    # between: _tries_group — the best of each cut's to each edge (each circle))
    W = _call(T, _tries_group(), {'Verts': V, 'Points': P, 'Outlines': O, 'KL': KL, 'Margin': margin})['Picked']
    W = T.store(W, '.mwb_rid', T.index(), 'INT', 'POINT')
    # ... with nothing in its way: no edge met before its end (_blocked_group: among the outlines it passes near) —
    # each one's line first, as worked out on the whole below (from its vert to where it lands: a circle's vert, else
    # on the edge as _land puts it), so only the ones with a clear way are made whole
    tw, nw = T.sample(P, lay, g, 'FLOAT_VECTOR', 'POINT'), T.sample(P, A('.mwb_n', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT')
    lw = T.sample(P, ln, g, 'FLOAT', 'POINT')
    vw = A('.mwb_vn', 'FLOAT_VECTOR')
    dw = T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', lay, tw), nw)
    fw = T.math('MULTIPLY', T.vmath('DOT_PRODUCT', vw, nw), -1.0)
    hw = T.vmath('ADD', lay, T.vmath('SCALE', vw, scale=T.math('DIVIDE', dw, T.math('MAXIMUM', fw, 1e-6))))
    sw_ = an._clamp01(T, T.math('DIVIDE', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', hw, tw), T.sample(
        P, A('.mwb_d', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT')), T.math('MAXIMUM', T.math('MULTIPLY', lw, lw), 1e-30)))
    rw = T.sample(P, rnd, g, 'BOOLEAN', 'POINT')
    W = T.store(W, '.mwb_q', _land_q(T, T.switch('FLOAT', rw, sw_, 0.0), lw, rw, eps, hw, tw,
                                     T.sample(P, A('.mwb_b', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR', 'POINT')),
                'FLOAT_VECTOR', 'POINT')
    W = T.store(W, '.mwb_o', lay, 'FLOAT_VECTOR', 'POINT')
    W = T.store(W, '.mwb_l', T.vmath('DISTANCE', A('.mwb_q', 'FLOAT_VECTOR'), lay), 'FLOAT', 'POINT')
    W = T.store(W, '.mwb_dir', T.vmath('NORMALIZE', T.vmath('SUBTRACT', A('.mwb_q', 'FLOAT_VECTOR'), lay)),
                'FLOAT_VECTOR', 'POINT')
    # (the two outlines a line can't meet, not looked through: its own cut where convex, the line leaving its vert
    # well outward of both its sides there; and a convex cut it comes straight in to a vert of, well from outside both
    # its sides there — touching it only at that vert, at its end)
    dw_, oiw, viw = A('.mwb_dir', 'FLOAT_VECTOR'), A('.mwb_oi', 'INT'), A('.mwb_vi', 'INT')
    cv = A('.mwo_cv', 'BOOLEAN')
    out_a = T.b_and(T.sample(O, cv, oiw, 'BOOLEAN', 'POINT'),
                    T.cmp('GREATER_THAN', T.vmath('DOT_PRODUCT', dw_, T.sample(V, A('.mwb_nr', 'FLOAT_VECTOR'), viw,
                                                                               'FLOAT_VECTOR', 'POINT')), _OUT),
                    T.cmp('GREATER_THAN', T.vmath('DOT_PRODUCT', dw_, T.sample(V, A('.mwb_n', 'FLOAT_VECTOR'), viw,
                                                                               'FLOAT_VECTOR', 'POINT')), _OUT))
    W = T.store(W, '.mwl_xa', T.switch('INT', out_a, 0, T.imath('ADD', oiw, 1)), 'INT', 'POINT')
    obw = T.sample(P, A('.mwb_oi', 'INT'), g, 'INT', 'POINT')
    in_b = T.b_and(T.sample(P, rnd, g, 'BOOLEAN', 'POINT'), T.cmp('GREATER_THAN', lw, eps),
                   T.b_not(T.sample(P, A('.mwcc_outer', 'BOOLEAN'), g, 'BOOLEAN', 'POINT')),
                   T.sample(O, cv, obw, 'BOOLEAN', 'POINT'),
                   T.cmp('LESS_THAN', T.vmath('DOT_PRODUCT', dw_, T.sample(P, A('.mwb_nr', 'FLOAT_VECTOR'), g, 'FLOAT_VECTOR',
                                                                           'POINT')), -_OUT),
                   T.cmp('LESS_THAN', T.vmath('DOT_PRODUCT', dw_, nw), -_OUT))
    W = T.store(W, '.mwl_xb', T.switch('INT', in_b, 0, T.imath('ADD', obw, 1)), 'INT', 'POINT')
    Y = _call(T, blocked_ng, {'Lines': _slim(T, W, (('.mwb_o', 'FLOAT_VECTOR'), ('.mwb_dir', 'FLOAT_VECTOR'),
                                                    ('.mwb_l', 'FLOAT'), ('.mwb_eps', 'FLOAT'), ('.mwb_oi', 'INT'),
                                                    ('.mwl_xa', 'INT'), ('.mwl_xb', 'INT'))),
                              'AL': AL, 'Outlines': O, 'Points': P})['Lines']
    W = _sep(T, W, T.cmp('EQUAL', T.sample(Y, A('.mwb_bk', 'INT'), T.index(), 'INT', 'POINT'), 0, 'INT'))
    # (the picked with a clear way, whole again: each its vert's every value, and its try's worked out as before)
    W = _back(T, V, W, (('.mwb_rid', 'INT'),))
    W = _target_attrs(T, W, P)
    for name, dt in (('.mwb_n', 'FLOAT_VECTOR'), ('.mwb_d', 'FLOAT_VECTOR'), ('.mwb_vn', 'FLOAT_VECTOR'),
                     ('.mwb_turn', 'BOOLEAN')):
        W = T.store(W, '.mwt_' + name.split('_', 1)[1], T.sample(P, A(name, dt), g, dt, 'POINT'), dt, 'POINT')
    trnd = A('.mwt_rnd', 'BOOLEAN')
    W = T.store(W, '.mwt_key', T.switch('INT', trnd, T.sample(P, A('.mwb_s0', 'INT'), g, 'INT', 'POINT'),
                                        T.sample(P, A('.mwb_c0', 'INT'), g, 'INT', 'POINT')), 'INT', 'POINT')
    nv, ta, tn = A('.mwb_vn', 'FLOAT_VECTOR'), A('.mwt_lay', 'FLOAT_VECTOR'), A('.mwt_n', 'FLOAT_VECTOR')
    te, tl = A('.mwt_d', 'FLOAT_VECTOR'), A('.mwt_len', 'FLOAT')
    # (a circle: its vert g; ca / cb how near 90 deg to the line across each end's vert the line between them runs,
    # as cosines of its slant off each vert's own normal)
    to_r = T.vmath('SUBTRACT', ta, lay)
    dir_r = T.vmath('NORMALIZE', to_r)
    W = T.store(W, '.mwb_ca', T.vmath('DOT_PRODUCT', nv, dir_r), 'FLOAT', 'POINT')
    W = T.store(W, '.mwb_cb', T.math('MULTIPLY', T.vmath('DOT_PRODUCT', A('.mwt_vn', 'FLOAT_VECTOR'), dir_r), -1.0),
                'FLOAT', 'POINT')
    ca, cb = A('.mwb_ca', 'FLOAT'), A('.mwb_cb', 'FLOAT')
    ok_r = T.b_and(trnd, A('.mwt_turn', 'BOOLEAN'), T.cmp('GREATER_THAN', T.vmath('LENGTH', to_r), eps),
                   T.cmp('GREATER_EQUAL', ca, _COS_FACE), T.cmp('GREATER_EQUAL', cb, _COS_FACE))
    # (an edge: straight out from the vert along its own normal to where that meets the edge's line; fc how square)
    W = T.store(W, '.mwb_ft', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', lay, ta), tn), 'FLOAT', 'POINT')
    dist = A('.mwb_ft', 'FLOAT')
    W = T.store(W, '.mwb_fc', T.math('MULTIPLY', T.vmath('DOT_PRODUCT', nv, tn), -1.0), 'FLOAT', 'POINT')
    fc = A('.mwb_fc', 'FLOAT')
    W = T.store(W, '.mwb_hp', T.vmath('ADD', lay, T.vmath('SCALE', nv, scale=T.math('DIVIDE', dist,
                                                                                    T.math('MAXIMUM', fc, 1e-6)))),
                'FLOAT_VECTOR', 'POINT')
    hp = A('.mwb_hp', 'FLOAT_VECTOR')
    W = T.store(W, '.mwb_sf', T.math('DIVIDE', T.vmath('DOT_PRODUCT', T.vmath('SUBTRACT', hp, ta), te),
                                     T.math('MAXIMUM', T.math('MULTIPLY', tl, tl), 1e-30)), 'FLOAT', 'POINT')
    sf = A('.mwb_sf', 'FLOAT')
    sfc = an._clamp01(T, sf)
    ok_f = T.b_and(T.b_not(trnd), T.cmp('GREATER_THAN', dist, eps), T.cmp('GREATER_EQUAL', fc, _COS_EDGE),
                   T.cmp('GREATER_EQUAL', sf, -1e-7), T.cmp('LESS_EQUAL', sf, 1.0 + 1e-7), _clear_at(T, sfc, margin))
    W = T.store(W, '.mwb_ok', T.b_and(T.b_or(ok_r, ok_f), T.cmp('NOT_EQUAL', A('.mwt_ci', 'INT'), ci, 'INT')),
                'BOOLEAN', 'POINT')
    W = T.store(W, '.mwb_o', lay, 'FLOAT_VECTOR', 'POINT')
    W = _land(T, W, T.switch('FLOAT', trnd, sfc, 0.0), hp)
    q_ = A('.mwb_q', 'FLOAT_VECTOR')
    W = T.store(W, '.mwb_l', T.vmath('DISTANCE', q_, lay), 'FLOAT', 'POINT')
    W = T.store(W, '.mwb_dir', T.vmath('NORMALIZE', T.vmath('SUBTRACT', q_, lay)), 'FLOAT_VECTOR', 'POINT')
    # (what the best to each is picked by: to an edge the shortest; to a circle the pair the most nearly at 90 deg at
    # both ends, the worse of its two the best — Ryuu: "balanced ... as close to 90 degrees on both circles")
    W = T.store(W, '.mwb_cost', T.switch('FLOAT', trnd, L, T.math('SUBTRACT', 1.0, T.math('MINIMUM', ca, cb))),
                'FLOAT', 'POINT')
    # (its way checked above: clear)
    VS = T.store(W, '.mwb_bk', 0, 'INT', 'POINT')
    VS = T.store(VS, '.mwb_f', 0.0, 'FLOAT', 'POINT')
    VS = T.store(VS, '.mwb_vs', True, 'BOOLEAN', 'POINT')
    sj = T.node('GeometryNodeJoinGeometry')
    T.put(sj.inputs[0], VS)
    T.put(sj.inputs[0], SS)
    SB = T.store(sj.outputs[0], '.mwb_sbi', T.index(), 'INT', 'POINT')
    SB = T.store(SB, '.mwb_blk', False, 'BOOLEAN', 'POINT')
    SB = _sector(T, SB)
    # (a round array's face: each one's far end's copy, and whether it ends on the face's outline — _pick's ring rule)
    SB = T.store(SB, '.mwb_trk', T.sample(P, A('.mwb_rk', 'INT'), g, 'INT', 'POINT'), 'INT', 'POINT')
    SB = T.store(SB, '.mwb_tout', T.sample(P, A('.mwcc_outer', 'BOOLEAN'), g, 'BOOLEAN', 'POINT'), 'BOOLEAN', 'POINT')

    # ── 4. the plan: each cut's two; two that cross or meet: the longer out, and again (a single value: a plan with
    # none such ends it, the next plans never run) ──
    plans = []
    pick_ng = _pick_group()
    for _r in range(_ROUNDS):
        pk = T.node('GeometryNodeGroup')
        pk.node_tree = pick_ng
        T.put(pk.inputs['Candidates'], SB)
        CN, LS = pk.outputs['Connectors'], pk.outputs['Losers']
        nls = T.node('GeometryNodeAttributeDomainSize', component='POINTCLOUD')
        T.put(nls.inputs['Geometry'], LS)
        plans.append((CN, T.cmp('GREATER_THAN', nls.outputs['Point Count'], 0, 'INT')))
        SB = T.store(SB, '.mwb_blk', T.b_or(A('.mwb_blk', 'BOOLEAN'), T.cmp('GREATER_THAN', cc._look(
            T, LS, T.xyz(A('.mwb_sbi', 'INT'), 0.0, 0.0)), 0, 'INT')), 'BOOLEAN', 'POINT')
    CN = plans[-1][0]
    for CN_r, more in reversed(plans[:-1]):
        CN = T.switch('GEOMETRY', more, CN_r, CN)
    # a region where some cut got no two, or two still cross: none
    CN = T.geo('GeometryNodeSeparateGeometry', CN, T.b_and(A('.mwb_rgok', 'BOOLEAN'), T.b_not(A('.mwb_rx', 'BOOLEAN'))),
               domain='POINT').outputs['Selection']
    CN = T.store(CN, '.mwb_bid', T.imath('ADD', T.index(), 1), 'INT', 'POINT')

    # ── 5. their ends: 0 the cut's (mid-side; a circle's vert), 1 where it lands ──
    dup3 = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dup3.inputs['Geometry'], CN)
    dup3.inputs['Amount'].default_value = 2
    E = T.store(dup3.outputs['Geometry'], '.mwb_e', dup3.outputs['Duplicate Index'], 'INT', 'POINT')
    far = T.cmp('EQUAL', A('.mwb_e', 'INT'), 1, 'INT')
    E = T.store(E, '.mwb_ev', T.switch('BOOLEAN', far, A('.mwb_vs', 'BOOLEAN'), A('.mwb_tv', 'BOOLEAN')), 'BOOLEAN', 'POINT')
    s_ = A('.mwb_s', 'FLOAT')
    fs = T.switch('FLOAT', far, f, s_)
    E = T.store(E, '.mwq_s', fs, 'FLOAT', 'POINT')
    E = T.store(E, '.mwq_a', T.switch('INT', far, A('.mwcc_ovi', 'INT'), A('.mwt_ovi', 'INT')), 'INT', 'POINT')
    E = T.store(E, '.mwq_b', T.switch('INT', far, A('.mwb_vb', 'INT'), A('.mwt_vb', 'INT')), 'INT', 'POINT')
    E = T.store(E, '.mwb_w', T.math('ADD', T.switch('INT', far, A('.mwb_kin', 'INT'), A('.mwt_kin', 'INT')), fs),
                'FLOAT', 'POINT')
    E = T.store(E, '.mwb_ci', T.switch('INT', far, ci, A('.mwt_ci', 'INT')), 'INT', 'POINT')
    tb = A('.mwb_tb', 'BOOLEAN')
    E = T.store(E, '.mwb_cp', T.switch('INT', far, A('.mwb_cp', 'INT'),
                                       T.switch('INT', tb, A('.mwt_cp', 'INT'), A('.mwt_cpb', 'INT'))), 'INT', 'POINT')
    E = T.store(E, '.mwq_v', T.switch('INT', far, A('.mwcc_ovi', 'INT'),
                                      T.switch('INT', tb, A('.mwt_ovi', 'INT'), A('.mwt_vb', 'INT'))), 'INT', 'POINT')
    E = T.store(E, '.mwcc_lay', T.switch('VECTOR', far, A('.mwb_o', 'FLOAT_VECTOR'), A('.mwb_q', 'FLOAT_VECTOR')),
                'FLOAT_VECTOR', 'POINT')
    p3 = T.switch('VECTOR', far, an._lerp(T, A('.mwcc_p', 'FLOAT_VECTOR'), A('.mwb_pb', 'FLOAT_VECTOR'), fs),
                  an._lerp(T, A('.mwt_p', 'FLOAT_VECTOR'), A('.mwt_pb', 'FLOAT_VECTOR'), fs))
    E = T.store(E, '.mwcc_p', p3, 'FLOAT_VECTOR', 'POINT')
    sp = T.node('GeometryNodeSetPosition')
    T.put(sp.inputs['Geometry'], E)
    T.put(sp.inputs['Position'], A('.mwcc_p', 'FLOAT_VECTOR'))
    E = sp.outputs[0]
    # ── 6. a region where two ends still meet in one place (two connectors on one vert): none either ──
    lay_e = A('.mwcc_lay', 'FLOAT_VECTOR')
    ion = T.node('GeometryNodeIndexOfNearest')
    T.put(ion.inputs['Position'], lay_e)
    T.put(ion.inputs['Group ID'], gp)
    twin = T.b_and(ion.outputs['Has Neighbor'], T.cmp('LESS_EQUAL', T.vmath('DISTANCE', lay_e, T.at(
        lay_e, ion.outputs['Index'], 'FLOAT_VECTOR', 'POINT')), T.math('MULTIPLY', eps, 2.0)))
    EB = T.geo('GeometryNodeSeparateGeometry', E, twin, domain='POINT').outputs['Selection']
    eb = T.node('GeometryNodeSetPosition')
    T.put(eb.inputs['Geometry'], EB)
    T.put(eb.inputs['Position'], T.xyz(gp, 0.0, 0.0))

    def clean(G_):
        return T.geo('GeometryNodeSeparateGeometry', G_, T.cmp('EQUAL', cc._look(T, eb.outputs[0], T.xyz(gp, 0.0, 0.0)), 0,
                                                              'INT'), domain='POINT').outputs['Selection']
    E = clean(E)
    T.put(gout.inputs['Conns'], clean(CN))
    ev = A('.mwb_ev', 'BOOLEAN')
    # (the new verts as anchors._insert_group takes them: its eps; and which of them are these, found by .mwb_qi)
    PO = T.geo('GeometryNodeSeparateGeometry', E, T.b_not(ev), domain='POINT').outputs['Selection']
    PO = T.store(PO, '.mwe_eps', eps, 'FLOAT', 'POINT')
    PO = T.store(PO, '.mwb_my', True, 'BOOLEAN', 'POINT')
    PO = T.store(PO, '.mwb_qi', T.index(), 'INT', 'POINT')
    T.put(gout.inputs['Points'], PO)
    T.put(gout.inputs['Ends'], T.geo('GeometryNodeSeparateGeometry', E, ev, domain='POINT').outputs['Selection'])
    return ng


def _faces_group():
    '''The faces of every region on Curve, its connectors in (Points: new verts, each on its outline at .mwb_ci /
       .mwb_w; Ends: on a vert of it, .mwb_cp): one curve per face, its points in order round it with every value
       they carry. Walked as the region's outline with the face on the left: along the outline to a connector's
       end, across the connector, on from its other end — each end visited twice, once each way.'''
    ng = cc._sub('multi faces')
    s = ng.interface
    for nm in ('Curve', 'Points', 'Ends'):
        s.new_socket(nm, in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Faces', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Points', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = cc._T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    A = T.attr
    C = gin.outputs['Curve']
    ci, kin = an._curve_fields(T)
    C = T.store(C, '.mwb_ci', ci, 'INT', 'POINT')
    C = T.store(C, '.mwb_w', kin, 'FLOAT', 'POINT')
    # an end on a vert: its connector there
    ek = T.node('GeometryNodeSetPosition')
    T.put(ek.inputs['Geometry'], gin.outputs['Ends'])
    T.put(ek.inputs['Position'], T.key3(A('.mwb_cp', 'INT')))
    hit = cc._look(T, ek.outputs[0], T.key3(T.index()))
    C = T.store(C, '.mwb_bid', T.switch('INT', T.cmp('GREATER_THAN', hit, 0, 'INT'), 0,
                                        T.sample(gin.outputs['Ends'], A('.mwb_bid', 'INT'), T.imath('SUBTRACT', hit, 1),
                                                 'INT', 'POINT')), 'INT', 'POINT')
    C = T.store(C, '.mwb_new', False, 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwb_cpy', False, 'BOOLEAN', 'POINT')
    ovi = A('.mwcc_ovi', 'INT')
    C = T.store(C, '.mwb_onx', T.at(ovi, an._offset(T, 1), 'INT', 'POINT'), 'INT', 'POINT')
    cp = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(cp.inputs['Curve'], C)
    CP = cp.outputs['Points']
    N = T.store(gin.outputs['Points'], '.mwb_new', True, 'BOOLEAN', 'POINT')
    N = T.store(N, '.mwb_cpy', False, 'BOOLEAN', 'POINT')
    # a new vert on an edge another region's outline runs the other way (both faces of the edge rebuilt): put in
    # there too, as a vert of that outline (no end there) with that region's values — unless that region has its own
    # new vert in that place (two connectors landing on their shared edge at one spot: one vert, the insert's)
    qa, qb, qs = A('.mwq_a', 'INT'), A('.mwq_b', 'INT'), A('.mwq_s', 'FLOAT')
    ck = T.node('GeometryNodeSetPosition')
    T.put(ck.inputs['Geometry'], CP)
    T.put(ck.inputs['Position'], T.key2(ovi, A('.mwb_onx', 'INT')))
    rv = T.imath('SUBTRACT', cc._look(T, ck.outputs[0], T.key2(qb, qa)), 1)
    nk = T.node('GeometryNodeSetPosition')
    T.put(nk.inputs['Geometry'], N)
    T.put(nk.inputs['Position'], T.key2(qa, qb))
    tw = T.imath('SUBTRACT', cc._look(T, nk.outputs[0], T.key2(qb, qa)), 1)
    twin = T.b_and(T.cmp('GREATER_EQUAL', tw, 0, 'INT'), T.cmp('LESS_EQUAL', T.vmath(
        'DISTANCE', T.position(), T.sample(N, T.position(), tw, 'FLOAT_VECTOR', 'POINT')),
        T.math('MULTIPLY', A('.mwe_eps', 'FLOAT'), 2.0)))
    NC = T.geo('GeometryNodeSeparateGeometry', N, T.b_and(T.cmp('GREATER_EQUAL', rv, 0, 'INT'), T.b_not(twin)),
               domain='POINT').outputs['Selection']
    NC = T.store(NC, '.mwb_w', T.math('ADD', T.sample(CP, A('.mwb_w', 'FLOAT'), rv, 'FLOAT', 'POINT'),
                                      T.math('SUBTRACT', 1.0, qs)), 'FLOAT', 'POINT')
    NC = T.store(NC, '.mwb_srcg', A('.mwcc_gp', 'INT'), 'INT', 'POINT')
    for name, dt in (('.mwb_ci', 'INT'), ('.mwcc_gp', 'INT'), ('.mwcc_nr', 'FLOAT_VECTOR'), ('.mwcc_ap', 'FLOAT'),
                     ('.mwcc_outer', 'BOOLEAN')):
        NC = T.store(NC, name, T.sample(CP, A(name, dt), rv, dt, 'POINT'), dt, 'POINT')
    NC = T.store(NC, '.mwb_bid', 0, 'INT', 'POINT')
    NC = T.store(NC, '.mwb_cpy', True, 'BOOLEAN', 'POINT')
    jn = T.node('GeometryNodeJoinGeometry')
    T.put(jn.inputs[0], N)
    T.put(jn.inputs[0], NC)
    T.put(jn.inputs[0], CP)
    p2c = T.node('GeometryNodePointsToCurves')
    T.put(p2c.inputs['Points'], jn.outputs[0])
    T.put(p2c.inputs['Curve Group ID'], A('.mwb_ci', 'INT'))
    T.put(p2c.inputs['Weight'], A('.mwb_w', 'FLOAT'))
    cyc = T.node('GeometryNodeSetSplineCyclic')
    T.put(cyc.inputs['Curve'], p2c.outputs['Curves'])
    cyc.inputs['Cyclic'].default_value = True
    G = cyc.outputs[0]
    # the walk's steps: each point once (on along its outline), a connector's end twice (the second copy: across)
    bid = A('.mwb_bid', 'INT')
    isb = T.cmp('GREATER_THAN', bid, 0, 'INT')
    amount = T.switch('INT', isb, 1, 2)
    G = T.store(G, '.mwb_no', T.imath('SUBTRACT', T.acc(amount, 0, 'INT', 'POINT', 'Leading'), amount), 'INT', 'POINT')
    pmin = T.minmax(T.index(), bid, 'INT', 'POINT', 'Min')
    pmax = T.minmax(T.index(), bid, 'INT', 'POINT', 'Max')
    G = T.store(G, '.mwb_pt', T.switch('INT', T.cmp('EQUAL', T.index(), pmin, 'INT'), pmin, pmax), 'INT', 'POINT')
    G = T.store(G, '.mwb_nx', an._offset(T, 1), 'INT', 'POINT')
    no, nxa, pt = A('.mwb_no', 'INT'), A('.mwb_nx', 'INT'), A('.mwb_pt', 'INT')
    G = T.store(G, '.mwb_nxn', T.imath('ADD', T.at(no, nxa, 'INT', 'POINT'),
                                       T.switch('INT', T.at(isb, nxa, 'BOOLEAN', 'POINT'), 0, 1)), 'INT', 'POINT')
    G = T.store(G, '.mwb_ptn', T.at(no, pt, 'INT', 'POINT'), 'INT', 'POINT')
    gp2 = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(gp2.inputs['Curve'], G)
    dup = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dup.inputs['Geometry'], gp2.outputs['Points'])
    T.put(dup.inputs['Amount'], amount)
    D = T.store(dup.outputs['Geometry'], '.mwb_dd', dup.outputs['Duplicate Index'], 'INT', 'POINT')
    across = T.cmp('EQUAL', A('.mwb_dd', 'INT'), 1, 'INT')
    D = T.store(D, '.mwb_next', T.switch('INT', across, A('.mwb_nxn', 'INT'), A('.mwb_ptn', 'INT')), 'INT', 'POINT')
    D = T.store(D, '.mwb_node', T.index(), 'INT', 'POINT')
    D = T.store(D, '.mwb_sv', T.b_and(T.b_not(across), isb), 'BOOLEAN', 'POINT')
    pv = T.node('GeometryNodePointsToVertices')
    T.put(pv.inputs['Points'], D)
    ep = T.node('GeometryNodeEdgePathsToCurves')
    T.put(ep.inputs['Mesh'], pv.outputs['Mesh'])
    T.put(ep.inputs['Start Vertices'], A('.mwb_sv', 'BOOLEAN'))
    T.put(ep.inputs['Next Vertex Index'], A('.mwb_next', 'INT'))
    F = ep.outputs['Curves']
    # one curve per face: the walk from its smallest start
    c3, k3 = an._curve_fields(T)
    node = A('.mwb_node', 'INT')
    first = T.minmax(T.switch('INT', A('.mwb_sv', 'BOOLEAN'), _BIGI, node), c3, 'INT', 'POINT', 'Min')
    F = T.store(F, '.mwb_keep', T.switch('FLOAT', T.b_and(T.cmp('EQUAL', k3, 0, 'INT'), T.cmp('EQUAL', node, first, 'INT')),
                                         0.0, 1.0), 'FLOAT', 'POINT')
    F = T.geo('GeometryNodeSeparateGeometry', F, T.cmp('GREATER_THAN', T.on(A('.mwb_keep', 'FLOAT'), 'FLOAT', 'CURVE'), 0.0),
              domain='CURVE').outputs['Selection']
    # a region its walk can't build: a connector without its other end, or one with one face on both sides (it
    # closes no loop: its cut joined to the rest by nothing else) — out, with its new verts; the others stay
    gpa = A('.mwcc_gp', 'INT')
    c4, _k4 = an._curve_fields(T)
    acr = T.b_and(T.cmp('EQUAL', A('.mwb_dd', 'INT'), 1, 'INT'), isb)
    grp = T.switch('INT', acr, 0, bid)
    lone = T.b_and(acr, T.cmp('EQUAL', T.minmax(T.switch('INT', acr, _BIGI, c4), grp, 'INT', 'POINT', 'Min'),
                               T.minmax(T.switch('INT', acr, -1, c4), grp, 'INT', 'POINT', 'Max'), 'INT'))
    BF = T.geo('GeometryNodeSeparateGeometry', F, lone, domain='POINT').outputs['Selection']
    BG = T.geo('GeometryNodeSeparateGeometry', gp2.outputs['Points'], T.b_and(isb, T.cmp(
        'NOT_EQUAL', T.acc(T.switch('INT', isb, 0, 1), bid, 'INT', 'POINT', 'Total'), 2, 'INT')),
        domain='POINT').outputs['Selection']
    # ... or not as many faces as its connectors make (1 + connectors - holes: every cut joined to the part's outline,
    # else a face would keep a hole — a cluster of cuts joined only to each other)
    gk = T.node('GeometryNodeSetPosition')
    T.put(gk.inputs['Geometry'], gp2.outputs['Points'])
    T.put(gk.inputs['Position'], T.xyz(gpa, 0.0, 0.0))
    ends_n = T.acc(T.switch('INT', isb, 0, 1), gpa, 'INT', 'POINT', 'Total')
    outl_n = T.acc(T.switch('INT', T.cmp('EQUAL', A('.mwb_w', 'FLOAT'), 0.0), 0, 1), gpa, 'INT', 'POINT', 'Total')
    GK = T.store(gk.outputs[0], '.mwb_fx', T.imath('SUBTRACT', T.imath('ADD', 1, T.imath('DIVIDE_FLOOR', ends_n, 2)),
                                                    T.imath('SUBTRACT', outl_n, 1)), 'INT', 'POINT')
    # (one point a region to look its count up by: 2026-12-06, every point of a region at the one place made each
    # look-up go through them all — 0.2 s an update with 8 x 8 holes in one face)
    GK = T.geo('GeometryNodeSeparateGeometry', GK, T.cmp('EQUAL', T.index(), T.minmax(T.index(), gpa, 'INT', 'POINT', 'Min'),
                                                          'INT'), domain='POINT').outputs['Selection']
    _c5, k5 = an._curve_fields(T)
    fgp = T.on(gpa, 'INT', 'CURVE')
    nfc = T.acc(1, fgp, 'INT', 'CURVE', 'Total')
    want = T.sample(GK, A('.mwb_fx', 'INT'), T.imath('SUBTRACT', cc._look(T, GK, T.xyz(gpa, 0.0, 0.0)), 1), 'INT', 'POINT')
    BC = T.geo('GeometryNodeSeparateGeometry', F, T.b_and(T.cmp('EQUAL', k5, 0, 'INT'), T.cmp(
        'NOT_EQUAL', T.on(nfc, 'INT', 'POINT'), want, 'INT')), domain='POINT').outputs['Selection']
    bj = T.node('GeometryNodeJoinGeometry')
    T.put(bj.inputs[0], BF)
    T.put(bj.inputs[0], BG)
    T.put(bj.inputs[0], BC)
    bk = T.node('GeometryNodeSetPosition')
    T.put(bk.inputs['Geometry'], bj.outputs[0])
    T.put(bk.inputs['Position'], T.xyz(gpa, 0.0, 0.0))
    good = T.cmp('EQUAL', cc._look(T, bk.outputs[0], T.xyz(gpa, 0.0, 0.0)), 0, 'INT')
    F = T.geo('GeometryNodeSeparateGeometry', F, good, domain='CURVE').outputs['Selection']
    # (and a new vert put in from a region that is out: not there either)
    F = T.geo('GeometryNodeSeparateGeometry', F, T.b_not(T.b_and(A('.mwb_cpy', 'BOOLEAN'), T.cmp('GREATER_THAN', cc._look(
        T, bk.outputs[0], T.xyz(A('.mwb_srcg', 'INT'), 0.0, 0.0)), 0, 'INT'))), domain='POINT').outputs['Selection']
    cyc2 = T.node('GeometryNodeSetSplineCyclic')
    T.put(cyc2.inputs['Curve'], F)
    cyc2.inputs['Cyclic'].default_value = True
    T.put(gout.inputs['Faces'], cyc2.outputs[0])
    T.put(gout.inputs['Points'], T.geo('GeometryNodeSeparateGeometry', gin.outputs['Points'], good,
                                       domain='POINT').outputs['Selection'])
    return ng
