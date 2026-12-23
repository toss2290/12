'''Unbevel and ReBevel, Edit Mode Q menu (Ryuu, 2026-11-07). A bevel that is real geometry back to the sharp edge it
was made from: Unbevel leaves it sharp ("completely nuke it ... just like in Mesh Machine"), ReBevel starts Blender's own
Ctrl+B on that edge at the old width and segments ("as if I was Control B in that again").

Pick any one face of the bevel: the rest of it is found here (his choice) — every row across it, its whole length, and
every bevel joined to it through a corner (a rounded cube's whole bevel; his choice too).

How a bevel is told from the surface it's on, from the picked face out:
- Across: the rows, each a quad bent on both its long edges the same way, no wider than a few times the picked one,
  those long edges near parallel, the whole turn under 175 deg. They stop where the next face is the surface: much
  wider, or past a sharp edge (its far edge bends far more than the bevel's own), or a thin face that is no bevel strip
  (a cylinder's side, a sliver).
- Along: column after column while the next one has the same rows with the surface beyond both sides. Where it stops:
  a face the bevel ended on (an n-gon), or a corner: the corner's own small faces (every edge bent), and the bevels
  that meet there, each walked the same way.
Then every cross-section, and every corner, goes to one point: where the faces round it meet (their planes, and the
lines of their edges running into it), welded.'''
import math

import bmesh
import bpy
from . import qui as _qui

_BENT = math.radians(0.05)        # a bend at least this is one of the bevel's own (MW Bevel's rails: ~3 deg; profile
                                  # 0.7 at 10 segments: 0.1 deg)
_ROW_WIDE = 1.6                   # a row within this many times the picked face's width, either way (Blender spaces a
                                  # bevel's rows evenly, at every profile: one 3 x as wide is a cut cylinder's sliver)
_EXACT = 0.03                     # a face within 3 % of the rows' width: one of them
_KEPT_WIDE = 2.0                  # a face this many times wider than that: the surface
_SURFACE_REACH = 0.5              # the surface past a rail reaches out at least half a row
_JUMP = 1.5                       # an edge bent this many times more than the bevel's most: a sharp edge past it
_ONE_ROW_SKEW = 1.5               # one row whose long edges bend more apart than this: no chamfer (_walk)
_TURN_MAX = math.radians(175.0)   # a bevel turns less than this from one side to the other
_SOFT = math.radians(5.0)         # a bend under this may go either way (see _agrees)
_PARALLEL = math.cos(math.radians(12.0))   # the rows' long edges: within this of the picked face's (a column's
                                           # are offsets of one edge: under 1 deg apart; a walk round a curved
                                           # strip's columns turns 16 deg a step even on a tilted fillet)
_CORNER_REACH = 2.0               # a corner's faces lie within this many of its bevels' widths
_ROW_STRAIGHT = math.cos(math.radians(5.0))   # a point on a row's end side bent less than this is no corner of the row:
                                              # where another surface crosses a round's profile its point sits a hair
                                              # off the row's end line (2026-11-29, his Cube: 1.9 deg, the walk across
                                              # his bigger round stopped there and Unbevel flattened half of it)
# A bevel made with a concave profile (under 0.25): Blender's curve meets each side square, so its rows bend one way
# and its two end rows' outer edges bend the other way, sharply — Ryuu, 2026-12-04, a cube's edge bevelled with a
# custom profile, its two end rows squared with Alt+A: ReBevel took those two rows for the sides and rebevelled the
# rows between them as an inside corner. Such an end row (_cove_end) is one of the bevel when:
_COVE_EXACT = 0.1                     # it's as wide as the rows, within 10 % (his squared ends moved the rows next to
                                      # them: 0.247 to 0.258 wide, the ends 0.256)
_COVE_ALIKE = 0.25                    # the two end rows' outer edges bend within a quarter of each other
_COVE_TURN_MIN = math.radians(10.0)   # and the sides past them meet at a corner of at least this


def _bend(e, cache):
    '''Edge e's bend (radians, + convex), None on an open or 3-face edge.'''
    try:
        return cache[e]
    except KeyError:
        b = e.calc_face_angle_signed(None) if len(e.link_faces) == 2 else None
        cache[e] = b
        return b


def _other(e, f):
    fs = e.link_faces
    if len(fs) != 2:
        return None
    return fs[1] if fs[0] is f else fs[0]


def _opposite(f, e):
    '''The edge across quad f from its edge e. Four-cornered f with more points (_corner_verts): the far side when e
       and it are whole sides, one edge each — a Smart Bevel (Ctrl+W) row that stops flat against a step has an extra
       point on its END side, where the step's faces meet (Ryuu's notched cube, 2026-11-29: "we should be able to
       rebevel it and like re-control W it").'''
    if len(f.verts) == 4:
        for lp in f.loops:
            if lp.edge is e:
                return lp.link_loop_next.link_loop_next.edge
        return None
    corners = _corner_verts(f, _ROW_STRAIGHT)
    if len(corners) != 4 or e.verts[0] not in corners or e.verts[1] not in corners:
        return None
    for x in f.edges:
        if (x is not e and x.verts[0] in corners and x.verts[1] in corners
                and x.verts[0] not in e.verts and x.verts[1] not in e.verts):
            return x
    return None


def _sides(f, e):
    '''Quad f's two edges either side of its edge e.'''
    for lp in f.loops:
        if lp.edge is e:
            return lp.link_loop_next.edge, lp.link_loop_prev.edge
    return None, None


def _dir(e):
    d = e.verts[1].co - e.verts[0].co
    n = d.length
    return d / n if n > 1e-12 else None


def _thin(f):
    '''Face f's narrow size: its area over its longest edge.'''
    longest = max((e.calc_length() for e in f.edges), default=0.0)
    return f.calc_area() / longest if longest > 1e-12 else 0.0


def _width_from(f, e):
    '''How far face f reaches from edge e's line.'''
    a = e.verts[0].co
    d = e.verts[1].co - a
    l2 = d.length_squared
    if l2 < 1e-24:
        return 0.0
    w = 0.0
    for v in f.verts:
        if v in e.verts:
            continue
        p = v.co - a
        w = max(w, (p - d * (p.dot(d) / l2)).length)
    return w


def _reach(g, e, cache, need):
    '''How far the surface past edge e reaches from it: face g, and on across its far edges while they lie flat (a loop
       cut on the surface; Topo Pac-Man leaves one close past a rail: Ryuu, 2026-11-07, Unbevel said "no bevel"), until
       it reaches need or bends.'''
    w = _width_from(g, e)
    f, x, seen = g, e, {g}
    while w < need and len(f.verts) == 4:
        xo = _opposite(f, x)
        b = _bend(xo, cache) if xo is not None else None
        h = _other(xo, f) if b is not None and abs(b) < _BENT else None
        if h is None or h in seen:
            break
        seen.add(h)
        w = max(w, _width_from(h, e))
        f, x = h, xo
    return w


def _agrees(b, sign):
    '''Bend b goes the bevel's way (sign): or is too slight to say — a rail's few degrees can flip where Blender's
       bevel twists a row (a floor fillet over a cutter's rounded corner: +3 deg in a -42 deg round).'''
    return abs(b) < _SOFT or (b > 0) == (sign > 0)


class _Profile:
    '''A bevel's cross-section: rows (quads, side A to side B), bounds (rail A, the rows' long edges, rail B), the
       surface past each rail, and the walk's numbers (width w, most bend, bend sign).'''
    __slots__ = ('rows', 'bounds', 'face_a', 'face_b', 'st')

    def __init__(self, rows, bounds, face_a, face_b, st):
        self.rows, self.bounds, self.face_a, self.face_b, self.st = rows, bounds, face_a, face_b, st


def _row_kind(g, e, st, cache):
    '''Face g, reached across e: 'row' (the bevel's next row), 'turned' (one, but its long edges turn away: the walk
       runs along a curved strip, not across a bevel), or None.
       A face exactly as wide as the rows is one whatever it bends (Blender spaces them evenly: at profile 0.7 and 10
       segments the bends grow 12 x from the rail in, at 0.85 the outer rows lie flat); any other must be near that
       width and bend no more than half again the bevel's most (past it: a sharp edge, the surface beyond).'''
    if len(g.verts) != 4 and len(_corner_verts(g, _ROW_STRAIGHT)) != 4:
        return None   # (four corners with an extra point on an end side: a Ctrl+W row stopped flat — _opposite)
    eo = _opposite(g, e)
    b = _bend(eo, cache) if eo is not None else None
    if b is None:
        return None
    w = _width_from(g, e)
    # as wide as the picked face, or as the row the walk just left: on an edge whose faces don't meet square Blender's
    # rows aren't all one width (its profile is skewed onto the corner), their widths only change a little from row to
    # row — a high profile's outer rows lie near flat (MW Bevel's 0.7 at 12 segments on a 60 deg edge: its rails bend
    # 0.049 deg, the rows 17 % narrower than the middle ones) and were taken for the surface (2026-12-04)
    wp = st.get('wp', st['w'])
    exact = abs(w - st['w']) <= _EXACT * st['w'] or abs(w - wp) <= _EXACT * wp
    if abs(b) < _BENT:
        if not exact:
            return None   # flat past it: the surface (or a loop on it)
    elif not _agrees(b, st['sign']):
        return None
    elif not exact and (abs(b) > _JUMP * st['max'] or w > _ROW_WIDE * st['w'] or w * _ROW_WIDE < st['w']):
        return None
    d = _dir(eo)
    if d is None or abs(d.dot(st['dir'])) < _PARALLEL:
        return 'turned'
    return 'row'


_SURF = [frozenset()]   # faces a walk takes for the surface whatever they look like (a bevel a newer one runs on)
_LAYER = [False]        # a walk along a newer bevel: every older bevel at its rails is the surface
_SEEDS = [frozenset()]  # the faces picked: a bevel run over the picked one that has picked faces too goes with it
_NO_SIDE = [False]      # unbevel's second try: no bevel taken for one run over another (Blender's arc miter is one)


def _kept_plain(g, e, st, cache):
    '''Face g, reached across e, the surface by its size or a sharp edge past it.'''
    if g in _SURF[0] or _thin(g) > _KEPT_WIDE * st['w']:
        return True
    if len(g.verts) == 4:
        eo = _opposite(g, e)
        b = _bend(eo, cache) if eo is not None else None
        if b is not None and abs(b) > _JUMP * st['max']:
            return True
    return False


_OLDER = [False]   # find_bevel's second try: a strip of rows another width at a rail is an older bevel (the surface)


def _same_bevel(g, e, st, cache):
    '''Quad g, reached across e, a strip of a bevel running away from e (its own rows end on the surface): more
       bevel, not the surface. On find_bevel's second try only one of this same bevel (rows exactly as wide): a strip
       another width is an older bevel this one runs on (a cutter's rounded corner under a cut's rim).'''
    if _LAYER[0]:
        return False
    a, b = _sides(g, e)
    if a is None:
        return False
    p = _walk(g, a, b, cache, _kept_plain)
    return p is not None and (not _OLDER[0] or abs(p.st['w'] - st['w']) <= _EXACT * st['w'])


def _corner_like(g, st, cache, kept=()):
    '''Face g a face of a bevel's round: every edge bent (the surface's have a flat one). An edge sharper than the
       bevel's own only with no surface next to it: a sharp miter's crease (76 deg in MW Bevel's 42) meets nothing but
       bevel, a chamfered cube edge's end face (90 in 45) meets the cube's other faces. kept: faces known to be the
       surface (the rails' faces).'''
    sharp = False
    for e in g.edges:
        b = _bend(e, cache)
        if b is None or abs(b) < _BENT:
            return False
        if abs(b) > _JUMP * st['max']:
            sharp = True
    if sharp:
        for e in g.edges:
            h = _other(e, g)
            if h is not None and (h in kept or _thin(h) > _KEPT_WIDE * st['w']):
                return False
    return True


def _kept(g, e, st, cache):
    '''Face g, reached across e, the surface the bevel is on (not one more of its rows, not a corner of it).'''
    if _kept_plain(g, e, st, cache):
        return True
    if len(g.verts) == 4:
        return not _same_bevel(g, e, st, cache)
    # a triangle / n-gon: the surface when it reaches far, or has a flat edge (a corner's own are round all over)
    return _width_from(g, e) > _KEPT_WIDE * st['w'] or not _corner_like(g, st, cache)


def _surface(g, x, st, cache, kept=()):
    '''Face g, met across x where a strip ends: the surface it ends on (an end face), not more bevel (a row of it, a
       corner's face).'''
    if _thin(g) > _KEPT_WIDE * st['w'] or g in kept:
        return True
    if len(g.verts) == 4:
        a, b = _sides(g, x)
        ba, bb = (_bend(a, cache), _bend(b, cache)) if a is not None else (None, None)
        if (ba is not None and bb is not None and abs(ba) >= _BENT and abs(bb) >= _BENT
                and _agrees(ba, bb if abs(bb) >= abs(ba) else ba) and _agrees(bb, ba if abs(ba) >= abs(bb) else bb)):
            return False   # bent along both sides: a row of a strip
    return not _corner_like(g, st, cache, kept)


def _cove_end(g, e, st, cache):
    '''Face g, reached across e where a walk's rows stop: maybe the end row of a bevel made with a concave profile —
       its far edge bent sharply the other way from the rows and running along them, the surface past it (its width
       is checked once the walk has all the rows: _cove_fits). (that far edge, the face past it, g's width) or None.'''
    if len(g.verts) != 4 and len(_corner_verts(g, _ROW_STRAIGHT)) != 4:
        return None
    eo = _opposite(g, e)
    b = _bend(eo, cache) if eo is not None else None
    if b is None or abs(b) < _SOFT or (b > 0) == (st['sign'] > 0):
        return None
    d = _dir(eo)
    if d is None or abs(d.dot(st['dir'])) < _PARALLEL:
        return None
    h = _other(eo, g)
    need = _SURFACE_REACH * st['w']
    if h is None or h is g or not _kept(h, eo, st, cache) or _reach(h, eo, cache, need) < need:
        return None
    return eo, h, _width_from(g, e)


def _cove_fits(coves, st, w_lo, w_hi, cache):
    '''Both ends of a walk read as a concave-profile bevel's end rows (_cove_end): two of them, on two surfaces, as wide
       as the rows were (w_lo to w_hi, _COVE_EXACT), their outer edges bent more than any of the rows' and alike, and
       with the rows' edges between turning the bevel round a real corner (two sides facing the same way are none: a
       channel's floor between two narrow walls).'''
    (c1, bd1, k1, wa), (c2, bd2, k2, wb) = coves
    if k1 is k2 or c1[-1] is c2[-1]:
        return False
    bounds = list(reversed(bd1)) + bd2
    ra, rb = _bend(bounds[0], cache), _bend(bounds[-1], cache)
    if (ra is None or rb is None or (ra > 0) != (rb > 0) or min(abs(ra), abs(rb)) <= st['max']
            or abs(ra - rb) > _COVE_ALIKE * max(abs(ra), abs(rb))):
        return False
    net = ra + rb + sum(_bend(x, cache) or 0.0 for x in bounds[1:-1])
    if not ((net > 0) == (ra > 0) and _COVE_TURN_MIN <= abs(net) <= _TURN_MAX):
        return False
    # the end rows as wide as the rows, within 10 % — and within what the corner skews them by: Blender's profile is
    # its square one skewed onto the corner, so where the sides don't meet square a cove's end rows (along a side) and
    # its middle ones (across the corner) differ by up to sqrt(1 + cos(turn)) (2026-12-04: a cove on a 60 deg edge, its
    # end rows 15 % narrower than its middle one, was read as its middle row alone, the end rows left as they were)
    k = math.sqrt(max(1.0 + math.cos(abs(net)), 1e-6))
    lo = w_lo * min(1.0, 1.0 / k) * (1.0 - _COVE_EXACT)
    hi = w_hi * max(1.0, 1.0 / k) * (1.0 + _COVE_EXACT)
    return lo <= wa <= hi and lo <= wb <= hi


def _walk(s, e1, e2, cache, kept):
    '''The cross-section through quad s across its opposite edges e1 / e2, or None (no bevel that way).'''
    b1, b2 = _bend(e1, cache), _bend(e2, cache)
    if b1 is None or b2 is None or abs(b1) < _BENT or abs(b2) < _BENT:
        return None
    sign = 1.0 if (b1 if abs(b1) >= abs(b2) else b2) > 0 else -1.0
    if not (_agrees(b1, sign) and _agrees(b2, sign)):
        return None
    d1, d2 = _dir(e1), _dir(e2)
    if d1 is None or d2 is None or abs(d1.dot(d2)) < _PARALLEL:
        return None
    w = _width_from(s, e1)
    if w <= 1e-9:
        return None
    st = {'w': w, 'max': max(abs(b1), abs(b2)), 'turn': abs(b1) + abs(b2), 'sign': sign, 'dir': d1}
    if st['turn'] > _TURN_MAX:
        return None
    need = _SURFACE_REACH * st['w']
    coves_ok = kept is _kept and not _LAYER[0]   # (a bevel's own walk: not a test of a face beside one)
    seen = {s}
    ends, coves = [], []   # each side: where the rows end on the surface / on a concave profile's end row, or None
    w_lo = w_hi = w
    for e0 in (e1, e2):
        chain, bounds = [], [e0]
        f, e = s, e0
        st['wp'] = w   # (the width of the row the walk is on: _row_kind)
        while True:
            g = _other(e, f)
            if g is None or g in seen:
                return None   # an open edge, or round to itself (a tube's side)
            kind = _row_kind(g, e, st, cache)
            if kind == 'turned':
                return None
            if kind == 'row':
                eo = _opposite(g, e)
                bo = abs(_bend(eo, cache)) if abs(_bend(eo, cache)) >= _BENT else 0.0
                st['max'] = max(st['max'], bo)
                st['turn'] += bo
                if st['turn'] > _TURN_MAX:
                    return None
                wg = _width_from(g, e)
                w_lo, w_hi = min(w_lo, wg), max(w_hi, wg)
                st['wp'] = wg
                seen.add(g)
                chain.append(g)
                bounds.append(eo)
                f, e = g, eo
                continue
            # the surface: by its size or a sharp edge past it, and reaching out more than half a row ("the surface"
            # narrower than that: s is no bevel's, a big face between bevels) — or a concave profile's end row
            plain = kept(g, e, st, cache) and _reach(g, e, cache, need) >= need
            cove = _cove_end(g, e, st, cache) if coves_ok else None
            if not plain and cove is None:
                return None   # neither a row nor the surface: a corner (or no bevel)
            ends.append((chain, bounds, g) if plain else None)
            coves.append((chain + [g], bounds + [cove[0]], cove[1], cove[2]) if cove is not None else None)
            break
    if coves[0] is not None and coves[1] is not None and _cove_fits(coves, st, w_lo, w_hi, cache):
        (c1, bd1, k1, _wa), (c2, bd2, k2, _wb) = coves
        st['cove'] = True   # (its rails bend against the rows: _next_column)
    elif ends[0] is not None and ends[1] is not None:
        (c1, bd1, k1), (c2, bd2, k2) = ends
    else:
        return None
    if _OLDER[0] and not (_thin(k1) > _KEPT_WIDE * st['w'] or _thin(k2) > _KEPT_WIDE * st['w']):
        return None   # second try: on real surface one side at least (not between two older bevels)
    # one row whose two long edges bend unlike (one over 1.5 x the other): no chamfer, the end of a round another face
    # cut off — Ryuu, 2026-12-07, a Ctrl+W round 3 wide on a 2 m cube, both faces eaten: its two clipped end strips (3.5
    # deg to the next row, 109 deg to the cube's side) were read as 1-segment bevels and ReBevel reshaped them alone. A
    # chamfer's edges bend alike (equal offsets: exactly); a Percent chamfer between unequal faces is refused too. A
    # bevel's own walk only (as coves_ok): not a test of a face beside one, nor a walk along a newer bevel.
    if coves_ok and not c1 and not c2 and max(abs(b1), abs(b2)) > _ONE_ROW_SKEW * min(abs(b1), abs(b2)):
        return None
    return _Profile(list(reversed(c1)) + [s] + c2, list(reversed(bd1)) + bd2, k1, k2, st)


def _best_profile(f, cache, via=None):
    '''Quad f's cross-section: the way with the most rows (a tie: across its longer edges, as MESHmachine does).
       via: the edge f was reached across, which must run across the bevel, not along it.'''
    if f.hide:
        return None
    if len(f.verts) == 4:
        es = [lp.edge for lp in f.loops]
        pairs = ((es[0], es[2]), (es[1], es[3]))
    else:
        # four corners and a point on a side (a crossing end's, Topo Pac-Man's stop): its whole sides across from each
        # other, as the walk reads such a row (_opposite) — 2026-11-29, his part's round 0.6 wide: the face picked,
        # nearest 45 deg, was the row the bigger round's outline crosses at the end, and ReBevel said "no bevel"
        pairs, used = [], set()
        for e in f.edges:
            o = _opposite(f, e) if e not in used else None
            if o is not None:
                used.update((e, o))
                pairs.append((e, o))
        if not pairs:
            return None
    best = None
    for e1, e2 in pairs:
        if via is not None and via in (e1, e2):
            continue
        p = _walk(f, e1, e2, cache, _kept)
        if p is None:
            continue
        key = (len(p.rows), e1.calc_length() + e2.calc_length())
        if best is None or key > best[0]:
            best = (key, p)
    return best[1] if best else None


class _Column:
    '''One column of a strip: its rows, their long edges (bounds) and the two vertex chains across it, L and R.'''
    __slots__ = ('rows', 'bounds', 'L', 'R')

    def __init__(self, rows, bounds, L, R):
        self.rows, self.bounds, self.L, self.R = rows, bounds, L, R

    def flipped(self):
        return _Column(self.rows, self.bounds, self.R, self.L)


def _step_across(f, e_in, v):
    '''Through quad f from vertex v on its edge e_in: the vertex on the far edge it's joined to — past a point on the
       way that's no corner (a Ctrl+W row's extra point on its end side: _opposite).'''
    corners = None if len(f.verts) == 4 else set(_corner_verts(f, _ROW_STRAIGHT))
    prev, cur = None, v
    for _i in range(len(f.verts)):
        nxt = None
        for e in cur.link_edges:
            if e is e_in or f not in e.link_faces:
                continue
            o = e.other_vert(cur)
            if o is not prev:
                nxt = o
                break
        if nxt is None:
            return None
        if corners is None or nxt in corners:
            return nxt
        prev, cur = cur, nxt
    return None


def _column(rows, bounds):
    u, w = [bounds[0].verts[0]], [bounds[0].verts[1]]
    for k, f in enumerate(rows):
        nu, nw = _step_across(f, bounds[k], u[-1]), _step_across(f, bounds[k], w[-1])
        if nu is None or nw is None or nu is nw or nu not in bounds[k + 1].verts or nw not in bounds[k + 1].verts:
            return None
        u.append(nu)
        w.append(nw)
    return _Column(rows, bounds, u, w)


def _edge(a, b):
    for e in a.link_edges:
        if e.other_vert(a) is b:
            return e
    return None


def _next_column(col, st, cache, taken):
    '''The column past col's R side, or (None, the faces met there with the edge each was met across).'''
    n = len(col.rows)
    xs = [_edge(col.R[k], col.R[k + 1]) for k in range(n)]
    if any(x is None for x in xs):
        return None, []
    gs = [_other(x, f) for x, f in zip(xs, col.rows)]
    met = [(g, x) for g, x in zip(gs, xs) if g is not None]
    if len(met) != n or len(set(gs)) != n or any(len(g.verts) != 4 or g in taken for g in gs):
        return None, met
    bounds = []
    for k in range(n + 1):
        cands = []
        for j in (k - 1, k):
            if 0 <= j < n:
                a, b = _sides(gs[j], xs[j])
                for s in (a, b):
                    if s is not None and col.R[k] in s.verts:
                        cands.append(s)
        if not cands or any(c is not cands[0] for c in cands):
            return None, met
        bounds.append(cands[0])
    cove = st.get('cove', False)   # (a concave profile's rails bend against its rows: _cove_end)
    for k, bd in enumerate(bounds):
        b = _bend(bd, cache)
        if b is None or abs(b) < _BENT or not _agrees(b, -st['sign'] if cove and k in (0, n) else st['sign']):
            return None, met
    far_a, far_b = _other(bounds[0], gs[0]), _other(bounds[n], gs[n - 1])
    if far_a is None or far_b is None or far_a in gs or far_b in gs:
        return None, met
    if not (_kept(far_a, bounds[0], st, cache) and _kept(far_b, bounds[n], st, cache)):
        return None, met
    far = [bd.other_vert(col.R[k]) for k, bd in enumerate(bounds)]
    if len(set(far)) != n + 1:
        return None, met
    return _Column(gs, bounds, list(col.R), far), met, (far_a, far_b)


class _Net:
    '''A bevel and every bevel joined to it: strips (lists of columns), corner faces, all its faces; kept: the faces
       its strips' rails are on (the surface); unclear: ends that met something this can't read (it's left alone).'''

    def __init__(self):
        self.strips, self.corners, self.faces, self.kept = [], set(), set(), set()
        self.rows, self.unclear = 0, 0
        self.over = []   # (face, edge): where a newer bevel runs over one of its ends (bevelled after it)


def _walk_strip(prof, net, cache, frontier):
    '''The strip through profile prof's column, both ways, into net; where it ends on something else, that goes to
       frontier as (faces met, the column's end chain, its width).'''
    col = _column(prof.rows, prof.bounds)
    if col is None:
        return False
    cols = [col]
    net.faces.update(col.rows)
    net.kept.update((prof.face_a, prof.face_b))
    for side in (0, 1):
        cur = col if side == 0 else col.flipped()
        run = []
        while True:
            got = _next_column(cur, prof.st, cache, net.faces)
            nxt, met = got[0], got[1]
            if nxt is None:
                if met and not {g for g, _x in met} <= net.faces:
                    frontier.append((met, list(cur.R), prof.st))
                break
            net.faces.update(nxt.rows)
            net.kept.update(got[2])
            run.append(nxt)
            cur = nxt
        if side == 0:
            cols = cols + run
        else:
            cols = [c.flipped() for c in reversed(run)] + cols
    net.strips.append(cols)
    return True


def _sideways(g, x, faces, cache):
    '''Face g, met across x where a strip ends, the side of a newer bevel run over that end (bevelled after it, along
       the profile the end left on the next face: Ryuu's top ring over his rounded corners): x one of its rails, its
       rows ending on the surface with this bevel's faces taken for surface. Its rows' width, or None.'''
    if len(g.verts) != 4:
        return None
    eo = _opposite(g, x)
    if eo is None:
        return None
    saved = _SURF[0]
    _SURF[0], _LAYER[0] = faces, True
    try:
        p = _walk(g, x, eo, cache, _kept)
    finally:
        _SURF[0], _LAYER[0] = saved, False
    if p is None or not (p.bounds[0] is x or p.bounds[-1] is x):
        return None
    # its other side on real surface (his top face), not on more bevel: a rounded cube's corner is no bevel on top
    far = p.face_b if p.bounds[0] is x else p.face_a
    return p.st['w'] if _thin(far) > _KEPT_WIDE * p.st['w'] else None


def _reaches_out(lay, faces):
    '''A newer bevel runs on past the bevel under it (a column with neither rail on it: his top ring along the straight
       top edges), where a bevel's own arc miter is boxed in by it.'''
    for strip in lay.strips:
        for col in strip:
            fa, fb = _other(col.bounds[0], col.rows[0]), _other(col.bounds[-1], col.rows[-1])
            if fa not in faces and fb not in faces:
                return True
    return False


def _find_layer(g, x, faces, cache):
    '''The newer bevel face g is on, met across x by a bevel (its faces `faces`) it runs over: walked with every older
       bevel at its rails for the surface. A _Net, or None.'''
    eo = _opposite(g, x)
    if eo is None:
        return None
    saved = _SURF[0]
    _SURF[0], _LAYER[0] = faces, True
    try:
        prof = _walk(g, x, eo, cache, _kept)
        net = _net_from(prof, cache) if prof is not None else None
    finally:
        _SURF[0], _LAYER[0] = saved, False
    return net if net is not None and g in net.faces else None


def _joined(g, via, net, cache, frontier):
    '''Face g, met across via at a bevel's end or corner, a strip of the same bevel (as many rows): walked into net.'''
    if len(g.verts) != 4:
        return False
    prof = _best_profile(g, cache, via)
    return prof is not None and len(prof.rows) == net.rows and _walk_strip(prof, net, cache, frontier)


def _resolve(met, chain, st, net, cache, frontier):
    '''Where a strip ends: on the surface (an end face: nothing more), into another strip of the bevel, or at a
       corner (its faces gathered). Both the surface and more bevel there: unclear.'''
    todo, surface = [], 0
    if not _LAYER[0] and not _NO_SIDE[0]:
        # a newer bevel over this end (lifted and put back round it: unbevel): every face across it a side of one,
        # its rows another width, running on past this bevel, nothing of it picked
        side = [(g, x, _sideways(g, x, net.faces, cache)) for g, x in met if g not in net.faces]
        if side and all(w is not None and abs(w - st['w']) > _EXACT * st['w'] for _g, _x, w in side):
            lay = _find_layer(side[0][0], side[0][1], frozenset(net.faces), cache)
            if lay is not None and _reaches_out(lay, net.faces) and not (lay.faces & _SEEDS[0]):
                net.over += [(g, x) for g, x, _w in side]
                return
    for g, x in met:
        if g in net.faces:
            continue
        if _joined(g, x, net, cache, frontier):
            continue
        if _surface(g, x, st, cache, net.kept):
            surface += 1
        else:
            todo.append((g, x))
    if todo and surface:
        net.unclear += 1
    elif todo:
        _corner(todo, chain, st, net, cache, frontier)


def _corner(met, chain, st, net, cache, frontier):
    '''A strip's end on more bevel: the corner's own faces (small, every edge bent, near), and the other strips of the
       bevel meeting there, each walked; the surface round it stops it (a rounded miter's faces meet the surface along
       an edge). More bevel it can't place (a strip's row that isn't one of the bevel's strips, a round face far
       off): unclear.'''
    reach = _CORNER_REACH * max(sum((chain[k + 1].co - chain[k].co).length for k in range(len(chain) - 1)), st['w'])
    mid = sum((v.co for v in chain), chain[0].co * 0.0) / len(chain)
    todo = list(met)
    while todo:
        g, via = todo.pop()
        if g in net.faces or _joined(g, via, net, cache, frontier):
            continue
        if _surface(g, via, st, cache, net.kept):
            continue
        if g.hide or not _corner_like(g, st, cache, net.kept) or (g.calc_center_median() - mid).length > reach:
            net.unclear += 1
            continue
        net.corners.add(g)
        net.faces.add(g)
        for e in g.edges:
            h = _other(e, g)
            if h is not None and h not in net.faces:
                todo.append((h, e))


def _strip_near(seed, cache, rings=4):
    '''For a face of a corner: the strip of the bevel next to it with the most rows, the nearest ring of faces out
       that has one (a few rings at most).'''
    ring, seen = [seed], {seed}
    for _ in range(rings):
        nxt, best = [], None
        for f in ring:
            for e in f.edges:
                g = _other(e, f)
                if g is None or g in seen:
                    continue
                seen.add(g)
                if len(g.verts) == 4:
                    p = _best_profile(g, cache, e)
                    if p is not None and (best is None or len(p.rows) > len(best.rows)):
                        best = p
                nxt.append(g)
        if best is not None:
            return best
        ring = nxt
    return None


def _net_from(prof, cache):
    net = _Net()
    net.rows = len(prof.rows)
    frontier = []
    if not _walk_strip(prof, net, cache, frontier):
        return None
    while frontier:
        met, chain, st = frontier.pop()
        _resolve(met, chain, st, net, cache, frontier)
    return net


def _cove_from_end(seed, cache):
    '''Seed an end row of a bevel made with a concave profile (its two long edges bend opposite ways: no walk across
       it; or its inner edge bends so little that a walk reads it as a bevel of its own: _find): that bevel's
       cross-section, from the row next to it.'''
    for e in seed.edges:
        h = _other(e, seed)
        if h is None or (len(h.verts) != 4 and len(_corner_verts(h, _ROW_STRAIGHT)) != 4):
            continue
        p = _best_profile(h, cache)
        if p is not None and p.st.get('cove') and seed in (p.rows[0], p.rows[-1]):
            return p
    return None


def _profile_through(seed, cache):
    '''The most rows a row next to seed reads across its bevel with seed among them: a row whose own walk stops
       short, read from its neighbours' (2026-12-04: a high profile's outer rows lie near flat — Blender's 0.9 at 6
       segments on a square edge bends the edge between the first two rows 0.035 deg, under _BENT, and the second row
       picked alone read "no bevel" at one side of the bevel, the whole bevel at the other; where the faces don't meet
       square the rows past the middle are a little narrower and the middle edge bends past half again their most,
       and the row two past the middle read itself and the rows out to the rail only).'''
    best = None
    for e in seed.edges:
        h = _other(e, seed)
        if h is None or (len(h.verts) != 4 and len(_corner_verts(h, _ROW_STRAIGHT)) != 4):
            continue
        p = _best_profile(h, cache)
        if p is not None and seed in p.rows and (best is None or len(p.rows) > len(best.rows)):
            best = p
    return best


def _find(seed, cache, corners_ok=True):
    prof = _best_profile(seed, cache)   # (a quad, or a row with a point on an end side: _best_profile)
    if not seed.hide and (prof is None or not prof.st.get('cove')):
        # A concave-profile bevel's end row: no walk across it when its two long edges bend opposite ways — or, when
        # its inner edge bends under _SOFT (a flat-ended cove: Blender's profile 0.03 at 7 segments bends it 4.4 deg),
        # a walk that reads it as a bevel of a row or two of its own, between the side and the rows past it. Ryuu,
        # 2026-12-04, every row of his cove picked: "I select the whole thing and re-bevel. It jumps back to a reset
        # bevel" (the picked faces are read in index order, and Blender numbers a bevel's rows from one end: ReBevel
        # read that end row alone and started at profile 0.5, at another width). The cove the row next to it reads,
        # the seed its end row, when that has more rows.
        cove = _cove_from_end(seed, cache)
        if cove is None:
            # any bevel's row whose own walk stops short (a high profile's near-flat outer rows; or, where the faces
            # don't meet square, the next row 20 % wider and its far edge bent past half again the row's most: MW
            # Bevel's 0.7 at 4 segments on a 150 deg edge) — read from the row next to it when that reads more and
            # takes it in. (Before, one such row of a bevel read the whole bevel and its mirror row on the other side
            # itself alone, or "no bevel", by which row _strip_near met first)
            cove = _profile_through(seed, cache)
        if cove is not None and (prof is None or len(cove.rows) > len(prof.rows)):
            prof = cove
    net = _net_from(prof, cache) if prof is not None else None
    if net is not None and seed not in net.faces:
        net = None
    if corners_ok and (net is None or (len(net.strips) == 1 and not net.corners)):
        # a corner's face (or a tiny one in it that reads as a one-row bevel between the bevel's own rows): from the
        # strongest bevel next to it, when that takes it in and more
        near = _strip_near(seed, cache)
        alt = _net_from(near, cache) if near is not None else None
        if alt is not None and seed in alt.faces and (
                net is None or (not alt.unclear and len(alt.faces) > len(net.faces))):
            net = alt
    return net


def find_bevel(seed, cache=None):
    '''The bevel face seed is on, with every bevel joined to it: a _Net, or None.
       A second try where the first can't read it: a bevel running on an older one (a cut's rim over a cutter's
       rounded corners, its rows another width) — taken only as one plain strip (no corner, nothing unclear).'''
    cache = {} if cache is None else cache
    net = _find(seed, cache)
    if net is not None and not net.unclear:
        return net
    _OLDER[0] = True
    try:
        other = _find(seed, cache, corners_ok=False)
    finally:
        _OLDER[0] = False
    if other is not None and not other.unclear and not other.corners and len(other.strips) == 1:
        return other
    return net


def _solve(planes, lines, centre):
    '''Where the faces round a group meet: on every plane (n, d), in the directions they pin down (a corner: all
       three; a cylinder's rim between two facets 11 deg apart: all three too). Along what they leave free (a straight
       sharp edge between two faces) the lines (p, u) of the edges running in settle it (a loop cut ending on the
       bevel), else centre. Only there: with Loop Slide off (MW Bevel) an edge running in at a slant no longer points
       at the old corner, and pulled the rim of a hole off its cut.'''
    import numpy as np
    c = np.array(centre)
    x = c.copy()
    free = np.eye(3)
    if planes:
        m = np.zeros((3, 3))
        rhs = np.zeros(3)
        for n, d in planes:
            nv = np.array(n)
            m += np.outer(nv, nv)
            rhs += nv * d
        w, vecs = np.linalg.eigh(m)
        pinned = w > 1e-4 * w[-1]
        r = rhs - m @ c
        for i in range(3):
            if pinned[i]:
                x += vecs[:, i] * (vecs[:, i] @ r) / w[i]
        free = vecs[:, ~pinned]
    if free.shape[1] and lines:
        a = np.zeros((free.shape[1], free.shape[1]))
        g = np.zeros(free.shape[1])
        for p, u in lines:
            k = np.eye(3) - np.outer(np.array(u), np.array(u))
            kf = k @ free
            a += kf.T @ kf
            g += kf.T @ (k @ (np.array(p) - x))
        try:
            x = x + free @ np.linalg.lstsq(a, g, rcond=1e-9)[0]
        except np.linalg.LinAlgError:
            pass
    return centre.__class__((float(x[0]), float(x[1]), float(x[2])))


def _snap_coords(t, verts):
    '''t with each coordinate put exactly on the same one of a point of verts where it's within a float step or so of
       it (1e-6 of its size). The faces' normals and the averages the planes are read from are 32-bit, so a corner
       solved from them lands a step or two off the very coordinates it shares with the faces round it — 2026-11-29,
       his notched cube: the corner at the notch's wall a step short of it (6e-8); grown back, ReBevel's Ctrl+W stopped
       flat a hair before the wall instead of on it, and the cut left the wall whole under a second face.'''
    for i in range(3):
        best = None
        for v in verts:
            dv = abs(v.co[i] - t[i])
            if dv <= 1e-6 * max(1.0, abs(t[i])) and (best is None or dv < best[0]):
                best = (dv, v.co[i])
        if best is not None:
            t[i] = best[1]
    return t


def _end_path(f, a, b, avoid):
    '''Face f's outline from a to b the way that meets none of avoid: its points, a and b included.'''
    lv = [lp.vert for lp in f.loops]
    if a not in lv or b not in lv:
        return None
    n, ia = len(lv), lv.index(a)
    for step in (1, -1):
        path, i = [a], ia
        for _k in range(n):
            i = (i + step) % n
            path.append(lv[i])
            if lv[i] is b or lv[i] in avoid:
                break
        if path[-1] is b:
            return path
    return None


def _crossing_at(col, X, Y, faces, corner_vs):
    """A bevel END (chain X of column col, Y its other chain) that meets other surfaces crossing its profile: along the
       end a stretch of the profile is against the end's own wall O (facing out of the bevel), a stretch at one rail or
       at each against the wall I of a part that reaches out past the bevel (facing back into it), point c between them
       on both outlines - Ryuu's Cube, 2026-11-29: a round between two bigger rounds, ReBevel made a fan; its bigger
       round crossed twice, by the middle round at its top and by a step's floor at its side (Unbevel left a face folded
       over). Each such stretch: the rail at its end pe, its kept face Ke (pe's edge to b1 shared with I), q: c's
       neighbour on the O stretch, walk: I's outline from c away from the profile, to b1. [] for a plain end, None for
       any other (a stretch against I between two against O: not read)."""
    seq = []
    for k, f in enumerate(col.rows):
        path = _end_path(f, X[k], X[k + 1], (Y[k], Y[k + 1]))
        if path is None:
            return None
        ctr = f.calc_center_median()
        for u, v in zip(path, path[1:]):
            e = _edge(u, v)
            cap = _other(e, f) if e is not None else None
            if cap is None or cap in faces:
                return None   # (a cross-section between two columns, a corner's, an open end)
            d = (u.co + v.co) * 0.5 - ctr
            if d.length < 1e-12:
                return None
            s = cap.normal.dot(d.normalized())
            if abs(s) < 0.5:
                return None
            seq.append((u, v, cap, s > 0.0))
    switch = [i for i in range(len(seq) - 1) if seq[i][3] != seq[i + 1][3]]
    if not switch:
        return []
    kinds = [seq[0][3]] + [seq[i + 1][3] for i in switch]
    if kinds not in ([False, True], [True, False], [False, True, False]):
        return None   # (outward first or last only: an inward stretch in the middle isn't read)
    stretches = []
    if not seq[0][3]:   # against I at X[0]
        i = switch[0]
        stretches.append((X[0], seq[:i + 1], seq[i][1], seq[i + 1][1], seq[i + 1][2], seq[i][0], seq[0][1]))
    if not seq[-1][3]:   # against I at X[-1]
        i = switch[-1]
        stretches.append((X[-1], seq[i + 1:], seq[i][1], seq[i][0], seq[i][2], seq[i + 1][1], seq[-1][0]))
    chain = set(X)
    out = []
    for pe, run, c, q, O, beside_c, beside_pe in stretches:
        if c in corner_vs or c is X[0] or c is X[-1]:
            return None
        walls = {cap for _u, _v, cap, _o in run}
        if len(walls) != 1:
            return None
        I = next(iter(walls))
        if I is O:
            return None
        lv = [lp.vert for lp in I.loops]
        n = len(lv)
        if pe not in lv or c not in lv:
            return None
        ip, ic = lv.index(pe), lv.index(c)
        if lv[(ip - 1) % n] is beside_pe:
            b1 = lv[(ip + 1) % n]
        elif lv[(ip + 1) % n] is beside_pe:
            b1 = lv[(ip - 1) % n]
        else:
            return None
        eb = _edge(pe, b1)
        Ke = _other(eb, I) if eb is not None else None
        if Ke is None or Ke in faces or Ke is O:
            return None
        step = 1 if lv[(ic - 1) % n] is beside_c else -1 if lv[(ic + 1) % n] is beside_c else 0
        if not step:
            return None
        walk, j = [], ic
        for _k in range(n):
            j = (j + step) % n
            v = lv[j]
            if v in chain or any(g in faces for g in v.link_faces):
                return None
            walk.append(v)
            if v is b1:
                break
        if not walk or walk[-1] is not b1:
            return None
        lo = [lp.vert for lp in O.loops]
        if c not in lo or q not in lo or pe in lo or any(v in lo for v in walk):
            return None
        a, b = lo.index(c), lo.index(q)
        if (a + 1) % len(lo) != b and (b + 1) % len(lo) != a:
            return None
        out.append({'c': c, 'in_chain': c in chain, 'chain0': X[0], 'pe': pe, 'q': q, 'I': I, 'O': O, 'Ke': Ke,
                    'b1': b1, 'walk': walk})
    if len(out) == 2 and (out[0]['I'] is out[1]['I'] or set(out[0]['walk']) & set(out[1]['walk'])):
        return None
    return out


def _exit_point(x, C):
    '''Where the crossing surface's outline (x['walk'] from c) leaves the corner the bevel took off: crosses the line
       from rail end pe to C, the sharp corner it goes back to. {'E': a point of the walk on that line, or None and
       'edge' (a, b) / 't' where it crosses; 'inside': the walk's points before it (in the corner)} or None.'''
    pe, I = x['pe'], x['I']
    s0 = pe.co.copy()
    ax = C - s0
    L = ax.length
    if L < 1e-9:
        return None
    ax = ax / L
    ay = I.normal.cross(ax)
    if ay.length < 0.5:
        return None
    ay.normalize()
    tol = 1e-6 * max(1.0, s0.length, C.length)

    def p2(co):
        d = co - s0
        return d.dot(ax), d.dot(ay)

    prev = x['c']
    px, py = p2(prev.co)
    if abs(py) <= tol:
        return None
    inside = []
    for v in x['walk']:
        vx, vy = p2(v.co)
        if abs(vy) <= tol and -tol <= vx <= L + tol:
            return {'E': v, 'inside': inside}
        if (py > tol and vy < -tol) or (py < -tol and vy > tol):
            t = py / (py - vy)
            if -tol <= px + t * (vx - px) <= L + tol:
                return {'E': None, 'edge': (prev, v), 't': t, 'inside': inside}
        inside.append(v)
        prev, px, py = v, vx, vy
    return None


def _cut_crossings(bm, group):
    """The end wall where each crossing (x, its exit ex) of group - all on one O - meets the bevel's end, as it was round
       the sharp corner: each I split along the line from its rail end pe to the corner where its surface's outline
       crosses it (E), its part in the corner gone (the corner is solid again); O takes the corner's rest (each outline
       from c to E, then up to the corner) - one new O for them all. Before the collapse: the corner is wherever pe's
       cross-section goes. (faces to delete, {vertex: the one to weld it into}) or None (nothing changed)."""
    O = group[0][0]['O']
    lo = [lp.vert for lp in O.loops]
    dels, weld, inserts = [], {}, []
    for x, ex in group:
        c, pe, I, b1 = x['c'], x['pe'], x['I'], x['b1']
        if ex['E'] is None:
            a, b = ex['edge']
            e = _edge(a, b)
            if e is None:
                return None
            at = a.co.lerp(b.co, ex['t'])
            E = bmesh.utils.edge_split(e, a, ex['t'])[1]
            E.co = at
        else:
            E = ex['E']
        w = None
        if E is b1:
            dels.append(I)   # all of I lies in the corner
        else:
            w = bmesh.utils.edge_split(_edge(b1, pe), b1, 0.5)[1]
            w.co = E.co.copy()   # (on Ke's edge from b1 to the corner: there once pe goes to it)
            nf = bmesh.utils.face_split(I, w, E)[0]
            if nf is None:
                return None
            dels.append(I if pe in I.verts else nf)
            weld[w] = E
        inserts.append((c, x['q'], ex['inside'] + [E] + ([w] if w is not None else []) + [pe]))
    new, n = [], len(lo)
    for k in range(n):
        a, b = lo[k], lo[(k + 1) % n]
        new.append(a)
        for c, q, ins in inserts:
            if a is c and b is q:
                new += ins
            elif a is q and b is c:
                new += ins[::-1]
    if len(set(new)) != len(new):
        return None
    nf = bm.faces.new(new, O)   # (O's settings; BMFace.copy_from frees the new face's handle in 5.3)
    for lp in nf.loops:
        lp.copy_from_face_interp(O)
    dels.append(O)
    return dels, weld


def _vert_at(bm, co, tol):
    '''bm's vertex at co (within tol), None.'''
    best = None
    for v in bm.verts:
        d = (v.co - co).length
        if d <= tol and (best is None or d < best[0]):
            best = (d, v)
    return best[1] if best is not None else None


def _tangle(bm, es):
    '''Blender's bevel of sharp edges es where an end meets another surface crossing the kept face's end edge at E (the
       end wall facing out of the bevel above E, the other surface's facing back into it below — _cut_crossing's cut, or
       a narrower round's end that stopped short of E): the two walls one face again, round through E (an 8 that touches
       itself there), the kept face's end edge straight past E — else the bevel stops its profile at E (2026-11-29, his
       Cube: the round came back pinched at both ends). _untangle splits it where the new profile crosses the other
       surface. [{'E': E's position, 'n': the wall's normal}] for each joined.'''
    sharp = {e for e in es if e is not None and e.is_valid}
    out = []
    for C in {v for e in sharp for v in e.verts}:
        for ece in list(C.link_edges):
            if not ece.is_valid or ece in sharp or len(ece.link_faces) != 2:
                continue
            got = _tangle_at(bm, C, ece, sharp)
            if got is not None:
                out.append(got)
    return out


def _crossing_ends(bm, es):
    '''Has bm an end of sharp edges es that _tangle would join (another surface crossing the kept face's end edge)?'''
    sharp = {e for e in es if e is not None and e.is_valid}
    for C in {v for e in sharp for v in e.verts}:
        for ece in C.link_edges:
            if ece not in sharp and len(ece.link_faces) == 2 and _tangle_at(bm, C, ece, sharp, join=False):
                return True
    return False


def _buried_ends(bm, es):
    """Has bm an end of sharp edges es buried in a wall: a face the bevel runs along turns back on itself there (a
       reflex corner at the end) - a round's end against a wall it doesn't stand out of (2026-11-29, his Cube once the
       bigger round past the middle one was flattened: the top face runs on along the wall). Blender's own bevel can't
       round it (it squeezes the profile to a point); Topo Pac-Man's (Ctrl+W) does."""
    sharp = {e for e in es if e is not None and e.is_valid}
    for e in sharp:
        for C in e.verts:
            if sum(1 for x in C.link_edges if x in sharp) != 1:
                continue   # (a point along the edges, not an end)
            for f in e.link_faces:
                for lp in f.loops:
                    if lp.vert is not C:
                        continue
                    a = C.co - lp.link_loop_prev.vert.co
                    b = lp.link_loop_next.vert.co - C.co
                    if a.length > 1e-12 and b.length > 1e-12 and a.cross(b).dot(f.normal) < -1e-9 * a.length * b.length:
                        return True
    return False


def _drop_loose_new(bm, before):
    """Faces Topo Pac-Man's bevel left loose (no edge shared with another face), every point of them new (no position in
    before): out, with what they leave loose - 2026-11-29, a 4 mm sliver at a crossing end past the crossing point."""
    gone = [f for f in bm.faces
            if all(len(e.link_faces) == 1 for e in f.edges)
            and not any(tuple(round(c, 6) for c in v.co) in before for v in f.verts)]
    if gone:
        vs = {v for f in gone for v in f.verts}
        bmesh.ops.delete(bm, geom=gone, context='FACES')
        loose = [v for v in vs if v.is_valid and not v.link_edges]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context='VERTS')
    return len(gone)


def _tangle_at(bm, C, ece, sharp, join=True):
    '''_tangle at sharp-edge end C, across its edge ece: None, or what was joined (join False: what would be, nothing
       changed).'''
    E = ece.other_vert(C)
    fa, fb = ece.link_faces
    ka, kb = any(x in sharp for x in fa.edges), any(x in sharp for x in fb.edges)
    if ka == kb:
        return None
    Ke, O = (fa, fb) if ka else (fb, fa)
    n = O.normal.copy()
    if n.length < 0.5:
        return None
    lk = [lp.vert for lp in Ke.loops]
    k, mk = lk.index(E), len(lk)
    if lk[(k - 1) % mk] is C:
        b1 = lk[(k + 1) % mk]
    elif lk[(k + 1) % mk] is C:
        b1 = lk[(k - 1) % mk]
    else:
        return None
    eeb = _edge(E, b1)
    I = _other(eeb, Ke) if eeb is not None else None
    if I is None or I is O or I.normal.dot(n) > -0.99:
        return None   # (no wall facing back into the bevel there: an ordinary end)
    d = n.dot(E.co)
    if any(abs(n.dot(v.co) - d) > 1e-4 * max(1.0, abs(d)) for v in I.verts):
        return None
    lo, li = [lp.vert for lp in O.loops], [lp.vert for lp in I.loops]
    io, ii, mo, mi = lo.index(E), li.index(E), len(lo), len(li)
    if li[(ii - 1) % mi] is b1:
        path = [li[(ii + s) % mi] for s in range(1, mi)]   # I from E round to b1 (its last)
    elif li[(ii + 1) % mi] is b1:
        path = [li[(ii - s) % mi] for s in range(1, mi)]
    else:
        return None
    if lo[(io + 1) % mo] is C:
        new = lo[:io + 1] + path + lo[io + 1:]
    elif lo[(io - 1) % mo] is C:
        new = lo[:io] + path[::-1] + lo[io:]
    else:
        return None
    kn = [v for v in lk if v is not E]
    if len(set(new)) != len(new) or len(kn) < 3:
        return None
    if not join:
        return {'E': E.co.copy(), 'n': n}
    f1, f2 = bm.faces.new(new, O), bm.faces.new(kn, Ke)
    for f, src in ((f1, O), (f2, Ke)):
        for lp in f.loops:
            lp.copy_from_face_interp(src)
    bmesh.ops.delete(bm, geom=[O, I, Ke], context='FACES_ONLY')
    loose = [e for e in (ece, eeb) if e.is_valid and not e.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='EDGES')
    return {'E': E.co.copy(), 'n': n}


def _self_hit(f, n, snap, tol, made, old):
    '''Where face f's outline (in the plane of normal n) runs over itself: (point v, point w at the same spot, w welded
       into v) — w a new one on an edge, made by the caller from ('edge', a, b, t) — or None. Two points at one spot, a
       point on another edge, two edges crossing. Within snap only a point the bevel made (made) meeting what was there
       before (old): the outline goes onto the round's point, as Blender's bevel had it there; else within tol — a round's
       point moved onto the old outline kinked its row's end, and the next ReBevel took that row for the surface.'''
    lv = [lp.vert for lp in f.loops]
    m = len(lv)
    if m < 4:
        return None
    ax = n.orthogonal().normalized()
    ay = n.cross(ax).normalized()
    P = [(v.co.dot(ax), v.co.dot(ay)) for v in lv]

    def dist(p, q):
        return math.hypot(p[0] - q[0], p[1] - q[1])

    for i in range(m):
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            a, b = lv[i], lv[j]
            if b in made and a in old:
                a, b = b, a   # (the round's point stays)
            if dist(P[i], P[j]) <= (snap if a in made and b in old else tol):
                return a, b
    for i in range(m):
        for a in range(m):
            b = (a + 1) % m
            if i in (a, b):
                continue
            pa, pb, p = P[a], P[b], P[i]
            near = snap if lv[i] in made and lv[a] in old and lv[b] in old else tol
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            l2 = dx * dx + dy * dy
            if l2 < 1e-24 or dist(p, pa) <= near or dist(p, pb) <= near:
                continue
            t = ((p[0] - pa[0]) * dx + (p[1] - pa[1]) * dy) / l2
            if 0.0 < t < 1.0 and dist(p, (pa[0] + t * dx, pa[1] + t * dy)) <= near:
                return lv[i], ('edge', lv[a], lv[b], t)
    for i in range(m):
        p1, p2 = P[i], P[(i + 1) % m]
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            p3, p4 = P[j], P[(j + 1) % m]
            rx, ry, sx, sy = p2[0] - p1[0], p2[1] - p1[1], p4[0] - p3[0], p4[1] - p3[1]
            den = rx * sy - ry * sx
            if abs(den) < 1e-18:
                continue
            qx, qy = p3[0] - p1[0], p3[1] - p1[1]
            t, u = (qx * sy - qy * sx) / den, (qx * ry - qy * rx) / den
            if 1e-9 < t < 1.0 - 1e-9 and 1e-9 < u < 1.0 - 1e-9:
                return ('edge', lv[i], lv[(i + 1) % m], t), ('edge', lv[j], lv[(j + 1) % m], u)
    return None


def _untangle(bm, cross, width, old):
    '''After _tangle and the bevel: each joined end wall split wherever its outline runs over itself — the new profile
       across the other surface's outline (a point on both, as the bevel had there before ReBevel), or E on the kept
       face's end edge when the profile stops short of it — its two parts facing the ways they face (an 8's two loops go
       round opposite ways). E left on the other surface's outline alone (in the corner the profile cut): out of it.'''
    size = max(1.0, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))
    made = {v for v in bm.verts if v not in old}   # (the bevel's own points: not the ones split in below)
    tol = 1e-6 * size
    snap = max(tol, 1e-3 * width)   # (a point the bevel made this near the other surface's outline goes onto it)
    weld = {}

    def make(spec):
        if not isinstance(spec, tuple):
            return spec
        _k, a, b, t = spec
        e = _edge(a, b)
        if e is None:
            return None
        at = a.co.lerp(b.co, t)
        v = bmesh.utils.edge_split(e, a, t)[1]
        v.co = at
        return v

    for xc in cross:
        E = _vert_at(bm, xc['E'], tol)
        if E is None:
            continue
        n = xc['n']
        d = n.dot(E.co)
        todo = [f for f in E.link_faces if all(abs(n.dot(v.co) - d) <= 1e-4 for v in f.verts)]
        for _guard in range(64):
            if not todo:
                break
            g = todo.pop()
            if not g.is_valid:
                continue
            hit = _self_hit(g, n, snap, tol, made, old)
            if hit is None:
                continue
            v = make(hit[0])
            w = make(hit[1])
            if v is None or w is None:
                continue
            if isinstance(hit[1], tuple):
                w.co = v.co.copy()   # (one spot: welded below)
            try:
                nf = bmesh.utils.face_split(g, v, w)[0]
            except (ValueError, TypeError):
                continue
            weld[w] = v
            todo += [g, nf]
    for k in list(weld):
        t = weld[k]
        while t in weld:
            t = weld[t]
        weld[k] = t
    if weld:
        bmesh.ops.weld_verts(bm, targetmap=weld)
    lone = [v for v in (_vert_at(bm, xc['E'], tol) for xc in cross) if v is not None and len(v.link_edges) == 2]
    if lone:
        bmesh.ops.dissolve_verts(bm, verts=lone)
    bm.normal_update()


def _collapse(bm, nets):
    '''Every cross-section and corner of nets onto where the faces round it meet, welded: the bevels gone, sharp edges
       left. {'edges': [(sharp edge, net index, strip index)], 'map': {vertex: the one it was welded into},
       'width': {net index: its width}, 'sample': {net index: (a cross-section's positions, its corner)}}.'''
    faces = set().union(*(n.faces for n in nets))
    corner_vs = {v for n in nets for g in n.corners for v in g.verts}
    crossings = []   # an end that meets another surface crossing its profile (_crossing_at)
    for net in nets:
        for strip in net.strips:
            for col in strip:
                for X, Y in ((col.L, col.R), (col.R, col.L)):
                    for got in _crossing_at(col, X, Y, faces, corner_vs) or ():
                        if all(got['c'] is not o['c'] for o in crossings):
                            crossings.append(got)
    held = {x['c'] for x in crossings if x['in_chain']}   # (stays on the crossing surface's outline: not welded)
    parent = {}

    def find(v):
        root = v
        while parent.get(root, root) is not root:
            root = parent[root]
        while parent.get(v, v) is not root:
            parent[v], v = root, parent[v]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra is not rb:
            parent[ra] = rb

    segs = []   # (a vertex of one cross-section, of the next, the column, net, strip): a sharp edge between them
    for ni, net in enumerate(nets):
        for si, strip in enumerate(net.strips):
            for col in strip:
                for chain in (col.L, col.R):
                    for v in chain[1:]:
                        if v not in held:
                            union(chain[0], v)
                segs.append((col.L[0], col.R[0], col, ni, si))
        for g in net.corners:
            vs = list(g.verts)
            for v in vs[1:]:
                union(vs[0], v)
    groups = {}
    for f in faces:
        for v in f.verts:
            groups.setdefault(find(v), set()).add(v)
    # a cross-section's points inside its profile (not a rail's, not a corner's): a face that meets it at one of them
    # alone is another surface crossing the profile there, not one that met at the sharp corner (2026-11-29, his Cube:
    # the bigger round's facet pulled a round's corner 0.15 off it)
    ends, inner = set(), set()
    for net in nets:
        for strip in net.strips:
            for col in strip:
                for chain in (col.L, col.R):
                    ends.update((chain[0], chain[-1]))
                    inner.update(chain[1:-1])
    inner -= ends | corner_vs
    # Each group's point: where the faces round it meet
    target = {}
    for root, vs in groups.items():
        lines, seen_f = [], {}
        for v in vs:
            for g in v.link_faces:
                if g in faces:
                    continue
                seen_f.setdefault(g, []).append(v)
            for e in v.link_edges:
                if any(g in faces for g in e.link_faces):
                    continue
                o = e.other_vert(v)
                if o in vs:
                    continue
                u = v.co - o.co
                if u.length > 1e-12:
                    lines.append((v.co.copy(), u.normalized()))
        planes = []
        for g, on in seen_f.items():
            n = g.normal
            if n.length < 0.5 or (len(on) == 1 and on[0] in inner):
                continue
            p = sum((v.co for v in on), on[0].co * 0.0) / len(on)
            d = n.dot(p)
            if any(abs(n.dot(m)) > 0.99996 and abs(d - dd) < 1e-6 for m, dd in planes):
                continue   # the same plane again (a face cut in two)
            planes.append((n.copy(), d))
        centre = sum((v.co for v in vs), next(iter(vs)).co * 0.0) / len(vs)
        near = set(vs)
        for g in seen_f:
            near.update(g.verts)
        target[root] = _snap_coords(_solve(planes, lines, centre), near)
    # An end another surface crosses (_crossing_at): its outline cut where it leaves the corner (_exit_point), the
    # point c where it met the profile left on it; one whose outline doesn't leave it that way: as any other end
    by_wall = {}   # O: [(crossing, its exit)] - an end crossed at both rails has both on one O, cut together
    for x in crossings:
        by_wall.setdefault(x['O'], []).append((x, _exit_point(x, target[find(x['pe'])])))
    cuts = []
    for group in by_wall.values():
        if all(ex is not None for _x, ex in group):
            cuts.append(group)
            for x, _ex in group:
                target[find(x['c'])] = x['c'].co.copy()
            continue
        for x, _ex in group:
            if x['in_chain']:
                root = find(x['chain0'])
                groups[root] |= groups.pop(x['c'], set())
                target.pop(x['c'], None)
                parent[x['c']] = root
    cut_cs = {x['c'] for group in cuts for x, _ex in group}
    # An extra point on a row's END side, in no cross-section — a Ctrl+W row that stops flat against a step has one
    # where the step's faces meet (2026-11-29, his notched cube: ReBevel took that row for the surface, Unbevel left a
    # sliver and cut the notch's wall slanted): along its own straight edge to the surface the bevel ran on (its rails'
    # faces) — the corner that edge had there before the bevel — and welded into the point there
    in_chain = set()
    for net in nets:
        for strip in net.strips:
            for col in strip:
                in_chain.update(col.L)
                in_chain.update(col.R)
        for g in net.corners:
            in_chain.update(g.verts)
    kept_planes = [(g.normal.copy(), g.normal.dot(g.verts[0].co)) for net in nets for g in net.kept
                   if g is not None and g.is_valid and g.normal.length > 0.5]
    weld_to = {}
    for root, vs in groups.items():
        if len(vs) != 1 or root in in_chain or root in cut_cs:
            continue
        best = None
        for e in root.link_edges:
            if any(g in faces for g in e.link_faces):
                continue
            u = e.other_vert(root).co - root.co
            if u.length < 1e-12:
                continue
            u.normalize()
            for n, d in kept_planes:
                den = n.dot(u)
                if abs(den) < 1e-6:
                    continue
                t = (d - n.dot(root.co)) / den
                if best is None or abs(t) < abs(best[0]):
                    best = (t, root.co + u * t)
        if best is None:
            continue
        target[root] = _snap_coords(best[1], {x for e in root.link_edges for x in e.verts})
        tol = 1e-6 * max(1.0, best[1].length)
        for e in root.link_edges:
            o = e.other_vert(root)
            if o not in in_chain and (o.co - best[1]).length <= tol:
                weld_to[root] = o
                break
    # Width (ReBevel's start): each rail vertex's distance to its sharp edge; a cross-section for the profile
    widths, sample = {}, {}
    for a, b, col, ni, si in segs:
        ta, tb = target[find(a)], target[find(b)]
        d = tb - ta
        if d.length < 1e-9:
            continue
        d.normalize()
        for v in (col.L[0], col.L[-1], col.R[0], col.R[-1]):
            p = v.co - ta
            widths.setdefault(ni, []).append((p - d * p.dot(d)).length)
        if ni not in sample and len(col.rows) >= 2:
            us = [v.co.copy() for v in col.L]
            c = sum(us, us[0] * 0.0) / len(us)
            sample[ni] = (us, ta + d * (c - ta).dot(d))   # its corner: on the sharp edge, level with it
    pairs = [(find(a), find(b), ni, si) for a, b, _c, ni, si in segs]
    # The end walls where another surface crosses: cut round the sharp corner (still at the bevel's positions here)
    gone, cut_weld, done = [], {}, []
    for group in cuts:
        got = _cut_crossings(bm, group)
        if got is not None:
            gone += got[0]
            cut_weld.update(got[1])
            done += [x['c'] for x, _ex in group]
    # Collapse: each group onto its point, welded into one vertex
    tmap = {}
    for root, vs in groups.items():
        t = target[root]
        for v in vs:
            v.co = t
            if v is not root:
                tmap[v] = root
    tmap.update(weld_to)
    tmap.update(cut_weld)
    bmesh.ops.delete(bm, geom=list(faces | set(gone)), context='FACES_ONLY')
    bmesh.ops.weld_verts(bm, targetmap=tmap)
    edges, seen = [], set()
    for ra, rb, ni, si in pairs:
        if ra is rb or not ra.is_valid or not rb.is_valid:
            continue
        e = _edge(ra, rb)
        if e is not None and e not in seen:
            seen.add(e)
            edges.append((e, ni, si))
    # anything the weld left loose (an edge or vertex no face uses)
    loose_e = [e for e in {e for r in groups for e in (r.link_edges if r.is_valid else ())} if not e.link_faces]
    if loose_e:
        bmesh.ops.delete(bm, geom=loose_e, context='EDGES')
    loose_v = [r for r in groups if r.is_valid and not r.link_edges]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context='VERTS')
    # a crossing's point c left on the other surface's outline with nothing else there (the bevel made it): out of it
    lone = [c for c in done if c.is_valid and len(c.link_edges) == 2]
    if lone:
        bmesh.ops.dissolve_verts(bm, verts=lone)
    bm.normal_update()
    width = {}
    for ni, ws in widths.items():
        ws.sort()
        width[ni] = ws[len(ws) // 2]
    return {'edges': [(e, ni, si) for e, ni, si in edges if e.is_valid], 'map': tmap, 'width': width,
            'sample': sample}


# ---------------------------------------------------------------- how a bevel was made, to make it again

# Blender's bevel settings tried when one is put back, most likely first: MW Bevel's (arc outer miters, no Loop Slide),
# Ctrl+B's own defaults, then the rest
_COMBOS = [dict(miter_outer=mo, miter_inner=mi, loop_slide=ls, clamp_overlap=cl)
           for mo, mi, ls, cl in (('ARC', 'SHARP', False, False), ('SHARP', 'SHARP', True, False),
                                  ('SHARP', 'SHARP', False, False), ('ARC', 'SHARP', True, False),
                                  ('SHARP', 'SHARP', True, True), ('SHARP', 'SHARP', False, True),
                                  ('ARC', 'SHARP', False, True), ('ARC', 'SHARP', True, True),
                                  ('PATCH', 'SHARP', True, False), ('PATCH', 'SHARP', False, False),
                                  ('SHARP', 'ARC', True, False), ('ARC', 'ARC', False, False))]


def _snapshot(net):
    '''A bevel's faces as they are: a KD tree of their vertices, and how many.'''
    from mathutils.kdtree import KDTree
    vs = {v for f in net.faces for v in f.verts}
    kd = KDTree(len(vs))
    for i, v in enumerate(vs):
        kd.insert(v.co, i)
    kd.balance()
    return kd, len(net.faces)


def _coords(v, a1, a2):
    '''v as s * a1 + t * a2.'''
    m11, m12, m22 = a1.dot(a1), a1.dot(a2), a2.dot(a2)
    det = m11 * m22 - m12 * m12
    if abs(det) < 1e-18:
        return 0.0, 0.0
    b1, b2 = a1.dot(v), a2.dot(v)
    return (b1 * m22 - b2 * m12) / det, (m11 * b2 - m12 * b1) / det


def _profile_points(rows, angle, profile):
    '''The cross-section Blender's bevel makes on an edge whose faces meet at `angle`, as (s, t) of its two offsets.'''
    from mathutils import Vector
    bm = bmesh.new()
    try:
        d1, d2 = Vector((1.0, 0.0, 0.0)), Vector((math.cos(angle), math.sin(angle), 0.0))
        lo, hi = Vector((0.0, 0.0, -1.0)), Vector((0.0, 0.0, 1.0))
        v0, v1 = bm.verts.new(lo), bm.verts.new(hi)
        a0, a1 = bm.verts.new(d1 * 4.0 + lo), bm.verts.new(d1 * 4.0 + hi)
        b0, b1 = bm.verts.new(d2 * 4.0 + lo), bm.verts.new(d2 * 4.0 + hi)
        bm.faces.new((v0, v1, a1, a0))
        bm.faces.new((v1, v0, b0, b1))
        e = bm.edges.get((v0, v1))
        r = bmesh.ops.bevel(bm, geom=[e, v0, v1], offset=1.0, offset_type='OFFSET', segments=rows, profile=profile,
                            affect='EDGES', clamp_overlap=False, loop_slide=False)
        pts = {v for f in r['faces'] for v in f.verts if abs(v.co.z + 1.0) < 1e-5}
        out = sorted((math.atan2(v.co.y, v.co.x), _coords(v.co.to_2d().to_3d(), d1, d2)) for v in pts)
        return [st for _a, st in out]
    except Exception:
        return None
    finally:
        bm.free()


def _fit_profile(rows, sample):
    '''The profile a cross-section was made with: Blender's bevel run on a small copy of its corner until its points
       land where the cross-section's are.'''
    if rows < 2 or sample is None:
        return 0.5
    us, corner = sample
    a1, a2 = us[0] - corner, us[-1] - corner
    if a1.length < 1e-9 or a2.length < 1e-9:
        return 0.5
    angle = a1.angle(a2)
    want = [_coords(u - corner, a1, a2) for u in us]

    def err(p):
        got = _profile_points(rows, angle, p)
        if got is None or len(got) != len(want):
            return 1e9
        return sum((a - c) ** 2 + (b - d) ** 2 for (a, b), (c, d) in zip(want, got))

    lo, hi = 0.0, 1.0
    g = (math.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = err(x1), err(x2)
    for _ in range(28):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = err(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = err(x2)
    return round((lo + hi) / 2.0, 4)


def _trial(bm, edges, snap, params):
    '''How far Blender's bevel of `edges` with params lands from the bevel that was there (snap): its farthest vertex
       from one of the old ones, or None when it makes another number of faces.'''
    kd, count = snap
    t = bm.copy()
    try:
        t.edges.ensure_lookup_table()
        es = [t.edges[e.index] for e in edges]
        recs = _tangle(t, es)   # (as ReBevel's own bevel makes it: _apply)
        old = set(t.verts) if recs else None
        r = bmesh.ops.bevel(t, geom=es + list({v for e in es for v in e.verts}), **params)
        if recs:
            _untangle(t, recs, params['offset'], old)
        fs = [f for f in r['faces'] if f.is_valid]
        if len(fs) != count:
            return None
        far = 0.0
        for f in fs:
            for v in f.verts:
                far = max(far, kd.find(v.co)[2])
        return far
    except Exception:
        return None
    finally:
        t.free()


def _detect(bm, edges, snap, rows, width, sample):
    '''The settings a bevel was made with, its sharp edges (`edges`, in bm) bevelled again on a copy until it lands
       where it was (snap): width, segments and profile from its own shape, the rest tried. A dict for bmesh.ops.bevel,
       or None when nothing matches.'''
    if not edges or width <= 0.0 or rows < 1:
        return None
    bm.edges.index_update()
    base = dict(offset=width, offset_type='OFFSET', segments=rows, affect='EDGES', profile_type='SUPERELLIPSE',
                vmesh_method='ADJ', spread=0.1)
    fit = _fit_profile(rows, sample)
    profiles = [fit] + [p for p in (0.5, 0.7, 1.0, 0.25) if abs(p - fit) > 1e-3] if rows > 1 else [0.5]
    tol, loose = max(2e-3 * width, 1e-7), 0.02 * width
    best = None
    for combo in _COMBOS:
        for p in profiles:
            params = dict(base, profile=p, **combo)
            far = _trial(bm, edges, snap, params)
            if far is None:
                continue
            if far <= tol:
                return params
            if best is None or far < best[0]:
                best = (far, params)
    if best is None:
        return None
    if rows > 1 and best[0] > tol:
        # the profile closer, on the settings that came nearest (golden section on the miss)
        params = dict(best[1])
        lo, hi = max(0.0, params['profile'] - 0.15), min(1.0, params['profile'] + 0.15)

        def miss(p):
            far = _trial(bm, edges, snap, dict(params, profile=p))
            return 1e9 if far is None else far

        g = (math.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = miss(x1), miss(x2)
        for _ in range(14):
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = miss(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = miss(x2)
        p = (lo + hi) / 2.0
        far = miss(p)
        if far < best[0]:
            best = (far, dict(params, profile=p))
    return best[1] if best[0] <= loose else None


def _bevel(bm, edges, params):
    '''Blender's own bevel on edges with params: its new faces.'''
    es = [e for e in edges if e is not None and e.is_valid]
    if not es:
        return []
    return bmesh.ops.bevel(bm, geom=es + list({v for e in es for v in e.verts}), **params)['faces']


# ---------------------------------------------------------------- taking bevels off

def _strip_of(net):
    '''{face: index of the strip it's a row of}.'''
    out = {}
    for si, strip in enumerate(net.strips):
        for col in strip:
            for f in col.rows:
                out[f] = si
    return out


def _corner_strips(net, f):
    '''The strips meeting at the corner face f is in.'''
    comp, todo = set(), [f]
    while todo:
        g = todo.pop()
        if g in comp:
            continue
        comp.add(g)
        for e in g.edges:
            for h in e.link_faces:
                if h in net.corners and h not in comp:
                    todo.append(h)
    near = {h for g in comp for e in g.edges for h in e.link_faces}
    rows = _strip_of(net)
    return {rows[h] for h in near if h in rows}


def _nets_for(seeds, cache):
    nets, done, unclear = [], set(), 0
    for f in seeds:
        if not f.is_valid or f in done:
            continue
        net = find_bevel(f, cache)
        if net is None:
            continue
        done |= net.faces
        if net.unclear:
            unclear += 1
            continue
        net.seeds = [s for s in seeds if s.is_valid and s in net.faces]
        nets.append(net)
    return nets, unclear


def _remap(pairs, tmap):
    out = []
    for a, b in pairs:
        a, b = tmap.get(a, a), tmap.get(b, b)
        if a is not b:
            out.append((a, b))
    return out


def _on_line(e, lines, tol):
    for a, b in lines:
        d = b - a
        n = d.length
        if n < 1e-12:
            continue
        d /= n
        ok = True
        for v in e.verts:
            p = v.co - a
            t = p.dot(d)
            if (p - d * t).length > tol or t < -tol or t > n + tol:
                ok = False
                break
        if ok:
            return True
    return False


def _edges_on(edges, lines, tol):
    '''[e for e in edges if _on_line(e, lines, tol)]: the same edges in the same order, only quicker. An edge with an
       end outside every line's box, grown by 3 tol (_on_line lets a point through no more than 1.5 tol off its line),
       can't pass: those are left out first, at numpy speed (12-04 bug hunt, speed-3: _on_line on every edge of the mesh
       against every sharp edge was 3-4 s of an Unbevel on a 30k-face part).'''
    import numpy as np
    edges = list(edges)
    if not edges or not lines:
        return []
    A = np.array([a[:] for a, _b in lines], np.float64)
    B = np.array([b[:] for _a, b in lines], np.float64)
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        return [e for e in edges if _on_line(e, lines, tol)]   # (a line with no place: the plain scan, as it was)
    P = np.array([v.co[:] for e in edges for v in e.verts], np.float64).reshape(-1, 2, 3)
    lo, hi = np.minimum(A, B) - 3.0 * tol, np.maximum(A, B) + 3.0 * tol
    odd = ~np.isfinite(P).all(axis=(1, 2))   # (a point with no place: left to _on_line itself)
    cand = np.flatnonzero(odd | ((P >= lo.min(0)) & (P <= hi.max(0))).all(axis=(1, 2)))
    if len(cand) and len(lines) > 1:
        sub, keep = P[cand], odd[cand].copy()
        for k in range(len(lines)):
            keep |= ((sub >= lo[k]) & (sub <= hi[k])).all(axis=(1, 2))
        cand = cand[keep]
    return [edges[k] for k in cand.tolist() if _on_line(edges[k], lines, tol)]


def unbevel(bm, seeds, lift=False):
    '''The bevel each seed face is on back to its sharp edge, in bm: only that bevel (Ryuu, 2026-11-07: "you cannot
       unbevel other bevels connected to it. Just this bevel in the corner") — a corner's face picked: the bevels
       meeting at that corner. The rest stays as it was: the rest of the same bevel (joined at corners) made again by
       Blender's own bevel at the settings found from it, so its corners round the new sharp edge; a newer bevel run
       over it (his top ring over his rounded corners) lifted first and put back round the sharp edge after — or, with
       lift (ReBevel), left off and returned in 'lifted' for _layers_back once the picked bevel is made again.
       Returns {'edges': the sharp edges, 'bevels', 'rows', 'width', 'params' (how the first was made, or None),
       'corners', 'unclear', 'failed', 'lifted'} or None (no bevel there); 'failed': nothing changed, the rest
       couldn't be made again the way it was.'''
    bm.normal_update()
    seeds = [f for f in seeds if f.is_valid]
    bm.faces.index_update()
    seed_idx = [f.index for f in seeds]
    backup = bpy.data.meshes.new('.mw_unbevel_backup')
    cp = bm.copy()
    cp.to_mesh(backup)
    cp.free()

    def restore():
        bm.clear()
        bm.from_mesh(backup)
        bm.normal_update()

    def give_up(unclear=0, failed=True):
        restore()
        return {'edges': [], 'bevels': 0, 'rows': 0, 'width': 0.0, 'params': None, 'corners': 0,
                'unclear': unclear, 'failed': failed}

    saved = _SEEDS[0], _NO_SIDE[0]
    try:
        _SEEDS[0] = frozenset(seeds)
        r = _attempt(bm, seeds, give_up, lift)
        if r == 'retry':
            # a bevel taken for one run over the picked one couldn't be made again alone (Blender's arc miter: the
            # rim runs round over the corner fillets, all one bevel): all one bevel, the rest of it made again
            restore()
            bm.faces.ensure_lookup_table()
            seeds = [bm.faces[i] for i in seed_idx if i < len(bm.faces)]
            _SEEDS[0], _NO_SIDE[0] = frozenset(seeds), True
            r = _attempt(bm, seeds, give_up, lift)
            if r == 'retry':
                r = give_up()
        return r
    finally:
        _SEEDS[0], _NO_SIDE[0] = saved
        bpy.data.meshes.remove(backup)


def _attempt(bm, seeds, give_up, lift=False):
    '''unbevel's work, once: a result, or 'retry' (a bevel run over the picked one couldn't be made again).'''
    cache = {}
    layers = []   # newer bevels lifted: {'params', 'pairs' (its sharp edges), 'face' (the face a closed ring rings)}
    unclear = 0
    for _round in range(3):
        nets, unclear = _nets_for(seeds, cache)
        overs = [(g, x, net) for net in nets for g, x in net.over]
        if not overs:
            break
        found, taken = [], set()
        for g, x, net in overs:
            if g in taken or not g.is_valid:
                continue
            lay = _find_layer(g, x, frozenset(net.faces), cache)
            if lay is None or lay.unclear:
                return give_up(unclear + 1, failed=False)
            taken |= lay.faces
            found.append(lay)
        snaps = [_snapshot(n) for n in found]
        closed = [len(n.strips) == 1 and set(n.strips[0][-1].R) == set(n.strips[0][0].L) for n in found]
        inner = []
        for n in found:   # the face a ring goes round: the surface past its first column's rail on the big side
            col = n.strips[0][0]
            fa, fb = (_other(col.bounds[0], col.rows[0]), _other(col.bounds[-1], col.rows[-1]))
            inner.append(max((fa, fb), key=lambda f: f.calc_area() if f is not None else -1.0))
        res = _collapse(bm, found)
        for lay in layers:
            lay['pairs'] = _remap(lay['pairs'], res['map'])
        for ni, n in enumerate(found):
            es = [e for e, k, _s in res['edges'] if k == ni]
            params = _detect(bm, es, snaps[ni], n.rows, res['width'].get(ni, 0.0), res['sample'].get(ni))
            if params is None:
                return 'retry'
            layers.append({'params': params, 'pairs': [(e.verts[0], e.verts[1]) for e in es],
                           'face': inner[ni] if closed[ni] else None})
        cache.clear()
    nets, unclear = _nets_for(seeds, cache)
    if not nets:
        if layers:
            return give_up(unclear, failed=False)
        return give_up(unclear, failed=False) if unclear else None
    # which strips of each go
    picked = []
    for net in nets:
        rows = _strip_of(net)
        chosen = set()
        for f in net.seeds:
            chosen |= _corner_strips(net, f) if f in net.corners else {rows[f]} if f in rows else set()
        picked.append(chosen if chosen else set(range(len(net.strips))))
    all_snaps = [_snapshot(n) for n in nets]
    res = _collapse(bm, nets)
    for lay in layers:
        lay['pairs'] = _remap(lay['pairs'], res['map'])
    out_edges, params0, fit0 = [], None, None
    for ni, net in enumerate(nets):
        es = [(e, si) for e, k, si in res['edges'] if k == ni]
        params = _detect(bm, [e for e, _s in es], all_snaps[ni], net.rows, res['width'].get(ni, 0.0),
                         res['sample'].get(ni))
        if params0 is None:
            params0 = params
        if ni == 0 and params is None:
            # one Blender's bevel can't make again (Ctrl+W's, cut through the topology): its profile read off its own
            # cross-section all the same, for ReBevel's start (Ryuu, 2026-12-08: his Ctrl+W cove came back a round at
            # 0.50 — "rebeveling on the negative profile ... needs to be looked into")
            fit0 = _fit_profile(net.rows, res['sample'].get(ni))
        keep = [e for e, si in es if si not in picked[ni]]
        if keep:
            if params is None:
                return give_up()
            out_edges += [e for e, si in es if si in picked[ni]]
            net.keep, net.params = keep, params
        else:
            out_edges += [e for e, _s in es]
            net.keep = []
    lines = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in out_edges if e.is_valid]
    # the rest of each bevel back, round the new sharp edges
    for net in nets:
        if net.keep:
            _bevel(bm, net.keep, net.params)
    # the newer bevels back on top, last lifted first — or, for ReBevel (lift), kept off: its drag makes the picked
    # bevel first and puts them back over it each step, in the order they were made (Ryuu, 2026-11-07: "I should be
    # able to rebevel just this one bevel ... You actually rebevel this one and the top")
    lifted = []
    for lay in reversed(layers):
        f = lay['face'] if lay['face'] is not None and lay['face'].is_valid else None
        es = list(f.edges) if f is not None else [_edge(a, b) for a, b in lay['pairs'] if a.is_valid and b.is_valid]
        if lift:
            lifted.append(_layer_shape(lay['params'], f or _ring_face(es), es))
        else:
            _bevel(bm, es, lay['params'])
    bm.normal_update()
    size = max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0)
    edges = _edges_on(bm.edges, lines, 1e-5 * max(size, 1e-3)) if lines else []
    counts = {}
    for strip in nets[0].strips:   # (the first bevel's, as its width and profile: two picked read as one, mixed)
        k = len(strip[0].rows)
        counts[k] = counts.get(k, 0) + k * len(strip)
    w = res['width'].get(0, 0.0)
    return {'edges': edges, 'bevels': len(nets), 'rows': max(counts, key=counts.get) if counts else nets[0].rows,
            'width': w, 'params': params0, 'fit': fit0, 'corners': sum(len(n.corners) for n in nets),
            'unclear': unclear, 'failed': False, 'layers': len(layers), 'lifted': lifted,
            'rebuilt': any(bool(net.keep) for net in nets)}


def _ring_face(es):
    '''The face whose whole outline the edges es are (a ring's sharp edges round his top face, though its walk didn't
       close), or None: its outline then takes in the end of the bevel ReBevel makes again under it.'''
    es = {e for e in es if e is not None and e.is_valid}
    common = None
    for e in es:
        common = set(e.link_faces) if common is None else common & set(e.link_faces)
        if not common:
            return None
    if not common or len(common) != 1:
        return None
    f = next(iter(common))
    return f if len(f.edges) == len(es) else None


def _layer_shape(params, face, es):
    '''A newer bevel ReBevel lifted, kept by where it was (its vertices change under the drag): its settings, and the
       face its ring went round (plane, middle) or else its sharp edges' lines.'''
    out = {'params': params, 'plane': None, 'segs': []}
    if face is not None:
        n, c = face.normal.copy(), face.calc_center_median()
        out['plane'] = (n, n.dot(c), c)
    else:
        out['segs'] = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in es if e is not None and e.is_valid]
    return out


def _layers_back(bm, lifted):
    '''ReBevel's lifted bevels back over the picked one its drag just made, last lifted first: a ring by the outline of
       the face it went round (which now rounds the new bevel's end too), anything else by its old sharp edges.'''
    if not lifted:
        return
    size = max(1.0, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))
    tol = 1e-5 * size
    for lay in lifted:
        bm.normal_update()
        if lay['plane'] is not None:
            n, d, c = lay['plane']
            flat = {f for f in bm.faces
                    if f.normal.dot(n) > 0.9999 and all(abs(n.dot(v.co) - d) < tol for v in f.verts)}
            if not flat:
                continue
            region, todo = set(), [min(flat, key=lambda f: (f.calc_center_median() - c).length)]
            while todo:
                f = todo.pop()
                if f in region:
                    continue
                region.add(f)
                todo += [g for e in f.edges for g in e.link_faces if g in flat and g not in region]
            es = [e for e in bm.edges if sum(1 for g in e.link_faces if g in region) == 1]
        else:
            es = _edges_on(bm.edges, lay['segs'], tol)
        _bevel(bm, es, lay['params'])
    bm.normal_update()


# ---------------------------------------------------------------- lines ending partway along a bevel's edge
# Topo Pac-Man (Ctrl+B) leaves them where it ate through topology: a loop cut's line on an end face ends on the profile
# between two of its points, a slanted line on the top ends on a rail. The row it ends on is then a quad with an extra
# point or two on a straight edge, which the finder above doesn't take for a row: Unbevel stopped there and left that
# row standing (Ryuu, 2026-11-07: "if it's not a bevel that went through topology, it actually restores it. But if
# it's not, it doesn't"). They're taken off for the while (the line's two face pieces joined, the point dissolved) and
# put back after, each line running on from its far end to the first edge it meets: the restored corner's.

_TICK_STRAIGHT = math.cos(math.radians(0.5))   # a row's edge, either side of the point: within this of straight
_TICK_FLAT = math.cos(math.radians(0.1))       # the two pieces the line splits: one plane
_TICK_BENT = (math.radians(0.05), math.radians(60.0))   # across a bevel's own edges, rows to rows: bent this much


def _corner_verts(f, straight=None):
    '''f's corners: the points its outline turns at (one on a straight run of it isn't one: within straight, a cosine —
       _TICK_STRAIGHT unless given).'''
    lim = _TICK_STRAIGHT if straight is None else straight
    out = []
    for lp in f.loops:
        a = lp.link_loop_prev.vert.co - lp.vert.co
        b = lp.link_loop_next.vert.co - lp.vert.co
        if a.length < 1e-12 or b.length < 1e-12 or a.normalized().dot(b.normalized()) > -lim:
            out.append(lp.vert)
    return out


def _tick_region(seeds):
    '''The faces round the picked ones a bevel's rows can be: four corners each, across edges bent a little (a
       bevel's own; not a flat one, not a sharp edge).'''
    region = {f for f in seeds if f.is_valid}
    q = list(region)
    while q:
        f = q.pop()
        for e in f.edges:
            if len(e.link_faces) != 2:
                continue
            g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
            if g in region:
                continue
            if _TICK_BENT[0] <= abs(e.calc_face_angle(0.0)) <= _TICK_BENT[1] and len(_corner_verts(g)) == 4:
                region.add(g)
                q.append(g)
    return region


def _tick(v, region):
    '''v as such a line's end: (its line's edge, the two face pieces it splits), or None. v sits on a straight edge of
       a row (a four-cornered face of the region), its line runs into a flat face split in two pieces by it, and the
       row is bent from that face.'''
    if len(v.link_edges) != 3 or len(v.link_faces) != 3:
        return None
    for row in v.link_faces:
        if row not in region:
            continue
        es = [e for e in v.link_edges if row in e.link_faces]
        if len(es) != 2:
            continue
        line = next(e for e in v.link_edges if e not in es)
        a = es[0].other_vert(v).co - v.co
        b = es[1].other_vert(v).co - v.co
        if a.length < 1e-12 or b.length < 1e-12 or a.normalized().dot(b.normalized()) > -_TICK_STRAIGHT:
            continue
        pieces = list(line.link_faces)
        if len(pieces) != 2 or row in pieces:
            continue
        if pieces[0].normal.dot(pieces[1].normal) < _TICK_FLAT or abs(pieces[0].normal.dot(row.normal)) > _TICK_FLAT:
            continue
        if len(_corner_verts(row)) != 4:
            continue
        return line, pieces
    return None


def _rip_ticks(bm, seeds):
    '''Every such line on the rows round the picked faces taken off for the while: [(its two ends, the plane it's
       in)]. Both its ends that sit on a straight edge are dissolved into it: a line can run from one bevel's row to
       another's (a loop across the face between two rounded edges: Ryuu, 2026-11-07, "It splits it into two parts").'''
    bm.normal_update()
    lines = []
    for _ in range(512):
        region = _tick_region(seeds)
        hit = None
        for f in region:
            for v in f.verts:
                t = _tick(v, region)
                if t is not None:
                    hit = t
                    break
            if hit:
                break
        if hit is None:
            break
        line, pieces = hit
        a, b = line.verts[0], line.verts[1]
        pa, pb = a.co.copy(), b.co.copy()
        if (pb - pa).length < 1e-12:
            break
        n = pieces[0].normal.copy()
        if bmesh.utils.face_join(pieces) is None:
            break
        for x in (a, b):
            if not x.is_valid or len(x.link_edges) != 2:
                continue
            e1, e2 = x.link_edges
            d1, d2 = e1.other_vert(x).co - x.co, e2.other_vert(x).co - x.co
            if d1.length > 1e-12 and d2.length > 1e-12 and d1.normalized().dot(d2.normalized()) < -_TICK_STRAIGHT:
                # its two edges one again, the faces either side kept (vert_dissolve would join those faces too)
                bmesh.utils.vert_collapse_edge(x, e1)
        lines.append((pa, pb, n))
        bm.normal_update()
    return lines


def _on_line_pt(p, lines, tol):
    for a, b in lines:
        d = b - a
        n = d.length
        if n < 1e-12:
            continue
        d /= n
        t = (p - a).dot(d)
        if -tol <= t <= n + tol and ((p - a) - d * t).length <= tol:
            return True
    return False


def _inside(f, p, n):
    '''Point p (on face f's plane) inside f's outline.'''
    k = max(range(3), key=lambda i: abs(n[i]))
    i, j = [x for x in range(3) if x != k]
    pts = [(v.co[i], v.co[j]) for v in f.verts]
    x, y = p[i], p[j]
    inside = False
    for a in range(len(pts)):
        (x1, y1), (x2, y2) = pts[a], pts[a - 1]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _restore_ticks(bm, lines, sharp):
    '''The lines back: each from its middle out both ways to the first edges of its face it meets (Unbevel'd: the
       restored corner's edges; a row left as it was: its edge, at the point the line ended there). Two that land on one
       face across from each other along the sharp edge (a loop the bevel ate) joined again, as the loop was.'''
    from mathutils import geometry
    bm.normal_update()
    size = max(1.0, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))
    tol = size * 1e-6

    def end(f, m, way):
        best = None
        for e in f.edges:
            a, b = e.verts[0].co, e.verts[1].co
            hit = geometry.intersect_line_line(m, m + way, a, b)
            if hit is None or (hit[0] - hit[1]).length > tol * 10.0:
                continue
            t = (hit[0] - m).dot(way)
            ab = b - a
            u = (hit[1] - a).dot(ab) / ab.length_squared if ab.length_squared > 0.0 else -1.0
            if t > tol and -1e-6 <= u <= 1.0 + 1e-6 and (best is None or t < best[0]):
                best = (t, u, e, hit[1].copy())
        if best is None:
            return None
        _t, u, e, p = best
        if u <= 1e-6:
            return e.verts[0]
        if u >= 1.0 - 1e-6:
            return e.verts[1]
        _ne, q = bmesh.utils.edge_split(e, e.verts[0], u)
        q.co = p
        return q

    landed = []
    for pa, pb, n in lines:
        m = (pa + pb) * 0.5
        face = None
        for f in bm.faces:
            if (abs(f.normal.dot(n)) > _TICK_FLAT and abs((m - f.verts[0].co).dot(f.normal)) < tol * 10.0
                    and _inside(f, m, f.normal)):
                face = f
                break
        if face is None:
            continue
        qa = end(face, m, (pa - m).normalized())
        qb = end(face, m, (pb - m).normalized()) if qa is not None else None
        if qa is None or qb is None or qa is qb:
            continue
        if qa in face.verts and qb in face.verts and not any(qb in e.verts for e in qa.link_edges):
            bmesh.utils.face_split(face, qa, qb)
        # (an end back where it was, on a row left as it is, is no eaten loop's)
        landed += [(q, n) for q, p in ((qa, pa), (qb, pb)) if (q.co - p).length > tol * 10.0]
    lines = sharp
    # a loop the bevel ate: its two ends, each back on an end face, across one face from each other along the edge
    dirs = [(b - a).normalized() for a, b in lines if (b - a).length > 1e-12]
    ends = [(q, n) for q, n in landed if q.is_valid and not _on_line_pt(q.co, lines, tol * 10.0)]
    used = set()
    for i, (qa, na) in enumerate(ends):
        for qb, nb in ends[i + 1:]:
            if qa in used or qb in used or qa is qb:
                continue
            d = qb.co - qa.co
            if d.length < tol or not any(abs(d.normalized().dot(x)) > _TICK_STRAIGHT for x in dirs):
                continue
            if any(qb in e.verts for e in qa.link_edges):
                continue
            for f in qa.link_faces:
                if qb in f.verts and abs(f.normal.dot(na)) < _TICK_FLAT and abs(f.normal.dot(nb)) < _TICK_FLAT:
                    bmesh.utils.face_split(f, qa, qb)
                    used |= {qa, qb}
                    break


# ---------------------------------------------------------------- a half round: two bevels clamped into each other

_HALF_TURN = math.cos(math.radians(10.0))   # its two surfaces face within this of opposite ways


def _group_point(vs, faces, extra):
    '''Where the faces round vertices vs (not the bevel's own, faces) meet, with the planes extra: as _collapse finds
       a cross-section's point.'''
    lines, seen_f = [], {}
    for v in vs:
        for g in v.link_faces:
            if g not in faces:
                seen_f.setdefault(g, []).append(v)
        for e in v.link_edges:
            if any(g in faces for g in e.link_faces):
                continue
            o = e.other_vert(v)
            if o in vs:
                continue
            u = v.co - o.co
            if u.length > 1e-12:
                lines.append((v.co.copy(), u.normalized()))
    planes = list(extra)
    for g, on in seen_f.items():
        n = g.normal
        if n.length < 0.5:
            continue
        p = sum((v.co for v in on), on[0].co * 0.0) / len(on)
        d = n.dot(p)
        if any(abs(n.dot(m)) > 0.99996 and abs(d - dd) < 1e-6 for m, dd in planes):
            continue
        planes.append((n.copy(), d))
    centre = sum((v.co for v in vs), vs[0].co * 0.0) / len(vs)
    return _solve(planes, lines, centre)


def _unbevel_half_round(bm, seeds):
    '''A round strip turning half a turn, its two surfaces facing opposite ways: two bevels clamped into each other
       (Ryuu, 2026-11-07: "180 degrees bevels like this one, which was clamped from both sides ... take into
       consideration the highest point on that bevel here, and kind of square it up to that"). Each cross-section split
       at its highest point; each half back to the corner where its surface meets the flat through that point; the
       flat filled in between. A result as unbevel's, or None (nothing changed).'''
    global _TURN_MAX
    saved = _TURN_MAX
    _TURN_MAX = math.radians(200.0)   # (the finder takes a strip of rows turning up to this)
    try:
        bm.normal_update()
        cache, prof, net = {}, None, None
        for f in seeds:
            if f.is_valid and len(f.verts) == 4:
                prof = _best_profile(f, cache)
                if prof is not None:
                    break
        # across the rows only (not find_bevel's other reads: one row between two sharp edges, run round the part)
        if prof is not None and len(prof.rows) >= 3 and prof.st['max'] <= math.radians(60.0):
            net = _net_from(prof, cache)
    finally:
        _TURN_MAX = saved
    if net is None or net.unclear or net.corners or len(net.strips) != 1:
        return None
    strip = net.strips[0]
    # a flat face as wide as the rows taken for one at either end (a loop just past the rail; the finder takes any face
    # that wide for a row, for a high profile's flat outer rows): back to the surface — its outer edge doesn't bend
    n = len(strip[0].rows)
    lo, hi = 0, n
    while lo < hi and all(abs(_bend(c.bounds[lo], cache) or 0.0) < _BENT for c in strip):
        lo += 1
    while hi > lo and all(abs(_bend(c.bounds[hi], cache) or 0.0) < _BENT for c in strip):
        hi -= 1
    if hi - lo < 2:
        return None
    fa = _other(strip[0].bounds[lo], strip[0].rows[lo])
    fb = _other(strip[0].bounds[hi], strip[0].rows[hi - 1])
    if fa is None or fb is None or fa.normal.dot(fb.normal) > -_HALF_TURN:
        return None
    faces = {f for c in strip for f in c.rows[lo:hi]}
    rings = [list(strip[0].L)[lo:hi + 1]] + [list(c.R)[lo:hi + 1] for c in strip]
    plan = []
    for ring in rings:
        a, b = ring[0].co, ring[-1].co
        ab = b - a
        if ab.length < 1e-9:
            return None
        u = ab.normalized()
        mid = ring[len(ring) // 2].co - a
        h = mid - u * mid.dot(u)   # the way the strip bulges, square to rail to rail
        if h.length < 1e-9:
            return None
        h.normalize()
        proj = [(v.co - a).dot(h) for v in ring]
        top = max(proj)
        tops = [k for k, p in enumerate(proj) if p >= top - 1e-4 * ab.length]
        k0, k1 = tops[0], tops[-1]
        if k0 < 1 or k1 > len(ring) - 2 or any(not (k0 <= k <= k1) for k in tops):
            return None
        flat = (h.copy(), h.dot(ring[k0].co))
        ta = _group_point(ring[:k0], faces, [flat])
        tb = _group_point(ring[k1 + 1:], faces, [flat])
        plan.append((ring[:k0], ring[k0:k1 + 1], ring[k1 + 1:], ta, tb, h))
    width = (rings[0][0].co - plan[0][3]).length
    rows = len(plan[0][0])
    bmesh.ops.delete(bm, geom=list(faces), context='FACES_ONLY')
    tmap, corners = {}, []
    for half_a, tops, half_b, ta, tb, h in plan:
        for vs, t in ((half_a, ta), (half_b, tb)):
            for v in vs:
                v.co = t
                if v is not vs[0]:
                    tmap[v] = vs[0]
        corners.append((half_a[0], tops, half_b[0], h))
    bmesh.ops.weld_verts(bm, targetmap=tmap)
    sharp, made = [], []
    for (a0, t0, b0, h), (a1, t1, b1, _h) in zip(corners, corners[1:]):
        ring = [a0] + t0 + [b0, b1] + list(reversed(t1)) + [a1]
        if len(set(ring)) != len(ring):
            continue
        try:
            f = bm.faces.new(ring)
        except ValueError:
            continue
        f.normal_update()
        if f.normal.dot(h) < 0.0:
            f.normal_flip()
        made.append(f)
        for x, y in ((a0, a1), (b0, b1)):
            e = _edge(x, y)
            if e is not None:
                sharp.append(e)
    # the strip's own long edges left with no face (the one along its top), then the points left on a straight line
    loose = [e for t in (c[1] for c in corners) for v in t for e in v.link_edges if not e.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=list(set(loose)), context='EDGES')
    lone = []
    for _a, t, _b, _h in corners:
        for v in t:
            if v.is_valid and len(v.link_edges) == 2:
                p = v.link_edges[0].other_vert(v).co - v.co
                q = v.link_edges[1].other_vert(v).co - v.co
                if p.length > 0 and q.length > 0 and p.normalized().dot(q.normalized()) < -0.99999:
                    lone.append(v)
    if lone:
        bmesh.ops.dissolve_verts(bm, verts=lone)
    for e in [e for e in bm.edges if not e.link_faces]:
        if any(x in e.verts for c in corners for x in (c[0], c[2])):
            bm.edges.remove(e)
    bm.normal_update()
    sharp = [e for e in sharp if e.is_valid]
    if not sharp:
        return None
    return {'edges': sharp, 'bevels': 2, 'rows': rows, 'width': width, 'params': None, 'corners': 0, 'unclear': 0,
            'failed': False, 'layers': 0}


# ---------------------------------------------------------------- the tools

class _Obj:
    '''One mesh in Edit Mode that ReBevel works on: the mesh as it was (RMB puts it back) and as it is with its picked
       bevels sharp (every drag step builds from it; the newer bevels over them lifted: layers, put back each drag
       step), each a BMesh copy read back by _read_back, the sharp edges (vertex index pairs there) and how the bevel
       was made. No mesh block lives through the drag (2026-11-14: Smart Bevel's did, made at its start and removed at
       its click, and a Ctrl+Z after the click crashed Blender in CustomData_free_layer), and the object's own mesh is
       never written (2026-11-24: the sharp one synced into it, as Smart Bevel syncs the mesh as it was, renumbered the
       mesh's vertex parents and hooks, and after a Right-click Tab out put them on other points).'''
    __slots__ = ('obj', 'orig', 'sharp', 'pairs', 'fixed', 'layers', 'others')


def _read_back(obj, snap, edit=True):
    '''obj's edit mesh (edit; else a new BMesh) set to the BMesh copy snap, every element in its place: through a mesh
       of obj's own outside bpy.data (to_mesh), cleared here (2026-11-24: a mesh block made and removed in Edit Mode
       crashed a later Ctrl+Z back across Tab out). snap goes in before the clear: a BMesh fed straight to from_mesh
       failed after it and left the edit mesh empty (thread.py).'''
    look = obj.to_mesh()
    try:
        snap.to_mesh(look)
        if edit:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.clear()
        else:
            bm = bmesh.new()
        bm.from_mesh(look)
    finally:
        obj.to_mesh_clear()
    return bm


def _unbevel_selected(context, keep=False):
    '''Every mesh in Edit Mode: the bevels its selected faces are on back to sharp edges, those edges selected (Edge
       select). keep: each mesh's _Obj for ReBevel too. {'edges': how many, 'bevels', 'unclear', 'failed', 'width',
       'rows', 'params' (the active mesh's, else the first), 'objs': [_Obj]}.'''
    out = {'edges': 0, 'bevels': 0, 'unclear': 0, 'failed': 0, 'width': 0.0, 'rows': 0, 'params': None, 'fit': None,
           'objs': []}
    for obj in context.objects_in_mode_unique_data:
        if obj.type != 'MESH' or obj.library is not None:
            continue
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        seeds = [f for f in bm.faces if f.select and not f.hide]
        if not seeds:
            continue
        act = bm.select_history.active
        if not isinstance(act, bmesh.types.BMFace):
            act = bm.faces.active
        if act is not None and act.is_valid and act.select and not act.hide:
            # the active face's bevel first: its width, segments and profile start the drag (in index order, a pick of
            # two bevels started from whichever had the lowest-numbered face, the one clicked last or not)
            seeds = [act] + [f for f in seeds if f is not act]
        orig = bm.copy() if keep else None   # (ReBevel's RMB: _read_back)
        ticks = _rip_ticks(bm, seeds)   # (Topo Pac-Man's lines ending partway along a row: off for the while)
        # a half round first (two bevels clamped into each other: its two surfaces face opposite ways, which the finder
        # below would weld onto a point between them); anything else as before
        info = _unbevel_half_round(bm, [f for f in seeds if f.is_valid])
        if info is None:
            info = unbevel(bm, seeds, lift=keep)   # (ReBevel: a newer bevel over the pick stays off till the drag)
        if ticks:
            lines = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in info['edges']] if info else []
            _restore_ticks(bm, ticks, lines)
            if info is not None and info['edges']:
                size = max(1.0, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))
                info['edges'] = _edges_on(bm.edges, lines, 1e-5 * size)
        if info is None or not info['edges']:
            if info is not None or ticks:
                if info is not None:
                    out['unclear'] += info['unclear']
                    out['failed'] += 1 if info['failed'] else 0
                bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
            if orig is not None:
                orig.free()
            continue
        out['unclear'] += info['unclear']
        for seq in (bm.faces, bm.edges, bm.verts):
            for x in seq:
                x.select = False
        for e in info['edges']:
            e.select = True
            for v in e.verts:
                v.select = True
        bm.select_mode = {'EDGE'}
        bm.select_flush_mode()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        if not out['edges'] or obj is context.active_object:
            out['width'], out['rows'], out['params'] = info['width'], info['rows'], info['params']
            out['fit'] = info.get('fit')
        out['edges'] += len(info['edges'])
        out['bevels'] += info['bevels']
        if keep:
            o = _Obj()
            o.obj, o.orig = obj, orig
            bm.verts.index_update()
            o.pairs = [(e.verts[0].index, e.verts[1].index) for e in info['edges']]
            o.sharp = bm.copy()   # (the mesh with them sharp: what every drag step builds from)
            o.fixed = None
            o.layers = info.get('lifted') or []
            # more than the picked bevel made again with it: the rest of its bevel round its corners, another bevel
            # picked with it, a newer bevel over it (_same_start)
            o.others = bool(info.get('rebuilt')) or info.get('bevels', 1) > 1 or info.get('layers', 0) > 0
            out['objs'].append(o)
    if out['edges']:
        context.tool_settings.mesh_select_mode = (False, True, False)
    return out


def _why(out, tool):
    if out.get('failed'):
        return F"{tool}: can't rebuild the bevels joined to it, nothing changed"
    if out['unclear']:
        return F"{tool}: can't read where this bevel ends, nothing changed"
    return F'{tool}: no bevel on the selected faces'


class MESHWORKS_OT_unbevel(bpy.types.Operator):
    '''Turn a bevel back into a sharp edge.\nSelect a face of it first'''
    bl_idname = 'meshworks.unbevel'
    bl_label = 'Unbevel'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'

    def execute(self, context):
        return _nuke(self, context)


def _select_mode_back(mode):
    '''The user's select mode back after a tool that worked in Edge select (Ryuu, 2026-11-09: "If I go to face mode, it
       should stay in face mode ... don't reset it to edge. Always let it stay in the last selected mode").'''
    if mode is None:
        return
    try:
        ts = bpy.context.scene.tool_settings
        if tuple(ts.mesh_select_mode) != tuple(mode):
            ts.mesh_select_mode = mode
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        pass


def _nuke(op, context):
    mode = tuple(context.tool_settings.mesh_select_mode)
    out = _unbevel_selected(context)
    _select_mode_back(mode)
    if not out['edges']:
        op.report({'WARNING'}, _why(out, 'Unbevel'))
        return {'CANCELLED'}
    more = F" · {out['unclear']} left: its end isn't clear" if out['unclear'] else ''
    op.report({'INFO'}, F"Unbevel: {out['edges']} sharp edge{'s' if out['edges'] != 1 else ''}{more}")
    return {'FINISHED'}


_LIVE = {}   # ReBevel's drag as it goes (width, segments, profile, mode): the event test reads it
_ROUND = 0.5   # R's profile: a round, as Blender's own bevel and Ctrl+W start one

# its bevel, past width / segments / profile: as the bevel it replaces was made (MW Bevel's when that can't be told)
_FIXED_DEFAULT = dict(offset_type='OFFSET', affect='EDGES', profile_type='SUPERELLIPSE', vmesh_method='ADJ',
                      spread=0.1, miter_outer='SHARP', miter_inner='SHARP', loop_slide=False, clamp_overlap=False)


def _pixel(context, objs):
    '''Where the picked edges are on screen, and how big a pixel there is (as Ctrl+B sizes it), in the mesh's own size.'''
    from bpy_extras import view3d_utils
    from mathutils import Vector
    region, rv3d = context.region, getattr(context.space_data, 'region_3d', None)
    if region is None or rv3d is None:
        return None, 0.0
    pts, scale = [], 0.0
    for o in objs:
        mw = o.obj.matrix_world
        vs = o.sharp.verts   # (the mesh with them sharp: the edit mesh may hold a bevel by now, _same_start)
        vs.ensure_lookup_table()
        for a, b in o.pairs:
            if a < len(vs) and b < len(vs):
                pts += [mw @ vs[a].co, mw @ vs[b].co]
        scale = max(scale, (mw.to_3x3() @ Vector((1.0, 1.0, 1.0))).length / math.sqrt(3.0))
    if not pts or scale <= 0.0:
        return None, 0.0
    centre = sum(pts, pts[0] * 0.0) / len(pts)
    c2 = view3d_utils.location_3d_to_region_2d(region, rv3d, centre)
    if c2 is None:
        return None, 0.0
    pm = rv3d.perspective_matrix
    v1, v2 = Vector((pm[0][0], pm[0][1], pm[0][2])), Vector((pm[1][0], pm[1][1], pm[1][2]))
    sq = min(v1.length_squared, v2.length_squared)
    zfac = pm[3][0] * centre.x + pm[3][1] * centre.y + pm[3][2] * centre.z + pm[3][3]
    if abs(zfac) < 1e-6:
        zfac = 1.0
    px = zfac * (2.0 / math.sqrt(sq)) / max(region.width, region.height) / scale if sq > 0.0 else 0.0
    return c2, px


class MESHWORKS_OT_rebevel(bpy.types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: redo the bevel.\n𝗖𝘁𝗿𝗹+𝗰𝗹𝗶𝗰𝗸: remove it.\n𝗔𝗹𝘁+𝗰𝗹𝗶𝗰𝗸: spread the points round the corner'''
    bl_idname = 'meshworks.rebevel'
    bl_label = 'ReBevel'
    bl_options = {'REGISTER', 'UNDO'}

    nuke: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    spread: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})   # Alt+click: spread.py (redo runs it again)
    width: bpy.props.FloatProperty(default=0.0, min=0.0, options={'HIDDEN', 'SKIP_SAVE'})        # 0: its old one
    segments: bpy.props.IntProperty(default=0, min=0, max=100, options={'HIDDEN', 'SKIP_SAVE'})  # 0: its old one
    profile: bpy.props.FloatProperty(default=-1.0, options={'HIDDEN', 'SKIP_SAVE'})              # < 0: its old one

    _SHORTCUTS = [
        ('Mouse', 'Width'),
        ('Scroll', 'Segments'),
        ('Ctrl+Scroll', 'Even segments'),
        ('P / A', 'Profile / Width'),
        ('Ctrl+P', 'Profile as it was'),
        ('R', 'Reset the profile'),
        ('P then 1', 'Reset the profile'),
        ('C', 'Clamp on / off'),
        ('Shift', 'Slow'),
        ('H', 'Hide this panel'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'

    def _begin(self, context):
        # Shape keys: ReBevel rebuilds from mesh copies that can't hold them, so every key went flat, a cancel too
        # (0.4 round 1). Not on such a mesh, as Panel's boolean; Ctrl+click Unbevel keeps them.
        for o in context.objects_in_mode_unique_data:
            if (o.type == 'MESH' and o.library is None and o.data.shape_keys is not None
                    and any(f.select and not f.hide for f in bmesh.from_edit_mesh(o.data).faces)):
                self.report({'WARNING'}, 'ReBevel: not on a mesh with shape keys')
                return False
        self._sel_mode = tuple(context.tool_settings.mesh_select_mode)   # back when it ends (_drop): Edge select meanwhile
        out = _unbevel_selected(context, keep=True)
        if not out['edges']:
            _select_mode_back(self._sel_mode)
            self._sel_mode = None
            self.report({'WARNING'}, _why(out, 'ReBevel'))
            return False
        p = out['params']
        self._objs = out['objs']
        self._fixed = {k: v for k, v in (p or _FIXED_DEFAULT).items() if k not in ('offset', 'segments', 'profile')}
        self._w0 = out['width']
        self._n0 = out['rows'] or 1
        # (no settings found: the profile its cross-section reads, not a round — _attempt's fit)
        self._p0 = p['profile'] if p else (out['fit'] if out.get('fit') is not None else 0.5)
        self._through = self._same_start()
        # Clamp (C), as Topo Pac-Man's: pressed mid-drag, it stops at the next topology past where the bevel is then
        self._clamp, self._clamp_w = False, None
        return True

    def _limit(self, w):
        '''Clamp's width from w on (topo_pacman.clamp_width), over every mesh as it is with its picked bevels sharp
           (the loops Unbevel put back count).'''
        from .topo_pacman import clamp_width
        best = None
        for o in self._objs:
            bm = _read_back(o.obj, o.sharp, edit=False)
            bm.normal_update()
            bm.verts.ensure_lookup_table()
            for e in bm.edges:
                e.select = False
            for a, b in o.pairs:
                if a < len(bm.verts) and b < len(bm.verts):
                    e = bm.edges.get((bm.verts[a], bm.verts[b]))
                    if e is not None:
                        e.select = True
            lim = clamp_width(bm, w, full_edge=False)
            bm.free()
            if lim is not None and (best is None or lim < best):
                best = lim
        return best

    def _same_start(self):
        '''Which bevel puts the picked one back as it was before ReBevel: Topo Pac-Man's (Ctrl+B, through the topology
           in its way) when it does, so the drag goes through (Ryuu, 2026-11-07); Blender's own when only that does
           (MW Bevel's rounded mitres, a corner shared with other bevels: they'd come back changed before the drag even
           starts); neither: Blender's own, as before. (One made through topology: Blender's own folds over the loops
           Unbevel put back, so it's told by the bevel as it was, not by Blender's.)'''
        from mathutils.kdtree import KDTree
        tol = self._w0 * 0.01

        def as_it_was():
            for o in self._objs:
                ref = o.orig.verts
                bm = bmesh.from_edit_mesh(o.obj.data)
                if len(bm.verts) != len(ref):
                    return False
                kd = KDTree(len(ref))
                for i, v in enumerate(ref):
                    kd.insert(v.co, i)
                kd.balance()
                if any(kd.find(v.co)[2] > tol for v in bm.verts):
                    return False
                # and the other way: every point it had has one now (Smart Bevel's high profile, its outer rows flat on
                # the faces and swallowed: as many points, two by one old one and an old rail with none, passed)
                kd = KDTree(len(bm.verts))
                for i, v in enumerate(bm.verts):
                    kd.insert(v.co, i)
                kd.balance()
                if any(kd.find(v.co)[2] > tol for v in ref):
                    return False
            return True

        # an end where another surface crosses the kept face (_tangle): Blender's own, joined and split round it —
        # Topo Pac-Man's put it back at one width on 5.2 and left a hole at the next (2026-11-29, his Cube)
        # An end buried in a wall (_buried_ends): Topo Pac-Man's, which rounds it (Blender's squeezes it to a point) — the
        # one it falls back on too (2026-11-29, his Cube with the bigger round past the middle one flattened)
        crossed = buried = False
        for o in self._objs:
            bm = bmesh.from_edit_mesh(o.obj.data)
            bm.verts.ensure_lookup_table()
            es = [bm.edges.get((bm.verts[a], bm.verts[b])) for a, b in o.pairs
                  if a < len(bm.verts) and b < len(bm.verts)]
            crossed = crossed or _crossing_ends(bm, es)
            buried = buried or _buried_ends(bm, es)
        for through in ((False,) if crossed and not buried else (True, False)):
            self._through = through
            self._apply(self._w0, self._n0, self._p0)
            if as_it_was():
                return through
        self._through = buried
        if len(self._objs) > 1 or any(o.others for o in self._objs):
            # neither puts it back as it was, and more than the picked bevel was made again with it (a strip of a box
            # bevelled all round: its corners came back made round the sharp edge, 6 points up to 40 % of the width
            # off; two bevels picked, at the active one's settings both): at the start values the mesh stays as it
            # was, so a click without a change changes nothing; the drag makes it from there. (One bevel alone that
            # can't come back exactly, a custom profile's: made again at once, as before)
            self._kept = (self._w0, self._n0, self._p0)
            self._applied = None
            self._apply(self._w0, self._n0, self._p0)
        return buried

    def _apply(self, width, segments, profile):
        key = (width, segments, profile, getattr(self, '_through', True))
        if key == getattr(self, '_applied', None):   # (a move that changes nothing makes nothing again: no flicker)
            _LIVE.update(clamp=bool(getattr(self, '_clamp', False)), mode=getattr(self, '_mode', 'WIDTH'))
            return
        self._applied = key
        _LIVE['applies'] = _LIVE.get('applies', 0) + 1
        if (width, segments, profile) == getattr(self, '_kept', None):
            # the start values where neither bevel puts it back as it was (_same_start): the mesh as it was
            for o in self._objs:
                _read_back(o.obj, o.orig)
                bmesh.update_edit_mesh(o.obj.data, loop_triangles=True, destructive=True)
            _LIVE.update(width=width, segments=segments, profile=profile, mode=getattr(self, '_mode', 'WIDTH'),
                         through=getattr(self, '_through', True), clamp=bool(getattr(self, '_clamp', False)))
            return
        meshes = []
        for o in self._objs:
            me = o.obj.data
            bm = _read_back(o.obj, o.sharp)   # (the mesh with them sharp)
            bm.verts.ensure_lookup_table()
            es = []
            for a, b in o.pairs:
                if a < len(bm.verts) and b < len(bm.verts):
                    e = bm.edges.get((bm.verts[a], bm.verts[b]))
                    if e is not None:
                        es.append(e)
            for seq in (bm.faces, bm.edges, bm.verts):
                for x in seq:
                    x.select = False
            for e in es:
                e.select_set(True)
            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
            meshes.append((o, me, bm, es))
        # through the topology in its way, as Topo Pac-Man (Ctrl+B) is (Ryuu, 2026-11-07: ReBevel's drag goes through
        # too); along the picked bevel only, no further; where it can't (3+ sharp edges at a corner ...) or starts the
        # bevel elsewhere than it was (_same_start), Blender's own, as before
        clamp = bool(getattr(self, '_clamp', False))
        if width > 1e-7 and getattr(self, '_through', True):
            from .topo_pacman import bevel_through
            before = [{tuple(round(c, 6) for c in v.co) for v in bm.verts} for _o, _me, bm, _es in meshes]
            r = bevel_through([o.obj for o, _me, _bm, _es in meshes], width, segments, min(max(profile, 0.0), 1.0),
                              full_edge=False)
            if r['why'] is None:
                for (o, me, _bm, _es), pre in zip(meshes, before):   # (a sliver it left loose at a crossing end)
                    bm = bmesh.from_edit_mesh(me)
                    if _drop_loose_new(bm, pre):
                        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
                for o, me, _bm, _es in meshes:   # the newer bevels over it back on top, as they were made
                    if o.layers:
                        bm = bmesh.from_edit_mesh(me)
                        _layers_back(bm, o.layers)
                        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
                _LIVE.update(width=width, segments=segments, profile=profile, mode=getattr(self, '_mode', 'WIDTH'),
                             through=True, clamp=clamp)
                return
        params = dict(self._fixed, offset=max(width, 0.0), segments=segments, profile=min(max(profile, 0.0), 1.0))
        for o, me, bm, es in meshes:
            for seq in (bm.faces, bm.edges, bm.verts):
                for x in seq:
                    x.select = False
            recs = _tangle(bm, es) if width > 1e-7 else []   # (an end another surface crosses: _untangle after)
            old = set(bm.verts) if recs else None
            new = _bevel(bm, es, params) if width > 1e-7 else []
            if recs:
                _untangle(bm, recs, width, old)
            for f in new:
                if not f.is_valid:
                    continue
                f.select = True
            if not new:
                for e in es:
                    e.select = True
            _layers_back(bm, o.layers)   # the newer bevels over it back on top, as they were made
            bm.select_flush_mode()
            bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        _LIVE.update(width=width, segments=segments, profile=profile, mode=getattr(self, '_mode', 'WIDTH'),
                     through=False, clamp=clamp)

    def _drop(self, restore):
        for o in getattr(self, '_objs', []):
            try:
                if restore and o.obj.name in bpy.data.objects and o.obj.mode == 'EDIT':
                    _read_back(o.obj, o.orig)
                    bmesh.update_edit_mesh(o.obj.data, loop_triangles=True, destructive=True)
            finally:
                o.orig.free()
                o.sharp.free()
        self._objs = []
        _select_mode_back(getattr(self, '_sel_mode', None))
        self._sel_mode = None

    def execute(self, context):
        if self.spread:
            from .spread import run
            return run(self, context)
        if self.nuke:
            return _nuke(self, context)
        if not self._begin(context):
            return {'CANCELLED'}
        self._apply(self.width or self._w0, self.segments or self._n0, self.profile if self.profile >= 0 else self._p0)
        self._drop(False)
        return {'FINISHED'}

    def invoke(self, context, event):
        if event.alt or self.spread:
            # Alt+click: the picked edges' points spread round their corner (spread.py; Ryuu, 2026-11-07: "you press
            # Alt-click on Rebevel, and it's going to ... move these verts around and spread them and fix them")
            self.spread = True
            from .spread import run
            return run(self, context)
        if event.ctrl or self.nuke:
            self.nuke = True
            return _nuke(self, context)
        if not self._begin(context):
            return {'CANCELLED'}
        self._width, self._segments, self._profile = self._w0, self._n0, self._p0
        self._raw = self._w0   # the mouse's width, which may run a little past the clamp (_drag_width)
        self._mode = 'WIDTH'
        self._c2, self._px = _pixel(context, self._objs)
        # left / right, right bigger, wherever the drag starts — as Ctrl+W's own drag (Ryuu, 2026-11-29: "the movement for
        # the bevel is left and right, not up and down ... Consistency": from the bevel out to the mouse, a Q menu click
        # above it made the drag up / down); left smaller right down to nothing (2026-11-07: "It just doesn't collapse
        # to the complete zero")
        from mathutils import Vector
        self._axis = Vector((1.0, 0.0))
        self._last = (event.mouse_region_x, event.mouse_region_y)
        self._show_shortcuts = _qui.key_panels_shown()
        self._apply(self._width, self._segments, self._profile)
        from . import ot
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        from . import ot
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            if event.type == 'MOUSEMOVE':
                from .topo_pacman import _drag_step
                step = _drag_step(self, event)
                if self._mode == 'PROFILE':
                    self._profile = min(max(self._profile + step / 300.0, 0.0), 1.0)
                else:
                    from .topo_pacman import _drag_width
                    px = self._px if self._px > 0.0 else max(self._w0, 1e-3) / 200.0
                    _drag_width(self, step, px, event.shift)   # (clamped: it sits still on the clamp)
                self._apply(self._width, self._segments, self._profile)
            elif event.value != 'PRESS':
                return {'RUNNING_MODAL'}
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                up = event.type == 'WHEELUPMOUSE'
                n = self._segments
                if event.ctrl:
                    # even segments only — every other loop of it can be picked to halve the bevel (Ryuu, 2026-11-07)
                    n = (n + 1 if n % 2 else n + 2) if up else max(2, n - 1 if n % 2 else n - 2)
                else:
                    n = n + 1 if up else max(1, n - 1)
                self._segments = min(100, n)
                self._apply(self._width, self._segments, self._profile)
            elif event.type == 'P' and event.ctrl:
                # Ctrl+P: the profile back as the round had it, the mouse on the width again — as if P had never been
                # pressed (Ryuu, 2026-11-30: "When you press P and adjust the profile and press Control P, it just snaps back to what it was originally and locks it there, like as if you never pressed P")
                self._profile = self._p0
                self._mode = 'WIDTH'
                _LIVE['mode'] = self._mode
                self._apply(self._width, self._segments, self._profile)
            elif event.type == 'P':
                self._mode = 'PROFILE'
                _LIVE['mode'] = self._mode
            elif event.type == 'A':
                self._mode = 'WIDTH'
                _LIVE['mode'] = self._mode
            elif event.type == 'R' or (event.type == 'ONE' and self._mode == 'PROFILE' and not (event.ctrl or event.alt)
                                       and not getattr(event, 'is_repeat', False)):
                # R, and 1 while P is on: the profile back to a round and the mouse back on the width, as in every
                # bevel (Ryuu, 2026-12-04: "you press P to adjust the profile, and you press either 1 or R ... to reset
                # that to our default value and stop adjusting profile"). Ctrl+P is still the profile it had
                self._profile = _ROUND
                if self._mode == 'PROFILE':
                    self._mode = 'WIDTH'
                    _LIVE['mode'] = self._mode
                self._apply(self._width, self._segments, self._profile)
            elif event.type == 'C':
                # from the width it's at now: what it ate stays eaten, it stops at the next topology past its rails
                self._clamp = not self._clamp
                self._clamp_w = self._limit(self._width) if self._clamp else None
                if self._clamp_w is not None:
                    self._width = min(self._width, self._clamp_w)
                self._raw = self._width
                self._apply(self._width, self._segments, self._profile)
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self.width, self.segments, self.profile = self._width, self._segments, self._profile
                ot._remove_hud_handler(self, context)
                self._drop(False)
                self.report({'INFO'}, F'ReBevel: {self._segments} segment{"s" if self._segments != 1 else ""}')
                return {'FINISHED'}
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                ot._remove_hud_handler(self, context)
                self._drop(True)   # as if ReBevel never ran: the bevel as it was
                return {'CANCELLED'}
        except Exception:
            ot._remove_hud_handler(self, context)
            self._drop(True)
            raise
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        from . import ot
        ot._remove_hud_handler(self, context)
        self._drop(True)

    def _draw_hud(self, context):
        from . import ot
        prof = self._mode == 'PROFILE'
        ot._draw_hud_box(context, [
            [('title', 'ReBevel'), ('Width', ot._length_str(context, self._width)), ('Segments', str(self._segments)),
             ('Profile', F'{self._profile:.2f}'), ('Clamp', 'on' if self._clamp else 'off')],
            [('Move mouse', 'profile' if prof else 'width'), ('Scroll', 'segments')]
            + ([('A', 'width'), ('Ctrl+P', 'profile as it was'), ('R / 1', 'reset the profile')] if prof
               else [('P', 'profile')])
            + [('Click', 'approve')]])
        ot._draw_shortcuts_box(context, 'REBEVEL', self._SHORTCUTS, self._show_shortcuts)


_CLASSES = (MESHWORKS_OT_unbevel, MESHWORKS_OT_rebevel)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
