'''Smart Inset (Ryuu, 2026-11-07: "we need inset, you know, like a smart inset. You know this unfuck tool from Mesh
Machine? We need kind of something like this, but we're going to build it in one tool. So when you inset, using inset
in Blender, it's not going to collapse the vertices. It's going to actually slide them and kind of arrange them"):
Edit Mode I, Blender's Inset Faces that never folds. His calls the same day: on pictures of three shapes (an n-gon with
close points, a face next to a bevel, a concave face) a corner stays round ("this is perfect"), and "if the edges
collide ... simply lock the movement like C for clamp so they can't flip"; then, of insetting across a dense bevel: "they
go into kind of collapse and flip themselves ... keeping them sort of sliding ... they're going to get narrow, obviously,
because it's a dense bevel, but they're not going to ... get fucked ... it doesn't matter how deep you go"; and "the
regular inset key should simply do what inset does, but in a slightly different way", B for Boundary kept ("when there
is a mirror, you press B").

How: Blender's own inset makes the faces (the same ring, the same options, its UVs), then the points it would fold are
put where they belong:
- A corner: the run of edges between two long straight ones (a rounded or chamfered corner: short edges, or points
  that turn gently; a long edge, or one next to a sharp turn, is no corner's). It shrinks toward where its two long
  edges meet as Blender's inset shrinks it, but never below half its size; past that it moves in as one piece, its
  points spaced as they were (flat loops; a bevel's round lands exactly where Blender puts it).
- A cap: a run of short edges that goes straight on along the surface (a bevel's end, its rows' ends): where a corner of
  the inset cuts into it the points slide along it, evenly closer together, instead of being run over.
- A line of edges running in from the outline (across a bevel's rows, a loop cut): its outline point slides along it,
  on the surface, and the points on it slide too, evenly closer together; a point on two such lines takes the middle
  of both.
- The lock: the inset stops at the first width where a face it makes or moves would fold over or cross itself (a
  narrow part, the far side): the drag sits there, as Topo Pac-Man's clamp does.
- O outset (the ring on the faces round the selection), I individual faces, B boundary (open edges inset or not), Ctrl
  depth: as Blender's own I. No faces selected: Blender's own I.
- Ctrl+Scroll (2026-11-08: "if you hold control and scroll your mouse, allow them to slide these verts of the inset ...
  the width of these"): every inner round corner bigger or smaller, all at once (four on a whole face, two with B on
  a mirrored half's).
- Q > Smart Inset (in the Edit Mode Q menu) runs the same; Ctrl+click with straight edges picked round corners (a
  collapsed inset's): their corners laid round, evenly, all at one width that Scroll sets ("You can adjust all of them
  at the same time ... the same width"; spread.py's corner_runs / corner_plan / corner_points); Alt+click an inset's
  face: resized, its walls even.
- The mouse: left / right, never up / down, wherever the drag starts, the I key's too (it ran toward the faces' middle,
  Blender's own way, till 2026-11-30: "everything should go left and right. There's no up and down"): left the face
  smaller (the inset wider), right bigger (2026-11-08: "adjusting the size is always left right. It's much more
  comfortable than up down").'''
import math

import bmesh
import bpy
from mathutils import Vector
from . import qui as _qui

_SHORT = 0.2                                  # an edge under this x its loop's longest may be a corner's or a cap's
_SHARP = math.radians(50.0)                   # a turn this sharp is a real corner: the edges either side are no run's
_FLOOR = 0.5                                  # a corner shrinks as Blender's inset shrinks it, down to this x its size
_PARALLEL = math.sin(math.radians(10.0))      # a run's two long edges nearer parallel than this: no corner
_FLAT = math.cos(math.radians(1.0))           # a loop's faces within this of each other: flat
_CAP_TURN = math.radians(15.0)                # a run turning less than this along the surface is a cap
_CAP_SAME = math.cos(math.radians(20.0))      # ... its points all sliding within this of one way
_RAIL_COS = 0.3                               # a line in from the outline at more than ~72 deg to the inset's way
                                              # carries its point at most 1 / 0.3 the width along it
_SQUEEZE = 0.02                               # rows slid closer than this share of their size: as deep as it goes
                                              # (the lock stops it there)
_CUT_TURN = math.radians(170.0)               # a cap's end turning more than this cuts in as if it turned this much
_ROUNDS_STEP = 1.1                            # Ctrl+Scroll: the inner rounds this much bigger / smaller a step
_ROUNDS_FINE = 1.01                           # ... with Shift
_ROUND_MIN = 0.02                             # a round never under this share of its corner's size


def _size(bm):
    return max(1e-3, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))


def _isect(p1, u1, p2, u2):
    '''Where two 2D lines (point, direction) meet; None if parallel.'''
    den = u1.x * u2.y - u1.y * u2.x
    if abs(den) < 1e-12:
        return None
    d = p2 - p1
    return p1 + u1 * ((d.x * u2.y - d.y * u2.x) / den)


def _left(u):
    return Vector((-u.y, u.x))


def _cum(pts):
    out = [0.0]
    for a, b in zip(pts, pts[1:]):
        out.append(out[-1] + (b - a).length)
    return out


def _point_at(pts, cum, s):
    '''The point at arc length s along the polyline pts (cum its arc lengths), held to its ends.'''
    if s <= 0.0:
        return pts[0].copy()
    if s >= cum[-1]:
        return pts[-1].copy()
    lo, hi = 0, len(cum) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if cum[m] <= s:
            lo = m
        else:
            hi = m
    seg = cum[hi] - cum[lo]
    u = (s - cum[lo]) / seg if seg > 0.0 else 0.0
    return pts[lo].lerp(pts[hi], u)


def _arc_of(pts, cum, p):
    '''(arc length, point) of the point on the polyline pts nearest p.'''
    best = (None, 0.0, pts[0])
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        ll = ab.length_squared
        u = 0.0 if ll <= 0.0 else min(1.0, max(0.0, (p - a).dot(ab) / ll))
        q = a + ab * u
        dd = (p - q).length_squared
        if best[0] is None or dd < best[0]:
            best = (dd, cum[i] + (cum[i + 1] - cum[i]) * u, q)
    return best[1], best[2]


# ---- the loops round the selection ----

def _outline(sel):
    '''The selection's outline: each loop a list of BMLoops round it, its selected face on the left of each (the face's
       own way round). A loop that can't be walked (faces turned against each other, a non-manifold edge) is left out.'''
    ss = set(sel)

    def out(l):
        return sum(1 for g in l.edge.link_faces if g in ss) == 1

    def nxt(l):
        lp = l.link_loop_next                     # from the edge's far end, in the same face
        for _ in range(64):
            if out(lp):
                return lp
            # across into the other selected face, on round the point
            r = next((x for x in lp.edge.link_loops if x is not lp and x.face in ss), None)
            if r is None or r.vert is lp.vert:
                return None
            lp = r.link_loop_next
        return None

    starts = [l for f in sel for l in f.loops if out(l)]
    loops, seen = [], set()
    for l0 in starts:
        if l0 in seen:
            continue
        seq, l, ok = [], l0, False
        for _ in range(len(starts) + 1):
            seq.append(l)
            seen.add(l)
            l = nxt(l)
            if l is None:
                break
            if l is l0:
                ok = True
                break
        if ok and len(seq) >= 3:
            loops.append(seq)
    return loops


class _Loop:
    '''One loop the inset runs along (all by index: the mesh is made again every drag step).
       vi / P: its points and where they are; fk: the selected face along each edge k (vi[k] -> vi[k+1]); open: edge k
       is open (no face past it); mv: per point, (face, corner) whose point is the one the inset moves (read after
       Blender's inset); o: where Blender's inset moves it per unit of width; frame / P2: the loop's plane and its
       points on it (flat loops); runs: its corners; caps: its caps (points, their arc lengths).'''
    __slots__ = ('vi', 'P', 'fk', 'open', 'mv', 'o', 'frame', 'P2', 'runs', 'caps')


class _Col:
    '''A line of edges in from the outline: vi / P its points from end a to end b, cum their arc lengths; a / b the loop
       point at each end ((loop, k)) or None (a point it stops at inside, held); fa / fb how far along it each end's
       point goes per unit of width.'''
    __slots__ = ('vi', 'P', 'cum', 'a', 'b', 'fa', 'fb')


def _corner_of(face, vert):
    for i, v in enumerate(face.verts):
        if v is vert:
            return i
    return None


def _runs(lp, skip):
    '''The loop's corners: runs of edges that aren't long straight ones, between two that are (see the module's
       notes), each (points, g, a, ua, na, b, ub, nb, Ta, Tb) in the loop's plane: g where the two long edges' lines
       meet, a / b a point on each, ua / ub their way along the loop, na / nb their way into the selection, Ta / Tb from g
       to the run's two ends. skip: points that are a cap's.'''
    P2, n = lp.P2, len(lp.P2)
    L, U = [], []
    for k in range(n):
        d = P2[(k + 1) % n] - P2[k]
        L.append(d.length)
        U.append(d.normalized() if d.length > 0.0 else Vector((0.0, 0.0)))
    if max(L) <= 0.0:
        return []
    turn = []
    for k in range(n):
        a, b = U[k - 1], U[k]
        turn.append(abs(math.atan2(a.x * b.y - a.y * b.x, a.dot(b))))
    lim = _SHORT * max(L)
    anchor = [L[k] >= lim or turn[k] >= _SHARP or turn[(k + 1) % n] >= _SHARP for k in range(n)]
    if all(anchor) or not any(anchor):
        return []
    k0 = anchor.index(True)
    runs = []
    k = 1
    while k <= n:
        e = (k0 + k) % n
        if anchor[e]:
            k += 1
            continue
        edges = []
        while not anchor[e] and len(edges) < n:
            edges.append(e)
            k += 1
            e = (k0 + k) % n
        ea, eb = (edges[0] - 1) % n, (edges[-1] + 1) % n
        pts = [(edges[0] + i) % n for i in range(len(edges) + 1)]
        ua, ub = U[ea], U[eb]
        if (abs(ua.x * ub.y - ua.y * ub.x) < _PARALLEL or any(lp.o[c] is None for c in pts)
                or any(c in skip for c in pts)):
            continue
        g = _isect(P2[ea], ua, P2[eb], ub)
        if g is None:
            continue
        Ta, Tb = P2[pts[0]] - g, P2[pts[-1]] - g
        # the long edges run into the corner and out of it (not a bump whose edges' lines meet behind it)
        if Ta.dot(ua) >= 0.0 or Tb.dot(ub) <= 0.0 or Ta.length_squared <= 0.0 or Tb.length_squared <= 0.0:
            continue
        runs.append((pts, g, P2[ea].copy(), ua, _left(ua), P2[eb].copy(), ub, _left(ub), Ta, Tb))
    return runs


def _caps(bm, lp):
    '''The loop's caps: runs of short edges between long ones that go straight on along the surface (their points'
       turns, in their faces' plane, add up to almost nothing) and slide one way as Blender insets (a bevel's end,
       across its rows), each (points, their arc lengths along the loop).'''
    n = len(lp.P)
    if n < 4:
        return []
    L = [(lp.P[(k + 1) % n] - lp.P[k]).length for k in range(n)]
    lim = _SHORT * max(L)
    long = [x >= lim for x in L]
    if all(long) or not any(long):
        return []
    bm.faces.ensure_lookup_table()
    turn = []
    for k in range(n):
        nk = bm.faces[lp.fk[k - 1]].normal + bm.faces[lp.fk[k]].normal
        a, b = lp.P[k] - lp.P[k - 1], lp.P[(k + 1) % n] - lp.P[k]
        if nk.length_squared <= 0.0:
            turn.append(math.pi)
            continue
        nk.normalize()
        a, b = a - nk * a.dot(nk), b - nk * b.dot(nk)
        if a.length_squared <= 0.0 or b.length_squared <= 0.0:
            turn.append(math.pi)
            continue
        turn.append(math.atan2(a.cross(b).dot(nk), a.dot(b)))
    caps = []
    k0 = long.index(True)
    k = 1
    while k <= n:
        e = (k0 + k) % n
        if long[e]:
            k += 1
            continue
        edges = []
        while not long[e] and len(edges) < n:
            edges.append(e)
            k += 1
            e = (k0 + k) % n
        pts = [(edges[0] + i) % n for i in range(len(edges) + 1)]
        inner = pts[1:-1]
        if not inner or any(lp.o[c] is None for c in pts):
            continue
        if abs(sum(turn[c] for c in inner)) > _CAP_TURN or any(abs(turn[c]) > _CAP_TURN for c in inner):
            continue
        o0 = lp.o[inner[0]].normalized()
        if any(lp.o[c].normalized().dot(o0) < _CAP_SAME for c in inner):
            continue
        # how far along it the inset's corner at each end cuts in, per unit of width: tan(half its turn), as even
        # offset puts a corner (a right angle: as far as the width; a smooth join: nothing; a turn inward: nothing)
        cut = [math.tan(min(max(t, 0.0), _CUT_TURN) * 0.5) for t in (turn[pts[0]], turn[pts[-1]])]
        caps.append((pts, _cum([lp.P[c] for c in pts]), cut))
    return caps


def _columns(bm, pl, ss, owner):
    '''The lines of edges in from the outline: from each outline point with one edge going in, on straight through
       4-way points of selected quads to the outline again (both ends then slide) or to a point it stops at (held).'''
    bm.verts.ensure_lookup_table()
    cols, done = [], set()
    for vi, (li, k) in owner.items():
        if vi in done:
            continue
        v = bm.verts[vi]
        inn = [e for e in v.link_edges if not e.hide and len(e.link_faces) == 2
               and all(f in ss for f in e.link_faces)]
        if len(inn) != 1:
            continue
        path, cur, edge, seen, end = [v], v, inn[0], {v}, None
        while True:
            w = edge.other_vert(cur)
            if w in seen:
                path = None
                break
            path.append(w)
            seen.add(w)
            if w.index in owner:
                end = owner[w.index]
                break
            if (len(w.link_edges) != 4 or len(w.link_faces) != 4
                    or any(len(f.verts) != 4 or f not in ss for f in w.link_faces)):
                break
            fe = set(edge.link_faces)
            nxt = [x for x in w.link_edges if x is not edge and not (set(x.link_faces) & fe)]
            if len(nxt) != 1:
                break
            cur, edge = w, nxt[0]
        if path is None or len(path) < 2:
            continue
        c = _Col()
        c.vi = [x.index for x in path]
        c.P = [x.co.copy() for x in path]
        c.cum = _cum(c.P)
        if c.cum[-1] <= 0.0:
            continue
        c.a, c.b = (li, k), end

        def factor(ref, p0, p1):
            if ref is None:
                return 1.0
            o = pl.loops[ref[0]].o[ref[1]]
            dvec = p1 - p0
            if o is None or dvec.length_squared <= 0.0:
                return 1.0
            return 1.0 / max(_RAIL_COS, o.normalized().dot(dvec.normalized()))
        c.fa = factor(c.a, c.P[0], c.P[1])
        c.fb = factor(c.b, c.P[-1], c.P[-2])
        if end is not None and sum(1 for e in path[-1].link_edges if not e.hide and len(e.link_faces) == 2
                                   and all(f in ss for f in e.link_faces)) != 1:
            # the far end is an inside corner two lines come in to (an L's, a hole's): Blender's point there is where
            # both edges' widths meet; slid along this one line it sat on the other edge's line or past it (one strip
            # of the ring pinched to nothing, on an uneven grid a fold from the first hair) - it stays Blender's
            # (debug 2026-12-04)
            c.fb = 0.0
        done.add(vi)
        if end is not None:
            done.add(path[-1].index)
        cols.append(c)
    return cols


class _Plan:
    '''One mesh's inset worked out before it's made: what it insets, its loops, the lines in from them, the points
       inside that slide (their places), the faces that must not fold.'''
    __slots__ = ('faces', 'loops', 'cols', 'inner', 'tests', 'outset', 'individual', 'boundary', 'size', 'rounds',
                 'resize')


def plan(bm, outset=False, individual=False, boundary=True, resize=False):
    '''bm's selected faces' inset worked out (the mesh is left as it is): a _Plan, or None with no faces selected.
       resize (Alt+click: an inset made before, its face's outline moved in or out, no new ring): the outline's own
       points move, its corners as an inset's; the faces round it (its walls) must not fold.'''
    sel = [f for f in bm.faces if f.select and not f.hide]
    if not sel:
        return None
    if individual or resize:
        outset = False
    if resize:
        individual = False
    bm.verts.index_update()
    bm.faces.index_update()
    bm.normal_update()
    pl = _Plan()
    pl.faces = [f.index for f in sel]
    pl.outset, pl.individual, pl.boundary, pl.resize = outset, individual, boundary, resize
    pl.size = _size(bm)
    pl.rounds = 1.0             # the inner rounds' size, as a share of what solve() makes them (Ctrl+Scroll)
    ss = set(sel)
    seqs = [list(f.loops) for f in sel] if individual else _outline(sel)
    loops = []
    for seq in seqs:
        lp = _Loop()
        lp.vi = [l.vert.index for l in seq]
        lp.P = [l.vert.co.copy() for l in seq]
        lp.fk = [l.face.index for l in seq]
        lp.open = [len(l.edge.link_faces) == 1 for l in seq]
        lp.mv = []
        n = len(seq)
        for k, l in enumerate(seq):
            if not outset:
                lp.mv.append((l.face.index, _corner_of(l.face, l.vert)))
                continue
            # outset: the point moves out into the faces round the selection, along edge k or the one before it
            mv = None
            for e in (l.edge, seq[k - 1].edge):
                g = next((x for x in e.link_faces if x not in ss), None)
                if g is not None:
                    mv = (g.index, _corner_of(g, l.vert))
                    break
            lp.mv.append(mv)
        lp.o = [None] * n
        lp.frame, lp.P2, lp.runs, lp.caps = None, None, [], []
        loops.append(lp)
    pl.loops = loops
    _offsets(bm, pl)
    owner, twice = {}, set()
    if not individual:
        for li, lp in enumerate(loops):
            for k, vi in enumerate(lp.vi):
                if vi in owner:
                    twice.add(vi)
                owner[vi] = (li, k)
        for vi in twice:
            del owner[vi]
    for lp in loops:
        _flat(bm, lp)
        if not (outset or resize):
            lp.caps = _caps(bm, lp)
        if lp.frame is not None:
            lp.runs = _runs(lp, {c for pts, _s, _c in lp.caps for c in pts})
    pl.cols = _columns(bm, pl, ss, owner) if not (individual or outset or resize) else []
    bm.verts.ensure_lookup_table()
    pl.inner = {vi: bm.verts[vi].co.copy() for c in pl.cols for vi in c.vi[1:-1]}
    pl.tests = _tests(bm, pl, ss, owner, twice)
    return pl


def _offsets(bm, pl):
    '''Where Blender's own inset moves each loop's points, per unit of width: its inset made on a copy at one width
       (Blender's offsets grow in step with the width).'''
    t = pl.size
    cp = bm.copy()
    try:
        cp.faces.ensure_lookup_table()
        fs = [cp.faces[i] for i in pl.faces]
        held = _hold(cp, pl)
        _inset(cp, fs, t, 0.0, pl.outset, pl.individual, pl.boundary, interpolate=False)
        for lp in pl.loops:
            for k, mv in enumerate(lp.mv):
                v = _moved(held, mv)
                if v is not None:
                    o = (v.co - lp.P[k]) / t
                    if o.length_squared > 0.0:
                        lp.o[k] = o
    finally:
        cp.free()


def _hold(bm, pl):
    '''The faces whose corners the inset moves, held as faces (Blender's inset keeps them and their corners' order, but
       not their place in the mesh's list).'''
    bm.faces.ensure_lookup_table()
    nf = len(bm.faces)
    return {mv[0]: bm.faces[mv[0]] for lp in pl.loops for mv in lp.mv if mv is not None and mv[0] < nf}


def _moved(held, mv):
    '''The point the inset moved for a loop's corner (after Blender's inset), or None.'''
    if mv is None or mv[1] is None:
        return None
    f = held.get(mv[0])
    if f is None or not f.is_valid or mv[1] >= len(f.verts):
        return None
    return f.verts[mv[1]]


def _flat(bm, lp):
    '''The loop's plane, if its faces lie in one.'''
    bm.faces.ensure_lookup_table()
    ns = [bm.faces[i].normal for i in lp.fk]
    n0 = ns[0]
    if n0.length_squared <= 0.0 or any(x.dot(n0) < _FLAT for x in ns):
        return
    n = sum(ns, Vector()).normalized()
    org = lp.P[0]
    tol = max(1e-6, max((p - org).length for p in lp.P) * 1e-4)
    if any(abs((p - org).dot(n)) > tol for p in lp.P):
        return
    if any(o is not None and abs(o.dot(n)) > 1e-4 * o.length for o in lp.o):
        return
    u = None
    for p in lp.P[1:]:
        d = (p - org) - n * (p - org).dot(n)
        if d.length > tol:
            u = d.normalized()
            break
    if u is None:
        return
    w = n.cross(u)
    lp.frame = (org.copy(), u, w, n)
    lp.P2 = [Vector(((p - org).dot(u), (p - org).dot(w))) for p in lp.P]


def _tests(bm, pl, ss, owner, twice):
    '''The faces the inset makes or moves, each (normal, points: ('P', where) / ('S', loop, k) / ('I', vertex)), that
       must keep their way round and not cross themselves; the ones that can't even at the start (already bad) left
       out.'''
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    tests = []
    for li, lp in enumerate([] if pl.resize else pl.loops):   # (a resize makes no ring: its walls are there already)
        n = len(lp.vi)
        for k in range(n):
            if lp.open[k] and not pl.boundary:
                continue                       # (Boundary off: no ring on an open edge)
            a, b = ('S', li, k), ('S', li, (k + 1) % n)
            pa, pb = ('P', lp.P[k]), ('P', lp.P[(k + 1) % n])
            if pl.outset:
                if lp.mv[k] is None:
                    continue
                ends = {lp.vi[k], lp.vi[(k + 1) % n]}
                e = next((x for x in bm.faces[lp.fk[k]].edges if {x.verts[0].index, x.verts[1].index} == ends), None)
                g = next((x for x in e.link_faces if x not in ss), None) if e is not None else None
                if g is None:
                    continue
                tests.append((g.normal.copy(), [pb, pa, a, b]))
            else:
                tests.append((bm.faces[lp.fk[k]].normal.copy(), [pa, pb, b, a]))
    if pl.individual:
        for li, lp in enumerate(pl.loops):
            f = bm.faces[lp.fk[0]]
            tests.append((f.normal.copy(), [('S', li, k) for k in range(len(lp.vi))]))
    else:
        faces = set()
        for vi in list(owner) + list(pl.inner):
            for f in bm.verts[vi].link_faces:
                if not f.hide and (pl.resize or (f in ss) != pl.outset):
                    faces.add(f)
        for f in faces:
            if any(v.index in twice for v in f.verts):
                continue
            items = []
            for v in f.verts:
                if v.index in owner:
                    items.append(('S',) + owner[v.index])
                elif v.index in pl.inner:
                    items.append(('I', v.index))
                else:
                    items.append(('P', v.co.copy()))
            tests.append((f.normal.copy(), items))
    # the ones already bad a hair in: never what stops it (a spike Blender's own inset flips at once, a bent face)
    d0 = pl.size * 1e-6
    _B, S, I, _sq = solve(pl, d0)
    return [t for t in tests if t[0].length_squared > 0.0 and not _bad_test(t, S, I, pl)]


# ---- where the points go ----

def solve(pl, d):
    '''(Blender's points round each loop, ours round each loop, ours inside {vertex: where}, squeezed: rows slid as
       close as they go) at width d.'''
    B = [[None if o is None else p + o * d for p, o in zip(lp.P, lp.o)] for lp in pl.loops]
    S = [list(b) for b in B]
    squeezed = False
    # lines in from the outline: each end's point slides along its line, on the surface
    for c in pl.cols:
        ta = d * c.fa if c.a is not None and S[c.a[0]][c.a[1]] is not None else 0.0
        tb = d * c.fb if c.b is not None and S[c.b[0]][c.b[1]] is not None else 0.0
        if ta + tb > c.cum[-1] * (1.0 - _SQUEEZE):
            squeezed = True
        if ta > 0.0:
            S[c.a[0]][c.a[1]] = _point_at(c.P, c.cum, ta)
        if tb > 0.0:
            S[c.b[0]][c.b[1]] = _point_at(c.P, c.cum, c.cum[-1] - tb)
    s_in = -d if pl.outset else d
    for li, lp in enumerate(pl.loops):
        # corners (flat loops): shrunk toward where their long edges meet, never below _FLOOR of their size
        if lp.frame is not None and lp.runs:
            org, u, w, _n = lp.frame
            for pts, g, a, ua, na, b, ub, nb, Ta, Tb in lp.runs:
                gi = _isect(a + na * s_in, ua, b + nb * s_in, ub)
                if gi is None:
                    continue
                fs = []
                for c, T in ((pts[0], Ta), (pts[-1], Tb)):
                    q = B[li][c] - org
                    fs.append((Vector((q.dot(u), q.dot(w))) - gi).dot(T) / T.length_squared)
                f = max(max(sum(fs) / len(fs), _FLOOR) * pl.rounds, _ROUND_MIN)
                for c in pts:
                    q = gi + (lp.P2[c] - g) * f
                    S[li][c] = org + u * q.x + w * q.y
        # caps: where a corner of the inset cuts into one, its points slide along it, evenly closer together
        for pts, s, cut in lp.caps:
            r0, rm = pts[0], pts[-1]
            C = [lp.P[r0] + lp.o[pts[1]] * d] + [S[li][c] for c in pts[1:-1]] + [lp.P[rm] + lp.o[pts[-2]] * d]
            cum = _cum(C)
            LC = cum[-1]
            if LC <= 0.0 or s[-1] <= 0.0:
                continue
            lam0, lamm = d * cut[0], d * cut[1]
            if lam0 + lamm > LC * (1.0 - _SQUEEZE):
                squeezed = True
                f = LC * (1.0 - _SQUEEZE) / (lam0 + lamm)
                lam0, lamm = lam0 * f, lamm * f
            for j, c in enumerate(pts):
                S[li][c] = _point_at(C, cum, lam0 + s[j] / s[-1] * (LC - lam0 - lamm))
    # the points inside on those lines: evenly along them between their ends (a point on two: the middle of both)
    acc = {}
    for c in pl.cols:
        if len(c.vi) < 3:
            continue
        pa = S[c.a[0]][c.a[1]] if c.a is not None else c.P[0]
        pb = S[c.b[0]][c.b[1]] if c.b is not None else c.P[-1]
        if pa is None or pb is None:
            continue
        a0, qa = _arc_of(c.P, c.cum, pa)
        a1, qb = _arc_of(c.P, c.cum, pb)
        da, db = pa - qa, pb - qb
        L = c.cum[-1]
        for j in range(1, len(c.vi) - 1):
            t = c.cum[j] / L
            p = _point_at(c.P, c.cum, a0 + t * (a1 - a0)) + da * (1.0 - t) + db * t
            e = acc.get(c.vi[j])
            if e is None:
                acc[c.vi[j]] = [p, 1]
            else:
                e[0] = e[0] + p
                e[1] += 1
    I = {vi: sm / n for vi, (sm, n) in acc.items()}
    return B, S, I, squeezed


def _crosses(a, b, c, d):
    '''Two 2D segments cross each other (not just touch).'''
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    den = rx * sy - ry * sx
    if den == 0.0:
        return False
    ex, ey = c[0] - a[0], c[1] - a[1]
    t = (ex * sy - ey * sx) / den
    u = (ex * ry - ey * rx) / den
    return 1e-9 < t < 1.0 - 1e-9 and 1e-9 < u < 1.0 - 1e-9


def _self_crossing(q, tol):
    '''A 2D polygon crosses itself (a uniform grid past a few dozen sides).'''
    k = len(q)
    segs = [(i, q[i], q[(i + 1) % k]) for i in range(k)
            if abs(q[i][0] - q[(i + 1) % k][0]) + abs(q[i][1] - q[(i + 1) % k][1]) > tol]
    m = len(segs)
    if m < 4:
        return False

    def apart(i, j):
        return (j - i) % k not in (1, k - 1)

    if m <= 40:
        for x in range(m):
            i, a, b = segs[x]
            for y in range(x + 2, m):
                j, c, d = segs[y]
                if apart(i, j) and _crosses(a, b, c, d):
                    return True
        return False
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    x0, y0 = min(xs), min(ys)
    nc = max(1, int(math.sqrt(m)))
    cell = max(max(xs) - x0, max(ys) - y0, 1e-12) / nc
    grid = {}
    for s in segs:
        _i, a, b = s
        for cx in range(int((min(a[0], b[0]) - x0) / cell), int((max(a[0], b[0]) - x0) / cell) + 1):
            for cy in range(int((min(a[1], b[1]) - y0) / cell), int((max(a[1], b[1]) - y0) / cell) + 1):
                grid.setdefault((cx, cy), []).append(s)
    seen = set()
    for ss in grid.values():
        for x in range(len(ss)):
            i, a, b = ss[x]
            for y in range(x + 1, len(ss)):
                j, c, d = ss[y]
                key = (i, j) if i < j else (j, i)
                if key in seen:
                    continue
                seen.add(key)
                if apart(i, j) and _crosses(a, b, c, d):
                    return True
    return False


def _bad_test(t, S, I, pl):
    '''A face the inset makes or moves (a _tests entry, with the loops' points S and the inside ones I) turned over or
       crossing itself.'''
    n, items = t
    pts = []
    for it in items:
        if it[0] == 'P':
            p = it[1]
        elif it[0] == 'S':
            p = S[it[1]][it[2]]
        else:
            p = I.get(it[1], pl.inner.get(it[1]))
        if p is None:
            return False
        pts.append(p)
    u = n.orthogonal().normalized()
    w = n.cross(u)
    q = [(p.dot(u), p.dot(w)) for p in pts]
    area = 0.0
    for i in range(len(q)):
        x1, y1 = q[i]
        x2, y2 = q[(i + 1) % len(q)]
        area += x1 * y2 - x2 * y1
    if area * 0.5 < -1e-12 * pl.size * pl.size:
        return True
    return _self_crossing(q, pl.size * 1e-9)


def folds(plans, d):
    '''Would the inset fold anything at width d (over all the meshes)?'''
    for pl in plans:
        _B, S, I, squeezed = solve(pl, d)
        if squeezed or any(_bad_test(t, S, I, pl) for t in pl.tests):
            return True
    return False


def lock_between(plans, a, b, steps=None):
    '''The last width going from a (known to fold nothing) toward b, either way, before something folds; None if
       nothing folds by b. Across a big jump a few widths on the way are tried first (a fast drag jumps over nothing;
       a mouse move's small step is tried once), then halved down to a hair.'''
    if not plans or b == a:
        return None
    size = max(pl.size for pl in plans)
    if steps is None:
        steps = 1 if abs(b - a) <= 0.05 * size else 4
    prev = a
    for i in range(1, steps + 1):
        t = a + (b - a) * i / steps
        if folds(plans, t):
            ok, bad = prev, t
            tol = max(size * 1e-7, abs(bad) * 1e-6)
            for _ in range(48):
                if abs(bad - ok) <= tol:
                    break
                m = (ok + bad) * 0.5
                if folds(plans, m):
                    bad = m
                else:
                    ok = m
            return ok
        prev = t
    return None


def lock_width(plans, lo, hi, steps=None):
    '''The lock (Ryuu, 2026-11-07: "lock the movement like C for clamp so they can't flip"): the widest the inset may go
       between lo (known to fold nothing) and hi before something folds, or None if nothing folds by hi.'''
    if hi <= lo:
        return None
    return lock_between(plans, lo, hi, steps)


# ---- making it ----

def _inset(bm, faces, d, depth, outset, individual, boundary=True, interpolate=True):
    if individual:
        return bmesh.ops.inset_individual(bm, faces=faces, thickness=d, depth=depth, use_even_offset=True,
                                          use_interpolate=interpolate, use_relative_offset=False)
    return bmesh.ops.inset_region(bm, faces=faces, thickness=d, depth=depth, use_even_offset=True,
                                  use_interpolate=interpolate, use_relative_offset=False, use_edge_rail=False,
                                  use_outset=outset, use_boundary=boundary)


def resize(bm, pl, d):
    '''Alt+click (Ryuu, 2026-11-08: "if you alt-click on it, it's going to resize the insert one more time ...
       proportionally to the size of the walls"): an inset made before, its face's outline moved d in (+) or out (-)
       along the way an inset would move it, evenly all round, its corners as an inset's; no new ring (its walls
       stretch or shrink). The mesh as it was planned.'''
    bm.verts.ensure_lookup_table()
    _B, S, _I, _sq = solve(pl, d)
    for li, lp in enumerate(pl.loops):
        for k, vi in enumerate(lp.vi):
            if S[li][k] is not None:
                bm.verts[vi].co = S[li][k]
    bm.normal_update()


def make(bm, pl, d, depth=0.0):
    '''pl's inset made in bm (the mesh as it was planned) at width d: Blender's own, then its points put where solve()
       puts them (Blender's depth kept). The faces inset stay selected, as Blender's I leaves them. Returns how many
       points were moved off Blender's.'''
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    fs = [bm.faces[i] for i in pl.faces]
    held = _hold(bm, pl)
    inside = {vi: bm.verts[vi] for vi in pl.inner}
    r = _inset(bm, fs, d, depth, pl.outset, pl.individual, pl.boundary)
    B, S, I, _sq = solve(pl, d)
    moved = 0
    for li, lp in enumerate(pl.loops):
        for k in range(len(lp.vi)):
            if S[li][k] is None or B[li][k] is None:
                continue
            delta = S[li][k] - B[li][k]
            if delta.length_squared <= 0.0:
                continue
            v = _moved(held, lp.mv[k])
            if v is not None:
                v.co += delta
                moved += 1
    for vi, p in I.items():
        v = inside.get(vi)
        if v is not None and v.is_valid:
            v.co += p - pl.inner[vi]
            moved += 1
    for f in r['faces']:
        f.select_set(False)
    for f in fs:
        f.select_set(True)
    bm.select_flush_mode()
    bm.normal_update()
    return moved


# ---- the drag ----

_LIVE = {}   # the drag as it goes: the event test reads it


class MESHWORKS_OT_smart_inset(bpy.types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: inset without folding.\n𝗖𝘁𝗿𝗹+𝗰𝗹𝗶𝗰𝗸: round the corners.\n𝗔𝗹𝘁+𝗰𝗹𝗶𝗰𝗸: resize an inset'''
    bl_idname = 'meshworks.smart_inset'
    bl_label = 'Smart Inset'
    bl_options = {'REGISTER', 'UNDO'}

    thickness: bpy.props.FloatProperty(name='Thickness', default=0.0, min=0.0, subtype='DISTANCE',
                                       options={'SKIP_SAVE'})
    depth: bpy.props.FloatProperty(name='Depth', default=0.0, subtype='DISTANCE', options={'SKIP_SAVE'})
    use_outset: bpy.props.BoolProperty(name='Outset', default=False, description='Grow the faces out instead')
    use_individual: bpy.props.BoolProperty(name='Individual', default=False, description='Each face on its own')
    use_boundary: bpy.props.BoolProperty(name='Boundary', default=True, description='Inset open edges too')
    rounds: bpy.props.FloatProperty(name='Rounds', default=1.0, min=0.05, max=8.0, options={'SKIP_SAVE'},
                                    description='Size of the inner rounds')
    # Ctrl+click in the Q menu: the picked straight edges' corners laid round at one width (the redo runs it again)
    corners: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    corner_width: bpy.props.FloatProperty(name='Round', options={'SKIP_SAVE'}, min=0.0, subtype='DISTANCE')
    # Alt+click in the Q menu: an inset made before, resized (its face's outline in + / out -)
    resize: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    resize_width: bpy.props.FloatProperty(name='Resize', options={'SKIP_SAVE'}, subtype='DISTANCE')

    _SHORTCUTS = [
        ('Mouse', 'Width'),
        ('Ctrl', 'Depth'),
        ('Ctrl+Scroll', 'Rounds'),
        ('O', 'Outset on / off'),
        ('I', 'Individual on / off'),
        ('B', 'Boundary on / off'),
        ('Shift', 'Slow'),
        ('H', 'Hide this panel'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]
    _CORNER_SHORTCUTS = [
        ('Mouse', 'Round width'),
        ('Scroll', 'Width steps'),
        ('Shift', 'Slow'),
        ('H', 'Hide this panel'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]
    _RESIZE_SHORTCUTS = [
        ('Mouse', 'Size'),
        ('Ctrl+Scroll', 'Rounds'),
        ('B', 'Boundary on / off'),
        ('Shift', 'Slow'),
        ('H', 'Hide this panel'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]

    def draw(self, context):
        '''The redo panel: only what this way of running it uses.'''
        col = self.layout.column()
        if self.corners:
            col.prop(self, 'corner_width')
        elif self.resize:
            col.prop(self, 'resize_width')
            col.prop(self, 'rounds')
            col.prop(self, 'use_boundary')
        else:
            for p in ('thickness', 'depth', 'rounds', 'use_outset', 'use_individual', 'use_boundary'):
                col.prop(self, p)

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'

    @staticmethod
    def _objs(context):
        return [o for o in context.objects_in_mode_unique_data if o.type == 'MESH' and o.library is None]

    def execute(self, context):
        if self.resize:
            plans = []
            for o in self._objs(context):
                pl = plan(bmesh.from_edit_mesh(o.data), boundary=self.use_boundary, resize=True)
                if pl is not None:
                    pl.rounds = self.rounds
                    plans.append((o, pl))
            if not plans:
                return {'CANCELLED'}
            d = self.resize_width
            lock = lock_between([pl for _o, pl in plans], 0.0, d)
            if lock is not None:
                d = lock
            for o, pl in plans:
                resize(bmesh.from_edit_mesh(o.data), pl, d)
                bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=False)
            return {'FINISHED'}
        if self.corners:
            live = self._corner_plans(context)
            if not live:
                return {'CANCELLED'}
            lim = min((x[3] for x in live if x[3] is not None), default=None)
            r = self.corner_width if lim is None else min(self.corner_width, lim)
            self._lay_corners(live, r)
            return {'FINISHED'}
        plans = []
        for o in self._objs(context):
            bm = bmesh.from_edit_mesh(o.data)
            pl = plan(bm, self.use_outset, self.use_individual, self.use_boundary)
            if pl is not None:
                pl.rounds = self.rounds
                plans.append((o, pl))
        if not plans:
            return {'CANCELLED'}
        d = self.thickness
        lock = lock_width([pl for _o, pl in plans], 0.0, d)
        if lock is not None:
            d = lock
        for o, pl in plans:
            bm = bmesh.from_edit_mesh(o.data)
            make(bm, pl, d, self.depth)
            bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)
        return {'FINISHED'}

    def invoke(self, context, event):
        from .topo_pacman import _pixel
        self._corner_mode = self._resize_mode = False
        if event.alt or self.resize:
            return self._resize_invoke(context, event)
        if event.ctrl or self.corners:
            return self._corners_invoke(context, event)
        objs = [o for o in self._objs(context) if any(f.select and not f.hide
                                                      for f in bmesh.from_edit_mesh(o.data).faces)]
        if not objs:
            if event.type == 'I':
                return {'PASS_THROUGH'}   # no faces: Blender's own I (the next item on the key)
            # a click (Q > Smart Inset shows for picked edges too, for Ctrl+click) says why (2026-11-19: it passed on,
            # and from the menu that did nothing and said nothing)
            self.report({'WARNING'}, 'Smart Inset: pick faces · Ctrl+click: round the corners')
            return {'CANCELLED'}
        self._outset, self._indiv, self._boundary = self.use_outset, self.use_individual, self.use_boundary
        if self._indiv:
            self._outset = False
        self._rounds = self.rounds
        self._ctrl_scrolled = False   # (Ctrl held for Ctrl+Scroll: the mouse moving meanwhile is no depth)
        self._live = []
        for o in objs:
            # the mesh as it was, synced into its own data (as Tab out would): every step builds from it and RMB puts
            # it back, shape keys too (Panel's _restore; the tool's edits stay in the edit mesh). A BMesh snapshot
            # bridged through a temp mesh dropped every shape key: 0.4 round 1.
            o.update_from_editmode()
            self._live.append([o, None, None])
        self._replan()
        self._c2, self._px = _pixel(context, objs)
        self._width, self._raw, self._depth = 0.0, 0.0, 0.0
        self._clamp = True                 # always: it never folds (Topo Pac-Man's _drag_width reads these)
        self._mode = 'WIDTH'
        # left / right, never up / down, wherever it starts (the I key or a Q menu click): left wider (the face smaller),
        # right back; Ctrl's depth right up, left in (Ryuu, 2026-11-08: "adjusting the size is always left right. It's
        # much more comfortable than up down"; 2026-11-30, the I key's drag had run toward the faces' middle, up / down
        # from above them: "everything should go left and right. There's no up and down")
        self._axis = Vector((1.0, 0.0))
        self._last = (event.mouse_region_x, event.mouse_region_y)
        self._show_shortcuts = _qui.key_panels_shown()
        self._applied = None
        _LIVE.clear()
        _LIVE['applies'] = 0
        self._apply(context)
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _restore(self):
        '''Each mesh back as it was at invoke, every element in its place and its shape keys kept: read back from the
           mesh's own data, synced at invoke (Panel's _restore; no bpy.data datablock, so the 0.3.8 undo fix holds).'''
        for o, _me, _pl in self._live:
            if o.name in bpy.data.objects and o.mode == 'EDIT':
                bm = bmesh.from_edit_mesh(o.data)
                mode = bm.select_mode   # (the mesh doesn't keep it: a clear left none)
                bm.clear()
                bm.from_mesh(o.data, use_shape_key=True, shape_key_index=max(o.active_shape_key_index, 0))
                bm.select_mode = mode
                bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)

    def _replan(self):
        '''Each mesh's inset worked out again from the mesh as it was (at the start, and when O, I or B changes it); the
           lock found again as the drag goes.'''
        self._restore()
        for item in self._live:
            item[2] = plan(bmesh.from_edit_mesh(item[0].data), self._outset, self._indiv, self._boundary)
            if item[2] is not None:
                item[2].rounds = self._rounds
        self._safe, self._clamp_w = 0.0, None
        self._applied = None

    def _plans(self):
        return [pl for _o, _me, pl in self._live if pl is not None]

    def _grow(self, step, px, slow):
        '''The width after a drag step; at the lock it sits still, as Topo Pac-Man's clamp (a few pixels short count
           as on it, the mouse may run on a little and wobble back).'''
        from .topo_pacman import _drag_width, _CLAMP_SLACK, _CLAMP_SNAP
        _drag_width(self, step, px, slow)
        if self._clamp_w is None and self._width > self._safe:
            lock = lock_width(self._plans(), self._safe, self._width)
            if lock is None:
                self._safe = self._width
            else:
                self._safe = self._clamp_w = lock
                unit = px * (0.1 if slow else 1.0)
                raw = self._raw
                self._raw = min(raw, lock + _CLAMP_SLACK * unit)
                self._width = lock if raw >= lock - _CLAMP_SNAP * unit else raw

    def _set_rounds(self, r):
        self._rounds = r
        for pl in self._plans():
            pl.rounds = r

    def _scroll_rounds(self, up, fine):
        '''Ctrl+Scroll (Ryuu, 2026-11-08: "if you hold control and scroll your mouse, allow them to slide these verts of
           the inset ... the width of these"): every inner round corner a step bigger or smaller, all at once; a step
           that would fold something at this width isn't taken.'''
        step = _ROUNDS_FINE if fine else _ROUNDS_STEP
        old = self._rounds
        new = min(max(old * step if up else old / step, 0.05), 8.0)
        if new == old:
            return
        self._set_rounds(new)
        if self._width > 1e-9 and folds(self._plans(), self._width):
            self._set_rounds(old)
            return
        # the lock may lie elsewhere now: found again from this width as the drag goes on
        self._safe, self._clamp_w = self._width, None

    def _apply(self, context):
        key = (self._width, self._depth, self._outset, self._indiv, self._boundary, self._rounds)
        if key != self._applied:   # (a move that changes nothing makes nothing again: no flicker)
            self._applied = key
            self._restore()
            if self._width > 1e-9 or abs(self._depth) > 1e-9:
                for o, _me, pl in self._live:
                    if pl is None:
                        continue
                    bm = bmesh.from_edit_mesh(o.data)
                    make(bm, pl, self._width, self._depth)
                    bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)
            _LIVE['applies'] = _LIVE.get('applies', 0) + 1
        _LIVE.update(width=self._width, depth=self._depth, outset=self._outset, individual=self._indiv,
                     boundary=self._boundary, rounds=self._rounds, lock=self._clamp_w,
                     locked=self._clamp_w is not None and self._width >= self._clamp_w, mode=self._mode)

    def _drop(self, restore):
        if restore:
            self._restore()
        self._live = []

    def _toggled(self, context):
        self._replan()
        self._grow(0.0, self._px if self._px > 0.0 else 1e-3, False)
        self._apply(context)

    def modal(self, context, event):
        from . import ot
        from .topo_pacman import _drag_step
        if self._corner_mode:
            return self._modal_corners(context, event)
        if self._resize_mode:
            return self._modal_resize(context, event)
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            if event.type == 'MOUSEMOVE':
                step = _drag_step(self, event)
                px = self._px if self._px > 0.0 else 1e-3
                self._mode = 'DEPTH' if event.ctrl else 'WIDTH'
                if event.ctrl:
                    if not self._ctrl_scrolled:
                        self._depth += step * px    # right: up, left: in
                else:
                    self._grow(-step, px, event.shift)   # left: wider (the face smaller), right: back
                self._apply(context)
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.ctrl and event.value == 'PRESS':
                self._ctrl_scrolled = True
                self._scroll_rounds(event.type == 'WHEELUPMOUSE', event.shift)
                self._apply(context)
            elif event.type in {'LEFT_CTRL', 'RIGHT_CTRL'}:
                self._mode = 'DEPTH' if event.value == 'PRESS' else 'WIDTH'
                if event.value == 'RELEASE':
                    self._ctrl_scrolled = False
                _LIVE['mode'] = self._mode
            elif event.value != 'PRESS' or event.is_repeat:   # (a held key flips nothing over and over)
                return {'RUNNING_MODAL'}
            elif event.type == 'O':
                self._outset = not self._outset
                if self._outset:
                    self._indiv = False
                self._toggled(context)
            elif event.type == 'I':
                self._indiv = not self._indiv
                if self._indiv:
                    self._outset = False
                self._toggled(context)
            elif event.type == 'B':
                self._boundary = not self._boundary
                self._toggled(context)
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self.thickness, self.depth = self._width, self._depth
                self.use_outset, self.use_individual, self.use_boundary = self._outset, self._indiv, self._boundary
                self.rounds = self._rounds
                ot._remove_hud_handler(self, context)
                nothing = self._width <= 1e-9 and abs(self._depth) <= 1e-9
                self._drop(nothing)
                return {'CANCELLED'} if nothing else {'FINISHED'}
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                ot._remove_hud_handler(self, context)
                self._drop(True)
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
        if self._corner_mode:
            self._corners_restore()
        elif self._resize_mode:
            self._resize_restore()
        else:
            self._drop(True)

    # ---- Alt+click: an inset made before, resized ----

    def _resize_plans(self, context):
        '''[[object, plan, {outline point: where it was}]] for each edit mesh with faces picked.'''
        live = []
        for o in self._objs(context):
            bm = bmesh.from_edit_mesh(o.data)
            pl = plan(bm, boundary=self._boundary, resize=True)
            if pl is None:
                continue
            pl.rounds = self._rounds
            bm.verts.ensure_lookup_table()
            was = {vi: bm.verts[vi].co.copy() for lp in pl.loops for vi in lp.vi}
            live.append([o, pl, was])
        return live

    def _resize_restore(self):
        for o, _pl, was in getattr(self, '_rlive', []):
            if o.name in bpy.data.objects and o.mode == 'EDIT':
                bm = bmesh.from_edit_mesh(o.data)
                bm.verts.ensure_lookup_table()
                for vi, p in was.items():
                    bm.verts[vi].co = p
                bm.normal_update()
                bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=False)

    def _resize_apply(self):
        self._resize_restore()
        for o, pl, _was in self._rlive:
            bm = bmesh.from_edit_mesh(o.data)
            resize(bm, pl, self._size_d)
            bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=False)
        _LIVE.update(resize=self._size_d, rounds=self._rounds, boundary=self._boundary,
                     lock_in=self._cap_in, lock_out=self._cap_out)

    def _resize_reset_locks(self):
        self._safe_in = self._safe_out = 0.0
        self._cap_in = self._cap_out = None

    def _resize_to(self, d):
        '''The size after a drag step, held where the face or its walls would fold (either way).'''
        plans = [pl for _o, pl, _w in self._rlive]
        if d > self._safe_in and self._cap_in is None:
            lk = lock_between(plans, self._safe_in, d)
            if lk is None:
                self._safe_in = d
            else:
                self._cap_in = self._safe_in = lk
        if d < self._safe_out and self._cap_out is None:
            lk = lock_between(plans, self._safe_out, d)
            if lk is None:
                self._safe_out = d
            else:
                self._cap_out = self._safe_out = lk
        if self._cap_in is not None:
            d = min(d, self._cap_in)
        if self._cap_out is not None:
            d = max(d, self._cap_out)
        return d

    def _resize_invoke(self, context, event):
        '''Ryuu, 2026-11-08: "an option that would allow me to kind of resize that insert inside of it ... if you
           alt-click on it, it's going to resize the insert one more time ... proportionally to the size of the walls"
           (scaling it made its walls uneven). The mouse right: bigger, its walls thinner; left: smaller, wherever the
           click was ("left is smaller, right is bigger ... It has to be the same as in Blender"). Open edges stay put
           to start (B: a mirrored half's line).'''
        from .topo_pacman import _pixel
        self._boundary = False
        self._rounds = self.rounds
        self._rlive = self._resize_plans(context)
        if not self._rlive:
            self.report({'WARNING'}, 'Smart Inset: pick the inset face to resize')
            return {'CANCELLED'}
        self._c2, self._px = _pixel(context, [x[0] for x in self._rlive])
        self._axis = Vector((1.0, 0.0))   # left / right, never up / down
        self._last = (event.mouse_region_x, event.mouse_region_y)
        self._size_d = self._raw_d = 0.0
        self._resize_reset_locks()
        self._resize_mode = True
        self._ctrl_scrolled = False
        self._show_shortcuts = _qui.key_panels_shown()
        _LIVE.clear()
        self._resize_apply()
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _modal_resize(self, context, event):
        from . import ot
        from .topo_pacman import _drag_step
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            if event.type == 'MOUSEMOVE':
                step = _drag_step(self, event)
                if not (event.ctrl and self._ctrl_scrolled):
                    px = self._px if self._px > 0.0 else 1e-3
                    # left: smaller (in, +), right: bigger (-)
                    self._raw_d -= step * px
                    self._size_d = self._resize_to(self._raw_d)
                    self._resize_apply()
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.ctrl and event.value == 'PRESS':
                self._ctrl_scrolled = True
                step = _ROUNDS_FINE if event.shift else _ROUNDS_STEP
                old = self._rounds
                new = min(max(old * step if event.type == 'WHEELUPMOUSE' else old / step, 0.05), 8.0)
                plans = [pl for _o, pl, _w in self._rlive]
                for pl in plans:
                    pl.rounds = new
                if folds(plans, self._size_d):
                    for pl in plans:
                        pl.rounds = old
                else:
                    self._rounds = new
                    self._resize_reset_locks()
                    self._safe_in = max(self._size_d, 0.0)
                    self._safe_out = min(self._size_d, 0.0)
                self._resize_apply()
            elif event.type in {'LEFT_CTRL', 'RIGHT_CTRL'}:
                if event.value == 'RELEASE':
                    self._ctrl_scrolled = False
            elif event.value != 'PRESS' or event.is_repeat:
                return {'RUNNING_MODAL'}
            elif event.type == 'B':
                self._boundary = not self._boundary
                self._resize_restore()
                self._rlive = self._resize_plans(context) or self._rlive
                self._resize_reset_locks()
                self._size_d = self._resize_to(self._raw_d)
                self._resize_apply()
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self.resize, self.resize_width = True, self._size_d
                self.rounds, self.use_boundary = self._rounds, self._boundary
                ot._remove_hud_handler(self, context)
                return {'FINISHED'} if abs(self._size_d) > 1e-9 or self._rounds != 1.0 else {'CANCELLED'}
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                ot._remove_hud_handler(self, context)
                self._resize_restore()
                return {'CANCELLED'}
        except Exception:
            ot._remove_hud_handler(self, context)
            self._resize_restore()
            raise
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    # ---- Ctrl+click: the picked straight edges' corners at one width ----

    def _corner_plans(self, context):
        '''[[object, corners, {inner vertex: where it was}, limit, {face touching them: the normal of the face its corner
           lies on}]] from each edit mesh's picked straight edges (spread.corner_runs), the meshes with none left out.
           (A collapsed inset's faces may face the wrong way already: they're judged by the face the corner's on.)'''
        from . import spread as sp
        live = []
        for o in self._objs(context):
            bm = bmesh.from_edit_mesh(o.data)
            bm.verts.index_update()
            bm.faces.index_update()
            bm.verts.ensure_lookup_table()
            bm.normal_update()
            tiny = _size(bm) * 1e-7
            cs, normals = [], {}
            for run, n in sp.corner_runs(bm):
                c = sp.corner_plan(run, tiny)
                if c is None:
                    continue
                cs.append(c)
                for vi in c.inner:
                    for f in bm.verts[vi].link_faces:
                        normals.setdefault(f.index, n)
            if not cs:
                continue
            was = {vi: bm.verts[vi].co.copy() for c in cs for vi in c.inner}
            pos = {vi: bm.verts[vi].co.copy() for c in cs for vi in (c.ea[0], c.eb[0])}
            live.append([o, cs, was, sp.corner_limit(cs, pos), normals])
        return live

    def _lay_corners(self, live, r):
        '''Every picked corner laid round at radius r; how many faces round them then face the wrong way or cross
           themselves.'''
        from . import spread as sp
        bad = 0
        for o, cs, _was, _lim, normals in live:
            bm = bmesh.from_edit_mesh(o.data)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            for c in cs:
                for vi, p in zip(c.inner, sp.corner_points(c, r)):
                    bm.verts[vi].co = p
            for fi, n0 in normals.items():
                f = bm.faces[fi]
                f.normal_update()
                u = n0.orthogonal().normalized()
                w = n0.cross(u)
                if f.normal.dot(n0) < 0.0 or _self_crossing([(v.co.dot(u), v.co.dot(w)) for v in f.verts], 1e-9):
                    bad += 1
            bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=False)
        return bad

    def _corners_restore(self):
        for o, _cs, was, _lim, _n in getattr(self, '_clive', []):
            if o.name in bpy.data.objects and o.mode == 'EDIT':
                bm = bmesh.from_edit_mesh(o.data)
                bm.verts.ensure_lookup_table()
                for vi, p in was.items():
                    bm.verts[vi].co = p
                bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=False)

    def _corners_invoke(self, context, event):
        '''Ryuu, 2026-11-08: "if you go into click on these two edges, and Control click, you can scroll your mouse up
           and down to adjust them. You can adjust all of them at the same time ... the same width". The mouse sets the
           width too: right wider, left tighter, wherever the click was ("adjusting the size is always left right").'''
        from .topo_pacman import _pixel
        self._clive = self._corner_plans(context)
        if not self._clive:
            self.report({'WARNING'}, 'Smart Inset: pick the edges round the corners')
            return {'CANCELLED'}
        self._c2, self._px = _pixel(context, [x[0] for x in self._clive])
        self._axis = Vector((1.0, 0.0))   # left / right, never up / down
        self._last = (event.mouse_region_x, event.mouse_region_y)
        radii = [c.r for x in self._clive for c in x[1]]
        lims = [x[3] for x in self._clive if x[3] is not None]
        self._rmax = min(lims) if lims else max(radii) * 4.0
        self._rmin = max(1e-6, min(radii) * 0.02)
        self._radius = min(max(sum(radii) / len(radii), self._rmin), self._rmax)
        self._corner_mode = True
        self._show_shortcuts = _qui.key_panels_shown()
        _LIVE.clear()
        self._folded = self._lay_corners(self._clive, self._radius)
        _LIVE.update(corners=sum(len(x[1]) for x in self._clive), radius=self._radius, rmax=self._rmax,
                     folded=self._folded)
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _corner_width(self, new):
        '''Every picked corner at radius new (held to its limits); a width that folds more faces round them than are
           folded now isn't taken.'''
        old = self._radius
        new = min(max(new, self._rmin), self._rmax)
        if new != old:
            n = self._lay_corners(self._clive, new)
            if n > self._folded:
                self._lay_corners(self._clive, old)
            else:
                self._radius, self._folded = new, n
        _LIVE.update(radius=self._radius, folded=self._folded)

    def _modal_corners(self, context, event):
        from . import ot
        from .topo_pacman import _drag_step
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            if event.type == 'MOUSEMOVE':
                px = self._px if self._px > 0.0 else max(self._radius, 1e-3) / 200.0
                self._corner_width(self._radius + _drag_step(self, event) * px)   # right: wider, left: tighter
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.value == 'PRESS':
                step = _ROUNDS_FINE if event.shift else _ROUNDS_STEP
                up = event.type == 'WHEELUPMOUSE'
                self._corner_width(self._radius * step if up else self._radius / step)
            elif event.value != 'PRESS' or event.is_repeat:
                return {'RUNNING_MODAL'}
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self.corners, self.corner_width = True, self._radius
                ot._remove_hud_handler(self, context)
                return {'FINISHED'}
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                ot._remove_hud_handler(self, context)
                self._corners_restore()
                return {'CANCELLED'}
        except Exception:
            ot._remove_hud_handler(self, context)
            self._corners_restore()
            raise
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _draw_hud(self, context):
        from . import ot
        size = lambda v: ot._length_str(context, v)
        on = lambda x: 'on' if x else 'off'
        rounds = ('Rounds', F'{round(self._rounds * 100)}%')
        if self._corner_mode:
            n = sum(len(x[1]) for x in self._clive)
            ot._draw_hud_box(context, [[('title', 'Smart Inset'), ('Round', size(self._radius)), ('Corners', str(n))],
                                       [('Move mouse', 'round width'), ('Scroll', 'width steps'),
                                        ('Click', 'approve')]])
            ot._draw_shortcuts_box(context, 'SMART INSET', self._CORNER_SHORTCUTS, self._show_shortcuts)
            return
        if self._resize_mode:
            way = 'Bigger' if self._size_d < -1e-9 else ('Smaller' if self._size_d > 1e-9 else 'Size')
            held = (self._cap_in is not None and self._size_d >= self._cap_in) or \
                   (self._cap_out is not None and self._size_d <= self._cap_out)
            ot._draw_hud_box(context, [
                [('title', 'Smart Inset'), (way, size(abs(self._size_d)) + (', locked' if held else '')), rounds,
                 ('Boundary', on(self._boundary))],
                [('Move mouse', 'size'), ('Ctrl+Scroll', 'rounds'), ('B', 'boundary'), ('Click', 'approve')]])
            ot._draw_shortcuts_box(context, 'SMART INSET', self._RESIZE_SHORTCUTS, self._show_shortcuts)
            return
        locked = self._clamp_w is not None and self._width >= self._clamp_w
        acts = ([('Move mouse', 'depth'), ('Click', 'approve')] if self._mode == 'DEPTH'
                else [('Move mouse', 'width'), ('Ctrl', 'depth'), ('Click', 'approve')])
        ot._draw_hud_box(context, [
            [('title', 'Smart Inset'), ('Width', size(self._width) + (', locked' if locked else '')),
             ('Depth', size(self._depth)), rounds],
            [('Outset', on(self._outset)), ('Individual', on(self._indiv)), ('Boundary', on(self._boundary))],
            acts])
        ot._draw_shortcuts_box(context, 'SMART INSET', self._SHORTCUTS, self._show_shortcuts)


_CLASSES = (MESHWORKS_OT_smart_inset,)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
