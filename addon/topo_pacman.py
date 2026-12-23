'''Topo Pac-Man (his name, 2026-11-07: "let's work on the ... topology eating. We're gonna call it Topo Pac-Man"):
Edit Mode Ctrl+B, a bevel that eats through the topology in its way (Ryuu, 2026-11-07: "Control-B should allow you to
actually go through other topology. So even if there is a topology in a way, and normally bevel in Blender would stop,
Control-B would actually allow you to go through that topology ... just like in the bevel in nSolve"). His calls, the
same day: it is Ctrl+B in Edit Mode (Blender's own stays in Edge > Bevel Edges), it makes real geometry, and ReBevel's
drag uses it too.

How: along each chain of selected edges a cutter is swept. Its inner side is the bevel's own profile: the rails at the
width on each face, Blender's superellipse between them, evenly spaced as Blender spaces it. Its outer side sits a
little off the faces. Blender's Exact boolean takes it out of the mesh (a concave edge gets a filler, added instead).
So loops, cut lines and Bool Anchor lines in its way are cut through rather than stopping it; where nothing is in the
way it lands where Blender's own bevel does (the same points, the same faces).
- The rails sit a hair off the faces (outside on a cut, inside on a fill), so the boolean crosses each face cleanly
  where the profile meets it: never a face lying on another.
- A ring of the cutter at every chain vertex: mitred where the chain bends; on a straight run it carries the loop cuts
  that cross the edge on across the bevel (quads, not n-gons).
- Full Edge (E, on by default as nSolve's Expand): the chain runs on along its straight line through the edges that
  split it (loop cuts, anchor lines) to where the surface turns.
- Past an end where the surface stops there (a box's corner, a notch) the cutter runs out through the end face, but
  only halfway to whatever comes next on its line: the bevel stays on the edges picked (2026-11-29). Where something
  is in its way at once (a wall, or the back of a notch shallower than the bevel is wide) it stops flat there, and the
  pieces its end leaves on that face are joined into it. At an end on an open edge (a half model's mirror line) the
  face its end leaves there is deleted.
- Blender's edit-mode Exact turns some of the new faces inward: they are turned the way the faces round them go.
- 3+ selected edges meeting at a point (a cube's corner), convex and concave edges in one chain, a flat or an open edge:
  Blender's own bevel instead, started by Smart Bevel (2026-11-19: passing the key on did nothing on Ctrl+W or from
  the Q menu).'''
import math
from collections import deque

import bmesh
import bpy
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree
from . import qui as _qui

_TAG = '.mw_pacman_new'                      # the new faces, while the bevel is made (a hidden face layer, removed)
_ROW = '.mw_pacman_side'                     # ... the side mark each row of the profile takes, + 1 (0: none; removed)
_OLD = '.mw_pacman_old'                      # ... 1 on the mesh's own points, 0 on the bevel's (a hidden point layer, removed)
_COS_LINE = math.cos(math.radians(0.5))     # Full Edge: the next edge runs on within this of the chain's line
_COS_PLANE = math.cos(math.radians(1.0))    # ... and its two faces lie within this of the chain's two
_FLAT = math.radians(1.0)                   # an edge bent less than this has nothing to bevel
_OUT = 0.1                                  # the cutter's outer side: this many widths off the faces
_RUN_OUT = 3.0                              # past an end where the surface stops: at most this many (width + outer) on

_WHY = {
    'corner': 'Smart Bevel: 3+ edges meet at a point, Blender\'s own bevel',
    'mixed': 'Smart Bevel: convex and concave edges in one run, Blender\'s own bevel',
    'flat': 'Smart Bevel: a flat or open edge, Blender\'s own bevel',
}


_SE_CACHE = {}   # (segments, profile): the points (superellipse)


def superellipse(n, profile):
    '''_superellipse's points, kept: a drag of the width or the segments keeps the profile, and the even chords cost
       a few ms a call past a handful of segments (9 ms at 12, 35 ms at 48; a circle and a square cost nothing).'''
    key = (n, profile)
    hit = _SE_CACHE.get(key)
    if hit is None:
        if len(_SE_CACHE) > 256:
            _SE_CACHE.clear()
        hit = _SE_CACHE[key] = tuple(_superellipse(n, profile))
    return list(hit)


def _superellipse(n, profile):
    '''n + 1 points (x, y) from (1, 0) to (0, 1) on x^r + y^r = 1, spaced as Blender's own bevel spaces them (0.5 a
       circle, 0.25 straight, 1 square): every chord between neighbours the same length (bmesh_bevel.cc,
       find_even_superellipse_chords), a profile of 0.95 or more Blender's square. Spaced evenly along the curve
       instead (until 2026-12-04), a profile other than 0.5 landed off Blender's points (3 segments at 0.7: 1.3 % of the
       width; at 1.0 every point on one side and a slant to the other), so ReBevel read Smart Bevel's rounds as another
       profile, and ReBevel after ReBevel crept away from it.'''
    if n <= 1:
        return [(1.0, 0.0), (0.0, 1.0)]
    half, odd = n // 2, n % 2 == 1
    if profile >= 0.95:
        # Blender's square: up side A to the corner (1, 1) and along to (0, 1), the chords even; an odd count cuts the
        # corner with one chord as long as the others
        step = 1.0 / (half + math.sqrt(0.5)) if odd else 1.0 / half
        a = [(1.0, i * step) for i in range(half + 1)]
        out = a + [(y, x) for x, y in reversed(a if odd else a[:-1])]
        out[0], out[-1] = (1.0, 0.0), (0.0, 1.0)
        return out
    p = min(max(profile, 1e-6), 1.0 - 1e-6)
    r = -2.0 * math.log(2.0) / math.log(p)
    if abs(r - 2.0) < 1e-4:   # a circle: even angles
        return [(math.cos(0.5 * math.pi * i / n), math.sin(0.5 * math.pi * i / n)) for i in range(n + 1)]
    if abs(r - 1.0) < 1e-4:   # straight
        return [(1.0 - i / n, i / n) for i in range(n + 1)]

    def at(t):   # the curve by an angle-like parameter, 0 .. pi / 2
        c, s = math.cos(t), math.sin(t)
        return (c ** (2.0 / r) if c > 0.0 else 0.0, s ** (2.0 / r) if s > 0.0 else 0.0)

    def chord_end(t0, d):   # the point past t0's that is d from it (None: the curve ends first)
        p0 = at(t0)
        lo, hi = t0, 0.5 * math.pi
        if math.dist(p0, at(hi)) < d:
            return None
        for _i in range(60):
            mid = 0.5 * (lo + hi)
            if math.dist(p0, at(mid)) < d:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def too_long(d):   # half the chords from (1, 0): past the middle (x = y), or an odd count's middle chord short
        t = 0.0
        for _i in range(half):
            t = chord_end(t, d)
            if t is None or t > 0.25 * math.pi:
                return True
        x, y = at(t)
        return math.sqrt(2.0) * (x - y) < d if odd else t > 0.25 * math.pi

    lo, hi = 0.0, math.sqrt(2.0)
    for _i in range(64):
        mid = 0.5 * (lo + hi)
        if too_long(mid):
            hi = mid
        else:
            lo = mid
    d, t, first = 0.5 * (lo + hi), 0.0, [(1.0, 0.0)]
    for _i in range(half):
        t = chord_end(t, d)
        first.append(at(t))
    if odd:
        out = first + [(y, x) for x, y in reversed(first)]
    else:
        m = 0.5 ** (1.0 / r)
        out = first[:-1] + [(m, m)] + [(y, x) for x, y in reversed(first[:-1])]
    out[0], out[-1] = (1.0, 0.0), (0.0, 1.0)
    return out


class _Frame:
    '''A chain edge walked a -> b: its direction, the face on its left (the one whose loop runs a -> b) and on its
       right, each face's normal and the way into it from the edge, and whether it bends out (convex); fm: the one
       Blender's bevel dresses an odd middle row from (its loop runs the edge's second point to its first).'''
    __slots__ = ('d', 'nl', 'tl', 'nr', 'tr', 'convex', 'fl', 'fr', 'fm')


def _frame(a, b):
    e = next((x for x in a.link_edges if x.other_vert(a) is b), None)
    if e is None or len(e.link_faces) != 2:
        return None
    d = b.co - a.co
    if d.length < 1e-12:
        return None
    d.normalize()
    fl = next((lp.face for lp in e.link_loops if lp.vert is a), None)
    if fl is None:
        return None
    fr = e.link_faces[1] if e.link_faces[0] is fl else e.link_faces[0]
    ang = e.calc_face_angle_signed(0.0)
    if abs(ang) < _FLAT:
        return None
    f = _Frame()
    f.fl, f.fr = fl, fr
    f.fm = fl if a is e.verts[1] else fr
    f.d, f.nl, f.nr = d, fl.normal.copy(), fr.normal.copy()
    f.tl = f.nl.cross(d).normalized()
    f.tr = d.cross(f.nr).normalized()
    f.convex = ang > 0.0
    return f


def _chains(edges):
    '''[(verts, closed)] of the edges joined end to end, None where 3+ of them meet at a vertex.'''
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    if any(len(es) > 2 for es in adj.values()):
        return None
    seen, out = set(), []

    def walk(v0, e0):
        verts, cur, e = [v0], v0, e0
        while e is not None and e not in seen:
            seen.add(e)
            cur = e.other_vert(cur)
            if cur is v0:
                return verts, True
            verts.append(cur)
            nxt = [x for x in adj[cur] if x not in seen]
            e = nxt[0] if nxt else None
        return verts, False

    for v, es in adj.items():
        if len(es) == 1 and es[0] not in seen:
            out.append(walk(v, es[0]))
    for e in edges:
        if e not in seen:
            out.append(walk(e.verts[0], e))
    return out


def _run_on(v, prev, fr, taken):
    '''Full Edge: the edges carrying a chain on past its end v, straight along its line with the same two faces.'''
    out = []
    cur, f = v, fr
    while True:
        nxt = None
        for e in cur.link_edges:
            if e in taken or e.hide:
                continue
            w = e.other_vert(cur)
            if w is prev:
                continue
            g = _frame(cur, w)
            if (g is None or g.d.dot(f.d) < _COS_LINE or g.nl.dot(f.nl) < _COS_PLANE
                    or g.nr.dot(f.nr) < _COS_PLANE):
                continue
            nxt = (e, w, g)
            break
        if nxt is None:
            return out
        e, w, g = nxt
        out.append(e)
        taken.add(e)
        if any(x in taken for x in w.link_edges if x is not e):
            return out          # another selected chain starts here: they join
        prev, cur, f = cur, w, g


def _section(f, w, prof, eps, out):
    '''The cutter's cross-section round a point of the edge, as vectors from it: the profile from the left face's rail
       to the right one's (each a hair off its face, on the cutter's side), then out past the right rail, the corner
       and the left rail.'''
    s = 1.0 if f.convex else -1.0
    A, B = f.tl * w, f.tr * w
    O = A + B
    pts = [O + (A - O) * x + (B - O) * y for x, y in prof]
    # each rail a hair off its face along the profile's first chord carried on past it, so the cut crosses the face on
    # the rail itself: lifted straight off the face, the chord crossed it where it dips a hair under, short of the rail
    # by eps / (eps + its dip) of the chord (2026-12-04: profile 0.8 at 6 segments, 2 % of the width narrow, and each
    # ReBevel read it narrower again). Lifted straight as before where that's 5 eps or less (a round's 3 segments at
    # 0.5: 3.7 eps — carried on there, the cutter's cap on a half model's open mirror line came out of Exact kept
    # whole: bg_smart_bevel_seam_fin's a), or where the chord dips less than eps (a high profile's near-flat outer row:
    # carried on, it would run out past the next row's width)
    for i, j, n in ((0, 1, f.nl), (-1, -2, f.nr)):
        v = pts[j] - pts[i]
        dip = -s * v.dot(n)
        if dip >= eps and (v - n * v.dot(n)).length * eps / (eps + dip) > 5.0 * eps:
            pts[i] = pts[i] - v * (eps / dip)
        else:
            pts[i] = pts[i] + n * (s * eps)
    pts += [B + f.nr * (s * out), (f.nl + f.nr) * (s * out), A + f.nl * (s * out)]
    return pts


def _ring(v, f0, o0, f1, o1, reach):
    '''The cross-section at a chain vertex between two of its edges: each point where its line along the one edge
       meets its line along the other (a mitre); on a straight run, or past reach, the two points' middle.'''
    out = []
    straight = f0.d.cross(f1.d).length < 1e-5
    for p0, p1 in zip(o0, o1):
        a, b = v + p0, v + p1
        if not straight:
            hit = geometry.intersect_line_line(a, a + f0.d, b, b + f1.d)
            if hit is not None:
                q = (hit[0] + hit[1]) * 0.5
                if (q - v).length < reach:
                    out.append(q)
                    continue
        out.append((a + b) * 0.5)
    return out


def _outside(bvh, p):
    loc, nor, _i, _d = bvh.find_nearest(p)
    return loc is None or (p - loc).dot(nor) > 0.0


def _size(bm):
    return max(1.0, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))


_GRID = (0.06, 0.35, 0.65, 0.95)            # _run_out: across the bevel's corner, these parts of the width each way
_SMOOTH = math.cos(math.radians(50.0))      # _end_faces: a face runs on from the one next to it within this


def _end_faces(v, f, reach):
    '''The faces a chain's end v ends on — its own faces but the edge's two (and parts of either one's plane) — and
       those running on smoothly from them (a round's rows, a slanted face's parts), within reach of v: the only faces a
       line along the edge, still inside past the end, may leave the solid through (_run_out). Their indices.'''
    tol = max(reach * 1e-6, 1e-7)

    def own(g):
        for n, h in ((f.nl, f.fl), (f.nr, f.fr)):
            if g is h or (g.normal.dot(n) > _COS_PLANE and abs((g.verts[0].co - v.co).dot(n)) < tol):
                return True
        return False

    keep = {g for g in v.link_faces if not own(g)}
    todo = list(keep)
    r2 = reach * reach
    while todo:
        g = todo.pop()
        for e in g.edges:
            for h in e.link_faces:
                if h in keep or h.normal.dot(g.normal) < _SMOOTH or own(h):
                    continue
                if all((u.co - v.co).length_squared > r2 for u in h.verts):
                    continue
                keep.add(h)
                todo.append(h)
    return {g.index for g in keep}


def _run_out(bvh, end, d, f, w, sec, longest, room, ends=None):
    '''How far past a chain's end (end, heading d) its cutter runs on; 0 = it stops flat there. It runs on only through
       what it leaves alone anyway — empty space past a cut's end (solid past a fill's) — and only halfway to whatever
       comes next on its line, so the bevel never reaches past the edges picked (Ryuu, 2026-11-29: "when someone selects
       an edge, that's literally what you want to bevel. You don't want it to spill"; 11-14: "the larger the bevel gets,
       at some point it starts beveling the other edge"). 11-18's run on across a notch ("eat everything") ate the edge
       on the notch's far side, and the notch's back edge too once the bevel was wider than the notch was deep; its lone
       probe past the end read empty at some widths and solid at others, so the bevel jumped from one to the other.
       Now lines along the edge through the bevel's corner, from inside what the cut takes (room: the end edge's length,
       so they start on it): where each leaves that (the end face, a slanted one further on for some), where it meets the
       next thing; the cutter runs out past every leaving and stops halfway to the first meeting. A line still inside
       well past the end (a wall, the back of a notch shallower than the bevel is wide, a floor under a wide one): flat.
       So is one still inside past the end that leaves through anything but the faces the end is on (ends: _end_faces'
       indices; None: not looked at). The cutter's outer side (sec) mustn't meet anything on the way either.'''
    A, B = f.tl * w, f.tr * w
    back = min(w * 0.5, room * 0.5)
    fwd = max(w * 1e-4, 1e-7)
    leave, meet = [], []
    for a in _GRID:
        for b in _GRID:
            s = end + A * a + B * b - d * back
            if _outside(bvh, s) == f.convex:
                continue            # not in what the cut takes (a part thinner than the bevel is wide)
            h = bvh.ray_cast(s, d, longest + back)
            if h[0] is None:
                return 0.0          # it goes on past the end: a wall there, stop flat
            x = h[3] - back
            if ends is not None and x > w * 0.02 and h[2] not in ends:
                # still inside past the end, and out through something else than the faces it ends on: flat. The back
                # of a notch whose far wall an earlier bevel took (Ryuu, 2026-12-13: "it's because there's a bevel on
                # the left-hand side"; "when you just have one bevel, it doesn't do that"): its line left only where
                # the old round had cut, within 1.5 widths, met nothing after it, and the cutter ran on through the
                # back and across the notch, from about 1.25 m on his 2 m cube eating the far side too
                return 0.0
            leave.append(x)
            h2 = bvh.ray_cast(h[0] + d * fwd, d, longest)
            if h2[0] is not None:
                meet.append(x + fwd + h2[3])
    if not leave:
        return 0.0
    out_at = max(0.0, max(leave))
    if out_at > w * 1.5:
        return 0.0                  # still inside well past the end
    stop = min(meet) if meet else None
    if f.convex:
        # the cutter's outer side, a little off the faces: nothing on its way either — its rails (a hair off them) and the
        # points out past them only: the profile's points between the rails lie inside what the cut takes, and a ray
        # from one leaves through the end face as the lines above do (Ryuu, 2026-12-01, his chamfer by a slanted face:
        # ReBevel at 5 segments read that face from inside, 1.2 cm on, as the next thing in its way and stopped flat —
        # the corner past it left as it was; at one segment the profile is its rails alone and it ran out)
        for q in (sec[0], sec[-4], sec[-3], sec[-2], sec[-1]):
            h = bvh.ray_cast(end + q + d * fwd, d, longest)
            if h[0] is not None and (stop is None or h[3] < stop):
                stop = h[3]
    if stop is None:
        return longest              # nothing on its line: out through the end face as far as it likes (a box's corner)
    if stop - out_at < w * 0.05:
        return 0.0
    return min(longest, (out_at + stop) * 0.5)


def plan(bm, w, segs, profile, full_edge=True, bvh=None):
    '''What bevelling bm's selected edges takes: (cuts, fills, caps), each cutter (rings, closed, rows: per ring to
       ring, each profile row's side mark, or None: the mesh has none), caps the planes where one stops flat against a
       face (point, normal, reach, its end on an open edge); or 'none' (no edges), or why it can't (_WHY's keys).'''
    sel = [e for e in bm.edges if e.select and not e.hide]
    if not sel:
        return 'none'
    ch = _chains(sel)
    if ch is None:
        return 'corner'
    if full_edge:
        edges, taken = set(sel), set(sel)
        for verts, closed in ch:
            if closed:
                continue
            for end, prev in ((verts[-1], verts[-2]), (verts[0], verts[1])):
                f = _frame(prev, end)
                if f is not None:
                    edges.update(_run_on(end, prev, f, taken))
        ch = _chains(list(edges))
        if ch is None:
            return 'corner'
    if bvh is None:
        bvh = BVHTree.FromBMesh(bm)
    bm.faces.index_update()   # (_end_faces: the BVH's face numbers are the faces' places)
    prof = superellipse(segs, profile)
    size = _size(bm)
    eps = min(size * 2e-6, w * 1e-2)
    out = w * _OUT
    reach = (w + out) * 8.0
    side = _side_layer(bm)
    half = segs // 2
    cuts, fills, caps = [], [], []
    for verts, closed in ch:
        k = len(verts)
        frs = [_frame(verts[i], verts[(i + 1) % k]) for i in range(k if closed else k - 1)]
        if any(f is None for f in frs):
            return 'flat'
        if len({f.convex for f in frs}) != 1:
            return 'mixed'
        offs = [_section(f, w, prof, eps, out) for f in frs]
        # each row the side mark of the edge's face it's made from, as Blender's bevel takes it: the rows by the left
        # rail the left face's, by the right one the right's, an odd middle row fm's — not the face _dress dresses it
        # from (2026-11-24: a piece shorter than its profile's step is dressed from the wall at its end, and that spread
        # over the round; an odd middle row from either rail by set order, run to run)
        rows = None if side is None else [[f.fl[side]] * half + [f.fm[side]] * (segs - 2 * half) + [f.fr[side]] * half
                                          for f in frs]
        if closed:
            rings = [_ring(verts[i].co, frs[i - 1], offs[i - 1], frs[i], offs[i], reach) for i in range(k)]
        else:
            mid = [_ring(verts[i].co, frs[i - 1], offs[i - 1], frs[i], offs[i], reach) for i in range(1, k - 1)]
            base_ext = (w + out) * _RUN_OUT
            rings = []
            for end, f, sign in ((verts[0], frs[0], -1.0), (verts[-1], frs[-1], 1.0)):
                o = offs[0] if sign < 0.0 else offs[-1]
                d = f.d * sign
                # past the end: on through the empty space there (a cut's; a fill's is solid), never into the next thing
                # on its line; stopped flat where something is in the way at once (_run_out)
                nxt = verts[1] if sign < 0.0 else verts[-2]
                ext = _run_out(bvh, end.co, d, f, w, o, base_ext, (nxt.co - end.co).length,
                               _end_faces(end, f, base_ext + (w + out) * 2.0))
                ring = [end.co + p + d * ext for p in o] if ext else [end.co + p for p in o]
                if not ext:
                    _onto_wall(end, d, ring)
                rings.append(ring)
                if not ext:
                    # an end on an open edge (a half model's mirror line) reads as a wall here: its end face is
                    # dropped after the boolean (_drop_fins)
                    caps.append((end.co.copy(), f.d.copy(), (w + out) * 2.5,
                                 any(x.is_boundary for x in end.link_edges)))
            rings = [rings[0]] + mid + [rings[1]]
        (cuts if frs[0].convex else fills).append((rings, closed, rows))
    return cuts, fills, caps


def _add_cutter(bm, rings, closed, lay, rows=None, rlay=None):
    bv = [[bm.verts.new(p) for p in r] for r in rings]
    m, n = len(bv[0]), len(bv)
    faces = []
    for i in range(n if closed else n - 1):
        ra, rb = bv[i], bv[(i + 1) % n]
        for j in range(m):
            j2 = (j + 1) % m
            f = bm.faces.new((ra[j], ra[j2], rb[j2], rb[j]))
            if rows is not None and j < len(rows[i]):
                f[rlay] = rows[i][j] + 1   # (a profile row: its pieces carry it through the boolean, as lay)
            faces.append(f)
    if not closed:
        faces.append(bm.faces.new(list(reversed(bv[0]))))
        faces.append(bm.faces.new(bv[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    for f in faces:
        f[lay] = 1
        f.select = True
    return faces


def _orient(bm, lay):
    '''The new faces turned the way the faces round them go (edit-mode Exact leaves some of them inward).'''
    new = {f for f in bm.faces if f[lay] == 1}
    flip = {}
    q = deque()
    for f in new:
        for lp in f.loops:
            e = lp.edge
            if len(e.link_faces) != 2:
                continue
            g = e.link_faces[1] if e.link_faces[0] is f else e.link_faces[0]
            if g in new:
                continue
            lg = next(x for x in e.link_loops if x.face is g)
            flip[f] = lg.vert is lp.vert
            q.append(f)
            break
    while q:
        f = q.popleft()
        for lp in f.loops:
            e = lp.edge
            if len(e.link_faces) != 2:
                continue
            g = e.link_faces[1] if e.link_faces[0] is f else e.link_faces[0]
            if g not in new or g in flip:
                continue
            start = lp.vert if not flip[f] else e.other_vert(lp.vert)
            lg = next(x for x in e.link_loops if x.face is g)
            flip[g] = lg.vert is start
            q.append(g)
    bad = [f for f, v in flip.items() if v]
    if bad:
        bmesh.ops.reverse_faces(bm, faces=bad)


def _on_plane(f, co, d, tol):
    return all(abs((v.co - co).dot(d)) < tol for v in f.verts)


def _side_layer(bm):
    '''Bool AutoShade's side mark on bm's faces (nt._SIDE_KEY: a part whose surface is kept), or None: never made
       here.'''
    from . import nt as _nt
    return bm.faces.layers.int.get(_nt._SIDE_KEY)


def _onto_wall(end, d, ring):
    '''A ring that stops flat at end put exactly on the plane of the face it stops against there, where that plane is
       square to an axis (each point's coordinate along it the face's own). A chain or an end point a float hair off
       tilted the ring that hair against the face, and Exact cut the face into slivers round the old corner (2026-11-29,
       his Cube.001: ReBevel's rebuilt corner 3e-6 off the side; the next ReBevel ran into what was left of them).'''
    k = max(range(3), key=lambda i: abs(d[i]))
    if abs(d[k]) < 1.0 - 1e-4:
        return
    for f in end.link_faces:
        if abs(f.normal[k]) < 1.0 - 1e-6:
            continue
        cs = sorted(v.co[k] for v in f.verts if v is not end)
        if not cs or cs[-1] - cs[0] > 1e-6 * max(1.0, abs(cs[0])) or abs(cs[0] - end.co[k]) > 1e-4 * max(1.0, abs(cs[0])):
            continue
        c = cs[len(cs) // 2]
        for q in ring:
            q[k] = c
        return


def _join_caps(bm, caps, tol, lay):
    '''Where a bevel stops flat against a face, its end lies on that face's plane: the pieces it leaves there (each
       within that end's reach) joined into the face round them, then the points left on a straight line dissolved.
       Pieces of no area there (points in a line) dissolved first; a pair that can't be joined (two pieces touching at
       a point as well as along an edge) passed over for the next, not the end of it (2026-11-29, his Cube.001: Exact
       left the wall in pieces round the old corner where the end lay on it, the first join failed, the old corner and
       the slivers stayed, and the next ReBevel's chain ran through the corner: Blender's own bevel, a squeezed round).'''
    touched = set()
    for co, d, reach, _open in caps:
        # the old corner (the chain's end) on its own too: left as a point on a straight edge, joined into nothing, it
        # turned the next ReBevel's end (2026-11-29)
        touched |= {v for v in bm.verts if (v.co - co).length < tol * 4.0}

        def on_cap(f):
            return f.is_valid and _on_plane(f, co, d, tol) and all((v.co - co).length < reach for v in f.verts)
        # a flap: a piece on the plane sharing no edge with just one other face (Exact's, where the end lay on a face
        # turned the other way: a 1e-6 sliver on an edge three faces shared, the rest of it open — 2026-11-29, his
        # Cube's crossing end, its wall facing back into the round past the side): out, with what only it used
        flaps = [f for f in bm.faces if on_cap(f) and all(len(e.link_faces) != 2 for e in f.edges)]
        if flaps:
            vs = {v for f in flaps for v in f.verts}
            bmesh.ops.delete(bm, geom=flaps, context='FACES')
            touched |= {v for v in vs if v.is_valid}
            bm.normal_update()
        flat = [f for f in bm.faces if on_cap(f) and f.calc_area() < tol * tol]
        if flat:
            touched |= {v for f in flat for v in f.verts}
            bmesh.ops.dissolve_degenerate(bm, dist=tol, edges=list({e for f in flat for e in f.edges}))
            bm.normal_update()
        bad = set()
        for _ in range(256):
            pair = None
            for f in bm.faces:
                if not on_cap(f):
                    continue
                for e in f.edges:
                    if len(e.link_faces) != 2:
                        continue
                    g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                    if (_on_plane(g, co, d, tol) and f.normal.dot(g.normal) > 0.999999
                            and frozenset((f, g)) not in bad):
                        pair = (f, g)
                        break
                if pair:
                    break
            if pair is None:
                break
            vs = set(pair[0].verts) | set(pair[1].verts)
            # the face first: the join takes its material, smooth and side mark (2026-11-24: the end piece first, an
            # applied notch's wall came out in the first material slot, flat, its side mark 0)
            j = bmesh.utils.face_join(sorted(pair, key=lambda x: x[lay]))
            if j is None:
                bad.add(frozenset(pair))
                continue
            bad.clear()   # (the pieces round it changed: one that failed may join now)
            j[lay] = 0
            j.normal_update()
            touched |= vs
    # edges a join left loose inside the face it made (no face on them: an open mesh), and points left on none
    wire = list({e for v in touched if v.is_valid for e in v.link_edges if not e.link_faces})
    if wire:
        bmesh.ops.delete(bm, geom=wire, context='EDGES')
        loose = [v for v in touched if v.is_valid and not v.link_edges]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context='VERTS')
    # a point on a straight line: within tol of the line through the two it joins, between them (not the cosine of the
    # angle there: 32-bit, it read -0.99999994 for the old corner 5e-6 along the line, never under -1 + 1e-9)
    lone = []
    for v in touched:
        if v.is_valid and len(v.link_edges) == 2:
            p = v.link_edges[0].other_vert(v).co
            q = v.link_edges[1].other_vert(v).co
            pq = q - p
            if (pq.length > 0.0 and (v.co - p).dot(q - v.co) > 0.0
                    and (v.co - p).cross(pq).length < tol * pq.length):
                lone.append(v)
    if lone:
        bmesh.ops.dissolve_verts(bm, verts=lone)


def _drop_fins(bm, caps, tol, lay):
    '''Where a bevel stops at an open edge (a half model's mirror line), the new faces its end leaves on that plane
       (within that end's reach) deleted, with the old corner point and edges that leaves loose (2026-11-19: they stood
       as a fin on the mirror line, filling the bevel back out to the old corner, selected with the bevel, 3+ faces on
       the seam once mirrored). Only where they touch nothing but new faces and the opening: next to a face of the
       mesh's own (a seam at an angle to the edge) deleting them would leave a hole.'''
    for co, d, reach, open_end in caps:
        if not open_end:
            continue
        fin = [f for f in bm.faces if f.is_valid and f[lay] == 1 and _on_plane(f, co, d, tol)
               and all((v.co - co).length < reach for v in f.verts)]
        edges = {e for f in fin for e in f.edges}
        if fin and any(e.is_boundary for e in edges) and all(g[lay] == 1 for e in edges for g in e.link_faces):
            bmesh.ops.delete(bm, geom=fin, context='FACES')


def _dress(bm, lay):
    '''The new faces dressed as the faces next to them, as Blender's bevel does: material, smooth or flat, and their
       corners' UVs (and colours) carried across from that face. A face that touches only new ones takes its
       neighbour's. Bool AutoShade's side mark (where the mesh has one): a profile row's as plan gave it (_ROW), any
       other new face's from the face it's dressed from.'''
    # (in the mesh's order, not a set's: 2026-11-24, an odd middle row took one rail's smooth or the other's run to run)
    order = [f for f in bm.faces if f[lay] == 1]
    new = set(order)
    src = {}
    q = deque()
    for f in order:
        # the face along its long side (a rail), not the end face it runs out through
        best, blen = None, 0.0
        for e in f.edges:
            n = e.calc_length()
            for g in e.link_faces:
                if g not in new and n > blen:
                    best, blen = g, n
        if best is not None and blen >= 0.5 * max(e.calc_length() for e in f.edges):
            src[f] = best
            q.append(f)
    for f in order:   # one with no face along its long sides but new ones: its own end face, if nothing reaches it
        if f not in src and not any(g in new for e in f.edges for g in e.link_faces if g is not f):
            g = next((g for e in f.edges for g in e.link_faces if g is not f), None)
            if g is not None:
                src[f] = g
                q.append(f)
    while q:
        f = q.popleft()
        for e in f.edges:
            for g in e.link_faces:
                if g in new and g not in src:
                    src[g] = src[f]
                    q.append(g)
    corners = len(bm.loops.layers.uv) + len(bm.loops.layers.color) + len(bm.loops.layers.float_color) > 0
    for f, g in src.items():
        f.material_index = g.material_index
        f.smooth = g.smooth
        if corners:
            for lp in f.loops:
                lp.copy_from_face_interp(g, False, False)   # (face, vert, multires): positional only
    # the side mark too (2026-11-24: left 0 next to an applied cut, the next look took the round's middle rows for walls
    # and wrote them in as walls at Tab out: a crease each side of its middle, 15 deg at 3 segments, for good)
    side = _side_layer(bm)
    rlay = bm.faces.layers.int.get(_ROW) if side is not None else None
    if rlay is not None:
        for f in order:
            r = f[rlay]
            if r:
                f[side] = r - 1
            elif f in src:
                f[side] = src[f][side]


def _tidy(bm, lay, caps, w, segs=1):
    '''After the boolean: points a hair apart merged, the new faces turned out, the ends that stop against a face joined
       into it. A hair: a float step (a mesh's own vertices a step off the plane the cut runs in make two points), and
       what each rail falls short of the width by (its hair off the face, over the profile's first slope: two bevels
       clamped into each other left a sliver of the face between them, Ryuu's half circle, 2026-11-07).
       Floor bumped to size * 1e-4 (~0.1 mm on a 1 m mesh) on 2026-11-15 — opposing bevels meeting at the clamp
       halfway plane left paired verts with a ~0.5 mm gap that the old 2 μm floor did not catch.'''
    size = _size(bm)
    eps = min(size * 1e-4, w * 1e-2)
    hair = max(size * 1e-4, min(w * 1e-3, eps * (8.0 * max(segs, 1) + 50.0)))
    near = {v for f in bm.faces if f[lay] == 1 for v in f.verts}
    ring = set(near)
    for v in near:
        for f in v.link_faces:
            ring.update(f.verts)
    # in the mesh's order, not a set's: which of two points a hair apart is kept goes by the order they're given in, and
    # the same bevel built twice came out two ways (2026-11-29, bg_smart_bevel_side_mark's C)
    bm.verts.index_update()
    ring = sorted(ring, key=lambda v: v.index)
    olay = bm.verts.layers.int.get(_OLD)
    if ring and olay is None:
        bmesh.ops.remove_doubles(bm, verts=ring, dist=hair)
    elif ring:
        # Of points a hair apart the bevel's own is kept and an old one merged onto it: the new points among themselves
        # first, then every point onto them. Blender keeps whichever its search meets first (2026-11-29: at a crossing
        # end the old corner, 0.2 mm off where the profile crosses the outline, was kept; the bottom row kinked out to
        # it and the next ReBevel read the round a row short).
        new = [v for v in ring if not v[olay]]
        if new:
            bmesh.ops.remove_doubles(bm, verts=new, dist=hair)
            ring = [v for v in ring if v.is_valid]
            new = [v for v in ring if not v[olay]]
            tm = bmesh.ops.find_doubles(bm, verts=ring, keep_verts=new, dist=hair)['targetmap']
            if tm:
                bmesh.ops.weld_verts(bm, targetmap=tm)
        old = [v for v in ring if v.is_valid and v[olay]]
        if old:
            bmesh.ops.remove_doubles(bm, verts=old, dist=hair)   # (old ones a hair apart, as before)
    _orient(bm, lay)
    bm.normal_update()
    if caps:
        _drop_fins(bm, caps, size * 1e-5, lay)
        _join_caps(bm, caps, size * 1e-5, lay)


def _park(skip):
    '''Blender's edit-mode boolean cuts every mesh in Edit Mode with faces selected: the others' selection put aside
       (index lists; the boolean leaves a mesh with none selected as it is) for _unpark.'''
    parked = []
    for o in bpy.context.objects_in_mode_unique_data:
        if o.type != 'MESH' or o in skip:
            continue
        bm = bmesh.from_edit_mesh(o.data)
        if not any(f.select for f in bm.faces):
            continue
        sel = tuple([x.index for x in seq if x.select] for seq in (bm.verts, bm.edges, bm.faces))
        for seq in (bm.verts, bm.edges, bm.faces):
            for x in seq:
                x.select = False
        bmesh.update_edit_mesh(o.data, loop_triangles=False, destructive=False)
        parked.append((o, sel))
    return parked


def _unpark(parked):
    for o, sel in parked:
        bm = bmesh.from_edit_mesh(o.data)
        for seq, idx in zip((bm.verts, bm.edges, bm.faces), sel):
            seq.ensure_lookup_table()
            for i in idx:
                if i < len(seq):
                    seq[i].select = True
        bmesh.update_edit_mesh(o.data, loop_triangles=False, destructive=False)


def bevel_through(objs, w, segs, profile, full_edge=True, bvhs=None):
    '''Each mesh in Edit Mode (objs) bevelled along its selected edges, through the topology in the way, the new faces
       selected. {'why': None or why not (then nothing changed), 'new': the new faces}. bvhs: {object name: BVHTree}
       of each mesh as it is (a drag keeps them).'''
    out = {'why': None, 'new': 0}
    plans = []
    for o in objs:
        bm = bmesh.from_edit_mesh(o.data)
        p = plan(bm, w, segs, profile, full_edge, (bvhs or {}).get(o.name))
        if isinstance(p, str):
            if p != 'none':
                out['why'] = p
                return out
            continue
        plans.append((o, p))
    if not plans:
        out['why'] = 'none'
        return out
    for o in objs:
        bm = bmesh.from_edit_mesh(o.data)
        for seq in (bm.verts, bm.edges, bm.faces):
            for x in seq:
                x.select = False
        bm.select_history.clear()
    parked = _park(set(objs))
    try:
        fills = False
        for o, (cuts, fill, _caps) in plans:
            bm = bmesh.from_edit_mesh(o.data)
            lay = bm.faces.layers.int.get(_TAG) or bm.faces.layers.int.new(_TAG)
            for f in bm.faces:
                f[lay] = 0
            olay = bm.verts.layers.int.get(_OLD) or bm.verts.layers.int.new(_OLD)
            for v in bm.verts:
                v[olay] = 1
            lay = bm.faces.layers.int.get(_TAG)
            rlay = None
            if _side_layer(bm) is not None:   # (only where the mesh has side marks: none made on one without)
                rlay = bm.faces.layers.int.get(_ROW)
                if rlay is None:
                    rlay = bm.faces.layers.int.new(_ROW)   # (0 on every face)
                else:
                    for f in bm.faces:
                        f[rlay] = 0
                lay = bm.faces.layers.int.get(_TAG)
            for rings, closed, rows in cuts:
                _add_cutter(bm, rings, closed, lay, rows if rlay is not None else None, rlay)
            fills = fills or bool(fill)
            bm.select_flush(True)
            bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)
        if any(cuts for _o, (cuts, _f, _c) in plans):
            # use_self: the cutters overlapping themselves / each other (a notch between two runs) made Exact take the
            # whole mesh at some widths (22-82 cm on his notched cube, 2026-11-18)
            bpy.ops.mesh.intersect_boolean(operation='DIFFERENCE', use_swap=False, use_self=True, solver='EXACT')
        if fills:
            for o, (_cuts, fill, _caps) in plans:
                bm = bmesh.from_edit_mesh(o.data)
                for seq in (bm.verts, bm.edges, bm.faces):
                    for x in seq:
                        x.select = False
                lay = bm.faces.layers.int.get(_TAG)
                rlay = bm.faces.layers.int.get(_ROW)
                for rings, closed, rows in fill:
                    _add_cutter(bm, rings, closed, lay, rows if rlay is not None else None, rlay)
                bm.select_flush(True)
                bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)
            bpy.ops.mesh.intersect_boolean(operation='UNION', use_swap=False, use_self=False, solver='EXACT')
        for o, (_cuts, _fill, caps) in plans:
            bm = bmesh.from_edit_mesh(o.data)
            lay = bm.faces.layers.int.get(_TAG)
            _tidy(bm, lay, caps, w, segs)
            _dress(bm, lay)
            for seq in (bm.verts, bm.edges, bm.faces):
                for x in seq:
                    x.select = False
            new = [f for f in bm.faces if f[lay] == 1]
            for f in new:
                f.select_set(True)
            out['new'] += len(new)
            bm.select_flush_mode()
    finally:
        for o, _p in plans:
            bm = bmesh.from_edit_mesh(o.data)
            for name in (_TAG, _ROW):
                lay = bm.faces.layers.int.get(name)
                if lay is not None:
                    bm.faces.layers.int.remove(lay)
            olay = bm.verts.layers.int.get(_OLD)
            if olay is not None:
                bm.verts.layers.int.remove(olay)
            bm.select_history.clear()
            bm.normal_update()
            bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)
        _unpark(parked)
    return out


def _with_run_on(sel):
    '''The selected edges, and with Full Edge the ones carrying each chain on along its line (as plan does).'''
    ch = _chains(sel)
    if ch is None:
        return list(sel)
    edges, taken = set(sel), set(sel)
    for verts, closed in ch:
        if closed:
            continue
        for end, prev in ((verts[-1], verts[-2]), (verts[0], verts[1])):
            f = _frame(prev, end)
            if f is not None:
                edges.update(_run_on(end, prev, f, taken))
    return list(edges)


def _flat_region(face):
    '''The points of face and every face joined to it on its plane (the surface a rail slides on).'''
    n, p0 = face.normal, face.verts[0].co
    seen, q, pts = {face}, [face], set()
    while q:
        f = q.pop()
        pts.update(f.verts)
        for e in f.edges:
            for g in e.link_faces:
                if g in seen or g.normal.dot(n) < _COS_PLANE or abs((g.verts[0].co - p0).dot(n)) > 1e-5:
                    continue
                seen.add(g)
                q.append(g)
    return pts


def clamp_width(bm, w_now, full_edge=True):
    '''Clamp (C; Ryuu, 2026-11-07: "it recognizes where the bevel is, where is the next topology, and then it clamps
       it"): how wide the bevel may go from w_now, its rails now w_now in on each face: to the next point past them on
       either face's flat surface (a loop, a cut's line, the far edge), or to where it meets another bevel being made
       on that surface (halfway to that one's edge: two round edges clamp into a half circle). What's already eaten
       stays eaten. bm: the mesh before the bevel, its edges selected. None: nothing past it.'''
    sel = [e for e in bm.edges if e.select and not e.hide]
    if not sel:
        return None
    edges = _with_run_on(sel) if full_edge else sel
    ch = _chains(edges)
    if ch is None:
        return None
    moving = {v for e in edges for v in e.verts}
    tol = _size(bm) * 1e-6
    regions = {}
    best = None
    for verts, closed in ch:
        k = len(verts)
        for i in range(k if closed else k - 1):
            a, b = verts[i], verts[(i + 1) % k]
            f = _frame(a, b)
            if f is None:
                continue
            length = (b.co - a.co).length
            for face, t in ((f.fl, f.tl), (f.fr, f.tr)):
                pts = regions.get(face)
                if pts is None:
                    pts = regions[face] = _flat_region(face)
                for v in pts:
                    if v is a or v is b:
                        continue
                    p = v.co - a.co
                    along = p.dot(f.d)
                    if along < -tol or along > length + tol:
                        continue
                    s = p.dot(t) * (0.5 if v in moving else 1.0)   # another bevel's edge: they meet halfway
                    if s > w_now + tol and (best is None or s < best):
                        best = s
    return best


def _mesh_copy(bm, name):
    '''Snapshot of bm as a BMesh kept in Python memory — no orphan bpy.data.meshes datablock, so Blender's
       undo stack can't be left pointing at a mesh the modal has freed (that was the Smart Bevel + Ctrl+Z
       access violation in CustomData_free_layer, Ryuu 2026-11-14).'''
    return bm.copy()


def _pixel(context, objs):
    '''Where the selected edges are on screen, and how big a pixel is there (as Ctrl+B sizes it), in the meshes' size.'''
    from bpy_extras import view3d_utils
    region, rv3d = context.region, getattr(context.space_data, 'region_3d', None)
    if region is None or rv3d is None:
        return None, 0.0
    pts, scale = [], 0.0
    for o in objs:
        mw = o.matrix_world
        bm = bmesh.from_edit_mesh(o.data)
        for e in bm.edges:
            if e.select and not e.hide:
                pts += [mw @ e.verts[0].co, mw @ e.verts[1].co]
        scale = max(scale, (mw.to_3x3() @ Vector((1.0, 1.0, 1.0))).length / math.sqrt(3.0))
    if not pts or scale <= 0.0:
        return None, 0.0
    centre = sum(pts, Vector()) / len(pts)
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


def _drag_step(op, event):
    '''How far the mouse moved along op's drag axis since the last move, in pixels (a tenth with Shift).'''
    x, y = event.mouse_region_x, event.mouse_region_y
    step = (x - op._last[0]) * op._axis.x + (y - op._last[1]) * op._axis.y
    op._last = (x, y)
    return step * (0.1 if event.shift else 1.0)


_CLAMP_SLACK = 15.0   # pixels the mouse may run on past the clamp (and wobble back) before the bevel comes off it
_CLAMP_SNAP = 5.0     # pixels short of the clamp that count as on it


def _drag_width(op, step, px, slow=False):
    '''op's width after a drag step (px: the mesh's size of a pixel; ReBevel's drag too): toward the bevel smaller to
       nothing, away bigger. With Clamp on it sits still on the clamp once there (Ryuu, 2026-11-07: "once clamped it
       should be clean and not flickering"): a few pixels short of it count as on it (no sliver between the rail and
       the topology it stops at), and the mouse may run on a little past it and wobble back without taking it off.'''
    raw = max(0.0, getattr(op, '_raw', op._width) + step * px)
    cap = op._clamp_w if op._clamp else None
    if cap is None:
        op._raw = op._width = raw
        return
    unit = px * (0.1 if slow else 1.0)
    op._raw = raw = min(raw, cap + _CLAMP_SLACK * unit)
    op._width = cap if raw >= cap - _CLAMP_SNAP * unit else raw


_LIVE = {}   # the drag as it goes (width, segments, profile, full edge, mode): the event test reads it
_PROFILE = 0.5   # Smart Bevel's own profile, a round: the first run's, and what P then 1 puts back


class MESHWORKS_OT_topo_pacman(bpy.types.Operator):
    '''Bevel the selected edges through the loops in the way'''
    # Smart Bevel. Internally still Topo Pac-Man (dev nickname); bl_idname renamed to meshworks.smart_bevel. (The
    # docstring is the tooltip: this note showed to users, 0.4 round 1.)
    bl_idname = 'meshworks.smart_bevel'
    bl_label = 'Smart Bevel'
    bl_options = {'REGISTER', 'UNDO'}

    width: bpy.props.FloatProperty(name='Width', default=0.0, min=0.0, subtype='DISTANCE', options={'SKIP_SAVE'})
    segments: bpy.props.IntProperty(name='Segments', default=1, min=1, max=100)
    # (no SKIP_SAVE: Blender keeps an approved run's profile for the next one, P then 1 puts the tool's own back)
    profile: bpy.props.FloatProperty(name='Profile', default=_PROFILE, min=0.0, max=1.0)
    # Full Edge default flipped to OFF on 2026-11-14 (Ryuu: "it bevels both, kind of spills... Topo Pacman problem...
    # eating too much topology on the outside"). With it ON, the chain walks through any vertex that splits a straight
    # coplanar line (notch vertex, loop cut, anchor line) and bevels the WHOLE run, which surprised users on cubes
    # where a notch splits a top edge into two. Off by default now; E in the modal toggles it back on when wanted.
    # SKIP_SAVE: don't let Blender's redo-panel memory of a previous invocation keep it on.
    full_edge: bpy.props.BoolProperty(name='Full Edge', default=False,
                                      description='Go along the whole straight edge',
                                      options={'SKIP_SAVE'})

    _SHORTCUTS = [
        ('Mouse', 'Width'),
        ('Scroll', 'Segments'),
        ('Ctrl+Scroll', 'Even segments'),
        ('P / A', 'Profile / Width'),
        ('Ctrl+P', 'Profile as it was'),
        ('R', 'Reset the profile'),
        ('P then 1', 'Reset the profile'),
        ('E', 'Full Edge on / off'),
        ('Shift', 'Slow'),
        ('H', 'Hide this panel'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'

    @staticmethod
    def _objs(context):
        return [o for o in context.objects_in_mode_unique_data if o.type == 'MESH' and o.library is None]

    def execute(self, context):
        # Width 0 (its Adjust Last Operation panel dragged down to its minimum, or typed): nothing to bevel, the mesh
        # left as it is, as the drag's own 0 and ReBevel's (2026-12-05: it went on into _section, whose rail lift
        # divides by eps + dip, both 0 there: a Python error, new with 12-04's profile fix)
        if self.width <= 1e-7:
            return {'FINISHED'}
        r = bevel_through(self._objs(context), self.width, self.segments, self.profile, self.full_edge)
        if r['why'] is not None:
            if r['why'] != 'none':
                self.report({'WARNING'}, _WHY.get(r['why'], r['why']))
            return {'CANCELLED'}
        return {'FINISHED'}

    def invoke(self, context, event):
        objs = self._objs(context)
        why = 'none'
        for o in objs:
            bm = bmesh.from_edit_mesh(o.data)
            p = plan(bm, _size(bm) * 1e-3, 1, 0.5, self.full_edge)
            if isinstance(p, str):
                if p != 'none':
                    why = p
                    break
            else:
                why = None
        if why is not None:
            if why == 'none':
                return {'PASS_THROUGH'}
            # Blender's own bevel, started here (2026-11-19: passed on, it ran only on Ctrl+B with the pref on; Ctrl+W
            # and Q > Smart Bevel showed the note and started nothing). CANCELLED: the key goes no further (no second
            # bevel from Blender's Ctrl+B) and no empty Smart Bevel undo step
            self.report({'INFO'}, _WHY[why])
            try:
                # undo on, as its key starts it (and MeshWorks' Ctrl+B: MESHWORKS_OT_blender_bevel): from its last
                # run's segments and profile — a script's call skips them and started it at 1 segment (2026-12-04).
                # Undo on isn't enough here: this invoke runs inside Smart Bevel's own undo step (bl_options UNDO),
                # where Blender loads no last run for any operator started, so its last run goes in by hand (2026-12-04)
                bpy.ops.mesh.bevel('INVOKE_DEFAULT', True, **dict(_bevel_last_run(context), affect='EDGES'))
            except RuntimeError as ex:   # (no window to drag it in)
                print(F'MeshWorks: Smart Bevel: Blender\'s bevel did not start: {ex}')
            else:
                watch_blender_bevel()   # (R in it too, as in Ctrl+B: MESHWORKS_OT_blender_bevel)
            return {'CANCELLED'}
        self._live = []
        self._bvhs = {}
        for o in objs:
            bm = bmesh.from_edit_mesh(o.data)
            if not any(e.select and not e.hide for e in bm.edges):
                continue
            # the mesh as it was, synced into its own data (as Tab out would): every step builds from it and RMB puts
            # it back, shape keys too (Panel's _restore; the tool's edits stay in the edit mesh). A BMesh snapshot
            # bridged through a temp mesh dropped every shape key: 0.4 round 1.
            o.update_from_editmode()
            self._live.append((o, None))
            self._bvhs[o.name] = BVHTree.FromBMesh(bm)
        self._c2, self._px = _pixel(context, [o for o, _m in self._live])
        self._width, self._segments, self._profile = 0.0, self.segments, self.profile
        self._profile0 = self._profile   # (as it started: Ctrl+P puts it back)
        self._raw = 0.0   # the mouse's width, which may run a little past the clamp (_drag_width)
        self._full = self.full_edge
        self._clamp, self._clamp_w = False, None   # no clamp in Smart Bevel (2026-11-18); _drag_width reads these
        self._mode = 'WIDTH'
        # right bigger, left smaller, wherever the drag starts (Ryuu, 2026-11-09: "when I go Control B, when you move the
        # mouse to the right, it doesn't happen. Nothing happens. When you move to the left, then it makes it bigger":
        # started left of the edge's middle, the way out from it was left). ReBevel (11-29) and Smart Inset's I key
        # (11-30) went the same: every size drag left / right, never up / down.
        self._axis = Vector((1.0, 0.0))
        self._last = (event.mouse_region_x, event.mouse_region_y)
        self._show_shortcuts = _qui.key_panels_shown()
        self._apply(context)
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _restore(self):
        '''Each mesh back as it was at invoke, every element in its place and its shape keys kept: read back from the
           mesh's own data, synced at invoke (Panel's _restore).'''
        for o, _snap in self._live:
            if o.name in bpy.data.objects and o.mode == 'EDIT':
                bm = bmesh.from_edit_mesh(o.data)
                mode = bm.select_mode   # (the mesh doesn't keep it: a clear left none)
                bm.clear()
                bm.from_mesh(o.data, use_shape_key=True, shape_key_index=max(o.active_shape_key_index, 0))
                bm.select_mode = mode
                bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)

    def _apply(self, context):
        key = (self._width, self._segments, self._profile, self._full)
        if key != getattr(self, '_applied', None):   # (a move that changes nothing makes nothing again: no flicker)
            self._applied = key
            self._restore()
            if self._width > 1e-7:
                r = bevel_through([o for o, _m in self._live], self._width, self._segments, self._profile,
                                  self._full, self._bvhs)
                if r['why'] is not None:
                    self._restore()
            _LIVE['applies'] = _LIVE.get('applies', 0) + 1
        _LIVE.update(width=self._width, segments=self._segments, profile=self._profile, full_edge=self._full,
                     clamp=self._clamp, clamp_width=self._clamp_w if self._clamp else None, mode=self._mode)

    def _drop(self, restore):
        if restore:
            self._restore()
        self._live = []
        self._bvhs = {}

    def modal(self, context, event):
        from . import ot
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            if event.type == 'MOUSEMOVE':
                step = _drag_step(self, event)
                if self._mode == 'PROFILE':
                    self._profile = min(max(self._profile + step / 300.0, 0.0), 1.0)
                else:
                    px = self._px if self._px > 0.0 else 1e-3
                    _drag_width(self, step, px, event.shift)
                self._apply(context)
            elif event.value != 'PRESS':
                return {'RUNNING_MODAL'}
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                up = event.type == 'WHEELUPMOUSE'
                n = self._segments
                if event.ctrl:
                    # even segments only, as ReBevel's (every other loop of it picks to halve the bevel)
                    n = (n + 1 if n % 2 else n + 2) if up else max(2, n - 1 if n % 2 else n - 2)
                else:
                    n = n + 1 if up else max(1, n - 1)
                self._segments = min(100, n)
                self._apply(context)
            elif event.type == 'P' and event.ctrl:
                # Ctrl+P: the profile back as it started, the mouse on the width again — as if P had never been
                # pressed (Ryuu, 2026-11-30: "When you press P and adjust the profile and press Control P, it just snaps back to what it was originally and locks it there, like as if you never pressed P")
                self._profile = self._profile0
                self._mode = 'WIDTH'
                _LIVE['mode'] = self._mode
                self._apply(context)
            elif event.type == 'P':
                self._mode = 'PROFILE'
                _LIVE['mode'] = self._mode
            elif event.type == 'R' or (event.type == 'ONE' and self._mode == 'PROFILE' and not (event.ctrl or event.alt)
                                       and not getattr(event, 'is_repeat', False)):
                # R, and 1 while P is on: the profile back to the tool's own round and the mouse back on the width
                # (Ryuu, 2026-12-04: "you press P to adjust the profile, and you press either 1 or R ... to reset that
                # to our default value and stop adjusting profile"; 12-03's 1 left P on, so the next move bent it
                # again). Approved, the next Smart Bevel starts from that too, not from this one's. Outside P, 1 does
                # nothing, as before: the drag keeps it, so Edit Mode's own 1 (Vertex select) never runs mid-drag
                self._profile = _PROFILE
                if self._mode == 'PROFILE':
                    self._mode = 'WIDTH'
                    _LIVE['mode'] = self._mode
                self._apply(context)
            elif event.type == 'A':
                self._mode = 'WIDTH'
                _LIVE['mode'] = self._mode
            elif event.type == 'E':
                self._full = not self._full
                self._apply(context)
                self._raw = self._width
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self.width, self.segments, self.profile = self._width, self._segments, self._profile
                self.full_edge = self._full
                ot._remove_hud_handler(self, context)
                self._drop(False)
                if self._width <= 1e-7:
                    return {'CANCELLED'}
                return {'FINISHED'}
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
        self._drop(True)

    def _draw_hud(self, context):
        from . import ot
        prof = self._mode == 'PROFILE'
        ot._draw_hud_box(context, [
            [('title', 'Smart Bevel'), ('Width', ot._length_str(context, self._width)),
             ('Segments', str(self._segments)), ('Profile', F'{self._profile:.2f}'),
             ('Full Edge', 'on' if self._full else 'off')],
            [('Move mouse', 'profile' if prof else 'width'), ('Scroll', 'segments')]
            + ([('A', 'width'), ('Ctrl+P', 'profile as it was'), ('R / 1', 'reset the profile')] if prof
               else [('P', 'profile')])
            + [('Click', 'approve')]])
        ot._draw_shortcuts_box(context, 'SMART BEVEL', self._SHORTCUTS, self._show_shortcuts)


# ---------------------------------------------------------------- Blender's own bevel, with R putting its profile back

_BEVEL_IDS = ('MESH_OT_bevel', 'mesh.bevel')
_BLENDER_ROUND = 0.5   # Blender's own bevel's profile as a new one has it: a round
_BEVEL_MODES = {'VALUE_OFFSET': 'OFFSET', 'VALUE_PROFILE': 'PROFILE', 'VALUE_SEGMENTS': 'SEGMENTS'}


def _running_bevel(win):
    '''Blender's own bevel running in window win (its modal operator), or None.'''
    try:
        for op in win.modal_operators:
            if op.bl_idname in _BEVEL_IDS:
                return op
    except (AttributeError, ReferenceError, TypeError):
        pass
    return None


def _bevel_mode_keys(context):
    '''{key: 'OFFSET' / 'PROFILE' / 'SEGMENTS'}: the keys that switch what the mouse moves in Blender's bevel, from its
       Bevel Modal Map as this Blender has it (A / P / S out of the box).'''
    out = {}
    try:
        km = context.window_manager.keyconfigs.user.keymaps.get('Bevel Modal Map')
        for k in (km.keymap_items if km is not None else ()):
            if k.active and k.value == 'PRESS' and k.propvalue in _BEVEL_MODES:
                out.setdefault(k.type, _BEVEL_MODES[k.propvalue])
    except Exception:
        pass
    if 'PROFILE' not in out.values():   # (no profile key read: Blender's own keys, under any found)
        out = dict({'A': 'OFFSET', 'P': 'PROFILE', 'S': 'SEGMENTS'}, **out)
    return out


def _bevel_last_run(context):
    '''{setting: value}: what Blender's own bevel keeps from its last run, as it loads it when its key starts it (each
       setting it has, all but SKIP_SAVE ones), for Smart Bevel's hand-over. Its invoke runs inside Smart Bevel's own
       undo step (bl_options UNDO), and Blender loads no last run for an operator started there, undo on or not: the
       bevel started at 1 segment, profile 0.5 and every other setting at its default (2026-12-04). Not the width:
       its start puts that at nothing, the drag gives it.'''
    out = {}
    try:
        last = context.window_manager.operator_properties_last('mesh.bevel')
        for p in last.bl_rna.properties:
            n = p.identifier
            # (ghost=False: a setting the last run took from the run before it, untouched, is kept all the same)
            if (n not in ('rna_type', 'offset', 'offset_pct') and not p.is_skip_save
                    and last.is_property_set(n, ghost=False)):
                out[n] = getattr(last, n)
    except Exception as ex:
        print(F'MeshWorks: Smart Bevel: Blender\'s bevel\'s last run not read: {ex}')
    return out


def watch_blender_bevel():
    '''R in a Blender bevel just started (Smart Bevel's hand-off): MESHWORKS_OT_blender_bevel in front of it.'''
    try:
        bpy.ops.meshworks.blender_bevel('INVOKE_DEFAULT', watch=True)
    except Exception as ex:
        print(F'MeshWorks: Bevel: R not set up on Blender\'s bevel: {ex}')


class MESHWORKS_OT_blender_bevel(bpy.types.Operator):
    '''Blender's own bevel. R puts the profile back to a round'''
    bl_idname = 'meshworks.blender_bevel'
    bl_label = 'Bevel'
    bl_options = {'INTERNAL'}

    watch: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})   # Blender's bevel running already: watch it only

    _SHORTCUTS = [
        ('Mouse', 'Profile'),
        ('R', 'Reset the profile'),
        ('A', 'Width'),
        ('S', 'Segments'),
        ('Scroll', 'Segments'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        return {'CANCELLED'}   # (a drag only: nothing to do without one)

    def invoke(self, context, event):
        win = context.window
        from . import km
        km.ensure_bevel_r()   # (R Blender's width key in its bevel: at Blender's start its keys may not be there yet)
        if not self.watch:
            # Blender's own Ctrl+B, started as its key starts it (undo on: from its last run's segments and profile,
            # where a script's call starts from its defaults)
            try:
                got = bpy.ops.mesh.bevel('INVOKE_DEFAULT', True, affect='EDGES')
            except RuntimeError as ex:
                print(F'MeshWorks: Bevel: Blender\'s bevel did not start: {ex}')
                return {'CANCELLED'}
            if 'RUNNING_MODAL' not in got:
                return {'CANCELLED'}
        if win is None or _running_bevel(win) is None:
            return {'CANCELLED'}   # (nothing running to watch; Blender's own goes on alone if it is)
        # In front of it from here: a modal handler added later comes first, so every key reaches this before
        # Blender's bevel, which takes every key it's given and has no reset of its own (Ryuu, 2026-12-04: "Control
        # B, P, and you adjust the profile. If you want to reset it, press R")
        self._win = win
        self._mode = 'OFFSET'
        self._keys = _bevel_mode_keys(context)
        self._show_shortcuts = _qui.key_panels_shown()
        self._timer = context.window_manager.event_timer_add(0.25, window=win)
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        bev = _running_bevel(self._win)
        if bev is None:
            self._end(context)
            return {'CANCELLED', 'PASS_THROUGH'}   # (its bevel done: this goes too, the event on as if it weren't here)
        if event.value == 'PRESS' and not getattr(event, 'is_repeat', False):
            if event.type == 'R' and not (event.ctrl or event.alt or event.shift or event.oskey):
                # R: the profile back to a round and the mouse off it. R is Blender's own "width" key in its Bevel
                # Modal Map (km.py), so Blender's bevel puts the mouse on the width from where it is; it builds the
                # bevel on mouse moves only, so the cursor goes a pixel over to show the new profile at once
                try:
                    bev.properties.profile = _BLENDER_ROUND
                except Exception as ex:
                    print(F'MeshWorks: Bevel: the profile not reset: {ex}')
                self._mode = 'OFFSET'
                self._nudge(context, event)
            elif not (event.ctrl or event.alt) and event.type in self._keys:
                self._mode = self._keys[event.type]
            if context.area:
                context.area.tag_redraw()
        return {'PASS_THROUGH'}

    def _nudge(self, context, event):
        '''The cursor a pixel over: only well inside the view (near its edge the drag wraps the cursor round, and it
           isn't where the event says).'''
        r = context.region
        x, y = event.mouse_x, event.mouse_y
        if r is None or not (r.x + 8 <= x < r.x + r.width - 8 and r.y + 8 <= y < r.y + r.height - 8):
            return
        try:
            self._win.cursor_warp(x + 1, y)
        except Exception:
            pass

    def _end(self, context):
        from . import ot
        ot._remove_hud_handler(self, context)
        t = getattr(self, '_timer', None)
        if t is not None:
            try:
                context.window_manager.event_timer_remove(t)
            except Exception:
                pass
            self._timer = None

    def cancel(self, context):
        self._end(context)

    def _draw_hud(self, context):
        # its key list while P is on, when the key panels are (Ryuu, 2026-12-04: "when you go Control B or Control W
        # and P, I want H menu to pop as long as it's turned on"); H is Blender's own Harden Normals here, so the panel
        # stays as H last left it in the MeshWorks tools
        if self._mode != 'PROFILE' or not self._show_shortcuts or _running_bevel(self._win) is None:
            return
        from . import ot
        ot._draw_shortcuts_box(context, 'BEVEL', self._SHORTCUTS, True)


_CLASSES = (MESHWORKS_OT_topo_pacman, MESHWORKS_OT_blender_bevel)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
