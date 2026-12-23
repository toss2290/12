'''Bool Cleanup (Ryuu, 2026-11-05: "we could use automatic Boolean cleanup tool like in Mesh Machine ... You select the
loop, with alt click, and then you just use a Boolean cleanup tool"; of my take on it, "Yes, build it"): a cut's rim,
chopped up where the surface's own edges crossed it — his sphere's round hole had 83 rim edges from 0.5 mm to 18 cm, its
MW Bevel strip uneven along them — evened out.

Of the rim's vertices, the ones a side's own edges leave from are kept (by default the cut's side: the cutter's,
evenly spaced) with every corner; each other one, within reach of a kept one along the rim, is merged into the nearest.
The surface's edges that met the rim there end at the kept vertex instead. A side's "own" edge is a real one: its faces
meet at an angle (a face only split flat by the boolean has none).

Which rims: in Edit Mode the selected edges (Alt + click the rim); with none selected — or in Object Mode — every rim
the mesh has, found by Bool AutoShade's kept surface (a face on it is the surface, the rest are walls: a rim is where the
two meet). Behaviour only, as machin3.io's docs describe MESHmachine's Boolean Cleanup (a loop's vertices fixed by the
edges of one side, the rest merged within a threshold) — none of its code.

Q > Bool Cleanup (the Clean Mesh section), a modal: Scroll the reach, F the side kept, LMB done, RMB as it was.'''
import math
import statistics

import bmesh
import bpy
from bpy import props
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import qui as _qui

_CORNER = math.radians(30.0)      # a rim turning more than this at a vertex: a corner, always kept
_CREASE = math.radians(0.5)       # a side's edge is a real one where its faces meet at more than this
_TOL = 1e-3                       # on the kept surface: within this part of the mesh's size (its bounding box diagonal)
_FACING = math.cos(math.radians(30.0))
_STEP = 1.25                      # Scroll: the reach x / ÷ this


def _ot():
    from . import ot
    return ot


def _nt():
    from . import nt
    return nt


# ─── the rims ─────────────────────────────────────────────────────────────────

_TWIN = {'key': None, 'tree': None, 'at': {}}   # the kept surface's BVH and the points looked up on it (_twin_tree)


def _twin_tree(obj):
    '''Bool AutoShade's kept surface of obj as a BVH, and the points already looked up on it ({point: find_nearest's
       hit}) — built once while the twin's mesh stays the same: a Ctrl + click looked it up from scratch six times a
       run, a run each Scroll tick (2 s a tick on an 18k-vertex sphere). (None, None) with none kept.'''
    tw = _nt().twin_of(obj)
    if tw is None or tw.data is None or not len(tw.data.polygons):
        return None, None
    me = tw.data
    vs = me.vertices
    key = (me.as_pointer(), len(vs), len(me.polygons),
           tuple(tuple(round(c, 6) for c in vs[i].co) for i in (0, len(vs) // 2, len(vs) - 1)))
    if _TWIN['key'] != key or len(_TWIN['at']) > 500000:
        _TWIN['key'] = key
        _TWIN['tree'] = BVHTree.FromPolygons([v.co.copy() for v in vs], [tuple(p.vertices) for p in me.polygons])
        _TWIN['at'] = {}
    return _TWIN['tree'], _TWIN['at']


def _size(bm):
    '''The diagonal of bm's bounding box (at least a millionth): the length tolerances scale with it.'''
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    if not xs:
        return 1e-3
    return max(math.dist((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))), 1e-3)


def _nearest(tree, at, p):
    '''tree.find_nearest(p), each point looked up once (by its exact coordinates: a vertex that hasn't moved is the
       same key; rounding them in Python cost more than the look-up saved).'''
    k = p.to_tuple()
    hit = at.get(k)
    if hit is None:
        hit = at[k] = tree.find_nearest(p)
    return hit


def _surface_faces(obj, bm):
    '''The faces of bm on obj's kept surface (Bool AutoShade's twin: the surface before the cuts) — every vertex within
       a thousandth of the size of it, its middle within ten (a cut's flat cap has every corner on its rim, on the
       surface, and its middle far off it: his Sphere's top, 2026-11-05 — as Bool AutoShade's v11), the face facing as
       it does — or None when obj has none.'''
    nt = _nt()
    if not bm.verts:
        return None
    tree, at = _twin_tree(obj)
    if tree is None:
        return None
    tol = _size(bm) * _TOL
    # (a Subdivision Surface on obj: its vertices on the round count too — Bool Cleanup puts them there,
    # round_for_subd, up to 9 mm off the flat faces on his sphere: read as walls, the next click found its rims there)
    smooth = _smooth_cached(obj) if nt._subd(obj)[0] else None
    near = {}   # (each vertex: how far off the surface, the surface's normal there)
    for v in bm.verts:
        hit = _nearest(tree, at, v.co)
        if hit[0] is None:
            near[v] = (float('inf'), None)
            continue
        d = hit[3]
        if d > tol and smooth is not None:
            d = min(d, (smooth.on(v.co) - v.co).length)
        near[v] = (d, hit[1])
    big = 20.0 * tol
    off = {v for v, (d, _n) in near.items() if d > tol}
    long_e = {e for e in bm.edges if e.calc_length() > big}
    out = set()
    for f in bm.faces:
        vs = f.verts
        if not off.isdisjoint(vs):
            continue
        n0 = near[vs[0]][1]
        if (n0 is None or f.normal.dot(n0) <= _FACING or len(vs) > 4
                or not long_e.isdisjoint(f.edges)):
            # (its middle on the surface and facing as the surface does there: a big face — a flat cap has every
            # corner on its rim — or one that doesn't face as a corner's does: judged by its middle, as it always was —
            # a 1 cm2 sliver on his crescent's rim faced 35 deg off at a corner, 26 at its middle)
            hit = _nearest(tree, at, f.calc_center_median())
            if hit[0] is None or hit[3] >= 10.0 * tol or f.normal.dot(hit[1]) <= _FACING:
                continue
        out.add(f)
    return out


def _chains(edges):
    '''The edges as chains of vertices: ([v0, v1, ...], closed). A chain ends where three or more of the edges meet.'''
    vedges = {}
    for e in edges:
        for v in e.verts:
            vedges.setdefault(v, []).append(e)
    seen, out = set(), []
    for e0 in edges:
        if e0 in seen:
            continue
        seen.add(e0)
        a, b = e0.verts
        fwd, v, prev, closed = [a, b], b, e0, False
        while len(vedges[v]) == 2:
            e = vedges[v][0] if vedges[v][1] is prev else vedges[v][1]
            if e in seen:
                closed = e is e0
                break
            seen.add(e)
            v, prev = e.other_vert(v), e
            if v is a:
                closed = True
                break
            fwd.append(v)
        if not closed:
            back, v, prev = [], a, e0
            while len(vedges[v]) == 2:
                e = vedges[v][0] if vedges[v][1] is prev else vedges[v][1]
                if e in seen:
                    break
                seen.add(e)
                v, prev = e.other_vert(v), e
                back.append(v)
            fwd = back[::-1] + fwd
        out.append((fwd, closed))
    return out


def _edge(a, b):
    for e in a.link_edges:
        if e.other_vert(a) is b:
            return e
    return None


def _left_face(e, a, b):
    '''The face of e that runs a -> b.'''
    for lp in e.link_loops:
        if lp.vert is a and lp.link_loop_next.vert is b:
            return lp.face
    return None


def _side_edges(v, e_in, e_out, f):
    '''The edges at v between the rim's e_in and e_out on face f's side (f: a face of e_in).'''
    out, e = [], e_in
    for _ in range(256):
        nxt = next((x for x in f.edges if x is not e and v in x.verts), None)
        if nxt is None or nxt is e_out:
            return out
        out.append(nxt)
        fs = [g for g in nxt.link_faces if g is not f]
        if len(fs) != 1:
            return out
        f, e = fs[0], nxt
    return out


def _real(e):
    '''An edge of the shape itself: its faces meet at an angle (or it borders an opening) — not a flat split.'''
    fs = e.link_faces
    return len(fs) != 2 or fs[0].normal.angle(fs[1].normal, 0.0) > _CREASE


def _gaps(s, total, keep, closed):
    ks = sorted(keep)
    if len(ks) < 2:
        return []
    g = [s[ks[k + 1]] - s[ks[k]] for k in range(len(ks) - 1)]
    if closed:
        g.append(total - s[ks[-1]] + s[ks[0]])
    return g


def _rim_of(bm, edges, surface):
    """The rim out of the selected edges: Alt + click in vertex select mode selects every edge between two of the
       rim's vertices too — the short ones across between them broke his crescent's rim into ten open bits, and the
       loop found nothing to go round (Ryuu, 2026-11-06: "it doesn't work at all ... When I scroll my mouse, doesn't
       move"). With a kept surface, the edges between it and the rest; then, where a vertex still has more than two,
       the flattest go (a rim is a crease, an edge across between two of its vertices isn't)."""
    if surface:
        border = [e for e in edges if (e.link_faces[0] in surface) != (e.link_faces[1] in surface)]
        if len(border) >= 3:
            edges = border
    keep = set(edges)
    for _round in range(8):
        at = {}
        for e in keep:
            for v in e.verts:
                at.setdefault(v, []).append(e)
        extra = [es for es in at.values() if len(es) > 2]
        if not extra:
            break
        for es in extra:
            es = [e for e in es if e in keep]
            for e in sorted(es, key=lambda x: abs(x.calc_face_angle(0.0)))[:len(es) - 2]:
                keep.discard(e)
    return [e for e in edges if e in keep]


def plan(obj, bm, selected=False, out=None):
    '''What Bool Cleanup works on, from bm (obj's mesh as it is): one entry per rim — its vertices' indices, where
       each lies along it, closed or not, the vertices kept for each side (keep[0]: the cut's side when the kept
       surface tells it, else the side whose kept vertices lie most evenly; keep[1]: the other). selected: the
       selected edges (Edit Mode), else every rim of the kept surface. ([], why) when there's nothing to work on.
       out (a dict): the kept surface's faces put in it as 'surface', for the caller to use as they are.'''
    bm.verts.index_update()
    bm.faces.ensure_lookup_table()
    surface = _surface_faces(obj, bm)
    if out is not None:
        out['surface'] = surface
    tol = _size(bm) * _TOL
    if selected:
        edges = _rim_of(bm, [e for e in bm.edges if e.select and len(e.link_faces) == 2], surface)
        if not edges:
            return [], 'select the rim first (Alt + click it)'
    else:
        if surface is None:
            return [], 'go to Edit Mode and select the rim first (Alt + click it)'
        edges = [e for e in bm.edges if len(e.link_faces) == 2
                 and ((e.link_faces[0] in surface) != (e.link_faces[1] in surface))]
        if not edges:
            return [], 'apply the cut first'
    out = []
    for verts, closed in _chains(edges):
        n = len(verts)
        if n < 3:
            continue
        nseg = n if closed else n - 1
        segs = [_edge(verts[i], verts[(i + 1) % n]) for i in range(nseg)]
        if any(e is None or len(e.link_faces) != 2 for e in segs):
            continue
        left = [_left_face(e, verts[i], verts[(i + 1) % n]) for i, e in enumerate(segs)]
        if any(f is None for f in left):
            continue
        s = [0.0]
        for e in segs[:n - 1]:
            s.append(s[-1] + e.calc_length())
        total = s[-1] + (segs[-1].calc_length() if closed else 0.0)
        kept = [set(), set()]   # [left side's, right side's]
        corners = set()
        for i, v in enumerate(verts):
            if not closed and i in (0, n - 1):
                corners.add(i)   # (an open rim's ends stay)
                continue
            e_in, e_out = segs[(i - 1) % nseg], segs[i % nseg]
            d1 = v.co - verts[(i - 1) % n].co
            d2 = verts[(i + 1) % n].co - v.co
            if d1.length > 1e-12 and d2.length > 1e-12 and d1.angle(d2, 0.0) > _CORNER:
                corners.add(i)
            lside = _side_edges(v, e_in, e_out, left[(i - 1) % nseg])
            rim_here = {e_in, e_out}
            rside = [e for e in v.link_edges if e not in rim_here and e not in lside]
            if any(_real(e) for e in lside):
                kept[0].add(i)
            if any(_real(e) for e in rside):
                kept[1].add(i)
        own = [len(k) for k in kept]   # (each side's own: before the corners every side keeps)
        kept = [k | corners for k in kept]
        # the cut's side: its faces off the kept surface
        if surface is not None:
            walls_left = sum(1 for f in left if f not in surface)
            cut_side = 0 if walls_left * 2 >= len(left) else 1
        else:
            def spread(k):
                g = _gaps(s, total, k, closed)
                if len(g) < 2:
                    return float('inf')
                m = statistics.mean(g)
                return statistics.pstdev(g) / m if m > 0 else float('inf')
            cut_side = min((0, 1), key=lambda k: (round(spread(kept[k]), 3), len(kept[k])))
        # keep[0], the side whose vertices hold the rim's shape (kept as clicked, the lock's to guard): the cut's —
        # the cutter's vertices, its walls' edges running down from them — unless it has none of its own along the
        # rim (a flat cap across a curved surface: corners only), then the surface's (its edges hold the ring's curve)
        first = cut_side if own[cut_side] or not own[1 - cut_side] else 1 - cut_side
        out.append({'idx': [v.index for v in verts], 's': s, 'total': total, 'closed': closed,
                    'keep': (kept[first], kept[1 - first]), 'known': surface is not None,
                    'cut_left': cut_side == 0, 'co': [v.co.copy() for v in verts], 'tol': tol})
    if not out:
        return [], 'select a whole rim (Alt + click it)'
    return out, ''


def default_reach(obj, rims):
    '''Twice MW Bevel's width (a rim's edges shorter than that make its bevel uneven) — with no bevel, a quarter of the
       usual gap between the kept vertices.'''
    b = obj.modifiers.get('MW Bevel')
    if b is not None and b.type == 'BEVEL' and b.offset_type != 'PERCENT' and b.width > 1e-6:
        return 2.0 * b.width
    gaps = [g for r in rims for g in _gaps(r['s'], r['total'], r['keep'][0], r['closed'])]
    return 0.25 * statistics.median(gaps) if gaps else 0.01


def _targets(rim, keep, reach):
    '''{vertex index: the kept index it merges into} for one rim.'''
    s, total, closed, idx = rim['s'], rim['total'], rim['closed'], rim['idx']
    n = len(idx)
    ks = sorted(keep)
    if len(ks) < (3 if closed else 2):
        return {}
    out = {}
    j = 0
    for i in range(n):
        if i in keep:
            continue
        while j < len(ks) and ks[j] < i:
            j += 1
        nxt = ks[j] if j < len(ks) else (ks[0] if closed else None)
        prv = ks[j - 1] if j > 0 else (ks[-1] if closed else None)
        best = None
        if prv is not None:
            d = s[i] - s[prv] if prv < i else s[i] + total - s[prv]
            best = (d, prv)
        if nxt is not None:
            d = s[nxt] - s[i] if nxt > i else s[nxt] + total - s[i]
            if best is None or d < best[0]:
                best = (d, nxt)
        if best is not None and best[0] <= reach:
            out[i] = best[1]
    # the ones left, further than reach from any kept one but closer than it to each other (two of the surface's
    # edges crossing a long stretch of the rim a millimetre apart: the 1 mm edge between them stayed): each such run
    # merged into the one nearest its middle — every rim edge then reach long at least, but between two kept ones
    rest = [i for i in range(n) if i not in keep and i not in out]
    if len(rest) < 2:
        return out
    runs, run = [], [rest[0]]
    for a, b in zip(rest, rest[1:]):
        if s[b] - s[a] < reach:
            run.append(b)
        else:
            runs.append(run)
            run = [b]
    runs.append(run)
    if closed and len(runs) > 1 and total - s[rest[-1]] + s[rest[0]] < reach:
        runs[0] = runs.pop() + runs[0]   # (a run across the rim's start)
    for run in runs:
        if len(run) < 2:
            continue
        pos = [s[i] for i in run]
        for k in range(1, len(pos)):
            if pos[k] < pos[k - 1]:
                pos[k] += total   # (past the rim's start)
        mid = 0.5 * (pos[0] + pos[-1])
        rep = run[min(range(len(run)), key=lambda k: abs(pos[k] - mid))]
        for i in run:
            if i != rep:
                out[i] = rep
    return out


def _groups(rim, reaches):
    """The rim's vertices that become one, from each side's reach — reaches (Outer, Inner): Outer, every vertex keep[0]
       doesn't keep slides into the nearest it does (the cutter's: the surface's crossings go); Inner, the other way
       round (into keep[1]); 0, that side off. Each side has its own (Ryuu, 2026-11-05: "maybe you want larger bevel
       on one side, smaller on the other"; F switches the side Scroll sets, both stay). [(members, into)]: into, the
       member whose place they all take — or a point halfway, where the two sides pull into each other (two grids
       meeting at a union's seam: "if there's geometry that needs to be connected from both sides")."""
    maps = [_targets(rim, rim['keep'][side], reaches[side]) if reaches[side] > 0 else {} for side in (0, 1)]
    for i in [i for i in maps[1] if i in maps[0]]:
        del maps[1][i]   # (a vertex neither side keeps goes one way only: Outer's — else it could join two kept ones)
    up = {}

    def find(x):
        root = x
        while up.get(root, root) != root:
            root = up[root]
        while up.get(x, x) != root:
            up[x], x = root, up[x]
        return root

    pulled = set()
    for m in maps:
        for i, j in m.items():
            up.setdefault(i, i)
            up.setdefault(j, j)
            ri, rj = find(i), find(j)
            if ri != rj:
                up[ri] = rj
            pulled.add(j)
    groups = {}
    for x in up:
        groups.setdefault(find(x), []).append(x)
    both = rim['keep'][0] & rim['keep'][1]
    out = []
    for members in groups.values():
        fixed = [k for k in members if k in both]
        anchors = [k for k in members if k in pulled]
        if fixed:
            out.append((members, fixed[0]))      # (one both sides keep: it stays, the rest come to it)
        elif len(anchors) == 1:
            out.append((members, anchors[0]))
        else:
            P = rim['co']
            out.append((members, sum((P[k] for k in anchors), Vector()) / len(anchors)))
    return out


def apply_plan(bm, rims, reach, flip=False, stats=None, reach_inner=0.0):
    '''Merge each rim's groups (_groups) into one vertex each: reach the Outer side's, reach_inner the Inner side's
       (0: off); flip, the Inner side alone at reach (F as it was). bm: the mesh the plan was made from, as it was. How
       many merged.'''
    reaches = (0.0, reach) if flip else (reach, reach_inner)
    bm.verts.ensure_lookup_table()
    tm, moves = {}, []
    for r in rims:
        for members, into in _groups(r, reaches):
            if isinstance(into, int):
                rep = bm.verts[r['idx'][into]]
            else:
                rep = bm.verts[r['idx'][members[0]]]
                moves.append((rep, into))
            for k in members:
                v = bm.verts[r['idx'][k]]
                if v is not rep:
                    tm[v] = rep
    for v, p in moves:
        v.co = p
    if stats is not None:
        stats['moved'] = stats.get('moved', 0) + len(moves)
    if not tm:
        if moves:
            bm.normal_update()
        return 0
    bmesh.ops.weld_verts(bm, targetmap=tm)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=bm.edges[:])
    bm.normal_update()
    return len(tm)


def merge_view(obj, rims, reach, flip=False, reach_inner=0.0):
    """Where Bool Cleanup merges, to draw while it runs (Ryuu, 2026-11-05: "I wanna see highlights of points that were
       merged ... you can highlight it in yellow. That's it"): 'into' each point vertices merge into (world points,
       the rims as they were), 'merged' how many go."""
    reaches = (0.0, reach) if flip else (reach, reach_inner)
    mw = obj.matrix_world
    into, n = set(), 0
    for r in rims:
        for members, to in _groups(r, reaches):
            n += len(members) - 1
            into.add(tuple(mw @ (r['co'][to] if isinstance(to, int) else to)))
    return {'into': sorted(into), 'merged': n}


def _view_color():
    '''(colour, its name): the prefs' Highlight Color (the lit Bool Snap dots'; yellow by default).'''
    from .qui import _prefs
    k = getattr(_prefs(), 'bool_cursor_color', 'YELLOW')
    return (*_ot()._bool_cursor_color(), 1.0), ('Highlight' if k == 'CUSTOM' else k.title())


def _draw_merge_view(view):
    """A yellow dot (the prefs' Highlight Color) on each point vertices merge into, in the 3D view (POST_VIEW), the ones
       behind the mesh hidden by it, a dark rim round each so it reads on a light one."""
    import gpu
    from gpu_extras.batch import batch_for_shader
    if not view or not view['into']:
        return
    col, _name = _view_color()
    pos = view['into']
    gpu.state.blend_set('ALPHA')
    rv3d = bpy.context.region_data
    if rv3d is not None:
        # (the mesh hides the ones behind it — a seam's far side showed through, its dots seeming to float on the
        # other sphere — each nudged a hair toward the eye so the surface it sits on doesn't)
        vi = rv3d.view_matrix.inverted()
        eye, back = vi.translation, vi.to_3x3() @ Vector((0.0, 0.0, 1.0))
        eps = rv3d.view_distance * 0.01   # (0.4 %: a dot down in a union's crease came out half hidden)
        pos = [tuple(Vector(p) + ((eye - Vector(p)).normalized() if rv3d.is_perspective else back) * eps)
               for p in pos]
        gpu.state.depth_test_set('LESS_EQUAL')
    else:
        gpu.state.depth_test_set('NONE')
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    sh.bind()
    gpu.state.point_size_set(13.0)
    sh.uniform_float('color', (0.0, 0.0, 0.0, 0.6))
    batch_for_shader(sh, 'POINTS', {'pos': pos}).draw(sh)
    gpu.state.point_size_set(9.0)
    sh.uniform_float('color', col)
    batch_for_shader(sh, 'POINTS', {'pos': pos}).draw(sh)
    gpu.state.point_size_set(1.0)   # (no getter: 1 is Blender's default)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')


# ─── the clean loop: Bool Cleanup's Ctrl + click ──────────────────────────────
# (Ryuu, 2026-11-05: "a tool ... that creates a loop of clean topo and pushes other topo away ... then
# with normal transfer on this will work"; his Sphere.001: 20 of the 72 faces along its rims shallower than its 3.5 cm
# bevel, the thinnest 4.5 mm — MW Bevel bunched up there, its highlight uneven)

_SHARP = math.radians(30.0)   # an edge of the shape (a rim, a corner): the loop never eats across it


def _kept(obj):
    '''Bool AutoShade's kept surface of obj (its twin's mesh: the surface before the cuts) as a BVH, or None.'''
    return _twin_tree(obj)[0]


def _on_kept(tree, p):
    '''The nearest point on the kept surface, and its normal there.'''
    hit = tree.find_nearest(p)
    return (hit[0], hit[1]) if hit[0] is not None else (p, None)


def _fan_normal(v, f0):
    """The normal at v of f0's smooth fan: the faces round v reached from f0 without crossing an edge sharper than
       _SHARP (or an open one), their normals by area."""
    seen, todo, acc = {f0}, [f0], Vector()
    while todo:
        f = todo.pop()
        acc += f.normal * f.calc_area()
        for e in f.edges:
            if v not in e.verts or len(e.link_faces) != 2 or e.calc_face_angle(0.0) > _SHARP:
                continue
            for g in e.link_faces:
                if g not in seen:
                    seen.add(g)
                    todo.append(g)
    return acc.normalized() if acc.length > 1e-12 else f0.normal.copy()


class _Smooth:
    """The kept surface as a Subdivision Surface rounds it, not flat across its faces: each point the blend of its
       triangle's corners' tangent planes, halfway (Phong's, a sphere to second order), the corners' normals split
       where its faces meet at more than _SHARP (a box's flat sides stay flat)."""

    def __init__(self, me):
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.normal_update()
        bm.verts.index_update()
        self.tris = [([l.vert.co.copy() for l in f.loops], [_fan_normal(l.vert, f) for l in f.loops])
                     for f in bm.faces]
        self.tree = BVHTree.FromPolygons([v.co.copy() for v in bm.verts], [[v.index for v in f.verts]
                                                                            for f in bm.faces])
        bm.free()

    def on(self, p):
        from mathutils.interpolate import poly_3d_calc
        loc, _n, i, _d = self.tree.find_nearest(p)
        if loc is None:
            return p
        cos, ns = self.tris[i]
        q = Vector()
        for w, c, n in zip(poly_3d_calc(cos, loc), cos, ns):
            q += (loc - n * (loc - c).dot(n)) * w
        return loc.lerp(q, 0.5)


def _smooth_of(obj):
    """obj's kept surface as a Subdivision Surface rounds it (_Smooth), or None (no kept surface)."""
    tw = _nt().twin_of(obj)
    if tw is None or tw.data is None or not len(tw.data.polygons):
        return None
    return _Smooth(tw.data)


_SMOOTH = {}   # (twin's mesh's name, its counts, a corner) -> its _Smooth


def _smooth_cached(obj):
    """_smooth_of, kept while the twin's mesh is the same."""
    tw = _nt().twin_of(obj)
    if tw is None or tw.data is None or not len(tw.data.polygons):
        return None
    me = tw.data
    key = (me.name, len(me.vertices), len(me.polygons), tuple(round(x, 6) for x in me.vertices[0].co))
    sm = _SMOOTH.get(key)
    if sm is None:
        if len(_SMOOTH) > 8:
            _SMOOTH.clear()
        sm = _SMOOTH[key] = _Smooth(me)
    return sm


def round_for_subd(obj, bm, smooth):
    """With a Subdivision Surface on obj: every vertex with a face on the kept surface — each rim's, and the
       surface's own — put on the kept surface as the Subdivision Surface rounds it, not on its flat faces; the kept
       surface's own vertices stay where they are (Ryuu, 2026-11-05: his sphere's rim and loop sat 5-8 mm inside its
       round, each a different depth, the Subdivision Surface turned it into a wobbly lip). Straight out onto it:
       moved up its wall instead (the hole's exact round kept) the lip stayed wobbly; straight out it comes out smooth,
       the hole ~2 mm wider at its rim, nothing a Subdivision Surface shows. How many moved."""
    surface = _surface_faces(obj, bm) or set()
    if not surface:
        return 0
    goes = {}
    for v in bm.verts:
        if any(f in surface for f in v.link_faces):
            p = smooth.on(v.co)
            if (p - v.co).length > 1e-7:
                goes[v] = p
    for v, p in goes.items():
        v.co = p
    if goes:
        bm.normal_update()
    return len(goes)


def _newell(cos):
    '''A polygon's normal from its corners (any shape, as long as it isn't empty): unnormalized.'''
    nx = ny = nz = 0.0
    m = len(cos)
    for k in range(m):
        a, b = cos[k], cos[(k + 1) % m]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    return Vector((nx, ny, nz))


def _faces_tree(bm, faces):
    '''A BVH of these faces of bm, as they are now.'''
    bm.verts.index_update()
    return BVHTree.FromPolygons([v.co.copy() for v in bm.verts], [tuple(v.index for v in f.verts) for f in faces])


# ─── the loop (Ctrl + click): the topology round the rim eaten, not pushed ────
#
# (Ryuu, 2026-11-06: "we don't want to push the topology, because when you push the topology, you're going to distort
# it. You want to replace it, kind of like spill over it and eat it, dissolve it like with acid"; "these loops ... will
# not be moved. Just simply they're going to be partially replaced"; "the offset cut system needs to work on both
# sides". The loop as it was pushed the surface's vertices off their places — a dent in the round — and laid the
# other side's square to the rim, dragging a cutter's own edges sideways.) On each side a line is cut into the faces
# the loop's width from the rim; what lies between it and the rim goes and a quad per rim edge takes its place.
# Nothing past the line moves. Where a rim vertex has one edge of its own on that side (a cylinder's, across its
# wall), the loop's vertex is where the line crosses it: that edge stays as straight as it was.

_ON_LINE = 0.05   # a vertex this part of the loop's width off its line is on it (no sliver of a face beside it)
_WHY = None       # (tests: a list — each round's reasons the loop didn't fit get added to it)
_NARROW = 3       # where the loop can't fit: halved there up to this many times, else that rim gets none on that side
_LEAVES = 2.0     # a rim vertex's own edge carries the loop only if the line crosses it within this many widths
                  # of the rim (it leaves the rim at 30 deg or more, not alongside it)


class _RimField:
    '''How far a point is from the rims, and where along them — the nearest point of any rim's segments: which rim,
       which segment, how far along it, its place along the rim — and the loop's width there (each rim vertex has its
       own: between two, theirs blended).'''

    def __init__(self, rims, widths):
        from mathutils.kdtree import KDTree
        self.widths = widths
        self.segs, self.total, self.vs, lens = [], [], [], []
        for r, (pts, closed) in enumerate(rims):
            n, s, at = len(pts), 0.0, []
            for i in range(n if closed else n - 1):
                a, b = pts[i], pts[(i + 1) % n]
                ln = (b - a).length
                self.segs.append((a, b, r, i, s, ln))
                at.append(s)
                lens.append(ln)
                s += ln
            if not closed:
                at.append(s)
            self.total.append(s)
            self.vs.append(at)   # (each rim vertex's place along it)
        ws = [w for ww in widths for w in ww if w > 0]
        step = max(0.5 * min(statistics.median(lens) if lens else 1.0, min(ws) if ws else 1.0), 1e-5)
        self.samples = []
        for k, (a, b, _r, _i, _s, ln) in enumerate(self.segs):
            m = max(1, int(math.ceil(ln / step)))
            self.samples += [(a.lerp(b, j / m), k) for j in range(m + 1)]
        self.kd = KDTree(max(1, len(self.samples)))
        for j, (p, _k) in enumerate(self.samples):
            self.kd.insert(p, j)
        self.kd.balance()

    def at(self, p):
        '''(distance, rim, the segment's first vertex, how far along the segment 0..1, the place along the rim).'''
        best, seen = None, set()
        for _co, j, _d in self.kd.find_n(p, 8):
            k0 = self.samples[j][1]
            for k in (k0 - 1, k0, k0 + 1):
                if k in seen or not 0 <= k < len(self.segs):
                    continue
                seen.add(k)
                a, b, r, i, s, ln = self.segs[k]
                ab = b - a
                t = 0.0 if ln < 1e-12 else min(1.0, max(0.0, (p - a).dot(ab) / (ln * ln)))
                d = (p - a - ab * t).length
                if best is None or d < best[0]:
                    best = (d, r, i, t, s + t * ln)
        return best

    def width(self, r, i, t):
        w = self.widths[r]
        return w[i] * (1.0 - t) + w[(i + 1) % len(w)] * t

    def f(self, p):
        '''How far p is past the loop's line (under 0: between the line and the rim — eaten), and the width there.'''
        d, r, i, t, _s = self.at(p)
        w = self.width(r, i, t)
        return d - w, w


def _crossings(field, a, b, fa, fb, wmin, la, lb):
    '''Where the loop's line crosses the edge a -> b (fractions along it, in order). fa, fb: field.f at its ends; la,
       lb: their labels (an end on the line is that crossing itself: none beside it).'''
    ln = (b - a).length
    if ln < 1e-12:
        return []
    if (fa < 0) == (fb < 0) and abs(fa) + abs(fb) > 1.5 * ln:
        return []   # (both ends one side, too far off the line to dip across it in between)
    m = min(64, max(2, int(math.ceil(ln / (0.3 * wmin)))))
    ts = [j / m for j in range(m + 1)]
    vals = [fa] + [field.f(a.lerp(b, t))[0] for t in ts[1:-1]] + [fb]
    out = []
    for j in range(m):
        if (vals[j] < 0) == (vals[j + 1] < 0):
            continue
        lo, hi, neg = ts[j], ts[j + 1], vals[j] < 0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if (field.f(a.lerp(b, mid))[0] < 0) == neg:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    tol = 2.0 * _ON_LINE * wmin / ln
    out = [t for t in out if not ((la == 0 and t < tol) or (lb == 0 and t > 1.0 - tol))]
    keep, k = [], 0
    while k < len(out):   # (two a hair apart: the line grazing the edge — neither)
        if k + 1 < len(out) and out[k + 1] - out[k] < tol:
            k += 2
            continue
        keep.append(out[k])
        k += 1
    return keep


def _face_cuts(face, lab, field, chords):
    '''How the loop's line cuts face: ('in', []) all eaten, ('out', []) none, or ('cut', [(a, b)]) the chords that cut
       it — between its vertices on the line, each cutting off a run on the side its middle isn't (a face whose middle
       is eaten keeps its eaten part whole: its corners past the line are cut off, and the other way round). chords:
       the edges cut so far (their middles say nothing).'''
    vs = [lp.vert for lp in face.loops]
    n = len(vs)
    el = []   # (vertex or None, label): its corners, and between two on the line the edge's middle
    for k in range(n):
        v, w = vs[k], vs[(k + 1) % n]
        el.append((v, lab.get(v, 1)))
        if lab.get(v, 1) == 0 and lab.get(w, 1) == 0:
            e = _edge(v, w)
            if e is not None and e not in chords:
                el.append((None, -1 if field.f((v.co + w.co) * 0.5)[0] < 0 else 1))
    sides = {x for _v, x in el if x != 0}
    mid_in = field.f(face.calc_center_median())[0] < 0
    if len(sides) < 2:
        return ('in' if (sides == {-1} or (not sides and mid_in)) else 'out'), []
    m = len(el)
    trans = []
    for k, (v, x) in enumerate(el):
        if v is None or x != 0:
            continue
        before = next(el[(k - j) % m][1] for j in range(1, m) if el[(k - j) % m][1] != 0)
        after = next(el[(k + j) % m][1] for j in range(1, m) if el[(k + j) % m][1] != 0)
        if before != after:
            trans.append((v, after))
    if len(trans) < 2:
        return ('in' if mid_in else 'out'), []
    cut = 1 if mid_in else -1
    return 'cut', [(v, trans[(j + 1) % len(trans)][0]) for j, (v, after) in enumerate(trans) if after == cut]


def _piece_side(g, lab, field, chords):
    '''A face the line cut: -1 eaten, 1 kept, 0 both (not cut through).'''
    vs = [lp.vert for lp in g.loops]
    xs = {lab.get(v, 1) for v in vs} - {0}
    if len(xs) == 1:
        return xs.pop()
    if xs:
        return 0
    segs = set()
    for k, v in enumerate(vs):
        w = vs[(k + 1) % len(vs)]
        e = _edge(v, w)
        if e is not None and e not in chords:
            segs.add(-1 if field.f((v.co + w.co) * 0.5)[0] < 0 else 1)
    if len(segs) == 1:
        return segs.pop()
    return -1 if field.f(g.calc_center_median())[0] < 0 else 1


def _fixed(e, side, width):
    '''An edge the loop mustn't eat across: one of the shape's (its faces meet past _SHARP — and it's no sliver: half
       the loop's width long at least, between two faces of a quarter of its width squared: his crescent's rim had a 14
       mm triangle of 1 cm2 at a 35 deg crease, read as an edge of the shape it blocked the whole rim), an opening's, or
       one this side shares with another (a rim the loop isn't laid round).'''
    fs = e.link_faces
    if len(fs) != 2:
        return True
    if (fs[0] in side) != (fs[1] in side):
        return True
    if abs(e.calc_face_angle_signed(0.0)) <= _SHARP:
        return False
    return e.calc_length() >= 0.5 * width and min(f.calc_area() for f in fs) >= 0.25 * width * width


def _restore(bm, snap):
    me = bpy.data.meshes.new('.mw_bool_cleanup_restore')
    snap.to_mesh(me)
    bm.clear()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)


def _eat(bm, rims, side, ref, width, swap, skip, mark=None):
    '''One side's loop round every closed rim (rims: plan's) not in skip: ('ok', quads, eaten, narrowed) — or ('fail',
       rim) when a rim's couldn't be closed (bm then half done: the caller puts it back). side: that side's faces (a
       set, grown as they're cut); ref: its surface (a BVH) the loop's new vertices are laid on.'''
    hold = bm.edges.layers.bool.get(_ot()._CONNECTOR_TAG)
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    mlay = bm.faces.layers.int.get(mark) if mark else None
    # (a kept surface: Bool AutoShade's side of each new quad too, as mark's — 2026-11-19: with none, the next look
    # took 50 of the loop's 55 for walls, their middles off the kept surface's facets: never grafted when edited)
    nlay = bm.faces.layers.int.get(_nt()._SIDE_KEY)
    jobs = {}
    for ri, r in enumerate(rims):
        if not r['closed'] or ri in skip:
            continue
        verts = [bm.verts[i] for i in r['idx']]
        n = len(verts)
        segs = [_edge(verts[i], verts[(i + 1) % n]) for i in range(n)]
        if any(e is None or len(e.link_faces) != 2 for e in segs):
            continue
        lefts = [_left_face(e, verts[i], verts[(i + 1) % n]) for i, e in enumerate(segs)]
        if any(f is None for f in lefts):
            continue
        rights = [next(f for f in e.link_faces if f is not lefts[i]) for i, e in enumerate(segs)]
        # (the loop's side: the rim edges' left faces, or their right — whichever are this side's all round)
        if all(f in side for f in lefts) and not any(f in side for f in rights):
            fwd, surf = True, lefts
        elif all(f in side for f in rights) and not any(f in side for f in lefts):
            fwd, surf = False, rights
        else:
            continue
        own = []
        for i in range(n):
            se = _side_edges(verts[i], segs[i - 1], segs[i], surf[i - 1])
            own.append(se[0] if len(se) == 1 else None)
        jobs[ri] = {'R': verts, 'P': [v.co.copy() for v in verts], 'segs': segs, 'surf': surf, 'fwd': fwd,
                    'own': own, 'look': [(f.material_index, f.smooth) for f in surf],
                    'sel': all(e.select for e in segs)}
    if not jobs:
        return 'ok', 0, 0, 0, set()
    rim_pts = [([bm.verts[i].co.copy() for i in r['idx']], r['closed']) for r in rims]
    widths = [[width] * len(r['idx']) if ri in jobs else [0.0] * len(r['idx']) for ri, r in enumerate(rims)]
    rim_of = {}
    for ri, r in enumerate(rims):
        for k, i in enumerate(r['idx']):
            rim_of[bm.verts[i]] = (ri, k)
    rim_edges = {e for jb in jobs.values() for e in jb['segs']}
    lo = Vector([min(p[i] for pts, _c in rim_pts for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for pts, _c in rim_pts for p in pts) for i in range(3)])
    pad = Vector((3.0 * width,) * 3)
    lo, hi = lo - pad, hi + pad
    inbox = {v for v in bm.verts
             if lo.x <= v.co.x <= hi.x and lo.y <= v.co.y <= hi.y and lo.z <= v.co.z <= hi.z}
    near_faces = [f for f in side if not inbox.isdisjoint(f.verts)]
    near = {v for f in near_faces for v in f.verts}

    def labels(field):
        lab, fv = {}, {}
        for v in near:
            ri = rim_of.get(v)
            if ri is not None:
                w = field.widths[ri[0]][ri[1]]
                lab[v], fv[v] = (-1, -w) if w > 0 else (1, 0.0)
                continue
            fval, w = field.f(v.co)
            fv[v] = fval
            lab[v] = 0 if abs(fval) <= _ON_LINE * w else (-1 if fval < 0 else 1)
        return lab, fv

    def targets(field, lab, fv):
        O, used = {}, {}
        wmin = min(w for ri in jobs for w in field.widths[ri])
        for ri, jb in jobs.items():
            P, surf, R, n = jb['P'], jb['surf'], jb['R'], len(jb['P'])
            o_list, u_list = [], []
            for i in range(n):
                w = field.widths[ri][i]
                e = jb['own'][i]
                if e is not None:
                    # (only an edge that leaves the rim: one running along beside it — a cylinder's, across the top
                    # and bottom of his crescent — put the line's crossing 21 cm down it, the quad there skewed
                    # across five others. Ryuu, 2026-11-06: "it has nothing to slide on. You would need to actually
                    # create topology by itself and merge all these verts" — the square offset below does that)
                    u = e.other_vert(R[i])
                    fu = fv.get(u)
                    if fu is None:
                        fu = field.f(u.co)[0]
                    ts = _crossings(field, P[i], u.co.copy(), -w, fu, wmin, -1, lab.get(u, 1))
                    c = P[i].lerp(u.co, ts[0]) if ts else (u.co.copy() if lab.get(u, 1) == 0 else None)
                    if c is not None and (c - P[i]).length <= _LEAVES * w:
                        o_list.append(c)
                        u_list.append(e)
                        continue
                # square off the rim here: halfway between its two edges' ways into this side (each read off the
                # surface across that edge — a sliver face's own normal can point anywhere), mitred so the line is the
                # width off both. (Not across the chord between its neighbours: beside uneven edges at a corner that
                # leaned along one of them, the U cut's slot.)
                sgn = 1.0 if jb['fwd'] else -1.0
                ins = []
                for k in ((i - 1) % n, i):
                    d = P[(k + 1) % n] - P[k]
                    _l, nk = _on_kept(ref, (P[k] + P[(k + 1) % n]) * 0.5)
                    q = nk.cross(d) * sgn if (nk is not None and d.length > 1e-12) else Vector()
                    if q.length > 1e-12:
                        ins.append(q.normalized())
                _loc, nrm = _on_kept(ref, P[i])
                if not ins or nrm is None:
                    o_list.append(None)
                    u_list.append(None)
                    continue
                o = ins[0] + ins[-1]
                o -= nrm * o.dot(nrm)
                if o.length < 1e-9:   # (a hairpin: the two ways opposite — square off the first edge)
                    o = ins[0] - nrm * ins[0].dot(nrm)
                if o.length < 1e-9:
                    o_list.append(None)
                    u_list.append(None)
                    continue
                o.normalize()
                k = min(1.0 / max(min(q.dot(o) for q in ins), 0.5), 2.0)   # (mitred at a turn)
                o_list.append(_on_kept(ref, P[i] + o * w * k)[0])
                u_list.append(None)
            O[ri], used[ri] = o_list, u_list
        return O, used

    def misfits(field, lab, fv, O, used):
        '''(where the loop doesn't fit: {(rim, i)}, each target's place along its rim {rim: [s]}).'''
        bad, sig, why = set(), {}, []
        for ri, jb in jobs.items():
            P, n, tot = jb['P'], len(jb['P']), field.total[ri]
            s_list = []
            for i in range(n):
                if O[ri][i] is None:
                    bad.add((ri, i))
                    why.append(('no target', ri, i))
                    s_list.append(None)
                    continue
                d, r2, _i2, _t2, s2 = field.at(O[ri][i])
                if r2 != ri or (used[ri][i] is None and d < 0.7 * field.widths[ri][i]):
                    bad.add((ri, i))   # (closer to another rim, or to another stretch of this one)
                    why.append(('near another rim' if r2 != ri else 'near another stretch', ri, i))
                s_list.append(s2)
            sig[ri] = s_list
            vs = field.vs[ri]
            for i in range(n):
                j = (i + 1) % n
                if s_list[i] is None or s_list[j] is None:
                    continue
                half = 0.5 * tot
                ds = ((s_list[j] - s_list[i] + half) % tot) - half if tot > 0 else 0.0
                ds_rim = ((vs[j] - vs[i] + half) % tot) - half if tot > 0 else 0.0
                wij = 0.5 * (field.widths[ri][i] + field.widths[ri][j])
                if ds < -0.25 * wij or abs(ds - ds_rim) > half:
                    bad.update(((ri, i), (ri, j)))   # (the loop's vertices out of order: it would fold)
                    why.append(('out of order', ri, i))
                    continue
                q = ([P[i], P[j], O[ri][j], O[ri][i]] if jb['fwd'] else [P[j], P[i], O[ri][i], O[ri][j]])
                nn = _newell(q)
                _loc, kn = _on_kept(ref, (q[0] + q[1] + q[2] + q[3]) * 0.25)
                if nn.length < 1e-14 or kn is None or nn.normalized().dot(kn) < 0.5:
                    bad.update(((ri, i), (ri, j)))
                    why.append(('quad turned', ri, i))
        # an edge of the shape (or another rim, an opening) in the way: never eaten across
        wmin = min(w for ri in jobs for w in field.widths[ri])
        own_used = {e for ri in used for e in used[ri] if e is not None}
        seen = set()
        for f in near_faces:
            for e in f.edges:
                if e in seen or e in rim_edges or e in own_used:
                    continue
                seen.add(e)
                if not _fixed(e, side, width):
                    continue
                a, b = e.verts
                la, lb = lab.get(a, 1), lab.get(b, 1)
                hit = None
                for v, x in ((a, la), (b, lb)):
                    if x < 0:
                        hit = v.co   # (an end eaten, or a rim vertex — the edge leaves it into the eaten band)
                if hit is None and a in fv and b in fv:
                    ts = _crossings(field, a.co.copy(), b.co.copy(), fv[a], fv[b], wmin, la, lb)
                    if ts:
                        hit = a.co.lerp(b.co, ts[0])
                if hit is not None:
                    _d, r2, i2, _t, _s = field.at(hit)
                    if r2 in jobs:
                        n2 = len(jobs[r2]['P'])
                        bad.update(((r2, i2), (r2, (i2 + 1) % n2)))
                        why.append(('edge in the way', r2, i2))
        if _WHY is not None:
            _WHY.append(why)
        return bad, sig

    narrowed = set()
    for _round in range(_NARROW + 3):
        field = _RimField(rim_pts, widths)
        lab, fv = labels(field)
        O, used = targets(field, lab, fv)
        bad, sig = misfits(field, lab, fv, O, used)
        if not bad:
            break
        for ri, i in bad:
            if widths[ri][i] > width / (2 ** _NARROW) * 1.001:
                widths[ri][i] *= 0.5
                narrowed.add(ri)
            else:
                skip.add(ri)
        for ri in list(jobs):
            if ri in skip:
                del jobs[ri]
                widths[ri] = [0.0] * len(widths[ri])
                continue
            w = widths[ri]
            for _pass in range(3):   # (a smooth taper into the narrow stretch)
                for i in range(len(w)):
                    w[i] = min(w[i], 1.5 * w[i - 1], 1.5 * w[(i + 1) % len(w)])
        if not jobs:
            return 'ok', 0, 0, len(narrowed), set()
    else:
        return 'fail', next(iter(jobs))
    rim_edges = {e for jb in jobs.values() for e in jb['segs']}

    # the line cut into the edges it crosses
    wmin = min(w for ri in jobs for w in widths[ri])
    cut_at = {}
    for f in near_faces:
        for e in f.edges:
            if e in cut_at or e in rim_edges:
                continue
            a, b = e.verts
            if a not in fv or b not in fv:
                continue
            ts = _crossings(field, a.co.copy(), b.co.copy(), fv[a], fv[b], wmin, lab.get(a, 1), lab.get(b, 1))
            cut_at[e] = (a, b, ts)
    made = {}
    for e, (a, b, ts) in cut_at.items():
        if not ts:
            continue
        A, B = a.co.copy(), b.co.copy()
        cur, start, done, new = e, a, 0.0, []
        for t in ts:
            far = cur.other_vert(start)
            _ne, nv = bmesh.utils.edge_split(cur, start, (t - done) / max(1.0 - done, 1e-12))
            nv.co = A.lerp(B, t)
            lab[nv] = 0
            new.append(nv)
            cur, start, done = _edge(nv, far), nv, t
            if cur is None:
                break
        made[e] = (a, b, new)
    own_vert = {}
    for ri, jb in jobs.items():
        for i, e in enumerate(used[ri]):
            if e is None:
                continue
            got = made.get(e)
            if got is not None:
                a, b, new = got
                own_vert[(ri, i)] = new[0] if a is jb['R'][i] else new[-1]
            else:
                u = e.other_vert(jb['R'][i])
                if lab.get(u, 1) == 0:
                    own_vert[(ri, i)] = u

    # each face it crosses cut along it; the faces between it and the rim taken away
    chords, eaten_f = set(), []
    for f in [f for f in near_faces if f.is_valid and any(lab.get(v, 1) <= 0 for v in f.verts)]:
        kind, cuts = _face_cuts(f, lab, field, chords)
        if kind == 'in':
            eaten_f.append(f)
            continue
        if kind == 'out':
            continue
        pieces = [f]
        for va, vb in cuts:
            g = next((p for p in pieces if p.is_valid and va in p.verts and vb in p.verts), None)
            if g is None or any(vb in x.verts for x in g.edges if va in x.verts):
                continue
            try:
                nf, nl = bmesh.utils.face_split(g, va, vb)
            except ValueError:
                continue
            chords.add(nl.edge)
            pieces.append(nf)
            side.add(nf)
        for p in pieces:
            k = _piece_side(p, lab, field, chords)
            if k < 0:
                eaten_f.append(p)
            elif k == 0:
                _d, r2, _i, _t, _s = field.at(p.calc_center_median())
                return 'fail', r2 if r2 in jobs else next(iter(jobs))
    eaten_v = {v for f in eaten_f for v in f.verts if lab.get(v, 1) < 0 and v not in rim_of}
    bmesh.ops.delete(bm, geom=list(set(eaten_f)), context='FACES')

    # the line's vertices: one per rim vertex — the ones it crossed slid along it into the nearest target (a crossing
    # of the rim vertex's own edge stays where it is), a new one where none came
    chain = [v for v, x in lab.items() if x == 0 and v.is_valid and any(len(e.link_faces) == 1 for e in v.link_edges)]
    groups = {}
    owned = {v: key for key, v in own_vert.items() if v.is_valid}
    for v in chain:
        key = owned.get(v)
        if key is None:
            _d, r2, _i, _t, s2 = field.at(v.co)
            if r2 not in jobs:
                continue
            tot = field.total[r2]
            key = (r2, min(range(len(sig[r2])), key=lambda j: min(abs(s2 - sig[r2][j]),
                                                                    tot - abs(s2 - sig[r2][j]))))
        groups.setdefault(key, []).append(v)
    M, weld = {}, {}
    for (ri, i), vs in groups.items():
        m = own_vert.get((ri, i))
        if m is None or not m.is_valid:
            m = vs[0]
            m.co = O[ri][i]   # (the square offset, on the side's surface: never slid along the line — a
                              # vertex whose group lay far down it went with it, quads 5 widths long)
        M[(ri, i)] = m
        for v in vs:
            if v is not m:
                weld[v] = m
    if weld:
        bmesh.ops.weld_verts(bm, targetmap=weld)
    for ri, jb in jobs.items():
        n = len(jb['R'])
        have = [i for i in range(n) if (ri, i) in M]
        if not have:
            return 'fail', ri
        for k, a in enumerate(have):
            b = have[(k + 1) % len(have)]
            gap = [(a + j) % n for j in range(1, (b - a) % n or n)]
            if not gap:
                continue
            if len(have) == 1:
                return 'fail', ri
            prev, e = M[(ri, a)], _edge(M[(ri, a)], M[(ri, b)])
            for k2, j in enumerate(gap):
                if e is None:
                    return 'fail', ri
                pa, pb = prev.co.copy(), M[(ri, b)].co.copy()
                ab = pb - pa
                t = 0.5 if ab.length_squared < 1e-18 else (O[ri][j] - pa).dot(ab) / ab.length_squared
                left = len(gap) - k2   # (room kept for the ones still to come)
                t = min(max(t, 0.25 / left), 1.0 - 0.25 / left) if left > 1 else min(max(t, 0.15), 0.85)
                _ne, nv = bmesh.utils.edge_split(e, prev, t)
                nv.co = O[ri][j]   # (the square offset, on the side's surface)
                M[(ri, j)] = nv
                prev, e = nv, _edge(nv, M[(ri, b)])

    # a quad per rim edge between the rim and the line
    quads = 0
    for ri, jb in jobs.items():
        R, n = jb['R'], len(jb['R'])
        Ms = [M[(ri, i)] for i in range(n)]
        if len(set(Ms)) != n:
            return 'fail', ri
        for i in range(n):
            j = (i + 1) % n
            q = [R[i], R[j], Ms[j], Ms[i]] if jb['fwd'] else [R[j], R[i], Ms[i], Ms[j]]
            try:
                f = bm.faces.new(q)
            except ValueError:
                return 'fail', ri
            f.material_index, f.smooth = jb['look'][i]
            if mlay is not None:
                f[mlay] = 2 if swap else 1
            if nlay is not None:
                f[nlay] = 2 if swap else 1
            side.add(f)
            if hold is not None:
                for e in f.edges:
                    if e is not jb['segs'][i]:
                        e[hold] = True   # (held as Bool Anchor's lines are: Auto Clean keeps them, nothing marked)
            quads += 1
        for i in range(n):
            j = (i + 1) % n
            for e in (_edge(Ms[i], Ms[j]), _edge(R[i], Ms[i]), jb['segs'][i]):
                if e is None or len(e.link_faces) != 2:
                    return 'fail', ri   # (the band not closed all round: put back, that rim left as it was)
        if jb['sel']:
            # (an Edit Mode rim picked by its selection stays picked, the loop not: the other side's finds it by it)
            for v in Ms:
                v.select = False
            for i in range(n):
                for e in (_edge(Ms[i], Ms[(i + 1) % n]), _edge(R[i], Ms[i])):
                    if e is not None:
                        e.select = False
            for i in range(n):
                R[i].select = True
                jb['segs'][i].select = True
    bm.normal_update()
    line = {tuple(round(c, 6) for c in m.co) for m in M.values() if m.is_valid}
    return 'ok', quads, len(eaten_v), len(narrowed), line


def _merge_short(bm, rims, limit):
    '''Rim edges shorter than limit closed up: the straighter end merged into the other (a corner stays where it is) —
       a few millimetres of rim beside a corner leaves no room for the loop's quad there (the U cut's: 2.8 mm next to a
       right angle, its square offset landed on the corner's other leg). How many merged.'''
    bm.verts.ensure_lookup_table()
    tm, moves, taken = {}, {}, set()
    for r in rims:
        if not r['closed']:
            continue
        vs = [bm.verts[i] for i in r['idx']]
        n = len(vs)
        if n < 4:
            continue

        def turn(k):
            d1, d2 = vs[k].co - vs[k - 1].co, vs[(k + 1) % n].co - vs[k].co
            return d1.angle(d2, 0.0) if d1.length > 1e-12 and d2.length > 1e-12 else 0.0

        for k in range(n):
            a, b = vs[k], vs[(k + 1) % n]
            if a in taken or b in taken or (a.co - b.co).length >= limit:
                continue
            ta, tb = turn(k), turn((k + 1) % n)
            if min(ta, tb) > _CORNER:
                # (both corners: a jog of a few millimetres — the U cut's rim stepped 3 mm off its wall and back —
                # flattened, both into their middle)
                moves[b] = (a.co + b.co) * 0.5
                tm[a] = b
            else:
                go, stay = (a, b) if ta < tb else (b, a)
                tm[go] = stay
            taken.update((a, b))
            if len(tm) >= n - 3:
                break
    for v, p in moves.items():
        v.co = p
    if tm:
        bmesh.ops.weld_verts(bm, targetmap=tm)
        bm.normal_update()
    return len(tm)


_SIDE = '.mw_bc_side'   # (a face attribute while the loop runs with no kept surface: 1 the surface's side, 2 the cut's)


def _mark_sides(bm, rims, pad):
    '''No kept surface (Edit Mode, the rim picked — Ryuu, 2026-11-06: "If I control click on a loop, nothing's
       happening"): each rim's two sides told apart by the faces each reaches without crossing a rim or an edge of the
       shape (within pad of the rims), marked in _SIDE — 1 the side the cut isn't on (plan's reading), 2 the cut's.'''
    lay = bm.faces.layers.int.get(_SIDE)
    bm.verts.ensure_lookup_table()
    for f in bm.faces:
        f[lay] = 0
    walls, pts = set(), []
    for r in rims:
        vs = [bm.verts[i] for i in r['idx']]
        n = len(vs)
        pts += [v.co for v in vs]
        for i in range(n if r['closed'] else n - 1):
            e = _edge(vs[i], vs[(i + 1) % n])
            if e is not None:
                walls.add(e)
    lo = [min(p[k] for p in pts) - pad for k in range(3)]
    hi = [max(p[k] for p in pts) + pad for k in range(3)]

    def near(f):
        return any(all(lo[k] <= v.co[k] <= hi[k] for k in range(3)) for v in f.verts)

    def flood(seeds):
        out, todo = set(seeds), list(seeds)
        while todo:
            f = todo.pop()
            for e in f.edges:
                if e in walls or len(e.link_faces) != 2 or abs(e.calc_face_angle_signed(0.0)) > _SHARP:
                    continue
                for g in e.link_faces:
                    if g not in out and near(g):
                        out.add(g)
                        todo.append(g)
        return out

    for r in rims:
        vs = [bm.verts[i] for i in r['idx']]
        n = len(vs)
        left, right = [], []
        for i in range(n if r['closed'] else n - 1):
            e = _edge(vs[i], vs[(i + 1) % n])
            if e is None or len(e.link_faces) != 2:
                continue
            lf = _left_face(e, vs[i], vs[(i + 1) % n])
            if lf is None:
                continue
            left.append(lf)
            right.append(next(f for f in e.link_faces if f is not lf))
        cut, other = (left, right) if r['cut_left'] else (right, left)
        a, b = flood(other), flood(cut)
        for f in a - b:
            if not f[lay]:
                f[lay] = 1
        for f in b - a:
            if not f[lay]:
                f[lay] = 2


def _side_faces(obj, bm, which, marked, surface=None):
    '''Side which's faces (0: the kept surface's — with none kept, those marked 1; 1: the other's). surface: the kept
       surface's faces as plan found them just now (not worked out again).'''
    if marked:
        lay = bm.faces.layers.int.get(_SIDE)
        return {f for f in bm.faces if f[lay] == which + 1}
    if surface is None:
        surface = _surface_faces(obj, bm)
    surface = surface or set()
    return set(surface) if which == 0 else {f for f in bm.faces if f not in surface}


def _side_loop(obj, bm, selected, which, width, tree, stats, marked=False, pre=None):
    '''Bool Cleanup's loop on one side of every rim (which: 0 the kept surface's, 1 the other — a union's other mesh, a
       hole's walls), width wide, its topology eaten (_eat). A rim whose loop can't be closed is put back as it was
       and left without one. pre: (rims, surface) as plan just found them on bm as it is (not worked out again).
       (quads, vertices eaten, where the loop's outer vertices are).'''
    snap, skip, out = None, set(), (0, 0, set())
    for attempt in range(6):
        got = {}
        if attempt == 0 and pre is not None:
            rims, got['surface'] = pre
        else:
            rims, _why = plan(obj, bm, selected=selected, out=got)
        if not rims:
            break
        side = _side_faces(obj, bm, which, marked, got.get('surface'))
        if not side:
            break
        ref = tree if (which == 0 and tree is not None) else _faces_tree(bm, side)
        if snap is None:
            snap = bm.copy()
        res = _eat(bm, rims, side, ref, width, which == 1, skip, _SIDE if marked else None)
        if res[0] == 'ok':
            out = (res[1], res[2], res[4])
            sfx = '_in' if which else ''
            stats['narrowed' + sfx] = stats.get('narrowed' + sfx, 0) + res[3]
            stats['skipped' + sfx] = stats.get('skipped' + sfx, 0) + len(skip)
            break
        _restore(bm, snap)
        skip.add(res[1])
    else:
        _restore(bm, snap)
    if snap is not None:
        snap.free()
    return out


# ─── strips carried across (the loop running alongside a cylinder's strips) ───
#
# (Ryuu, 2026-11-06, the bite's top and bottom: "the shading is fucked up ... On these two areas, the top and the
# bottom"; "Even with a closer loop, there's still some really serious shading problem". Where the loop runs along a
# cutter's long strips, the strip it leaves is one long face — on his crescent an 11-gon 113 cm long, all the loop's
# vertices down one side, none down the other — and a Subdivision Surface makes a mess of it.) Each such face's loop
# vertices are carried straight across it, and on across the strips beyond, as quads; from the other end the same,
# the two meeting in the middle strip (the flat bottom of the bite), zipped there.

def _held(e, hold):
    return hold is not None and e[hold]


def _cap_far(f, hold):
    '''A face the loop leaves alongside a strip: five sides or more, all of them the loop's (held) but one — that one
       (its far edge), or None.'''
    if len(f.verts) < 5:
        return None
    free = [e for e in f.edges if not _held(e, hold)]
    return free[0] if len(free) == 1 else None


def _strip_far(g, entry, hold):
    '''A strip across entry: every edge but entry and the one opposite it the loop's (held: its two ends, one segment
       each or more — his crescent's had a loop vertex on an end, five sides), that one roughly parallel to entry —
       that edge, or None.'''
    free = [e for e in g.edges if e is not entry and not _held(e, hold)]
    if len(free) != 1:
        return None
    av, bv = entry.verts
    opp = free
    if av in opp[0].verts or bv in opp[0].verts:
        return None
    d0 = (bv.co - av.co)
    d1 = (opp[0].verts[1].co - opp[0].verts[0].co)
    if d0.length < 1e-12 or d1.length < 1e-12 or abs(d0.normalized().dot(d1.normalized())) < 0.9:
        return None
    return opp[0]


def _ends(e, axis):
    a, b = e.verts
    return (a, b) if (b.co - a.co).dot(axis) >= 0 else (b, a)


def _onto(e, axis, pts, made, hold):
    '''pts (points along the strips, in order) carried onto edge e: a vertex on e at each one's square foot — in
       order, kept off e's ends and each other. [(point's vertex, its new vertex)].'''
    a, b = _ends(e, axis)
    A, B = a.co.copy(), b.co.copy()
    ab = B - A
    if ab.length_squared < 1e-18:
        return []
    ts, last = [], 0.0
    for v in pts:
        t = (v.co - A).dot(ab) / ab.length_squared
        if t < last + 0.03 or t > 0.97:
            continue
        ts.append((v, t))
        last = t
    out, cur, start, done = [], e, a, 0.0
    for v, t in ts:
        far = cur.other_vert(start)
        _ne, nv = bmesh.utils.edge_split(cur, start, (t - done) / max(1.0 - done, 1e-12))
        nv.co = A.lerp(B, t)
        made.add(nv)
        out.append((v, nv))
        cur, start, done = _edge(nv, far), nv, t
        if cur is None:
            break
    return out


def _cut(f, va, vb, hold, pieces):
    '''f (or the piece of it holding both) cut from va to vb, the new edge held (Auto Clean keeps it).'''
    g = next((p for p in pieces if p.is_valid and va in p.verts and vb in p.verts), None)
    if g is None or any(vb in e.verts for e in va.link_edges if e in g.edges):
        return
    try:
        nf, nl = bmesh.utils.face_split(g, va, vb)
    except ValueError:
        return
    pieces.append(nf)
    if hold is not None:
        nl.edge[hold] = True


def _cap_run(f, far, hold):
    '''The loop's vertices round a cap face f, from one end of its far edge to the other, the ends left out.'''
    vs = [lp.vert for lp in f.loops]
    n = len(vs)
    a, b = far.verts
    i = vs.index(a)
    j = vs.index(b)
    # (round the face from a the way that doesn't go straight to b)
    if vs[(i + 1) % n] is b:
        path = [vs[(i - k) % n] for k in range(1, n - 1)]
    else:
        path = [vs[(i + k) % n] for k in range(1, n - 1)]
    return path


def carry_strips(bm, line=None):
    '''Every loop-side strip run (a cap face, the strips across its far edge, maybe a cap at the other end) carried
       across and zipped in its middle. line: where the loop just laid has its outer vertices — only caps on it (held
       edges are Bool Anchor's lines and earlier loops' too: a face ringed by them far off is left as it is); None,
       any. How many faces made.'''
    hold = bm.edges.layers.bool.get(_ot()._CONNECTOR_TAG)
    if hold is None or (line is not None and not line):
        return 0
    made_v, made_f = set(), 0
    done = set()
    for c0 in list(bm.faces):
        if not c0.is_valid or c0 in done:
            continue
        e0 = _cap_far(c0, hold)
        if e0 is None:
            continue
        if line is not None and sum(1 for v in c0.verts if tuple(round(c, 6) for c in v.co) in line) < 3:
            continue   # (not on the loop just laid)
        # the run: c0, strips..., maybe another cap
        chain, edges, cur, entry = [c0], [e0], c0, e0
        end_cap = None
        for _ in range(256):
            nxt = next((g for g in entry.link_faces if g is not cur), None)
            if nxt is None or nxt in chain:
                break
            if _cap_far(nxt, hold) is entry:
                end_cap = nxt
                break
            fe = _strip_far(nxt, entry, hold)
            if fe is None:
                break
            chain.append(nxt)
            edges.append(fe)
            cur, entry = nxt, fe
        strips = chain[1:]
        done.update(chain)
        if end_cap is not None:
            done.add(end_cap)
        if not strips:
            continue
        a0, b0 = e0.verts
        axis = (b0.co - a0.co).normalized()
        ends = [_ends(e, axis) for e in edges]   # (before any of them is split)

        def ordered(vs):
            return sorted(vs, key=lambda v: v.co.dot(axis))

        top = ordered(_cap_run(c0, e0, hold))
        if end_cap is not None:
            # from both caps toward the middle strip
            bot = ordered(_cap_run(end_cap, edges[-1], hold))
            k = (len(strips) - 1) // 2               # (the meeting strip)
            above = [c0] + strips[:k]                # (faces carried down through, each onto its far edge)
            below = [end_cap] + strips[k + 1:][::-1]  # (faces carried up through)
            e_above = edges[:k + 1]                  # edges[i]: the far edge of chain[i]
            e_below = [edges[-1]] + edges[k + 1:-1][::-1]
            pts = top
            for f, e in zip(above, e_above):
                pairs = _onto(e, axis, pts, made_v, hold)
                pieces = [f]
                for u, x in pairs:
                    _cut(f, u, x, hold, pieces)
                made_f += len(pieces) - 1
                pts = [x for _u, x in pairs]
            top_meet = pts
            pts = bot
            for f, e in zip(below, e_below):
                pairs = _onto(e, axis, pts, made_v, hold)
                pieces = [f]
                for u, x in pairs:
                    _cut(f, u, x, hold, pieces)
                made_f += len(pieces) - 1
                pts = [x for _u, x in pairs]
            bot_meet = pts
            # the meeting strip: its two sides zipped, quads where they pair up
            m = strips[k]
            ua, _ub = ends[k]        # (its side the top's points landed on)
            la, _lb = ends[k + 1]    # (its side the bottom's points landed on)
            U = [x for x in ordered(top_meet)]
            L = [x for x in ordered(bot_meet)]
            pieces = [m]
            i = j = 0
            sp = []
            for seq in (U, L):
                sp.append([v.co.dot(axis) for v in seq])
            gap = 0.5 * statistics.median([abs(b - a) for s in sp for a, b in zip(s, s[1:])] or [1.0])
            while i < len(U) or j < len(L):
                if i < len(U) and j < len(L) and abs(sp[0][i] - sp[1][j]) <= gap:
                    _cut(m, U[i], L[j], hold, pieces)
                    i += 1
                    j += 1
                elif j >= len(L) or (i < len(U) and sp[0][i] < sp[1][j]):
                    # (a top point with no partner below: tied to the nearest bottom one already passed, or the end)
                    _cut(m, U[i], L[j - 1] if j > 0 else la, hold, pieces)
                    i += 1
                else:
                    _cut(m, L[j], U[i - 1] if i > 0 else ua, hold, pieces)
                    j += 1
            made_f += len(pieces) - 1
        else:
            # an open run (no cap at its far end): carried down through every strip but the last, and that one tied
            # off to its far edge's two ends — quads and triangles, no new long face along it
            pts = top
            for f, e in zip([c0] + strips[:-1], edges[:len(strips)]):
                pairs = _onto(e, axis, pts, made_v, hold)
                pieces = [f]
                for u, x in pairs:
                    _cut(f, u, x, hold, pieces)
                made_f += len(pieces) - 1
                pts = [x for _u, x in pairs]
            last = strips[-1]
            la, lb = ends[len(strips)]
            U = ordered(pts)
            if U:
                mid = 0.5 * (la.co.dot(axis) + lb.co.dot(axis))
                pieces = [last]
                for u in U:
                    _cut(last, u, la if u.co.dot(axis) < mid else lb, hold, pieces)
                made_f += len(pieces) - 1
    if made_f:
        bm.normal_update()
    return made_f


def clean_loop(obj, bm, selected, width, reach, flip=False, reach_inner=0.0, width_inner=0.0):
    '''Bool Cleanup's Ctrl + click on bm (obj's mesh): every rim (or the selected) evened out (reach, reach_inner:
       apply_plan's), then on each side a loop of quads round it, width (and width_inner, the other side's) off it, the
       topology between eaten (_eat: Ryuu, 2026-11-06, "it basically should replace topology"; 0: no loop that side)
       — the kept surface's laid on it, the other side's (a union's other mesh, a hole's walls) on its own faces.
       (counts, '') — or (None, why).'''
    tree = _kept(obj)
    if tree is None and not selected:
        return None, 'select the rim first (Alt + click it)'
    if bm.edges.layers.bool.get(_ot()._CONNECTOR_TAG) is None:
        bm.edges.layers.bool.new(_ot()._CONNECTOR_TAG)   # (first: a new layer reallocates every element)
    marked = tree is None
    if marked and bm.faces.layers.int.get(_SIDE) is None:
        bm.faces.layers.int.new(_SIDE)   # (first, as the tag)
    got = {}
    rims, why = plan(obj, bm, selected=selected, out=got)
    if not rims:
        return None, why
    st = {}
    merged = apply_plan(bm, rims, reach, flip, stats=st, reach_inner=reach_inner)
    ws = [w for w in (width, width_inner) if w > 0]
    rim_keys = set()
    if ws:
        # (each plan only once the mesh has changed: it looks the whole mesh up against the kept surface — Scroll
        # runs all this again each tick)
        if merged or st.get('moved'):
            rims, why = plan(obj, bm, selected=selected, out=got)
            if not rims:
                return None, why
        short = _merge_short(bm, rims, 0.3 * min(ws))
        merged += short
        if short:
            rims, why = plan(obj, bm, selected=selected, out=got)
            if not rims:
                return None, why
        if selected:
            # (the rim as picked, by where its edges' ends are: the selection is put back to it at the end — in vertex
            # select mode the edges between two of its vertices were selected too, and split and carried they spread)
            bm.verts.ensure_lookup_table()
            for r in rims:
                ks = [tuple(round(c, 6) for c in bm.verts[i].co) for i in r['idx']]
                n = len(ks)
                rim_keys.update(frozenset((ks[i], ks[(i + 1) % n])) for i in range(n if r['closed'] else n - 1))
        if marked:
            _mark_sides(bm, rims, 3.0 * max(ws))
    quads = eaten = 0
    line = set()
    pre = (rims, got.get('surface'))   # (as the mesh is now: the first side's loop starts from it)
    for which, w in ((0, width), (1, width_inner)):
        if w <= 0:
            continue
        q, e, ln = _side_loop(obj, bm, selected, which, w, tree, st, marked, pre)
        pre = None
        quads += q
        eaten += e
        line |= ln
    if quads:
        carry_strips(bm, line)   # (a strip the loop runs alongside: carried across as quads, not one long face)
    if selected and ws and rim_keys:
        for el in (bm.verts, bm.edges, bm.faces):
            for x in el:
                x.select = False
        for e in bm.edges:
            k = frozenset(tuple(round(c, 6) for c in v.co) for v in e.verts)
            if k in rim_keys:
                e.select = True
                for v in e.verts:
                    v.select = True
    if marked:
        lay = bm.faces.layers.int.get(_SIDE)
        if lay is not None:
            bm.faces.layers.int.remove(lay)
    return {'rims': len([r for r in rims if r['closed']]), 'merged': merged, 'eaten': eaten, 'quads': quads,
            'narrowed': st.get('narrowed', 0), 'skipped': st.get('skipped', 0),
            'narrowed_in': st.get('narrowed_in', 0), 'skipped_in': st.get('skipped_in', 0)}, ''


def default_width(obj, rims):
    '''One and a half MW Bevel widths (the bevel sits inside the loop with room to spare) — with no bevel, three
       eighths of the usual gap between the rim's kept vertices.'''
    return 0.75 * default_reach(obj, rims)


def _length(d):
    return F'{d * 1000:.1f} mm' if d < 0.1 else F'{d * 100:.1f} cm'


# ─── the tool ─────────────────────────────────────────────────────────────────

_OFF_BELOW = 6.0   # Scroll down past a sixth of its default: that side off


def _amount(d):
    return _length(d) if d > 0 else 'off'


class MESHWORKS_OT_bool_cleanup(bpy.types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: even out a cut's rim for a clean bevel.\n𝗖𝘁𝗿𝗹+𝗰𝗹𝗶𝗰𝗸: add clean loops too'''
    bl_idname = 'meshworks.bool_cleanup'
    # Renamed 2026-11-14 (Ryuu: "Bool Cleanup is basically from Mesh Machine... How about Bool Doctor?"). The bl_idname
    # stays as meshworks.bool_cleanup for backwards compatibility with any saved keymaps / scripts.
    bl_label = 'Bool Doctor'
    bl_options = {'REGISTER', 'UNDO'}

    # (SKIP_SAVE, all: each click starts afresh — a Ctrl + click's loop was remembered and every plain click after it
    # ran the loop too, Ryuu, 2026-11-05: "No, bro, the other way around ... when you click on Boolean cleanup, there
    # should be cleaning up the mesh like before. When you control click on it, that's when you're gonna get offset cut")
    reach: props.FloatProperty(
        name='Outer Reach', default=0.0, min=0.0, subtype='DISTANCE', precision=4, options={'SKIP_SAVE'},
        description="How far the surface's verts slide.\n0: twice MW Bevel's width")
    reach_inner: props.FloatProperty(
        name='Inner Reach', default=0.0, min=0.0, subtype='DISTANCE', precision=4, options={'SKIP_SAVE'},
        description="How far the cutter's verts slide.\n0: off")
    flip: props.BoolProperty(
        name='Inner Only', default=False, options={'SKIP_SAVE'},
        description="Only the cutter's verts slide, at Outer Reach")
    loop: props.BoolProperty(
        name='Clean Loop', default=False, options={'SKIP_SAVE'},
        description='A clean quad loop on each side of the rim')
    width: props.FloatProperty(
        name='Outer Loop Width', default=0.0, min=0.0, subtype='DISTANCE', precision=4, options={'SKIP_SAVE'},
        description='How far the loop is from the rim.\n0: 1.5 MW Bevel widths')
    width_inner: props.FloatProperty(
        name='Inner Loop Width', default=0.0, min=0.0, subtype='DISTANCE', precision=4, options={'SKIP_SAVE'},
        description="How far the other side's loop is.\n0: none")
    symmetric: props.BoolProperty(
        name='Symmetric Scroll', default=False, options={'SKIP_SAVE'},
        description='Scroll moves both sides together')   # (Smart Offset uses this)

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return (o is not None and o.type == 'MESH' and o.library is None
                and context.mode in ('OBJECT', 'EDIT_MESH'))

    # (the mesh as it was, the plan made from it, a run on it)
    def _prepare(self, context):
        obj = context.active_object
        # Shape keys: its snapshot is a plain mesh with no key block, so every key went flat, a cancel too
        # (0.4 round 1). Not on such a mesh, as Panel's boolean.
        if obj.data.shape_keys is not None:
            return 'not on a mesh with shape keys'
        self._obj = obj
        self._edit = context.mode == 'EDIT_MESH'
        if self._edit:
            bm = bmesh.from_edit_mesh(obj.data)
            selected = any(e.select for e in bm.edges)
            copy = bm.copy()
        else:
            copy = bmesh.new()
            copy.from_mesh(obj.data)
            selected = False
        rims, why = plan(obj, copy, selected=selected)
        if not rims:
            copy.free()
            return why
        self._orig = bpy.data.meshes.new('.mw_bool_cleanup_before')
        copy.to_mesh(self._orig)
        self._snap = _nt().snap_start(obj, copy)   # (a kept surface: Bool AutoShade's baseline before it, _run)
        copy.free()
        self._rims = rims
        self._selected = selected
        self._counts, self._why = None, ''
        return ''

    def _run(self):
        obj = self._obj
        if self._edit:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.clear()
            bm.from_mesh(self._orig)
        else:
            bm = bmesh.new()
            bm.from_mesh(self._orig)
        self._view = merge_view(obj, self._rims, self._reach, False, self._reach_in)
        if self._loop:
            self._counts, self._why = clean_loop(obj, bm, self._selected, self._width, self._reach, False,
                                                 self._reach_in, self._width_in)
            self._merged = self._counts['merged'] if self._counts else 0
        else:
            self._merged = apply_plan(bm, self._rims, self._reach, False, None, self._reach_in)
        # a Subdivision Surface on it: the rims and the surface's new vertices put on the round it makes
        self._rounded = 0
        if _nt()._subd(obj)[0] and (not self._loop or self._counts is not None):
            if getattr(self, '_smooth', None) is None:
                self._smooth = _smooth_cached(obj)
            if self._smooth is not None:
                self._rounded = round_for_subd(obj, bm, self._smooth)
        # a kept surface: what this made is no Edit Mode change for Bool AutoShade — 2026-11-19: the next look grafted
        # the loop into the kept surface, faceted, 8.42 deg off the uncut sphere
        _nt().snap_made(obj, bm, self._snap)
        if self._edit:
            bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
        else:
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()

    def _drop_orig(self):
        me = getattr(self, '_orig', None)
        self._orig = None
        if me is not None:
            try:
                bpy.data.meshes.remove(me)
            except Exception:
                pass

    def _report_done(self):
        if self._loop:
            c = self._counts or {}
            tight = ''
            for sfx, name in (('', 'Outer'), ('_in', 'Inner')):
                if c.get('skipped' + sfx):
                    tight += F" (no room for the {name} loop on {c['skipped' + sfx]} rim)"
            self.report({'INFO'}, F"Bool Doctor: {c.get('quads', 0)} quads round {c.get('rims', 0)} rim(s){tight}")
        else:
            self.report({'INFO'}, F'Bool Doctor: {self._merged} merged on {len(self._rims)} rim(s)')
        if not self._edit:   # (Bool AutoShade's work only a tool may do, in this step; from Edit Mode the next tool's)
            _ot()._autoshade_settle([self._obj])

    def _start(self, context, loop):
        self._loop = loop
        why = self._prepare(context)
        if why:
            self.report({'WARNING'}, F'Bool Doctor: {why}')
            return False
        return True

    def _write_props(self):
        if self._reach <= 0 and self._reach_in > 0:
            self.flip, self.reach, self.reach_inner = True, self._reach_in, 0.0
        else:
            self.flip, self.reach, self.reach_inner = False, self._reach, self._reach_in
        self.loop, self.width, self.width_inner = self._loop, self._width, self._width_in

    def execute(self, context):
        if not self._start(context, self.loop):
            return {'CANCELLED'}
        try:
            dr = default_reach(self._obj, self._rims)
            if self.flip:
                self._reach, self._reach_in = 0.0, (self.reach if self.reach > 0 else dr)
            else:
                self._reach = self.reach if self.reach > 0 else dr
                self._reach_in = self.reach_inner
            self._width = self.width if self.width > 0 else default_width(self._obj, self._rims)
            self._width_in = self.width_inner
            self._side = 0
            self._run()
            if self._loop and self._counts is None:
                self._run_restore()
                self.report({'WARNING'}, F'Bool Doctor: {self._why}')
                return {'CANCELLED'}
            self._write_props()
            self._report_done()
        finally:
            self._drop_orig()
        return {'FINISHED'}

    def invoke(self, context, event):
        if not self._start(context, self.loop or event.ctrl):
            return {'CANCELLED'}
        self._reach = default_reach(self._obj, self._rims)
        self._reach_in = 0.0
        self._width = default_width(self._obj, self._rims)
        # (Ctrl + click: a loop on both sides from the start — Ryuu, 2026-11-06: "this offset cut should go both ways
        # ... Then you got perimeter on both sides. You don't have to add loops")
        self._width_in = self._width if self._loop else 0.0
        self._side = 0   # (the side Scroll sets: 0 Outer, 1 Inner — F switches)
        self._show_shortcuts = _qui.key_panels_shown()
        self._wire = (self._obj.show_wire, self._obj.show_all_edges)
        if not self._edit:
            self._obj.show_wire = self._obj.show_all_edges = True   # (the rims' new edges in sight)
        self._run()
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW',
                                                                   'POST_PIXEL')
        self._view_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_view, (), 'WINDOW', 'POST_VIEW')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _scroll(self, up):
        '''Scroll on the side F has: its reach (with Ctrl + click its loop's width) up or down; from off, up starts it at
           its default; down past a sixth of that, off (never the Outer loop: Ctrl + click is the loop).
           With `symmetric` on (Smart Offset's wrapper) both sides' widths move together at the same rate.'''
        base = '_width' if self._loop else '_reach'
        dflt = default_width(self._obj, self._rims) if self._loop else default_reach(self._obj, self._rims)
        step = 1.15 if self._loop else _STEP

        def bump(key, keep_floor):
            v = getattr(self, key)
            if up:
                v = dflt if v <= 0 else v * step
            elif v > 0:
                v /= step
                if v < dflt / _OFF_BELOW:
                    v = dflt / _OFF_BELOW if keep_floor else 0.0
            setattr(self, key, v)

        if self.symmetric and self._loop:
            # Both sides move at once, same rate; neither ever drops to 0 (loop both ways)
            bump(base, True)
            bump(base + '_in', True)
        else:
            bump(base + ('_in' if self._side else ''),
                 self._loop and not self._side)

    def _draw_view(self):
        try:
            _draw_merge_view(getattr(self, '_view', None))
        except Exception:
            import traceback
            traceback.print_exc()
            self._view = None   # (once: never an error each redraw)

    def _draw_hud(self, context):
        '''The bottom box: the counts, both sides' amounts, what the colour means and the keys (H hides them), as rows
           of items (ot._hud_runs): the title orange, each name and key blue, the colour's name in its colour.'''
        col, name = _view_color()
        legend = [(name, 'where points merged', col)]
        side = ('outer', 'inner')[self._side]
        if self._loop:
            c = self._counts or {}
            lines = [[('title', 'Bool Doctor + Clean Loop'), ('Rims', str(c.get('rims', 0))),
                      ('Merged', str(self._merged)), ('Quads', str(c.get('quads', 0))),
                      ('Eaten', str(c.get('eaten', 0)))],
                     [('Outer loop', _amount(self._width)), ('Inner loop', _amount(self._width_in))] + legend]
            tight = [F"{nm}: narrower on {c.get('narrowed' + sfx, 0)}, no room on {c.get('skipped' + sfx, 0)}"
                     for sfx, nm in (('', 'Outer'), ('_in', 'Inner'))
                     if c.get('narrowed' + sfx) or c.get('skipped' + sfx)]
            if tight:
                lines.append('      '.join(tight) + '  rim(s)')
            if self._counts is None and self._why:
                lines.append(self._why[:90])
            scroll = F'{side} loop width'
        else:
            lines = [[('title', 'Bool Doctor'), ('Rims', str(len(self._rims))), ('Merged', str(self._merged)),
                      ('Outer', _amount(self._reach)), ('Inner', _amount(self._reach_in))], legend]
            scroll = F'{side} reach'
        if self._show_shortcuts:
            lines.append([('Scroll', scroll), ('F', 'flip side'), ('H', 'hide keys'), ('Click', 'approve'),
                          ('Right-click', 'cancel')])
        _ot()._draw_hud_box(context, lines)

    def _end(self, context):
        if not self._edit and self._obj.name in bpy.data.objects:
            self._obj.show_wire, self._obj.show_all_edges = self._wire
        h = getattr(self, '_view_handler', None)
        if h is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
            except Exception:
                pass
            self._view_handler = None
        _ot()._remove_hud_handler(self, context)
        self._drop_orig()

    def cancel(self, context):
        try:
            if getattr(self, '_orig', None) is not None and self._obj.name in bpy.data.objects:
                self._run_restore()
        finally:
            self._end(context)

    def _run_restore(self):
        obj = self._obj
        if self._edit:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.clear()
            bm.from_mesh(self._orig)
            bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
        else:
            bm = bmesh.new()
            bm.from_mesh(self._orig)
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
        _nt().snap_made(obj, None, self._snap)   # (Bool AutoShade's baseline as it was: a look may have taken a run's)

    def modal(self, context, event):
        ot = _ot()
        if ot._is_view_nav_event(event):
            return {'PASS_THROUGH'}
        if event.value != 'PRESS' and event.type not in {'MOUSEMOVE'}:
            return {'RUNNING_MODAL'}
        try:
            if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                self._scroll(event.type == 'WHEELUPMOUSE')
                self._run()
            elif event.type == 'F':
                self._side = 1 - self._side   # (which side Scroll sets: both stay as they are)
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                if self._loop and self._counts is None:
                    self._run_restore()
                    self._end(context)
                    self.report({'WARNING'}, F'Bool Doctor: {self._why}')
                    return {'CANCELLED'}
                self._write_props()
                self._report_done()
                self._end(context)
                return {'FINISHED'}
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                self._run_restore()
                self._end(context)
                return {'CANCELLED'}
        except Exception:
            self.cancel(context)
            raise
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}


def register():
    bpy.utils.register_class(MESHWORKS_OT_bool_cleanup)


def unregister():
    try:
        bpy.utils.unregister_class(MESHWORKS_OT_bool_cleanup)
    except RuntimeError:
        pass
