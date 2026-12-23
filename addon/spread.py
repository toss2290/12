'''Spread (Ryuu, 2026-11-07: "you select two edges, that are flipped on a corner ... and you press Alt-click on Rebevel,
and it's going to literally ... just move these verts around and spread them and fix them"; "if someone has this kind of
a situation, or they need to fix a bevel, they can use this tool"): Edit Mode Q > ReBevel, Alt+click. The points of a
messed-up corner laid out again as a clean round between the two straight edges either side of it, evenly spaced
(MESHmachine's Unf*ck lays a run along a curve; this is our own, built in).

Pick the two straight edges either side of the corner (on one face: the points between them along it move), or the
whole run from one to the other (Ctrl+click picks the path between two).
- The two straight edges stay on their lines; where the lines meet is the corner.
- The round starts as far from the corner on each side as that edge's near end is; a point pushed past the corner (a
  fold) comes back as far in front of it.
- Between: the points evenly spaced along a round (a circle's arc when both sides are as long; smooth either way).
- The two straight edges in line: the points evenly spaced on the line between them.'''
import math

import bmesh
import bpy
from mathutils import geometry

_WHY = {
    'none': 'Spread: pick the straight edges either side of the corner',
    'branch': 'Spread: pick one run of edges per corner',
    'apart': 'Spread: pick two edges on one face, or the run between them',
    'back': 'Spread: the edges turn back on themselves',
    'few': 'Spread: no points between those edges',
}
_IN_LINE = math.sin(math.radians(1.0))   # two straight edges nearer parallel than this are in line


def _runs(edges):
    '''The picked edges as runs of points end to end; None where 3+ meet at a point or one closes on itself.'''
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    if any(len(es) > 2 for es in adj.values()):
        return None
    seen, out = set(), []
    for v, es in adj.items():
        if len(es) != 1 or es[0] in seen:
            continue
        run, cur, e = [v], v, es[0]
        while e is not None:
            seen.add(e)
            cur = e.other_vert(cur)
            run.append(cur)
            nxt = [x for x in adj[cur] if x not in seen]
            e = nxt[0] if nxt else None
        out.append(run)
    if len(seen) != len(edges):
        return None
    return out


def _between(ea, eb):
    '''Two edges on one face: the run from the one to the other along it, the shorter way round by length between them
       (the corner's side; the other way round runs through the face's far corners, in fewer points maybe), or None.'''
    best, best_len = None, None
    for f in set(ea.link_faces) & set(eb.link_faces):
        la = next((l for l in f.loops if l.edge is ea), None)
        lb = next((l for l in f.loops if l.edge is eb), None)
        if la is None or lb is None:
            continue
        for l0, l1 in ((la, lb), (lb, la)):
            run, l = [l0.vert], l0
            for _ in range(len(f.loops)):
                l = l.link_loop_next
                run.append(l.vert)
                if l is l1:
                    run.append(l.link_loop_next.vert)
                    break
            else:
                continue
            ln = sum((run[i + 1].co - run[i].co).length for i in range(1, len(run) - 2))
            if best is None or ln < best_len:
                best, best_len = run, ln
    return best


def _bezier_even(a, h1, h2, b, n):
    '''n points evenly spaced along the cubic a h1 h2 b, from a to b.'''
    dense = geometry.interpolate_bezier(a, h1, h2, b, 513)
    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + (dense[i] - dense[i - 1]).length)
    out, j = [], 0
    for i in range(n):
        target = cum[-1] * i / (n - 1)
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        seg = cum[j + 1] - cum[j]
        u = (target - cum[j]) / seg if seg > 0.0 else 0.0
        out.append(dense[j].lerp(dense[j + 1], u))
    out[0], out[-1] = a.copy(), b.copy()
    return out


def lay(run, tiny):
    '''run's points between its two end edges laid round the corner those edges' lines meet at (see the module's
       notes). None when done, or why not.'''
    inner = run[1:-1]
    if len(inner) < 2:
        return 'few'
    p0, p1 = run[0].co.copy(), run[1].co.copy()
    q1, q0 = run[-2].co.copy(), run[-1].co.copy()
    ua, ub = p1 - p0, q0 - q1
    if ua.length <= tiny or ub.length <= tiny:
        return 'none'
    ua.normalize()
    ub.normalize()
    if ua.cross(ub).length < _IN_LINE:
        if ua.dot(ub) < 0.0:
            return 'back'
        for i, v in enumerate(inner):
            v.co = p1.lerp(q1, i / (len(inner) - 1))
        return None
    hit = geometry.intersect_line_line(p0, p1, q1, q0)
    if hit is None:
        return 'back'
    g = (hit[0] + hit[1]) * 0.5
    ta, tb = (p1 - g).length, (q1 - g).length
    if ta <= tiny and tb <= tiny:
        return 'few'
    ta, tb = ta if ta > tiny else tb, tb if tb > tiny else ta
    a, b = g - ua * ta, g + ub * tb
    phi = ua.angle(ub)                                   # how far the run turns
    if phi >= math.pi - 1e-3:
        return 'back'
    k = (4.0 / 3.0) * math.tan(phi / 4.0) / math.tan(phi / 2.0)   # a circle's handles, as a share of its sides
    for v, p in zip(inner, _bezier_even(a, a + ua * (ta * k), b - ub * (tb * k), b, len(inner))):
        v.co = p
    return None


# ---- many corners at one width (Q > Smart Inset, Ctrl+click; Ryuu, 2026-11-08: "if you go into click on these two
# edges, and Control click, you can scroll your mouse up and down to adjust them. You can adjust all of them at the
# same time ... the same width") ----

class Corner:
    '''One corner between two picked straight edges, worked out from the mesh as it was: inner (the vertex indices laid
       round it, the edges' near ends first and last), g (where the edges' lines meet), ua / ub (along them, into and
       out of it), t (a round's sides per unit of its radius: tan(half its turn)), k (a circle's handles as a share of
       its sides), ea / eb (each edge's (far, near) vertex index), r (its round's radius as it is).'''
    __slots__ = ('inner', 'g', 'ua', 'ub', 't', 'k', 'ea', 'eb', 'r')


def _chains(edges):
    '''The edges as chains end to end: [(verts, edges, closed)]; a point where 3+ meet ends the chains there.'''
    adj = {}
    for e in edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)
    seen, out = set(), []

    def walk(v0, e0):
        verts, es, cur, e = [v0], [], v0, e0
        while e is not None and e not in seen:
            seen.add(e)
            es.append(e)
            cur = e.other_vert(cur)
            if cur is v0:
                return verts, es, True
            verts.append(cur)
            nxt = [x for x in adj[cur] if x not in seen] if len(adj[cur]) == 2 else []
            e = nxt[0] if nxt else None
        return verts, es, False

    for v, es in adj.items():
        if len(es) != 2:
            for e in es:
                if e not in seen:
                    out.append(walk(v, e))
    for e in edges:
        if e not in seen:
            out.append(walk(e.verts[0], e))
    return out


def _chain_corners(picked):
    '''Corners inside picked runs of edges (Ryuu, 2026-11-08: "Can I select this whole loop or like just edges like
       this ... and redo them?"): in each chain of picked edges, open or a whole loop, every run of short edges (under a
       third of the chain's longest) with a long edge on both sides. [(run, normal of the biggest face along it)].'''
    out = []
    for verts, es, closed in _chains(picked):
        n = len(es)
        if n < 3:
            continue
        lens = [e.calc_length() for e in es]
        lim = max(lens) / 3.0
        long_ = [x >= lim for x in lens]
        if sum(long_) < 2:
            continue
        if closed:
            k0 = long_.index(True)          # walk from a long edge round the loop
            idx = [(k0 + i) % n for i in range(n + 1)]
        else:
            idx = list(range(n))
        i = 1
        while i < len(idx):
            k = idx[i]
            if long_[k] or not long_[idx[i - 1]]:
                i += 1
                continue
            j = i
            while j < len(idx) and not long_[idx[j]]:
                j += 1
            if j >= len(idx):
                break                       # (an open chain ending in short edges: no long edge past them)
            a, b = idx[i - 1], idx[j]       # the long edges either side
            # A's far end, A's near end, the corner's points, B's near end, B's far end
            vs = [verts[a % len(verts)]] + [verts[(a + 1 + t) % len(verts)] for t in range(j - i + 2)]
            faces = {f for e in (es[a], es[b]) for f in e.link_faces}
            big = max(faces, key=lambda f: f.calc_area(), default=None)
            if big is not None:
                out.append((vs, big.normal.copy(), frozenset((es[a], es[b]))))
            i = j + 1
    return out


def corner_runs(bm):
    '''The picked edges' corners, every way they can be picked: a path or a whole loop through them (the runs of short
       edges between long ones in it), or only the straight edges round them, on one face (the run between one and the
       next along it, when every edge in it is short beside both: a round, or the points of one collapsed). Two picked
       edges at one point (a sharp corner) have none. [(run, the normal of the face it's on)].'''
    picked = {e for e in bm.edges if e.select and not e.hide}
    runs, seen = [], set()
    for run, n, key in _chain_corners(picked):
        if key not in seen:
            seen.add(key)
            runs.append((run, n))
    for f in {f for e in picked for f in e.link_faces}:
        ls = list(f.loops)
        n = len(ls)
        idx = [i for i, l in enumerate(ls) if l.edge in picked]
        if len(idx) < 2:
            continue
        for j, i in enumerate(idx):
            i2 = idx[(j + 1) % len(idx)]
            between = [(i + s) % n for s in range(1, (i2 - i) % n)]
            if not between:
                continue
            la, lb = ls[i], ls[i2]
            lim = 0.5 * min(la.edge.calc_length(), lb.edge.calc_length())
            if any(ls[b].edge.calc_length() >= lim for b in between):
                continue                        # the long way round: other straight edges in it
            key = frozenset((la.edge, lb.edge))
            if key in seen:
                continue
            seen.add(key)
            runs.append(([la.vert, la.link_loop_next.vert] + [ls[b].link_loop_next.vert for b in between]
                         + [lb.link_loop_next.vert], f.normal.copy()))
    return runs


def corner_plan(run, tiny):
    '''run's corner (a Corner), or None: too few points, the edges in line or turning back.'''
    if len(run) < 4:
        return None
    p0, p1 = run[0].co.copy(), run[1].co.copy()
    q1, q0 = run[-2].co.copy(), run[-1].co.copy()
    ua, ub = p1 - p0, q0 - q1
    if ua.length <= tiny or ub.length <= tiny:
        return None
    ua.normalize()
    ub.normalize()
    if ua.cross(ub).length < _IN_LINE:
        return None
    hit = geometry.intersect_line_line(p0, p1, q1, q0)
    phi = ua.angle(ub)
    if hit is None or phi >= math.pi - 1e-3:
        return None
    c = Corner()
    c.inner = [v.index for v in run[1:-1]]
    c.g = (hit[0] + hit[1]) * 0.5
    c.ua, c.ub = ua, ub
    c.t = math.tan(phi / 2.0)
    c.k = (4.0 / 3.0) * math.tan(phi / 4.0) / c.t
    c.ea, c.eb = (run[0].index, run[1].index), (run[-1].index, run[-2].index)
    c.r = ((p1 - c.g).length + (q1 - c.g).length) * 0.5 / c.t
    return c


def corner_points(c, r):
    '''Where corner c's points go for a round of radius r: evenly spaced along it, its ends on the two edges.'''
    s = r * c.t
    a, b = c.g - c.ua * s, c.g + c.ub * s
    return _bezier_even(a, a + c.ua * (s * c.k), b - c.ub * (s * c.k), b, len(c.inner))


def corner_limit(corners, pos):
    '''The widest radius all the corners may take at once: two rounds on one straight edge meet at most at its middle,
       one never runs past its edge's far end. pos: {vertex index: where it is}. None for no corners.'''
    ends = {}
    for c in corners:
        for far, near in (c.ea, c.eb):
            ends.setdefault(frozenset((far, near)), []).append((c, far))
    best = None
    for lst in ends.values():
        if len(lst) >= 2:
            (c1, _f1), (c2, _f2) = lst[0], lst[1]
            lim = (c1.g - c2.g).length / (c1.t + c2.t)
        else:
            c, far = lst[0]
            lim = (c.g - pos[far]).length / c.t
        best = lim if best is None else min(best, lim)
    return None if best is None else best * 0.98


def spread(bm):
    '''bm's picked runs spread round their corners: (how many runs, why not for the last one that couldn't be).'''
    sel = [e for e in bm.edges if e.select and not e.hide]
    if not sel:
        return 0, 'none'
    size = max(1e-3, max((max(abs(c) for c in v.co) for v in bm.verts), default=1.0))
    runs = _runs(sel)
    if runs is None:
        return 0, 'branch'
    if len(runs) == 2 and all(len(r) == 2 for r in runs):
        ea = next(e for e in sel if set(e.verts) == set(runs[0]))
        eb = next(e for e in sel if set(e.verts) == set(runs[1]))
        r = _between(ea, eb)
        if r is None:
            return 0, 'apart'
        runs = [r]
    done, why = 0, None
    for r in runs:
        w = lay(r, size * 1e-7)
        if w is None:
            done += 1
        else:
            why = w
    if done:
        bm.normal_update()
    return done, why


def run(op, context):
    '''Spread every mesh in Edit Mode; a one-line note when nothing could be.'''
    done, why = 0, None
    for o in context.objects_in_mode_unique_data:
        if o.type != 'MESH' or o.library is not None:
            continue
        bm = bmesh.from_edit_mesh(o.data)
        n, w = spread(bm)
        if n:
            done += n
            bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=False)
        elif w is not None and why is None:
            why = w
    if not done:
        op.report({'WARNING'}, _WHY.get(why or 'none', _WHY['none']))
        return {'CANCELLED'}
    return {'FINISHED'}


class MESHWORKS_OT_spread(bpy.types.Operator):
    '''Spread the picked edges' points round their corner'''
    bl_idname = 'meshworks.spread'
    bl_label = 'Spread'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'

    def execute(self, context):
        return run(self, context)


_CLASSES = (MESHWORKS_OT_spread,)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
