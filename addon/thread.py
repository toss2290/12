'''Thread (Ryuu, 2026-11-09: "Thread is easy, man. All we need to do is loop of faces, select them, and run a thread ...
we want to tweak it a bit so we can just adjust it very easily without going to settings ... the density of the thread
... the spacing ... or like the depth of them, as in like the thickness of them"; his "Build it" to the keys put to
him): Edit Mode, a closed band of faces round a round part (one face loop or several) becomes a screw thread, live —
mouse left / right deeper / shallower, Alt + mouse right / left the ridges out / in (right is out for both), Scroll more
/ fewer turns, Ctrl+Scroll the flat gap between the threads, Shift slow; a click keeps it, RMB puts the faces back. MACHIN3tools' Thread was studied for its behaviour only (its docs).

How: the band's two rims stay (the mesh round it is untouched); between them a V thread winds as real mesh, its crest
and root lines helices round the band's own axis, as many points round as the part has, a right-hand thread. Quads all
along it, a plain ring at each rim (room for a bevel), a few triangles where it runs out into each ring (its depth
fading in over 30 % of a pitch). A band
facing in (a bore) gets its thread cut outward, a nut's; its grooves stop short of the part's outside (Ryuu,
2026-12-05: "Stop short"), the way a rod's stop short of its middle.'''
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from . import qui as _qui

_LIVE = {}   # the drag as it goes: the event test reads it
_TAU = 2.0 * math.pi
_WALL = 0.8   # inside a hole the grooves go at most this share of the wall behind them: a fifth stays, the outside's skin
_WHY = {'pick': 'Thread: pick a band of faces round a round part',
        'tube': 'Thread: the pick needs to be a closed band, no caps',
        'rims': "Thread: the band's two rims need the same number of points",
        'flat': 'Thread: the band needs some height'}


def band_of(bm):
    '''The picked faces as a thread takes them: (faces, rim, rim, inner verts, inner edges, bm) — two closed rims of the
       same count with a tube between (no holes, no caps), and the mesh they're in (frame_of measures a bore's wall on
       it) — or why not (a _WHY key).'''
    faces = [f for f in bm.faces if f.select and not f.hide]
    if len(faces) < 3:
        return 'pick'
    use = {}
    for f in faces:
        for e in f.edges:
            use[e] = use.get(e, 0) + 1
    rim_edges = {e for e, n in use.items() if n == 1}
    verts = {v for f in faces for v in f.verts}
    if len(verts) - len(use) + len(faces) != 0:   # a tube: V - E + F = 0
        return 'tube'
    links = {}
    for e in rim_edges:
        for v in e.verts:
            links.setdefault(v, []).append(e)
    if any(len(es) != 2 for es in links.values()):
        return 'tube'
    loops, seen = [], set()
    for v0 in links:
        if v0 in seen:
            continue
        loop, v, came = [], v0, None
        while True:   # (== on BMesh elements: each look-up may hand back a new Python object for the same one)
            loop.append(v)
            seen.add(v)
            e = links[v][0] if links[v][0] != came else links[v][1]
            came = e
            v = e.other_vert(v)
            if v == v0:
                break
            if v in seen:
                return 'tube'
        loops.append(loop)
    if len(loops) != 2:
        return 'tube'
    if len(loops[0]) != len(loops[1]) or len(loops[0]) < 3:
        return 'rims'
    rim = set(loops[0]) | set(loops[1])
    return (faces, loops[0], loops[1], [v for v in verts if v not in rim],
            [e for e in use if e not in rim_edges], bm)


def _rims_of(band):
    '''Where band_of's rims start and which way they run: each rim's first two points, by index (the operator's rims).'''
    band[5].verts.index_update()
    return band[1][0].index, band[1][1].index, band[2][0].index, band[2][1].index


def _kept(band, rims):
    '''The band with its rims as `rims` has them (_rims_of when the thread was first made): the same rim first, from the
       same point, the same way round — or as band_of gave it if they aren't this band's rims. (12-06: band_of's rims
       come out of a set, so the redo panel could build the thread again from the other rim or another point.)'''
    if min(rims) < 0:
        return band
    band[5].verts.index_update()
    out, seen = [], set()
    for a, b in (rims[:2], rims[2:]):
        for i in (1, 2):
            ix = [v.index for v in band[i]]
            if a in ix:
                k = ix.index(a)
                rim = band[i][k:] + band[i][:k]
                out.append(rim if rim[1].index == b else rim[:1] + rim[:0:-1])
                seen.add(i)
    if seen != {1, 2} or len(out) != 2 or out[0][1].index != rims[1] or out[1][1].index != rims[3]:
        return band
    return (band[0], out[0], out[1]) + tuple(band[3:])


def frame_of(band, src=None, synced=False):
    '''The band's axis and size: (c0, axis, height, r0, r1, u, w, inward, rows, wall) — c0 the first rim's middle, the
       axis toward the second rim's, u toward the first rim's first point, inward: its faces face the axis (a bore);
       rows / wall: the room behind a bore (_wall: its thinnest spots as (height, room), and the measure sizes reads;
       None for a rod, or nothing behind it) — or None (no height, a rim on the axis). src: the edit object _wall reads
       the part from in bulk (synced first, unless `synced`: invoke just did); None: through band_of's BMesh.'''
    faces, rim0, rim1 = band[0], band[1], band[2]
    c0 = sum((v.co for v in rim0), Vector()) / len(rim0)
    c1 = sum((v.co for v in rim1), Vector()) / len(rim1)
    a = c1 - c0
    h = a.length
    if h < 1e-9:
        return None
    a = a / h

    def radius(rim, c):
        return sum(((v.co - c) - a * (v.co - c).dot(a)).length for v in rim) / len(rim)

    r0, r1 = radius(rim0, c0), radius(rim1, c1)
    if min(r0, r1) < 1e-9:
        return None
    p = rim0[0].co - c0
    u = p - a * p.dot(a)
    if u.length < 1e-12:
        return None
    u.normalize()
    w = a.cross(u)
    out = 0.0
    for f in faces:
        q = f.calc_center_median() - c0
        out += f.normal.dot(q - a * q.dot(a))
    inward = out < 0.0
    got = _wall(band, c0, a, h, r0, r1, u, w, src, synced) if inward else None
    return (c0, a, h, r0, r1, u, w, inward) + (got or (None, None))


def _rings(h, turns):
    '''(where the grooves start, where they end, how far they fade in) at `turns`, as sizes / build make them.'''
    t = max(1, turns)
    m = min(0.2 * h / t, 0.15 * h)
    return m, h - m, 0.3 * (h - 2.0 * m) / t


def _wall(band, c0, a, h, r0, r1, u, w, src=None, synced=False):
    '''The room behind a bore's band on its own mesh (Ryuu, 2026-12-05: "Stop short"), measured once a Thread: every face
       of the part that isn't the band, between the band's rims, and how far out it is from the band the way the
       grooves go — along the thread's own points round (the band's first rim's), straight across between them (the
       grooves' own polygon, so a part that follows the band's points round reads its true wall). Exact: each face cut
       along those points' half-planes, its edges and cuts kept as straight (height, room) pieces (_pieces), so a thin
       spot anywhere counts. -> (rows, _Wall) — rows its thinnest spots as (height, room) — or None: nothing behind it
       (an open band, a bore through nothing).'''
    if len(band) < 6 or band[5] is None:
        return None
    faces, rim0, bm = band[0], band[1], band[5]
    got = _part_arrays(bm, src, synced)
    if got is None:
        return None
    P, ls, lv = got
    o = np.array(c0[:], np.float64)   # (everything from the band's own middle, in doubles: a part far from its origin)
    A, U, W = (np.array(v[:], np.float64) for v in (a, u, w))
    R0 = np.array([v.co[:] for v in rim0], np.float64) - o
    th = np.sort(np.arctan2(R0 @ W, R0 @ U) % _TAU)
    gap = np.diff(np.append(th, th[0] + _TAU))
    if gap.max() >= 0.95 * math.pi:   # (a lopsided rim: its polygon is no measure) more points round in its wide gaps
        more = [th[i] + gap[i] * q / k for i in range(len(th)) for k in (int(math.ceil(gap[i] / (0.5 * math.pi))),)
                for q in range(1, k)]
        th = np.sort(np.append(th, np.array(more) % _TAU))
    return _measure(P - o, ls, lv, np.array([f.index for f in faces], np.int64), A, U, W, h, r0, r1, th)


def _measure(Q, ls, lv, skip, A, U, W, h, r0, r1, th):
    '''_wall's sums on the part as arrays: Q its points from the band's middle, ls / lv its faces (each face's first
       corner, every corner's point), skip the band's faces, A / U / W the band's axis and its two ways across, th the
       points round. -> (rows, _Wall) or None.'''
    zlo, zhi, _f = _rings(h, 500)   # (the most turns: the grooves' longest reach toward the rims)
    zl1, zh1, f1 = _rings(h, 1)   # the core: full depth there at any number of turns
    za, ca, zb, cb, cub, zub = _pieces(Q, ls, lv, skip, A, U, W, h, r0, r1, th, zlo, zhi, zl1 + f1, zh1 - f1)
    core, zcore = _least_flat(za, ca, zb, cb, zl1 + f1, zh1 - f1)
    if cub < core:
        core, zcore = cub, zub
    if core == math.inf and not len(za):
        return None
    least, zleast = _least_flat(za, ca, zb, cb, zlo, zhi, each=True)
    near = least < core * (1.0 - 1e-6) if core < math.inf else np.ones(len(za), bool)
    rows = [] if core == math.inf else [(zcore, core)]
    pick = np.nonzero(near)[0]
    pick = pick[np.argsort(least[pick], kind='stable')[:256]]
    rows = sorted(rows + [(float(zleast[i]), float(least[i])) for i in pick])
    return rows, _Wall(h, core, za[near], ca[near], zb[near], cb[near])


def _part_arrays(bm, src, synced=False):
    '''The whole part as arrays in the BMesh's own order: (points (N, 3), each face's first corner, every corner's point),
       read in bulk from its mesh (src: the edit object, its mesh synced first as Tab out would, unless `synced`) — the
       shape being edited: with shape keys the active key's points (the mesh's own stay on the Basis while another key
       is edited; _restore takes the active key too) — else straight from the BMesh (a Python loop: a loose BMesh, a
       key without every point). None: no faces.'''
    bm.verts.index_update()
    bm.faces.index_update()
    me = pts = None
    if src is not None:
        if not synced:
            src.update_from_editmode()
        me = src.data
    if not len(bm.faces):
        return None
    if me is not None and len(me.vertices) == len(bm.verts) and len(me.polygons) == len(bm.faces):
        pts = me.vertices
        keys = me.shape_keys.key_blocks if me.shape_keys is not None else ()
        if len(keys):
            kb = keys[min(max(src.active_shape_key_index, 0), len(keys) - 1)]
            pts = kb.data if len(kb.data) == len(bm.verts) else None
    if pts is not None:
        co = np.empty(len(bm.verts) * 3, np.float32)
        pts.foreach_get('co', co)
        ls = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get('loop_start', ls)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', lv)   # (in Edit Mode its attributes are the BMesh's: the loops it is)
        return co.reshape(-1, 3).astype(np.float64), ls.astype(np.int64), lv.astype(np.int64)
    co = np.array([v.co[:] for v in bm.verts], np.float64).reshape(-1, 3)
    ls, lv = [], []
    for f in bm.faces:
        ls.append(len(lv))
        lv += [v.index for v in f.verts]
    return co, np.array(ls, np.int64), np.array(lv, np.int64)


def _pieces(Q, ls, lv, skip, A, U, W, h, r0, r1, th, zlo, zhi, zc0, zc1):
    '''Every face that isn't the band (skip) and reaches between zlo and zhi as straight (height, room) pieces (za, ca,
       zb, cb arrays, za <= zb): room how far a point is out from the band the way the grooves go — its distance out
       along the polygon of the points round th (straight from one to the next, as the thread is) less the band's
       radius at its height. On each slice of that polygon room is linear, so a face's least room is on its edges cut
       where they cross the points' half-planes, or on its own cuts along those half-planes: both kept as pieces.
       Also the least room of those faces' corners between zc0 and zc1 (the core) and its height (inf, None: none):
       a face no thinner than that anywhere is left out, its pieces could be no thinner than the core.'''
    z, x, y = Q @ A, Q @ U, Q @ W
    n = len(th)
    gap = np.diff(np.append(th, th[0] + _TAU))
    mid = th + 0.5 * gap
    cm, sm, sec_ = np.cos(mid), np.sin(mid), 1.0 / np.cos(0.5 * gap)
    k = (r1 - r0) / h
    phi = np.arctan2(y, x) % _TAU
    s = np.searchsorted(th, phi, 'right') - 1
    s[s < 0] = n - 1
    room = (x * cm[s] + y * sm[s]) * sec_[s] - (r0 + k * z)
    zc = z[lv]
    keep = ((np.maximum.reduceat(zc, ls) > zlo) & (np.minimum.reduceat(zc, ls) < zhi)
            & (np.maximum.reduceat(room[lv], ls) > 0.0))   # (room <= 0 at all its corners: inside the hole, no wall)
    keep[skip] = False
    fi = np.nonzero(keep)[0]
    lt = np.diff(np.append(ls, len(lv)))[fi]
    fi, lt = fi[lt > 2], lt[lt > 2]
    cub, zub = math.inf, None
    if len(fi):
        off = np.cumsum(lt) - lt
        cv = lv[np.arange(lt.sum()) + np.repeat(ls[fi] - off, lt)]   # the faces' corners, face by face
        zv = z[cv]
        inc = np.where((zv >= zc0) & (zv <= zc1) & (room[cv] > 0.0), room[cv], np.inf)
        i = int(np.argmin(inc))
        if inc[i] < math.inf:
            cub, zub = float(inc[i]), float(zv[i])
            # a face is nowhere nearer than its corners are to the line of the polygon's side its middle looks at (the
            # polygon is convex: no point of it is beyond that line) — at the core's corner or more, it's left out
            sc = np.searchsorted(th, np.arctan2(np.add.reduceat(y[cv], off), np.add.reduceat(x[cv], off)) % _TAU,
                                 'right') - 1
            sc[sc < 0] = n - 1
            sc = np.repeat(sc, lt)
            lb = np.minimum.reduceat((x[cv] * cm[sc] + y[cv] * sm[sc]) * sec_[sc] - (r0 + k * zv), off)
            stay = lb < cub * (1.0 - 1e-6)
            fi, lt = fi[stay], lt[stay]
    lt = lt - 2
    if not len(fi):
        e = np.empty(0)
        return e, e, e, e, cub, zub
    j = np.arange(lt.sum()) - np.repeat(np.cumsum(lt) - lt, lt) + 1   # each face a fan of triangles
    b = ls[np.repeat(fi, lt)]
    t0, t1, t2 = lv[b], lv[b + j], lv[b + j + 1]
    th3 = np.concatenate((th, th + _TAU, th + 2.0 * _TAU))
    eps = 1e-9   # (a point this near a half-plane is on it)

    def turn(p, q):
        return np.arctan2(x[p] * y[q] - y[p] * x[q], x[p] * x[q] + y[p] * y[q])

    def expand(k0, cnt):
        g = np.repeat(np.arange(len(cnt)), cnt)
        jj = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        return g, jj, k0[g] + jj

    out = []
    # the triangles' edges, cut where they cross the points' half-planes
    ep, eq = np.concatenate((t0, t1, t2)), np.concatenate((t1, t2, t0))
    sw = turn(ep, eq)
    st = np.where(sw > 0.0, phi[ep], phi[eq])
    sp = np.abs(sw)
    k0 = np.searchsorted(th3, st + eps, 'right')
    cnt = np.where(sp < 0.9 * math.pi, np.maximum(np.searchsorted(th3, st + sp - eps, 'left') - k0, 0), 0)
    one = cnt == 0
    out.append((z[ep[one]], room[ep[one]], z[eq[one]], room[eq[one]]))
    sel = np.nonzero(~one)[0]
    if len(sel):
        cn = cnt[sel]
        g, jj, kk = expand(k0[sel], cn)
        e = sel[g]
        p, q = ep[e], eq[e]
        ck, sk = np.cos(th3[kk]), np.sin(th3[kk])
        dx, dy = x[q] - x[p], y[q] - y[p]
        t = (x[p] * sk - y[p] * ck) / (dy * ck - dx * sk)
        zx = z[p] + t * (z[q] - z[p])
        cx = (x[p] + t * dx) * ck + (y[p] + t * dy) * sk - (r0 + k * zx)
        pos = np.where(sw[e] > 0.0, jj, cn[g] - 1 - jj) + 1   # (along the edge from its first point)
        off = np.concatenate(([0], np.cumsum(cn + 2)))
        Z, C = np.empty(off[-1]), np.empty(off[-1])
        Z[off[:-1]], C[off[:-1]] = z[ep[sel]], room[ep[sel]]
        Z[off[1:] - 1], C[off[1:] - 1] = z[eq[sel]], room[eq[sel]]
        Z[off[:-1][g] + pos], C[off[:-1][g] + pos] = zx, cx
        m = np.ones(off[-1] - 1, bool)
        m[off[1:-1] - 1] = False
        i = np.nonzero(m)[0]
        out.append((Z[i], C[i], Z[i + 1], C[i + 1]))
    # each triangle's own cut along a half-plane through it (a face the band's points look straight at)
    d1, d2, d12 = turn(t0, t1), turn(t0, t2), turn(t1, t2)
    lo = phi[t0] + np.minimum(0.0, np.minimum(d1, d2))
    hi = phi[t0] + np.maximum(0.0, np.maximum(d1, d2))
    lo_n = lo % _TAU
    k0 = np.searchsorted(th3, lo_n + eps, 'right')
    cnt = np.maximum(np.searchsorted(th3, lo_n + (hi - lo) - eps, 'left') - k0, 0)
    cnt[np.abs(d1 + d12 - d2) > math.pi] = 0   # (the axis inside it, seen down the axis: not behind the band)
    sel = np.nonzero(cnt)[0]
    if len(sel):
        g, jj, kk = expand(k0[sel], cnt[sel])
        tri = np.stack((t0, t1, t2), 1)[sel[g]]
        ck, sk = np.cos(th3[kk]), np.sin(th3[kk])
        X, Y, Zt = x[tri], y[tri], z[tri]
        sd = Y * ck[:, None] - X * sk[:, None]   # each corner's side of the half-plane's plane
        pz, pc, ok = [], [], []
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            a0, a1 = sd[:, i0], sd[:, i1]
            hit = a0 * a1 < 0.0
            t = np.where(hit, a0 / np.where(hit, a0 - a1, 1.0), 0.0)
            zz = Zt[:, i0] + t * (Zt[:, i1] - Zt[:, i0])
            rr = (X[:, i0] + t * (X[:, i1] - X[:, i0])) * ck + (Y[:, i0] + t * (Y[:, i1] - Y[:, i0])) * sk
            pz.append(zz)
            pc.append(rr - (r0 + k * zz))
            ok.append(hit)
        for i0 in range(3):
            pz.append(Zt[:, i0])
            pc.append(X[:, i0] * ck + Y[:, i0] * sk - (r0 + k * Zt[:, i0]))
            ok.append(sd[:, i0] == 0.0)
        pz, pc, ok = np.stack(pz, 1), np.stack(pc, 1), np.stack(ok, 1)
        r = np.arange(len(pz))
        il = np.argmin(np.where(ok, pz, np.inf), 1)
        ih = np.argmax(np.where(ok, pz, -np.inf), 1)
        use = ok[r, il] & ok[r, ih] & (pz[r, ih] > pz[r, il])
        out.append((pz[r, il][use], pc[r, il][use], pz[r, ih][use], pc[r, ih][use]))
    za, ca, zb, cb = (np.concatenate(v) for v in zip(*out))
    up = za > zb
    za, zb = np.where(up, zb, za), np.where(up, za, zb)
    ca, cb = np.where(up, cb, ca), np.where(up, ca, cb)
    use = (np.maximum(ca, cb) > 0.0) & (zb > zlo) & (za < zhi)
    return za[use], ca[use], zb[use], cb[use], cub, zub


def _least_flat(za, ca, zb, cb, z0, z1, each=False):
    '''The least room of the pieces between heights z0 and z1 (full depth there) and its height: over them all, or
       (each) per piece (inf where a piece is out of it).'''
    lo, hi = np.maximum(za, z0), np.minimum(zb, z1)
    dz = zb - za
    sl = (cb - ca) / np.where(dz > 0.0, dz, 1.0)
    c_lo = np.where(dz > 0.0, ca + sl * (lo - za), np.minimum(ca, cb))
    c_hi = np.where(dz > 0.0, ca + sl * (hi - za), np.minimum(ca, cb))
    v = np.where(lo <= hi, np.maximum(np.minimum(c_lo, c_hi), 0.0), np.inf)
    zv = np.where(c_lo <= c_hi, lo, hi)
    if each:
        return v, zv
    if not len(v) or not np.isfinite(v).any():
        return math.inf, None
    i = int(np.argmin(v))
    return float(v[i]), float(zv[i])


def _least(za, ca, zb, cb, zl, zh, fade):
    '''Per piece the least of room / fade-in where the grooves are (zl to zh; build's fade-in, s²(3 - 2s) over `fade`
       from each ring, s from 0 at the ring to 1 at full depth) — the deepest a groove there could go and keep a wall:
       inf where a piece is out of their reach. The mesh between the plain ring and a column's first point is a straight
       edge, so between them a groove can be as deep as that chord: the fade-in is taken as its least concave majorant
       f(s), 1.125 s up to s 0.75 (the chord from the ring that touches it), s²(3 - 2s) from there — no point of the
       thread is deeper than deep x f(s) at its height. Exact: room is straight along a piece, so between the fades the
       least is at an end, and in a fade at an end, at s 0.75, or where (A + B s) / f(s) turns: 4B s² + (6A − 3B) s −
       6A = 0.'''
    with np.errstate(divide='ignore', invalid='ignore'):
        dz = zb - za
        flat = dz <= 1e-9 * fade   # (a face square to the axis, tilted by float noise only: flat, as it is — as a line
        #                            its slope would be huge and A + B s cancel to nothing)
        sl = np.where(flat, 0.0, (cb - ca) / np.where(flat, 1.0, dz))
        cmin = np.minimum(ca, cb)
        best = _least_flat(za, ca, zb, cb, zl + fade, zh - fade, each=True)[0]
        for z0, sg in ((zl, 1.0), (zh, -1.0)):
            sa, sb = sg * (za - z0) / fade, sg * (zb - z0) / fade
            s_lo = np.maximum(np.minimum(sa, sb), 0.0)
            s_hi = np.minimum(np.maximum(sa, sb), 1.0)
            A = ca + sl * (z0 - za)   # the room along the piece's line at the ring (s 0), and its rise a fade
            B = sl * sg * fade

            def phi(s):
                c = np.where(flat, cmin, A + B * s)
                return np.where(c > 0.0, c, 0.0) / np.where(s < 0.75, 1.125 * s, s * s * (3.0 - 2.0 * s))

            ok = (s_hi > 0.0) & (s_lo <= s_hi)
            v = np.where(ok & (s_lo > 0.0), phi(s_lo), np.where(ok & ~flat & (A < 0.0), 0.0, np.inf))
            v = np.minimum(v, np.where(ok, phi(s_hi), np.inf))
            v = np.minimum(v, np.where(ok & (s_lo < 0.75) & (s_hi > 0.75), phi(np.full(len(A), 0.75)), np.inf))
            q = 6.0 * A - 3.0 * B
            disc = q * q + 96.0 * A * B
            root = np.sqrt(np.where(disc >= 0.0, disc, 0.0))
            for sgn in (1.0, -1.0):
                s = (-q + sgn * root) / (8.0 * B)
                good = ok & ~flat & (B != 0.0) & (disc >= 0.0) & (s > 0.0) & (s >= s_lo) & (s <= s_hi)
                v = np.minimum(v, np.where(good, phi(np.where(good, s, 1.0)), np.inf))
            best = np.minimum(best, np.where(ok, v, np.inf))
    return best


class _Wall:
    '''A bore's wall as _wall measured it: its pieces that could be the thinnest (the rest are no thinner than the core —
       the middle, full depth at any number of turns — whose least room is `core`); room(turns): the deepest the grooves
       can go there and keep the wall, kept per turns (the drag asks again and again).'''
    __slots__ = ('h', 'core', 'za', 'ca', 'zb', 'cb', 'memo')

    def __init__(self, h, core, za, ca, zb, cb):
        self.h, self.core, self.za, self.ca, self.zb, self.cb, self.memo = h, core, za, ca, zb, cb, {}

    def room(self, turns):
        r = self.memo.get(turns)
        if r is None:
            r = self.core
            if len(self.za):
                r = min(r, float(np.min(_least(self.za, self.ca, self.zb, self.cb, *_rings(self.h, turns)))))
            self.memo[turns] = r
        return r


def sizes(frame, turns, depth, lift):
    '''(the plain ring kept at each rim, the pitch, how far the grooves go in, how far the ridges stand out) as build
       makes them. The ring (Ryuu, 2026-11-09: "if someone selects the whole side of faces, you're going to give them a
       bit of a buffer ... the bottom needs to be cleaned"; then "closer to the bottom, because that's not how screws
       work ... make sure ... it allows you to bevel it ... So don't push it too far"): 20 % of a pitch, a 15th of the
       band at most — room for a bevel on the rim. The grooves go into the part, the ridges out of it (Alt + mouse: "If
       you hold Alt, the ridge is going to go outside"); whichever goes toward the axis stops short of it. Inside a hole
       the grooves go into the wall, away from the axis: they stop short of the part's outside (Ryuu, 2026-12-05: "Stop
       short"), at most _WALL of the room behind them (frame_of's wall) wherever they reach it, less where they fade in
       at the rings — one depth all round, the Depth field keeping its number.'''
    h, r0, r1, inward = frame[2], frame[3], frame[4], frame[7]
    m = min(0.2 * h / max(1, turns), 0.15 * h)
    pitch = (h - 2.0 * m) / max(1, turns)
    cap = 0.95 * min(r0, r1)
    deep = depth * pitch if inward else min(depth * pitch, cap)
    high = min(lift * pitch, cap) if inward else lift * pitch
    wall = frame[9] if inward and len(frame) > 9 else None
    if wall is not None:
        deep = min(deep, _WALL * wall.room(turns))
    return m, pitch, deep, high


def build(bm, band, frame, turns, depth, spacing, lift=0.0):
    '''The band made a thread in bm: `turns` turns, `depth` how far its grooves go in and `lift` how far its ridges
       stand out, shares of its pitch (kept short of the axis), `spacing` the flat gap between the threads a share of
       the pitch; a plain ring kept at each rim. The new faces end up picked. Returns them.'''
    faces, rim0, rim1, inner_verts, inner_edges = band[:5]
    c0, a, h, r0, r1, u, w, inward = frame[:8]
    mat, smooth = faces[0].material_index, faces[0].smooth

    def angle(p, c):
        q = p - c
        return math.atan2(q.dot(w), q.dot(u)) % _TAU

    col = sorted(rim0, key=lambda v: angle(v.co, c0))
    th = [angle(v.co, c0) for v in col]
    c1 = c0 + a * h
    top = sorted(rim1, key=lambda v: angle(v.co, c1))
    t1 = [angle(v.co, c1) for v in top]
    n = len(col)
    o = min(range(n), key=lambda k: sum(abs(math.remainder(t1[(i + k) % n] - th[i], _TAU)) for i in range(n)))
    top = [top[(i + o) % n] for i in range(n)]

    bmesh.ops.delete(bm, geom=faces, context='FACES_ONLY')
    bmesh.ops.delete(bm, geom=[e for e in inner_edges if e.is_valid], context='EDGES')
    bmesh.ops.delete(bm, geom=[v for v in inner_verts if v.is_valid], context='VERTS')

    # a plain ring kept at each rim (sizes); the thread runs between them, faded in over half a pitch from each
    m, pitch, deep, high = sizes(frame, turns, depth, lift)
    zl, zh = m, h - m
    if spacing <= 1e-6:
        us, ds = (0.0, 0.5), (1.0, 0.0)            # root, crest
    else:
        wd = 1.0 - spacing
        us, ds = (0.0, wd / 2.0, wd), (1.0, 0.0, 1.0)   # root, crest, root (the flat gap from here to the next)
    k_n = len(us)
    out_dir = -1.0 if inward else 1.0   # a bore's way out of the part is toward its axis
    fade = 0.3 * pitch   # (full depth half a pitch in from each rim, the ring and this together: a screw's run-out)
    eps = 0.2 * pitch / k_n   # (a level this near a ring stays out: no sliver)

    def radius(z):
        return r0 + (r1 - r0) * (z / h)

    def at(i, z, r):
        return bm.verts.new(c0 + a * z + (u * math.cos(th[i]) + w * math.sin(th[i])) * r)

    buf0 = [at(i, zl, radius(zl)) for i in range(n)]
    buf1 = [at(i, zh, radius(zh)) for i in range(n)]

    def zpos(i, lv):
        q, k = divmod(lv, k_n)
        return zl + (q + us[k] + th[i] / _TAU) * pitch

    levels = []
    for i in range(n):
        d = {}
        lv = -k_n
        while True:
            z = zpos(i, lv)
            if z >= zh - eps:
                break
            if z > zl + eps:
                f = min(z - zl, zh - z) / fade
                f = 1.0 if f >= 1.0 else f * f * (3.0 - 2.0 * f)
                dd = ds[lv % k_n]
                d[lv] = (z, at(i, z, radius(z) + out_dir * (high * (1.0 - dd) - deep * dd) * f))
            lv += 1
        levels.append(d)

    made = []

    def face(vs):
        if inward:
            vs = vs[::-1]
        try:
            f = bm.faces.new(vs)
        except ValueError:
            return
        f.material_index = mat
        f.smooth = smooth
        made.append(f)

    def zip_up(left, right):
        '''Triangles up between two columns' points ([(z, vert)] each, from a shared bottom edge to a shared top one).'''
        i = j = 0
        while i < len(left) - 1 or j < len(right) - 1:
            if j >= len(right) - 1 or (i < len(left) - 1 and left[i + 1][0] <= right[j + 1][0]):
                face([left[i][1], right[j][1], left[i + 1][1]])
                i += 1
            else:
                face([left[i][1], right[j][1], right[j + 1][1]])
                j += 1

    for i in range(n):
        j = (i + 1) % n
        face([col[i], col[j], buf0[j], buf0[i]])     # the plain rings at the rims
        face([buf1[i], buf1[j], top[j], top[i]])
        off = k_n if j == 0 else 0   # round the seam: one turn up
        A, B = levels[i], levels[j]
        common = [lv for lv in sorted(A) if (lv + off) in B]
        lo_a, lo_b = [(zl, buf0[i])], [(zl, buf0[j])]
        if common:
            c_lo, c_hi = common[0], common[-1]
            lo_a += [A[lv] for lv in sorted(A) if lv <= c_lo]
            lo_b += [B[lv] for lv in sorted(B) if lv <= c_lo + off]
            zip_up(lo_a, lo_b)
            for lv in common[:-1]:
                face([A[lv][1], B[lv + off][1], B[lv + 1 + off][1], A[lv + 1][1]])
            hi_a = [A[lv] for lv in sorted(A) if lv >= c_hi] + [(zh, buf1[i])]
            hi_b = [B[lv] for lv in sorted(B) if lv >= c_hi + off] + [(zh, buf1[j])]
            zip_up(hi_a, hi_b)
        else:
            zip_up(lo_a + [A[lv] for lv in sorted(A)] + [(zh, buf1[i])],
                   lo_b + [B[lv] for lv in sorted(B)] + [(zh, buf1[j])])

    for seq in (bm.faces, bm.edges, bm.verts):
        for x in seq:
            x.select = False
    for f in made:
        f.select_set(True)
    bm.select_flush_mode()
    bm.normal_update()
    return made


class MESHWORKS_OT_thread(bpy.types.Operator):
    '''Turn a face band round a cylinder into a screw thread'''
    bl_idname = 'meshworks.thread'
    bl_label = 'Thread'
    bl_options = {'REGISTER', 'UNDO'}

    turns: bpy.props.IntProperty(name='Turns', default=6, min=1, max=500)
    depth: bpy.props.FloatProperty(name='Depth', description='How deep the thread is',
                                   default=0.5, min=0.02, max=3.0)
    spacing: bpy.props.FloatProperty(name='Spacing', description='Gap between the threads',
                                     default=0.0, min=0.0, max=0.8)
    lift: bpy.props.FloatProperty(name='Ridges Out', description='How far the ridges stick out',
                                  default=0.0, min=0.0, max=3.0)
    # the band's rims as the thread first took them (_rims_of): the redo panel builds from the same ones (_kept)
    rims: bpy.props.IntVectorProperty(size=4, default=(-1, -1, -1, -1), options={'HIDDEN', 'SKIP_SAVE'})

    _SHORTCUTS = [
        ('Mouse left / right', 'Deeper / shallower'),
        ('Alt + mouse right / left', 'Ridges out / in'),
        ('Scroll', 'Turns'),
        ('Ctrl+Scroll', 'Spacing'),
        ('Shift', 'Slow'),
        ('Click / Space', 'Approve'),
        ('Right-click', 'Cancel'),
        ('H', 'Hide this panel'),
    ]

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return (context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'
                and o.data.total_face_sel > 0)

    def _prep(self, context, synced=False, rims=None):
        o = context.edit_object
        bm = bmesh.from_edit_mesh(o.data)
        bm.normal_update()
        band = band_of(bm)
        if isinstance(band, str):
            self.report({'WARNING'}, _WHY[band])
            return None
        if rims is not None:   # (the redo panel: the rims as the thread first took them)
            band = _kept(band, tuple(rims))
        frame = frame_of(band, o, synced)   # (a bore's wall read from the mesh: synced first if not yet)
        if frame is None:
            self.report({'WARNING'}, _WHY['flat'])
            return None
        return o, bm, band, frame

    def execute(self, context):
        got = self._prep(context, rims=getattr(self, 'rims', None))
        if got is None:
            return {'CANCELLED'}
        o, bm, band, frame = got
        self.rims = _rims_of(band)   # (each redo-panel change after this builds from the same rim and point)
        build(bm, band, frame, self.turns, self.depth, self.spacing, self.lift)
        bmesh.update_edit_mesh(o.data, loop_triangles=True, destructive=True)
        return {'FINISHED'}

    def invoke(self, context, event):
        # The mesh as it was, synced into its own data (as Tab out would): each change builds from it and RMB puts it
        # back, every element in its place, shape keys too (Panel's _restore). The tool's edits stay in the edit mesh,
        # so the data holds this till Tab out. (A BMesh snapshot fed to from_mesh here raised a TypeError after
        # bm.clear(), leaving the edit mesh EMPTY on every Thread since 0.3.8's _mesh_copy change: 0.4 round 1.)
        # First thing: a bore's wall is read from it too (frame_of).
        context.edit_object.update_from_editmode()
        got = self._prep(context, True)
        if got is None:
            return {'CANCELLED'}
        o, bm, band, frame = got
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        self._obj = o
        self._band = ([f.index for f in band[0]], [v.index for v in band[1]], [v.index for v in band[2]],
                      [v.index for v in band[3]], [e.index for e in band[4]])
        self._frame = frame
        h, r0, r1 = frame[2], frame[3], frame[4]
        self._turns = max(1, int(round(h / (0.35 * 0.5 * (r0 + r1)))))   # (a pitch about a third of the radius)
        self._depth, self._spacing, self._lift = 0.5, 0.0, 0.0
        self._x0, self._shift, self._alt = event.mouse_x, bool(event.shift), bool(event.alt)
        self._d0 = self._lift if self._alt else self._depth
        self._show_keys = _qui.key_panels_shown()
        self._apply(context)
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _restore(self):
        o = self._obj
        if o.name in bpy.data.objects and o.mode == 'EDIT':
            bm = bmesh.from_edit_mesh(o.data)
            mode = bm.select_mode   # (the mesh doesn't keep it: a clear left none)
            bm.clear()
            bm.from_mesh(o.data, use_shape_key=True, shape_key_index=max(o.active_shape_key_index, 0))
            bm.select_mode = mode
            return bm
        return None

    def _apply(self, context):
        bm = self._restore()
        if bm is None:
            return
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        fi, r0i, r1i, vi, ei = self._band
        band = ([bm.faces[i] for i in fi], [bm.verts[i] for i in r0i], [bm.verts[i] for i in r1i],
                [bm.verts[i] for i in vi], [bm.edges[i] for i in ei])
        build(bm, band, self._frame, self._turns, self._depth, self._spacing, self._lift)
        bmesh.update_edit_mesh(self._obj.data, loop_triangles=True, destructive=True)
        m, pitch, deep, high = sizes(self._frame, self._turns, self._depth, self._lift)
        _LIVE.update(turns=self._turns, depth=self._depth, spacing=self._spacing, lift=self._lift, ring=m,
                     pitch=pitch, deep=deep, high=high, applies=_LIVE.get('applies', 0) + 1)

    def _end(self, context, restore):
        from . import ot
        if restore:
            bm = self._restore()
            if bm is not None:
                bmesh.update_edit_mesh(self._obj.data, loop_triangles=True, destructive=True)
        ot._remove_hud_handler(self, context)
        if context.area:
            context.area.tag_redraw()

    def modal(self, context, event):
        from . import ot
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            et = event.type
            if et == 'MOUSEMOVE':
                shift, alt = bool(event.shift), bool(event.alt)
                if shift != self._shift or alt != self._alt:
                    self._rebase(event.mouse_x, shift, alt)
                # a share of the pitch a pixel; right is OUT for both (Ryuu, 2026-11-09: "make the regular adjustment
                # and alt adjustment go the same way ... flip the regular"): the grooves come up to the part's own size
                # (left: deeper), Alt pushes the ridges out ("when you hold Alt, the ridge is going to be pushed outside
                # with the mouse. Movement left and right")
                pace = 0.004 * (0.2 if shift else 1.0)
                dx = (event.mouse_x - self._x0) * pace
                if alt:
                    self._lift = min(max(self._d0 + dx, 0.0), 3.0)
                else:
                    self._depth = min(max(self._d0 - dx, 0.02), 3.0)
                self._apply(context)
            elif et in {'LEFT_SHIFT', 'RIGHT_SHIFT'}:
                self._rebase(event.mouse_x, event.value == 'PRESS', self._alt)
            elif et in {'LEFT_ALT', 'RIGHT_ALT'}:
                self._rebase(event.mouse_x, self._shift, event.value == 'PRESS')
            elif et in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.value == 'PRESS':
                up = et == 'WHEELUPMOUSE'
                if event.ctrl:
                    self._spacing = round(min(max(self._spacing + (0.05 if up else -0.05), 0.0), 0.8), 4)
                else:
                    self._turns = max(1, min(500, self._turns + (1 if up else -1)))
                self._apply(context)
            elif event.value != 'PRESS' or event.is_repeat:
                return {'RUNNING_MODAL'}
            elif et == 'H':
                self._show_keys = _qui.flip_key_panels(self._show_keys)
            elif et in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self.turns, self.depth, self.spacing, self.lift = self._turns, self._depth, self._spacing, self._lift
                self.rims = self._band[1][:2] + self._band[2][:2]   # (the redo panel builds from the drag's rims)
                self._end(context, False)
                return {'FINISHED'}
            elif et in {'RIGHTMOUSE', 'ESC'}:
                self._end(context, True)
                return {'CANCELLED'}
        except Exception:
            self._end(context, True)
            raise
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self._end(context, True)

    def _rebase(self, x, shift, alt):
        '''The drag counts on from here, on the value Alt picks (Shift or Alt pressed or let go: no jump).'''
        self._x0, self._shift, self._alt = x, shift, alt
        self._d0 = self._lift if alt else self._depth

    def _draw_hud(self, context):
        from . import ot
        _m, pitch, deep, high = sizes(self._frame, self._turns, self._depth, self._lift)
        size = lambda v: ot._length_str(context, v)
        ot._draw_hud_box(context, [
            [('title', 'Thread'), ('Turns', str(self._turns)), ('Pitch', size(pitch)), ('In', size(deep)),
             ('Out', size(high)), ('Spacing', F'{round(self._spacing * 100)}%')],
            [('Move left', 'deeper'), ('Alt+move right', 'ridges out'), ('Scroll', 'turns'),
             ('Ctrl+Scroll', 'spacing')]])
        ot._draw_shortcuts_box(context, 'THREAD', self._SHORTCUTS, self._show_keys)


_CLASSES = (MESHWORKS_OT_thread,)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
