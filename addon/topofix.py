'''TopoFix — hand clean-up in Edit Mode, all by dragging between verts (Ryuu, 2026-11-03: "I would go to just Q menu
and there needs to be like a toggle ... Topofix"; "highlight a vert and drag from that vert to another vert. And it's
gonna connect these two verts with an edge"; "highlight one vert and then hold control and highlight multiple verts on
the other side, it's gonna create a star connect"; "hold control grab a vert and move it, it's going to automatically
run GG on that vert ... slide it to another vert and merge it automatically for cleanup"; TopoGlide: "slide across the
curvature of the face ... without destroying it").

A WorkSpaceTool for Edit Mode, like BoolWorks in Object Mode — keymap items only, no modal left running:
  drag from a vert to a vert       join them (an edge across the face(s) between, bmesh connect_vert_pair); the far
                                   end pulls harder where verts are sparse, less where they crowd
  …holding Ctrl as you sweep       every vert passed joins the first one too (a star)
  …from a picked vert              every picked vert joins the vert it's released on (a star: click a vert, Ctrl +
                                   click another for the path between, drag from one of them)
  Ctrl + drag a vert               slide it along the edge you pull it toward, straight, as GG does; merge it into the
                                   vert at that edge's far end. TopoGlide on (the Q menu, under TopoFix): glide it
                                   across the surface as it was, on its curve (not the flat facets), merging onto a
                                   vert it lands on
  Ctrl + drag an edge              slide it across a face beside it (TopoGlide on: on the curve); merge it onto the far
                                   side
  …a picked vert, more picked      TopoGlide on: they all glide together on the surface; while dragging, R turns them,
                                   S scales them, G moves them again (round their middle, on the surface). Off:
                                   Blender's own vertex slide (GG) for them all
  Ctrl + Scroll                    turn the selected edge a step round its two faces, a step a notch
  1 / Shift + 1 (VertMerge)        merge the picked verts at the last one / in their middle (TopoGlide: on the curve)
  2 on two rows / loops of edges   bridge them (as many verts each; Blender's Bridge Edge Loops); one open ring:
                                   to the nearest other open ring with as many verts
  4 on a hole's corner / rim edge  fill it a face at a time, on the topology and the curve round it; hold 4: on round
  click                            select, as ever
Only what you can see is taken: a vert or an edge behind the surface isn't (in X-ray it is).
The Q menu's TopoFix toggles the tool on and off (back to the tool you had); everything above comes with it, and
TopoGlide shows under it while it's on (off each time TopoFix comes on: his "when you enable [it], topoglide should be
off"; back as its own toggle 2026-11-03 night, after a day always on: "we need GG slide on regular edges when we merge
vert, so the edge doesn't break ... I want it separate actually").
TopoFix comes on by itself the first time Edit Mode opens after MeshWorks starts or a file loads (Ryuu, 2026-11-04:
"topofix always on, and topoglide is gonna be off ... That should be the default add-on loadout").'''
import math

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.types import Operator, WorkSpaceTool
from bpy_extras import view3d_utils
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

TOOL = 'meshworks.topofix'
_PICK_PX = 14.0    # a vert this near the cursor is the one under it
# the drag's far end: a vert pulls the cursor from half the way to its nearest neighbour on screen, kept between these
# (px) — wide on sparse topology, tight where verts crowd; a slide's far end from 0.4 of the edge's length
_PULL_MIN, _PULL_MAX = 4.0, 28.0
_RAIL_HOLD = 10.0  # px: how much clearer another edge's way must be before a slide leaves the edge it's on
_EDGE_PX = 10.0    # Ctrl + press this near an edge (and no vert under it): the edge slides
_SMOOTH_DEG = 35.0  # TopoGlide: faces bending less than this from each other are one curved surface; more, a hard edge
_PREV_TOOL = [None]   # the Edit Mode tool TopoFix took over from (the toggle goes back to it)
# what the overlay draws: the vert under the cursor; the drag's own (world points)
_STATE = {'hover': None, 'drag': None}
_DRAW_HANDLES = []


def topofix_on(context):
    '''Is TopoFix the active Edit Mode tool?'''
    ws = getattr(context, 'workspace', None)
    if ws is None:   # (no window here, e.g. a timer) the first window's
        wins = context.window_manager.windows
        ws = wins[0].workspace if len(wins) else None
    try:
        t = ws.tools.from_space_view3d_mode('EDIT_MESH', create=False)
    except Exception:
        return False
    return t is not None and t.idname == TOOL


def topoglide_on(context):
    '''TopoGlide on (the Q menu, under TopoFix): a Ctrl + drag glides on the surface's curve; off, it slides straight
       along an edge, as GG does.'''
    return bool(getattr(context.scene, 'meshworks_topoglide', False))


def _coords(verts):
    return np.array([v.co[:] for v in verts], dtype=np.float64).reshape(-1, 3)


def _screen(context, obj, verts, co=None):
    '''Region pixels of verts (n, 2) and whether each is in front of the view (co: their places, if read already).'''
    region, rv3d = context.region, context.region_data
    if co is None:
        co = _coords(verts)
    m = np.array(rv3d.perspective_matrix @ obj.matrix_world)
    h = np.c_[co, np.ones(len(co))] @ m.T
    w = h[:, 3]
    front = w > 1e-9
    w = np.where(front, w, 1.0)
    xy = np.c_[(h[:, 0] / w + 1.0) * 0.5 * region.width, (h[:, 1] / w + 1.0) * 0.5 * region.height]
    return xy, front, w


def _vert_at(context, obj, bm, coord, px=_PICK_PX, skip=()):
    '''The shown vert nearest region pixel coord within px (of two about as near, the one nearer the eye), or None. A
       vert behind the surface isn't shown (in X-ray it is).'''
    if context.region is None or context.region_data is None:
        return None
    allv = bm.verts[:]
    shown = [not v.hide for v in allv]
    keep = [i for i, s in enumerate(shown) if s and allv[i] not in skip]
    if not keep:
        return None
    co = _coords(allv)
    verts = [allv[i] for i in keep]
    xy, front, depth = _screen(context, obj, verts, co[keep])
    d = np.hypot(xy[:, 0] - coord[0], xy[:, 1] - coord[1])
    d = np.where(front, d, np.inf)
    near = np.flatnonzero(d < px)
    if not len(near):
        return None
    sight, seen = _Sight(context, obj, bm, co, len(shown) - sum(shown)), []
    for i in near[np.argsort(d[near])]:
        if seen and d[i] >= d[seen[0]] + 2.0:
            break
        if sight.sees(verts[i].co, xy[i]):
            seen.append(i)
    if not seen:
        return None
    seen = np.array(seen, dtype=np.int64)
    return verts[int(seen[np.argmin(depth[seen])])]


def _join(bm, a, b):
    '''An edge from a to b — across the faces between (connect_vert_pair), else on a face they share: the edges it
       made (none: already joined, or no way across).'''
    if a is b or any(b in e.verts for e in a.link_edges):
        return []
    try:
        made = bmesh.ops.connect_vert_pair(bm, verts=[a, b]).get('edges', [])
    except Exception:
        made = []
    if not made and set(a.link_faces) & set(b.link_faces):
        try:
            made = bmesh.ops.connect_verts(bm, verts=[a, b]).get('edges', [])
        except Exception:
            made = []
    return list(made)


def _xray(context):
    try:
        sh = context.space_data.shading
    except AttributeError:
        return False
    return bool(sh.show_xray_wireframe if sh.type == 'WIREFRAME' else sh.show_xray)


_SIGHT = {'key': None, 'tree': None}   # the shown faces' search tree, kept while the mesh stays as it was


class _Sight:
    '''Is a point of the mesh in sight, or do the mesh's own shown faces stand in front of it (Ryuu, 2026-11-03: "this
       tool should not recognize verts we can't see")? The edit mesh, as Blender's own clicks see it, not what its
       modifiers make of it (Blender's ray cast on the object missed a plain cube's faces in Edit Mode). In X-ray
       everything is. The sight line runs from the point to the eye. The faces' search tree is kept while the
       mesh stays as it was (the hover asks at every mouse move): co, every vert's place, and hidden, how many are
       hidden, tell. A drag keeps the tree it started with.'''

    def __init__(self, context, obj, bm, co, hidden):
        self.region, self.rv3d = context.region, context.region_data
        self.inv = obj.matrix_world.inverted_safe()
        self.tree = None
        self.eps = 1e-4
        if _xray(context) or not len(co):
            return
        size = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0)))
        # the line starts this far off the point (the point's own faces pass through it)
        self.eps = 1e-4 * (size if size > 1e-9 else 1.0)
        key = (id(bm), len(bm.verts), len(bm.edges), len(bm.faces), hidden, hash(co.tobytes()))
        if _SIGHT['key'] != key:
            faces = [f for f in bm.faces if not f.hide]
            if len(faces) == len(bm.faces):
                tree = BVHTree.FromBMesh(bm)
            elif faces:
                bm.verts.index_update()
                tree = BVHTree.FromPolygons([v.co.copy() for v in bm.verts], [[v.index for v in f.verts] for f in faces])
            else:
                tree = None
            _SIGHT.update(key=key, tree=tree)
        self.tree = _SIGHT['tree']

    def sees(self, co, xy):
        '''Is co (object space; at region pixel xy on screen) in sight?'''
        if self.tree is None:
            return True
        u = self.inv @ view3d_utils.region_2d_to_origin_3d(self.region, self.rv3d, Vector(xy)) - co
        L = u.length
        if L <= 2.0 * self.eps:
            return True
        u /= L
        return self.tree.ray_cast(co + u * self.eps, u, L - self.eps)[0] is None


class _Pull:
    '''The drag's far end (Ryuu, 2026-11-03: "it could be a little bit better, a bit more magnetic ... But don't overdo
       it, because when they're gonna have like a really dense topology ... detect the density of topology"): every
       shown vert's place on screen, taken at the press (the view holds still while you drag), and the pull each has
       on the cursor — half the way to its nearest seen neighbour, between _PULL_MIN and _PULL_MAX. Verts behind the
       surface (as it was at the press) don't pull (in X-ray they do).'''

    def __init__(self, context, obj, bm):
        allv = bm.verts[:]
        shown = [not v.hide for v in allv]
        keep = [i for i, s in enumerate(shown) if s]
        co = _coords(allv)
        self.verts = [allv[i] for i in keep]
        self.xy, self.front, self.depth = _screen(context, obj, self.verts, co[keep])
        self.sight = _Sight(context, obj, bm, co, len(shown) - len(keep))
        self.seen = {}

    def _visible(self, i):
        s = self.seen.get(i)
        if s is None:
            s = self.seen[i] = self.sight.sees(self.verts[i].co, self.xy[i])
        return s

    def at(self, coord, skip=()):
        '''The vert pulling the cursor at region pixel coord, or None.'''
        if not self.verts:
            return None
        d = np.hypot(self.xy[:, 0] - coord[0], self.xy[:, 1] - coord[1])
        d = np.where(self.front, d, np.inf)
        local = np.flatnonzero(d < 3.0 * _PULL_MAX)
        if len(local) > 256:
            local = local[np.argsort(d[local])[:256]]
        local = np.array([i for i in local if self._visible(int(i))], dtype=np.int64)
        if not len(local):
            return None
        P = self.xy[local]
        if len(local) > 1:
            D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
            np.fill_diagonal(D, np.inf)
            spacing = D.min(axis=1)
        else:
            spacing = np.full(1, np.inf)
        pull = np.clip(0.5 * spacing, _PULL_MIN, _PULL_MAX)
        dl = d[local]
        ok = (dl < pull) & np.array([self.verts[i] not in skip for i in local], dtype=bool)
        if not ok.any():
            return None
        return self.verts[int(local[ok][np.argmin(dl[ok])])]


def _pn(P, N, w):
    '''The PN triangle (Vlachos et al. 2001) through corners P with normals N, at barycentric w: a cubic patch meeting
       each corner square to its normal, so a sphere's or a cylinder's facets read back as the round shape (within
       ~1-3 % of a facet's own sag, where the flat facet is 100 % in).'''
    (P1, P2, P3), (N1, N2, N3) = P, N

    def b(Pi, Pj, Ni):
        return (2.0 * Pi + Pj - (Pj - Pi).dot(Ni) * Ni) / 3.0
    b210, b120 = b(P1, P2, N1), b(P2, P1, N2)
    b021, b012 = b(P2, P3, N2), b(P3, P2, N3)
    b102, b201 = b(P3, P1, N3), b(P1, P3, N1)
    E = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0
    b111 = E + (E - (P1 + P2 + P3) / 3.0) / 2.0
    u, v, t = w
    return (P1 * u ** 3 + P2 * v ** 3 + P3 * t ** 3
            + 3.0 * (b210 * u * u * v + b120 * u * v * v + b201 * u * u * t
                     + b021 * v * v * t + b102 * u * t * t + b012 * v * t * t)
            + 6.0 * b111 * u * v * t)


class _Surface:
    '''TopoGlide's ground (Ryuu, 2026-11-03: "make sure this TopoGlide does not touch the curvature of the surface. It
       just glides the vert ... across the curvature"): the mesh as it was at the press, a ray onto it read back on the
       curve through the verts, not on the flat facets between them (a vert on a facet sits inside the curve: the
       dent he saw). Each facet's triangles become PN patches from their corners' normals — the faces round a corner
       that bend less than _SMOOTH_DEG from that facet, by area — so a hard edge stays hard, and a facet whose
       corners all face its own way stays exactly flat. The moving verts are read where they were.'''

    def __init__(self, bm, moving):
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        self.bm = bm
        self.bvh = BVHTree.FromBMesh(bm)
        self.moving = dict(moving)              # BMVert: its place at the press
        self.faces = {}                         # BMFace: (normal, area) as it was
        for v in self.moving:
            for f in v.link_faces:
                self._face(f)
        self.tess = {}
        self.normals = {}
        self.smooth = math.cos(math.radians(_SMOOTH_DEG))
        self.flat = math.cos(math.radians(1.0))

    def _co(self, v):
        return self.moving.get(v, v.co)

    def _face(self, f):
        s = self.faces.get(f)
        if s is None:
            f.normal_update()
            s = self.faces[f] = (f.normal.copy(), f.calc_area())
        return s

    def _normal(self, f, v):
        n = self.normals.get((f, v))
        if n is None:
            nf = self._face(f)[0]
            n = Vector()
            for g in v.link_faces:
                ng, ag = self._face(g)
                if ng.dot(nf) >= self.smooth:
                    n += ng * ag
            n = n.normalized() if n.length > 1e-12 else nf.copy()
            self.normals[(f, v)] = n
        return n

    def at(self, ro, rd, normal=False):
        '''Where the ray (object space) meets the surface as it was, on its curve; None off the mesh. normal: with the
           curve's normal there, (point, normal).'''
        hit, _, fi, _ = self.bvh.ray_cast(ro, rd)
        return None if hit is None or fi is None else self._curve(hit, fi, normal)

    def near(self, p, normal=False):
        '''The surface as it was, on its curve, where it's nearest p (object space); None with no faces. normal: with
           the curve's normal there, (point, normal).'''
        hit, _, fi, _ = self.bvh.find_nearest(p)
        return None if hit is None or fi is None else self._curve(hit, fi, normal)

    def _curve(self, hit, fi, normal=False):
        '''hit, a point on face index fi's facet, lifted onto the curve through its verts (normal: and the curve's
           normal there, the corners' blended).'''
        from mathutils.geometry import barycentric_transform, tessellate_polygon
        f = self.bm.faces[fi]
        vs = list(f.verts)
        pts = [self._co(v) for v in vs]
        tris = self.tess.get(f)
        if tris is None:
            tris = self.tess[f] = tessellate_polygon([pts]) if len(vs) > 3 else [(0, 1, 2)]
        best = None
        for tri in tris:
            w = barycentric_transform(hit, *(pts[i] for i in tri),
                                      Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)))
            if best is None or min(w) > min(best[1]):
                best = (tri, w)
        tri, w = best
        N = [self._normal(f, vs[i]) for i in tri]
        nf = self._face(f)[0]
        if all(n.dot(nf) >= self.flat for n in N):
            return (hit, nf.copy()) if normal else hit      # a flat facet: flat
        w = Vector([max(0.0, c) for c in w])
        w /= max(sum(w), 1e-12)
        p = _pn([pts[i] for i in tri], N, w)
        if not normal:
            return p
        n = N[0] * w[0] + N[1] * w[1] + N[2] * w[2]
        return p, (n.normalized() if n.length > 1e-12 else nf.copy())


_GLIDED = {'key': None, 'was': {}}   # TopoGlide's moves while nothing else moved them: vert index -> (was, went)


def _mesh_key(obj, bm):
    return (obj.data.as_pointer(), len(bm.verts), len(bm.edges), len(bm.faces))


def _surface_as_was(obj, bm, moving):
    '''A glide's surface: the mesh as it was before TopoGlide moved any of it (Ryuu, 2026-11-03: "make sure this
       TopoGlide does not touch the curvature"). A vert an earlier glide moved, and nothing has moved since, is read
       where it was — so a glide again goes on the curve, not on the faces the last one bent (a second drag of a row
       already moved sat 0.7 of a face's sag off a sphere). moving: the verts this glide moves, each where it is.'''
    key = _mesh_key(obj, bm)
    if _GLIDED['key'] != key:
        _GLIDED.update(key=key, was={})
    bm.verts.ensure_lookup_table()
    back = {}
    for i, (was, went) in list(_GLIDED['was'].items()):
        v = bm.verts[i] if i < len(bm.verts) else None
        if v is not None and (v.co - went).length < 1e-7:
            back[v] = was
        else:
            del _GLIDED['was'][i]       # moved since by something else: read as it is
    now = {v: v.co.copy() for v in back}
    for v, was in back.items():
        v.co = was
    try:
        return _Surface(bm, {**back, **{v: back.get(v, co) for v, co in moving.items()}})
    finally:
        for v, co in now.items():
            v.co = co
        # (the faces' own normals, read as they were for the surface: as they are again)
        for f in {f for v in now for f in v.link_faces}:
            f.normal_update()
        for v in now:
            v.normal_update()


def _glided(obj, bm, surface, verts):
    '''After a glide, for the next: where each of verts was (on the surface it glided on) and where it went.'''
    bm.verts.index_update()
    _GLIDED['key'] = _mesh_key(obj, bm)
    for v in verts:
        if v.is_valid:
            _GLIDED['was'][v.index] = (surface.moving.get(v, v.co).copy(), v.co.copy())


def _edge_near(context, obj, bm, coord, px):
    '''The shown edge whose line on screen passes within px of region pixel coord (the nearest), or None. Where an
       edge passes behind the surface it isn't shown (in X-ray it is).'''
    if context.region is None or context.region_data is None:
        return None
    edges = [e for e in bm.edges if not e.hide]
    if not edges:
        return None
    bm.verts.index_update()
    allv = bm.verts[:]
    co = _coords(allv)
    xy, front, depth = _screen(context, obj, allv, co)
    ij = np.array([(e.verts[0].index, e.verts[1].index) for e in edges], dtype=np.int64)
    p, d = xy[ij[:, 0]], xy[ij[:, 1]] - xy[ij[:, 0]]
    c = np.asarray(coord, dtype=np.float64)
    t = np.clip(((c - p) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
    dist = np.hypot(*(p + d * t[:, None] - c).T)
    dist = np.where(front[ij[:, 0]] & front[ij[:, 1]], dist, np.inf)
    near = np.flatnonzero(dist < px)
    sight = _Sight(context, obj, bm, co, sum(v.hide for v in allv))
    for k in near[np.argsort(dist[near])]:
        # the edge's own point under the cursor (t on screen; s along the edge — perspective draws its near end longer)
        w0, w1 = depth[ij[k, 0]], depth[ij[k, 1]]
        s = t[k] * w0 / max((1.0 - t[k]) * w1 + t[k] * w0, 1e-12)
        a, b = edges[k].verts
        if sight.sees(a.co.lerp(b.co, s), p[k] + d[k] * t[k]):
            return edges[k]
    return None


def _edge_px(context, obj, edges, coord):
    '''Of edges, the one whose line on screen passes nearest region pixel coord (both ends in front), or None.'''
    verts = list({v for e in edges for v in e.verts})
    xy, front, _ = _screen(context, obj, verts)
    at = {v: i for i, v in enumerate(verts)}
    c = np.array(coord, dtype=np.float64)
    best, near = None, math.inf
    for e in edges:
        i, j = at[e.verts[0]], at[e.verts[1]]
        if not (front[i] and front[j]):
            continue
        p, d = xy[i], xy[j] - xy[i]
        L2 = float(d @ d)
        t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((c - p) @ d) / L2))
        dist = float(np.hypot(*(p + d * t - c)))
        if dist < near:
            best, near = e, dist
    return best


def _redraw(context):
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class VIEW3D_T_topofix(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL
    bl_label = 'TopoFix'
    bl_description = ('𝗗𝗿𝗮𝗴: join a point to another.\n𝗖𝘁𝗿𝗹+𝗱𝗿𝗮𝗴: slide a point and merge it')
    bl_icon = 'ops.mesh.polybuild_hover'
    bl_widget = None
    bl_keymap = (
        # (Blender runs an add-on tool's keys from the bottom of this list up — it puts each at the top of the keymap
        # in turn — so no two here may take the same event. Clicks that select are Blender's own 3D View keys, after
        # these: a Shift + click select here once ran first and took a Shift + click meant for TopoFix, 2026-11-03.)
        ('meshworks.topofix_drag', {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG'}, None),
        ('meshworks.topofix_drag', {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG', 'ctrl': True}, None),
        # Ctrl + Scroll: the selected edge turns a step round its two faces, each notch (no edge picked: the
        # view's own Ctrl + Scroll)
        ('meshworks.topofix_turn', {'type': 'WHEELUPMOUSE', 'value': 'PRESS', 'ctrl': True},
         {'properties': [('use_ccw', False)]}),
        ('meshworks.topofix_turn', {'type': 'WHEELDOWNMOUSE', 'value': 'PRESS', 'ctrl': True},
         {'properties': [('use_ccw', True)]}),
        # VertMerge (Ryuu, 2026-11-03: "One is going to be merging verts ... at last, and shift 1 is going to be in the
        # middle"), built in: on whenever TopoFix is ("It's gonna be built in"); with any other tool, 1 / 2 switch the
        # select modes as ever. (3 is Clean Mesh's own key, any tool, Object Mode too: km.py)
        ('meshworks.vertmerge', {'type': 'ONE', 'value': 'PRESS'}, {'properties': [('at', 'LAST')]}),
        ('meshworks.vertmerge', {'type': 'ONE', 'value': 'PRESS', 'shift': True}, {'properties': [('at', 'CENTER')]}),
        ('meshworks.topofix_bridge', {'type': 'TWO', 'value': 'PRESS'}, None),
        # 4: a hole filled a face at a time from the corner or rim edge picked; held, it goes on (each repeat a face)
        ('meshworks.topofix_fill', {'type': 'FOUR', 'value': 'PRESS', 'repeat': True}, None),
        # the vert under the cursor lights up as it moves (it passes every move on — no modal)
        ('meshworks.topofix_hover', {'type': 'MOUSEMOVE', 'value': 'ANY', 'any': True}, None),
    )


class MESHWORKS_OT_topofix_hover(Operator):
    '''Light up the point TopoFix would take'''
    bl_idname = 'meshworks.topofix_hover'
    bl_label = 'TopoFix Hover'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def invoke(self, context, event):
        if _STATE['drag'] is None and context.region is not None and context.region.type == 'WINDOW':
            obj = context.edit_object
            # (the bmesh held while its vert is read: a dropped one takes its verts with it — "BMVert has been removed")
            bm = bmesh.from_edit_mesh(obj.data)
            try:
                v = _vert_at(context, obj, bm, (event.mouse_region_x, event.mouse_region_y))
                p = None if v is None else obj.matrix_world @ v.co
            except Exception:
                p = None
            old = _STATE['hover']
            if (p is None) != (old is None) or (p is not None and (p - old).length > 1e-9):
                _STATE['hover'] = p
                _redraw(context)
        return {'CANCELLED', 'PASS_THROUGH'}


class MESHWORKS_OT_topofix_drag(Operator):
    '''𝗗𝗿𝗮𝗴: join a point to another.\n𝗖𝘁𝗿𝗹+𝗱𝗿𝗮𝗴: slide a point and merge it'''
    bl_idname = 'meshworks.topofix_drag'
    bl_label = 'TopoFix'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def invoke(self, context, event):
        region = context.region
        if region is None or context.region_data is None:
            return {'CANCELLED'}
        if event.value == 'CLICK_DRAG':
            press = (event.mouse_prev_press_x - region.x, event.mouse_prev_press_y - region.y)
        else:
            press = (event.mouse_region_x, event.mouse_region_y)
        self.obj = context.edit_object
        self.bm = bmesh.from_edit_mesh(self.obj.data)
        self.a = _vert_at(context, self.obj, self.bm, press)
        self.sides = None      # EDGE: per face beside it, (face, where its first vert goes, where its second goes)
        if self.a is None and event.ctrl:
            # Ctrl + drag on an edge: the edge slides across a face beside it (Ryuu: "It just glides the vert or an
            # edge across the surface")
            e = _edge_near(context, self.obj, self.bm, press, _EDGE_PX)
            if e is not None and e.link_faces:
                self.a, self.a2 = e.verts
                self.sides = self._sides(e)
        if self.a is None:
            # off every vert: a box select from there, as the select tool does
            try:
                bpy.ops.view3d.select_box('INVOKE_DEFAULT', mode='SET')
            except Exception:
                pass
            return {'CANCELLED'}
        self.mode = 'EDGE' if self.sides else ('SLIDE' if event.ctrl else 'JOIN')
        # Ctrl + drag a picked vert with more picked: all of them go together on the surface — G moves, R turns, S
        # scales them (Ryuu, 2026-11-03: "if I have multiple vert selected ... hold control and move them, I want them
        # to move at the same time ... rotate them scale them and move them freely on the surface")
        self.moving = {}
        self.glide = topoglide_on(context)
        if self.mode == 'SLIDE' and self.a.select:
            picked = [v for v in self.bm.verts if v.select and not v.hide]
            if len(picked) > 1:
                if not self.glide:
                    # TopoGlide off: Blender's own vertex slide (GG) for all of them; it runs on its own
                    try:
                        bpy.ops.transform.vert_slide('INVOKE_DEFAULT', release_confirm=True)
                    except Exception as e:
                        print(F'MeshWorks: TopoFix GG for the picked verts skipped: {e}')
                    return {'CANCELLED'}
                self.mode = 'GROUP'
                self.moving = {v: v.co.copy() for v in picked}
        # JOIN from a picked vert: every picked vert goes to the vert it's released on, a star (Ryuu, 2026-11-03:
        # "click control, click drag ... you're going to be dragging one point, and you can connect it to only one
        # vert")
        self.group = [] if self.mode != 'JOIN' or not self.a.select else \
            [v for v in self.bm.verts if v.select and not v.hide and v is not self.a]
        self.a0 = self.a.co.copy()
        self.a20 = self.a2.co.copy() if self.sides else None
        self.press = Vector(press)
        self.b = None          # JOIN: the vert under the cursor; SLIDE: the vert it lands on
        self.stars = []        # JOIN + Ctrl: every vert swept over
        self.side = None       # EDGE: which face it slides across
        self.land = False      # EDGE: on that face's far side
        self.cursor = Vector((float(event.mouse_region_x), float(event.mouse_region_y)))
        self.pull = _Pull(context, self.obj, self.bm) if self.mode in {'JOIN', 'SLIDE'} else None
        self.surface = None
        if self.mode != 'JOIN' and self.glide:
            # TopoGlide: the surface as it is now, on its curve — the vert keeps to it however it moves
            moving = dict(self.moving) or {self.a: self.a0}
            if self.sides:
                moving[self.a2] = self.a20
            self.surface = _surface_as_was(self.obj, self.bm, moving)
        if self.mode == 'SLIDE' and not self.glide:
            self._gg_start(context)
        if self.sides:
            self._edge_screen(context)
        if self.mode == 'GROUP':
            self._group_start(context, 'MOVE', press)
        _STATE['hover'] = None
        _STATE['drag'] = {}
        self._update(context, event)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _show(self, context):
        mw = self.obj.matrix_world
        d = _STATE['drag']
        d['a'] = mw @ self.a.co
        d['cursor'] = self.cursor.copy()
        d['b'] = None if self.b is None else mw @ self.b.co
        d['stars'] = [mw @ v.co for v in self.stars]
        d['mode'] = self.mode
        if self.mode == 'GROUP':
            d['pivot'] = None if self.pivot is None else mw @ self.pivot[0]
        if self.mode == 'EDGE':
            d['a2'] = mw @ self.a2.co
            d['rails'], d['land'] = [], []
            if self.side is not None:
                _, na, nb = self.sides[self.side]
                d['rails'] = [(mw @ self.a0, mw @ na.co), (mw @ self.a20, mw @ nb.co)]
                if self.land:
                    d['land'] = [mw @ na.co, mw @ nb.co]
        if self.mode == 'SLIDE' and not self.glide:
            # GG: the edge it slides along
            d['rails'] = [] if self.rail is None else [(mw @ self.a0, mw @ self.gg[self.rail][0].co)]
        if context.area is not None:
            if self.mode == 'JOIN' and self.group:
                txt = F'TopoFix star — release on a vert: all {len(self.group) + 1} picked verts join it · right-click / Esc: cancel'
            elif self.mode == 'JOIN':
                txt = 'TopoFix — release on a vert to join it · Ctrl: sweep more verts in (a star) · right-click / Esc: cancel'
            elif self.mode == 'EDGE' and not self.glide:
                txt = 'TopoFix edge — across the face beside it, straight · the far side merges · right-click / Esc: cancel'
            elif self.mode == 'EDGE':
                txt = 'TopoGlide edge — across the face beside it, on the curve · the far side merges · right-click / Esc: cancel'
            elif self.mode == 'GROUP':
                txt = (F'TopoGlide — all {len(self.moving)} picked verts on the surface: '
                       F'{ {"MOVE": "moving", "ROTATE": "turning", "SCALE": "scaling"}[self.sub] } · G move · R turn · '
                       'S scale · let go: done · right-click / Esc: cancel')
            elif self.glide:
                txt = 'TopoGlide — the vert keeps to the surface · release on a vert to merge · right-click / Esc: cancel'
            else:
                txt = 'TopoFix — along the edge (GG) · at its far vert, release to merge · right-click / Esc: cancel'
            context.area.header_text_set(txt)
        _redraw(context)

    def _update(self, context, event):
        coord = (event.mouse_region_x, event.mouse_region_y)
        self.cursor = Vector((float(coord[0]), float(coord[1])))
        if self.mode == 'JOIN':
            self.b = self.pull.at(coord, skip={self.a, *self.group})
            if event.ctrl and not self.group and self.b is not None and self.b not in self.stars:
                self.stars.append(self.b)
        elif self.mode == 'EDGE':
            self._edge_slide(coord)
        elif self.mode == 'GROUP':
            self._group(context, coord)
        elif self.glide:
            self._glide(context, coord)
        else:
            self._gg_slide(coord)
        self._show(context)

    @staticmethod
    def _sides(e):
        '''Per face beside edge e: (face, the vert next to e's first on it, the vert next to its second) — where each
           end slides to (on a triangle, both to its third vert).'''
        a, b = e.verts
        out = []
        for f in e.link_faces:
            vs = list(f.verts)
            n = len(vs)
            ia, ib = vs.index(a), vs.index(b)
            na = vs[(ia - 1) % n] if vs[(ia + 1) % n] == b else vs[(ia + 1) % n]
            nb = vs[(ib - 1) % n] if vs[(ib + 1) % n] == a else vs[(ib + 1) % n]
            out.append((f, na, nb))
        return out

    def _edge_screen(self, context):
        '''Each side's way on screen: the mean of its two rails (the view holds still while you drag).'''
        region, rv3d = context.region, context.region_data
        mw = self.obj.matrix_world

        def s(co):
            return view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ co)
        self.side_ways = []
        for _, na, nb in self.sides:
            p = [s(self.a0), s(na.co), s(self.a20), s(nb.co)]
            self.side_ways.append(None if any(q is None for q in p) else ((p[1] - p[0]) + (p[3] - p[2])) / 2.0)

    def _rail(self, f, v, v0, n, t):
        '''Where end v (at v0 at the press) is at t of the way to n, on the curve the PN patch of f gives that edge (so
           the edge keeps to the round shape as it goes; on a flat face, the straight edge). TopoGlide off: straight.'''
        if not self.glide:
            return v0.lerp(n.co, t)
        P0, P3 = v0, n.co.copy()
        N0, N3 = self.surface._normal(f, v), self.surface._normal(f, n)
        b1 = (2.0 * P0 + P3 - (P3 - P0).dot(N0) * N0) / 3.0
        b2 = (2.0 * P3 + P0 - (P0 - P3).dot(N3) * N3) / 3.0
        u = 1.0 - t
        return P0 * u ** 3 + 3.0 * b1 * u * u * t + 3.0 * b2 * u * t * t + P3 * t ** 3

    def _edge_slide(self, coord):
        '''The edge across the face beside it the mouse pulls toward (that face holds until another is clearly the
           way), as far as the mouse goes; near the far side, on it.'''
        m = Vector(coord) - self.press
        best = None
        for k, way in enumerate(self.side_ways):
            if way is None or way.length < 1e-6:
                continue
            L = way.length
            along = m.dot(way) / L
            score = along + (_RAIL_HOLD if k == self.side else 0.0)
            if best is None or score > best[0]:
                best = (score, along, k, L)
        self.land = False
        if best is None or best[1] <= 0.0:
            self.side = None
            self.a.co, self.a2.co = self.a0, self.a20
        else:
            _, along, k, L = best
            self.side = k
            t = min(1.0, along / L)
            if (1.0 - t) * L <= min(_PULL_MAX, max(_PULL_MIN, 0.4 * L)):
                t, self.land = 1.0, True
            f, na, nb = self.sides[k]
            self.a.co = self._rail(f, self.a, self.a0, na, t)
            self.a2.co = self._rail(f, self.a2, self.a20, nb, t)
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)

    def _gg_start(self, context):
        '''GG (TopoGlide off): on screen, the way from the dragged vert to each vert an edge away.'''
        region, rv3d = context.region, context.region_data
        mw = self.obj.matrix_world
        s0 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ self.a0)
        self.gg, self.rail = [], None
        for e in self.a.link_edges:
            n = e.other_vert(self.a)
            s1 = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ n.co)
            if s0 is not None and s1 is not None and (s1 - s0).length > 1e-6:
                self.gg.append((n, s1 - s0))

    def _gg_slide(self, coord):
        '''GG: straight along the edge the mouse pulls toward (it holds until another is clearly the way), as far as the
           mouse goes; near the far vert, on it (merged on release) — the edge stays straight (Ryuu, 2026-11-03: "we
           need GG slide on regular edges when we merge vert, so the edge doesn't break").'''
        m = Vector(coord) - self.press
        best = None
        for k, (n, way) in enumerate(self.gg):
            L = way.length
            along = m.dot(way) / L
            score = along + (_RAIL_HOLD if k == self.rail else 0.0)
            if best is None or score > best[0]:
                best = (score, along, k, L)
        self.b = None
        if best is None or best[1] <= 0.0:
            self.rail = None
            self.a.co = self.a0
        else:
            _, along, k, L = best
            self.rail = k
            n = self.gg[k][0]
            t = min(1.0, along / L)
            if (1.0 - t) * L <= min(_PULL_MAX, max(_PULL_MIN, 0.4 * L)):
                t, self.b = 1.0, n
            self.a.co = self.a0.lerp(n.co, t)
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)

    def _ray(self, context, coord):
        '''The view's ray through region pixel coord, in the mesh's own space.'''
        region, rv3d = context.region, context.region_data
        inv = self.obj.matrix_world.inverted_safe()
        ro = inv @ view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        rd = (inv.to_3x3() @ view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)).normalized()
        return ro, rd

    def _glide(self, context, coord):
        '''On the surface as it was at the press, under the mouse; on a vert near the cursor, that vert.'''
        self.b = self.pull.at(coord, skip={self.a})
        if self.b is not None:
            self.a.co = self.b.co.copy()
        else:
            hit = self.surface.at(*self._ray(context, coord))
            if hit is not None:
                self.a.co = hit
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)

    def _group_start(self, context, sub, coord):
        '''GROUP's G / R / S, from where the picked verts are now: a move goes from the surface under the cursor; a turn
           or a scale goes round their middle, on the surface.'''
        self.sub = sub
        self.base = {v: v.co.copy() for v in self.moving}
        self.pivot = None
        up = Vector((0.0, 0.0, 1.0))
        if sub == 'MOVE':
            self.anchor = self.surface.at(*self._ray(context, coord), normal=True) or \
                self.surface.near(self.a.co, normal=True) or (self.a.co.copy(), up)
            return
        mid, n = self._group_axis(context)
        # the axis's own spot on the surface (the pivot shown, the mouse turns round it on screen)
        c = self.surface.at(mid, n) or self.surface.at(mid, -n) or mid
        pc = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, self.obj.matrix_world @ c)
        pc = Vector(coord) if pc is None else Vector(pc)
        d0 = Vector(coord) - pc
        self.pivot = (c, n, pc, d0 if d0.length >= 4.0 else Vector((40.0, 0.0)), mid)

    def _group_axis(self, context):
        '''GROUP's turn / scale axis, (a point on it: the picked verts' middle, its unit way): the way the surface
           faces under them (their normals as it was, summed); a ring of them, whose normals cancel out, round the axis
           of the plane they lie in best (Ryuu, 2026-11-04: "when you rotate verts with Topoglide on, it actually messes
           up the curvature" — a sphere's equator turned round the normal of a surface point nearest its middle, the
           sphere's centre: any point, a sideways axis). Facing you.'''
        pts = list(self.base.values())
        mid = sum(pts, Vector()) / len(pts)
        acc = Vector()
        for v in self.base:
            got = self.surface.near(self.surface._co(v), normal=True)
            if got is not None:
                acc += got[1]
        if acc.length > 0.3 * len(pts) or len(pts) < 3:
            n = acc.normalized() if acc.length > 1e-9 else Vector((0.0, 0.0, 1.0))
        else:
            a = np.array([tuple(p - mid) for p in pts])
            _w, vec = np.linalg.eigh(a.T @ a)
            n = Vector(vec[:, 0].tolist()).normalized()   # the least spread: the plane's normal
        sm = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, self.obj.matrix_world @ mid)
        if sm is not None and n.dot(self._ray(context, sm)[1]) > 0.0:
            n = -n
        return mid, n

    def _group(self, context, coord):
        '''GROUP: the picked verts moved, turned or scaled together, each back onto the surface as it was.'''
        if self.sub == 'MOVE':
            got = self.surface.at(*self._ray(context, coord), normal=True)
            if got is None:
                return
            (h, n1), (p0, n0) = got, self.anchor
            # the surface's own turn from there to here goes with them (a sphere: round its middle, the shape kept)
            q = n0.rotation_difference(n1)
            to = {v: h + q @ (b - p0) for v, b in self.base.items()}
        else:
            _c, n, pc, d0, mid = self.pivot
            d = Vector(coord) - pc
            if self.sub == 'ROTATE':
                ang = math.atan2(d.y, d.x) - math.atan2(d0.y, d0.x)
                if n.dot(self._ray(context, pc)[1]) > 0.0:
                    ang = -ang          # anticlockwise on screen: about the normal that faces you
                q = Quaternion(n, ang)
                to = {v: mid + q @ (b - mid) for v, b in self.base.items()}
            else:
                # out from the axis (along it they stay): the surface takes them back on below
                s = d.length / max(d0.length, 1e-6)
                to = {}
                for v, b in self.base.items():
                    r = b - mid
                    ax = n * r.dot(n)
                    to[v] = mid + ax + (r - ax) * s
        for v, p in to.items():
            on = self.surface.near(p)
            v.co = p if on is None else on
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)

    def modal(self, context, event):
        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            if self.mode == 'GROUP':
                for v, co in self.moving.items():
                    if v.is_valid:
                        v.co = co
                bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)
            elif self.mode in {'SLIDE', 'EDGE'}:
                self.a.co = self.a0
                if self.mode == 'EDGE':
                    self.a2.co = self.a20
                bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)
            self._end(context)
            return {'CANCELLED'}
        if self.mode == 'GROUP' and event.value == 'PRESS' and event.type in {'G', 'R', 'S'}:
            self._group_start(context, {'G': 'MOVE', 'R': 'ROTATE', 'S': 'SCALE'}[event.type],
                              (event.mouse_region_x, event.mouse_region_y))
            self._update(context, event)
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE' or event.type in {'LEFT_CTRL', 'RIGHT_CTRL'}:
            self._update(context, event)
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            return self._finish(context)
        return {'RUNNING_MODAL'}

    def _finish(self, context):
        bm = self.bm
        if self.mode == 'JOIN':
            if self.group:
                # the picked verts, all to the vert it's released on (a star)
                targets = [] if self.b is None else [self.b]
                pairs = [(v, self.b) for v in [self.a] + self.group] if targets else []
            else:
                targets = list(self.stars)
                if self.b is not None and self.b not in targets:
                    targets.append(self.b)
                pairs = [(self.a, t) for t in targets]
            made = sum(len(_join(bm, v, t)) for v, t in pairs if v.is_valid and t.is_valid)
            bmesh.update_edit_mesh(self.obj.data)
            self._end(context)
            if not made:
                self.report({'INFO'}, 'TopoFix: nothing to join' if targets else 'TopoFix: let go on a point to join it')
                return {'CANCELLED'}
            self.report({'INFO'}, F'TopoFix: {made} edge(s) joined')
            return {'FINISHED'}
        if self.mode == 'EDGE':
            # on the far side: both ends merged into it (the face between goes); else left where it slid
            if self.land and self.side is not None:
                _, na, nb = self.sides[self.side]
                tm = {v: n for v, n in ((self.a, na), (self.a2, nb)) if v.is_valid and n.is_valid and v != n}
                if tm:
                    for v, n in tm.items():
                        v.co = n.co.copy()
                    bmesh.ops.weld_verts(bm, targetmap=tm)
                    bmesh.update_edit_mesh(self.obj.data)
                    self._end(context)
                    self.report({'INFO'}, 'TopoFix: merged')
                    return {'FINISHED'}
            if self.glide:
                _glided(self.obj, bm, self.surface, (self.a, self.a2))
            bmesh.update_edit_mesh(self.obj.data)
            self._end(context)
            return {'FINISHED'}
        if self.mode == 'GROUP':
            _glided(self.obj, bm, self.surface, self.moving)
            bmesh.update_edit_mesh(self.obj.data)
            self._end(context)
            self.report({'INFO'}, F'TopoGlide: {len(self.moving)} points moved')
            return {'FINISHED'}
        # SLIDE: on a vert — merged into it; else left where it slid
        if self.b is not None and self.b.is_valid and self.a.is_valid and self.b is not self.a:
            self.a.co = self.b.co.copy()
            bmesh.ops.weld_verts(bm, targetmap={self.a: self.b})
            bmesh.update_edit_mesh(self.obj.data)
            self._end(context)
            self.report({'INFO'}, 'TopoFix: merged')
            return {'FINISHED'}
        if self.glide:
            _glided(self.obj, bm, self.surface, (self.a,))
        bmesh.update_edit_mesh(self.obj.data)
        self._end(context)
        return {'FINISHED'}

    def _end(self, context):
        _STATE['drag'] = None
        # the run's edit mesh let go (its surface holds it too) — 2026-11-21: kept on the finished operator, as
        # Symmetrize's was, a modal Ctrl+B and Tab out left it on freed memory: a crash when the operator was let go
        self.bm = self.surface = None
        if context.area is not None:
            context.area.header_text_set(None)
        _redraw(context)


class MESHWORKS_OT_topofix_turn(Operator):
    '''𝗖𝘁𝗿𝗹+𝗦𝗰𝗿𝗼𝗹𝗹: turn the selected edge'''
    bl_idname = 'meshworks.topofix_turn'
    bl_label = 'TopoFix Turn Edge'
    bl_options = {'REGISTER', 'UNDO'}

    use_ccw: bpy.props.BoolProperty(name='Counter-Clockwise', default=False)
    edge_index: bpy.props.IntProperty(default=-1, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def invoke(self, context, event):
        # (Ryuu, 2026-11-03: "when you select an edge and hold control. And scroll your mouse, it's going to rotate
        # that edge ... and just going around")
        if context.region is None or context.region_data is None:
            return {'PASS_THROUGH'}
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        edges = [e for e in bm.edges if e.select and not e.hide]
        if not edges:
            return {'PASS_THROUGH'}     # no edge picked: the view's own Ctrl + Scroll
        # of several picked, the one under the cursor
        e = edges[0] if len(edges) == 1 else _edge_px(context, obj, edges, (event.mouse_region_x, event.mouse_region_y))
        if e is None:
            return {'PASS_THROUGH'}
        bm.edges.index_update()
        self.edge_index = e.index
        return self.execute(context)

    def execute(self, context):
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        if not 0 <= self.edge_index < len(bm.edges):
            return {'CANCELLED'}
        e = bm.edges[self.edge_index]
        if len(e.link_faces) != 2:
            self.report({'INFO'}, 'TopoFix: an edge turns between two faces')
            return {'CANCELLED'}
        ends = list(e.verts)
        new = bmesh.ops.rotate_edges(bm, edges=[e], use_ccw=self.use_ccw).get('edges', [])
        if not new:
            self.report({'INFO'}, "TopoFix: this edge can't turn")
            return {'CANCELLED'}
        # the turned edge stays the one picked, so the next notch turns it on
        for v in ends:
            if v.is_valid:
                v.select_set(False)
        for ne in new:
            ne.select_set(True)
        bm.select_flush_mode()
        bm.select_history.clear()
        bm.select_history.add(new[0])
        bmesh.update_edit_mesh(obj.data)
        return {'FINISHED'}


def _switch(on):
    '''TopoFix's tool on (the Edit Mode tool it takes over from remembered) or back to that one; in a 3D View.'''
    ctx = bpy.context
    win, area = ctx.window, ctx.area if ctx.area is not None and ctx.area.type == 'VIEW_3D' else None
    if area is None:
        # (a click in the Q menu: no area) a 3D View in this window first
        wins = [w for w in ctx.window_manager.windows if w == ctx.window]
        wins += [w for w in ctx.window_manager.windows if w != ctx.window]
        for w in wins:
            a = next((a for a in w.screen.areas if a.type == 'VIEW_3D'), None)
            if a is not None:
                win, area = w, a
                break
    if area is None:
        return False
    region = next((r for r in area.regions if r.type == 'WINDOW'), None)
    with ctx.temp_override(window=win, area=area, region=region):
        if bpy.context.mode != 'EDIT_MESH':
            return False   # its tool is Edit Mode's: never the Object Mode tool switched
        try:
            cur = bpy.context.workspace.tools.from_space_view3d_mode('EDIT_MESH', create=False)
        except Exception:
            cur = None
        cur_id = cur.idname if cur is not None else None
        if on and cur_id != TOOL:
            _PREV_TOOL[0] = cur_id
            bpy.ops.wm.tool_set_by_id(name=TOOL, space_type='VIEW_3D')
        elif not on and cur_id == TOOL:
            back = _PREV_TOOL[0] if _PREV_TOOL[0] and _PREV_TOOL[0] != TOOL else 'builtin.select_box'
            bpy.ops.wm.tool_set_by_id(name=back, space_type='VIEW_3D')
    _STATE['hover'] = None
    _redraw(ctx)
    return True


# TopoFix OFF at the start (Ryuu, 2026-11-08: "the TopoFix should be turned off by default when you launch it, because
# people are going to be confused about these dots ... Make sure that when the add-on launches, the TopoFix in edit mode
# is actually turned off"; from 2026-11-04 it came on by itself): the first time Edit Mode opens on a mesh after
# MeshWorks starts or a file loads, its tool goes back to Select Box if it's on (a file or a startup file saved with it
# on). Turned on after that (Q > TopoFix), it stays on until the next start or load. (The flag keeps its old name: the
# tests switch the step off with it.)
_ON_AT_START = [True]
_MSG_OWNER = object()


def _on_at_start():
    '''(a timer) TopoFix off, once, when Edit Mode is open on a mesh.'''
    if not _ON_AT_START[0]:
        return None
    try:
        ctx = bpy.context
        if topofix_on(ctx):
            if _switch(False):   # (False outside Edit Mode: the next mode change tries again)
                _ON_AT_START[0] = False
        elif ctx.mode == 'EDIT_MESH':
            _ON_AT_START[0] = False
    except Exception as e:
        print(F'MeshWorks: TopoFix off at the start skipped: {e}')
    return None


def _mode_changed():
    if _ON_AT_START[0]:
        bpy.app.timers.register(_on_at_start, first_interval=0.0)


def _watch_modes():
    bpy.msgbus.clear_by_owner(_MSG_OWNER)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Object, 'mode'), owner=_MSG_OWNER, args=(), notify=_mode_changed)


@persistent
def _on_load(_):
    _ON_AT_START[0] = True
    _watch_modes()   # (a load drops every subscription)
    bpy.app.timers.register(_on_at_start, first_interval=0.2)   # a file saved in Edit Mode opens in it


class MESHWORKS_OT_topofix_toggle(Operator):
    '''𝗗𝗿𝗮𝗴: join a point to another.\n𝗖𝘁𝗿𝗹+𝗱𝗿𝗮𝗴: slide a point and merge it.\n𝗖𝘁𝗿𝗹+𝗦𝗰𝗿𝗼𝗹𝗹: turn an edge'''
    bl_idname = 'meshworks.topofix_toggle'
    bl_label = 'TopoFix'
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        on = not topofix_on(context)
        if on:
            # its picks are verts, and its 1 / 2 aren't the select modes any more: vert select mode with it (Ryuu,
            # 2026-11-03: "Your number four is not doing anything" — face select mode, a face picked)
            context.tool_settings.mesh_select_mode = (True, False, False)
            # TopoGlide off each time TopoFix comes on (Ryuu: "when you enable [it], topoglide should be off")
            context.scene.meshworks_topoglide = False
        _switch(on)
        self.report({'INFO'}, 'TopoFix on: drag point to point to join · Ctrl+drag a point to slide and merge · '
                    '1 / Shift+1: merge at the last / in the middle' if on else 'TopoFix off')
        return {'FINISHED'}


class MESHWORKS_OT_topoglide_toggle(Operator):
    '''𝗖𝘁𝗿𝗹+𝗱𝗿𝗮𝗴: glide on the surface's curve'''
    bl_idname = 'meshworks.topoglide_toggle'
    bl_label = 'TopoGlide'
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        on = not topoglide_on(context)
        context.scene.meshworks_topoglide = on
        self.report({'INFO'}, 'TopoGlide on: Ctrl+drag glides on the surface' if on else
                    'TopoGlide off: Ctrl + drag slides along the edge (GG)')
        return {'FINISHED'}


class MESHWORKS_OT_vertmerge(Operator):
    '''𝟭: merge the picked points at the last one.\n𝗦𝗵𝗶𝗳𝘁+𝟭: merge them in the middle'''
    bl_idname = 'meshworks.vertmerge'
    bl_label = 'VertMerge'
    bl_options = {'REGISTER', 'UNDO'}

    at: bpy.props.EnumProperty(name='At', items=(('LAST', 'Last', 'At the last point picked'),
                                                 ('CENTER', 'Middle', 'In the middle of the picked points')),
                               default='LAST')

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        picked = [v for v in bm.verts if v.select and not v.hide]
        if len(picked) < 2:
            self.report({'INFO'}, 'VertMerge: pick two points or more')
            return {'CANCELLED'}
        act = bm.select_history.active
        act = act if isinstance(act, bmesh.types.BMVert) and act.select and not act.hide else None
        if self.at == 'LAST':
            if act is None:
                self.report({'WARNING'}, 'VertMerge: no last point, click the one to merge at last')
                return {'CANCELLED'}
            keep = act
        else:
            keep = act or picked[0]
            mid = sum((v.co for v in picked), Vector()) / len(picked)
            # TopoGlide on: the middle of verts on a curve lies inside it, so it's lifted onto the curve (Ryuu: "with
            # glide function enabled, if you select them on a sphere or a curved surface, they should be merging.
            # Respecting the surface"); on a flat face it stays
            on = _surface_as_was(obj, bm, {}).near(mid) if topoglide_on(context) else None
            if on is not None:
                mid = on
            keep.co = mid
        bmesh.ops.weld_verts(bm, targetmap={v: keep for v in picked if v is not keep})
        bm.select_history.clear()
        if keep.is_valid:
            keep.select_set(True)
            bm.select_history.add(keep)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        self.report({'INFO'}, F'VertMerge: {len(picked)} points merged')
        return {'FINISHED'}


def _edge_runs(edges):
    '''edges as their connected runs (each a set).'''
    runs, left = [], set(edges)
    while left:
        todo, run = [left.pop()], set()
        while todo:
            e = todo.pop()
            run.add(e)
            for v in e.verts:
                for f in v.link_edges:
                    if f in left:
                        left.discard(f)
                        todo.append(f)
        runs.append(run)
    return runs


def _run_verts(run):
    return {v for e in run for v in e.verts}


class MESHWORKS_OT_topofix_bridge(Operator):
    '''𝟮: bridge the two picked edge loops'''
    bl_idname = 'meshworks.topofix_bridge'
    bl_label = 'TopoFix Bridge'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def execute(self, context):
        # (Ryuu, 2026-11-03: "when two rows of edges are selected, and you press 2 ... it's gonna run a bridge tool.
        # Between two loops ... when these loops have equal number of verts, otherwise it will not work")
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        runs = _edge_runs(e for e in bm.edges if e.select and not e.hide)
        if len(runs) == 1 and all(len(e.link_faces) == 1 for e in runs[0]):
            # one open ring or row picked: the other one found — the nearest other open run with as many verts (his
            # "you mean it could anticipate the other loop ... ya bro anticipation is nice"; the other one is often out
            # of sight, the far side of the part)
            mine = _run_verts(runs[0])
            mid = sum((v.co for v in mine), Vector()) / len(mine)
            others = [r for r in _edge_runs(e for e in bm.edges if len(e.link_faces) == 1 and not e.hide)
                      if len(_run_verts(r)) == len(mine) and not (_run_verts(r) & mine)]
            if others:
                other = min(others, key=lambda r: (sum((v.co for v in _run_verts(r)), Vector()) / len(mine) - mid).length)
                for e in other:
                    e.select = True
                bm.select_flush_mode()
                bmesh.update_edit_mesh(obj.data)
                runs.append(other)
        counts = [len(_run_verts(run)) for run in runs]
        if len(runs) == 1:
            self.report({'INFO'}, 'TopoFix bridge: no other open ring with as many points, pick the two, then 2')
            return {'CANCELLED'}
        if len(runs) != 2:
            self.report({'INFO'}, 'TopoFix bridge: pick two rows or loops of edges, then 2')
            return {'CANCELLED'}
        if counts[0] != counts[1]:
            self.report({'INFO'}, F'TopoFix bridge: the two need as many points each ({counts[0]} and {counts[1]})')
            return {'CANCELLED'}
        try:
            return bpy.ops.mesh.bridge_edge_loops()
        except RuntimeError as e:
            self.report({'INFO'}, F'TopoFix bridge: {str(e).strip().splitlines()[-1]}')
            return {'CANCELLED'}


_FILL_STRAIGHT = math.radians(150.0)   # 4: a rim vert bending less than this is a corner; more, the rim runs on straight


def _open_edges(v):
    return [e for e in v.link_edges if len(e.link_faces) == 1 and not e.hide]


def _runs(face, x, y):
    '''Does face's border run from x to y?'''
    return any(lp.vert is x and lp.link_loop_next.vert is y for lp in face.loops)


def _ahead(x):
    '''The rim vert a hole's rim goes on to from x (the face on that edge runs back the other way), or None.'''
    for e in _open_edges(x):
        y = e.other_vert(x)
        if not _runs(e.link_faces[0], x, y):
            return y
    return None


def _rim(v):
    '''The hole's rim through v, in order from v.'''
    out, x = [v], _ahead(v)
    while x is not None and x is not v and len(out) < 1000000:
        out.append(x)
        x = _ahead(x)
    return out


def _corner(v):
    '''Rim vert v's neighbours on the rim (behind, ahead) and the angle the hole leaves there — all the way round less
       its faces' corners at v (a corner of the hole: under 180; the rim running on: 180; turning back in: more) — or
       None (not on one rim).'''
    oe = _open_edges(v)
    ahead = _ahead(v)
    if len(oe) != 2 or ahead is None:
        return None
    behind = next(e.other_vert(v) for e in oe if e.other_vert(v) is not ahead)
    return behind, ahead, 2.0 * math.pi - sum(lp.calc_angle() for lp in v.link_loops if not lp.face.hide)


class _Fit:
    '''The surface round a hole, a quadric through the verts about it — a sphere's, a cylinder's, a saddle's bend to
       second order; flat stays flat — so a fill's new vert goes onto the curve, not onto a flat face across the hole.
       Verts facing more than _SMOOTH_DEG off the middle's way (past a hard edge) are left out.'''

    def __init__(self, seed):
        seen, ring = set(seed), set(seed)
        for _ in range(2):
            ring = {e.other_vert(v) for v in ring for e in v.link_edges if not e.hide} - seen
            seen |= ring
        n = Vector()
        for v in seed:
            n += v.normal
        self.n = n.normalized() if n.length > 1e-12 else Vector((0.0, 0.0, 1.0))
        self.o = sum((v.co for v in seed), Vector()) / len(seed)
        self.t1 = self.n.orthogonal().normalized()
        self.t2 = self.n.cross(self.t1)
        smooth = math.cos(math.radians(_SMOOTH_DEG))
        P = np.array([((v.co - self.o).dot(self.t1), (v.co - self.o).dot(self.t2), (v.co - self.o).dot(self.n))
                      for v in seen if v.normal.dot(self.n) >= smooth], dtype=np.float64).reshape(-1, 3)
        u, w, h = P[:, 0], P[:, 1], P[:, 2]
        self.k = None
        if len(P) >= 8:
            self.k = np.linalg.lstsq(np.c_[u * u, u * w, w * w, u, w, np.ones(len(P))], h, rcond=None)[0]
        elif len(P) >= 3:
            self.k = np.r_[0.0, 0.0, 0.0, np.linalg.lstsq(np.c_[u, w, np.ones(len(P))], h, rcond=None)[0]]

    def lift(self, p):
        '''p onto the fitted surface, along its way.'''
        if self.k is None:
            return p
        d = p - self.o
        u, w = d.dot(self.t1), d.dot(self.t2)
        a, b, c, du, dw, f = self.k
        return self.o + self.t1 * u + self.t2 * w + self.n * (a * u * u + b * u * w + c * w * w + du * u + dw * w + f)


class MESHWORKS_OT_topofix_fill(Operator):
    '''𝟰: fill a hole one face at a time.\n𝗛𝗼𝗹𝗱 𝟰: keep going round'''
    bl_idname = 'meshworks.topofix_fill'
    bl_label = 'TopoFix Fill'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def invoke(self, context, event):
        # the corner under the mouse too, when what's picked gives nothing to fill from (his "4 is not doing anything":
        # face select mode, nothing picked to start from)
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        hover = None
        if context.region is not None and context.region.type == 'WINDOW':
            hover = _vert_at(context, obj, bm, (event.mouse_region_x, event.mouse_region_y))
        return self._run(context, bm, hover)

    def execute(self, context):
        return self._run(context, bmesh.from_edit_mesh(context.edit_object.data), None)

    def _run(self, context, bm, hover):
        # (Ryuu, 2026-11-03: "If you select the corner of a face, and you press 4, it's going to start filling the
        # faces ... if you press F, it does fuck all ... fill them in a way that's going to be following the curvature";
        # "if you hold 4, it's just going to keep firing faces from adjacent verts")
        obj = context.edit_object
        bm.normal_update()
        edges = [e for e in bm.edges if e.select and not e.hide]
        verts = [v for v in bm.verts if v.select and not v.hide]
        self._why = 'TopoFix fill: pick a corner of a hole or an edge of its rim (or hover a corner), then 4 — hold 4 to go on'
        made = False
        if len(edges) == 1 and len(edges[0].link_faces) == 1:
            made = self._from_edge(bm, edges[0])
        elif len(verts) == 1:
            made = self._from_corner(bm, verts[0])
        if made is False and hover is not None and _open_edges(hover):
            made = self._from_corner(bm, hover)
        if made is False:
            self.report({'INFO'}, self._why)
            return {'CANCELLED'}
        nxt = made
        if nxt is None:
            self.report({'INFO'}, 'TopoFix fill: done, no corner left on this rim')
        # what's next to fill picked (hold 4: it goes on round the hole)
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False
        for v in bm.verts:
            v.select = False
        bm.select_history.clear()
        if isinstance(nxt, bmesh.types.BMEdge):
            nxt.select = True
        elif nxt is not None:
            nxt.select = True
            bm.select_history.add(nxt)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        return {'FINISHED'}

    def _snap(self, bm, p, rim, size, skip):
        '''A rim vert of the same hole by p (the face closes onto it), or None.'''
        best = min((v for v in rim if v not in skip), key=lambda v: (v.co - p).length, default=None)
        return best if best is not None and (best.co - p).length < 0.4 * size else None

    def _face(self, bm, verts, against):
        '''The face of verts, its border run against the face already on edge `against` (x, y); None if it can't be.'''
        for x, y in zip(verts, verts[1:] + verts[:1]):
            e = bm.edges.get((x, y))
            if e is not None and len(e.link_faces) >= 2:
                self._why = 'TopoFix fill: a face is there already'
                return None
        try:
            f = bm.faces.new(verts)
        except ValueError:
            self._why = 'TopoFix fill: a face is there already'
            return None
        x, y = against
        old = next((g for g in bm.edges.get((x, y)).link_faces if g is not f), None)
        if old is not None and _runs(old, x, y) == _runs(f, x, y):
            f.normal_flip()
        f.normal_update()
        return f

    def _from_corner(self, bm, v):
        '''The face at hole corner v: its two rim neighbours, and the fourth corner across from v (a rim vert there,
           else a new one, on the curve). Returns what comes next — the first corner ahead on the rim (None: none
           left) — or False, nothing made.'''
        c = _corner(v)
        if c is None:
            self._why = 'TopoFix fill: pick a vert on a hole\'s rim (or hover one)'
            return False
        behind, ahead, ang = c
        if ang > _FILL_STRAIGHT:
            self._why = 'TopoFix fill: the rim runs on straight here — pick a corner, or an edge'
            return False
        p = behind.co + ahead.co - v.co
        size = ((behind.co - v.co).length + (ahead.co - v.co).length) / 2.0
        rim = _rim(v)
        d = self._snap(bm, p, rim, size, {v, behind, ahead})
        new = d is None
        if new:
            d = bm.verts.new(_Fit([v, behind, ahead]).lift(p))
        if self._face(bm, [behind, v, ahead, d], (v, behind)) is None:
            if new:
                bm.verts.remove(d)
            return False
        # on round the rim: the first corner from `ahead` on (or from d, when the face closed `ahead` off the rim)
        x = next((q for q in (ahead, d, behind) if _corner(q) is not None), None)
        for _ in range(len(rim) + 2):
            if x is None:
                break
            cx = _corner(x)
            if cx is not None and cx[2] <= _FILL_STRAIGHT:
                return x
            x = _ahead(x)
        return None

    def _from_edge(self, bm, e):
        '''The face across rim edge e: each end goes on as far again as the face beside e runs across to it (a rim vert
           there, else a new one, on the curve). Returns its far edge, next (None: it closed onto the far side), or
           False, nothing made.'''
        F = e.link_faces[0]
        e1, e2 = e.verts
        if not _runs(F, e1, e2):
            e1, e2 = e2, e1             # F runs e1 -> e2
        lp = next(lp for lp in F.loops if lp.vert is e1)
        p1, p2 = lp.link_loop_prev.vert, lp.link_loop_next.link_loop_next.vert
        size = e.calc_length()
        rim = _rim(e1)
        fit = None
        ends, new = [], []
        for end, cross in ((e1, p1), (e2, p2)):
            p = end.co * 2.0 - cross.co
            n = self._snap(bm, p, rim, size, {e1, e2, *ends})
            if n is None:
                fit = fit or _Fit([e1, e2])
                n = bm.verts.new(fit.lift(p))
                new.append(n)
            ends.append(n)
        n1, n2 = ends
        if self._face(bm, [e2, e1, n1, n2], (e1, e2)) is None:
            for n in new:
                bm.verts.remove(n)
            return False
        far = bm.edges.get((n1, n2))
        return far if far is not None and len(far.link_faces) == 1 else None


def _draw():
    '''The vert under the cursor; while dragging, the line from the first vert, the verts it will join, the slide.'''
    import gpu
    from gpu_extras.batch import batch_for_shader
    from . import _boolsnap_add_disc
    from .ot import _bool_cursor_color, _draw_wide
    context = bpy.context
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None or context.mode != 'EDIT_MESH' or not topofix_on(context):
        return
    col = (*_bool_cursor_color(), 0.95)

    def px(p):
        return None if p is None else view3d_utils.location_3d_to_region_2d(region, rv3d, p)

    def dots(pts, r=5.5):
        pts = [p for p in pts if p is not None]
        if not pts:
            return
        sh = gpu.shader.from_builtin('UNIFORM_COLOR')
        for rr, r_in, c in ((r + 2.75, r + 1.25, (1.0, 1.0, 1.0, 0.9)), (r, 0.0, col)):
            pos, tris = [], []
            for s in pts:
                _boolsnap_add_disc(pos, tris, s.x, s.y, rr, r_in)
            sh.bind()
            sh.uniform_float('color', c)
            batch_for_shader(sh, 'TRIS', {'pos': pos}, indices=tris).draw(sh)

    gpu.state.blend_set('ALPHA')
    d = _STATE['drag']
    if d is None:
        dots([px(_STATE['hover'])])
    elif d:
        a = px(d.get('a'))
        if d.get('mode') == 'JOIN':
            end = px(d.get('b')) or d.get('cursor')
            lines = []
            if a is not None:
                for s in [px(p) for p in d.get('stars', [])] + [end]:
                    if s is not None:
                        lines += [(a.x, a.y, 0.0), (s.x, s.y, 0.0)]
            if lines:
                _draw_wide('LINES', lines, 2.0, col)
            dots([a, px(d.get('b'))] + [px(p) for p in d.get('stars', [])])
        elif d.get('mode') == 'EDGE':
            # the edge as it goes, the two rails it goes along, the far side lit when it lands
            a2 = px(d.get('a2'))
            lines = []
            for p, q in d.get('rails', []) + [(d.get('a'), d.get('a2'))]:
                sp, sq = px(p), px(q)
                if sp is not None and sq is not None:
                    lines += [(sp.x, sp.y, 0.0), (sq.x, sq.y, 0.0)]
            if lines:
                _draw_wide('LINES', lines, 2.0, col)
            dots([a, a2] + [px(p) for p in d.get('land', [])])
        elif d.get('mode') == 'GROUP':
            # a turn or a scale: the line from their middle to the cursor, as Blender's own R / S draw it
            pv, cur = px(d.get('pivot')), d.get('cursor')
            if pv is not None and cur is not None:
                _draw_wide('LINES', [(pv.x, pv.y, 0.0), (cur.x, cur.y, 0.0)], 1.5, col)
            dots([pv])
        else:
            # a vert's slide: GG's edge, the one it goes along (TopoGlide off)
            lines = []
            for p, q in d.get('rails', []):
                sp, sq = px(p), px(q)
                if sp is not None and sq is not None:
                    lines += [(sp.x, sp.y, 0.0), (sq.x, sq.y, 0.0)]
            if lines:
                _draw_wide('LINES', lines, 2.0, col)
            dots([a, px(d.get('b'))])
    gpu.state.blend_set('NONE')


_CLASSES = (MESHWORKS_OT_topofix_hover, MESHWORKS_OT_topofix_drag, MESHWORKS_OT_topofix_turn,
            MESHWORKS_OT_topofix_toggle, MESHWORKS_OT_topoglide_toggle, MESHWORKS_OT_vertmerge,
            MESHWORKS_OT_topofix_bridge, MESHWORKS_OT_topofix_fill)


def register():
    bpy.types.Scene.meshworks_topoglide = bpy.props.BoolProperty(
        name='TopoGlide', default=False,
        description="𝗖𝘁𝗿𝗹+𝗱𝗿𝗮𝗴: glide on the surface's curve")
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    try:
        bpy.utils.register_tool(VIEW3D_T_topofix, separator=True, group=False)
    except Exception as e:
        print(F'MeshWorks: TopoFix tool register failed: {e}')
    _DRAW_HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL'))
    # off at the first Edit Mode (above)
    _ON_AT_START[0] = True
    _watch_modes()
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    bpy.app.timers.register(_on_at_start, first_interval=0.5)


def unregister():
    bpy.msgbus.clear_by_owner(_MSG_OWNER)
    while _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    while _DRAW_HANDLES:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLES.pop(), 'WINDOW')
        except Exception:
            pass
    try:
        bpy.utils.unregister_tool(VIEW3D_T_topofix)
    except Exception:
        pass
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    try:
        del bpy.types.Scene.meshworks_topoglide
    except Exception:
        pass
    _STATE['hover'] = _STATE['drag'] = None
