import bpy
import bmesh
import math
import time
from bpy import props
from bpy.app.handlers import persistent
from mathutils import Vector


_mod_counts = {}
_sorting = False


# ─── BoolSnap Ctrl-hover dots ────────────────────────────────────────────────
# Ctrl over a selected mesh (BoolWorks tool) shows the hovered face's snap dots.
# A PASS_THROUGH modal that lives only while Ctrl is held (the tool's Ctrl-press
# keymap item starts it) fills this state in world space; one POST_PIXEL
# handler projects it to the screen. The box cutter reuses it while a cut is drawn.

_BOOLSNAP_OVERLAY = {
    'gen': 0,                # newest overlay modal; older ones exit on mismatch
    'cutter_active': False,  # box cutter owns face_dots / anchor while it runs
    'ctrl_held': False,
    'frozen': False,         # LMB went down on a dot: keep it for the cut start
    'density': 1,
    'density_shown_at': -1e9,
    'face_dots': [],         # [(world point, is_main)]
    'anchor': None,          # highlighted dot {'obj', 'face', 'pos', 'kind', 'ref'}
}
_BOOLSNAP_DRAW_HANDLES = []
_BOOLSNAP_DENSITY_MAX = 6   # Ryuu, 2026-10-31: two more levels (12 steps a side at 6)
_BOOL_DEPTH_MIN = 0.001            # metres — the shallowest Bool Depth (see the scene prop)
_BOOLSNAP_DENSITY_HUD_HOLD = 1.4   # seconds visible before fading
_BOOLSNAP_DENSITY_HUD_FADE = 0.6   # fade duration
_BOOLSNAP_DOT_COLOR = (0.2, 0.95, 1.0)
_BOOLSNAP_RING = [(math.cos(2.0 * math.pi * i / 20), math.sin(2.0 * math.pi * i / 20))
                  for i in range(20)]


def _boolsnap_viewport_at_mouse(context, event):
    '''Return (area, region, rv3d) of the 3D viewport the cursor is on, or
       (None, None, None). A window-level PASS_THROUGH modal gets events whose
       context.region is empty — look it up from the mouse pos. A panel laid
       over the viewport (toolbar, sidebar, last-operator panel) isn't the
       viewport, and in Quad View each quadrant has its own view.'''
    mx, my = event.mouse_x, event.mouse_y
    for a in context.screen.areas:
        if a.type != 'VIEW_3D' or not (a.x <= mx < a.x + a.width and a.y <= my < a.y + a.height):
            continue
        hit = None
        for r in a.regions:
            if not (r.x <= mx < r.x + r.width and r.y <= my < r.y + r.height):
                continue
            if r.type == 'WINDOW':
                hit = hit or r
            elif r.width > 1 and r.height > 1:
                return None, None, None
        if hit is not None:
            return a, hit, hit.data
    return None, None, None


def _boolsnap_tool_active(context):
    '''True where a Ctrl+drag starts a box / circle cut (the BoolWorks tool, Object or Edit Mode).'''
    if getattr(context.scene, 'meshworks_boolworks_shape', 'BOX') not in {'BOX', 'CIRCLE'}:
        return False
    return _boolworks_tool_active(context)


def _boolsnap_face_dot_list(poly, verts, matrix, density):
    '''World snap dots of a face: [(point, is_main, kind, ref)].'''
    # Density N splits each side into 2N steps, so corners / edge midpoints /
    # centre (the main dots) stay on the grid at every density.
    n = 2 * max(1, int(density))
    half = n // 2
    pv = list(poly.vertices)
    co = [matrix @ verts[i].co for i in pv]
    out = []
    if len(co) == 4:
        v0, v1, v2, v3 = co
        corners = {(0, 0): pv[0], (n, 0): pv[1], (n, n): pv[2], (0, n): pv[3]}
        for i in range(n + 1):
            a = v0.lerp(v1, i / n)
            b = v3.lerp(v2, i / n)
            for j in range(n + 1):
                p = a.lerp(b, j / n)
                main = i in (0, half, n) and j in (0, half, n)
                if (i, j) in corners:
                    out.append((p, True, 'corner', corners[i, j]))
                elif j == 0:
                    out.append((p, main, 'edge', (pv[0], pv[1])))
                elif j == n:
                    out.append((p, main, 'edge', (pv[3], pv[2])))
                elif i == 0:
                    out.append((p, main, 'edge', (pv[0], pv[3])))
                elif i == n:
                    out.append((p, main, 'edge', (pv[1], pv[2])))
                else:
                    out.append((p, main, 'face', None))
        return out
    k = len(co)
    for e in range(k):
        f = (e + 1) % k
        out.append((co[e], True, 'corner', pv[e]))
        for s in range(1, n):
            out.append((co[e].lerp(co[f], s / n), s == half, 'edge', (pv[e], pv[f])))
    out.append((matrix @ poly.center, True, 'face', None))
    return out


# Keyed by session_uid, not name: a linked "Cube" and the file's own share one
_BOOLSNAP_BM = {}             # obj session_uid -> (bmesh, BVH, plane tol): the mesh as cut, no bevels
_BOOLSNAP_BM_EDIT = set()     # …the ones read in Edit Mode
_BOOLSNAP_BUILDING = [False]  # our own re-evaluations mustn't drop the cache
_BOOLSNAP_KEEP = [False]      # an Edit Mode cut's own write-out of the edits (ot _edit_begin): the meshes as they were
_TOPO_HOVER_PLANES = {}       # (obj session_uid, plane) -> Topo Snap's verts / edges on it, for the hover before a cut
_FIRST_COPY = {}              # obj session_uid -> its array copies' reads (_array_where), kept till the part changes
_ARRAY_BM = {}                # obj session_uid -> what the copy checks read off its Bool Snap mesh (_array_bm_side)
# [(bmesh, {(face, tol, keep): _boolsnap_region's read})]: the Bool Snap meshes and a press's own copy of one (the copy
# shares its mesh's reads), newest last; a mesh's reads go when it is let go
_BOOLSNAP_REGIONS = []


def _boolsnap_region_keep(bm, like=None):
    '''bm's flat regions (_boolsnap_region) read once each from now on: a Bool Snap mesh (_boolsnap_bmesh) or a press's
       own copy of one (like: the mesh it was copied from, its faces in the same order — one set of reads for both).
       Neither is ever changed once read.'''
    memo = next((m[1] for m in _BOOLSNAP_REGIONS if m[0] is like), None) if like is not None else None
    _BOOLSNAP_REGIONS.append((bm, memo if memo is not None else {}))
    del _BOOLSNAP_REGIONS[:-8]


def _boolsnap_regions_prune():
    '''The reads of meshes let go (freed) dropped.'''
    _BOOLSNAP_REGIONS[:] = [m for m in _BOOLSNAP_REGIONS if m[0].is_valid]


def _boolsnap_bm_drop():
    for c in _BOOLSNAP_BM.values():
        c[0].free()
    _BOOLSNAP_BM.clear()
    _boolsnap_regions_prune()   # (a press's own copy keeps its reads: it stays as it was)
    _BOOLSNAP_BM_EDIT.clear()
    _TOPO_HOVER_PLANES.clear()   # read off those meshes
    _EDGE_GUIDES['cache'].clear()   # …and so is Edge Snap's hover geometry
    _ARRAY_BM.clear()               # …and the array copy verdicts


def _boolsnap_bm_forget(uid):
    '''One mesh's Bool Snap read dropped, and what was read off it.'''
    c = _BOOLSNAP_BM.pop(uid, None)
    if c is not None:
        c[0].free()
        _boolsnap_regions_prune()
    _BOOLSNAP_BM_EDIT.discard(uid)
    _ARRAY_BM.pop(uid, None)
    for k in [k for k in _TOPO_HOVER_PLANES if k[0] == uid]:
        del _TOPO_HOVER_PLANES[k]
    _EDGE_GUIDES['cache'].pop(uid, None)


def _boolsnap_bmesh(context, obj):
    '''Cached (bmesh, BVH, plane tol) of obj with its live booleans but no Bevel modifiers.'''
    # Bevels round the real edges off into extra dots, and a cut drawn from one
    # starts offset; booleans stay in, they're the cuts. Dropped on depsgraph
    # updates that change a mesh or move an object.
    uid = obj.session_uid
    edit = obj.mode == 'EDIT'
    c = _BOOLSNAP_BM.get(uid)
    if c is not None:
        if (uid in _BOOLSNAP_BM_EDIT) == edit:
            return c
        # read in the other mode: Tab reports no change, yet a modifier off in Edit Mode (a Blender boolean) shows
        # there no more — read again
        _boolsnap_bm_forget(uid)
    import numpy as np
    from mathutils.bvhtree import BVHTree
    bevels = [m for m in obj.modifiers if m.type == 'BEVEL' and m.show_viewport]
    if bevels or edit:
        # what's waiting to update runs first, its handlers too (the build's own updates are passed over)
        context.evaluated_depsgraph_get()
    _BOOLSNAP_BUILDING[0] = True
    try:
        for m in bevels:
            m.show_viewport = False
        if edit:
            # Edit Mode (2026-11-08): its edits into the mesh's own data first, as a cut's start does, so what reads
            # obj.data (Topo Snap's own flat edges, Bool Align's edges) sees them too
            obj.update_from_editmode()
        oe = obj.evaluated_get(context.evaluated_depsgraph_get())
        # (in Edit Mode a mesh no modifier changes there reads empty from .data; to_mesh() gives it)
        me = oe.to_mesh() if edit else oe.data
        try:
            bm = bmesh.new()
            bm.from_mesh(me)
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get('co', co)
        finally:
            if edit:
                oe.to_mesh_clear()
    finally:
        for m in bevels:
            m.show_viewport = True
        if bevels:
            context.evaluated_depsgraph_get()
        _BOOLSNAP_BUILDING[0] = False
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.index_update()
        seq.ensure_lookup_table()
    bm.normal_update()
    co = co.reshape(-1, 3)
    diag = float(np.linalg.norm(co.max(0) - co.min(0))) if len(co) else 1.0
    c = (bm, BVHTree.FromBMesh(bm), max(1e-6, diag * 1e-5))
    _BOOLSNAP_BM[uid] = c
    _boolsnap_region_keep(bm)
    if edit:
        _BOOLSNAP_BM_EDIT.add(uid)
    else:
        _BOOLSNAP_BM_EDIT.discard(uid)
    return c


# Array copies are pictures of the first copy (Ryuu, 2026-12-04: "only the first cube should be cuttable", "the rest is
# just images"). A cut's boolean sorts above the Array, so it cuts the first copy and shows on every copy; drawn on the
# third copy it cut nothing there (a Difference: the cutter just hid), or a Union grew the first copy and a relative
# offset spaced the copies by the bigger size, so they flew off ("the array gets fucked"). A cut's start, a Bool Snap
# dot and a Q > Bool cutter are told apart by where they lie on the part (_array_where): on its first copy, on a later
# one, or on both at once (the seam of two touching copies). A straight Array followed only by steps that keep each
# copy where it put it (an MW Bevel, a Weld, Smooth by Angle) is read off the part's own box, nothing evaluated
# (_array_sieve): the press on the first copy, the hover and Q > Bool over it cost what they did. Only a point on two
# copies' boxes, or another Array (round, along a curve, two of them), reads the first copy: the stack once with the
# Arrays (and Bevels, as the press and the dots read the part) off, kept till the part itself changes (_part_key: its
# mesh as it shows), not dropped by a change anywhere else in the scene.
_FIRST_COPY_KEEP = 8   # parts whose reads are kept (the oldest goes first)
# steps after an Array that keep its copies where it put them: none moves a point off its copy
_ARRAY_TAIL_SAFE = {'BEVEL', 'TRIANGULATE', 'EDGE_SPLIT', 'WEIGHTED_NORMAL', 'DATA_TRANSFER', 'WELD', 'DECIMATE',
                    'NODES'}
_ARRAY_TAIL_NODES = {'MW Smooth by Angle', 'MW Surface Normal Apply', 'MW Surface Normal Store', 'MW Round Mark',
                     'MW Half Guard', 'MW Clean', 'MW Clean Join', 'MW Clean Corners'}
_ARRAY_PREVIEW = 'MW Bool (preview)'   # a cut in progress (BoolWorks' live boolean): never read as the part's own
_UNSET = object()


def _live_arrays(obj):
    '''obj's Array modifiers that show copies: on in the viewport (in Edit Mode, there too), more than one copy; and
       its Geometry Nodes steps that copy the part (_node_arrays).'''
    if obj is None or obj.type != 'MESH':
        return []
    edit = obj.mode == 'EDIT'
    return [m for m in obj.modifiers if m.type == 'ARRAY' and m.show_viewport and (m.show_in_editmode or not edit)
            and not (m.fit_type == 'FIXED_COUNT' and m.count < 2)] + _node_arrays(obj, edit)


# A Geometry Nodes array's copies are pictures too (12-06): Blender's node Array (Add Modifier > Generate > Array) or a
# tree of the user's own that copies the part sorts under the cuts as the Array modifier does (S168), yet only the Array
# modifier was asked, so Q > Bool over its 2nd copy added MW Bool and cut nothing, and a drawn cut started there. Such a
# step is told apart by its tree, never by its name: S168 sorts it under the cuts as one that makes copies
# (ot._copy_nodes), and what it copies is the part itself, the geometry coming into it (_tree_part_copies). Pieces it
# scatters over the part aren't copies of it (Scatter on Surface's, Instance on Elements' bolts, rivets of the user's
# own: round 1 counted them, and a cut started on one was refused, its Bool Snap dots gone), nor is a step that only
# shapes the part (S168). Its copies are read off the part as it shows, as a round Array's are (no box sieve): where its
# first copy isn't on the part's own place, nothing is refused.
# node kinds whose geometry out still holds the part that went in, as it was (moved, flipped, picked, marked, welded)
_PART_SAME = {'NodeReroute', 'GeometryNodeTransform', 'GeometryNodeSetPosition', 'GeometryNodeFlipFaces',
              'GeometryNodeRealizeInstances', 'GeometryNodeRepeatInput', 'GeometryNodeRepeatOutput',
              'GeometryNodeSwitch', 'GeometryNodeIndexSwitch', 'GeometryNodeMenuSwitch', 'GeometryNodeJoinGeometry',
              'GeometryNodeGeometryToInstance', 'GeometryNodeTranslateInstances', 'GeometryNodeRotateInstances',
              'GeometryNodeScaleInstances', 'GeometryNodeSetInstanceTransform', 'GeometryNodeStoreNamedAttribute',
              'GeometryNodeCaptureAttribute', 'GeometryNodeRemoveAttribute', 'GeometryNodeSetID',
              'GeometryNodeSetMaterial', 'GeometryNodeSetMaterialIndex', 'GeometryNodeSetShadeSmooth',
              'GeometryNodeMergeByDistance', 'GeometryNodeBake', 'GeometryNodeDuplicateElements'}


def _part_from(ng, node, sock, part, memo):
    '''The geometry out of output socket sock of node (tree ng) holds the part: it comes from ng's Group Input sockets
       in part (identifiers) through nodes that keep it as it was (_PART_SAME), into and out of the groups on the way.
       An Instance on Points passes on its Instance only (its Points only place the copies). memo: one read's.'''
    k = ('part', sock.as_pointer(), part)
    if k not in memo:
        memo[k] = False   # (a loop: none)
        sub = getattr(node, 'node_tree', None)
        if node.bl_idname == 'NodeGroupInput':
            got = sock.identifier in part
        elif node.mute:
            got = any(_part_in(ng, s, part, memo) for s in node.inputs if s.type == 'GEOMETRY')
        elif sub is not None:
            inner = frozenset(s.identifier for s in node.inputs if s.type == 'GEOMETRY' and _part_in(ng, s, part, memo))
            outs = [n for n in sub.nodes if n.bl_idname == 'NodeGroupOutput']
            got = bool(inner) and sub.bl_idname == 'GeometryNodeTree' and any(
                _part_in(sub, s, inner, memo) for n in ([n for n in outs if n.is_active_output] or outs)
                for s in n.inputs if s.identifier == sock.identifier)
        elif node.bl_idname == 'GeometryNodeInstanceOnPoints':
            got = _part_in(ng, node.inputs['Instance'], part, memo)
        else:
            got = node.bl_idname in _PART_SAME and any(_part_in(ng, s, part, memo) for s in node.inputs
                                                       if s.type == 'GEOMETRY' or node.bl_idname == 'NodeReroute')
        memo[k] = got
    return memo[k]


def _part_in(ng, sock, part, memo):
    '''The geometry into input socket sock (tree ng) holds the part (_part_from, by any of its links).'''
    from .ot import _links_in
    return any(_part_from(ng, lk.from_node, lk.from_socket, part, memo)
               for lk in _links_in(ng, memo).get(sock.as_pointer(), ()))


def _tree_part_copies(ng, part, memo):
    '''Tree ng copies the part (its Group Input sockets in part): on the way back from its output, an Instance on
       Points whose Instance holds the part, a Duplicate Elements of it, a Join Geometry taking it twice, or a group
       doing one of those to it (_part_from).'''
    from .ot import _links_in
    k = ('copies', ng.as_pointer(), part)
    if k not in memo:
        memo[k] = False   # (a group inside itself: none)
        into = _links_in(ng, memo)
        outs = [n for n in ng.nodes if n.bl_idname == 'NodeGroupOutput']
        todo, seen, got = [n for n in outs if n.is_active_output] or outs, set(), False
        while todo and not got:
            n = todo.pop()
            if n.name in seen:
                continue
            seen.add(n.name)
            sub = getattr(n, 'node_tree', None)
            if n.mute:
                pass
            elif n.bl_idname == 'GeometryNodeInstanceOnPoints':
                got = _part_in(ng, n.inputs['Instance'], part, memo)
            elif n.bl_idname == 'GeometryNodeDuplicateElements':
                got = _part_in(ng, n.inputs[0], part, memo)
            elif n.bl_idname == 'GeometryNodeJoinGeometry':
                got = sum(1 for lk in into.get(n.inputs[0].as_pointer(), ())
                          if _part_from(ng, lk.from_node, lk.from_socket, part, memo)) >= 2
            elif sub is not None and sub.bl_idname == 'GeometryNodeTree':
                inner = frozenset(s.identifier for s in n.inputs if s.type == 'GEOMETRY' and _part_in(ng, s, part, memo))
                got = bool(inner) and _tree_part_copies(sub, inner, memo)
            # (an Instance on Points' Points only place its copies, they never show: copies of the part made on the
            # way to them aren't copies it shows, as rivets on a Duplicate Elements of its points)
            ins = (n.inputs['Instance'],) if n.bl_idname == 'GeometryNodeInstanceOnPoints' and not n.mute else n.inputs
            for s in ins:
                if s.type == 'GEOMETRY' or n.bl_idname == 'NodeReroute':
                    todo.extend(lk.from_node for lk in into.get(s.as_pointer(), ()))
        memo[k] = got
    return memo[k]


def _part_copies(m, memo):
    '''Geometry Nodes step m copies the part after the cuts: S168 sorts it under them as one that makes copies
       (ot._copy_nodes), and what it copies is the geometry coming into it, its first Geometry input
       (_tree_part_copies), not pieces of its own.'''
    from .ot import _copy_nodes
    if not _copy_nodes(m, memo):
        return False
    try:
        main = next((i.identifier for i in m.node_group.interface.items_tree if getattr(i, 'in_out', None) == 'INPUT'
                     and getattr(i, 'socket_type', None) == 'NodeSocketGeometry'), None)
        return main is not None and _tree_part_copies(m.node_group, frozenset((main,)), memo)
    except Exception as e:
        print(F'MeshWorks: reading {m.name} for its array copies skipped: {e}')
        return False


def _node_arrays(obj, edit=False):
    '''obj's Geometry Nodes steps of the user's own that copy the part (_part_copies), showing (in Edit Mode, there
       too). Their trees are read once while obj's Bool Snap mesh is kept (_array_bm_side: any change drops it), else
       each time.'''
    mods = [m for m in obj.modifiers if m.type == 'NODES' and m.show_viewport and (m.show_in_editmode or not edit)
            and m.node_group is not None and not m.name.startswith('MW ')]   # (MeshWorks' own: never, ot._own_nodes)
    if not mods:
        return []
    key = tuple((m.name, m.node_group.as_pointer()) for m in mods)
    se = _array_bm_side(obj)
    got = se.get('nodes') if se is not None else None
    if got is None or got[0] != key:
        memo = {}
        got = (key, {m.name for m in mods if _part_copies(m, memo)})
        if se is not None:
            se['nodes'] = got
    return [m for m in mods if m.name in got[1]]


def _array_tail_safe(obj, a, skip=()):
    '''Every step showing after Array a keeps each copy where the Array put it: it rounds, splits, welds a hair,
       dissolves or only marks (MW Bevel, Weld, Smooth by Angle...); none bends, thickens or mirrors the copies as one.
       skip: names passed over (a cut's live preview).'''
    edit = obj.mode == 'EDIT'
    after = False
    for m in obj.modifiers:
        if m.name == a.name:
            after = True
            continue
        if not after or m.name in skip or not m.show_viewport or (edit and not m.show_in_editmode):
            continue
        if m.type not in _ARRAY_TAIL_SAFE:
            return False
        if m.type == 'WELD' and m.merge_threshold > 1e-4:
            return False
        if m.type == 'DECIMATE' and m.decimate_type != 'DISSOLVE':
            return False
        if m.type == 'NODES':
            head, dot, tail = m.name.rpartition('.')
            if (head if dot and tail.isdigit() else m.name) not in _ARRAY_TAIL_NODES:
                return False
    return True


def _hidden_eval(context, obj, hide, read):
    '''read(evaluated obj) with the modifiers in hide off, put back on after: none of it counts as a change (as
       _boolsnap_bmesh hides the bevels). Each one goes back on its own; the guard is always let go.'''
    hide = [m for m in hide if m.show_viewport]
    context.evaluated_depsgraph_get()   # what's waiting to update runs first, its handlers too (outside the guard)
    off = []
    _BOOLSNAP_BUILDING[0] = True
    try:
        try:
            for m in hide:
                m.show_viewport = False
                off.append(m)
            if obj.mode == 'EDIT':
                obj.update_from_editmode()
            return read(obj.evaluated_get(context.evaluated_depsgraph_get()))
        finally:
            for m in off:
                try:
                    m.show_viewport = True
                except Exception as e:
                    print(F'MeshWorks: {m.name} not shown again after the array read: {e}')
            if off:
                context.evaluated_depsgraph_get()
    finally:
        _BOOLSNAP_BUILDING[0] = False


def _array_box(context, obj, hide=()):
    '''obj's box as it shows (the evaluated part's own, the part's space, in Edit Mode too): (lo, hi). hide: a cut's
       live preview, read without it (_hidden_eval).'''
    def box(oe):
        return [tuple(v) for v in oe.bound_box]
    if any(m.show_viewport for m in hide):
        bb = _hidden_eval(context, obj, hide, box)
    else:
        bb = box(obj.evaluated_get(context.evaluated_depsgraph_get()))
    return [min(v[i] for v in bb) for i in range(3)], [max(v[i] for v in bb) for i in range(3)]


def _array_bm_side(obj, bm=None):
    '''What the array copy checks read off obj's Bool Snap mesh, kept with it (dropped when that mesh is: any change to
       a mesh or a move): {'key' (_part_key: the part unchanged since), 'vk' (vert index -> its box verdict), 'vp' /
       'vl' (-> its read verdict), 'vf' (face index -> kept or not), 'tag' (these verdicts' own key for the flat-region
       reads made with them: _boolsnap_region)}. None with no Bool Snap mesh (or not bm, the one the caller holds):
       nothing kept, all read as before.'''
    uid = obj.session_uid
    c = _BOOLSNAP_BM.get(uid)
    if c is None or (bm is not None and c[0] is not bm):
        return None
    e = _ARRAY_BM.get(uid)
    if e is None or e['bm'] is not c[0]:
        e = _ARRAY_BM[uid] = {'bm': c[0], 'key': None, 'vk': {}, 'vp': {}, 'vl': {}, 'vf': {}, 'tag': object()}
    return e


def _array_sieve(context, obj, arrays=None, hide=()):
    '''A straight Array's copies as boxes, read off the part's box as it shows — nothing evaluated: {'lo', 'hi' (the
       first copy's box, the part's space), 'step' (one copy to the next), 'n', 'slo', 'shi' (the part's box), 'tol'
       (world), 'tl' (tol in the part's space, per axis)}. None unless one Array shows copies, a fixed count, no caps,
       no object offset, and every step after it keeps its copies (_array_tail_safe): the part's box is then the first
       copy's box spread n times by the step, which a relative offset takes off the first copy's own size. hide: a
       cut's live preview, read without it (the press reads before there is one).'''
    arrays = _live_arrays(obj) if arrays is None else arrays
    if len(arrays) != 1:
        return None
    a = arrays[0]
    skip = {m.name for m in hide}
    if (a.type != 'ARRAY' or a.fit_type != 'FIXED_COUNT' or a.start_cap is not None or a.end_cap is not None
            or (a.use_object_offset and a.offset_object is not None) or not _array_tail_safe(obj, a, skip)):
        return None
    n = a.count
    c = tuple(a.constant_offset_displace) if a.use_constant_offset else (0.0, 0.0, 0.0)
    r = tuple(a.relative_offset_displace) if a.use_relative_offset else (0.0, 0.0, 0.0)
    slo, shi = _array_box(context, obj, hide)
    lo, hi, step = [], [], []
    for i in range(3):
        S = shi[i] - slo[i]
        eps = 1e-6 * max(1.0, abs(S), abs(c[i]))
        sol = None
        for sgn in (1.0, -1.0):   # the step's way along this axis: its sign decides how the first copy's size reads
            den = 1.0 + sgn * (n - 1) * r[i]
            if abs(den) < 1e-9:
                continue
            s1 = (S - sgn * (n - 1) * c[i]) / den
            st = c[i] + r[i] * s1
            if s1 < -eps or sgn * st < -eps:
                continue
            if sol is not None and abs(sol[0] - s1) > eps:
                return None   # two first copies would fit that box: read it
            sol = (max(s1, 0.0), st)
        if sol is None:
            return None
        lo.append(slo[i] - min(0.0, (n - 1) * sol[1]))
        hi.append(lo[i] + sol[0])
        step.append(sol[1])
    m3 = obj.matrix_world.to_3x3()
    # the slack a cut's start already gets (_start_hit: a float32 hit up to ~1e-4 off its face), in world units — a
    # part's scale isn't applied before the press
    tol = max(2e-4, 1e-4 * (m3 @ Vector([hi[i] - lo[i] for i in range(3)])).length)
    return {'lo': lo, 'hi': hi, 'step': step, 'n': n, 'slo': slo, 'shi': shi, 'tol': tol,
            'tl': [tol / max(m3.col[i].length, 1e-12) for i in range(3)]}


def _part_key(context, obj):
    '''The part as it shows, in a word: Edit Mode or not, its counts, every point of its evaluated mesh. The same for
       as long as nothing changes the part itself (its mesh, stack, cutters, Array offsets or curve), whatever else in
       the scene moves.'''
    import numpy as np
    edit = obj.mode == 'EDIT'
    oe = obj.evaluated_get(context.evaluated_depsgraph_get())
    me = oe.to_mesh() if edit else oe.data
    try:
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get('co', co)
        return (edit, len(me.vertices), len(me.polygons), hash(co.tobytes()))
    finally:
        if edit:
            oe.to_mesh_clear()


def _read_part(context, obj, hide):
    '''obj's mesh as it evaluates with the modifiers in hide off (_hidden_eval): {'co' (its verts, obj's space), 'tris',
       'bvh', 'closed' (no open edge), 'lo', 'hi'}, or None with no faces. Hiding nothing reads it as it shows.'''
    import numpy as np
    from mathutils.bvhtree import BVHTree

    def read(oe):
        me = oe.to_mesh()
        try:
            try:
                me.calc_loop_triangles()
            except Exception:
                pass
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get('co', co)
            tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
            me.loop_triangles.foreach_get('vertices', tris)
            le = np.empty(len(me.loops), dtype=np.int64)
            me.loops.foreach_get('edge_index', le)
            return co, tris, le, len(me.edges)
        finally:
            oe.to_mesh_clear()
    co, tris, le, ne = _hidden_eval(context, obj, hide, read)
    if not len(tris):
        return None
    co = co.reshape(-1, 3)
    tris = tris.reshape(-1, 3)
    closed = ne > 0 and bool((np.bincount(le, minlength=ne) >= 2).all())
    return {'co': co, 'tris': tris, 'closed': closed, 'lo': co.min(0), 'hi': co.max(0),
            'bvh': BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)}


def _first_copy_build(context, obj, hide):
    '''obj's first array copy as it shows (_read_part with its Arrays, Bevels and a cut's live preview off), or None.'''
    try:
        return _read_part(context, obj, hide)
    except Exception as e:
        print(F'MeshWorks: the first array copy of {obj.name} not read: {e}')
        return None


def _boxes_meet(lo, hi, blo, bhi, tl):
    return all(hi[i] >= blo[i] - tl[i] and lo[i] <= bhi[i] + tl[i] for i in range(3))


def _mostly_inside(bvh, pts, dmin):
    '''Most of pts (the part's space) lie inside bvh's closed mesh, clear of its faces by more than dmin.'''
    n = 0
    for p in pts:
        q = Vector(p)
        loc, nor, _i, d = bvh.find_nearest(q)
        if loc is not None and d > dmin and (q - loc).dot(nor) < 0.0:
            n += 1
    return len(pts) > 0 and 2 * n > len(pts)


def _surface_points(co, tris, cap=1000):
    '''Points over a mesh's faces (an (n, 3) array): its verts, its triangles' middles and their sides' middles, each
       thinned to about cap.'''
    import numpy as np
    pick = lambda a: a[::max(1, len(a) // cap)]
    t = pick(tris)
    a, b, c = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]
    return np.concatenate([pick(co), (a + b + c) / 3.0, (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5])


class _ArrayCut:
    '''A Q > Bool cutter's mesh in a part's space (_array_cut): its verts (co), triangles (wound outward: a mirrored
       cutter's turned back), vertex normals (nrm, outward), closed (no open edge). Its BVHs are built once each.'''

    def __init__(self, co, tris, nrm, closed):
        self.co, self.tris, self.nrm, self.closed = co, tris, nrm, closed
        self.lo, self.hi = co.min(0), co.max(0)
        self._bvh = {}

    def bvh(self, shrink=0.0):
        '''Its faces, or pulled in by shrink along its normals.'''
        t = self._bvh.get(shrink)
        if t is None:
            from mathutils.bvhtree import BVHTree
            co = self.co - self.nrm * shrink if shrink else self.co
            t = self._bvh[shrink] = BVHTree.FromPolygons(co.tolist(), self.tris.tolist(), all_triangles=True)
        return t


def _array_cut(context, target, cutter):
    '''cutter's mesh as it shows, in target's space (as the boolean takes it): an _ArrayCut, or None (no faces).'''
    import numpy as np
    ce = cutter.evaluated_get(context.evaluated_depsgraph_get())
    me = ce.to_mesh()
    try:
        try:
            me.calc_loop_triangles()
        except Exception:
            pass
        n = len(me.vertices)
        co = np.empty(n * 3)
        me.vertices.foreach_get('co', co)
        nrm = np.empty(n * 3)
        try:
            me.vertex_normals.foreach_get('vector', nrm)
        except AttributeError:
            me.vertices.foreach_get('normal', nrm)
        tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get('vertices', tris)
        le = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get('edge_index', le)
        ne = len(me.edges)
    finally:
        ce.to_mesh_clear()
    if not len(tris):
        return None
    M = target.matrix_world.inverted() @ cutter.matrix_world
    A = np.array(M.to_3x3())
    co = co.reshape(-1, 3) @ A.T + np.array(M.translation)
    nrm = nrm.reshape(-1, 3) @ np.linalg.inv(A)   # (a normal goes by the inverse transpose)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    tris = tris.reshape(-1, 3)
    if np.linalg.det(A) < 0.0:
        tris = np.ascontiguousarray(tris[:, ::-1])   # a mirrored cutter: its faces turned back to face out
    closed = ne > 0 and bool((np.bincount(le, minlength=ne) >= 2).all())
    return _ArrayCut(co, tris, nrm, closed)


def _array_cut_box(context, target, cutter):
    '''cutter's box as it shows, in target's space, round its 8 corners: (lo, hi). Never smaller than the cutter (a
       turned one's a little bigger): it only ever sends a cutter on to the full check (_array_cut), nothing read.'''
    ce = cutter.evaluated_get(context.evaluated_depsgraph_get())
    M = target.matrix_world.inverted_safe() @ cutter.matrix_world
    pts = [M @ Vector(c) for c in ce.bound_box]
    return [min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)]


class _ArrayWhere:
    '''Where things lie on a part with array copies (_array_where): local / world give 'first' (on its first copy only),
       'copy' (on a later copy only), 'both' (a seam: the first copy and a later one at once) or None (can't be told:
       nothing refused). Boxes first (sieve, _array_sieve); the first copy is read only when they can't tell.'''

    def __init__(self, context, obj, arrays, sieve, hide=(), box=None):
        self.context, self.obj, self.arrays, self.sieve = context, obj, arrays, sieve
        mw = obj.matrix_world
        self.inv = mw.inverted_safe()
        self.m3 = mw.to_3x3()
        self.smin = max(min(self.m3.col[i].length for i in range(3)), 1e-12)
        self.hide_names = tuple(hide)
        self.box = box   # the part's box taken before a live cut showed (_array_box), else read as it shows
        self.safe = (len(arrays) == 1 and arrays[0].type == 'ARRAY'   # (a node array: read, never stepped)
                     and _array_tail_safe(obj, arrays[0], set(self.hide_names)))
        self.nodes = any(a.type == 'NODES' for a in arrays)   # a node array's seams: off the part as it shows (_on_later)
        self._plain = False   # read as the part shows now (_array_where): its verdicts may be kept (share)
        self._tag = None      # …kept: their tag (_array_bm_side), the flat-region reads' key (face_keep)
        self._ent = None
        self._T = _UNSET
        self._B = _UNSET
        self._vk = {}   # Bool Snap vert index -> its box verdict (a face's corners are its neighbours' too)
        self._vp = {}   # …its read verdict on a seam box (a straight Array)
        self._vl = {}   # …its verdict (any other Array)
        self._vf = {}   # Bool Snap face index -> the first copy's or not (keep_face)

    def share(self, bm):
        '''This part's vert and face verdicts kept with its Bool Snap mesh bm (_array_bm_side): every later move over
           it reads them back, nothing asked again, till that mesh is dropped (any change). Only for a plain read
           (no live cut hidden, its boxes taken now).'''
        if self._plain:
            se = _array_bm_side(self.obj, bm)
            if se is not None:
                self._vk, self._vp, self._vl, self._vf = se['vk'], se['vp'], se['vl'], se['vf']
                self._tag = se['tag']
        return self

    # ── the reads, kept till the part changes ──

    def _entry(self):
        if self._ent is None:
            uid = self.obj.session_uid
            # the part's key kept with its Bool Snap mesh: that mesh still there, nothing has changed since (any
            # change to a mesh or a move drops it), so a mouse move doesn't hash the whole part again
            self.context.evaluated_depsgraph_get()   # (a change waiting drops that mesh first)
            se = _array_bm_side(self.obj)
            key = se['key'] if se is not None else None
            if key is None:
                key = _part_key(self.context, self.obj)
                se = _array_bm_side(self.obj)
                if se is not None:
                    se['key'] = key
            e = _FIRST_COPY.pop(uid, None)
            if e is None or e['key'] != key:
                e = {'key': key}
            _FIRST_COPY[uid] = e   # (newest last)
            while len(_FIRST_COPY) > _FIRST_COPY_KEEP:
                _FIRST_COPY.pop(next(iter(_FIRST_COPY)))
            self._ent = e
        return self._ent

    def _quiet(self):
        '''What a read keeps off besides the part's own steps: a cut's live preview.'''
        return [m for m in self.obj.modifiers if m.name.startswith(_ARRAY_PREVIEW) or m.name in self.hide_names]

    def fc(self):
        '''The first copy (_first_copy_build), or None.'''
        e = self._entry()
        if 'first' not in e:
            bevels = [m for m in self.obj.modifiers if m.type == 'BEVEL']
            e['first'] = _first_copy_build(self.context, self.obj, list(self.arrays) + bevels + self._quiet())
        return e['first']

    def shown(self):
        '''The part as it shows, every copy (bevels and a live preview off), or None.'''
        e = self._entry()
        if 'shown' not in e:
            try:
                e['shown'] = _read_part(self.context, self.obj,
                                        [m for m in self.obj.modifiers if m.type == 'BEVEL'] + self._quiet())
            except Exception as ex:
                print(F'MeshWorks: {self.obj.name} as it shows not read for its array copies: {ex}')
                e['shown'] = None
        return e['shown']

    def tol(self):
        if self.sieve is not None:
            return self.sieve['tol']
        fc = self.fc()
        if fc is None:
            return None
        return max(2e-4, 1e-4 * (self.m3 @ Vector((fc['hi'] - fc['lo']).tolist())).length)

    def exact(self):
        '''The first copy as read lies on the part as it shows: the steps after the Array keep it. False (nothing
           refused, a console line) when one shapes the copies as one (a Subdivision, a Curve with Stretch...).'''
        if self.safe:
            return True
        e = self._entry()
        if 'exact' not in e:
            fc, sh, tol = self.fc(), self.shown(), self.tol()
            ok = fc is not None and sh is not None and tol is not None
            if ok:
                for p in fc['co'][::max(1, len(fc['co']) // 2000)].tolist():
                    q = Vector(p)
                    loc = sh['bvh'].find_nearest(q, tol / self.smin)[0]
                    if loc is None or (self.m3 @ (q - loc)).length > 0.5 * tol:
                        ok = False
                        break
            if not ok:
                print(F'MeshWorks: {self.obj.name}\'s array copies can\'t be told from its first one here: none refused')
            e['exact'] = ok
        return e['exact']

    def transforms(self):
        '''Each later copy's place against the first copy's (4x4, the part's space), or None: one Array, a fixed count,
           steps after it that keep the copies.'''
        if self._T is _UNSET:
            self._T = None
            a = self.arrays[0]
            if self.safe and a.fit_type == 'FIXED_COUNT':
                from mathutils import Matrix
                if self.sieve is not None:
                    st = Vector(self.sieve['step'])
                    self._T = [Matrix.Translation(st * k) for k in range(1, a.count)]
                else:
                    fc = self.fc()
                    if fc is not None:
                        size = fc['hi'] - fc['lo']
                        off = Vector(a.constant_offset_displace) if a.use_constant_offset else Vector((0, 0, 0))
                        if a.use_relative_offset:
                            off += Vector([a.relative_offset_displace[i] * size[i] for i in range(3)])
                        O = Matrix.Translation(off)
                        if a.use_object_offset and a.offset_object is not None:
                            O = O @ self.inv @ a.offset_object.matrix_world   # (as the Array takes it)
                        T, M = [], Matrix.Identity(4)
                        for _k in range(1, a.count):
                            M = M @ O
                            T.append(M.copy())
                        self._T = T
        return self._T

    # ── points ──

    def _box_ks(self, q):
        '''Box verdict for q (the part's space): None on later copies' boxes only, [] on the first copy's alone, else
           the later copies whose boxes hold it too. Copy k's box is the first's k steps on: the copies holding q
           come straight off the step, no copy by copy. A point in no box (a float hit a hair off its face, past a
           gap's edge) goes with the nearest; along an axis the copies don't step on, every box has the first's
           span, so off it is off them all and only the other axes tell.'''
        s = self.sieve
        lo, hi, tl, st, n = s['lo'], s['hi'], s['tl'], s['step'], s['n']
        ax = [i for i in range(3) if abs(st[i]) > 1e-12]
        k0, k1 = 0, n - 1
        for i in ax:
            a, b = (q[i] - hi[i] - tl[i]) / st[i], (q[i] - lo[i] + tl[i]) / st[i]
            if a > b:
                a, b = b, a
            k0, k1 = max(k0, math.ceil(a - 1e-9)), min(k1, math.floor(b + 1e-9))
        if k0 > k1:
            near = min(range(n), key=lambda k: sum(max(lo[i] + k * st[i] - q[i], 0.0, q[i] - hi[i] - k * st[i]) ** 2
                                                   for i in ax))
            return [] if near == 0 else None
        if k0 > 0:
            return None
        return list(range(1, k1 + 1))

    def _back(self, q, ks):
        '''q taken back onto the first copy from each later copy that may hold it.'''
        if self.sieve is not None:
            st = Vector(self.sieve['step'])
            return [q - st * k for k in ks]
        if self._B is _UNSET:
            self._B = None
            T, fc, tol = self.transforms(), self.fc(), self.tol()
            if T is not None and fc is not None and tol is not None:
                lo, hi = fc['lo'], fc['hi']
                corners = [Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
                tl = tol / self.smin
                B = []
                for M in T:
                    pts = [M @ c for c in corners]
                    B.append((M.inverted_safe(), [min(p[i] for p in pts) - tl for i in range(3)],
                              [max(p[i] for p in pts) + tl for i in range(3)]))
                self._B = B
        return [Mi @ q for Mi, blo, bhi in (self._B or ()) if all(blo[i] <= q[i] <= bhi[i] for i in range(3))]

    def _near(self, fc, q, tol):
        loc = fc['bvh'].find_nearest(q, tol / self.smin)[0]
        return loc is not None and (self.m3 @ (q - loc)).length <= tol

    def _precise(self, q, ks=None):
        fc, tol = self.fc(), self.tol()
        if fc is None or tol is None:
            return None
        if not self._near(fc, q, tol):
            return 'copy'
        if any(self._near(fc, b, tol) for b in self._back(q, ks)):
            return 'both'
        return 'first'

    # A node array's seam (12-06, round 2): its copies have no place to step back by (_back), so a press on the line
    # of two touching copies read as the first copy's, never the seam's: dragged onto copy 2, a Union threw the copies
    # along and a Difference cut nothing, where the Array modifier's seam press is settled by its opening drag
    def _on_later(self, q):
        '''q (the part's space, on the first copy) lies on a later copy too: a face of the part as it shows within the
           slack has its middle off the first copy.'''
        sh, fc, tol = self.shown(), self.fc(), self.tol()
        if sh is None or fc is None or tol is None:
            return False
        co, tris = sh['co'], sh['tris']
        for loc, _n, i, _d in sh['bvh'].find_nearest_range(q, tol / self.smin):
            if (loc is not None and i is not None and (self.m3 @ (q - loc)).length <= tol
                    and not self._near(fc, Vector(co[tris[i]].mean(0).tolist()), tol)):
                return True
        return False

    def local(self, q, seam=False):
        '''Where point q (the part's space, on the part as it shows) lies. seam: a node array's seam told too
           (_on_later; a Bool Snap face's corners only ask for a later copy).'''
        q = Vector(q)
        if self.sieve is not None:
            ks = self._box_ks(q)
            if ks is None:
                return 'copy'
            return self._precise(q, ks) if ks else 'first'
        if not self.exact():
            return None
        r = self._precise(q)
        return 'both' if seam and r == 'first' and self.nodes and self._on_later(q) else r

    def world(self, p):
        return None if p is None else self.local(self.inv @ Vector(p), seam=True)

    def keep_face(self, f):
        '''A Bool Snap face (bmesh, the part's space) is the first copy's: none of its corners on a later copy only.
           Each face's answer and each corner's are kept (by index: _vf, _vk / _vp / _vl).'''
        r = self._vf.get(f.index)
        if r is None:
            r = self._vf[f.index] = self._keep_face(f)
        return r

    def face_keep(self):
        '''keep_face as a plain function, for a flat region's flood (_boolsnap_region asks it of every face). With the
           verdicts kept with the Bool Snap mesh (share), it carries their tag (memo_key): every flood with them goes
           face by face through the same answers, so _boolsnap_region keeps one read for every call (speed lens,
           12-05: an arrayed part's press flooded its face and walls again for its dot levels).'''
        vf, kf = self._vf, self._keep_face

        def keep(f):
            r = vf.get(f.index)
            if r is None:
                r = vf[f.index] = kf(f)
            return r
        if self._tag is not None:
            keep.memo_key = self._tag
        return keep

    def _keep_face(self, f):
        if self.sieve is None:
            vl = self._vl
            for v in f.verts:
                r = vl.get(v.index, _UNSET)
                if r is _UNSET:
                    r = vl[v.index] = self.local(v.co)
                if r == 'copy':
                    return False
            return True
        vk = self._vk
        ks_all = []
        for v in f.verts:
            ks = vk.get(v.index, vk)
            if ks is vk:
                ks = vk[v.index] = self._box_ks(v.co)
            ks_all.append(ks)
        if any(ks is None for ks in ks_all):
            return False   # a corner off the first copy's box
        if any(not ks for ks in ks_all):
            return True    # a corner on the first copy's box alone (a seam corner beside it is its own)
        vp = self._vp
        for v, ks in zip(f.verts, ks_all):
            r = vp.get(v.index, _UNSET)
            if r is _UNSET:
                r = vp[v.index] = self._precise(v.co, ks)
            if r == 'copy':
                return False
        return True

    # ── Q > Bool's cutter ──

    def _real(self, X, cut):
        '''cut goes into X (a read: the first copy, or the part as it shows) for real, not just touching it: pulled in
           by twice the slack it still crosses X's faces, lies inside X (X closed) or X inside it (it closed).'''
        import numpy as np
        tl = self.tol() / self.smin
        sb = cut.bvh(2.0 * tl)
        if sb.overlap(X['bvh']):
            return True
        few = lambda a: a[np.linspace(0, len(a) - 1, min(8, len(a))).astype(int)].tolist()
        if X['closed'] and _mostly_inside(X['bvh'], few(cut.co - cut.nrm * (2.0 * tl)), 0.25 * tl):
            return True
        return cut.closed and _mostly_inside(sb, few(X['co']), 0.25 * tl)

    def _contacts(self, X, cut):
        '''Where cut touches X within the slack: its surface points near X (taken onto X), X's points near its faces.'''
        tol = self.tol()
        tl = tol / self.smin
        out = []
        for p in _surface_points(cut.co, cut.tris).tolist():
            q = Vector(p)
            loc = X['bvh'].find_nearest(q, tl)[0]
            if loc is not None and (self.m3 @ (q - loc)).length <= tol:
                out.append(loc)
        cb = cut.bvh()
        for p in _surface_points(X['co'], X['tris']).tolist():
            q = Vector(p)
            loc = cb.find_nearest(q, tl)[0]
            if loc is not None and (self.m3 @ (q - loc)).length <= tol:
                out.append(q)
        return out

    def _part_near(self, lo, hi):
        '''A box (the part's space) meets the part's box within the slack: the box taken before a live cut showed
           (box: an Intersect's preview shrinks the part to nothing, a Union's grows it), else the part as it shows.'''
        slo, shi = self.box if self.box is not None else _array_box(self.context, self.obj)
        t = max(2e-4, 1e-4 * (self.m3 @ Vector([shi[i] - slo[i] for i in range(3)])).length)
        return _boxes_meet(lo, hi, slo, shi, [t / max(self.m3.col[i].length, 1e-12) for i in range(3)])

    def box_clear(self, lo, hi):
        '''A cutter's box (the part's space, _array_cut_box) already says it goes as ever, its mesh not read: nowhere
           near the part, or by the first copy's box alone (a straight Array's boxes, _array_sieve).'''
        s = self.sieve
        if s is None:
            return not self._part_near(lo, hi)
        tl = s['tl']
        if not _boxes_meet(lo, hi, s['slo'], s['shi'], tl):
            return True
        return not any(_boxes_meet(lo, hi, [s['lo'][i] + k * s['step'][i] for i in range(3)],
                                   [s['hi'][i] + k * s['step'][i] for i in range(3)], tl) for k in range(1, s['n']))

    def cutter_on_copies(self, cut):
        '''Q > Bool's cutter (cut: _ArrayCut) lies over the part's array copies only: True refuses it. Its box first:
           nowhere near the part, or near the first copy's box alone, it goes as ever, nothing read. Into the first
           copy for real (not just touching it within the slack: a box flush on a seam, on the next copy's side, is
           that copy's), it cuts as ever, on every copy. Into a later copy only, refused. Only touching: by where it
           touches (the first copy anywhere: as ever; a later copy only: refused; a seam alone: as ever).'''
        s = self.sieve
        if s is not None:
            tl = s['tl']
            if not _boxes_meet(cut.lo, cut.hi, s['slo'], s['shi'], tl):
                return False   # nowhere near the part: as ever
            ks = [k for k in range(1, s['n'])
                  if _boxes_meet(cut.lo, cut.hi, [s['lo'][i] + k * s['step'][i] for i in range(3)],
                                 [s['hi'][i] + k * s['step'][i] for i in range(3)], tl)]
            if not ks:
                return False   # the first copy's box alone: as ever
            if not _boxes_meet(cut.lo, cut.hi, s['lo'], s['hi'], tl):
                sh = self.shown()   # later copies' boxes alone: refused if it touches them at all
                return sh is not None and (self._real(sh, cut) or bool(self._contacts(sh, cut)))
        elif not self._part_near(cut.lo, cut.hi):
            return False   # nowhere near the part: as ever
        fc = self.fc()
        if fc is None or self.tol() is None:
            return False
        if self._real(fc, cut):
            return False   # into the first copy: as ever
        if not self.exact():
            return False
        sh = self.shown()
        if sh is None:
            return False
        if self._real(sh, cut):
            return True    # into a later copy only
        kinds = {self.local(p, seam=True) for p in self._contacts(sh, cut)}
        return 'copy' in kinds and 'first' not in kinds


def _array_where(context, obj, sieve=_UNSET, hide=(), box=None):
    '''Where things lie on obj's array copies (_ArrayWhere), or None when no Array of it shows copies (nothing read:
       a part with no array costs nothing). sieve / box: _array_sieve's boxes and the part's box (_array_box) taken
       earlier, before a live cut showed on it.'''
    arrays = _live_arrays(obj)
    if not arrays:
        return None
    plain = sieve is _UNSET and not hide and box is None
    if sieve is _UNSET:
        sieve = _array_sieve(context, obj, arrays, hide=[m for m in obj.modifiers if m.name in hide])
    w = _ArrayWhere(context, obj, arrays, sieve, hide, box)
    w._plain = plain
    return w


def _array_dot_where(context, obj, bm=None, hide=()):
    '''Where the Bool Snap dots of obj lie on its array copies (_array_where, its verdicts kept with obj's Bool Snap
       mesh bm), or None: no Array showing copies (every dot as ever), or the check failed (a console line). hide: a
       cut's live booleans showing on obj (names), its boxes read without them (nothing kept then).'''
    if not _live_arrays(obj):
        return None
    try:
        w = _array_where(context, obj, hide=tuple(hide))
        return w.share(bm) if (w is not None and bm is not None) else w
    except Exception as e:
        print(F'MeshWorks: Bool Snap dots on array copies left in: {e}')
        return None


def _array_settle(context, obj):
    '''Before obj's Bool Snap mesh is taken for dots told on its array copies (_array_dot_where): what waits to update
       runs first. The check reads the part (an update), and a change still waiting then drops that mesh, freed under
       the dots in use (an Edit Mode press: its edits into the mesh and its cuts shown there just before).'''
    if _live_arrays(obj):
        context.evaluated_depsgraph_get()


def _first_copy_dots(where, bm, fi, matrix, density, tol, walls=False):
    '''The Bool Snap dots of face fi's flat face (_boolsnap_region_dots: (point, is_main, kind, ref, owner face)) and,
       with walls, of the walls round it (_boolsnap_wall_dots: (point, is_main)), on an Array's first copy only (2026-
       12-04, "only the first cube should be cuttable"; where: _array_dot_where). A face of the first copy runs no
       further than its edge (touching copies' tops run on as one flat face: its own dots, where.face_keep); one
       running on over a later copy (the mouse on a seam) has its dots on copies left off; where None: every dot.
       Every Bool Snap dot list goes through here: the hover before a press, and the press's own, its levels, a
       density step, the face under the mouse while drawing.'''
    if where is not None:
        try:
            keep = where.face_keep() if where.keep_face(bm.faces[fi]) else None
            dots = _boolsnap_region_dots(bm, fi, matrix, density, tol, keep=keep)
            wd = _boolsnap_wall_dots(bm, fi, matrix, density, tol, keep=keep) if walls else []
            if keep is None:
                dots = [d for d in dots if where.world(d[0]) != 'copy']
                wd = [d for d in wd if where.world(d[0]) != 'copy']
            return dots, wd
        except Exception as e:
            print(F'MeshWorks: Bool Snap dots on array copies left in: {e}')
            if not bm.is_valid:
                return [], []   # (the mesh let go meanwhile: no dots this time, read again on the next look)
    return (_boolsnap_region_dots(bm, fi, matrix, density, tol),
            _boolsnap_wall_dots(bm, fi, matrix, density, tol) if walls else [])


def _boolsnap_region(bm, fi, tol, keep=None):
    '''Face fi plus the faces joined to it in its plane: (faces, normal, boundary rings). keep(face): only faces
       it passes (an Array's first copy's own, _ArrayWhere.keep_face), the run cut there. On a Bool Snap mesh (or a
       press's copy of one: _boolsnap_region_keep) each face's read once, while that mesh stays (speed lens, 12-04: a
       press flooded the same flat regions 21 times — seconds on a dense part), the last 16; each caller gets its own
       copy. A first-copy test kept with the mesh keys its reads by its tag (_ArrayWhere.face_keep), alike in every
       call.'''
    memo = next((m[1] for m in _BOOLSNAP_REGIONS if m[0] is bm), None)
    if memo is None:
        return _boolsnap_region_read(bm, fi, tol, keep)
    k = getattr(keep, 'memo_key', keep)
    r = memo.get((fi, tol, k))
    if r is None:
        r = memo[fi, tol, k] = _boolsnap_region_read(bm, fi, tol, keep)
        if len(memo) > 16:
            del memo[next(iter(memo))]   # (the oldest read goes: a press needs 6, a long hover keeps no more than 16)
    return set(r[0]), r[1].copy(), [list(g) for g in r[2]]


def _boolsnap_region_read(bm, fi, tol, keep=None):
    '''_boolsnap_region's flood.'''
    # A boolean splits one flat face into hidden pieces; this is the face as seen.
    # Ring = [(vert, face owning the edge to the next vert)] in face winding order.
    f0 = bm.faces[fi]
    n0 = f0.normal.copy()
    d0 = n0.dot(f0.verts[0].co)
    region = {fi}
    stack = [f0]
    while stack:
        for e in stack.pop().edges:
            for g in e.link_faces:
                if (g.index not in region and g.normal.dot(n0) > 0.99999
                        and abs(n0.dot(g.verts[0].co) - d0) <= tol and (keep is None or keep(g))):
                    region.add(g.index)
                    stack.append(g)
    nxt = {}
    for i in region:
        for lp in bm.faces[i].loops:
            if sum(1 for g in lp.edge.link_faces if g.index in region) == 1:
                nxt.setdefault(lp.vert.index, []).append((lp.link_loop_next.vert.index, i))
    V = bm.verts
    rings = []
    for s in list(nxt):
        while nxt[s]:
            ring, cur, prev = [], s, None
            while nxt.get(cur):
                ways = nxt[cur]
                k = len(ways) - 1
                if len(ways) > 1 and prev is not None:
                    # A pinch: two loops touch at this vert. Leave by the way
                    # nearest counter-clockwise from the way back in — that
                    # keeps each loop on itself instead of tracing a figure-8.
                    back = V[prev].co - V[cur].co
                    k = min(range(len(ways)), key=lambda j: math.atan2(
                        back.cross(V[ways[j][0]].co - V[cur].co).dot(n0),
                        back.dot(V[ways[j][0]].co - V[cur].co)) % math.tau)
                v2, owner = ways.pop(k)
                ring.append((cur, owner))
                prev, cur = cur, v2
                if cur == s:
                    break
            rings.append(ring)
    return region, n0, rings


def _boolsnap_straight(a, b, c):
    '''b sits on a straight run a-b-c (a split point, not a corner).'''
    ab, bc = b - a, c - b
    la, lb = ab.length, bc.length
    if la < 1e-9 or lb < 1e-9:
        return True
    return ab.dot(bc) > 0.0 and ab.cross(bc).length <= 1e-4 * la * lb


def _boolsnap_ring_corners(V, ring, tol):
    '''Ring indices of a boundary ring's real corners, or [] when fewer than 3 are left.'''
    # Split points on a straight run are dropped, and a corner a boolean left as
    # two verts a float step apart (cutters rounding differently) counts once.
    P = [V[v].co for v, _o in ring]
    idx = [i for i in range(len(P)) if (P[i] - P[i - 1]).length > tol]
    # The same rounding can slit a face: the outline runs out to a tip and back
    # onto its own start. Zero width, so not part of the face as seen — drop the
    # tip and the point coming back.
    slit = True
    while slit and len(idx) >= 3:
        slit = False
        m = len(idx)
        for j in range(m):
            if (P[idx[j - 1]] - P[idx[(j + 1) % m]]).length <= tol:
                drop = {idx[j], idx[(j + 1) % m]}
                idx = [i for i in idx if i not in drop]
                slit = True
                break
    m = len(idx)
    if m < 3:
        return []
    keep = [idx[j] for j in range(m)
            if not _boolsnap_straight(P[idx[j - 1]], P[idx[j]], P[idx[(j + 1) % m]])]
    return keep if len(keep) >= 3 else []


def _boolsnap_corner_wedge(V, ring, i, tol):
    '''(out, back) along the outline from ring corner i to the corners either side —
       past split points, float-step twins and slits.'''
    keep = _boolsnap_ring_corners(V, ring, tol)
    if i in keep:
        j = keep.index(i)
        p = V[ring[i][0]].co
        return (V[ring[keep[(j + 1) % len(keep)]][0]].co - p,
                V[ring[keep[j - 1]][0]].co - p)
    vs = [v for v, _o in ring]
    return (_boolsnap_ring_step(V, vs, i, 1, tol), _boolsnap_ring_step(V, vs, i, -1, tol))


def _boolsnap_ring_step(V, vs, i, step, tol):
    '''From ring vert i, the vector to the next (step +1) / previous (-1) vert more than tol away.'''
    p = V[vs[i]].co
    for s in range(1, len(vs)):
        d = V[vs[(i + step * s) % len(vs)]].co - p
        if d.length > tol:
            return d
    return V[vs[(i + step) % len(vs)]].co - p


def _boolsnap_inside(p, poly):
    x, y = p
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i - 1]
        x2, y2 = poly[i]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _boolsnap_region_dots(bm, fi, matrix, density, tol, keep=None):
    '''Dots of the flat face fi is part of: [(point, is_main, kind, ref, owner face)].'''
    # Corners / edges are the outline and any holes (e.g. an N-gon cut) with split
    # points dropped; density N splits every side into 2N steps. World space.
    _region, n0, rings = _boolsnap_region(bm, fi, tol, keep)
    V = bm.verts
    n = 2 * max(1, int(density))
    half = n // 2
    loops = []   # (signed area, corners [(vert, owner)], spans [[(va, vb, owner)]])
    for ring in rings:
        k = len(ring)
        keep = _boolsnap_ring_corners(V, ring, tol)
        if len(keep) < 3:
            continue
        corners, spans = [], []
        for a, b in zip(keep, keep[1:] + keep[:1]):
            corners.append(ring[a])
            span, j = [], a
            while True:
                span.append((ring[j][0], ring[(j + 1) % k][0], ring[j][1]))
                j = (j + 1) % k
                if j == b:
                    break
            spans.append(span)
        pts = [V[v].co for v, _o in corners]
        area = sum(pts[i - 1].cross(pts[i]).dot(n0) for i in range(len(pts)))
        loops.append((area, corners, spans))
    if not loops:
        return []
    loops.sort(key=lambda t: -t[0])
    out = []
    for _area, corners, spans in loops:
        for (vi, owner), span in zip(corners, spans):
            out.append((matrix @ V[vi].co, True, 'corner', vi, owner))
            a, b = V[span[0][0]].co, V[span[-1][1]].co
            # Measured along the side, so a float-step slit's out-and-back edges
            # (across it) don't shift which edge each dot belongs to.
            along = (b - a).normalized() if (b - a).length > 1e-12 else Vector()
            lens = [max(0.0, (V[vb].co - V[va].co).dot(along)) for va, vb, _o in span]
            total = sum(lens) or 1.0
            for s in range(1, n):
                acc, pick = 0.0, span[-1]
                for e, ln in zip(span, lens):
                    acc += ln
                    if acc >= total * s / n - 1e-12:
                        pick = e
                        break
                out.append((matrix @ a.lerp(b, s / n), s == half, 'edge',
                            (min(pick[0], pick[1]), max(pick[0], pick[1])), pick[2]))
    # Interior grid over the outline (bilinear on a quad, else its bounding box along
    # the longest side); holes keep only their centre dot.
    outer = [V[v].co for v, _o in loops[0][1]]
    u = max((V[sp[-1][1]].co - V[sp[0][0]].co for sp in loops[0][2]),
            key=lambda d: d.length).normalized()
    w = n0.cross(u).normalized()
    o = outer[0]

    def flat(p):
        return ((p - o).dot(u), (p - o).dot(w))
    outer2 = [flat(p) for p in outer]
    holes = [[flat(V[v].co) for v, _o in c] for ar, c, _s in loops[1:] if ar < 0]
    if len(outer) == 4:
        v0, v1, v2, v3 = outer

        def grid(i, j):
            return v0.lerp(v1, i / n).lerp(v3.lerp(v2, i / n), j / n)
    else:
        xs = [p[0] for p in outer2]
        ys = [p[1] for p in outer2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

        def grid(i, j):
            return o + u * (x0 + (x1 - x0) * i / n) + w * (y0 + (y1 - y0) * j / n)
    for i in range(1, n):
        for j in range(1, n):
            p = grid(i, j)
            main = i == half and j == half
            q = flat(p)
            if ((main and len(outer) == 4)
                    or (_boolsnap_inside(q, outer2)
                        and not any(_boolsnap_inside(q, h) for h in holes))):
                out.append((matrix @ p, main, 'face', None, fi))
    for ar, corners, _s in loops[1:]:
        if ar < 0:
            c = sum((V[v].co for v, _o in corners), Vector()) / len(corners)
            out.append((matrix @ c, True, 'face', None, fi))
    return out


def _boolsnap_wall_dots(bm, fi, matrix, density, tol, keep=None):
    '''Dots of the flat faces bordering fi's flat face — the walls a cut from it runs along. keep(face): only faces it
       passes, every flat run cut there (an Array's first copy's own: _first_copy_dots).'''
    region, _n0, rings = _boolsnap_region(bm, fi, tol, keep)
    V = bm.verts
    walls, seen = [], set(region)
    for ring in rings:
        for k, (v, _owner) in enumerate(ring):
            nv = ring[(k + 1) % len(ring)][0]
            e = next((e for e in V[v].link_edges if e.other_vert(V[v]).index == nv), None)
            for f in (e.link_faces if e is not None else ()):
                if f.index not in seen and (keep is None or keep(f)):
                    seen |= _boolsnap_region(bm, f.index, tol, keep)[0]
                    walls.append(f.index)
    out = []
    for w in walls:
        out.extend((d[0], d[1]) for d in _boolsnap_region_dots(bm, w, matrix, density, tol, keep))
    return out


def _boolsnap_dot_planes(bm, fi, kind, ref, tol):
    '''Flat faces meeting at a dot, its own first: [(face, normal, wedge)].'''
    # wedge = (out dir, back dir) along the face's outline at the dot: its interior
    # is swept CCW around the normal from out to back. None = dot inside the face.
    near = set()
    if kind == 'edge':
        va = bm.verts[ref[0]]
        e = next((e for e in va.link_edges if e.other_vert(va).index == ref[1]), None)
        faces = [fi] + [f.index for f in (e.link_faces if e is not None else ()) if f.index != fi]
    elif kind == 'corner':
        # The corner's faces, and those at a float-step twin of it on the outline.
        p = bm.verts[ref].co
        near = {v for ring in _boolsnap_region(bm, fi, tol)[2] for v, _o in ring
                if (bm.verts[v].co - p).length <= tol} | {ref}
        faces = [fi] + [f.index for v in near for f in bm.verts[v].link_faces if f.index != fi]
    else:
        faces = [fi]
    V = bm.verts
    planes, seen = [], set()
    for i in faces:
        if i in seen:
            continue
        region, n0, rings = _boolsnap_region(bm, i, tol)
        seen |= region
        wedge = None
        for ring in rings:
            vs = [v for v, _o in ring]
            for idx, cur in enumerate(vs):
                nx = vs[(idx + 1) % len(vs)]
                if kind == 'edge' and {cur, nx} == set(ref):
                    d = V[nx].co - V[cur].co
                    wedge = (d, -d)
                elif kind == 'corner' and cur in near and (wedge is None or cur == ref):
                    wedge = _boolsnap_corner_wedge(V, ring, idx, tol)
        planes.append((i, n0, wedge))
    return planes


def _boolsnap_box_entry(obj, dg, lo, ld):
    '''World distance at which the ray (object space: from lo along ld, the unit
       world direction times inv3) enters obj's evaluated box, padded for the
       tips a Bevel rounds off the bevel-less mesh the dots read. 0.0 from inside
       the box or with no box; None when the ray misses it.'''
    bb = [tuple(c) for c in obj.evaluated_get(dg).bound_box]
    lo_b = [min(c[i] for c in bb) for i in range(3)]
    hi_b = [max(c[i] for c in bb) for i in range(3)]
    if all(v == -1.0 for v in lo_b + hi_b):
        return 0.0   # no box: build it
    diag = math.dist(lo_b, hi_b)
    pad = 1e-6 + 0.01 * diag
    for m in obj.modifiers:
        if m.type == 'BEVEL' and m.show_viewport:
            pad += diag * m.width_pct / 100.0 if m.offset_type == 'PERCENT' else 2.0 * m.width
    t0, t1 = 0.0, math.inf
    for i in range(3):
        a, b = lo_b[i] - pad, hi_b[i] + pad
        if ld[i] == 0.0:
            if not a <= lo[i] <= b:
                return None
            continue
        ta, tb = sorted(((a - lo[i]) / ld[i], (b - lo[i]) / ld[i]))
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return None
    return t0


def _boolsnap_pick_hit(context, obj, k, lo, ld, ro, best):
    '''best, or obj's bevel-less face under the ray when nearer (a tie keeps the first selected).'''
    bm, bvh, tol = _boolsnap_bmesh(context, obj)
    loc, _nor, fi, _dist = bvh.ray_cast(lo, ld.normalized())
    if fi is None:
        return best
    d2 = (obj.matrix_world @ loc - ro).length_squared
    if best is None or (d2, k) < best[:2]:
        return (d2, k, obj, bm, tol, fi, loc)
    return best


def _boolsnap_pick(context, event):
    '''Point face_dots / anchor at the selected-mesh face under the cursor.'''
    from bpy_extras import view3d_utils
    st = _BOOLSNAP_OVERLAY
    st['face_dots'] = []
    st['anchor'] = None
    _area, region, rv3d = _boolsnap_viewport_at_mouse(context, event)
    if region is None or rv3d is None:
        return
    coord = (float(event.mouse_x - region.x), float(event.mouse_y - region.y))
    ro = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    rd = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    best = None   # (d2, selection order, obj, bm, tol, face)
    sel = [(k, o) for k, o in enumerate(context.view_layer.objects.selected)
           if o.type == 'MESH' and o.visible_get()]
    # A mesh not cached yet is built only if the ray can reach it (a build
    # evaluates its stack twice): nearest padded box first, until the best hit
    # is nearer than the next box. Same face as building them all. The depsgraph
    # is brought up to date before the cache is read, as that can drop it.
    dg = (context.evaluated_depsgraph_get()
          if any(o.session_uid not in _BOOLSNAP_BM for _k, o in sel) else None)
    todo = []
    for k, obj in sel:
        mw = obj.matrix_world
        try:
            inv = mw.inverted()
        except ValueError:
            continue
        lo, ld = inv @ ro, inv.to_3x3() @ rd
        if obj.session_uid in _BOOLSNAP_BM:
            best = _boolsnap_pick_hit(context, obj, k, lo, ld, ro, best)
        else:
            t = _boolsnap_box_entry(obj, dg, lo, ld)
            if t is not None:
                todo.append((t, k, obj, lo, ld))
    for t, k, obj, lo, ld in sorted(todo, key=lambda c: c[:2]):
        if best is not None and best[0] < t * t:
            break   # every box left starts behind the nearest hit
        best = _boolsnap_pick_hit(context, obj, k, lo, ld, ro, best)
    if best is None:
        return
    _d2, _k, obj, bm, tol, fi, hit = best
    # No dots on an array copy (2026-12-04, _array_where: only the first copy is cut): over a copy none at all — a Ctrl
    # press there is a plain press, which starts no cut on it; over the first copy its own, laid out from its own faces
    # (touching copies' tops run on as one flat face: the run stops at the first copy's edge, its own 9 dots). Each
    # vert's and face's verdict is kept with the Bool Snap mesh, so the next move asks nothing again (_first_copy_dots)
    where = None
    if _live_arrays(obj):
        context.evaluated_depsgraph_get()   # what waits to update first: it can let the mesh as cut go
        if _BOOLSNAP_BM.get(obj.session_uid, (None,))[0] is not bm:
            return   # (read again on the next move)
        where = _array_dot_where(context, obj, bm)
        if where is not None:
            try:
                # the hit back on its face's plane first, as a press's is (ot._start_hit): the BVH is float32 and an
                # ortho ray starts half the clip end out, so the hit can sit a hair off the face (Clip End 10000:
                # half a millimetre, past the copy test's slack — that spot read as a copy, no dots)
                f = bm.faces[fi]
                gap = (hit - f.verts[0].co).dot(f.normal)
                lim = max(2e-4, 1e-4 * (Vector(obj.bound_box[6]) - Vector(obj.bound_box[0])).length,
                          4e-7 * (hit - obj.matrix_world.inverted_safe() @ ro).length)
                if abs(gap) <= lim:
                    hit = hit - f.normal * gap
                if where.local(hit) == 'copy':
                    return
            except Exception as e:
                print(F'MeshWorks: Bool Snap dots on array copies left in: {e}')
                where = None
        if _BOOLSNAP_BM.get(obj.session_uid, (None,))[0] is not bm:
            return
    dots = _first_copy_dots(where, bm, fi, obj.matrix_world, st['density'], tol)[0]
    if where is not None and not dots:
        return
    mx, my = coord
    near, near_d2 = None, None
    for d in dots:
        s = view3d_utils.location_3d_to_region_2d(region, rv3d, d[0])
        if s is None:
            continue
        d2 = (s.x - mx) ** 2 + (s.y - my) ** 2
        if near_d2 is None or d2 < near_d2:
            near, near_d2 = d, d2
    st['face_dots'] = [(d[0], d[1]) for d in dots]
    if near is not None:
        st['anchor'] = {'obj': obj.name, 'face': near[4], 'pos': near[0].copy(),
                        'kind': near[2], 'ref': near[3]}
        # the Bool Cursor on it ("when the bool snap with the dots is enabled, this should also be on")
        from .ot import _dot_square
        try:
            st['anchor']['square'] = _dot_square(context, region, rv3d, obj, bm, near, coord)
        except Exception as e:
            print(F'MeshWorks: Bool Cursor on the dot skipped: {e}')


def _boolsnap_tag_redraw():
    wm = bpy.context.window_manager
    for win in (wm.windows if wm is not None else ()):
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _boolsnap_clear():
    st = _BOOLSNAP_OVERLAY
    st['frozen'] = False
    if st['ctrl_held'] or st['face_dots'] or st['anchor'] is not None:
        st['ctrl_held'] = False
        st['face_dots'] = []
        st['anchor'] = None
        _boolsnap_tag_redraw()


def _boolsnap_fade_tick():
    _boolsnap_tag_redraw()
    elapsed = time.monotonic() - _BOOLSNAP_OVERLAY['density_shown_at']
    if elapsed >= _BOOLSNAP_DENSITY_HUD_HOLD + _BOOLSNAP_DENSITY_HUD_FADE:
        return None
    return 0.05


def _boolsnap_add_disc(pos, tris, cx, cy, r, r_in=0.0):
    '''Append a round dot (or a ring, with r_in) to a TRIS batch — GPU points draw square.'''
    base = len(pos)
    k = len(_BOOLSNAP_RING)
    if r_in <= 0.0:
        pos.append((cx, cy))
        pos.extend((cx + c * r, cy + s * r) for c, s in _BOOLSNAP_RING)
        tris.extend((base, base + 1 + i, base + 1 + (i + 1) % k) for i in range(k))
        return
    for c, s in _BOOLSNAP_RING:
        pos.append((cx + c * r_in, cy + s * r_in))
        pos.append((cx + c * r, cy + s * r))
    for i in range(k):
        a, b = base + 2 * i, base + 2 * ((i + 1) % k)
        tris.extend(((a, a + 1, b + 1), (a, b + 1, b)))


def _boolsnap_draw_density_hud(region):
    '''Ctrl+Scroll density pop-up: the bottom box (ot._draw_hud_box), fading out.'''
    elapsed = time.monotonic() - _BOOLSNAP_OVERLAY['density_shown_at']
    if not 0.0 <= elapsed < _BOOLSNAP_DENSITY_HUD_HOLD + _BOOLSNAP_DENSITY_HUD_FADE:
        return
    alpha = 1.0
    if elapsed > _BOOLSNAP_DENSITY_HUD_HOLD:
        alpha = max(0.0, 1.0 - (elapsed - _BOOLSNAP_DENSITY_HUD_HOLD)
                    / _BOOLSNAP_DENSITY_HUD_FADE)
    from types import SimpleNamespace
    from . import ot
    dots = F'{_BOOLSNAP_OVERLAY["density"]} of {_BOOLSNAP_DENSITY_MAX}'
    ot._draw_hud_box(SimpleNamespace(region=region), [[('title', 'Bool Snap'), ('Dot density', dots)]], alpha=alpha)


def _lit_dot_color():
    '''A Bool Snap dot a cut sits on / snaps to: the prefs' Highlight Color, the square's (Ryuu, 2026-11-02:
       "highlight that dot in the color. Like maybe this yellow as well"; "square and dots colors in one setting"),
       the Bool Cursor on or off: (r, g, b).'''
    from .ot import _bool_cursor_color
    return _bool_cursor_color()


def _boolsnap_overlay_draw():
    import gpu
    from gpu_extras.batch import batch_for_shader
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    context = bpy.context
    region, rv3d, scene = context.region, context.region_data, context.scene
    if region is None or rv3d is None or scene is None:
        return
    if not getattr(scene, 'meshworks_boolsnap', False):
        return
    _boolsnap_draw_density_hud(region)
    st = _BOOLSNAP_OVERLAY
    if not st['ctrl_held'] or not st['face_dots']:
        return
    # The dots are world points: project them into this region every redraw.
    main, sub = [], []
    for p, is_main in st['face_dots']:
        s = location_3d_to_region_2d(region, rv3d, p)
        if s is not None:
            (main if is_main else sub).append((s.x, s.y))
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    shader.bind()
    for pts, r, alpha in ((sub, 2.5, 0.85), (main, 4.0, 0.95)):
        if pts:
            pos, tris = [], []
            for cx, cy in pts:
                _boolsnap_add_disc(pos, tris, cx, cy, r)
            shader.uniform_float('color', (*_BOOLSNAP_DOT_COLOR, alpha))
            batch_for_shader(shader, 'TRIS', {'pos': pos}, indices=tris).draw(shader)
    # the dots the cut sits on / snaps to — where it starts, the corner being dragged, the depth — ringed white, lit in
    # the Bool Cursor's colour (Ryuu, 2026-11-02: "when you have a lot of dots on the screen, it's very difficult to
    # notice which one is actually being snapped to"; "could be the same color as the square")
    a = st['anchor']
    lit = [] if a is None else [a['pos']] + list(a.get('more', ()))
    ss = [s for s in (location_3d_to_region_2d(region, rv3d, p) for p in lit) if s is not None]
    if ss:
        for r, r_in, col in ((8.25, 6.75, (1.0, 1.0, 1.0, 0.9)), (5.5, 0.0, (*_lit_dot_color(), 0.95))):
            pos, tris = [], []
            for s in ss:
                _boolsnap_add_disc(pos, tris, s.x, s.y, r, r_in)
            shader.uniform_float('color', col)
            batch_for_shader(shader, 'TRIS', {'pos': pos}, indices=tris).draw(shader)
    gpu.state.blend_set('NONE')


def _boolsnap_modal_running(context, idname):
    # A modal freed by an addon reload stays in the list as None.
    return any(getattr(o, 'bl_idname', None) == idname
               for w in context.window_manager.windows for o in w.modal_operators)


class MESHWORKS_OT_boolsnap_overlay(bpy.types.Operator):
    '''Bool Snap dots while Ctrl is held'''
    bl_idname = 'meshworks.boolsnap_overlay'
    bl_label = 'Bool Snap Overlay'
    bl_options = {'INTERNAL'}

    # The BoolWorks tool's Ctrl press starts it; Ctrl's release (or a cut
    # starting) ends it. A modal left running would block Blender's autosave,
    # which skips every save while any modal operator is up.

    @classmethod
    def poll(cls, context):
        return getattr(context.scene, 'meshworks_boolsnap', False) and _boolsnap_tool_active(context)

    def invoke(self, context, event):
        st = _BOOLSNAP_OVERLAY
        if st['cutter_active']:
            if _boolsnap_modal_running(context, 'MESHWORKS_OT_box_cutter'):
                return {'CANCELLED', 'PASS_THROUGH'}   # the cut owns the dots
            st['cutter_active'] = False   # a cut ended without handing the state back
            _boolsnap_clear()
        if _boolsnap_modal_running(context, 'MESHWORKS_OT_boolsnap_overlay'):
            return {'CANCELLED', 'PASS_THROUGH'}
        st['gen'] += 1
        self._gen = st['gen']
        context.window_manager.modal_handler_add(self)
        if event.ctrl:   # show the dots under the cursor right away
            st['ctrl_held'] = True
            _boolsnap_pick(context, event)
            _boolsnap_tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        st = _BOOLSNAP_OVERLAY
        if st['gen'] != self._gen or st['cutter_active']:
            return {'FINISHED', 'PASS_THROUGH'}   # superseded, or a cut took the dots over
        et, ev = event.type, event.value
        if (not getattr(context.scene, 'meshworks_boolsnap', False)
                or (et in {'LEFT_CTRL', 'RIGHT_CTRL'} and ev == 'RELEASE')
                or (et == 'MOUSEMOVE' and not event.ctrl)
                or et == 'WINDOW_DEACTIVATE'):
            _boolsnap_clear()
            return {'FINISHED', 'PASS_THROUGH'}
        if et == 'LEFTMOUSE':
            # The drag that starts a cut moves the cursor first: keep the
            # dot the button went down on.
            if ev == 'PRESS':
                st['frozen'] = st['anchor'] is not None
            elif ev == 'RELEASE':
                st['frozen'] = False
        elif st['frozen']:
            pass
        elif et in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            if not event.shift and not event.alt and st['face_dots']:
                step = 1 if et == 'WHEELUPMOUSE' else -1
                st['density'] = max(1, min(_BOOLSNAP_DENSITY_MAX, st['density'] + step))
                st['density_shown_at'] = time.monotonic()
                _boolsnap_pick(context, event)
                _boolsnap_tag_redraw()
                if not bpy.app.timers.is_registered(_boolsnap_fade_tick):
                    bpy.app.timers.register(_boolsnap_fade_tick, first_interval=0.05)
                return {'RUNNING_MODAL'}
        elif et == 'MOUSEMOVE':
            if _boolsnap_tool_active(context):
                st['ctrl_held'] = True
                _boolsnap_pick(context, event)
            else:
                _boolsnap_clear()
            _boolsnap_tag_redraw()
        return {'PASS_THROUGH'}

    def cancel(self, context):
        _boolsnap_clear()


def _start_boolsnap_overlay():
    '''Start the Ctrl-hover overlay from code (a cut ending with Ctrl still down).'''
    try:
        if bpy.ops.meshworks.boolsnap_overlay.poll():
            bpy.ops.meshworks.boolsnap_overlay('INVOKE_DEFAULT')
    except Exception as e:
        print(F'MeshWorks: BoolSnap overlay start failed: {e}')


# ─── Topo Snap hover ─────────────────────────────────────────────────────────
# Before a box / circle cut: the vert / edge of the selected mesh under the
# cursor that the cut would start on, lit cyan like the cut's own highlight. A
# MOUSEMOVE item in the BoolWorks tool keymap feeds it — an operator that
# passes every move on, not a modal, so nothing blocks autosave.

# ('VERT', Vw) / ('EDGE', (Aw, Bw)) (+ behind, + a corner's edges on its face), the region it's in, the spot a cut
# pressed there starts at (Topo Snap's white square)
# … and the marker round it that picks the face (_draw_lock_disc), the part it picks
_TOPO_HOVER = {'hl': None, 'region': 0, 'error': '', 'pt': None, 'disc': None, 'pick': None}
_TOPO_HOVER_DRAW_HANDLES = []


def _topo_hover_set(hl, region=None, pt=None, disc=None):
    st = _TOPO_HOVER
    key = region.as_pointer() if region is not None else 0
    # (an edge's spot slides with the mouse; on a guide crossing it stays put and the square turns — 2026-11-20: the
    # square kept the way it first pointed there)
    pick = None if disc is None else (tuple(disc['p']), _disc_key(disc))
    if hl == st['hl'] and key == st['region'] and pt == st['pt'] and pick == st['pick']:
        return
    st['hl'], st['region'], st['pt'], st['disc'], st['pick'] = hl, key, pt, disc, pick
    _boolsnap_tag_redraw()


def _topo_hover_draw():
    context = bpy.context
    st = _TOPO_HOVER
    region = context.region
    if region is None:
        return
    from .ot import _draw_topo_highlight, _topo_snap_on
    boolsnap = getattr(context.scene, 'meshworks_boolsnap', False)
    # Bool Snap's Ctrl dot before a cut: the Bool Cursor on its face (ot._dot_square; _boolsnap_pick sets it)
    a = _BOOLSNAP_OVERLAY['anchor']
    if (_BOOLSNAP_OVERLAY['ctrl_held'] and a is not None and a.get('square') is not None and boolsnap
            and not _BOOLSNAP_OVERLAY['cutter_active']):
        _draw_topo_highlight(None, None, a['square'])
        return
    if st['hl'] is None or region.as_pointer() != st['region']:
        return
    if (_BOOLSNAP_OVERLAY['cutter_active'] or not _topo_snap_on(context.scene)
            or not _boolsnap_tool_active(context)):
        return
    _draw_topo_highlight(st['hl'], st['pt'], st['disc'])


class MESHWORKS_OT_topo_hover(bpy.types.Operator):
    '''Topo Snap: light up where a cut would start'''
    bl_idname = 'meshworks.topo_hover'
    bl_label = 'Topo Snap Hover'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        # Also runs with the lock just turned off, to clear what's lit.
        from .ot import _topo_snap_on
        return _topo_snap_on(context.scene) or _TOPO_HOVER['hl'] is not None or _TOPO_HOVER['disc'] is not None

    def invoke(self, context, event):
        from .ot import _guide_dot_on, _lock_pick, _topo_snap_on
        st = _TOPO_HOVER
        hl = pt = disc = None
        region = context.region
        if (region is not None and region.type == 'WINDOW' and not event.ctrl   # Ctrl: the Bool Snap dots
                and _topo_snap_on(context.scene) and _boolsnap_tool_active(context)):
            try:
                lk = _lock_pick(context, (event.mouse_region_x, event.mouse_region_y))
                if lk is not None:
                    hl, pt = (lk['kind'], lk['geom'], lk.get('hidden', False), lk.get('edges', ())), lk['p']
                    if _guide_dot_on():   # (the Bool Cursor: by edges and corners only, "only near the edges")
                        disc = {'p': lk['p'], 'rays': lk['rays'], 'dirs': [q[1] for q in lk['parts']],
                                'pick': lk['pick'], 'frames': lk['frames'], 'square': lk['square']}
                st['error'] = ''
            except Exception as e:
                if str(e) != st['error']:   # once, not on every move
                    st['error'] = str(e)
                    print(F'MeshWorks: Topo Snap hover skipped: {e}')
        _topo_hover_set(hl, region, pt, disc)
        return {'CANCELLED', 'PASS_THROUGH'}


# ─── Edge Snap before a cut ──────────────────────────────────────────────────
# Ryuu, 2026-11-02: "we need to have these lines before we draw the cut". With
# Bool Snap's Edge Snap on and the BoolWorks tool, the edge of the selected mesh
# under the cursor lights cyan (a MOUSEMOVE item, no modal), a Shift-tap lays a
# guide line along it — again on it takes it up — (a modal only while Shift is
# down), two lines crossing show as a dot, and the next cut on that mesh starts
# on them: on a crossing, a corner, else on a line (ot.py _take_pre_guides). Esc
# takes them up; a bake does too.

_EDGE_GUIDES = {'lines': [],     # [(mesh session_uid, A, B)] in that mesh's space: each runs on through both
                'points': [],    # [(mesh session_uid, P)] verts Shift-tapped, in that mesh's space
                'hover': None,   # ('EDGE', (Aw, Bw)) / ('VERT', Vw): what a Shift-tap would take now
                'hidden': False, # …behind the mesh (X-ray Snap's): dashed, faint white
                'start': None,   # Vw: where a cut pressed here starts on the lines (ot._guide_start_pick)
                'start_disc': None,   # …the guide dot round it: the face / side it goes on (ot._guide_spot)
                'region': 0,     # …the region it's lit in
                'cache': {},     # {session_uid: ot._snap_geo dict}
                'error': ''}
_EDGE_GUIDES_DRAW_HANDLES = []


def _boolworks_tool_active(context):
    '''The BoolWorks tool, any cutter shape: Object Mode or Edit Mode (Ryuu, 2026-11-08: "can you enable bool snap in
       edit too"; since 2026-11-12 no separate Edit Mode switch: Edit Mode's BoolWorks on / off alone).'''
    mode = context.mode
    if mode not in {'OBJECT', 'EDIT_MESH'}:
        return False
    try:
        tool = context.workspace.tools.from_space_view3d_mode(mode, create=False)
    except Exception:
        return False
    return tool is not None and tool.idname == 'meshworks.boolworks'


def _edge_snap_on(context):
    '''Guide Snap or X-ray Snap (under Bool Snap) with the BoolWorks tool.'''
    sc = context.scene
    return bool(sc is not None and getattr(sc, 'meshworks_boolsnap', False)
                and (getattr(sc, 'meshworks_edgesnap', False) or getattr(sc, 'meshworks_xraysnap', False))
                and _boolworks_tool_active(context))


def _cut_running(context):
    '''A cut is being drawn (the box cutter's modal is up). A cut that never
       handed the overlay back (it ended some odd way) leaves the flag up: that
       is put right here, or the hover and the Shift-tap stayed off.'''
    st = _BOOLSNAP_OVERLAY
    if not st['cutter_active']:
        return False
    if _boolsnap_modal_running(context, 'MESHWORKS_OT_box_cutter'):
        return True
    st['cutter_active'] = False
    return False


def _edge_guides_clear():
    st = _EDGE_GUIDES
    if st['lines'] or st['points'] or st['hover'] is not None or st['start'] is not None:
        st['lines'], st['points'], st['hover'], st['start'], st['start_disc'] = [], [], None, None, None
        _boolsnap_tag_redraw()


def _disc_key(disc):
    '''What the guide square shows: its plane and the way it's turned (a crossing's spot stays put while the mouse
       goes round it — the square turns, and must redraw).'''
    if disc is None:
        return None
    sq = disc['square']
    return disc['pick'], len(disc['dirs']), tuple(sq[0]), tuple(sq[1])


def _edge_hover_set(hover, region=None, start=None, hidden=False, disc=None):
    st = _EDGE_GUIDES
    key = region.as_pointer() if region is not None else 0
    pick, old = _disc_key(disc), _disc_key(st['start_disc'])
    if (hover == st['hover'] and start == st['start'] and key == st['region'] and hidden == st['hidden']
            and pick == old):
        return
    st['hover'], st['start'], st['region'], st['hidden'], st['start_disc'] = hover, start, key, hidden, disc
    _boolsnap_tag_redraw()


def _edge_guides_draw():
    context = bpy.context
    st = _EDGE_GUIDES
    if ((not st['lines'] and not st['points'] and st['hover'] is None and st['start'] is None)
            or not _edge_snap_on(context)):
        return
    # drawn all through a cut too (Ryuu, 2026-11-02: "if I create a grid of lines, I don't want them to
    # disappear"): every line stays till taken up. The hover and the start dot are the cut's own by then
    cutting = _cut_running(context)
    region = context.region
    if region is None:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    from .ot import _draw_wide, _edge_guides_world, _edge_guide_crossings, _edge_points_world
    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    try:
        # (the lock lit in this view — its own edge / corner, the white square: _topo_hover_draw — wins)
        locked = _TOPO_HOVER['hl'] is not None and _TOPO_HOVER['region'] == region.as_pointer()
        if st['hover'] is not None and region.as_pointer() == st['region'] and not cutting and not locked:
            from .ot import _XRAY_EDGE_COL, _draw_xray_edge
            col = _XRAY_EDGE_COL if st['hidden'] else (0.2, 0.95, 1.0, 0.9)
            if st['hover'][0] == 'EDGE':
                a, b = st['hover'][1]
                if st['hidden']:   # behind the mesh: dashed, a faint white (Ryuu: "kind of like a seam")
                    _draw_xray_edge(a, b)
                else:
                    _draw_wide('LINES', [tuple(a), tuple(b)], 3.0, col)
            else:   # a vert: the point a tap lays
                sh = gpu.shader.from_builtin('UNIFORM_COLOR')
                sh.bind()
                gpu.state.point_size_set(12.0)
                sh.uniform_float('color', col)
                batch_for_shader(sh, 'POINTS', {'pos': [tuple(st['hover'][1])]}).draw(sh)
                gpu.state.point_size_set(1.0)
        lines = _edge_guides_world(context) if st['lines'] else []
        pts = [tuple(p) for p in _edge_points_world(context)] if st['points'] else []
        rv3d = context.region_data
        reach = 2.5 * rv3d.view_distance if rv3d is not None else 10.0
        if lines:
            sd = st['start_disc'] if (st['start'] is not None and region.as_pointer() == st['region']
                                      and not cutting and not locked) else None
            tol_on = 1e-5 * max([abs(c) for a, b in lines for v in (a, b) for c in v] + [1.0])
            seg, lit = [], []
            for a, b in lines:
                d = b - a
                if d.length < 1e-12:
                    continue
                d.normalize()
                m = (a + b) * 0.5
                # far enough to run on over the other meshes in view (guides lead from one mesh to the next)
                ext = reach + ((m - rv3d.view_location).length if rv3d is not None else 0.0) + d.length
                # the lines lying on the face / side the guide dot picked, brighter (Ryuu, 2026-11-02:
                # "highlight the blue lines going in a direction")
                on = sd is not None and all(abs((v - sd['p']).dot(sd['normal'])) < tol_on for v in (a, b))
                (lit if on else seg).extend((tuple(m - d * ext), tuple(m + d * ext)))
            if seg:
                _draw_wide('LINES', seg, 1.5, (0.95, 0.35, 0.95, 0.8))
            if lit:
                _draw_wide('LINES', lit, 2.5, (1.0, 0.55, 1.0, 1.0))
        if lines or pts:
            scale = max([abs(c) for a, b in lines for v in (a, b) for c in v] + [1.0])
            # the crossings and the points tapped: where a cut can start
            xs = [tuple(x) for x in _edge_guide_crossings(lines, 2e-6 * scale)] + pts
            if xs:
                sh = gpu.shader.from_builtin('UNIFORM_COLOR')
                sh.bind()
                for px_, col in ((11.0, (1.0, 1.0, 1.0, 0.95)), (7.0, (1.0, 0.45, 1.0, 1.0))):
                    gpu.state.point_size_set(px_)
                    sh.uniform_float('color', col)
                    batch_for_shader(sh, 'POINTS', {'pos': xs}).draw(sh)
                gpu.state.point_size_set(1.0)   # no getter: 1 is Blender's default
        # (one dot: on the mesh with Topo Snap holding a corner / edge, its marker alone — Ryuu, 2026-11-02:
        # "when your blue line is overlapping the geo, you should basically make sure there's only one dot")
        if st['start'] is not None and region.as_pointer() == st['region'] and not cutting and not locked:
            if st['start_disc'] is not None:
                # the guide dot: the face (in the air, the side of the part) a press here goes on
                from .ot import _draw_lock_disc
                _draw_lock_disc(st['start_disc'])
            else:
                # where a cut pressed here starts: on the line / the crossing, a cyan dot in a white ring
                sh = gpu.shader.from_builtin('UNIFORM_COLOR')
                sh.bind()
                for px_, col in ((14.0, (1.0, 1.0, 1.0, 0.95)), (9.0, (0.2, 0.95, 1.0, 1.0))):
                    gpu.state.point_size_set(px_)
                    sh.uniform_float('color', col)
                    batch_for_shader(sh, 'POINTS', {'pos': [tuple(st['start'])]}).draw(sh)
                gpu.state.point_size_set(1.0)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


class MESHWORKS_OT_edge_hover(bpy.types.Operator):
    '''Guide Snap: light up the edge under the mouse'''
    bl_idname = 'meshworks.edge_hover'
    bl_label = 'Guide Snap Hover'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        # Also runs with Edge Snap just turned off, to clear what's lit.
        st = _EDGE_GUIDES
        return st['hover'] is not None or st['start'] is not None or _edge_snap_on(context)

    def invoke(self, context, event):
        st = _EDGE_GUIDES
        hover = start = disc = None
        hidden = False
        region = context.region
        if (region is not None and region.type == 'WINDOW'
                and not _cut_running(context) and _edge_snap_on(context)):
            from .ot import _edge_hover_pick, _guide_dot_on, _guide_spot, _guide_start_pick
            coord = (event.mouse_region_x, event.mouse_region_y)
            try:
                # where a cut pressed here starts on the lines (Ctrl's dots or not: the lines win)
                start = _guide_start_pick(context, coord)
                # …and the guide dot round it: the face (in the air, the side of the part) a press there goes on
                # — not under Ctrl (Ryuu: "when you hold control, I think those dots should kind of go away")
                gs = None if event.ctrl else _guide_spot(context, coord, start)
                if gs is not None and _guide_dot_on():
                    disc = {'p': gs['p'], 'rays': gs['rays'], 'dirs': [q[1] for q in gs['parts']],
                            'pick': gs['pick'], 'normal': gs['normal'], 'frames': gs['frames'],
                            'square': gs['square']}
                if not event.ctrl:   # Ctrl: the Bool Snap dots
                    pick = _edge_hover_pick(context, coord, st['cache'])
                    if pick is not None:
                        geom = pick[2].copy() if pick[1] == 'VERT' else (pick[2][0].copy(), pick[2][1].copy())
                        hover, hidden = (pick[1], geom), pick[3]
                st['error'] = ''
            except Exception as e:
                if str(e) != st['error']:   # once, not on every move
                    st['error'] = str(e)
                    print(F'MeshWorks: Guide Snap hover skipped: {e}')
        _edge_hover_set(hover, region, start, hidden, disc)
        return {'CANCELLED', 'PASS_THROUGH'}


class MESHWORKS_OT_edge_guide(bpy.types.Operator):
    '''Guide Snap: tap Shift over an edge for a guide line'''
    bl_idname = 'meshworks.edge_guide'
    bl_label = 'Guide Snap Line'
    bl_options = {'INTERNAL'}

    _TAP_PX = 10.0   # Shift's press -> release within this still counts as a tap (the cut's own _SHIFT_TAP_PX)

    # Up only while Shift is down: a modal left running would block autosave.

    @classmethod
    def poll(cls, context):
        return not _cut_running(context) and _edge_snap_on(context)

    def invoke(self, context, event):
        if getattr(event, 'is_repeat', False) or event.ctrl or event.alt or context.region is None:
            return {'CANCELLED', 'PASS_THROUGH'}
        self._key = event.type
        self._xy = (event.mouse_x, event.mouse_y)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        et, ev = event.type, event.value
        if et == self._key and ev == 'RELEASE':
            dx, dy = event.mouse_x - self._xy[0], event.mouse_y - self._xy[1]
            region = context.region
            if dx * dx + dy * dy <= self._TAP_PX * self._TAP_PX and region is not None and region.type == 'WINDOW':
                from .ot import _edge_guide_tap
                try:
                    if _edge_guide_tap(context, (event.mouse_x - region.x, event.mouse_y - region.y)):
                        _boolsnap_tag_redraw()
                except Exception as e:
                    print(F'MeshWorks: Guide Snap line skipped: {e}')
            return {'FINISHED', 'PASS_THROUGH'}
        if et == 'WINDOW_DEACTIVATE' or (ev == 'PRESS' and et not in {'LEFT_SHIFT', 'RIGHT_SHIFT'}):
            return {'CANCELLED', 'PASS_THROUGH'}   # a click or another key with Shift down: no tap
        return {'PASS_THROUGH'}


class MESHWORKS_OT_edge_guides_clear(bpy.types.Operator):
    '''Guide Snap: clear the guide lines'''
    bl_idname = 'meshworks.edge_guides_clear'
    bl_label = 'Clear Guide Lines'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return bool(_EDGE_GUIDES['lines'] or _EDGE_GUIDES['points']) and not _cut_running(context)

    def execute(self, context):
        _edge_guides_clear()
        return {'FINISHED'}


_SNAPS_KEPT = ('meshworks_boolsnap', 'meshworks_toposnap', 'meshworks_edgesnap', 'meshworks_xraysnap')
_APPLYING_SNAPS = [False]
_MENU_RESTORING = [False]   # Ctrl+Z / Ctrl+Shift+Z putting Shift+Q's settings back (_menu_undo_post)


def _keep_snaps(scene, context):
    '''Bool Snap's row as just set, kept in the preferences for every file and restart (Ryuu, 2026-11-04: "why is my
       Topo Snap turning itself off by default? ... If I turn it on, it should stay on" — a Scene setting lives in the
       file: each new file or restart came up with Bool Snap off, its default, and Topo Snap under it with it).'''
    if _APPLYING_SNAPS[0]:
        return
    import json
    from .qui import _prefs
    p = _prefs()
    if p is None:
        return
    try:
        setattr(p, 'snaps_kept', json.dumps({k: bool(getattr(scene, k)) for k in _SNAPS_KEPT}))
        context.preferences.is_dirty = True
    except Exception as e:
        print(F'MeshWorks: keeping the snap settings skipped: {e}')


# The rest of Shift+Q, kept in the preferences as it's set (Ryuu, 2026-11-09: "I want to set my Shift Q menu the way I
# want it, and then when I save preferences, it should persist when I open Blender again"): Save Preferences (Shift+Q's
# own button, Blender's, or its auto-save) takes them to the next restart. _BW_KEPT on every file MeshWorks opens, as
# Bool Snap's row; Bool AutoClean on a new file only, as Bool AutoShade (a saved file keeps its own: it shows or hides
# every cut's live clean). A new file takes Shift+Q as it comes for anything not kept yet (his "the initial settings
# ... Should be like this"; a startup file saved long ago had the N-gon).
_BW_KEPT = ('meshworks_boolworks_mode', 'meshworks_boolworks_shape',
            'meshworks_boolworks_shape_verts', 'meshworks_boolworks_angle_snap', 'meshworks_boolworks_wedge',
            'meshworks_knife_through', 'meshworks_bool_align', 'meshworks_bool_align_mode', 'meshworks_auto_ortho',
            'meshworks_booldepth', 'meshworks_booldepth_value',
            'meshworks_boolmeasure', 'meshworks_boolmeasure_lock', 'meshworks_boolmeasure_step')
_BW_KEPT_NEW = ('meshworks_autoclean', 'meshworks_boolmeasure_unit')   # (a saved file keeps its own units)


def _keep_bw(scene, context):
    '''Shift+Q as just set, into the preferences (the scene: self of an update).'''
    if _APPLYING_SNAPS[0]:
        return
    import json
    from .qui import _prefs
    p = _prefs()
    if p is None:
        return
    try:
        raw = json.dumps({k: getattr(scene, k) for k in _BW_KEPT + _BW_KEPT_NEW if hasattr(scene, k)}, sort_keys=True)
        if getattr(p, 'boolworks_kept', '') != raw:
            setattr(p, 'boolworks_kept', raw)
            context.preferences.is_dirty = True
    except Exception as e:
        print(F'MeshWorks: keeping the Shift+Q settings skipped: {e}')


def _keep_bw_update(self, context):
    _keep_bw(self, context)


def _boolmeasure_unit_update(scene, context):
    '''Bool Measure's cm / inch: the scene's own units (its N panel, Bool Depth, To Shape and the cutter's sizes all read
       them); picked by hand, the increment goes to that unit's own (10 cm, 1 inch).'''
    unit = getattr(scene, 'meshworks_boolmeasure_unit', 'SCENE')
    us = scene.unit_settings
    try:
        step = None
        if unit == 'CM':
            us.system = 'METRIC'
            us.length_unit = 'CENTIMETERS'
            step = 0.1
        elif unit == 'INCH':
            us.system = 'IMPERIAL'
            us.length_unit = 'INCHES'
            step = 0.0254
        if step is not None and not _APPLYING_SNAPS[0]:   # (not as a file opens: its increment kept)
            scene.meshworks_boolmeasure_step = step / (us.scale_length if us.scale_length > 0.0 else 1.0)
    except (AttributeError, TypeError, ValueError) as e:
        print(F'MeshWorks: Bool Measure units skipped: {e}')
    _keep_bw(scene, context)


def _apply_bw_kept():
    '''Shift+Q as kept (_keep_bw) on every scene of the open file; a new one (a restart, File > New) takes Shift+Q as it
       comes for anything not kept, Bool AutoClean too, and BoolWorks on or off as kept (_bw_tool_tick).'''
    import json
    from .qui import _prefs
    p = _prefs()
    raw = getattr(p, 'boolworks_kept', '') if p is not None else ''
    try:
        kept = json.loads(raw) if raw else {}
    except ValueError:
        kept = {}
    new = not bpy.data.filepath
    rna = bpy.types.Scene.bl_rna.properties
    _APPLYING_SNAPS[0] = True
    try:
        for sc in bpy.data.scenes:
            for k in _BW_KEPT + (_BW_KEPT_NEW if new else ()):
                if k in kept:
                    want = kept[k]
                elif new and k in rna:
                    want = rna[k].default
                else:
                    continue
                try:
                    if getattr(sc, k) != want:
                        setattr(sc, k, want)
                except (AttributeError, TypeError, ValueError):
                    pass   # (a value this version doesn't take)
    finally:
        _APPLYING_SNAPS[0] = False
    if new and not bpy.app.background:
        if not bpy.app.timers.is_registered(_bw_tool_tick):
            bpy.app.timers.register(_bw_tool_tick, first_interval=0.2)
        _BW_EDIT_PENDING[0] = True   # Edit Mode's at the first Edit Mode (Blender sets a mode's tool only in it)
        if not bpy.app.timers.is_registered(_bw_edit_tool_tick):
            bpy.app.timers.register(_bw_edit_tool_tick, first_interval=0.3)


def _bw_set_tool(mode, on):
    '''BoolWorks on (or off) as the active tool of `mode` ('OBJECT' / 'EDIT_MESH') in each window's 3D View, where that
       is the mode it's in. False where no window was in it.'''
    try:
        from bl_ui.space_toolsystem_common import ToolSelectPanelHelper
    except ImportError:
        return False
    done = False
    for win in bpy.context.window_manager.windows:
        area = next((a for a in win.screen.areas if a.type == 'VIEW_3D'), None)
        region = next((r for r in area.regions if r.type == 'WINDOW'), None) if area is not None else None
        if region is None:
            continue
        try:
            with bpy.context.temp_override(window=win, area=area, region=region):
                if bpy.context.mode != mode:
                    continue
                done = True
                tool = ToolSelectPanelHelper.tool_active_from_context(bpy.context)
                is_on = tool is not None and tool.idname == 'meshworks.boolworks'
                if on and not is_on:
                    bpy.ops.wm.tool_set_by_id(name='meshworks.boolworks', space_type='VIEW_3D')
                elif is_on and not on:
                    bpy.ops.wm.tool_set_by_id(name='builtin.select_box', space_type='VIEW_3D')
        except Exception as e:
            print(F'MeshWorks: BoolWorks on at start skipped: {e}')
    return done


def _bw_tool_tick():
    '''BoolWorks on (or off) in a new file's Object Mode, as kept (Ryuu, 2026-11-09: "Leave it on ... That should be the
       initial setup"): each window's 3D View.'''
    if bpy.data.filepath:
        return None   # (a file opened meanwhile keeps its own)
    from .qui import _prefs
    p = _prefs()
    _bw_set_tool('OBJECT', bool(getattr(p, 'boolworks_tool_on', True)) if p is not None else True)
    return None


_BW_EDIT_PENDING = [False]   # a new file: Edit Mode's BoolWorks on / off still to put as kept, at its first Edit Mode
_BW_EDIT_WANT = [None]       # Object Mode's BoolWorks switch: Edit Mode's on / off still to put, at its next Edit Mode
_BW_MSG_OWNER = object()


def _bw_edit_tool_tick():
    '''Edit Mode's BoolWorks on (or off) as kept, kept apart from Object Mode's (Ryuu, 2026-11-09: "keep it separately,
       because some people may want to have BoolWorks on in edit, not in object, and vice versa"): the first time a new
       file is in Edit Mode.'''
    if not _BW_EDIT_PENDING[0]:
        return None
    if bpy.data.filepath:
        _BW_EDIT_PENDING[0] = False   # (a file opened meanwhile keeps its own)
        return None
    from .qui import _prefs
    p = _prefs()
    on = bool(getattr(p, 'boolworks_tool_on_edit', False)) if p is not None else False
    if _bw_set_tool('EDIT_MESH', on):
        _BW_EDIT_PENDING[0] = False
    return None   # (not in Edit Mode yet: the next mode change tries again)


def _bw_edit_want(on):
    '''Edit Mode's BoolWorks to go on / off (None: nothing waiting) the next time Edit Mode is entered: Object Mode's
       switch sets both modes (Ryuu, 2026-11-12: "BoolWorks on, which is going to enable it both in edit and in object"),
       and Blender sets a mode's tool only while in it.'''
    _BW_EDIT_WANT[0] = None if on is None else bool(on)
    _BW_EDIT_PENDING[0] = False   # (the switch's choice over a new file's kept one)


def _bw_edit_want_tick():
    want = _BW_EDIT_WANT[0]
    if want is not None and _bw_set_tool('EDIT_MESH', want):
        _BW_EDIT_WANT[0] = None
    return None   # (not in Edit Mode yet: the next mode change tries again)


def _bw_mode_changed():
    if _BW_EDIT_PENDING[0] and not bpy.app.timers.is_registered(_bw_edit_tool_tick):
        bpy.app.timers.register(_bw_edit_tool_tick, first_interval=0.0)
    if _BW_EDIT_WANT[0] is not None and not bpy.app.timers.is_registered(_bw_edit_want_tick):
        bpy.app.timers.register(_bw_edit_want_tick, first_interval=0.0)


def _bw_watch_modes():
    bpy.msgbus.clear_by_owner(_BW_MSG_OWNER)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Object, 'mode'), owner=_BW_MSG_OWNER, args=(), notify=_bw_mode_changed)


def _autoshade_get(self):
    '''Scene.meshworks_autoshade: Bool AutoShade for new parts (nt.new_parts_on), the preferences' — every file shows
       the same, nothing switched as it opens. 2026-11-21: the scene's own, set as a file opened (on in one with any part
       on), and switching it switched every part with cuts in the scene; per object now (Ryuu: "This should be per
       object, mate"), Shift+Q's toggle sets the selected parts (nt.MESHWORKS_OT_autoshade_toggle).'''
    from . import nt as _nt
    return _nt.new_parts_on()


def _autoshade_set(self, value):
    from . import nt as _nt
    _nt.set_new_parts(value)


def _apply_snaps_kept():
    '''Bool Snap's row as last set (_keep_snaps), on every scene of the open file: a new file, a loaded one, after a
       restart.'''
    import json
    from .qui import _prefs
    p = _prefs()
    raw = getattr(p, 'snaps_kept', '') if p is not None else ''
    if not raw:
        return
    try:
        kept = json.loads(raw)
    except ValueError:
        return
    _APPLYING_SNAPS[0] = True
    try:
        for sc in bpy.data.scenes:
            for k in _SNAPS_KEPT:
                if k in kept and bool(getattr(sc, k, False)) != bool(kept[k]):
                    setattr(sc, k, bool(kept[k]))
    finally:
        _APPLYING_SNAPS[0] = False


def _edgesnap_update(self, context):
    # Edge Snap and X-ray Snap both off: the lines and the lit edge go. Not as Ctrl+Z puts Shift+Q back (2026-11-22:
    # Guide Snap put back off while Xray Snap was still the undo's off wiped the guide lines; an undo leaves them)
    sc = context.scene
    if not _MENU_RESTORING[0] and not (getattr(sc, 'meshworks_edgesnap', False)
                                       or getattr(sc, 'meshworks_xraysnap', False)):
        _edge_guides_clear()
    _keep_snaps(self, context)


def _autoclean_update(self, context):
    # On: every boolean target in this scene (self) gets the live steps, shown. Off: hidden.
    from .ot import _autoclean_sync
    _autoclean_sync(self)
    _keep_bw(self, context)


def _boolsnap_update(self, context):
    # On: the dots come with the next Ctrl press. Off: drop any showing now (Edge Snap's lines too); not as Ctrl+Z puts
    # Shift+Q back, as _edgesnap_update
    if not _MENU_RESTORING[0] and not getattr(context.scene, 'meshworks_boolsnap', False):
        _boolsnap_clear()
        _edge_guides_clear()
    _keep_snaps(self, context)


# Shift+Q's settings stay as last set through Ctrl+Z (Ryuu, 2026-11-22: "Control Z should not affect menus, should only
# affect whatever I've done in terms of topology"). 2026-11-22: each row was the scene's own setting, so a click was an
# undo step of its own (a Ctrl+Z right after it took the click back, not the cut) and Ctrl+Z, Ctrl+Shift+Z and Undo
# History put older values back. The menu draws them through WindowManager twins now (Blender pushes no undo step for a
# WindowManager setting) and an undo / redo puts every scene's back as they were before it. Bool AutoClean and Bool
# AutoShade stay out: they change the parts, so Ctrl+Z takes them back with the parts.
_MENU_KEPT = ('meshworks_boolworks_mode', 'meshworks_boolworks_shape', 'meshworks_boolworks_shape_verts',
              'meshworks_boolworks_angle_snap', 'meshworks_boolworks_wedge', 'meshworks_knife_through',
              'meshworks_bool_align', 'meshworks_bool_align_mode', 'meshworks_auto_ortho',
              'meshworks_boolsnap', 'meshworks_toposnap', 'meshworks_edgesnap', 'meshworks_xraysnap',
              'meshworks_boolmeasure', 'meshworks_boolmeasure_lock', 'meshworks_boolmeasure_unit',
              'meshworks_boolmeasure_step', 'meshworks_booldepth', 'meshworks_booldepth_value')
# (mode, shape and cm / inch are Shift+Q's own buttons, operators with no undo step)
_MENU_TWINS = tuple(k for k in _MENU_KEPT
                    if k not in ('meshworks_boolworks_mode', 'meshworks_boolworks_shape', 'meshworks_boolmeasure_unit'))
# Every other menu's the same way (Ryuu, 2026-11-22: "ya bro all menus ... ctrl z should be for mesh and modeling"):
# Q > Settings' Sort Modifiers and the Alt+A pie's Preserve Walls (rows: twins too; 2026-11-22: a click on Sort
# Modifiers was an undo step, and Ctrl+Z put both back), the Alt+X bar's kept choices and its fold (set in its pick, no
# step: Ctrl+Z put the older ones back), Q > TopoGlide (an operator, no step: put back by a Ctrl+Z across Tab)
_MENU_TWINS += ('meshworks_auto_sort', 'meshworks_flatten_preserve_walls')
_MENU_KEPT += ('meshworks_auto_sort', 'meshworks_flatten_preserve_walls', 'meshworks_mirror_type',
               'meshworks_mirror_pivot', 'meshworks_mirror_orient', 'meshworks_mirror_bisect', 'meshworks_mirror_decal',
               'meshworks_mirror_bar_folded', 'meshworks_topoglide')
# (the Tab pie's Auto-Merge needs nothing: an operator with no step, and Blender keeps a scene's tool settings through
# an undo)
_MENU_UNDO = {}   # scene session_uid -> its menu settings as an undo / redo starts
# The Tab pie's Origin Gizmo and Show Wireframe and the Modifiers panel's Toggle Stack the same way (2026-11-22: Origin
# Gizmo's click was an undo step, so the next Ctrl+Z took the click back; Show Wireframe and Toggle Stack, set with no
# step, went back with any Ctrl+Z / Ctrl+Shift+Z that read the object back). Each click notes what it set (_menu_keep);
# an undo / redo puts a noted value back while nothing else changed it since (a tool's change, or one made in the
# Properties, undoes as before).
_MENU_FLAGS = {}   # (object session_uid, modifier name or '') -> {setting: value as clicked}


def _menu_keep(data, **values):
    '''A click on Origin Gizmo / Show Wireframe (data: the object) or Toggle Stack (each modifier): what it set, kept
       through Ctrl+Z / Ctrl+Shift+Z (_menu_undo_pre / _post).'''
    try:
        ob = data.id_data
        key = (ob.session_uid, '' if data == ob else data.name)
    except (AttributeError, ReferenceError):
        return
    _MENU_FLAGS.setdefault(key, {}).update(values)


def _menu_flag_data(objs, key):
    '''What a noted click is on (the object or its modifier), when it's here and local; objs: session_uid -> object.'''
    ob = objs.get(key[0])
    if ob is None or ob.library is not None:
        return None
    return ob.modifiers.get(key[1]) if key[1] else ob


def _menu_editable(sc):
    '''A scene whose Shift+Q settings can be set here: not linked, not a library override (its row was greyed out).'''
    return sc is not None and sc.library is None and getattr(sc, 'override_library', None) is None


def _menu_twin(key):
    '''WindowManager.<key>: Shift+Q's row for the scene setting of that name (its name, description, range, unit,
       items), reading and writing the window's scene; the scene's update runs as before.'''
    rp = bpy.types.Scene.bl_rna.properties[key]
    common = dict(name=rp.name, description=rp.description)
    if rp.type == 'ENUM':
        items = [(i.identifier, i.name, i.description, i.icon, i.value) for i in rp.enum_items]
        to_int = {i[0]: i[4] for i in items}
        to_id = {i[4]: i[0] for i in items}

        def get_enum(_wm):
            sc = getattr(bpy.context, 'scene', None)   # (a restricted context, as at register, has none)
            return to_int.get(getattr(sc, key) if sc is not None else rp.default, 0)

        def set_enum(_wm, value):
            sc = getattr(bpy.context, 'scene', None)
            if _menu_editable(sc) and value in to_id:
                setattr(sc, key, to_id[value])
        return props.EnumProperty(items=items, default=rp.default, get=get_enum, set=set_enum, **common)

    def get(_wm):
        sc = getattr(bpy.context, 'scene', None)
        return getattr(sc, key) if sc is not None else rp.default

    def set_(_wm, value):
        sc = getattr(bpy.context, 'scene', None)
        if _menu_editable(sc):
            setattr(sc, key, value)
    if rp.type == 'BOOLEAN':
        return props.BoolProperty(default=rp.default, get=get, set=set_, **common)
    rng = dict(min=rp.hard_min, max=rp.hard_max, soft_min=rp.soft_min, soft_max=rp.soft_max)
    if rp.type == 'INT':
        return props.IntProperty(default=rp.default, step=int(rp.step), get=get, set=set_, **rng, **common)
    # (no subtype read off a float with a unit: Blender warns "matches no enum" in the console; those have none)
    return props.FloatProperty(default=rp.default, step=int(round(rp.step)), precision=rp.precision, unit=rp.unit,
                               get=get, set=set_, **rng, **common)


@persistent
def _menu_undo_pre(*_):
    '''An undo, redo or Undo History jump about to run: every scene's menu settings noted; a noted click
       (_menu_keep) on something changed since by anything else, no longer kept.'''
    _MENU_UNDO.clear()
    for sc in bpy.data.scenes:
        if not _menu_editable(sc):
            continue
        try:
            _MENU_UNDO[sc.session_uid] = {k: getattr(sc, k) for k in _MENU_KEPT if hasattr(sc, k)}
        except Exception as e:
            print(F'MeshWorks: Shift+Q settings not noted for {sc.name}: {e}')
    if _MENU_FLAGS:
        objs = {o.session_uid: o for o in bpy.data.objects}
        for key in list(_MENU_FLAGS):
            d = _menu_flag_data(objs, key)
            if d is None:
                continue   # (not here now: an undo / redo may bring it back)
            vals = _MENU_FLAGS[key]
            for k in [k for k, v in vals.items() if getattr(d, k, v) != v]:
                del vals[k]
            if not vals:
                del _MENU_FLAGS[key]


@persistent
def _menu_undo_post(*_):
    '''The undo / redo done: each scene's menu settings as they were before it. Values only — a changed one written
       with that scene as the context's, its update run with the keeping held (the preferences hold them already) and
       the guide lines left as they are. cm / inch: a changed pick puts its units back through its update; the units
       themselves are the scene's, so a change made by hand (Scene Properties, To Shape) undoes and redoes as before.
       The noted clicks (_menu_keep) put back too; Sort Modifiers' counts taken again where the step had it off.'''
    noted = dict(_MENU_UNDO)
    _MENU_UNDO.clear()
    # Sort Modifiers: a stack read back from a step stored with it off is no modifier added — its counts taken again, so
    # nothing sorts it (2026-11-22: kept through Ctrl+Z, Sort Modifiers turned on after modifiers added by hand sorted
    # them at the next Ctrl+Shift+Z, outside any step). A step stored with it on is left as before: its sort after an
    # Add Modifier runs after the step is stored, so a redo sorts it again. (Read before the settings go back below.)
    try:
        from .ot import _closing_bevel
        for s in bpy.data.scenes:
            if getattr(s, 'meshworks_auto_sort', True):
                continue
            for o in s.objects:
                if o.type == 'MESH':
                    _mod_counts[o.session_uid] = (len(o.modifiers), sum(1 for m in o.modifiers if _closing_bevel(m)))
    except Exception as e:
        print(F'MeshWorks: modifier counts not taken again after the undo: {e}')
    if _MENU_FLAGS:
        objs = {o.session_uid: o for o in bpy.data.objects}
        for key, vals in list(_MENU_FLAGS.items()):
            d = _menu_flag_data(objs, key)
            if d is None:
                continue
            for k, v in vals.items():
                try:
                    if getattr(d, k) != v:
                        setattr(d, k, v)
                except (AttributeError, TypeError, ReferenceError) as e:
                    print(F'MeshWorks: {k} not put back on {d.name}: {e}')
    if not noted:
        return
    _APPLYING_SNAPS[0] = _MENU_RESTORING[0] = True
    try:
        for sc in bpy.data.scenes:
            vals = noted.get(sc.session_uid) if _menu_editable(sc) else None
            if vals is None:
                continue
            try:
                # (2026-11-22: under the window's scene, a second scene's cm / inch put back reset the window scene's
                # length and mass units — Blender's unit system update writes the context's scene)
                with bpy.context.temp_override(scene=sc):
                    for k, v in vals.items():
                        try:
                            if getattr(sc, k) != v:
                                setattr(sc, k, v)
                        except (AttributeError, TypeError, ValueError) as e:
                            print(F'MeshWorks: Shift+Q {k} not put back on {sc.name}: {e}')
            except Exception as e:
                print(F'MeshWorks: Shift+Q settings not put back on {sc.name}: {e}')
    finally:
        _APPLYING_SNAPS[0] = _MENU_RESTORING[0] = False


_FRAME_NT = []   # (nt, for _on_frame_change)


@persistent
def _on_frame_change(scene, depsgraph=None):
    '''A new frame can move or deform the meshes the cached Bool Snap mesh and
       the lit Topo hover were read off, and depsgraph_update_post doesn't run
       for it. A render's own frames (its depsgraph, on the render thread
       during F12) leave the viewport's meshes as they were.'''
    if getattr(depsgraph, 'mode', None) == 'RENDER':
        return
    _boolsnap_bm_drop()
    if _TOPO_HOVER['hl'] is not None:
        _topo_hover_set(None)
    # Bool AutoShade: a part's animated modifier values its twin has no driver for yet (keys added since the last
    # MeshWorks tool) written into the twin before the frame is drawn — 2026-11-25: none were, the twin kept the values
    # of its last look and the bevels shaded in streaks on every other frame. Nothing for a scene with no such part
    # (nt kept from the first frame: no import at every frame change).
    if not _FRAME_NT:
        from . import nt as _nt
        _FRAME_NT.append(_nt)
    if _FRAME_NT[0]._ANIM_PARTS:
        try:
            _FRAME_NT[0].follow_frame()
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade animated values skipped: {e}')


@persistent
def _on_depsgraph_update(scene, depsgraph):
    '''Auto-sort a mesh's modifier stack whenever a modifier gets added
       (Settings → Sort Modifiers), and when a closing bevel (a Half Bevel)
       is taken off, so its cuts merge into the level before. Also runs on
       cutters — _sort_modifiers keeps a cutter's MW Cutter Bevel above its
       nested booleans.'''
    global _sorting
    if getattr(depsgraph, 'mode', None) == 'RENDER':
        return   # a render's own depsgraph: never touch the cache or sort stacks from it
    if _BOOLSNAP_BUILDING[0]:
        # the Bool Snap mesh's own build (its bevels hidden a moment, _boolsnap_bmesh): nothing changed — Blender
        # reports the mesh moved, and the exact lineup it set off touched the cutters, which dropped the cache at
        # the next mouse move: every move evaluated the cuts twice again (Ryuu, 2026-11-03: "the viewport slows
        # down ... zoomed in ... only when the bullsnap is on")
        return
    if not _BOOLSNAP_KEEP[0] and any((getattr(u, 'is_updated_geometry', False)
                                      or getattr(u, 'is_updated_transform', False))
                                     and isinstance(u.id, (bpy.types.Object, bpy.types.Mesh)) for u in depsgraph.updates):
        _boolsnap_bm_drop()   # meshes may have changed under the cached BoolSnap dots (shading alone can't)
    _queue_solid_rescue()
    _queue_fill_tidy(depsgraph)
    try:
        _queue_corner_slots(depsgraph)   # MW Clean Corners' slots after an attribute change — from a timer
    except Exception as e:
        print(F'MeshWorks: MW Clean Corners check skipped: {e}')
    try:
        _queue_open_check(depsgraph)   # a part's mesh gone open under a Manifold cut — from a timer
    except Exception as e:
        print(F'MeshWorks: the open-mesh check skipped: {e}')
    try:
        # Bool AutoShade (nt.py): the objects with the transfer that changed, a mesh that got a cut — from a timer
        from . import nt as _nt
        _nt.note_updates(scene, depsgraph)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade update skipped: {e}')
    moved = []
    for u in depsgraph.updates:
        if getattr(u, 'is_updated_transform', False) and isinstance(u.id, bpy.types.Object):
            moved.append(u.id.original)
            _EXACT_MOVED.add(moved[-1].session_uid)
    if moved and _EXACT_LIVE[0] and not _exact_live_blocked():
        # Now, before this step is drawn: Blender evaluates again what this changes
        try:
            from .ot import _exact_lineup_live
            _exact_lineup_live(moved)
        except Exception as e:
            print(F'MeshWorks: exact cutters during a move skipped: {e}')
    try:
        # a part's fixed array steps after Blender's own Apply (Ctrl+A), before it's drawn — and the timer pass
        from .ot import _steps_watch_updates
        if _steps_watch_updates(depsgraph):
            _queue_exact_lineup()
    except Exception as e:
        print(F'MeshWorks: array steps after an Apply skipped: {e}')
    if _EXACT_MOVED:
        _queue_exact_lineup()   # and once it's done (a cutter's own cutters, one that moved itself)
    if _sorting:
        return
    # The baseline is kept even with sorting off: else turning it back on
    # re-sorted a stack nothing was added to at its next update.
    sort_on = getattr(scene, 'meshworks_auto_sort', True)

    from . ot import _sort_modifiers, _enforce_tail_order, _closing_bevel, _merge_levels
    from . nt import is_twin

    for update in depsgraph.updates:
        obj = update.id
        if not isinstance(obj, bpy.types.Object):
            continue
        if obj.type != 'MESH':
            continue
        orig = obj.original
        if is_twin(orig):
            # Bool AutoShade's twin: its stack is its part's, copied in the part's order (nt._sync_twin) — 2026-11-24:
            # sorted here as a part, its Solidify went under its Array (no booleans on it), a merge gave it an MW Half
            # Guard and its Half Bevel face strength None
            continue
        # session_uid, not the name: names get reused (every cut's
        # 'MW LiveCutter') and renamed (→ 'MW Cutter'), which made the count
        # baseline belong to the wrong object.
        key = orig.session_uid
        current = len(orig.modifiers)
        closers = sum(1 for m in orig.modifiers if _closing_bevel(m))
        prev = _mod_counts.get(key)
        _mod_counts[key] = (current, closers)
        if not sort_on or prev is None or orig.library is not None:
            continue
        merged = closers < prev[1]
        if current > prev[0] or merged:
            _sorting = True
            try:
                if merged:
                    _merge_levels(orig)
                else:
                    _sort_modifiers(orig)
                    _enforce_tail_order(orig)
                _mod_counts[key] = (len(orig.modifiers),
                                    sum(1 for m in orig.modifiers if _closing_bevel(m)))
            finally:
                _sorting = False


# ─── Solid meshes out of MW Cutters ──────────────────────────────────────────
# A mesh added while MW Cutters was the active collection lands in it. A solid
# one no boolean uses isn't a cutter (cutters show as wire / bounds, so an
# orphaned cutter stays put): it goes back to its scene's first collection in
# use — shown and local, else the scene's own collection — which becomes the
# active one, so the next mesh lands there too. Noticed from a timer — not inside
# the depsgraph handler that notices it — which moves only the active
# collection; the mesh itself is moved by the next MeshWorks tool, in its undo
# step (_rescue_strays, from nt.settle): 2026-11-21, linked into an older
# collection from the timer, an undo kept that collection and freed the mesh,
# and the next undo crashed.

_RESCUE_QUEUED = [False]
_RESCUE_SEEN = set()   # session_uids of solid-shown meshes in MW Cutters found to be real cutters
_STRAYS = set()        # session_uids of the ones found not to be: moved by the next MeshWorks tool


def _cutters_colls():
    '''Every MW Cutters of this file's own: a copied scene's 'MW Cutters.001' too (ot._is_cutters_coll) — 2026-12-05:
       a mesh added into a copied scene's was left there. A linked one is its library's.'''
    from .ot import _is_cutters_coll
    return [c for c in bpy.data.collections
            if _is_cutters_coll(c) and c.library is None and c.override_library is None]


def _queue_solid_rescue():
    if _RESCUE_QUEUED[0]:
        return
    # Only meshes not checked yet: a real cutter shown solid would otherwise
    # queue a full-scene _is_cutter scan after every depsgraph update.
    if any(o.type == 'MESH' and o.display_type in {'SOLID', 'TEXTURED'} and o.session_uid not in _RESCUE_SEEN
           and o.session_uid not in _STRAYS for cutters in _cutters_colls() for o in cutters.objects):
        _RESCUE_QUEUED[0] = True
        bpy.app.timers.register(_rescue_solid_meshes, first_interval=0.0)


def _rescue_home(vl, cutters):
    '''The layer collection a stray goes to: the first top-level one in use,
       shown and local (a hidden one would swallow it, a linked one refuses
       it), never an MW Cutters — else the scene's own collection, which always
       takes it.'''
    from .ot import _is_cutters_coll
    for lc in vl.layer_collection.children:
        c = lc.collection
        if (c != cutters and not _is_cutters_coll(c) and not lc.exclude and not lc.hide_viewport
                and not c.hide_viewport and c.library is None and c.override_library is None):
            return lc
    return vl.layer_collection


def _stray_layer(o, cutters):
    '''(view layer, its layer collection o goes to) for a stray in MW Cutters alone — None in no scene.'''
    scene = next(iter(o.users_scene), None)
    if scene is None:
        return None
    win = next((w for w in bpy.context.window_manager.windows if w.scene == scene), None)
    vl = win.view_layer if win is not None else scene.view_layers[0]
    return vl, _rescue_home(vl, cutters)


def _rescue_solid_meshes():
    '''The timer: each solid mesh in an MW Cutters (_cutters_colls) no boolean uses noted for the next MeshWorks tool
       (_rescue_strays), the active collection moved off MW Cutters at once (a value: the next mesh lands at home).'''
    _RESCUE_QUEUED[0] = False
    from .ot import _is_cutter, _is_cutters_coll
    for cutters in _cutters_colls():
        for o in list(cutters.objects):
            if (o.type != 'MESH' or o.display_type not in {'SOLID', 'TEXTURED'} or o.session_uid in _RESCUE_SEEN
                    or o.session_uid in _STRAYS):
                continue
            if _is_cutter(o):
                _RESCUE_SEEN.add(o.session_uid)
                continue
            _STRAYS.add(o.session_uid)
            got = (None if any(not _is_cutters_coll(c) for c in o.users_collection)
                   else _stray_layer(o, cutters))
            if got is not None and got[0].active_layer_collection.collection == cutters:
                got[0].active_layer_collection = got[1]
    return None


def _rescue_strays():
    '''From a MeshWorks tool (nt.settle's last step), in its undo step: each stray the timer noted out of MW Cutters
       (_cutters_colls), into its scene's first collection in use when it's in none else (in no scene: left be rather
       than lost).'''
    if not _STRAYS:
        return
    from .ot import _is_cutter, _is_cutters_coll
    todo = set(_STRAYS)
    _STRAYS.clear()
    for cutters in _cutters_colls():
        for o in list(cutters.objects):
            if o.session_uid not in todo or o.type != 'MESH' or o.display_type not in {'SOLID', 'TEXTURED'}:
                continue
            if _is_cutter(o):
                _RESCUE_SEEN.add(o.session_uid)
                continue
            if not any(not _is_cutters_coll(c) for c in o.users_collection):
                got = _stray_layer(o, cutters)
                if got is None:
                    continue
                vl, home_lc = got
                try:
                    home_lc.collection.objects.link(o)
                except RuntimeError:
                    home_lc = vl.layer_collection
                    home_lc.collection.objects.link(o)
                if vl.active_layer_collection.collection == cutters:
                    vl.active_layer_collection = home_lc
            cutters.objects.unlink(o)


# ─── Fills after a delete ────────────────────────────────────────────────────
# A fill cutter deleted leaves its MW Fill empty on the hole's cutter; a hole's
# cutter deleted leaves its fill with nothing to fill (ot._fill_tidy). Noticed
# here, tidied from a timer — not inside the depsgraph handler that sees it.

_FILL_TIDY_QUEUED = [False]
# (session_uid, modifier name) of the booleans seen without a cutter: a hole's cutter deleted shows only
# there (its fill, hidden with nothing using it, is no longer evaluated), and only once is news
_FILL_EMPTY_SEEN = set()


def _queue_fill_tidy(depsgraph):
    if _FILL_TIDY_QUEUED[0]:
        return
    from .ot import _fill_tidy_due, _inset_tidy_due
    for u in depsgraph.updates:
        o = u.id
        if not isinstance(o, bpy.types.Object) or o.type != 'MESH':
            continue
        o = o.original
        due = _fill_tidy_due(o) or _inset_tidy_due(o)
        for m in o.modifiers:
            if m.type != 'BOOLEAN' or getattr(m, 'operand_type', 'OBJECT') != 'OBJECT':
                continue
            key = (o.session_uid, m.name)
            if m.object is not None:
                _FILL_EMPTY_SEEN.discard(key)   # back (undo): its next delete is news again
            elif key not in _FILL_EMPTY_SEEN:
                _FILL_EMPTY_SEEN.add(key)
                due = True
        if due:
            _FILL_TIDY_QUEUED[0] = True
            bpy.app.timers.register(_fill_tidy_tick, first_interval=0.0)
            return


def _fill_tidy_tick():
    _FILL_TIDY_QUEUED[0] = False
    try:
        from .ot import _fill_tidy, _inset_tidy
        _fill_tidy()
        _inset_tidy()   # the inset's helper, orphaned by a cutter or target delete, goes too
    except Exception as e:
        print(F'MeshWorks: fill tidy skipped: {e}')
    return None


# ─── MW Clean Corners' slots after an attribute change ───────────────────────
# MW Clean Corners puts back only the attributes listed into its slots
# (ot._set_corner_inputs), listed when MeshWorks sets the step up — 2026-11-20:
# a vertex group, colour or UV map added or renamed after a cut came out
# averaged with blank copies round it (weights of 1.0 as 0.5 / 0.33, colours
# black) until the next cut or Apply, and Blender's own Apply baked that in.
# Each mesh with the step an update touches (a cutter's change updates its
# targets too): the slots its attributes ask for (corners.slot_values) against
# the last ones seen; a change listed from a timer — not inside the depsgraph
# handler that notices it. Undo / redo: _on_knife_lock_resync.

_CORNER_QUEUED = [False]
_CORNER_SEEN = {}     # session_uid: the slots that mesh's attributes asked for when last looked at
_CORNER_DUE = set()   # session_uids of the meshes to list again


def _corner_steps(obj):
    return [m for m in obj.modifiers
            if m.type == 'NODES' and m.node_group is not None and 'mw_corners_version' in m.node_group]


def _queue_corner_slots(depsgraph):
    from . import corners
    from .ot import _corner_attrs
    for u in depsgraph.updates:
        o = u.id
        if not isinstance(o, bpy.types.Object) or o.type != 'MESH':
            continue
        o = o.original
        if o.library is not None or not _corner_steps(o):
            continue
        want = tuple(corners.slot_values(_corner_attrs(o)).values())
        if _CORNER_SEEN.get(o.session_uid) != want:
            _CORNER_SEEN[o.session_uid] = want
            _CORNER_DUE.add(o.session_uid)
    if _CORNER_DUE and not _CORNER_QUEUED[0]:
        _CORNER_QUEUED[0] = True
        bpy.app.timers.register(_corner_slots_tick, first_interval=0.0)


def _corner_slots_tick():
    _CORNER_QUEUED[0] = False
    due = set(_CORNER_DUE)
    _CORNER_DUE.clear()
    from .ot import _set_corner_inputs
    for o in bpy.data.objects:
        if o.session_uid not in due or o.type != 'MESH' or o.library is not None:
            continue
        try:
            for m in _corner_steps(o):
                _set_corner_inputs(m, o)   # (writes only what differs)
        except Exception as e:
            print(F'MeshWorks: MW Clean Corners slots on {o.name} skipped: {e}')
    return None


# ─── Off Manifold when a part's mesh goes open ───────────────────────────────
# Manifold shows nothing at all of an open mesh (Ryuu, 2026-11-29: Shift+D of a face on Cube.002, "the mesh went
# completely transparent. And if I go to object view, it disappears"). The solver policy (ot._apply_solver_policy)
# ran at MeshWorks' own tools only; now also when a part's mesh changes its count of points / edges / faces (an Edit
# Mode Shift+D or delete, Ctrl+J, Tab out), and once for a part first seen showing nothing (a file saved that way):
# each MW boolean taken off Manifold where its input or a cutter is open — never put back on (the next MeshWorks tool
# does that). A move never changes the counts: nothing looked at — but for a Manifold cut whose cutter is mirrored
# against its part (Blender's own Ctrl+M or S X -1 on a cutter, or on a part whose cutters stay: Manifold takes it
# inside-out, the cut filled in — 2026-12-05), whatever the counts (ot._manifold_mirrored). From a timer, never inside
# the depsgraph handler that notices it.

_OPEN_QUEUED = [False]
_OPEN_SEEN = {}   # session_uid: that part's mesh's (points, edges, faces) when last looked at
_OPEN_DUE = {}    # session_uid: name, of the parts to look at


def _queue_open_check(depsgraph):
    from .ot import _MW_BOOL_NAMES
    from . import nt as _nt
    for u in depsgraph.updates:
        if not getattr(u, 'is_updated_geometry', False):
            continue
        o = u.id
        if not isinstance(o, bpy.types.Object) or o.type != 'MESH':
            continue
        o = o.original
        if o.library is not None or _nt.is_twin(o):
            continue   # (a twin's stack is its part's: nt._sync_twin)
        if any(m.type == 'BOOLEAN' and m.solver == 'MANIFOLD' and m.name.startswith(_MW_BOOL_NAMES)
               for m in o.modifiers):
            _OPEN_DUE[o.session_uid] = o.name
    if _OPEN_DUE and not _OPEN_QUEUED[0]:
        _OPEN_QUEUED[0] = True
        bpy.app.timers.register(_open_check_tick, first_interval=0.0)


def _open_check_tick():
    _OPEN_QUEUED[0] = False
    due = dict(_OPEN_DUE)
    _OPEN_DUE.clear()
    from .ot import _apply_solver_policy, _manifold_mirrored
    ctx = bpy.context
    for uid, name in due.items():
        o = bpy.data.objects.get(name)
        if o is None or o.session_uid != uid or o.type != 'MESH':
            continue   # (renamed or gone since: its next change queues it again)
        try:
            me = o.data
            if me.is_editmode:
                bm = bmesh.from_edit_mesh(me)
                counts = (len(bm.verts), len(bm.edges), len(bm.faces))
            else:
                counts = (len(me.vertices), len(me.edges), len(me.polygons))
            seen = _OPEN_SEEN.get(uid)
            _OPEN_SEEN[uid] = counts
            # (a cutter mirrored against it: looked at whatever the counts)
            if not _manifold_mirrored(o, ctx.evaluated_depsgraph_get()):
                if seen == counts:
                    continue
                if seen is None and len(o.evaluated_get(ctx.evaluated_depsgraph_get()).data.polygons):
                    continue   # (first seen showing something: as the last MeshWorks tool left it)
            _apply_solver_policy(ctx, o, exact_only=True)
        except Exception as e:
            print(F'MeshWorks: the open-mesh check on {name} skipped: {e}')
    return None


# ─── Exact cutters after a move ──────────────────────────────────────────────
# A move can round what the boolean adds to an exact cutter another way (about
# one move in 7: a face that sat level ends a float step off); ot's
# _exact_lineup_all puts it back. Queued by any object's transform update (the
# ones that moved collected), run once the move is done — not while G / R / S,
# a gizmo drag, a Shift+D / Alt+D drag or a MeshWorks tool is still going, nor
# during playback or a render; a MeshWorks tool starting runs a waiting one
# first (ot._exact_lineup_now). From a timer, never inside the depsgraph
# handler that notices it. Undo / redo, a file loaded or appended, the add-on
# enabled: everything — after the file's first evaluation, when the matrices
# are real (read straight after a load they're all the identity: review 8).

_EXACT_QUEUED = [False]
_EXACT_ALL = [False]
_EXACT_MOVED = set()   # session_uids of the objects that moved since the last pass
# Every step of a move too (ot._exact_lineup_live, from both depsgraph
# handlers): else the mesh flickers with strips and red faces while it's
# dragged (Ryuu, 2026-10-30). Tests switch it off for their control.
_EXACT_LIVE = [True]


def _exact_live_blocked():
    '''No line-up during the steps of playback, nor while a MeshWorks tool runs
       (it sets its cutters itself): the pass after does it.'''
    for win in bpy.context.window_manager.windows:
        scr = win.screen
        if scr is not None and scr.is_animation_playing:
            return True
        for op in getattr(win, 'modal_operators', ()):
            idn = getattr(op, 'bl_idname', '') or ''
            # (Q > Duplicate's Move, Blender's own in a macro: lined up live as a plain G)
            if idn.startswith('MESHWORKS_OT_') and idn not in ('MESHWORKS_OT_boolsnap_overlay',
                                                               'MESHWORKS_OT_duplicate_move'):
                return True
    return False


@persistent
def _on_depsgraph_pre(scene, depsgraph=None):
    '''Before an update: the selected targets that moved (a drag's step) get
       their exact cutters put back from their own matrices, so the update
       evaluates them right the first time (ot._exact_lineup_live, basis).'''
    if getattr(depsgraph, 'mode', None) == 'RENDER' or not _EXACT_LIVE[0]:
        return
    try:
        vl = getattr(depsgraph, 'view_layer', None) or bpy.context.view_layer
        # (an object just removed can still sit in the selection here as None)
        sel = [o for o in vl.objects.selected if o is not None and o.type == 'MESH' and o.parent is None]
        if not sel or _exact_live_blocked():
            return
        from .ot import _exact_lineup_live
        _exact_lineup_live(sel, basis=True)
    except Exception as e:
        print(F'MeshWorks: exact cutters before an update skipped: {e}')
_EXACT_MOVE_MACROS = {'OBJECT_OT_duplicate_move', 'OBJECT_OT_duplicate_move_linked', 'OBJECT_OT_transform_axis_target'}


def _queue_exact_lineup(everything=False):
    if everything:
        _EXACT_ALL[0] = True
    if _EXACT_QUEUED[0]:
        return
    _EXACT_QUEUED[0] = True
    bpy.app.timers.register(_exact_lineup_tick, first_interval=0.1)


def _exact_busy():
    for win in bpy.context.window_manager.windows:
        scr = win.screen
        if scr is not None and scr.is_animation_playing:
            return True
        for op in getattr(win, 'modal_operators', ()):
            idn = getattr(op, 'bl_idname', '') or ''
            if idn.startswith(('TRANSFORM_OT_', 'GIZMOGROUP_OT_')) or idn in _EXACT_MOVE_MACROS:
                return True
            if idn.startswith('MESHWORKS_OT_') and idn != 'MESHWORKS_OT_boolsnap_overlay':
                return True
    return bpy.app.is_job_running('RENDER')


def _exact_run():
    moved = None if _EXACT_ALL[0] else set(_EXACT_MOVED)
    _EXACT_MOVED.clear()
    _EXACT_ALL[0] = False
    _EXACT_QUEUED[0] = False
    if moved is None or moved:   # (none moved: queued for a part's array steps alone)
        try:
            from .ot import _exact_lineup_all
            _exact_lineup_all(moved=moved)
        except Exception as e:
            print(F'MeshWorks: exact cutters after a move skipped: {e}')
    try:
        # a part's fixed array steps after Blender's Apply, an undo or a redo; what each looks like kept
        from .ot import _steps_watch_pass
        _steps_watch_pass(everything=moved is None)
    except Exception as e:
        print(F'MeshWorks: array steps after an Apply skipped: {e}')


def _exact_lineup_tick():
    try:
        if _exact_busy():
            return 0.1
    except Exception:
        pass
    _exact_run()
    return None


def _exact_flush():
    '''A waiting pass, now (ot._exact_lineup_now: a tool starting).'''
    if not _EXACT_QUEUED[0]:
        return
    if bpy.app.timers.is_registered(_exact_lineup_tick):
        bpy.app.timers.unregister(_exact_lineup_tick)
    _exact_run()


@persistent
def _on_exact_undo(*_):
    '''Undo / redo: a step saved right after a move, before the cutters were
       put back, comes back as it was — put back again. A cutter baked after
       Blender's Apply Scale gets the mesh its object goes with first, now:
       the redo panel applies again right after its undo (ot._exact_baked_heal).'''
    try:
        from .ot import _exact_baked_heal
        _exact_baked_heal()
    except Exception as e:
        print(F'MeshWorks: exact cutters after the undo skipped: {e}')
    _queue_exact_lineup(everything=True)


def _exact_cutters_get(_scene):
    from .ot import _EXACT_CUTTERS
    return _EXACT_CUTTERS[0]


def _exact_cutters_set(_scene, value):
    from .ot import _EXACT_CUTTERS
    _EXACT_CUTTERS[0] = bool(value)


@persistent
def _on_load_post(_):
    _mod_counts.clear()
    _boolsnap_bm_drop()
    _FIRST_COPY.clear()
    # Loading a file drops any running cut / overlay modal without telling it.
    _BOOLSNAP_OVERLAY['cutter_active'] = False
    _boolsnap_clear()
    _RESCUE_QUEUED[0] = False   # a pending rescue timer doesn't survive the load
    _RESCUE_SEEN.clear()        # session_uids start over in the new file
    _STRAYS.clear()
    _OPEN_QUEUED[0] = False     # (a load drops every timer)
    _OPEN_DUE.clear()
    _OPEN_SEEN.clear()
    try:   # (the load upgrades the file itself, below: nothing left for the next tool)
        from . import nt as _nt
        while _upgrade_structure in _nt._AFTER_SETTLE:
            _nt._AFTER_SETTLE.remove(_upgrade_structure)
    except Exception:
        pass
    _FILL_TIDY_QUEUED[0] = False   # nor a pending fill tidy
    _FILL_EMPTY_SEEN.clear()
    _CORNER_QUEUED[0] = False   # nor a pending MW Clean Corners listing (the load lists every mesh: ot._anchor_sync)
    _CORNER_DUE.clear()
    _CORNER_SEEN.clear()
    _EXACT_QUEUED[0] = False    # nor a pending exact-cutter one
    _EXACT_MOVED.clear()
    _MENU_UNDO.clear()          # nor Shift+Q as noted for an undo (session_uids start over)
    _MENU_FLAGS.clear()         # nor a menu click noted (_menu_keep)
    try:
        _apply_snaps_kept()   # Bool Snap's row as last set, in this file too
    except Exception as e:
        print(F'MeshWorks: the kept snap settings skipped: {e}')
    try:
        _bw_watch_modes()   # (a load drops every subscription)
        _apply_bw_kept()   # the rest of Shift+Q as last set (a new file: as it comes, for anything not kept)
    except Exception as e:
        print(F'MeshWorks: the kept Shift+Q settings skipped: {e}')
    try:
        from .ot import _upgrade_clean_group
        _upgrade_clean_group()   # a file saved with an older MW Clean group
    except Exception as e:
        print(F'MeshWorks: MW Clean upgrade skipped: {e}')
    try:
        from .ot import _upgrade_bool_solvers
        _upgrade_bool_solvers()   # a file from before 2026-10-31: its MW booleans on Manifold
    except Exception as e:
        print(F'MeshWorks: boolean solver upgrade skipped: {e}')
    try:
        from .ot import _upgrade_half_guards
        _upgrade_half_guards()   # a file from before 2026-10-31: its Half Bevels guarded
    except Exception as e:
        print(F'MeshWorks: Half Bevel guard upgrade skipped: {e}')
    try:
        from .ot import _upgrade_bool_editmode
        _upgrade_bool_editmode()   # a file from before 2026-11-08: its MW cuts shown in Edit Mode
    except Exception as e:
        print(F'MeshWorks: Edit Mode cut display upgrade skipped: {e}')
    # (Bool AutoShade: nothing switched as a file opens — each part keeps its own, one from before from its step:
    # nt._states_on_load)
    try:
        from .ot import _EXACT_MEM, _EXACT_PRE_SEEN, _EXACT_SCALE_SEEN, _EXACT_BAKED_MEM
        _EXACT_MEM.clear()
        _EXACT_PRE_SEEN.clear()
        _EXACT_SCALE_SEEN.clear()
        _EXACT_BAKED_MEM.clear()
    except Exception:
        pass
    # An older file's exact cutters are remembered by the first pass, after
    # the first evaluation: read now, every matrix is still the identity
    _queue_exact_lineup(everything=True)
    _queue_clean_preload()   # (a load drops every timer) Bool AutoClean's groups before this file's first cut


def _upgrade_solvers_tick():
    '''Once, after register: the open file's MW booleans on the current solver (ot._upgrade_bool_solvers) and shown in
       Edit Mode (ot._upgrade_bool_editmode) — values; its Auto Clean with MW Clean Corners and its Half Bevels guarded
       by the next MeshWorks tool (_upgrade_structure).'''
    try:
        from .ot import _upgrade_bool_solvers, _upgrade_bool_editmode
        _upgrade_bool_solvers()
        _upgrade_bool_editmode()
        from . import nt as _nt
        if _upgrade_structure not in _nt._AFTER_SETTLE:
            _nt._AFTER_SETTLE.append(_upgrade_structure)
    except Exception as e:
        print(F'MeshWorks: file upgrade after register skipped: {e}')
    try:
        _apply_snaps_kept()   # Bool Snap's row as last set: after a restart / the add-on turned on again
    except Exception as e:
        print(F'MeshWorks: the kept snap settings skipped: {e}')
    try:
        _bw_watch_modes()
        _apply_bw_kept()
    except Exception as e:
        print(F'MeshWorks: the kept Shift+Q settings skipped: {e}')
    return None


def _upgrade_structure():
    '''MeshWorks turned on with a file open: its Auto Clean given MW Clean Corners and its Half Bevels guarded (modifiers
       added, pointed at groups) by the next MeshWorks tool, in its undo step (nt.settle's last step), once — 2026-11-21:
       from the register timer, outside any undo step. A file opened does it as it loads (_on_load_post).'''
    from . import nt as _nt
    while _upgrade_structure in _nt._AFTER_SETTLE:
        _nt._AFTER_SETTLE.remove(_upgrade_structure)
    try:
        from .ot import _upgrade_clean_corners, _upgrade_half_guards
        _upgrade_clean_corners()
        _upgrade_half_guards()
    except Exception as e:
        print(F'MeshWorks: file upgrade after register skipped: {e}')


def _clean_preload_wanted():
    '''BoolWorks the tool of a window's mode (Object / Edit Mode) with Bool AutoClean on in its scene: a cut is next.'''
    from .ot import _autoclean_on
    for win in bpy.context.window_manager.windows:
        try:
            with bpy.context.temp_override(window=win):
                if _boolworks_tool_active(bpy.context) and _autoclean_on(bpy.context.scene):
                    return True
        except Exception:
            continue
    return False


def _clean_preload_tick():
    '''Bool AutoClean's shipped groups got before the first cut, not by it (ot._clean_preload) — 2026-11-21: their
       append held up the first cut on a cube 270 ms (Ryuu: "The very first draw on a cube feels a bit delayed").
       Watched from register, a load, an undo / redo: once BoolWorks is the tool with Bool AutoClean on and nothing
       runs (a timer: no undo step, the file not marked changed); it stops once they're in.'''
    try:
        if _exact_busy():
            return 0.25   # (a cut, a move or a render running: after it)
        if not _clean_preload_wanted():
            return 0.5
        from .ot import _clean_preload
        _clean_preload()
    except Exception as e:
        print(F'MeshWorks: Bool AutoClean preload skipped: {e}')
    try:
        _autoshade_preload()
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade preload skipped: {e}')
    return None


def _autoshade_preload():
    '''Bool AutoShade's Apply group built once ahead of a new part's first cut (nt.preload_template: a part's own is a
       copy — 2026-11-30, built at the cut node by node it held the first cut up 0.3 s, Ryuu: "the first cutter is a bit
       delayed ... It's like half a second"), and numpy's masked arrays read in (the solver policy's first np.unique
       pulled them in at the cut: 55 ms).'''
    from . import nt as _nt
    if _nt.new_parts_on():
        _nt.preload_template()
    import numpy.ma  # noqa: F401  (read in now, not at the first cut)


def _queue_clean_preload():
    if not bpy.app.timers.is_registered(_clean_preload_tick):
        bpy.app.timers.register(_clean_preload_tick, first_interval=0.25)


@persistent
def _on_knife_lock_resync(*_):
    '''Undo / redo. Each MW Clean's Knife Lock input and its MW Clean Join live
       on the objects, so undo and redo rewind them; the prefs' Knife Lock
       (what Clean Mesh and Apply read) never rewinds. Every live clean takes
       the prefs' setting again, and every MW Clean Corners the attributes its
       mesh has now (ot._anchor_sync). An append: _on_blend_import.'''
    try:
        # back at a step Blender's Knife made with Knife Lock on (K: ot.MESHWORKS_OT_knife_k): its lines tagged again
        from .ot import _knife_k_settle_all
        _knife_k_settle_all()
    except Exception as e:
        print(F'MeshWorks: Knife lines not tagged: {e}')
    # (an undo back to before the first cut takes Auto Clean's groups out again: in again before the next cut)
    _queue_clean_preload()
    try:
        if not any('mw_clean_version' in g for g in bpy.data.node_groups):
            return   # no MW Clean in this file: nothing to sync
        from .ot import _knife_lock_sync
        _knife_lock_sync()   # writes only what differs
    except Exception as e:
        print(F'MeshWorks: Knife Lock sync skipped: {e}')
    try:
        from .ot import _anchor_sync
        # (writes only what differs too) — 2026-11-20: an undo or redo back to the step that added a vertex group or a
        # colour brought back the slots from before it (that step is saved before the update lists them again). An
        # older build of the group stays as the step has it, for the next cut to swap in its own step (2026-12-07:
        # swapped here, outside any undo step, Blender crashed at the next Ctrl+Shift+Z)
        _anchor_sync(swap=False)
    except Exception as e:
        print(F'MeshWorks: MW Clean Corners sync skipped: {e}')


@persistent
def _on_import_cutters(import_ctx=None, *_):
    '''Append / paste, the first of the blend_import_post handlers (the import's list is good only till an ID it lists
       is removed, and cable._on_cable_import can remove some): a part's cutters it brought back in MW Cutters,
       hidden (ot._home_dropped_cutters).'''
    try:
        from . import bundled
        if bundled.busy():
            return   # MeshWorks' own shipped groups coming in: no cutters
    except Exception:
        pass
    try:
        from .ot import _home_dropped_cutters
        _home_dropped_cutters(bpy.context, import_ctx)
    except Exception as e:
        print(F'MeshWorks: cutters not put back in MW Cutters after an append: {e}')


@persistent
def _on_blend_import(*_):
    '''Append / link: a part saved with an older MW Clean group brings that
       copy along — merged into the current group now, not at the next cut
       (_upgrade_clean_group never builds one in a file without it, and its
       last step is the Knife Lock sync an appended object needs).'''
    try:
        from . import bundled
        if bundled.busy():
            return   # MeshWorks' own shipped groups coming in (bundled.append): nothing of the user's to upgrade
    except Exception:
        pass
    try:
        from .ot import _upgrade_clean_group
        _upgrade_clean_group()
    except Exception as e:
        print(F'MeshWorks: MW Clean upgrade on append skipped: {e}')
    try:
        from .ot import _upgrade_bool_solvers, _upgrade_half_guards
        _upgrade_bool_solvers()   # an appended part's MW booleans on the current solver (its MW Clean Corners came
        # with _upgrade_clean_group above)
        _upgrade_half_guards()    # and its Half Bevels guarded
    except Exception as e:
        print(F'MeshWorks: solver / corner upgrade on append skipped: {e}')
    try:
        from .ot import _merge_group_copies
        _merge_group_copies()   # its own MW Cable / Cable Array / Half Guard / Round Mark onto the file's (after the
        # upgrades above and cable._on_cable_import's: the file's group the current build)
    except Exception as e:
        print(F'MeshWorks: shared groups not merged on append: {e}')
    _queue_exact_lineup(everything=True)   # appended exact cutters, remembered once evaluated


def register():
    bpy.types.Scene.meshworks_flatten_preserve_walls = props.BoolProperty(
        name='Preserve Walls',
        description='Keep the side walls straight while flattening',
        default=True)

    bpy.types.Scene.meshworks_auto_sort = props.BoolProperty(
        name='Sort Modifiers',
        description='Keep the modifiers in the right order',
        default=True)

    # Current cutter mode for the BoolWorks box-cutter tool. Shift+Q menu
    # sets it; the box_cutter modal looks it up by name in its _MODES on
    # invoke to pick its starting mode.
    bpy.types.Scene.meshworks_boolworks_mode = props.EnumProperty(
        name='BoolWorks Mode',
        description='What the next cut does',
        items=[
            ('DIFFERENCE', 'Difference', 'Cut the shape out'),
            ('SLICE',      'Slice',      'Cut out and keep the piece as its own object'),
            ('UNION',      'Union',      'Add the shape on'),
            ('INSET',      'Inset',      'Sink the shape in as a step.\n𝗠𝗼𝘂𝘀𝗲 𝗹𝗲𝗳𝘁: deeper.\n𝗠𝗼𝘂𝘀𝗲 𝗿𝗶𝗴𝗵𝘁: shallower'),
            ('INTERSECT',  'Intersect',  "Keep only what's inside the shape"),
            ('KNIFE',      'Knife',      'Draw lines on the faces, no hole'),
        ],
        default='DIFFERENCE', update=_keep_bw_update)

    # Current cutter SHAPE, picked in the Shift+Q popup; the box cutter reads
    # it on invoke.
    bpy.types.Scene.meshworks_boolworks_shape = props.EnumProperty(
        name='BoolWorks Shape',
        description='Shape of the next cut',
        items=[
            ('BOX',    'Box',    'Drag out a box'),
            ('CIRCLE', 'Circle', 'Drag out a circle from its centre'),
            ('NGON',   'N-gon',  'Click each corner of the shape'),
        ],
        default='BOX', update=_keep_bw_update)

    # Circle cutter verts: the Shift+Q number field, Shift+Scroll mid-cut
    # (5 at least: with 4 it would be a box ReVert can't take back, ot._CIRCLE_MIN). BOX ignores it.
    bpy.types.Scene.meshworks_boolworks_shape_verts = props.IntProperty(
        name='Circle Points',
        description='Number of points on the circle, 5 at least.\n𝗦𝗵𝗶𝗳𝘁+𝗦𝗰𝗿𝗼𝗹𝗹: change it while drawing',
        default=24, min=5, soft_max=128, max=512, update=_keep_bw_update)

    # N-gon cutter: Ctrl snaps each segment to this angle increment (degrees).
    bpy.types.Scene.meshworks_boolworks_angle_snap = props.IntProperty(
        name='Angle Snap',
        description='Angle step for N-gon lines.\n𝗖𝘁𝗿𝗹: snap to it while drawing',
        default=5, min=1, soft_max=90, max=180, update=_keep_bw_update)

    # Wedge Cut, the box's own slot in Shift+Q: every box cut starts as W's wedge (Ryuu, 2026-11-04: "for the square
    # cut, make a window on the right hand side and just type wedge cut, and toggle. If you toggle wedge cut, all the
    # cuts gonna be wedge cut"; circles and N-gons none, "for now")
    bpy.types.Scene.meshworks_boolworks_wedge = props.BoolProperty(
        name='Wedge Cut',
        description='Box cuts slope like a wedge.\n𝗪: turn the slope to the next side.\n𝟭: exact 45°',
        default=False, update=_keep_bw_update)

    # Alt+X's bar (mirror_bar.py; Ryuu, 2026-11-04): what a cone click does. Clicked on the bar a setting stays,
    # through later Alt+X, until X resets them all; a key changes one pick only.
    bpy.types.Scene.meshworks_mirror_type = props.EnumProperty(
        name='Mirror', default='MIRROR',
        items=[('MIRROR', 'Mirror', 'Mirrored copy with a Mirror modifier'),
               ('FLIP', 'Flip', 'Flip the object itself, no copy')])
    bpy.types.Scene.meshworks_mirror_pivot = props.EnumProperty(
        name='Pivot', default='ACTIVE',
        items=[('ACTIVE', 'Active Origin', "Round the active object's origin"),
               ('INDIVIDUAL', 'Individual Origins', 'Each object round its own origin'),
               ('CURSOR', 'Cursor', 'Round the 3D cursor'),
               ('GLOBAL', 'Global', "Round the world's origin")])
    bpy.types.Scene.meshworks_mirror_orient = props.EnumProperty(
        name='Orientation', default='LOCAL',
        items=[('LOCAL', 'Local', "The object's own axes"),
               ('GLOBAL', 'Global', "The world's axes"),
               ('CURSOR', 'Cursor', "The 3D cursor's axes")])
    bpy.types.Scene.meshworks_mirror_bisect = props.EnumProperty(
        name='Bisect', default='OFF',
        items=[('OFF', 'Off', 'Plain mirror, the mesh stays whole'),
               ('ON', 'On', 'Slice the mesh in half, left open'),
               ('FACE', 'On + Face', 'Slice the mesh in half, closed with a face')])
    bpy.types.Scene.meshworks_mirror_decal = props.BoolProperty(
        name='Decal Flip', default=False,
        description='Flip the texture on the mirrored copy so decals read right')
    bpy.types.Scene.meshworks_mirror_bar_folded = props.BoolProperty(
        name='Mirror Bar Folded', default=False, options={'HIDDEN'},
        description='Tab folded the Alt+X bar away')

    # Box-cutter alignment. OFF (default) aligns a plain cut to the object's
    # local axes and ignores topology — so cuts never snap to stray N-gon /
    # boolean edges (what Ryuu hit: a cut grabbing an applied N-gon), and a
    # slanted cut along the object's rotation stays possible. A cut started on
    # a BoolSnap dot follows that face's outline either way. ON aligns the cut
    # to the nearest / longest side of the hit face as you see it (live cuts in,
    # bevels out; ot._align_edge_dir). The box_cutter reads both on invoke.
    bpy.types.Scene.meshworks_bool_align = props.BoolProperty(
        name='Bool Align',
        description='Line the box up with an edge of the face.\nOff: line it up with the object',
        default=False, update=_keep_bw_update)
    bpy.types.Scene.meshworks_bool_align_mode = props.EnumProperty(
        name='Align To',
        description='Which edge the box lines up with',
        items=[
            ('NEAREST', 'Nearest', 'The edge nearest your mouse'),
            ('LONGEST', 'Longest', 'The longest edge of the face'),
        ],
        default='NEAREST', update=_keep_bw_update)
    # Auto Ortho Align (Ryuu, 2026-11-03: "whenever you're in orthographic view, [it] will take over the alignment of
    # the cutters over anything else ... Just this gonna override everything"; "you need to be able to turn it on
    # even though Bool Align is turned off"; on by default: "it's just too logical not to use"): its own toggle,
    # beside Bool Align. In an orthographic view every cut faces the view (ot._auto_ortho); in perspective Bool
    # Align (or the object's sides) as ever.
    bpy.types.Scene.meshworks_auto_ortho = props.BoolProperty(
        name='Auto Ortho Align',
        description=('In ortho views, cuts face the view'),
        default=True, update=_keep_bw_update)

    # BoolSnap: snapping for every cutter. OFF (default) = free drawing — the
    # N-gon's opening drag lays the first edge right away, no sampling. ON =
    # Ctrl shows the dots of the face under the cursor (corners, edge mids,
    # centre, Ctrl+Scroll density): a box / circle Ctrl+drag starts on a dot and
    # snaps its rect and depth to dots; the N-gon arms on its opening drag, Shift-
    # tapped edges lay guides, and Ctrl+Shift snaps its points to the dots.
    # Separate from Bool Align on purpose — you may want both.
    bpy.types.Scene.meshworks_boolsnap = props.BoolProperty(
        name='Bool Snap',
        description='Snap cuts to dots on the face.\n𝗖𝘁𝗿𝗹: show the dots while drawing',
        default=False,
        update=_boolsnap_update)
    # Guide Snap (was Edge Snap; the property keeps its name), under Bool Snap
    # (Ryuu, 2026-11-02: "Edge snap should be renamed to guide snap and it's
    # going to be only snapping to this blue edges when you tap shift"):
    # Shift-tap an edge you can see — the mesh as cut, every cut's outline in
    # it — to lay a guide line the cut snaps to, on a box, a circle or an
    # N-gon. Off: Shift lays nothing. (The corners and edges themselves: Topo
    # Snap.)
    # Off as it comes (Ryuu, 2026-11-11: Bool Snap turned on "just run with this one ... I don't think we need guide
    # snap. Maybe topo snap ... this should be default settings": Topo Snap alone under it)
    bpy.types.Scene.meshworks_edgesnap = props.BoolProperty(
        name='Guide Snap',
        description='𝗦𝗵𝗶𝗳𝘁: tap over an edge for a guide line.\n𝗘𝘀𝗰: clear the guide lines',
        default=False,
        update=_edgesnap_update)
    # X-ray Snap, beside it (Ryuu, 2026-11-02: "snap to edges that are not
    # visible ... think about the reverse of backface culling ... very useful
    # in orthographic mode"): the edges you can't see — behind the mesh — show
    # dashed, a faint white (2026-11-03: "dotted lines ... like a seam") and take
    # a Shift-tap's guide line instead. With Guide Snap on too: every edge. With
    # Topo Snap on, cuts snap to them too, where they show (ot._xray_spot).
    bpy.types.Scene.meshworks_xraysnap = props.BoolProperty(
        name='Xray Snap',
        description='Snap to hidden edges too, behind the mesh',
        default=False,
        update=_edgesnap_update)

    # Topo Snap, under Bool Snap, on by default (Ryuu, 2026-11-02: "topo snap
    # should be snapping just to topology like the edge ... I think there
    # should be on by default"): the cut held on the mesh's own corners and
    # edges you can see (cut outlines included) — where it starts (on a corner
    # a marker split one part per face picks the face it goes on), the corner
    # dragged, each N-gon point — lit, a white square on the spot. Off = no
    # topology snap and no highlight.
    bpy.types.Scene.meshworks_toposnap = props.BoolProperty(
        name='Topo Snap',
        description='Snap cuts to the corners and edges you see',
        default=True, update=_keep_snaps)
    # (No Shift+Q Edit Mode switch since 2026-11-12 — Ryuu: "remove this edit mode feature from the top of the menu,
    # because this is not needed": BoolWorks: ON in Object Mode puts it on in both modes, in Edit Mode on Edit Mode alone)

    # Bool Depth: every cut goes exactly this deep into the face it starts on;
    # Space while drawing cuts straight to it. The floor is the shallowest cut
    # the other tools still read right: Bool Snap tells a floor from the face
    # above it down to ~1/100,000 of the model's size (< 0.1 mm on a normal
    # model), and bevels clamp themselves to fit a shallow cut. An Inset's
    # number is its depth since 2026-10-31: it starts at the Bool Depth, or at
    # the part's bevel limit when that is deeper (ot.py _inset_value).
    bpy.types.Scene.meshworks_booldepth = props.BoolProperty(
        name='Bool Depth',
        description='Every cut goes this deep, an Inset too.\n𝗦𝗽𝗮𝗰𝗲: cut now while drawing',
        default=False, update=_keep_bw_update)
    bpy.types.Scene.meshworks_booldepth_value = props.FloatProperty(
        name='Depth',
        description='How deep cuts go, an Inset too.\n𝗦𝗰𝗿𝗼𝗹𝗹: 1 cm steps.\n𝗦𝗵𝗶𝗳𝘁+𝗦𝗰𝗿𝗼𝗹𝗹: 1 mm steps',
        default=0.1, min=_BOOL_DEPTH_MIN, step=10, precision=3,
        unit='LENGTH', update=_keep_bw_update)
    # Bool Measure (Ryuu, 2026-11-02: "if you turn the measurements on, the cutter will display the length and the width
    # and the height of the cutter ... snapping to increments, let's say 10 centimeters"; 2026-11-09: "two options in
    # the bottom ... set the increments and lock the increments. So by default, if you turn it on, we'll be locking them
    # in"): the cutter's sizes on it as it's drawn, in the scene's units (cm / inch set them); Lock Increments: every
    # size in whole steps, M while drawing turns it off / on for that cut
    bpy.types.Scene.meshworks_boolmeasure = props.BoolProperty(
        name='Bool Measure', description="Show the cutter's size as you draw",
        default=False, update=_keep_bw_update)
    bpy.types.Scene.meshworks_boolmeasure_lock = props.BoolProperty(
        name='Lock Increments', description='Size the cutter in whole steps.\n𝗠: on / off while drawing',
        default=True, update=_keep_bw_update)
    bpy.types.Scene.meshworks_boolmeasure_step = props.FloatProperty(
        name='Increment', description='Step size for Lock Increments',
        default=0.1, min=1e-5, soft_max=10.0, step=10, precision=3, unit='LENGTH', update=_keep_bw_update)
    bpy.types.Scene.meshworks_boolmeasure_unit = props.EnumProperty(
        name='Units', description='Scene units: cm or inch',
        items=[('SCENE', 'Scene', "The scene's own units"), ('CM', 'cm', 'Centimetres'), ('INCH', 'inch', 'Inches')],
        default='SCENE', update=_boolmeasure_unit_update)
    # Auto Clean: MW Clean + MW Clean Planar, live, on every boolean target
    # (ot.py _ensure_autoclean). Off hides them. On by default since
    # 2026-10-30 (Ryuu): off, the bevels fold on Blender's raw cut lines and
    # a new user can't tell why — and you want it on anyway.
    # Shown as Bool AutoClean since 2026-11-04 (Ryuu: "put bool in front of autoclean"), Bool Anchor's straight lines
    # always part of it
    bpy.types.Scene.meshworks_autoclean = props.BoolProperty(
        name='Bool AutoClean',
        description='Tidy every cut as you go for clean bevels',
        default=True, update=_autoclean_update)
    # Bool AutoShade (nt.py; Ryuu, 2026-11-05: "we're also gonna need a fucking toggle for this ... let's put it on the
    # cutters in a shift Q menu"; the name his: "Bool autoshade. I like that"): every cut keeps the surface's shading
    # round it — and Q > AutoShade puts it right on a mesh. Per object since 2026-11-21: this only reads / sets the new
    # parts' (_autoshade_get), Shift+Q's toggle is nt's operator
    from . import nt as _nt
    bpy.types.Scene.meshworks_autoshade = props.BoolProperty(
        name='Bool AutoShade',
        description="New parts' cuts keep the surface's smooth shading",
        get=_autoshade_get, set=_autoshade_set)
    _nt.register()   # Q > AutoShade, Shift+Q's Bool AutoShade
    if _rescue_strays not in _nt._AFTER_SETTLE:
        _nt._AFTER_SETTLE.append(_rescue_strays)   # (a mesh added into MW Cutters: moved by the next MeshWorks tool)
    # Cut Through (Shift+Q, by the Knife's name): every Knife cut goes
    # straight through the whole mesh — Space, a click or Enter — no
    # Ctrl+Space (Ryuu, 2026-10-31: "control-space is a really long span").
    # Off: Space knifes the face it's drawn on, Ctrl+Space goes through.
    bpy.types.Scene.meshworks_knife_through = props.BoolProperty(
        name='Cut Through',
        description='Knife cuts go through the whole mesh.\n𝗖𝘁𝗿𝗹+𝗦𝗽𝗮𝗰𝗲: cut through when this is off',
        default=False, update=_keep_bw_update)
    # Exact cutters: every new cutter bakes in its target's own frame, its
    # origin in its middle (ot.py _reframe_cutter). Always on since 2026-10-30
    # (Ryuu): a face meant to sit level with the object's lands exactly level —
    # a float step off either way left a sliver MW Bevel folded (his Cube's
    # black faces). No button: this stays only so tests can turn it off, and
    # it stores nothing — it reads and writes ot._EXACT_CUTTERS, so no file,
    # appended scene or reload can carry an "off".
    bpy.types.Scene.meshworks_exact_cutters = props.BoolProperty(
        name='Exact Cutters',
        description='Put new cutters exactly on the faces they touch',
        default=True, options={'HIDDEN'}, get=_exact_cutters_get, set=_exact_cutters_set)
    # Shift+Q's rows (Sort Modifiers' and Preserve Walls' too): the WindowManager twins of the settings above, so a
    # click there is no undo step (_menu_twin)
    for _k in _MENU_TWINS:
        setattr(bpy.types.WindowManager, _k, _menu_twin(_k))

    bpy.types.WindowManager.meshworks_mirror_active = props.BoolProperty(
        name='Mirror Picker Active',
        default=False)
    bpy.types.WindowManager.meshworks_mirror_active_name = props.StringProperty(
        name='Mirror Modifier Being Edited',
        default='')
    bpy.types.WindowManager.meshworks_array_mod = props.StringProperty(
        name='Array Modifier Being Edited',
        default='')
    # Register BoolWorks as a WorkSpaceTool in the 3D View toolbar.
    # When the tool is highlighted in the T-panel, LMB-drag on a mesh starts
    # the Box Cutter. Switching to another tool disables it automatically —
    # same UX as HardOps / BoxCutter.
    from . boolworks_tool import register as _register_boolworks_tool
    _register_boolworks_tool()

    # (Quick UI step-done flags + snapshot now live on the addon prefs — qui.py)

    from . import icons as _icons
    _icons.register()

    from . import ot, mt, km, qui
    # 2026-11-22: a plain Scroll over Shift+Q's Bool Depth was an undo step of its own ('Bool Depth Scroll'), and with
    # the depth kept through Ctrl+Z the next Ctrl+Z did nothing: no step, as the menu's other rows (set before ot
    # registers it: Blender reads bl_options then)
    ot.MESHWORKS_OT_booldepth_wheel.bl_options = {'INTERNAL'}
    ot.register()
    qui.register()
    mt.register()
    # Alt + click in Edit Mode: loop select on through n-gons (Ryuu, 2026-11-05: "alt click selects a loop via ngons") —
    # before the keymap: its keys set the operator's toggle, which exists once it's registered
    from . import loop_through
    loop_through.register()
    km.register()
    # TopoFix: Edit Mode clean-up by dragging between verts (the Q menu toggles its tool)
    from . import topofix
    topofix.register()
    # Legacy LoopTools menu removed 2026-11-14 (Ryuu: "just nuke it, man, because we don't need it") — Blender 5.3
    # brought LoopTools back as its own extension, so there's no reason to ship our 5.2-era menu/panel copy anymore.
    # Edit Mode Align pie (Alt + A) and Symmetrize (Alt + X)
    from . import edit_align, edit_symmetrize
    edit_align.register()
    edit_symmetrize.register()
    # CableWorks: Q > Cable / Alt + C, a cable between two faces
    from . import cable
    cable.register()
    # Bool Cleanup: Q > Bool Cleanup, a cut's rim evened out (Ryuu, 2026-11-05: "an automatic Boolean cleanup tool
    # like in Mesh Machine")
    from . import boolclean
    boolclean.register()
    # Unbevel / ReBevel: Edit Mode Q menu, a bevel that's real geometry back to its sharp edge (Ryuu, 2026-11-07)
    from . import rebevel
    rebevel.register()
    # Topo Pac-Man: Edit Mode Ctrl+B, a bevel through the topology in its way (Ryuu, 2026-11-07: "just like in the
    # bevel in nSolve"; his name for it the same day)
    from . import topo_pacman
    topo_pacman.register()
    # Smart Bevel's click: Edit Mode Q > Smart Bevel, a live bevel of the picked edges alone (Ryuu, 2026-11-25: "like a
    # live bevel, but just on one or two edges"); Ctrl+W stays Topo Pac-Man's
    from . import edge_bevel
    edge_bevel.register()
    # Smart Inset: Edit Mode I, Blender's inset that never folds (Ryuu, 2026-11-07: "like a smart inset")
    from . import smart_inset
    smart_inset.register()
    # Spread: Q > ReBevel Alt+click, a messed-up corner's points laid out as a clean round (Ryuu, 2026-11-07)
    from . import spread
    spread.register()
    # To Shape: Q > To Shape, a box round the picked objects that sizes them to an exact length (Ryuu, 2026-11-08)
    from . import to_shape
    to_shape.register()
    # Thread: Edit Mode Q > Thread, a closed band of faces round a round part made a screw thread, live (Ryuu, 2026-11-09)
    from . import thread
    thread.register()
    # Smart Rim: Edit Mode Q > Smart Rim, Laplacian + plane relax of a picked rim loop so it stops zigzagging — a
    # boolean seam, a circle cut's rim (Ryuu, 2026-11-13)
    from . import smart_rim
    smart_rim.register()
    # Smart Offset: Edit Mode Q > Smart Offset + Alt+B, v1 bevel+dissolve (Ryuu, 2026-11-13)
    from . import smart_offset
    smart_offset.register()
    # SmartCam: Q > SmartCam or Page Down, the view through the scene's camera (a new one if none; Alt: a new one) and
    # its menu: focal length (Scroll: 24 to 600), depth of field, Ctrl+Scroll the cameras (Ryuu, 2026-11-09)
    from . import smart_cam
    smart_cam.register()
    # Smart Save: Q > Smart Save writes <file>_1, _2 ... next to the open file, Keep Saving the newest one again every
    # few minutes; a newer Smart Save is offered as its file opens (Ryuu, 2026-11-10)
    from . import smart_save
    smart_save.register()
    # Q > Array's snapping: its unit buttons (Ctrl+`'s Array Snapping)
    from . import array_snap
    array_snap.register()

    bpy.utils.register_class(MESHWORKS_OT_boolsnap_overlay)
    _BOOLSNAP_DRAW_HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(
        _boolsnap_overlay_draw, (), 'WINDOW', 'POST_PIXEL'))
    bpy.utils.register_class(MESHWORKS_OT_topo_hover)
    _TOPO_HOVER_DRAW_HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(
        _topo_hover_draw, (), 'WINDOW', 'POST_VIEW'))
    for cls in (MESHWORKS_OT_edge_hover, MESHWORKS_OT_edge_guide, MESHWORKS_OT_edge_guides_clear):
        bpy.utils.register_class(cls)
    _EDGE_GUIDES_DRAW_HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(
        _edge_guides_draw, (), 'WINDOW', 'POST_VIEW'))

    if _on_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    if _on_depsgraph_pre not in bpy.app.handlers.depsgraph_update_pre:
        bpy.app.handlers.depsgraph_update_pre.append(_on_depsgraph_pre)
    if _on_frame_change not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame_change)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)
    for hl in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _on_knife_lock_resync not in hl:
            hl.append(_on_knife_lock_resync)
        if _on_exact_undo not in hl:
            hl.append(_on_exact_undo)
        if _menu_undo_post not in hl:
            hl.insert(0, _menu_undo_post)   # (first: the handlers after it read Shift+Q as it was)
    for hl in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _menu_undo_pre not in hl:
            hl.append(_menu_undo_pre)
    _MENU_UNDO.clear()
    _MENU_FLAGS.clear()
    if _on_blend_import not in bpy.app.handlers.blend_import_post:
        bpy.app.handlers.blend_import_post.append(_on_blend_import)
    if _on_import_cutters not in bpy.app.handlers.blend_import_post:
        bpy.app.handlers.blend_import_post.insert(0, _on_import_cutters)   # (first: the import's list read whole)
    _EXACT_QUEUED[0] = False
    _queue_exact_lineup(everything=True)   # this file's exact cutters, remembered
    # the open file's MW booleans on Exact — from a timer: register itself may not write to the file's data
    if not bpy.app.timers.is_registered(_upgrade_solvers_tick):
        bpy.app.timers.register(_upgrade_solvers_tick, first_interval=0.1)
    _queue_clean_preload()   # Bool AutoClean's groups before the first cut (a start, the add-on turned on)


def unregister():
    # Every running MeshWorks modal cancelled FIRST, whichever module it's in: unregister_class frees a running modal
    # without its cancel(), and the modules below were unregistered before ot's own pass ran, so Thread's, Smart
    # Bevel's, Cable's ... mesh previews, helpers and HUDs stayed behind (0.4 round 1). The one pass for all.
    try:
        from . import ot as _ot
        _ot._end_running_modals()
    except Exception as e:
        print(F'MeshWorks: modal cleanup on unregister skipped: {e}')
    if _on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update)
    if _on_depsgraph_pre in bpy.app.handlers.depsgraph_update_pre:
        bpy.app.handlers.depsgraph_update_pre.remove(_on_depsgraph_pre)
    if _on_frame_change in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame_change)
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    for hl in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post,
               bpy.app.handlers.blend_import_post):
        if _on_knife_lock_resync in hl:
            hl.remove(_on_knife_lock_resync)
        if _on_exact_undo in hl:
            hl.remove(_on_exact_undo)
    for hl in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.undo_post,
               bpy.app.handlers.redo_post):
        while _menu_undo_pre in hl:
            hl.remove(_menu_undo_pre)
        while _menu_undo_post in hl:
            hl.remove(_menu_undo_post)
    _MENU_UNDO.clear()
    _MENU_FLAGS.clear()
    if bpy.app.timers.is_registered(_exact_lineup_tick):
        bpy.app.timers.unregister(_exact_lineup_tick)
    if bpy.app.timers.is_registered(_upgrade_solvers_tick):
        bpy.app.timers.unregister(_upgrade_solvers_tick)
    if bpy.app.timers.is_registered(_clean_preload_tick):
        bpy.app.timers.unregister(_clean_preload_tick)
    if bpy.app.timers.is_registered(_corner_slots_tick):
        bpy.app.timers.unregister(_corner_slots_tick)
    _CORNER_QUEUED[0] = False
    if bpy.app.timers.is_registered(_open_check_tick):
        bpy.app.timers.unregister(_open_check_tick)
    _OPEN_QUEUED[0] = False
    _OPEN_DUE.clear()
    if bpy.app.timers.is_registered(_bw_tool_tick):
        bpy.app.timers.unregister(_bw_tool_tick)
    if bpy.app.timers.is_registered(_bw_edit_tool_tick):
        bpy.app.timers.unregister(_bw_edit_tool_tick)
    bpy.msgbus.clear_by_owner(_BW_MSG_OWNER)
    _BW_EDIT_PENDING[0] = False
    _EXACT_QUEUED[0] = False
    _EXACT_ALL[0] = False
    _EXACT_MOVED.clear()
    if _on_blend_import in bpy.app.handlers.blend_import_post:
        bpy.app.handlers.blend_import_post.remove(_on_blend_import)
    if _on_import_cutters in bpy.app.handlers.blend_import_post:
        bpy.app.handlers.blend_import_post.remove(_on_import_cutters)
    _BOOLSNAP_OVERLAY['gen'] += 1   # a still-running overlay modal exits on its next event
    _boolsnap_bm_drop()
    _FIRST_COPY.clear()
    while _BOOLSNAP_DRAW_HANDLES:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_BOOLSNAP_DRAW_HANDLES.pop(), 'WINDOW')
        except Exception:
            pass
    if bpy.app.timers.is_registered(_boolsnap_fade_tick):
        bpy.app.timers.unregister(_boolsnap_fade_tick)
    if bpy.app.timers.is_registered(_rescue_solid_meshes):
        bpy.app.timers.unregister(_rescue_solid_meshes)
    _RESCUE_QUEUED[0] = False
    if bpy.app.timers.is_registered(_fill_tidy_tick):
        bpy.app.timers.unregister(_fill_tidy_tick)
    _FILL_TIDY_QUEUED[0] = False
    try:
        bpy.utils.unregister_class(MESHWORKS_OT_boolsnap_overlay)
    except Exception:
        pass
    while _TOPO_HOVER_DRAW_HANDLES:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_TOPO_HOVER_DRAW_HANDLES.pop(), 'WINDOW')
        except Exception:
            pass
    _TOPO_HOVER['hl'] = None
    try:
        bpy.utils.unregister_class(MESHWORKS_OT_topo_hover)
    except Exception:
        pass
    while _EDGE_GUIDES_DRAW_HANDLES:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_EDGE_GUIDES_DRAW_HANDLES.pop(), 'WINDOW')
        except Exception:
            pass
    _EDGE_GUIDES.update(obj=None, lines=[], points=[], hover=None, start=None, hidden=False)
    _EDGE_GUIDES['cache'].clear()
    for cls in (MESHWORKS_OT_edge_guides_clear, MESHWORKS_OT_edge_guide, MESHWORKS_OT_edge_hover):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _mod_counts.clear()

    from . import ot, mt, km, qui, boolworks_tool
    try:
        boolworks_tool.unregister()
    except Exception:
        pass
    from . import (topofix, edit_align, edit_symmetrize, mirror_bar, cable, boolclean, loop_through,
                   rebevel, topo_pacman, smart_inset, spread, to_shape, thread, smart_rim, smart_offset, smart_cam, smart_save,
                   array_snap, edge_bevel)
    for m in (array_snap, smart_save, smart_cam, smart_offset, smart_rim, thread, to_shape, spread, smart_inset, edge_bevel, topo_pacman, rebevel, loop_through, boolclean, cable, mirror_bar,
              edit_symmetrize,
              edit_align, topofix):
        try:
            m.unregister()
        except Exception:
            pass
    km.unregister()
    mt.unregister()
    qui.unregister()
    ot.unregister()

    from . import icons as _icons
    try: _icons.unregister()
    except Exception: pass

    del bpy.types.Scene.meshworks_flatten_preserve_walls
    del bpy.types.Scene.meshworks_auto_sort
    try: del bpy.types.Scene.meshworks_boolworks_mode
    except Exception: pass
    try: del bpy.types.Scene.meshworks_boolworks_shape
    except Exception: pass
    try: del bpy.types.Scene.meshworks_boolworks_shape_verts
    except Exception: pass
    try: del bpy.types.Scene.meshworks_boolworks_angle_snap
    except Exception: pass
    try: del bpy.types.Scene.meshworks_boolworks_wedge
    except Exception: pass
    for _p in ('meshworks_mirror_type', 'meshworks_mirror_pivot', 'meshworks_mirror_orient', 'meshworks_mirror_bisect',
               'meshworks_mirror_decal', 'meshworks_mirror_bar_folded'):
        try: delattr(bpy.types.Scene, _p)
        except Exception: pass
    try: del bpy.types.Scene.meshworks_bool_align
    except Exception: pass
    try: del bpy.types.Scene.meshworks_bool_align_mode
    except Exception: pass
    try: del bpy.types.Scene.meshworks_auto_ortho
    except Exception: pass
    try: del bpy.types.Scene.meshworks_boolsnap
    except Exception: pass
    for _p in ('meshworks_boolmeasure', 'meshworks_boolmeasure_lock', 'meshworks_boolmeasure_step',
               'meshworks_boolmeasure_unit'):
        try: delattr(bpy.types.Scene, _p)
        except Exception: pass
    try: del bpy.types.Scene.meshworks_edgesnap
    except Exception: pass
    try: del bpy.types.Scene.meshworks_xraysnap
    except Exception: pass
    try: del bpy.types.Scene.meshworks_toposnap
    except Exception: pass
    try: del bpy.types.Scene.meshworks_booldepth
    except Exception: pass
    try: del bpy.types.Scene.meshworks_booldepth_value
    except Exception: pass
    try: del bpy.types.Scene.meshworks_autoclean
    except Exception: pass
    try: del bpy.types.Scene.meshworks_autoshade
    except Exception: pass
    try:
        from . import nt as _nt
        _nt.unregister()
    except Exception: pass
    try: del bpy.types.Scene.meshworks_knife_through
    except Exception: pass
    try: del bpy.types.Scene.meshworks_exact_cutters
    except Exception: pass
    for _k in _MENU_TWINS:
        try: delattr(bpy.types.WindowManager, _k)
        except Exception: pass
    try:
        del bpy.types.WindowManager.meshworks_mirror_active
    except Exception:
        pass
    try:
        del bpy.types.WindowManager.meshworks_mirror_active_name
    except Exception:
        pass
    try:
        del bpy.types.WindowManager.meshworks_array_mod
    except Exception:
        pass
