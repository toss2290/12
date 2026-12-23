'''Loop select through n-gons (Ryuu, 2026-11-05: "build a simply override that click on edge and alt click selects a
loop via ngons"; his sphere's round cut: Alt + click took a third of the rim, Blender's loop stopping at the first
corner of three edges or n-gon it met). Alt + click (Shift + Alt + click: add / take away) in Edit Mode: Blender's own
loop select first — its pick of the edge under the mouse, its loop as far as it goes — then on from each end it stopped
at, along the edge that carries the loop best:
- a sharp loop (a cut's rim: its faces meet at more than 20 deg): the next sharp edge bending the same way (convex or
  concave — down a box hole's inside corner bends the other way), its faces on either side most like the loop's (a rim
  stays between the surface and the walls), the straightest on a tie;
- a smooth one: through a corner of four edges as Blender does (the one sharing no face), else straight on, the edge
  turning least (under 60 deg) that is no sharp one.
Until it meets itself (a closed loop) or finds none. Face select: Blender's own, as it was (a face loop).'''
import math

import bmesh
import bpy
from bpy import props

_SHARP = math.radians(20.0)
_SMOOTH_TURN = math.cos(math.radians(60.0))


def _faces_mismatch(e, x):
    '''How unlike the faces either side of edge x are to e's (radians, the best pairing).'''
    fe, fx = e.link_faces, x.link_faces
    if len(fe) != 2 or len(fx) != 2:
        return math.pi
    a1, a2 = fe[0].normal, fe[1].normal
    b1, b2 = fx[0].normal, fx[1].normal
    return min(a1.angle(b1, math.pi) + a2.angle(b2, math.pi), a1.angle(b2, math.pi) + a2.angle(b1, math.pi))


def next_edge(v, e):
    '''The edge carrying the loop on past v, where it came in along e — or None.'''
    others = [x for x in v.link_edges if x is not e]
    if not others:
        return None
    d = v.co - e.other_vert(v).co
    if d.length < 1e-12:
        return None
    d.normalize()
    a = e.calc_face_angle_signed(None)
    if a is None:   # an open border: on along it, the straightest
        cands = [x for x in others if len(x.link_faces) == 1]
        best = None
        for x in cands:
            dx = x.other_vert(v).co - v.co
            if dx.length < 1e-12:
                continue
            c = d.dot(dx.normalized())
            if best is None or c > best[0]:
                best = (c, x)
        return best[1] if best else None
    sharp = abs(a) > _SHARP
    if not sharp and len(v.link_edges) == 4:
        ef = set(e.link_faces)
        opp = [x for x in others if not (set(x.link_faces) & ef)]
        if len(opp) == 1:
            return opp[0]
    best = None
    for x in others:
        dx = x.other_vert(v).co - v.co
        if dx.length < 1e-12:
            continue
        c = d.dot(dx.normalized())
        ax = x.calc_face_angle_signed(None)
        if sharp:
            if ax is None or abs(ax) <= _SHARP or (ax > 0) != (a > 0):
                continue
            score = _faces_mismatch(e, x) + 0.25 * (1.0 - c)
        else:
            if ax is not None and abs(ax) > _SHARP:
                continue
            if c < _SMOOTH_TURN:
                continue
            score = 1.0 - c
        if best is None or score < best[0]:
            best = (score, x)
    return best[1] if best else None


def _ends(edges):
    '''The loop's ends: (vertex, its one loop edge) where a vertex has a single edge of the loop.'''
    count = {}
    for e in edges:
        for v in e.verts:
            count.setdefault(v, []).append(e)
    return [(v, es[0]) for v, es in count.items() if len(es) == 1]


def extend(edges, limit=None):
    '''The edges added to carry the loop of edges on from each of its ends (next_edge), till it closes or stops.'''
    loop = set(edges)
    added = []
    limit = limit or 1000000
    for _round in range(2):
        for v, e in _ends(loop):
            steps = 0
            while steps < limit:
                steps += 1
                x = next_edge(v, e)
                if x is None or x in loop:
                    break
                loop.add(x)
                added.append(x)
                v, e = x.other_vert(v), x
        if not _ends(loop):
            break
    return added


def _under_mouse(context, event, obj, edges):
    '''Of edges, the one nearest the mouse on screen (the edge Blender's own pick took is among them).'''
    from bpy_extras import view3d_utils
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None or not edges:
        return edges[0] if edges else None
    mx, my = event.mouse_region_x, event.mouse_region_y
    mw = obj.matrix_world
    best = None
    for e in edges:
        a = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ e.verts[0].co)
        b = view3d_utils.location_3d_to_region_2d(region, rv3d, mw @ e.verts[1].co)
        if a is None or b is None:
            continue
        ab = b - a
        t = 0.0 if ab.length_squared < 1e-12 else max(0.0, min(1.0, ((mx - a.x) * ab.x + (my - a.y) * ab.y)
                                                               / ab.length_squared))
        d = math.hypot(a.x + ab.x * t - mx, a.y + ab.y * t - my)
        if best is None or d < best[0]:
            best = (d, e)
    return best[1] if best else edges[0]


class MESHWORKS_OT_loop_select_through(bpy.types.Operator):
    '''𝗔𝗹𝘁+𝗰𝗹𝗶𝗰𝗸: select a loop through n-gons.\n𝗦𝗵𝗶𝗳𝘁+𝗔𝗹𝘁+𝗰𝗹𝗶𝗰𝗸: add or remove a loop'''
    bl_idname = 'meshworks.loop_select_through'
    bl_label = 'Loop Select Through N-gons'
    bl_options = {'REGISTER', 'UNDO'}

    toggle: props.BoolProperty(name='Toggle', default=False, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return (context.mode == 'EDIT_MESH' and context.edit_object is not None
                and context.edit_object.type == 'MESH')

    def invoke(self, context, event):
        if context.preferences.inputs.use_mouse_emulate_3_button:
            return {'PASS_THROUGH'}   # (Alt + click orbits there)
        ts = context.tool_settings.mesh_select_mode
        if ts[2] and not ts[1] and not ts[0]:
            # face select: a face loop, Blender's own
            try:
                return bpy.ops.mesh.loop_select('INVOKE_DEFAULT', extend=False, deselect=False, toggle=self.toggle)
            except (RuntimeError, TypeError):
                return {'PASS_THROUGH'}
        obj = context.edit_object
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        # Match edges by rounded position tuples — the bmesh re-acquires after a nested bpy.ops below and
        # element indices may shift under us (Ryuu, 2026-11-15: index-based restore wiped loop A).
        def _ekey(e):
            return tuple(sorted(v.co.to_tuple(4) for v in e.verts))
        before_edges = {_ekey(e) for e in bm.edges if e.select}
        # Several parts in Edit Mode (picked, then Tab): Blender's loop select takes the edge under the mouse on
        # whichever part it lies, and leaves the active part active — the other parts' picked edges noted too, to tell
        # after it which part it took (2026-12-04: read from the active part only, an Alt+click on another part found
        # nothing picked there and left Blender's short piece; Shift + Alt grew the active part's own picked edge
        # into its loop instead)
        def _picked(o):
            if not o.data.total_edge_sel:   # (nothing picked on it: no need to go through its edges)
                return set()
            return {_ekey(e) for e in bmesh.from_edit_mesh(o.data).edges if e.select}
        others = [(o, _picked(o)) for o in context.objects_in_mode_unique_data if o.data != me]
        # Blender's own loop select for its pick only — passes the right extend / toggle to Blender so it gets
        # the base behavior right (Shift + Alt + click = add / toggle the loop). Then we extend that loop through
        # n-gons ourselves and apply the same add / deselect to the extra edges.
        try:
            r = bpy.ops.mesh.loop_select('INVOKE_DEFAULT', extend=not self.toggle and False,
                                         deselect=False, toggle=self.toggle)
        except (RuntimeError, TypeError):
            return {'PASS_THROUGH'}
        if 'FINISHED' not in r:
            return {'CANCELLED'}
        # The part it took: a plain Alt+click leaves edges picked on that part alone (Blender clears the others),
        # Shift + Alt changes that part's alone; neither on another part: the active one, as before
        for o, was in others:
            now = _picked(o)
            if (self.toggle and now != was) or (not self.toggle and now):
                obj, me, before_edges = o, o.data, was
                break
        bm = bmesh.from_edit_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        after_edges = {_ekey(e): e for e in bm.edges if e.select}
        # What Blender changed: added or removed from before
        before_now_gone = before_edges - set(after_edges.keys())   # removed by a toggle-off
        new_in_after = set(after_edges.keys()) - before_edges       # added
        if not self.toggle:
            # A plain Alt+click: the edge under the mouse out of all Blender selected, then only its loop through
            # the n-gons — 2026-11-19: picked from what Blender changed, Alt+click on a loop already selected (or
            # after A) cleared it, and Blender's own edges off a round cut's rim stayed selected
            action = True
            picked_keys = set(after_edges.keys())
            for seq in (bm.verts, bm.edges, bm.faces):
                for el in seq:
                    el.select = False
        elif new_in_after:
            action = True   # Blender added these edges — we extend and add more
            picked_keys = new_in_after
        elif before_now_gone:
            action = False   # Blender removed these — we extend and remove more
            picked_keys = before_now_gone
        else:
            # No change detected. Fall back to the currently selected edges from Blender's pick.
            action = True
            picked_keys = set(after_edges.keys())
        # Pick the edge under the mouse out of the changed set (resolve by cursor proximity)
        picked_edges = [e for e in bm.edges if _ekey(e) in picked_keys]
        e0 = _under_mouse(context, event, obj, picked_edges)
        if e0 is None:
            return {'FINISHED'}
        loop = [e0] + extend([e0])
        # Apply the same action to the extended loop, respecting what Blender did
        for x in loop:
            x.select_set(action)
        if not action:
            # Deselecting: a vertex still on another selected edge stays selected
            for x in loop:
                for v in x.verts:
                    if any(o.select for o in v.link_edges):
                        v.select_set(True)
        bm.select_flush_mode()
        if not self.toggle:
            bm.select_history.clear()
        if action:
            bm.select_history.add(e0)
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
        return {'FINISHED'}


def register():
    bpy.utils.register_class(MESHWORKS_OT_loop_select_through)


def unregister():
    try:
        bpy.utils.unregister_class(MESHWORKS_OT_loop_select_through)
    except RuntimeError:
        pass
