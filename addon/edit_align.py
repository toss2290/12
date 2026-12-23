'''Align pie — Edit Mode, Alt + A (Ryuu, 2026-11-03: "a line tool like we have with machine tools, a line pie ... Just
don't fucking copy that shit ... Maybe we can actually improve on it ... alignment should work off of ... the way you
looking at the mesh ... From the view perspective, and the line to left, right, top, bottom to the last selected. It's
edge, vertical, face, doesn't matter").

The picked verts lined up with the LAST thing picked — a vert, or an edge's or a face's own left / right / top / bottom
side as you look at it — along the mesh's own axis nearest that way on screen (so the line comes out straight even in a
tilted view). Nothing last picked, or the last pick all that's picked (one face alone): the picked verts' own leftmost /
rightmost / ... . The last pick's own verts stay.
Straight by default; Shift as you pick: they slide along the surface to the line instead (a round part keeps its curve —
his pick). Also Straighten (onto the line between the two ends), and the Tab pie's Flatten moved here
(meshworks.flatten with its Preserve Walls box), both grey buttons under the four. With MACHIN3tools' own align pie in,
Alt + A is its (never two on one key). (Middle Across / Middle Up came out, Ryuu 2026-11-03: "middle across does
exactly the same ... as align to left ... a waste of space": with a vert picked last, as he works, they did Left's and
Bottom's job; this pie's own Flatten made way for the Tab pie's.)'''
import bmesh
import bpy
from bpy.types import Menu, Operator
from mathutils import Vector

_SIDES = (('LEFT', 'Left', "Line up on the last pick's left side"),
          ('RIGHT', 'Right', "Line up on the last pick's right side"),
          ('TOP', 'Top', "Line up on the last pick's top"),
          ('BOTTOM', 'Bottom', "Line up on the last pick's bottom"),
          ('STRAIGHTEN', 'Straighten', 'Put them on a straight line between the ends'))
_ACROSS = {'LEFT', 'RIGHT'}


def _view_axes(context, obj):
    '''The mesh's own axes nearest the screen's right and up, each signed to point that way (object space).'''
    rot = context.region_data.view_rotation
    right = rot @ Vector((1.0, 0.0, 0.0))
    up = rot @ Vector((0.0, 1.0, 0.0))
    axes = (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)))
    # each mesh axis as it runs in the world (its scale left out), matched to the screen's right / up there — the view
    # taken into the mesh's space through the inverse matrix skewed the angles by an uneven scale: a part scaled (3, 1, 1)
    # and turned 35 deg lined Right up along its Y (debug 2026-12-04)
    m3 = obj.matrix_world.to_3x3()
    ws = [(m3 @ a).normalized() for a in axes]
    i = max(range(3), key=lambda k: abs(right.dot(ws[k])))
    j = max((k for k in range(3) if k != i), key=lambda k: abs(up.dot(ws[k])))
    return (axes[i] if right.dot(ws[i]) > 0.0 else -axes[i]), (axes[j] if up.dot(ws[j]) > 0.0 else -axes[j])


def _last_pick(bm):
    '''The last thing picked (a vert, an edge, a face) and its verts, or (None, set()).'''
    act = bm.select_history.active
    if isinstance(act, bmesh.types.BMVert):
        return act, {act}
    if isinstance(act, (bmesh.types.BMEdge, bmesh.types.BMFace)):
        return act, set(act.verts)
    return None, set()


def _merge_on_one_spot(obj, bm, moved):
    '''Verts the align put on one spot — with each other or with a vert already there — merged into one (Auto Clean on;
       Ryuu, 2026-11-03: "when you align verts and collapse them into one vert ... the auto-clean has to kick in and
       clean all these double verts"). How many went.'''
    from mathutils.kdtree import KDTree
    dist = 1e-5 * max((Vector(obj.bound_box[6]) - Vector(obj.bound_box[0])).length, 1e-6)
    verts = [v for v in bm.verts if not v.hide]
    kd = KDTree(len(verts))
    for i, v in enumerate(verts):
        kd.insert(v.co, i)
    kd.balance()
    near = {verts[i] for v in moved for _, i, _ in kd.find_range(v.co, dist)}
    if len(near) < 2:
        return 0
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=list(near), dist=dist)
    return n0 - len(bm.verts)


def _zip_round(bm, region, points):
    '''The faces round what the align moved, split where their border now touches itself (Ryuu, 2026-11-03: a step's
       face aligned onto the face beside it left the step's wall as the slot ends it held, joined by sides of no width:
       "this was aligned from this small face to the big face ... the clean mesh didn't handle the cleaning"), then
       anything gone to nothing there dissolved. region: the verts round the moved ones, from before the merge;
       points: where the moved ones went. How many touches it zipped.'''
    from mathutils.kdtree import KDTree
    from .ot import _zip_touches
    co = [abs(c) for v in bm.verts for c in v.co]
    d = max(1e-7, 2e-6 * (max(co) if co else 1.0))
    verts = bm.verts[:]
    kd = KDTree(len(verts))
    for i, v in enumerate(verts):
        kd.insert(v.co, i)
    kd.balance()
    near = {v for v in region if v.is_valid} | {verts[i] for p in points for _, i, _ in kd.find_range(p, d)}
    n = _zip_touches(bm, d, near)
    if n:
        edges = {e for v in near if v.is_valid for e in v.link_edges}
        bmesh.ops.dissolve_degenerate(bm, edges=list(edges), dist=d)
    return n


def _ends(picked):
    '''The two ends of the picked verts: a picked path's two ends, else the two farthest apart.'''
    pset = set(picked)
    ends = [v for v in picked if sum(1 for e in v.link_edges if e.other_vert(v) in pset) == 1]
    if len(ends) == 2:
        return ends
    best, far = None, -1.0
    for i, a in enumerate(picked):
        for b in picked[i + 1:]:
            d = (a.co - b.co).length_squared
            if d > far:
                best, far = (a, b), d
    return list(best)


class MESHWORKS_OT_edit_align(Operator):
    '''Line the picked points up with the last pick'''
    bl_idname = 'meshworks.edit_align'
    bl_label = 'Align'
    bl_options = {'REGISTER', 'UNDO'}

    side: bpy.props.EnumProperty(name='Side', items=_SIDES, default='LEFT')
    glide: bpy.props.BoolProperty(name='Along the Surface', default=False,
                                  description='Slide along the surface, keeping its curve')

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    @classmethod
    def description(cls, context, properties):
        side = dict((k, d) for k, _, d in _SIDES).get(properties.side)
        if side is None:
            return cls.__doc__
        return '𝗖𝗹𝗶𝗰𝗸: ' + side[0].lower() + side[1:] + '.\n𝗦𝗵𝗶𝗳𝘁+𝗰𝗹𝗶𝗰𝗸: slide along the surface'

    def invoke(self, context, event):
        self.glide = bool(event.shift)
        return self.execute(context)

    def execute(self, context):
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        picked = [v for v in bm.verts if v.select and not v.hide]
        if len(picked) < 2:
            self.report({'INFO'}, 'Align: pick two points or more (the last one is the one they line up on)')
            return {'CANCELLED'}
        act, act_verts = _last_pick(bm)
        if act_verts and not set(picked) - act_verts:
            # the last pick is all that's picked (one face in Face mode, one edge in Edge mode): it lines up on its own
            # left / right / top / bottom, as picked verts with no last pick do (Ryuu, 2026-12-01: "in face mode, you
            # should have taken reference from that face ... it's going to be the highest edge because I'm going Alt-A
            # top"; it said "nothing to move")
            act, act_verts = None, set()
        if self.side == 'STRAIGHTEN':
            a, b = _ends(picked)
            d = b.co - a.co
            if d.length < 1e-12:
                return {'CANCELLED'}
            d.normalize()
            moves = {v: a.co + d * (v.co - a.co).dot(d) for v in picked if v not in (a, b)}
        else:
            h, up = _view_axes(context, obj)
            axis = h if self.side in _ACROSS else up
            ref = act_verts or set(picked)
            cs = [q.co.dot(axis) for q in ref]
            t = min(cs) if self.side in {'LEFT', 'BOTTOM'} else max(cs)
            moves = {v: v.co + axis * (t - v.co.dot(axis)) for v in picked if v not in act_verts}
        if not moves:
            self.report({'INFO'}, 'Align: nothing to move, pick more than the last one')
            return {'CANCELLED'}
        if self.glide:
            # along the surface: each onto the curve where it meets the line (the surface as it was, TopoGlide's)
            from .topofix import _glided, _surface_as_was
            surface = _surface_as_was(obj, bm, {v: v.co.copy() for v in moves})
            for v, p in moves.items():
                if self.side == 'STRAIGHTEN':
                    q = surface.near(p)
                    moves[v] = p if q is None else q
                    continue
                # onto the surface without leaving the line's plane: each step the way to the surface, less its part
                # along the axis (a step back and forth between the two never quite lands on the surface)
                for _ in range(12):
                    q = surface.near(p)
                    if q is None:
                        break
                    d = q - p
                    d -= axis * d.dot(axis)
                    p = p + d
                    if d.length < 1e-7:
                        break
                moves[v] = p
        for v, p in moves.items():
            v.co = p
        if self.glide:
            _glided(obj, bm, surface, list(moves))
        merged = zipped = 0
        if getattr(context.scene, 'meshworks_autoclean', False):
            region = {g for v in moves for f in v.link_faces for g in f.verts}
            points = [p.copy() for p in moves.values()]
            merged = _merge_on_one_spot(obj, bm, list(moves))
            zipped = _zip_round(bm, region, points)
        bmesh.update_edit_mesh(obj.data)
        label = dict((k, l) for k, l, _ in _SIDES)[self.side]
        self.report({'INFO'}, F'Align {label}: {len(moves)} point(s)' + (' along the surface' if self.glide else '')
                    + (F', {merged} merged on one spot' if merged else '') + (', slivers removed' if zipped else ''))
        return {'FINISHED'}


class MESHWORKS_MT_align_pie(Menu):
    bl_idname = 'MESHWORKS_MT_align_pie'
    bl_label = 'Align'

    def draw(self, context):
        pie = self.layout.menu_pie()
        labels = dict((k, l) for k, l, _ in _SIDES)
        # W, E, S, N: the pie's own buttons, the quick keys (Ryuu, 2026-11-03: "The only important pie menu ... the
        # black one, is left, ... top and bottom ... and right. Because this is going to be quick access keys")
        for side, icon in (('LEFT', 'TRIA_LEFT'), ('RIGHT', 'TRIA_RIGHT'), ('BOTTOM', 'TRIA_DOWN'), ('TOP', 'TRIA_UP')):
            pie.operator(MESHWORKS_OT_edit_align.bl_idname, text=labels[side], icon=icon).side = side
        # NW, NE: room for the tools to come
        pie.separator()
        pie.separator()
        # SW Straighten, SE the Tab pie's Flatten + its Preserve Walls box: grey buttons, as the Tab pie's ("make them
        # grayish, like in this tab menu ... we're going to be able to click on flatten and check the check mark")
        pie.split().column(align=True).operator(MESHWORKS_OT_edit_align.bl_idname,
                                                text=labels['STRAIGHTEN']).side = 'STRAIGHTEN'
        row = pie.split().column(align=True).row(align=True)
        # (the scene's setting through its WindowManager twin: 2026-11-22, a Ctrl+Z across Tab put it back —
        # __init__._menu_twin)
        row.prop(context.window_manager, 'meshworks_flatten_preserve_walls', text='')
        row.operator('meshworks.flatten', text='Flatten')


class MESHWORKS_OT_align_pie_call(Operator):
    '''Open the Align pie'''
    bl_idname = 'meshworks.align_pie_call'
    bl_label = 'Align Pie'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def invoke(self, context, event):
        if hasattr(bpy.types, 'MACHIN3_MT_align_pie'):
            return {'PASS_THROUGH'}     # MACHIN3tools' own align pie: its Alt + A (never two on one key)
        bpy.ops.wm.call_menu_pie(name=MESHWORKS_MT_align_pie.bl_idname)
        return {'FINISHED'}


_CLASSES = (MESHWORKS_OT_edit_align, MESHWORKS_MT_align_pie, MESHWORKS_OT_align_pie_call)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
