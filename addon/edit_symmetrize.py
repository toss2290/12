'''Symmetrize — Edit Mode, Alt + X (Ryuu, 2026-11-03: "mirror in mesh machine ... works as a symmetry mirror in edit
mode. So you just mirror the fucking mesh to the other side ... Maybe we can actually improve on it"). Alt + X, then move
the mouse toward the side that gets the copy: once it's gone far enough it's done, no click (his "I don't want to click
anything. I just want to be Alt X, move mouse. That's it. Execution automatic."). A tiny gizmo at the centre shows the
way in the axes' colours, a dot running from the side that's copied to the side that gets it, and it stays a moment
after (his "just a tiny gizmo that shows us from which direction to which direction we are mirroring ... the colors of
the axes ... maybe an animation"). Keys before the move: P what it mirrors round — the object's origin (his default),
the 3D cursor, the world origin, the last thing picked (the Mirror pivots he asked for on 2026-11-01); X Remove Half
(the half moved toward goes); F Flip (mirrored over, not copied); S only what's picked. RMB / Esc: nothing. The middle
seam is welded and a flat leftover middle loop dissolved; the Adjust Last Operation panel changes any of it afterwards.
Round any centre the half that stays stays to the bit (only the copy and the seam move). With MESHmachine's own
Symmetrize in, Alt + X is its.'''
import math
import time

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty
from bpy.types import Operator
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector

_PIVOTS = ('ORIGIN', 'CURSOR', 'WORLD', 'LAST')
_PIVOT_NAMES = {'ORIGIN': 'Origin', 'CURSOR': '3D Cursor', 'WORLD': 'World Origin', 'LAST': 'Last Pick'}
_MODE_NAMES = {'SYMMETRIZE': 'Symmetrize', 'REMOVE': 'Remove Half', 'FLIP': 'Flip'}
_DONE = {'SYMMETRIZE': 'Symmetrized', 'REMOVE': 'Half removed', 'FLIP': 'Flipped'}
_AXES = (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)))
_DIRS = {'POSITIVE_X': (0, 1.0), 'NEGATIVE_X': (0, -1.0), 'POSITIVE_Y': (1, 1.0), 'NEGATIVE_Y': (1, -1.0),
         'POSITIVE_Z': (2, 1.0), 'NEGATIVE_Z': (2, -1.0)}
_DIR_OF = {v: k for k, v in _DIRS.items()}
_VIEW_KEYS = {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'NUMPAD_PERIOD',
              *(F'NUMPAD_{i}' for i in range(10))}
_AIM_PX = 6.0       # the gizmo shows the way once the mouse is this far from where Alt + X was pressed (x UI scale)
_FIRE_PX = 32.0     # and it's done at this far
_SHOWS = 0.2        # an axis is offered only with this much of it across the screen (one pointing at you is a guess)
_GIZMO_PX = 24.0    # the gizmo's half length (x UI scale): tiny
_FLASH_S = 0.7      # the gizmo stays this long after it's done
_DRAW = []
_FLASH = {}


def _ui():
    '''The UI scale (the OS's and Blender's own): the gizmo and the mouse distances grow with it.'''
    try:
        return bpy.context.preferences.system.ui_scale
    except Exception:
        return 1.0


def _size(obj):
    '''The mesh's own size: its bounding box's diagonal in its own space (the scale, a negative one too, left out).'''
    return max((Vector(obj.bound_box[6]) - Vector(obj.bound_box[0])).length, 1e-6)


def _pivot_co(context, obj, bm, pivot):
    '''The mirror's centre, in the mesh's own space.'''
    inv = obj.matrix_world.inverted_safe()
    if pivot == 'CURSOR':
        return inv @ context.scene.cursor.location
    if pivot == 'WORLD':
        return inv @ Vector((0.0, 0.0, 0.0))
    if pivot == 'LAST':
        act = bm.select_history.active
        if isinstance(act, bmesh.types.BMVert):
            return act.co.copy()
        if isinstance(act, bmesh.types.BMEdge):
            return (act.verts[0].co + act.verts[1].co) / 2.0
        if isinstance(act, bmesh.types.BMFace):
            return act.calc_center_median()
    return Vector((0.0, 0.0, 0.0))


def _screen_axes(region, rv3d, p, ws):
    '''Where each of the axes ws (world vectors) runs on screen at the world point p: [(index, unit 2D way)]. One
       pointing nearly straight at you is left out (its way on screen is a guess).'''
    p2 = view3d_utils.location_3d_to_region_2d(region, rv3d, p)
    vm = rv3d.view_matrix
    h = max(abs((vm @ p).z), rv3d.view_distance, 1e-6) * 1e-2
    out = []
    for i, w in enumerate(ws):
        if w.length < 1e-12:
            continue
        w = w.normalized()
        v = (vm.to_3x3() @ w).to_2d()
        if v.length < _SHOWS:
            continue
        d = None
        if p2 is not None:     # (exact at p in a perspective view too)
            q = view3d_utils.location_3d_to_region_2d(region, rv3d, p + w * h)
            if q is not None and (q - p2).length > 1e-6:
                d = (q - p2).normalized()
        out.append((i, d if d is not None else v.normalized()))
    return out


def _flick(context, obj, pivot, offset, px=_AIM_PX):
    '''The mesh axis (index, sign) the mouse's offset from where Alt + X was pressed points along on screen, or None
       (not yet px far).'''
    if offset.length < px * _ui():
        return None
    mw = obj.matrix_world
    m = offset.normalized()
    best = None
    for i, d in _screen_axes(context.region, context.region_data, mw @ pivot, [mw.to_3x3() @ a for a in _AXES]):
        for sign in (1.0, -1.0):
            score = m.dot(d * sign)
            if best is None or score > best[0]:
                best = (score, i, sign)
    return None if best is None else (best[1], best[2])


def symmetrize(obj, bm, axis, sign, pivot, mode='SYMMETRIZE', picked_only=False):
    '''Mirror over the plane through pivot square to mesh axis `axis` (0 / 1 / 2). SYMMETRIZE: the half on the -sign side
       copied onto the +sign side (the side moved toward gets the copy); REMOVE: the +sign half goes; FLIP: all (with
       picked_only, the picked part) mirrored over. Blender's own Symmetrize works round the origin only, and moving the
       mesh there and back nudges every vert, so this is its cut / copy / weld done round the pivot: the half that stays
       keeps its verts to the bit, only the copy and the seam move. None when only what's picked is asked for and
       nothing is.'''
    a = _AXES[axis] * sign
    dist = 1e-5 * _size(obj)
    if picked_only:
        geom = [v for v in bm.verts if v.select] + [e for e in bm.edges if e.select] + [f for f in bm.faces if f.select]
        if not geom:
            return None
    else:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    reflect = Matrix.Translation(pivot) @ Matrix.Diagonal(Vector([-1.0 if i == axis else 1.0 for i in range(3)] + [1.0])) \
        @ Matrix.Translation(-pivot)
    if mode == 'FLIP':
        bmesh.ops.transform(bm, matrix=reflect, verts=[g for g in geom if isinstance(g, bmesh.types.BMVert)])
        faces = [g for g in geom if isinstance(g, bmesh.types.BMFace)]
        if faces:
            bmesh.ops.reverse_faces(bm, faces=faces)
        return True
    cut = bmesh.ops.bisect_plane(bm, geom=geom, dist=dist, plane_co=pivot, plane_no=a, use_snap_center=True,
                                 clear_outer=True)
    if mode == 'REMOVE':
        return True
    kept = [g for g in cut['geom'] if g.is_valid]
    seam = [v for v in cut['geom_cut'] if isinstance(v, bmesh.types.BMVert) and v.is_valid]
    dup = bmesh.ops.duplicate(bm, geom=kept)
    bmesh.ops.transform(bm, matrix=reflect, verts=[g for g in dup['geom'] if isinstance(g, bmesh.types.BMVert)])
    bmesh.ops.reverse_faces(bm, faces=[g for g in dup['geom'] if isinstance(g, bmesh.types.BMFace)])
    vmap = dup['vert_map']
    bmesh.ops.weld_verts(bm, targetmap={vmap[v]: v for v in seam if v in vmap})
    # the seam: where it runs between faces that lie flat across it, it goes (its verts left in line with it too)
    mid = [v for v in seam if v.is_valid]
    mid_set = set(mid)
    edges = list({e for v in mid for e in v.link_edges if e.other_vert(v) in mid_set and len(e.link_faces) == 2})
    if edges:
        bm.normal_update()
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(0.05), use_dissolve_boundaries=False, verts=mid,
                                 edges=edges, delimit={'NORMAL', 'MATERIAL', 'SEAM', 'SHARP'})
    return True


class MESHWORKS_OT_edit_symmetrize(Operator):
    '''Move the mouse toward the side that gets the copy'''
    bl_idname = 'meshworks.edit_symmetrize'
    bl_label = 'Symmetrize'
    bl_options = {'REGISTER', 'UNDO'}

    # every Alt + X starts afresh (round the origin, Symmetrize, all of it); Adjust Last Operation changes them after
    direction: EnumProperty(name='Toward', description='The side that gets the copy',
                            items=[(k, ('+' if s > 0 else '-') + 'XYZ'[i], '') for k, (i, s) in _DIRS.items()],
                            default='POSITIVE_X', options={'SKIP_SAVE'})
    pivot: EnumProperty(name='Round', description='What it mirrors round',
                        items=[(k, _PIVOT_NAMES[k], '') for k in _PIVOTS], default='ORIGIN', options={'SKIP_SAVE'})
    mode: EnumProperty(name='Mode', items=[(k, n, '') for k, n in _MODE_NAMES.items()], default='SYMMETRIZE',
                       options={'SKIP_SAVE'})
    picked_only: BoolProperty(name='Only Picked', description="Only what's picked", default=False,
                              options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    def invoke(self, context, event):
        if hasattr(bpy.types, 'MACHIN3_OT_symmetrize'):
            return {'PASS_THROUGH'}     # MESHmachine's own Symmetrize: its Alt + X (never two on one key)
        if context.region is None or context.region_data is None:
            return {'CANCELLED'}
        self.obj = context.edit_object
        self.bm = bmesh.from_edit_mesh(self.obj.data)
        self.rptr = context.region.as_pointer()
        self.start = Vector((event.mouse_region_x, event.mouse_region_y))
        self.dir = None
        self.rearm = False
        self._timer = None
        self._update(context, event)
        _DRAW.append(bpy.types.SpaceView3D.draw_handler_add(_draw, (self,), 'WINDOW', 'POST_PIXEL'))
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(1.0 / 40.0, window=context.window)   # (the dot runs)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        axis, sign = _DIRS[self.direction]
        if symmetrize(obj, bm, axis, sign, _pivot_co(context, obj, bm, self.pivot), self.mode,
                      self.picked_only) is None:
            self.report({'WARNING'}, 'Nothing picked')
            return {'CANCELLED'}
        bmesh.update_edit_mesh(obj.data)
        self.report({'INFO'}, F'{_DONE[self.mode]} round the {_PIVOT_NAMES[self.pivot]}')
        return {'FINISHED'}

    def _offset(self, event):
        return Vector((event.mouse_region_x, event.mouse_region_y)) - self.start

    def _update(self, context, event):
        self.co = _pivot_co(context, self.obj, self.bm, self.pivot)
        self.dir = _flick(context, self.obj, self.co, self._offset(event))
        if context.area is None:
            return
        if self.dir is None:
            way = '— move the mouse toward the side that gets it'
        else:
            i, s = self.dir
            to, fro = ('+' if s > 0 else '-') + 'XYZ'[i], ('-' if s > 0 else '+') + 'XYZ'[i]
            way = F'{fro} to {to}' if self.mode == 'SYMMETRIZE' else to
        centre = _PIVOT_NAMES[self.pivot]
        if self.pivot == 'LAST' and self.bm.select_history.active is None:
            centre += ' (nothing picked: the origin)'
        context.area.header_text_set(
            F'{_MODE_NAMES[self.mode]} {way} · P round: {centre} · X remove half · F flip · S only picked'
            F'{": on" if self.picked_only else ""} · right-click / Esc: cancel')
        context.area.tag_redraw()

    def modal(self, context, event):
        if event.type == 'TIMER':
            if context.area is not None:
                context.area.tag_redraw()       # (the gizmo's dot)
            return {'PASS_THROUGH'}
        if event.type in _VIEW_KEYS or event.type.startswith('NDOF'):
            self.rearm = True                   # the view moves as ever; the mouse's way counts again from after it
            return {'PASS_THROUGH'}
        if event.type == 'MOUSEMOVE':
            if self.rearm:
                self.start = Vector((event.mouse_region_x, event.mouse_region_y))
                self.rearm = False
            self._update(context, event)
            if self.dir is not None and self._offset(event).length >= _FIRE_PX * _ui():
                return self._go(context)        # far enough: done, no click
        elif event.value != 'PRESS' or event.is_repeat:
            pass                                # (a held key's repeats don't toggle it again)
        elif event.type == 'P':
            self.pivot = _PIVOTS[(_PIVOTS.index(self.pivot) + 1) % len(_PIVOTS)]
            self._update(context, event)
        elif event.type in {'X', 'F'}:
            want = 'REMOVE' if event.type == 'X' else 'FLIP'
            self.mode = 'SYMMETRIZE' if self.mode == want else want
            self._update(context, event)
        elif event.type == 'S':
            self.picked_only = not self.picked_only
            self._update(context, event)
        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
            if self.dir is not None:
                return self._go(context)        # (a click on the way there does it at once)
        elif event.type in {'RIGHTMOUSE', 'ESC'}:
            self._end(context)
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def _go(self, context):
        self._end(context)
        self.direction = _DIR_OF[self.dir]
        ret = self.execute(context)
        if 'FINISHED' in ret:
            _flash(self.obj, self.co, self.dir, self.mode)
        return ret

    def _end(self, context):
        while _DRAW:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_DRAW.pop(), 'WINDOW')
            except Exception:
                pass
        if getattr(self, '_timer', None) is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if context.area is not None:
            context.area.header_text_set(None)
            context.area.tag_redraw()
        # the run's edit mesh let go — 2026-11-21: kept on the finished operator, a modal Ctrl+B and Tab out left it on
        # freed memory, and Blender 5.3 crashed when the operator history let the operator go (at an Add > Cube)
        self.bm = None


def _center(region, rv3d, p):
    '''The world point p on screen, or None off it (or behind the view).'''
    q = view3d_utils.location_3d_to_region_2d(region, rv3d, p)
    if q is None or not (0.0 <= q.x <= region.width and 0.0 <= q.y <= region.height):
        return None
    return q


def _axis_colors():
    '''The theme's axis colours (the viewport's own gizmos'), Blender's defaults if the theme can't be read.'''
    try:
        ui = bpy.context.preferences.themes[0].user_interface
        return tuple(tuple(c)[:3] for c in (ui.axis_x, ui.axis_y, ui.axis_z))
    except Exception:
        return ((1.0, 0.2, 0.322), (0.545, 0.863, 0.0), (0.157, 0.565, 1.0))


def _gizmo(c, axes, way, mode, phase, alpha=1.0):
    '''The tiny gizmo at c (screen px): the mesh's axes short and faint in their colours; the way it mirrors bold, from
       the side that's copied to the side that gets it, with a head there (Remove Half: a cross, that half goes; Flip: a
       head at both ends) and a dot running along it (phase 0-1, None: no dot).'''
    import gpu
    from gpu_extras.batch import batch_for_shader
    from .ot import _draw_wide
    k = _ui()
    L = _GIZMO_PX * k
    cols = _axis_colors()
    fill = gpu.shader.from_builtin('UNIFORM_COLOR')

    def v3(q):
        return (q[0], q[1], 0.0)

    def tris(pts, col):
        fill.bind()
        fill.uniform_float('color', col)
        batch_for_shader(fill, 'TRIS', {'pos': [v3(q) for q in pts]}).draw(fill)

    def disc(at, r, col):
        ring = [at + Vector((math.cos(j * math.pi / 6.0), math.sin(j * math.pi / 6.0))) * r for j in range(12)]
        tris([q for j in range(12) for q in (at, ring[j], ring[(j + 1) % 12])], col)

    blend = gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    try:
        for i, d in axes:
            if way is None or way[0] != i:
                _draw_wide('LINES', [v3(c - d * L * 0.6), v3(c + d * L * 0.6)], 1.5, (*cols[i], 0.45 * alpha))
        on = None if way is None else next((d for i, d in axes if i == way[0]), None)
        if on is not None:
            col = (*cols[way[0]], alpha)
            d = on * way[1]
            n = Vector((-d.y, d.x))
            src, dst = c - d * L, c + d * L
            _draw_wide('LINES', [v3(src), v3(dst)], 3.0, col)

            def head(at, u):
                side = Vector((-u.y, u.x)) * 5.0 * k
                tris([at + u * 7.0 * k, at - u * 2.0 * k + side, at - u * 2.0 * k - side], col)
            if mode == 'REMOVE':
                r = 4.5 * k
                _draw_wide('LINES', [v3(dst + (d + n) * r), v3(dst - (d + n) * r), v3(dst + (d - n) * r),
                                     v3(dst - (d - n) * r)], 2.0, col)
            else:
                head(dst, d)
                if mode == 'FLIP':
                    head(src, -d)
            if phase is not None:
                if mode == 'FLIP':
                    at, fade = src.lerp(dst, 1.0 - abs(2.0 * phase - 1.0)), 1.0
                elif mode == 'REMOVE':
                    at, fade = c.lerp(dst, phase), 1.0 - phase
                else:
                    at, fade = src.lerp(dst, phase), min(1.0, 4.0 * min(phase, 1.0 - phase) + 0.25)
                disc(at, 3.0 * k, (1.0, 1.0, 1.0, 0.9 * alpha * fade))
        disc(c, 2.5 * k, (1.0, 1.0, 1.0, 0.85 * alpha))
    finally:
        gpu.state.blend_set(blend)


def _draw(op):
    '''The gizmo while it waits for the mouse: at the centre (at the mouse when the centre's off screen), in the view it
       started in.'''
    context = bpy.context
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None:
        return
    try:
        if region.as_pointer() != op.rptr:
            return
        obj, co, way, mode, start = op.obj, op.co, op.dir, op.mode, op.start
        mw = obj.matrix_world
    except ReferenceError:
        return
    p = mw @ co
    _gizmo(_center(region, rv3d, p) or start, _screen_axes(region, rv3d, p, [mw.to_3x3() @ a for a in _AXES]), way,
           mode, (time.perf_counter() * 1.4) % 1.0)


def _flash(obj, co, way, mode):
    '''The gizmo for a moment after it's done: the dot runs the way once, then it fades.'''
    mw = obj.matrix_world
    _FLASH.update(p=mw @ co, ws=[mw.to_3x3() @ a for a in _AXES], way=way, mode=mode, t0=time.perf_counter())
    if 'handle' not in _FLASH:
        _FLASH['handle'] = bpy.types.SpaceView3D.draw_handler_add(_draw_flash, (), 'WINDOW', 'POST_PIXEL')
    if not bpy.app.timers.is_registered(_flash_tick):
        bpy.app.timers.register(_flash_tick, first_interval=1.0 / 60.0)


def _draw_flash():
    context = bpy.context
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None or 't0' not in _FLASH:
        return
    c = _center(region, rv3d, _FLASH['p'])
    if c is None:
        return
    e = time.perf_counter() - _FLASH['t0']
    run = _FLASH_S * 0.6
    _gizmo(c, _screen_axes(region, rv3d, _FLASH['p'], _FLASH['ws']), _FLASH['way'], _FLASH['mode'],
           e / run if e < run else None, alpha=1.0 if e < run else max(0.0, 1.0 - (e - run) / (_FLASH_S - run)))


def _tag_views():
    for win in bpy.context.window_manager.windows:
        screen = getattr(win, 'screen', None)
        for area in (screen.areas if screen else ()):
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _flash_tick():
    if 't0' in _FLASH and time.perf_counter() - _FLASH['t0'] < _FLASH_S:
        _tag_views()
        return 1.0 / 60.0
    _flash_stop()
    return None


def _flash_stop():
    h = _FLASH.pop('handle', None)
    if h is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
        except Exception:
            pass
    _FLASH.clear()
    try:
        _tag_views()
    except Exception:
        pass


_CLASSES = (MESHWORKS_OT_edit_symmetrize,)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    while _DRAW:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW.pop(), 'WINDOW')
        except Exception:
            pass
    _flash_stop()
    if bpy.app.timers.is_registered(_flash_tick):
        bpy.app.timers.unregister(_flash_tick)
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
