'''To Shape (Ryuu, 2026-11-04: "two shape", a HardOps To_Shape-like box round the selection; 2026-11-02: "allow people
to create like a shape that's going to be allowing them to link everything to that shape, grab the shape and scale
everything to a specific dimensions that they require. For example, for 3D printing ... a ToShape kind of a box and
you can scale it ... up and down, which will show you dimensions"; 2026-11-08: "Yes, build it").

Q menu > To Shape (Object Mode): a box round the picked objects as they show (modifiers in; their shown children too),
turned as the active one, and the picked objects parented to it. Then the mouse sizes the box and everything with it:
right bigger, left smaller (Shift slower), the box's length / width / height live by its sides in the scene's units.
A number typed (in the scene's Length unit) is the longest side exactly. A click (Space, Enter) keeps it; a right-click
puts everything back. The box stays: Q > To Shape with it active sizes it again, and Blender's own S or the N panel's
Dimensions size it too.

The box is edges only, drawn as its bounds: a cut, Bool Snap or a cable pressed on the model inside goes straight
through it (Scene.ray_cast hits a box with faces whatever its display), it never renders, and an export gets no
faces from it. Our own build: no HardOps code.'''
import math

import bpy
import numpy as np
from bpy import types
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector, geometry

from . import ot
from . import qui as _qui

TAG = 'mw_shape'
NAME = 'MW Shape'
_DOUBLE_PX = 250.0   # mouse travel (UI pixels) that doubles the box, right, or halves it, left
_GEOMETRY = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META', 'CURVES', 'POINTCLOUD', 'VOLUME', 'GREASEPENCIL'}
_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_DIGITS = {'ZERO': '0', 'ONE': '1', 'TWO': '2', 'THREE': '3', 'FOUR': '4', 'FIVE': '5', 'SIX': '6', 'SEVEN': '7',
           'EIGHT': '8', 'NINE': '9', 'NUMPAD_0': '0', 'NUMPAD_1': '1', 'NUMPAD_2': '2', 'NUMPAD_3': '3',
           'NUMPAD_4': '4', 'NUMPAD_5': '5', 'NUMPAD_6': '6', 'NUMPAD_7': '7', 'NUMPAD_8': '8', 'NUMPAD_9': '9'}

# Persistent top-bar settings (Ryuu 2026-11-14: "these settings have to be persistent, okay?"). Stored on the Window
# Manager so they outlive each Smart Scale invocation and don't travel with the .blend (they're UI, not scene data).
# Four units in play: cm, m, in, ft. Each remembers its own increment (Ryuu 2026-11-14 "we need centimeters, meters,
# inches, feet. ... dimensions should follow what is actually selected"). The active unit comes from the length_unit
# button the user clicked, not just system cm/in.
_INC_PRESET_COUNTS = (1, 2, 5, 10, 25, 50, 100)
_UNIT_INFO = {
    # length_unit name  : (symbol, metres per step, default count, WM slot)
    'CENTIMETERS': ('cm', 0.01,   10.0, 'mw_ss_inc_cm_count'),
    'METERS':      ('m',  1.0,     1.0, 'mw_ss_inc_m_count'),
    'INCHES':      ('in', 0.0254,  1.0, 'mw_ss_inc_in_count'),
    'FEET':        ('ft', 0.3048,  1.0, 'mw_ss_inc_ft_count'),
}
_UNIT_KEYS = ('CENTIMETERS', 'METERS', 'INCHES', 'FEET')
_UNIT_TO_BTN = {'CENTIMETERS': 'cm', 'METERS': 'm', 'INCHES': 'in', 'FEET': 'ft'}
_BTN_TO_UNIT = {v: k for k, v in _UNIT_TO_BTN.items()}
_IMPERIAL_UNITS = {'INCHES', 'FEET'}


def _active_length_unit(context):
    '''The current length unit in a form we understand (CENTIMETERS / METERS / INCHES / FEET). Falls back to cm /
       in when the scene is on ADAPTIVE or another unit we don't track.'''
    us = context.scene.unit_settings
    lu = getattr(us, 'length_unit', 'ADAPTIVE')
    if lu in _UNIT_INFO:
        return lu
    return 'INCHES' if us.system == 'IMPERIAL' else 'CENTIMETERS'


def _active_unit_m(context):
    return _UNIT_INFO[_active_length_unit(context)][1]


def _active_unit_sym(context):
    return _UNIT_INFO[_active_length_unit(context)][0]


def _inc_count_get(context):
    unit = _active_length_unit(context)
    _sym, _m, default, key = _UNIT_INFO[unit]
    return float(bpy.context.window_manager.get(key, default))


def _inc_count_set(context, count):
    unit = _active_length_unit(context)
    key = _UNIT_INFO[unit][3]
    bpy.context.window_manager[key] = float(count)


def _inc_metres(context):
    return _inc_count_get(context) * _active_unit_m(context)


def _wm_prefs():
    wm = bpy.context.window_manager
    return {
        'uniform': bool(wm.get('mw_ss_uniform', False)),
        'snap': bool(wm.get('mw_ss_snap', False)),
    }


def _wm_set(**kw):
    wm = bpy.context.window_manager
    for k, v in kw.items():
        wm['mw_ss_' + k] = v


def _increment_label(context):
    '''Label for the inc button, in the active unit (reads the per-unit stored count).'''
    v = _inc_count_get(context)
    sym = _active_unit_sym(context)
    if abs(v - round(v)) < 1e-3:
        return F'{int(round(v))} {sym}'
    return F'{v:g} {sym}'


# ---------------------------------------------------------------------------
# Snap-increment dropdown (click on the Increment button)
# ---------------------------------------------------------------------------

class MESHWORKS_OT_smart_scale_pick_inc(bpy.types.Operator):
    '''Pick a snap step for Smart Scale'''
    bl_idname = 'meshworks.smart_scale_pick_inc'
    bl_label = 'Pick Snap Increment'
    bl_options = {'INTERNAL'}
    count: bpy.props.FloatProperty(default=1.0)

    def execute(self, context):
        _inc_count_set(context, self.count)
        return {'FINISHED'}


class MESHWORKS_MT_smart_scale_inc(bpy.types.Menu):
    bl_idname = 'MESHWORKS_MT_smart_scale_inc'
    bl_label = 'Snap Increment'

    def draw(self, context):
        layout = self.layout
        sym = _active_unit_sym(context)
        for n in _INC_PRESET_COUNTS:
            op = layout.operator('meshworks.smart_scale_pick_inc', text=F'{n} {sym}', icon='NONE')
            op.count = float(n)


def is_shape(ob):
    '''A To Shape box.'''
    try:
        return ob is not None and ob.type == 'MESH' and bool(ob.get(TAG))
    except ReferenceError:
        return False


def _counts(ob, view_layer):
    '''Is ob part of what the box goes round: shown, with geometry, a solid (not a cutter or helper drawn as wire or
       bounds), not a box itself.'''
    try:
        return (ob.type in _GEOMETRY and ob.visible_get(view_layer=view_layer)
                and ob.display_type not in {'WIRE', 'BOUNDS'} and not is_shape(ob))
    except (ReferenceError, RuntimeError):
        return False


def _points(ob_eval, mw):
    '''An evaluated object's points in world space (n x 3): a mesh's every vertex, anything else its bounds' corners.'''
    pts = None
    if ob_eval.type == 'MESH':
        me = ob_eval.data
        n = len(me.vertices)
        if n:
            co = np.empty(n * 3, dtype=np.float32)
            me.vertices.foreach_get('co', co)
            pts = co.reshape(-1, 3).astype(np.float64)
    if pts is None:
        bb = getattr(ob_eval, 'bound_box', None)
        if not bb:
            return None
        pts = np.array([tuple(c) for c in bb], dtype=np.float64)
    m = np.array(mw, dtype=np.float64)
    return pts @ m[:3, :3].T + m[:3, 3]


def _bounds(context, objs, rot):
    '''(min, max) of everything objs show (instances, a cable's geometry nodes and all), in the frame turned by rot
       (3 x 3), or None.'''
    dg = context.evaluated_depsgraph_get()
    keys = {o.name_full for o in objs}
    r = np.array(rot, dtype=np.float64)
    lo = hi = None
    for inst in dg.object_instances:
        owner = inst.parent if inst.is_instance else inst.object
        if owner is None or owner.original.name_full not in keys:
            continue
        pts = _points(inst.object, inst.matrix_world)
        if pts is None or not len(pts):
            continue
        loc = pts @ r   # rows: rot^T @ p
        a, b = loc.min(axis=0), loc.max(axis=0)
        lo = a if lo is None else np.minimum(lo, a)
        hi = b if hi is None else np.maximum(hi, b)
    if lo is None:
        return None
    return Vector(lo.tolist()), Vector(hi.tolist())


def _typed_length(context, n):
    '''A number typed, in the scene's Length unit (Adaptive: metres, feet in Imperial), as Blender units.'''
    us = context.scene.unit_settings
    if us.system == 'NONE':
        return n
    fixed = ot._FIXED_LENGTH_UNITS.get(getattr(us, 'length_unit', 'ADAPTIVE'))
    metres = n * (fixed[0] if fixed is not None else (0.3048 if us.system == 'IMPERIAL' else 1.0))
    return metres / us.scale_length if us.scale_length > 0.0 else metres


def _unit_symbol(context):
    us = context.scene.unit_settings
    if us.system == 'NONE':
        return ''
    fixed = ot._FIXED_LENGTH_UNITS.get(getattr(us, 'length_unit', 'ADAPTIVE'))
    if fixed is not None:
        return fixed[1]
    return "'" if us.system == 'IMPERIAL' else 'm'


def _snap_increment(context):
    '''Snap step for Ctrl+scroll in the paused top bar (Ryuu 2026-11-14: "control, it's going to start snapping to
       increments... a full inch, a full 10 centimeters"). In metres.'''
    us = context.scene.unit_settings
    if us.system == 'IMPERIAL':
        return 0.0254   # 1 inch
    return 0.1   # 10 cm


def _snap_step(value, inc, direction):
    '''Jump value to the next whole increment up or down. Handles cases where value already sits on one.'''
    if inc <= 0.0:
        return value
    n = round(value / inc)
    cur = n * inc
    if direction > 0:
        return (n + 1) * inc if abs(value - cur) < inc * 1e-3 else max(cur, value)
    return (n - 1) * inc if abs(value - cur) < inc * 1e-3 else min(cur, value)


def _own_transform(o):
    '''o's own location, rotation (its mode, every form of it) and scale: what its N panel shows.'''
    return (o.location.copy(), o.rotation_mode, o.rotation_euler.copy(), o.rotation_quaternion.copy(),
            tuple(o.rotation_axis_angle), o.scale.copy())


def _set_own_transform(o, own):
    '''o's own transform put back field by field: set from a matrix, Blender splits a mirrored part's one negative
       scale into a 180 degree turn and -1 on every axis (fuzz, 2026-12-04: Smart Scale's right-click left one so).'''
    o.location, o.rotation_mode, o.rotation_euler, o.rotation_quaternion, o.rotation_axis_angle, o.scale = own


class MESHWORKS_OT_to_shape(types.Operator):
    '''A box round the picked objects: size them to an exact length'''
    bl_idname = 'meshworks.to_shape'
    bl_label = 'Smart Scale'  # renamed from To Shape 2026-11-14 (Ryuu)
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.mode == 'OBJECT' and bool(context.selected_objects)
                and context.area is not None and context.area.type == 'VIEW_3D')

    def invoke(self, context, event):
        if context.region is None or context.region_data is None:
            return {'CANCELLED'}
        vl = context.view_layer
        act = context.active_object
        self._sel = [o for o in context.selected_objects]
        self._act = act
        self._kids = []   # (object, parent, its type, bone, parent inverse, own transform) of what was parented
        self._made = False
        if is_shape(act) and act.select_get():
            box = act   # the box again: size it
        else:
            picked = [o for o in self._sel if not is_shape(o)]
            if not picked:
                return {'CANCELLED'}
            counted = []
            for o in picked:
                for x in [o] + list(o.children_recursive):
                    if x not in counted and _counts(x, vl):
                        counted.append(x)
            frame = act if act in picked else None
            rot = (frame.matrix_world.to_quaternion().to_matrix() if frame is not None else Matrix.Identity(3))
            got = _bounds(context, counted, rot) if counted else None
            if got is None:
                self.report({'WARNING'}, 'Nothing to measure')
                return {'CANCELLED'}
            lo, hi = got
            half = (hi - lo) * 0.5
            mid = rot @ ((lo + hi) * 0.5)
            box = self._make_box(context, half, Matrix.Translation(mid) @ rot.to_4x4(),
                                 frame if frame is not None else picked[0])
            self._made = True
            inv = box.matrix_world.inverted()
            tops = [o for o in picked if not any(p in picked for p in self._ancestors(o))]
            for o in tops:
                self._kids.append((o, o.parent, o.parent_type, o.parent_bone, o.matrix_parent_inverse.copy(),
                                   _own_transform(o)))
                mw = o.matrix_world.copy()
                # where it was, now the box's child: what it hung from (its parent) goes into the parent inverse and
                # its own location / rotation / scale stay as typed (_set_own_transform: from a matrix, a mirrored
                # part's scale splits)
                pinv = inv
                if o.parent is not None:
                    try:
                        pinv = inv @ mw @ o.matrix_basis.inverted()
                    except ValueError:   # (a zero scale) set from its matrix below, as before
                        pinv = None
                o.parent = box   # (Blender resets the parent inverse here)
                if o.parent_type != 'OBJECT':
                    o.parent_type = 'OBJECT'
                o.matrix_parent_inverse = inv if pinv is None else pinv
                if pinv is None:
                    o.matrix_world = mw
            for o in self._sel:
                o.select_set(False)
            box.select_set(True)
            vl.objects.active = box
        self._box = box
        self._s0 = box.scale.copy()
        # the box as it was, for a right-click (_s0 is the mouse's baseline: a Tab resume rebases it, and a face
        # drag moves the box too; 0.4 round 1: RMB put back neither)
        self._loc_start, self._scale_start = box.location.copy(), box.scale.copy()
        vs = box.data.vertices
        if len(vs):
            co = np.empty(len(vs) * 3, dtype=np.float32)
            vs.foreach_get('co', co)
            co = co.reshape(-1, 3)
            self._lo, self._hi = Vector(co.min(axis=0).tolist()), Vector(co.max(axis=0).tolist())
        else:
            self._lo = self._hi = Vector()
        self._f = self._f0 = 1.0
        self._x0, self._shift = event.mouse_x, bool(event.shift)
        self._typed = ''
        self._pressed = False
        self._show_keys = _qui.key_panels_shown()
        # Phase 1 (Ryuu 2026-11-14): Tab pauses the modal — mouse stops scaling, cursor becomes free so the user
        # can move it up to a top bar (Phase 2+ will make that bar interactive). Tab again resumes scaling.
        self._paused = False
        self._last_mx = event.mouse_region_x
        self._last_my = event.mouse_region_y
        self._field_rects = {}        # axis index -> (x1, y1, x2, y2) for scroll hit-testing
        self._button_rects = {}       # 'uniform' | 'cm' | 'in' | 'snap' | 'inc' -> rect for click hit-testing
        self._dropdown_open = False   # sticky inc dropdown (Ryuu 2026-11-14: "when you click it, you should stay on")
        self._dropdown_rects = {}     # preset count -> rect for dropdown hit-testing
        # Phase 3 — top-bar modes, loaded from persistent WM settings (Ryuu 2026-11-14: "these settings have to be
        # persistent, okay? So when I leave the scaling feature and go to another one, I don't want to just take
        # this shit on again").
        p = _wm_prefs()
        self._uniform = p['uniform']
        self._snap = p['snap']
        # Phase 4 — full text-input behaviour on L/W/H and Inc (Ryuu 2026-11-14 "drag... Ctrl A... clicking between
        # 5 and 3... backspace... delete"). Cursor position + selection anchor track like a browser input.
        self._editing_axis = None     # None | 0 | 1 | 2 | 'inc'
        self._field_typed = ''
        self._field_replace_on_first = False   # kept for the inc-draw's label fallback
        self._cursor_pos = 0                   # int char index [0, len(_field_typed)]
        self._sel_anchor = None                # None = no selection; else int paired with _cursor_pos
        self._dragging_sel = False             # LMB down inside the field + moving
        # Phase 5 — face dots on the bounding box when paused. Drag one to resize that face.
        self._face_dot_hits = {}               # '+X' | '-X' | … → (sx, sy, hit_radius)
        self._dragging_face = None             # dict with drag state or None
        self._hud = bpy.types.SpaceView3D.draw_handler_add(self._draw, (context,), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    @staticmethod
    def _ancestors(o):
        p = o.parent
        while p is not None:
            yield p
            p = p.parent

    @staticmethod
    def _make_box(context, half, matrix, home):
        '''The box: 8 corners, 12 edges, no faces, in home's collections (the scene's if none).'''
        me = bpy.data.meshes.new(NAME)
        me.from_pydata([(sx * half.x, sy * half.y, sz * half.z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                       _EDGES, [])
        me.update()
        box = bpy.data.objects.new(NAME, me)
        cols = [c for c in home.users_collection if not getattr(c, 'library', None)] or [context.scene.collection]
        for col in cols:
            col.objects.link(box)
        box[TAG] = 1
        box.display_type = 'BOUNDS'
        box.hide_render = True
        box.matrix_world = matrix
        return box

    # ---- size ----------------------------------------------------------------------------------------------------

    def _dims(self):
        '''The box's length / width / height now (its own axes).'''
        s = self._box.scale
        d = self._hi - self._lo
        return Vector((abs(d.x * s.x), abs(d.y * s.y), abs(d.z * s.z)))

    def _set_factor(self, f):
        self._f = min(max(f, 1e-4), 1e4)
        self._box.scale = self._s0 * self._f

    def _adjust_axis(self, context, axis, direction, event):
        '''Scroll one axis. Step is ALWAYS the increment value (what the inc button shows), additively — so if the
           increment reads "2 cm", a scroll tick changes the dimension by exactly 2 cm (Ryuu 2026-11-14: "it's set
           to 2 centimeters. Should go by 2").
           - Ctrl  : × 10 the step (bigger jumps)
           - Shift : × 0.1 the step (fine)
           Lock on = all three dimensions keep their ratio (scale by new/old factor). Lock off = only this axis.'''
        try:
            d = self._dims()
        except ReferenceError:
            return
        cur = d[axis]
        bbase = self._hi - self._lo
        if abs(bbase[axis]) < 1e-9:
            return
        step_m = _inc_metres(context)
        if event.ctrl:
            step_m *= 10.0
        elif event.shift:
            step_m *= 0.1
        if self._snap:
            # Snap on: round to the nearest grid line then step (so values align to multiples of the increment).
            n_grid = round(cur / step_m)
            new = (n_grid + direction) * step_m if abs(cur - n_grid * step_m) < step_m * 1e-3 else \
                  (n_grid * step_m if direction < 0 else (n_grid + 1) * step_m)
        else:
            new = cur + direction * step_m
        new = max(new, 1e-5)
        factor = new / cur if cur > 1e-9 else 1.0
        s = self._box.scale.copy()
        if self._uniform:
            s = s * factor
        else:
            s[axis] = new / abs(bbase[axis])
        self._box.scale = s

    def _axis_under_cursor(self, event):
        '''Hit-test the three field rects stored by the last _draw_top_bar pass.'''
        rects = getattr(self, '_field_rects', None)
        if not rects:
            return None
        mx, my = event.mouse_region_x, event.mouse_region_y
        for axis, (x1, y1, x2, y2) in rects.items():
            if x1 <= mx <= x2 and y1 <= my <= y2:
                return axis
        return None

    def _dropdown_item_under_cursor(self, event):
        '''Hit-test the sticky dropdown items. Returns the preset count or None.'''
        rects = getattr(self, '_dropdown_rects', None)
        if not rects:
            return None
        mx, my = event.mouse_region_x, event.mouse_region_y
        for count, (x1, y1, x2, y2) in rects.items():
            if x1 <= mx <= x2 and y1 <= my <= y2:
                return count
        return None

    def _on_bar(self, event):
        '''True when the cursor is anywhere inside the top-bar region (over fields, toggles, or the backdrop gap).'''
        mx, my = event.mouse_region_x, event.mouse_region_y
        all_rects = list(self._field_rects.values()) + list(self._button_rects.values())
        if not all_rects:
            return False
        x1 = min(r[0] for r in all_rects) - 10
        y1 = min(r[1] for r in all_rects) - 10
        x2 = max(r[2] for r in all_rects) + 10
        y2 = max(r[3] for r in all_rects) + 10
        return x1 <= mx <= x2 and y1 <= my <= y2

    def _button_under_cursor(self, event):
        '''Hit-test the four toggle buttons on the top bar. Returns the key string or None.'''
        rects = getattr(self, '_button_rects', None)
        if not rects:
            return None
        mx, my = event.mouse_region_x, event.mouse_region_y
        for key, (x1, y1, x2, y2) in rects.items():
            if x1 <= mx <= x2 and y1 <= my <= y2:
                return key
        return None

    def _click_button(self, context, key):
        '''Phase 3 — handle a click on a top-bar toggle. Persistent settings saved to the Window Manager.'''
        if key == 'uniform':
            self._uniform = not self._uniform
            _wm_set(uniform=self._uniform)
        elif key == 'snap':
            self._snap = not self._snap
            _wm_set(snap=self._snap)
        elif key in _BTN_TO_UNIT:
            unit = _BTN_TO_UNIT[key]
            us = context.scene.unit_settings
            us.system = 'IMPERIAL' if unit in _IMPERIAL_UNITS else 'METRIC'
            try:
                us.length_unit = unit
            except Exception:
                pass
        # 'inc' is handled separately in the modal: main area → type, arrow → dropdown.

    def _start_field_edit(self, context, axis):
        '''Click a L/W/H field → enter edit, pre-fill current value, whole number selected (like a browser input).'''
        d = self._dims()
        v_m = d[axis] if axis in (0, 1, 2) else 0.0
        self._editing_axis = axis
        self._field_typed = self._format_edit_value(context, v_m)
        self._field_prefill = self._field_typed   # untouched (Enter / a click away): the box stays as it is
        self._select_all()

    def _start_inc_edit(self, context):
        '''Click the Inc field → pre-fill the number in the active unit, whole number selected.'''
        self._editing_axis = 'inc'
        v = _inc_count_get(context)
        self._field_typed = F'{int(round(v))}' if abs(v - round(v)) < 1e-3 else F'{v:g}'
        self._select_all()

    # ---- text-input helpers ----

    def _select_all(self):
        self._cursor_pos = len(self._field_typed)
        self._sel_anchor = 0
        self._field_replace_on_first = True

    def _clear_selection(self):
        self._sel_anchor = None
        self._field_replace_on_first = False

    def _sel_range(self):
        '''(lo, hi) of the selected range, or None.'''
        if self._sel_anchor is None or self._sel_anchor == self._cursor_pos:
            return None
        lo = min(self._sel_anchor, self._cursor_pos)
        hi = max(self._sel_anchor, self._cursor_pos)
        return lo, hi

    def _insert_text(self, s):
        '''Replace any selection with s, else insert at the cursor.'''
        if not s:
            return
        rng = self._sel_range()
        if rng is not None:
            lo, hi = rng
            self._field_typed = self._field_typed[:lo] + s + self._field_typed[hi:]
            self._cursor_pos = lo + len(s)
        else:
            self._field_typed = self._field_typed[:self._cursor_pos] + s + self._field_typed[self._cursor_pos:]
            self._cursor_pos += len(s)
        self._clear_selection()

    def _delete_before(self):
        '''Backspace: delete selection if any, else the char before the cursor.'''
        rng = self._sel_range()
        if rng is not None:
            lo, hi = rng
            self._field_typed = self._field_typed[:lo] + self._field_typed[hi:]
            self._cursor_pos = lo
        elif self._cursor_pos > 0:
            self._field_typed = self._field_typed[:self._cursor_pos - 1] + self._field_typed[self._cursor_pos:]
            self._cursor_pos -= 1
        self._clear_selection()

    def _delete_after(self):
        '''Delete key: delete selection if any, else the char after the cursor.'''
        rng = self._sel_range()
        if rng is not None:
            lo, hi = rng
            self._field_typed = self._field_typed[:lo] + self._field_typed[hi:]
            self._cursor_pos = lo
        elif self._cursor_pos < len(self._field_typed):
            self._field_typed = self._field_typed[:self._cursor_pos] + self._field_typed[self._cursor_pos + 1:]
        self._clear_selection()

    def _char_pos_from_x(self, mx):
        '''Given a mouse x in region pixels, find the char index [0, len] in the current _field_typed that is
           nearest to that x inside the editing field's drawn value area. Returns None if no edit is active or
           the field's draw metrics aren't known yet.'''
        if self._editing_axis is None:
            return None
        info = getattr(self, '_value_draw_info', None)
        if not info or info.get('axis') != self._editing_axis:
            return None
        import blf
        blf.size(info['font'], info['size'])
        text = self._field_typed
        val_x = info['x']
        # Walk char boundaries; pick the one the mouse is closest to.
        prev_x = val_x
        best_i, best_d = 0, abs(mx - val_x)
        for i, _c in enumerate(text, start=1):
            w = blf.dimensions(info['font'], text[:i])[0]
            edge = val_x + w
            d = abs(mx - edge)
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    def _format_edit_value(self, context, metres):
        '''Metres → the number the user would type in the ACTIVE length unit (cm / m / in / ft). Matches
           ot._length_str's 3-sig-fig rule so the pre-fill reads exactly like the displayed value.'''
        # in the unit a typed number is read in (_typed_length): mm, Adaptive, Unit Scale and all — the pre-fill
        # was in cm / inch while Enter read it in the scene's unit, so Enter alone rescaled the box (10x in a mm
        # scene; 0.4 round 1)
        v = metres / _typed_length(context, 1.0)
        digits = 0 if v == 0 else math.floor(math.log10(abs(v))) + 1
        prec = min(6, max(0, 3 - digits))
        s = F'{v:.{prec}f}'
        if prec > 0:
            s = s.rstrip('0').rstrip('.')
        return s

    def _apply_field_typed(self, context):
        '''Commit a typed value to the active axis (or all if Uniform), or to the increment field.'''
        if self._editing_axis is None or not self._field_typed:
            return
        if self._editing_axis != 'inc' and self._field_typed == getattr(self, '_field_prefill', None):
            return   # nothing typed: the 3-digit pre-fill would nudge the size
        try:
            n = float(self._field_typed)
        except ValueError:
            return
        if n <= 0.0:
            return
        if self._editing_axis == 'inc':
            # Always interpret the typed number in the active unit (cm or in) and store under THAT unit's slot.
            _inc_count_set(context, n)
            return
        new_m = _typed_length(context, n)
        axis = self._editing_axis
        bbase = self._hi - self._lo
        base_dim = abs(bbase[axis])
        if base_dim < 1e-9:
            return
        cur = self._dims()[axis]
        factor = new_m / cur if cur > 1e-9 else 1.0
        s = self._box.scale.copy()
        if self._uniform:
            s = s * factor
        else:
            s[axis] = new_m / base_dim
        self._box.scale = s

    def _end_field_edit(self, context, commit=True):
        if commit:
            self._apply_field_typed(context)
        self._editing_axis = None
        self._field_typed = ''
        self._field_replace_on_first = False

    def _toggle_inc_dropdown(self):
        '''Open/close the sticky dropdown drawn by the modal (Ryuu 2026-11-14: "when you click it, you should stay
           on. Then you choose a fucking number, then you move on"). Replaces wm.call_menu which closed on release.'''
        self._dropdown_open = not self._dropdown_open

    def _longest0(self):
        d = self._hi - self._lo
        s = self._s0
        return max(abs(d.x * s.x), abs(d.y * s.y), abs(d.z * s.z))

    def _apply_typed(self, context):
        try:
            n = float(self._typed)
        except ValueError:
            return
        l0 = self._longest0()
        if n > 0.0 and l0 > 0.0:
            self._set_factor(_typed_length(context, n) / l0)

    def _rebase(self, event, shift):
        self._x0, self._f0, self._shift = event.mouse_x, self._f, shift

    def _follow(self, context, event):
        shift = bool(event.shift)
        if shift != self._shift:
            self._rebase(event, shift)
        px = _DOUBLE_PX * context.preferences.system.ui_scale
        self._set_factor(self._f0 * 2.0 ** ((event.mouse_x - self._x0) / px * (0.2 if shift else 1.0)))

    # ---- modal ---------------------------------------------------------------------------------------------------

    def _redraw(self, context):
        for a in context.screen.areas if context.screen else ():
            if a.type == 'VIEW_3D':
                a.tag_redraw()
        return {'RUNNING_MODAL'}

    @ot._guard_modal
    def modal(self, context, event):
        if context.area is None or context.region_data is None:
            self.cancel(context)
            return {'CANCELLED'}
        et, ev = event.type, event.value
        # Let the per-field edit path (below) handle digits/backspace when the user is editing a L/W/H/inc field.
        if (ev == 'PRESS' and (et in _DIGITS or et in {'PERIOD', 'NUMPAD_PERIOD', 'COMMA', 'BACK_SPACE'})
                and self._editing_axis is None):
            if et == 'BACK_SPACE':
                self._typed = self._typed[:-1]
                if not self._typed:
                    self._set_factor(self._f0)   # back to the mouse, from where it was
                    self._rebase(event, bool(event.shift))
            elif et in _DIGITS:
                if not self._typed:
                    self._f0 = self._f
                self._typed += _DIGITS[et]
            elif '.' not in self._typed:
                if not self._typed:
                    self._f0 = self._f
                self._typed += '.'
            if self._typed:
                self._apply_typed(context)
            return self._redraw(context)
        # (a field being typed in takes the numpad's digits and dot: they moved the view instead; 0.4 round 1)
        if ot._is_view_nav_event(event) and not (self._paused and self._editing_axis is not None
                                                 and (et in _DIGITS or et == 'NUMPAD_PERIOD')):
            return {'PASS_THROUGH'}
        # Tab: pause / resume the mouse-scale. Paused → cursor free + top bar fields scroll-adjust.
        if et == 'TAB' and ev == 'PRESS':
            self._paused = not self._paused
            if not self._paused:
                # Resume: rebase scale start to the (possibly per-axis edited) current scale so mouse drag continues
                # from here instead of resetting to the initial _s0 * _f relation.
                self._s0 = self._box.scale.copy()
                self._f = self._f0 = 1.0
                self._rebase(event, bool(event.shift))
            return self._redraw(context)
        # Paused + scroll: axis field scrolls the value, increment button scrolls the preset index; anywhere else on
        # the bar consumes the scroll so it doesn't fall through to viewport zoom.
        if self._paused and et in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and ev == 'PRESS':
            direction = 1 if et == 'WHEELUPMOUSE' else -1
            axis = self._axis_under_cursor(event)
            if axis is not None:
                self._adjust_axis(context, axis, direction, event)
                return self._redraw(context)
            key = self._button_under_cursor(event)
            if key == 'inc':
                # Scroll bumps by 1 of the active unit (cm or in); Ctrl+Scroll bumps by 10 (Ryuu 2026-11-14).
                step = 10.0 if event.ctrl else 1.0
                cur = _inc_count_get(context)
                _inc_count_set(context, max(1.0, cur + direction * step))
                return self._redraw(context)
            # Hovering the bar backdrop but not a field — still consume (no viewport zoom while paused).
            if self._on_bar(event):
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        # Paused + LMB on a face dot → start a face drag (checked before the top-bar hit tests).
        if self._paused and et == 'LEFTMOUSE' and ev == 'PRESS':
            face_key = self._face_dot_hit(event.mouse_region_x, event.mouse_region_y)
            if face_key is not None:
                if self._editing_axis is not None:
                    self._end_field_edit(context, commit=True)
                self._dropdown_open = False
                self._start_face_drag(context, event, face_key)
                return self._redraw(context)
        # Paused + MOUSEMOVE while dragging a face dot → push the box along that face's normal.
        if self._paused and self._dragging_face is not None and et == 'MOUSEMOVE':
            self._last_mx = event.mouse_region_x
            self._last_my = event.mouse_region_y
            self._update_face_drag(context, event)
            return self._redraw(context)
        # Paused + LMB release while dragging → finish the face drag.
        if self._paused and self._dragging_face is not None and et == 'LEFTMOUSE' and ev == 'RELEASE':
            self._end_face_drag()
            return self._redraw(context)
        # Paused + LMB: click L/W/H or inc → edit; click arrow → dropdown; click toggle → flip; click off → cancel.
        if self._paused and et == 'LEFTMOUSE' and ev == 'PRESS':
            axis = self._axis_under_cursor(event)
            if axis is not None:
                if self._editing_axis == axis:
                    # Re-click in the same field → position cursor + start drag-select (no "all" state).
                    idx = self._char_pos_from_x(event.mouse_region_x)
                    if idx is not None:
                        self._cursor_pos = idx
                        self._sel_anchor = idx
                        self._dragging_sel = True
                    return self._redraw(context)
                if self._editing_axis is not None and self._editing_axis != axis:
                    self._end_field_edit(context, commit=True)
                self._start_field_edit(context, axis)
                return self._redraw(context)
            key = self._button_under_cursor(event)
            if key == 'inc':
                if self._editing_axis == 'inc':
                    idx = self._char_pos_from_x(event.mouse_region_x)
                    if idx is not None:
                        self._cursor_pos = idx
                        self._sel_anchor = idx
                        self._dragging_sel = True
                    return self._redraw(context)
                if self._editing_axis is not None and self._editing_axis != 'inc':
                    self._end_field_edit(context, commit=True)
                self._start_inc_edit(context)
                return self._redraw(context)
            if key == 'inc_arrow':
                if self._editing_axis is not None:
                    self._end_field_edit(context, commit=True)
                self._toggle_inc_dropdown()
                return self._redraw(context)
            # Dropdown item click → pick that preset + close.
            if self._dropdown_open:
                picked = self._dropdown_item_under_cursor(event)
                if picked is not None:
                    _inc_count_set(context, picked)
                    self._dropdown_open = False
                    return self._redraw(context)
            if key is not None:
                if self._editing_axis is not None:
                    self._end_field_edit(context, commit=True)
                # Any other button closes the dropdown too.
                self._dropdown_open = False
                self._click_button(context, key)
                return self._redraw(context)
            # Click outside any widget: cancel the edit + close the dropdown.
            if self._editing_axis is not None:
                self._end_field_edit(context, commit=False)
                self._dropdown_open = False
                return self._redraw(context)
            if self._dropdown_open:
                self._dropdown_open = False
                return self._redraw(context)
        # Paused + typing into a L/W/H or inc field — full browser-style text input.
        if self._paused and self._editing_axis is not None:
            if ev == 'PRESS':
                if et in _DIGITS:
                    self._insert_text(_DIGITS[et])
                    return self._redraw(context)
                if et in {'PERIOD', 'NUMPAD_PERIOD', 'COMMA'}:
                    if '.' not in self._field_typed or self._sel_range() is not None:
                        self._insert_text('.')
                    return self._redraw(context)
                if et == 'BACK_SPACE':
                    self._delete_before()
                    return self._redraw(context)
                if et == 'DEL':
                    self._delete_after()
                    return self._redraw(context)
                if et == 'A' and event.ctrl:
                    self._select_all()
                    return self._redraw(context)
                if et == 'LEFT_ARROW':
                    if event.shift:
                        if self._sel_anchor is None:
                            self._sel_anchor = self._cursor_pos
                        self._cursor_pos = max(0, self._cursor_pos - 1)
                    else:
                        rng = self._sel_range()
                        self._cursor_pos = rng[0] if rng else max(0, self._cursor_pos - 1)
                        self._clear_selection()
                    return self._redraw(context)
                if et == 'RIGHT_ARROW':
                    if event.shift:
                        if self._sel_anchor is None:
                            self._sel_anchor = self._cursor_pos
                        self._cursor_pos = min(len(self._field_typed), self._cursor_pos + 1)
                    else:
                        rng = self._sel_range()
                        self._cursor_pos = rng[1] if rng else min(len(self._field_typed), self._cursor_pos + 1)
                        self._clear_selection()
                    return self._redraw(context)
                if et == 'HOME':
                    if event.shift and self._sel_anchor is None:
                        self._sel_anchor = self._cursor_pos
                    elif not event.shift:
                        self._clear_selection()
                    self._cursor_pos = 0
                    return self._redraw(context)
                if et == 'END':
                    if event.shift and self._sel_anchor is None:
                        self._sel_anchor = self._cursor_pos
                    elif not event.shift:
                        self._clear_selection()
                    self._cursor_pos = len(self._field_typed)
                    return self._redraw(context)
                if et in {'RET', 'NUMPAD_ENTER', 'TAB'}:
                    self._end_field_edit(context, commit=True)
                    return self._redraw(context)
                if et == 'ESC':
                    self._end_field_edit(context, commit=False)
                    return self._redraw(context)
            # Handle LMB drag-to-select on the active field's value.
            if et == 'MOUSEMOVE' and self._dragging_sel:
                idx = self._char_pos_from_x(event.mouse_region_x)
                if idx is not None:
                    self._cursor_pos = idx
                    self._last_mx = event.mouse_region_x
                    self._last_my = event.mouse_region_y
                    return self._redraw(context)
            if et == 'LEFTMOUSE' and ev == 'RELEASE':
                self._dragging_sel = False
                return {'RUNNING_MODAL'}
            # Swallow everything else while editing so it doesn't trigger other modal paths.
            return {'RUNNING_MODAL'}
        if et == 'MOUSEMOVE':
            # Track for top-bar hover highlighting even when paused.
            self._last_mx = event.mouse_region_x
            self._last_my = event.mouse_region_y
            if self._paused:
                return self._redraw(context)
            if not self._typed:
                # Wrap the cursor at the region edge so the user can keep dragging — same feel as Array / Grab.
                region = context.region
                margin = 2
                rx = event.mouse_region_x
                if rx < margin:
                    new_x = region.x + region.width - margin - 1
                    context.window.cursor_warp(new_x, event.mouse_y)
                    self._x0 += region.width - margin - 1 - rx - region.x
                    return {'RUNNING_MODAL'}
                if rx > region.width - margin:
                    new_x = region.x + margin + 1
                    context.window.cursor_warp(new_x, event.mouse_y)
                    self._x0 -= rx - margin - 1 + region.x
                    return {'RUNNING_MODAL'}
                self._follow(context, event)
            return self._redraw(context)
        if et in {'LEFT_SHIFT', 'RIGHT_SHIFT'} and ev in {'PRESS', 'RELEASE'}:
            if not self._typed:
                self._rebase(event, ev == 'PRESS')
            return {'RUNNING_MODAL'}
        if et == 'LEFTMOUSE' and ev == 'RELEASE' and self._pressed:
            return self._finish(context)   # (on the release: the click that opened it from the menu never counts)
        if et in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            return {'PASS_THROUGH'}
        if ev != 'PRESS' or getattr(event, 'is_repeat', False):
            return {'RUNNING_MODAL'}
        if et in {'RIGHTMOUSE', 'ESC'}:
            self.cancel(context)
            return {'CANCELLED'}
        if et == 'LEFTMOUSE':
            self._pressed = True
            return {'RUNNING_MODAL'}
        if et in {'RET', 'NUMPAD_ENTER', 'SPACE'}:
            if et == 'SPACE' and (event.alt or event.shift or event.ctrl or getattr(event, 'oskey', False)):
                return {'PASS_THROUGH'}
            return self._finish(context)
        if et == 'H':
            self._show_keys = _qui.flip_key_panels(self._show_keys)
            return self._redraw(context)
        return {'RUNNING_MODAL'}

    def _finish(self, context):
        if self._typed:
            self._apply_typed(context)
        self._end(context)
        box = self._box
        for o in context.selected_objects:
            o.select_set(False)
        box.select_set(True)
        context.view_layer.objects.active = box
        return {'FINISHED'}

    def cancel(self, context):
        '''RMB / Esc (or Blender ending it): everything as it was — a new box gone, its children back where they hung.'''
        try:
            if self._made:
                for o, parent, ptype, pbone, pinv, own in reversed(self._kids):
                    try:
                        o.parent = parent   # (Blender resets the parent inverse here; type and bone too)
                        if parent is not None:
                            o.parent_type = ptype
                            if ptype == 'BONE':
                                o.parent_bone = pbone
                        o.matrix_parent_inverse = pinv
                        _set_own_transform(o, own)
                    except ReferenceError:
                        pass
                ot._remove_object_and_mesh(self._box)
                for o in self._sel:
                    try:
                        o.select_set(True)
                    except ReferenceError:
                        pass
                try:
                    context.view_layer.objects.active = self._act
                except ReferenceError:
                    pass
            else:
                self._box.location = self._loc_start
                self._box.scale = self._scale_start
        except ReferenceError:
            pass
        self._box = None
        self._end(context)

    def _end(self, context):
        h = getattr(self, '_hud', None)
        if h is not None:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
            self._hud = None
        self._redraw(context)

    # ---- draw ----------------------------------------------------------------------------------------------------

    def _draw(self, context):
        box = self._box
        region, rv3d = context.region, context.region_data
        if box is None or region is None or rv3d is None:
            return
        try:
            d = self._dims()
        except ReferenceError:
            return
        # Short, direct hints (Ryuu 2026-11-14: "the description is too long... needs to be really easy to understand";
        # 2026-11-24: "action, colon, explanation", the action blue)
        row1 = [('title', 'Smart Scale'), ('L', ot._length_str(context, d.x)), ('W', ot._length_str(context, d.y)),
                ('H', ot._length_str(context, d.z))]
        if self._paused:
            row2 = [('Drag a dot', 'move a side'), ('Click a size', 'type it'), ('Tab', 'go on')]
        elif self._typed:
            row2 = [('Size', F'{self._typed}| {_unit_symbol(context)}'), ('Enter', 'approve')]
        else:
            row2 = [('Move mouse', 'scale'), ('Type', 'a size'), ('Tab', 'pause'), ('Click', 'approve')]
        lines = [row1, row2]
        keys = [('Mouse left / right', 'Scale'), ('Tab', 'Pause'), ('Type', 'A size'),
                ('Shift', 'Slow'), ('Click / Space', 'Approve'), ('Right-click', 'Cancel'), ('H', 'Hide this panel')]
        avoid = [self._hud_rect(region, lines)]
        if self._show_keys:
            avoid.append(self._keys_rect(region, 'SMART SCALE', keys, ot._hud_box_rect(region, lines)))
        try:
            self._draw_sizes(context, region, rv3d, avoid)
        except ReferenceError:
            return
        ot._draw_hud_box(context, lines)
        ot._draw_shortcuts_box(context, 'SMART SCALE', keys, self._show_keys)
        # Phase 5 — face dots on each of the 6 faces when paused. User drags one to resize that face.
        if self._paused:
            try:
                self._draw_face_dots(context, region, rv3d)
            except Exception as e:
                import traceback
                print('MeshWorks Smart Scale: face dots draw failed:', e)
                print(traceback.format_exc())
        else:
            self._face_dot_hits = {}
        # Paused: top bar with W / D / H + toggles (Phase 2 scroll + Phase 3 Uniform/Unit/Snap/Increment).
        if self._paused:
            try:
                self._field_rects, self._button_rects = self._draw_top_bar(context, d)
            except Exception as e:
                import traceback
                print('MeshWorks Smart Scale: top bar draw failed:', e)
                print(traceback.format_exc())
                self._field_rects, self._button_rects = {}, {}
        else:
            self._field_rects, self._button_rects = {}, {}

    def _mouse_on_normal_line(self, context, event, line_point, line_dir):
        '''Find the closest 3D point on the given world-space normal line to the mouse ray.'''
        region = context.region
        rv3d = context.region_data
        mouse_2d = (event.mouse_region_x, event.mouse_region_y)
        ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_2d)
        ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_2d)
        hit = geometry.intersect_line_line(line_point, line_point + line_dir,
                                             ray_origin, ray_origin + ray_dir)
        if hit is None:
            return None
        return hit[0]

    def _face_dot_hit(self, mx, my):
        '''Return a face-dot key under the cursor, or None.'''
        for key, (sx, sy, r) in self._face_dot_hits.items():
            if (mx - sx) ** 2 + (my - sy) ** 2 <= r * r:
                return key
        return None

    def _start_face_drag(self, context, event, face_key):
        box = self._box
        mxw = box.matrix_world.copy()
        local_pos, local_normal = self._face_centers_local()[face_key]
        world_pos = mxw @ local_pos
        world_normal = (mxw.to_3x3() @ local_normal).normalized()
        anchor = self._mouse_on_normal_line(context, event, world_pos, world_normal)
        self._dragging_face = {
            'key': face_key,
            'local_normal': local_normal,
            'world_normal': world_normal,
            'line_point': world_pos,
            'anchor': anchor,
            'start_scale': box.scale.copy(),
            'start_loc': box.location.copy(),
        }

    def _update_face_drag(self, context, event):
        d = self._dragging_face
        if d is None or self._box is None:
            return
        current = self._mouse_on_normal_line(context, event, d['line_point'], d['world_normal'])
        if current is None or d['anchor'] is None:
            return
        delta_world = (current - d['anchor']).dot(d['world_normal'])
        # Snap to the current increment if Snap is on.
        if self._snap:
            step = _inc_metres(context)
            if event.ctrl:
                step *= 10.0
            elif event.shift:
                step *= 0.1
            if step > 0.0:
                delta_world = round(delta_world / step) * step
        # Which local axis is being dragged. world_normal is already the outward direction, so a positive
        # delta_world (mouse moved outward along it) always grows the dim — no per-face sign flip.
        ln = d['local_normal']
        axis = 0 if abs(ln.x) > 0.5 else (1 if abs(ln.y) > 0.5 else 2)
        base = abs((self._hi - self._lo)[axis])
        if base < 1e-9:
            return
        start_scale_axis = d['start_scale'][axis]
        old_dim = base * abs(start_scale_axis)
        new_dim = max(1e-5, old_dim + delta_world)
        new_scale = d['start_scale'].copy()
        new_scale[axis] = (new_dim / base) * (1.0 if start_scale_axis >= 0 else -1.0)
        # Keep the opposite face fixed → move origin by half the dim change along the outward world normal.
        offset = d['world_normal'] * (new_dim - old_dim) * 0.5
        self._box.scale = new_scale
        self._box.location = d['start_loc'] + offset

    def _end_face_drag(self):
        self._dragging_face = None

    def _face_centers_local(self):
        '''6 face centers + outward normals in the box's LOCAL coords. Keys: '+X', '-X', '+Y', '-Y', '+Z', '-Z'.'''
        lo, hi = self._lo, self._hi
        mid = (lo + hi) * 0.5
        return {
            '+X': (Vector((hi.x, mid.y, mid.z)), Vector((1, 0, 0))),
            '-X': (Vector((lo.x, mid.y, mid.z)), Vector((-1, 0, 0))),
            '+Y': (Vector((mid.x, hi.y, mid.z)), Vector((0, 1, 0))),
            '-Y': (Vector((mid.x, lo.y, mid.z)), Vector((0, -1, 0))),
            '+Z': (Vector((mid.x, mid.y, hi.z)), Vector((0, 0, 1))),
            '-Z': (Vector((mid.x, mid.y, lo.z)), Vector((0, 0, -1))),
        }

    def _draw_face_dots(self, context, region, rv3d):
        '''Draw a dot on each face of the bounding box. Hover highlights; records hit rects in self._face_dot_hits.'''
        import gpu, math
        from gpu_extras.batch import batch_for_shader

        if self._box is None:
            self._face_dot_hits = {}
            return

        mxw = self._box.matrix_world
        mx, my = getattr(self, '_last_mx', -1), getattr(self, '_last_my', -1)
        self._face_dot_hits = {}
        base_r = 7
        hit_r = 14
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        gpu.state.blend_set('ALPHA')

        for key, (local_pos, _local_normal) in self._face_centers_local().items():
            world_pos = mxw @ local_pos
            s = view3d_utils.location_3d_to_region_2d(region, rv3d, world_pos)
            if s is None:
                continue
            sx, sy = s.x, s.y
            hovered = ((mx - sx) ** 2 + (my - sy) ** 2) <= hit_r * hit_r
            r = base_r + (2 if hovered else 0)
            # Outline (dark)
            segments = 20
            ring = [(sx + (r + 2) * math.cos(2 * math.pi * t / segments),
                     sy + (r + 2) * math.sin(2 * math.pi * t / segments))
                     for t in range(segments)]
            batch = batch_for_shader(shader, 'TRI_FAN', {'pos': [(sx, sy)] + ring + [ring[0]]})
            shader.bind()
            shader.uniform_float('color', (0.05, 0.05, 0.05, 0.9))
            batch.draw(shader)
            # Fill
            disc = [(sx + r * math.cos(2 * math.pi * t / segments),
                     sy + r * math.sin(2 * math.pi * t / segments))
                     for t in range(segments)]
            batch = batch_for_shader(shader, 'TRI_FAN', {'pos': [(sx, sy)] + disc + [disc[0]]})
            shader.bind()
            fill = (1.0, 0.65, 0.2, 1.0) if hovered else (0.95, 0.95, 0.95, 1.0)
            shader.uniform_float('color', fill)
            batch.draw(shader)
            self._face_dot_hits[key] = (sx, sy, hit_r)

        gpu.state.blend_set('NONE')

    def _draw_top_bar(self, context, dims):
        '''Paused top bar — Mirror-style: theme header backdrop, three W/D/H wcol_num buttons, then toggles for
           Uniform / Unit (cm ↔ in) / Snap / Increment. Returns (field_rects, button_rects).'''
        import blf, gpu
        from . import mirror_bar as _mb

        region, area = context.region, context.area
        if not region or not area:
            return {}, {}
        # Increment is read from the active unit's WM slot on every draw — stays in sync with the dropdown.

        m = _mb._Sizes(_mb._scale())
        font_id = _mb._FONT
        blf.size(font_id, m.font)
        th = context.preferences.themes[0]
        ui = th.user_interface
        head = tuple(th.view_3d.space.header)
        names = tuple(getattr(th.view_3d.space, 'header_text', None) or th.view_3d.space.text)
        wc_num = ui.wcol_num
        wc_tog = ui.wcol_toggle

        labels = ('L', 'W', 'H')   # match the bottom HUD (Ryuu 2026-11-14: same number, same label)
        values = [ot._length_str(context, dims[i]) for i in range(3)]
        active_unit = _active_length_unit(context)

        # Field buttons for L / W / H — split into label + number so only the number gets highlighted on select.
        pad = m.pad
        sep_label = '  '   # gap between label and value
        field_parts = []   # list of (label_str, value_str, has_cursor)
        for i in range(3):
            if self._editing_axis == i:
                typed = self._field_typed or ''
                has_cursor = not self._field_replace_on_first
                field_parts.append((labels[i], typed, has_cursor))
            else:
                field_parts.append((labels[i], values[i], False))
        # Compute button widths from the combined text.
        field_ws = []
        for lbl, val, has_cursor in field_parts:
            composed = F'{lbl}{sep_label}{val}' + ('|' if has_cursor else '')
            field_ws.append(round(blf.dimensions(font_id, composed)[0] + 2 * pad))

        # Increment label — typed buffer while editing (no cursor when all-selected).
        if self._editing_axis == 'inc':
            typed = self._field_typed or ''
            inc_label = typed if self._field_replace_on_first else F'{typed}|'
        else:
            inc_label = _increment_label(context)

        # Toggle buttons. Four unit buttons: cm, m, in, ft — click sets scene length_unit. Active one highlighted.
        toggle_defs = [
            ('uniform', 'Lock', self._uniform),
            ('cm',      'cm',  active_unit == 'CENTIMETERS'),
            ('m',       'm',   active_unit == 'METERS'),
            ('in',      'in',  active_unit == 'INCHES'),
            ('ft',      'ft',  active_unit == 'FEET'),
            ('snap',    'Snap', self._snap),
            ('inc',     inc_label, False),
            ('inc_arrow', '▾', False),
        ]
        toggle_ws = [round(blf.dimensions(font_id, t)[0] + 2 * pad) for _k, t, _on in toggle_defs]
        # Gap after every toggle except the last-before-arrow (arrow hugs the inc button).
        toggle_gap_between = [m.gap] * (len(toggle_defs) - 1)
        toggle_gap_between[-1] = 0

        sep = m.group   # visual gap between the field group and the toggles
        total_w = sum(field_ws) + m.gap * (len(field_ws) - 1) + sep + sum(toggle_ws) + m.gap * (len(toggle_ws) - 1)

        left, right, top = _mb._free(region, area)
        y = top - m.top - m.box - m.h
        x0 = left + ((right - left) - total_w) / 2.0

        bx = round(x0 - m.box)
        by = top - m.top - (m.h + 2 * m.box)
        bw = round(total_w + 2 * m.box)
        bh = m.h + 2 * m.box

        cap = blf.dimensions(font_id, 'H')[1]
        mx = getattr(self, '_last_mx', -1)
        my = getattr(self, '_last_my', -1)
        field_rects = {}
        button_rects = {}
        gpu.state.blend_set('ALPHA')
        try:
            _mb._fill(_mb._rounded(bx, by, bw, bh, ui.wcol_radio.roundness * m.h + m.box),
                      head[:3] + (max(0.85, head[3]),))

            def draw_btn(x, w, text, wc, on, highlight_all=False, text_selected=False):
                fx, fy, fw, fh = round(x), y, w, m.h
                hovered = fx <= mx < fx + fw and fy <= my < fy + fh
                base = tuple(wc.inner_sel if (on or highlight_all) else wc.inner)
                if hovered:
                    base = tuple(min(1.0, c + 0.06) for c in base[:3]) + base[3:]
                pts = _mb._rounded(fx, fy, fw, fh, wc.roundness * fh)
                _mb._fill(pts, base[:3] + (base[3] if len(base) > 3 else 1.0,))
                line = tuple(wc.outline)
                _mb._outline(pts, line[:3] + ((line[3] if len(line) > 3 else 1.0),))
                tc = tuple(wc.text_sel if (on or highlight_all) else wc.text)
                tw = blf.dimensions(font_id, text)[0]
                ty = round(fy + (fh - cap) / 2.0)
                tx = round(fx + (fw - tw) / 2.0)
                # "All selected" highlight band — blue fill behind the text so the user sees the whole value
                # as a selection (Ryuu 2026-11-14: "make sure it's highlighted... in blue").
                if text_selected:
                    sel_pad = 4
                    sel_x = tx - sel_pad
                    sel_y = fy + 3
                    sel_w = tw + sel_pad * 2
                    sel_h = fh - 6
                    sel_pts = _mb._rounded(sel_x, sel_y, sel_w, sel_h, min(sel_h / 2, 4))
                    _mb._fill(sel_pts, (0.28, 0.46, 0.86, 1.0))
                    tc = (1.0, 1.0, 1.0)   # white text over the blue
                blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                blf.position(font_id, tx, ty, 0)
                blf.draw(font_id, text)
                return (fx, fy, fx + fw, fy + fh)

            # L / W / H fields. Label stays grey; only the number gets the blue selection band or a cursor "|".
            x = x0
            for i, w in enumerate(field_ws):
                lbl, val, _ = field_parts[i]
                editing = (self._editing_axis == i)
                fx, fy, fw, fh = round(x), y, w, m.h
                field_rects[i] = (fx, fy, fx + fw, fy + fh)
                hovered = fx <= mx < fx + fw and fy <= my < fy + fh
                # Background (Lock = selected tint)
                base = tuple(wc_num.inner_sel if self._uniform else wc_num.inner)
                if hovered:
                    base = tuple(min(1.0, c + 0.06) for c in base[:3]) + base[3:]
                pts = _mb._rounded(fx, fy, fw, fh, wc_num.roundness * fh)
                _mb._fill(pts, base[:3] + (base[3] if len(base) > 3 else 1.0,))
                line = tuple(wc_num.outline)
                _mb._outline(pts, line[:3] + ((line[3] if len(line) > 3 else 1.0),))
                tc = tuple(wc_num.text_sel if self._uniform else wc_num.text)
                # Measure
                lbl_text = lbl + sep_label
                lbl_w = blf.dimensions(font_id, lbl_text)[0]
                val_measure = val + ('|' if editing else '')
                val_w = blf.dimensions(font_id, val_measure)[0]
                start_x = round(fx + (fw - (lbl_w + val_w)) / 2.0)
                ty = round(fy + (fh - cap) / 2.0)
                # Label (always plain)
                blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                blf.position(font_id, start_x, ty, 0)
                blf.draw(font_id, lbl_text)
                val_x = start_x + lbl_w
                # Selection highlight behind the selected portion of the value, if any.
                if editing:
                    self._value_draw_info = {'axis': i, 'font': font_id, 'size': m.font,
                                              'x': val_x, 'y': fy, 'h': fh}
                    rng = self._sel_range()
                    if rng is not None and val:
                        lo, hi = rng
                        x_lo = val_x + blf.dimensions(font_id, val[:lo])[0]
                        x_hi = val_x + blf.dimensions(font_id, val[:hi])[0]
                        sel_y = fy + 3
                        sel_h = fh - 6
                        sel_pts = _mb._rounded(x_lo - 1, sel_y, (x_hi - x_lo) + 2, sel_h, min(sel_h / 2, 3))
                        _mb._fill(sel_pts, (0.28, 0.46, 0.86, 1.0))
                # Draw the value (chars in selection drawn white over the blue band).
                if editing and self._sel_range() is not None and val:
                    lo, hi = self._sel_range()
                    if lo > 0:
                        pre = val[:lo]
                        blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                        blf.position(font_id, val_x, ty, 0)
                        blf.draw(font_id, pre)
                    if hi > lo:
                        sel_text = val[lo:hi]
                        sel_text_x = val_x + blf.dimensions(font_id, val[:lo])[0]
                        blf.color(font_id, 1.0, 1.0, 1.0, 1.0)
                        blf.position(font_id, sel_text_x, ty, 0)
                        blf.draw(font_id, sel_text)
                    if hi < len(val):
                        post = val[hi:]
                        post_x = val_x + blf.dimensions(font_id, val[:hi])[0]
                        blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                        blf.position(font_id, post_x, ty, 0)
                        blf.draw(font_id, post)
                else:
                    blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                    blf.position(font_id, val_x, ty, 0)
                    blf.draw(font_id, val)
                # Cursor (single | at _cursor_pos when no selection).
                if editing and self._sel_range() is None:
                    cx = val_x + blf.dimensions(font_id, val[:self._cursor_pos])[0]
                    blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                    blf.position(font_id, round(cx), ty, 0)
                    blf.draw(font_id, '|')
                x += w
                if i < len(field_ws) - 1:
                    x += m.gap
            x += sep

            # Toggles — custom per-button gap so the inc arrow sits tight against the inc body.
            for i, ((key, t, on), w) in enumerate(zip(toggle_defs, toggle_ws)):
                # Field-edit highlight on the inc body when it's being typed into.
                hi_edit = (key == 'inc' and self._editing_axis == 'inc')
                sel_inc = hi_edit and self._field_replace_on_first
                button_rects[key] = draw_btn(x, w, t, wc_num if key == 'inc' else wc_tog,
                                              on or hi_edit, highlight_all=hi_edit, text_selected=sel_inc)
                x += w
                if i < len(toggle_defs) - 1:
                    x += toggle_gap_between[i]

            # Sticky dropdown drawn under the inc_arrow when open.
            if self._dropdown_open:
                sym = _active_unit_sym(context)
                items = [(c, F'{c} {sym}') for c in _INC_PRESET_COUNTS]
                it_h = m.h
                it_pad = pad
                it_w = max(round(blf.dimensions(font_id, t)[0] + 2 * it_pad) for _c, t in items)
                arrow_rect = button_rects.get('inc_arrow')
                anchor_right = arrow_rect[2] if arrow_rect else bx + bw
                # Align the dropdown's right edge with the arrow's right edge.
                dx = anchor_right - it_w
                dy_top = by - m.row
                dh = len(items) * it_h + 2 * m.box
                # Backdrop
                _mb._fill(_mb._rounded(dx - m.box, dy_top - dh, it_w + 2 * m.box, dh,
                                        ui.wcol_radio.roundness * it_h + m.box),
                           head[:3] + (max(0.92, head[3]),))
                self._dropdown_rects.clear()
                for n, (count, text) in enumerate(items):
                    iy = dy_top - m.box - (n + 1) * it_h
                    ir = (dx, iy, dx + it_w, iy + it_h)
                    self._dropdown_rects[count] = ir
                    hovered = ir[0] <= mx < ir[2] and ir[1] <= my < ir[3]
                    inner = tuple(wc_tog.inner_sel if hovered else wc_tog.inner)
                    _mb._fill(_mb._rounded(ir[0], ir[1], it_w, it_h, wc_tog.roundness * it_h),
                               inner[:3] + (inner[3] if len(inner) > 3 else 1.0,))
                    tc = tuple(wc_tog.text_sel if hovered else wc_tog.text)
                    tw = blf.dimensions(font_id, text)[0]
                    ty = round(ir[1] + (it_h - cap) / 2.0)
                    blf.color(font_id, tc[0], tc[1], tc[2], 1.0)
                    blf.position(font_id, round(ir[0] + (it_w - tw) / 2.0), ty, 0)
                    blf.draw(font_id, text)
            else:
                self._dropdown_rects.clear()
        finally:
            gpu.state.blend_set('NONE')
        return field_rects, button_rects

    @staticmethod
    def _hud_rect(region, lines):
        '''Where ot._draw_hud_box puts its box (ot._hud_box_rect: the box's own measures).'''
        r = ot._hud_box_rect(region, lines)
        return r if r is not None else (0, 60, 0, 60)

    @staticmethod
    def _keys_rect(region, title, shortcuts, hud=None):
        '''Where ot._draw_shortcuts_box puts its panel (ot._shortcuts_box_rect: its own measures at the HUD Size, kept
           off the bottom box hud as it is drawn).'''
        return ot._shortcuts_box_rect(region, title, shortcuts, hud)

    def _draw_sizes(self, context, region, rv3d, avoid):
        '''Each side's length by one of its edges — the lowest on screen for length and width, the leftmost for
           height — those edges lit, the numbers on dark tags, kept in the view and off the HUD.'''
        import blf
        import gpu
        from gpu_extras.batch import batch_for_shader

        mw = self._box.matrix_world.copy()
        lo, hi = self._lo, self._hi
        # (the box's matrix_world catches up on the next depsgraph update; its scale is ours already)
        s = self._box.scale
        base = Matrix.LocRotScale(mw.to_translation(), mw.to_quaternion(), s)
        corners = [base @ Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
        scr = [view3d_utils.location_3d_to_region_2d(region, rv3d, c) for c in corners]
        if any(p is None for p in scr):
            return
        mid2 = sum(scr, Vector((0.0, 0.0))) / 8.0
        d = self._dims()
        # corner index = ix * 4 + iy * 2 + iz; each axis's four edges
        axes = (
            [(0 * 4 + iy * 2 + iz, 1 * 4 + iy * 2 + iz) for iy in (0, 1) for iz in (0, 1)],
            [(ix * 4 + 0 * 2 + iz, ix * 4 + 1 * 2 + iz) for ix in (0, 1) for iz in (0, 1)],
            [(ix * 4 + iy * 2 + 0, ix * 4 + iy * 2 + 1) for ix in (0, 1) for iy in (0, 1)],
        )
        picks = []
        for k, edges in enumerate(axes):
            if k < 2:
                e = min(edges, key=lambda ab: (scr[ab[0]].y + scr[ab[1]].y, scr[ab[0]].x + scr[ab[1]].x))
            else:
                e = min(edges, key=lambda ab: (scr[ab[0]].x + scr[ab[1]].x, scr[ab[0]].y + scr[ab[1]].y))
            picks.append(e)
        ui = context.preferences.system.ui_scale
        try:
            # (light blue: the box itself is drawn orange, picked)
            sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
            gpu.state.blend_set('ALPHA')
            sh.bind()
            sh.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
            sh.uniform_float('lineWidth', 3.0 * context.preferences.system.pixel_size)
            sh.uniform_float('color', (0.35, 0.78, 1.0, 1.0))
            pos = [(scr[i].x, scr[i].y, 0.0) for ab in picks for i in ab]
            batch_for_shader(sh, 'LINES', {'pos': pos}).draw(sh)
            gpu.state.blend_set('NONE')
        except Exception:
            pass
        font = 0
        blf.size(font, 15 * ui)
        pad, edge = 5.0 * ui, 8.0 * ui
        tags = []
        for k, (a, b) in enumerate(picks):
            m = (scr[a] + scr[b]) * 0.5
            out = m - mid2
            out = out.normalized() * (20.0 * ui) if out.length > 1e-6 else Vector((0.0, -20.0 * ui))
            txt = ot._length_str(context, d[k])
            w, h = blf.dimensions(font, txt)
            x = min(max(m.x + out.x - w * 0.5, pad + edge), region.width - w - pad - edge)
            y = min(max(m.y + out.y - h * 0.5, pad + edge), region.height - h - pad - edge)
            for _ in range(2):   # (never under the HUD or the keys panel: up above it)
                for r in avoid:
                    if x + w + pad > r[0] and x - pad < r[2] and y - pad < r[3] and y + h + pad > r[1]:
                        y = r[3] + pad + edge
            tags.append((txt, x, y, w, h))
        try:
            sh = gpu.shader.from_builtin('UNIFORM_COLOR')
            gpu.state.blend_set('ALPHA')
            sh.bind()
            sh.uniform_float('color', (0.06, 0.06, 0.06, 0.82))
            for _t, x, y, w, h in tags:
                x0, y0, x1, y1 = x - pad, y - pad, x + w + pad, y + h + pad
                batch_for_shader(sh, 'TRIS', {'pos': ((x0, y0), (x1, y0), (x1, y1), (x0, y1))},
                                 indices=((0, 1, 2), (0, 2, 3))).draw(sh)
            gpu.state.blend_set('NONE')
        except Exception:
            pass
        blf.color(font, 1.0, 1.0, 1.0, 1.0)
        for txt, x, y, _w, _h in tags:
            blf.position(font, x, y, 0)
            blf.draw(font, txt)


_CLASSES = (MESHWORKS_OT_to_shape, MESHWORKS_OT_smart_scale_pick_inc, MESHWORKS_MT_smart_scale_inc)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
