'''Alt+X's mirror bar (Ryuu, 2026-11-04): one line at the top of the 3D view, up for the whole mirror pick —
Mirror | Flip (F) · Pivot (P) · Orientation (O) · Bisect On | On + Face (B) · Decal Flip (D) · Reset (X); Tab folds it
away and back. "Don't make these bars too big ... the same size, more or less" as Blender's header widgets: buttons
20 px tall and 11 pt text, times the UI scale, in the theme's own widget colours. A setting clicked on the bar stays
(through later Alt+X) until X; a key changes this pick only ("if you press F ... temporarily switching to flip mirror
once").

Also what the settings do to the mirror: the plane they pick (plane_frame), Flip (the object itself across, no copy:
reflect_object) and Bisect (the mesh sliced in half on the pivot, no copy, as Blender's and HardOps' Bisect — On left
open, On + Face closed with a face: cut_half; his "slice the cube in half and add a face, or don't add a face").'''
import math

import blf
import bmesh
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

TYPES = ('MIRROR', 'FLIP')
PIVOTS = ('ACTIVE', 'INDIVIDUAL', 'CURSOR', 'GLOBAL')
ORIENTS = ('LOCAL', 'GLOBAL', 'CURSOR')
BISECTS = ('OFF', 'ON', 'FACE')
_CYCLE = {'type': TYPES, 'pivot': PIVOTS, 'orient': ORIENTS, 'bisect': BISECTS}
DEFAULTS = {'type': 'MIRROR', 'pivot': 'ACTIVE', 'orient': 'LOCAL', 'bisect': 'OFF', 'decal': False}
PROPS = {'type': 'meshworks_mirror_type', 'pivot': 'meshworks_mirror_pivot', 'orient': 'meshworks_mirror_orient',
         'bisect': 'meshworks_mirror_bisect', 'decal': 'meshworks_mirror_decal'}
KEYS_USED = frozenset({'F', 'P', 'O', 'B', 'D', 'X', 'TAB', 'H'})
_KEY_GROUP = {'F': 'type', 'P': 'pivot', 'O': 'orient', 'B': 'bisect', 'D': 'decal'}
# The bottom-right key list, as every MeshWorks tool has (Ryuu, 2026-11-04: "a tooltip for Mirror ... Shift allows you
# to mirror on multiple axes ... on the bottom right, hideable with H")
LEGEND = [
    ('Click a cone',  'Mirror on that axis, keep the side it points to'),
    ('Shift+click', 'One more axis'),
    ('A', 'Start a new mirror'),
    ('F', 'Mirror / Flip (this mirror only)'),
    ('P', 'Pivot (this mirror only)'),
    ('O', 'Orientation (this mirror only)'),
    ('B', 'Bisect: On, On + Face, off (this mirror only)'),
    ('D', 'Decal Flip (this mirror only)'),
    ('Click the bar', 'Keep it for next time (X resets)'),
    ('X', 'Reset: a plain mirror'),
    ('Tab', 'Fold the bar'),
    ('H', 'Hide this panel'),
    ('Right-click', 'Done'),
]
SHOW_LEGEND = [True]  # H

KEYS = {}             # this pick's keys, one mirror only: setting -> value
_HOVER = [0, None]    # (the region's pointer, (group, value)): the button under the mouse
_HANDLE = []          # the bar's draw handler while a pick runs
_FONT = 0             # Blender's UI font


# ── The settings ──────────────────────────────────────────────────────────────

def stored(scene):
    '''The bar's settings as clicked (kept until X).'''
    return {k: getattr(scene, p, DEFAULTS[k]) for k, p in PROPS.items()}


def current(scene):
    '''What the next cone does: the bar's settings with this pick's keys over them.'''
    s = stored(scene)
    s.update(KEYS)
    return s


def encode(s):
    '''Settings as text, for the click's own operator (its redo repeats them).'''
    return ' '.join((s['type'], s['pivot'], s['orient'], s['bisect'], '1' if s['decal'] else '0'))


def decode(text):
    parts = (text or '').split()
    if (len(parts) != 5 or parts[0] not in TYPES or parts[1] not in PIVOTS or parts[2] not in ORIENTS
            or parts[3] not in BISECTS):
        return None
    return {'type': parts[0], 'pivot': parts[1], 'orient': parts[2], 'bisect': parts[3], 'decal': parts[4] == '1'}


def reset(scene):
    '''X: every setting back to the default (a regular mirror across the origin), this pick's keys too.'''
    for k, p in PROPS.items():
        setattr(scene, p, DEFAULTS[k])
    KEYS.clear()


def greyed(s, group, decal_ok=True):
    '''Bisect is greyed out under Flip (no copy to cut); Decal Flip on meshes with no UVs.'''
    return (group == 'bisect' and s['type'] == 'FLIP') or (group == 'decal' and not decal_ok)


def press(scene, key, decal_ok=True):
    '''A key in the pick; False when it isn't one of the bar's. F / P / O / B / D change this pick only, X resets every
       setting, Tab folds the bar away and back, H hides the key list.'''
    if key == 'X':
        reset(scene)
        return True
    if key == 'H':
        SHOW_LEGEND[0] = not SHOW_LEGEND[0]
        return True
    if key == 'TAB':
        scene.meshworks_mirror_bar_folded = not scene.meshworks_mirror_bar_folded
        return True
    group = _KEY_GROUP.get(key)
    if group is None:
        return False
    s = current(scene)
    if not greyed(s, group, decal_ok):
        if group == 'decal':
            KEYS['decal'] = not s['decal']
        else:
            seq = _CYCLE[group]
            KEYS[group] = seq[(seq.index(s[group]) + 1) % len(seq)]
    return True


def click(scene, group, value, decal_ok=True):
    '''A button on the bar: kept (through later Alt+X) until X. The lit Bisect button clicked again: Bisect off (it
       has no Off button: nothing lit is off).'''
    if group == 'reset':
        reset(scene)
        return
    if group == 'fold':
        scene.meshworks_mirror_bar_folded = False
        return
    s = current(scene)
    if group not in PROPS or greyed(s, group, decal_ok):
        return
    if group == 'decal':
        value = not s['decal']
    elif group == 'bisect' and s['bisect'] == value:
        value = 'OFF'
    setattr(scene, PROPS[group], value)
    KEYS.pop(group, None)


def decal_possible(context):
    '''Decal Flip works on the UVs: something to mirror has them.'''
    from . import ot
    targets, _ref = ot._mirror_targets(context, current(context.scene)['pivot'])
    return any(o.type == 'MESH' and len(o.data.uv_layers) for o in targets)


# ── The plane, Flip and Bisect + Face ─────────────────────────────────────────

def _unit_axes(m3):
    '''m3's columns at unit length (a zero one: that world axis).'''
    out = Matrix.Identity(3)
    for i in range(3):
        c = Vector((m3[0][i], m3[1][i], m3[2][i]))
        if c.length < 1e-12:
            continue
        c.normalize()
        for r in range(3):
            out[r][i] = c[r]
    return out


def plane_frame(context, obj, ref, s):
    '''(origin, axes) of obj's mirror for settings s: the pivot's point, the orientation's unit axes (a 3x3, an axis
       per column). Active Origin: ref's origin (obj's own with no ref); Individual Origins: obj's own. Local: the
       axes of that object (obj's own with Cursor / Global).'''
    piv = s['pivot']
    host = (ref if ref is not None else obj) if piv == 'ACTIVE' else (obj if piv == 'INDIVIDUAL' else None)
    cursor = context.scene.cursor
    if host is not None:
        origin = host.matrix_world.translation.copy()
    elif piv == 'CURSOR':
        origin = cursor.location.copy()
    else:
        origin = Vector((0.0, 0.0, 0.0))
    if s['orient'] == 'LOCAL':
        axes = _unit_axes((host if host is not None else obj).matrix_world.to_3x3())
    elif s['orient'] == 'CURSOR':
        axes = _unit_axes(cursor.matrix.to_3x3())
    else:
        axes = Matrix.Identity(3)
    return origin, axes


def reflection(origin, n):
    '''The world matrix mirroring across the plane through origin, normal n.'''
    n = n.normalized()
    h = Matrix.Identity(3)
    for r in range(3):
        for c in range(3):
            h[r][c] -= 2.0 * n[r] * n[c]
    m = h.to_4x4()
    m.translation = origin - h @ origin
    return m


def _delta_free(o):
    return (o.delta_location.length < 1e-9 and (o.delta_scale - Vector((1.0, 1.0, 1.0))).length < 1e-9
            and all(abs(a) < 1e-9 for a in o.delta_rotation_euler)
            and abs(o.delta_rotation_quaternion.angle) < 1e-9)


def reflect_object(obj, refl, n, world=None):
    '''Flip: obj across refl's plane (n its world normal), its world matrix refl @ its own — kept as one negative
       scale on its axis nearest n and its rotation its own, as Blender's own Ctrl+M leaves an object. Its children
       go with it. `world`: where it lands, worked out before its parent moved (Individual Origins).'''
    if world is None:
        world = refl @ obj.matrix_world
        m3 = obj.matrix_world.to_3x3()
    else:
        m3 = world.to_3x3()   # (an axis leans on n as much either side of the plane)
    if (obj.parent is None or obj.parent_type == 'OBJECT') and _delta_free(obj):
        p = obj.parent.matrix_world @ obj.matrix_parent_inverse if obj.parent is not None else Matrix.Identity(4)
        try:
            basis = p.inverted() @ world
        except ValueError:
            basis = None
        if basis is not None:

            def lean(i):
                c = Vector((m3[0][i], m3[1][i], m3[2][i]))
                return abs(c.normalized().dot(n)) if c.length > 1e-12 else -1.0
            k = max(range(3), key=lean)
            b3 = basis.to_3x3()
            neg = b3.determinant() < 0.0
            if neg:
                for r in range(3):
                    b3[r][k] = -b3[r][k]
            _loc, q, sc = b3.to_4x4().decompose()
            sc = Vector(sc)
            if neg:
                sc[k] = -sc[k]
            back = Matrix.LocRotScale(basis.translation, q, sc)
            tol = 1e-5 * max(1.0, max(abs(basis[r][c]) for r in range(4) for c in range(4)))
            if all(abs(back[r][c] - basis[r][c]) <= tol for r in range(4) for c in range(4)):
                obj.location = basis.translation
                mode = obj.rotation_mode
                if mode == 'QUATERNION':
                    obj.rotation_quaternion = q
                elif mode == 'AXIS_ANGLE':
                    axis, angle = q.to_axis_angle()
                    obj.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
                else:
                    obj.rotation_euler = q.to_euler(mode, obj.rotation_euler)
                obj.scale = sc
                return
    # a bone / vertex parent, delta transforms, a skewed parent: Blender's own split of the matrix
    obj.matrix_world = world


def flip_u(me):
    '''Decal Flip on a flipped object: every UV map's U turned round its middle (u -> 1 - u), as the Mirror
       modifier's Mirror U turns its copy's.'''
    for uv in me.uv_layers:
        a = me.attributes.get(uv.name)
        if a is None or a.data_type != 'FLOAT2' or a.domain != 'CORNER':
            continue
        buf = [0.0] * (2 * len(a.data))
        a.data.foreach_get('vector', buf)
        buf[0::2] = [1.0 - u for u in buf[0::2]]
        a.data.foreach_set('vector', buf)
    me.update()


def cut_half(obj, origin, keep, fill=True):
    '''Bisect (Ryuu, 2026-11-04: "slice the cube in half and add a face, or don't add a face"): obj's mesh sliced
       through the plane (origin, normal keep; world), the half away from keep taken off, left open; fill: the cut
       closed with faces (On + Face). Nothing done (False) when the plane misses the mesh, or every point is on the
       side that goes.'''
    me = obj.data
    mw = obj.matrix_world
    try:
        co = mw.inverted() @ origin
    except ValueError:
        return False
    no = mw.to_3x3().transposed() @ keep   # a plane's normal into the mesh's space
    if no.length < 1e-12:
        return False
    no.normalize()
    eps = 1e-5
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        ds = [no.dot(v.co - co) for v in bm.verts]
        if not ds or max(ds) <= eps or min(ds) >= -eps:
            return False
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=eps,
                               plane_co=co, plane_no=no, clear_inner=True)

        def on(v):
            return abs(no.dot(v.co - co)) <= 2.0 * eps
        rim = [e for e in bm.edges if e.is_boundary and on(e.verts[0]) and on(e.verts[1])] if fill else []
        if rim:
            bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=True, edges=rim, normal=-no)
            for f in bm.faces:
                if all(on(v) for v in f.verts):
                    f.normal_update()
                    if f.normal.dot(no) > 0.0:
                        f.normal_flip()   # the cap faces out, away from the half kept
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    return True


# ── The bar ───────────────────────────────────────────────────────────────────

_GROUPS = (
    ('type', '', (('MIRROR', 'Mirror'), ('FLIP', 'Flip')), 'F'),
    ('pivot', 'Pivot', (('ACTIVE', 'Active Origin'), ('INDIVIDUAL', 'Individual Origins'), ('CURSOR', 'Cursor'),
                        ('GLOBAL', 'Global')), 'P'),
    ('orient', 'Orientation', (('LOCAL', 'Local'), ('GLOBAL', 'Global'), ('CURSOR', 'Cursor')), 'O'),
    ('bisect', 'Bisect', (('ON', 'On'), ('FACE', 'On + Face')), 'B'),
    ('decal', '', ((True, 'Decal Flip'),), 'D'),
    ('reset', '', ((None, 'Reset'),), 'X'),
)
_ONE_ROW = tuple(g[0] for g in _GROUPS)
_TWO_ROWS = (('type', 'bisect', 'decal', 'reset'), ('pivot', 'orient'))


def _scale():
    try:
        return bpy.context.preferences.system.ui_scale
    except AttributeError:
        return 1.0


class _Sizes:
    '''The bar's sizes in pixels: Blender's header widgets' (20 px tall, 11 pt text) times the UI scale.'''
    def __init__(self, s):
        self.h = round(20 * s)
        self.font = 11 * s
        self.pad = round(7 * s)          # a button's text to its sides
        self.gap = max(1, round(2 * s))  # between the options in a group (Ryuu: not "glued together")
        self.label = round(5 * s)        # a group's name to its first button
        self.key = round(5 * s)          # a group's last button to its key letter
        self.group = round(14 * s)       # a key letter to the next group
        self.box = round(4 * s)          # the backdrop round the buttons
        self.top = round(6 * s)          # the bar under the header
        self.row = round(3 * s)          # between two rows


def _free(region, area):
    '''The part of the region no header, toolbar or sidebar lies over (with Region Overlap they lie over the
       viewport): (left, right, top) in region pixels.'''
    left, right, top = 0, region.width, region.height
    for r in area.regions:
        if r.type == 'WINDOW' or r.width <= 1 or r.height <= 1:
            continue
        if (r.x >= region.x + region.width or r.x + r.width <= region.x
                or r.y >= region.y + region.height or r.y + r.height <= region.y):
            continue
        if r.alignment == 'TOP':
            top = min(top, r.y - region.y)
        elif r.alignment == 'LEFT':
            left = max(left, r.x + r.width - region.x)
        elif r.alignment == 'RIGHT':
            right = min(right, r.x - region.x)
    return left, right, top


def layout(context, region, area):
    '''The bar in region pixels: ([(kind, group, value, text, x, y, w, h)], its backdrop (x, y, w, h)); kind 'button',
       'label' (a group's name) or 'key' (its key letter). Centred under the header, between the toolbar and the
       sidebar; two rows when one doesn't fit there; folded (Tab): one small button.'''
    m = _Sizes(_scale())
    blf.size(_FONT, m.font)

    def tw(t):
        return blf.dimensions(_FONT, t)[0]
    by = {g[0]: g for g in _GROUPS}

    def row(names):
        out, x = [], 0.0
        for i, name in enumerate(names):
            group, label, opts, key = by[name]
            if i:
                x += m.group
            if label:
                w = tw(label)
                out.append(('label', group, None, label, x, w))
                x += w + m.label
            for j, (value, text) in enumerate(opts):
                if j:
                    x += m.gap
                w = round(tw(text) + 2 * m.pad)
                out.append(('button', group, value, text, x, w))
                x += w
            x += m.key
            w = tw(key)
            out.append(('key', group, None, key, x, w))
            x += w
        return out, x

    left, right, top = _free(region, area)
    if getattr(context.scene, 'meshworks_mirror_bar_folded', False):
        text = 'Flip' if current(context.scene)['type'] == 'FLIP' else 'Mirror'
        w = round(tw(text) + 2 * m.pad)
        rows = [([('button', 'fold', None, text, 0.0, w), ('key', 'fold', None, 'Tab', w + m.key, tw('Tab'))],
                 w + m.key + tw('Tab'))]
    else:
        rows = [row(_ONE_ROW)]
        if rows[0][1] + 2 * m.box > right - left:
            rows = [row(r) for r in _TWO_ROWS]
    width = max(wd for _items, wd in rows)
    placed = []
    y = top - m.top - m.box - m.h
    for items, wd in rows:
        x0 = left + ((right - left) - wd) / 2.0
        for kind, group, value, text, x, w in items:
            placed.append((kind, group, value, text, round(x0 + x), y, round(w), m.h))
        y -= m.h + m.row
    bh = len(rows) * m.h + (len(rows) - 1) * m.row + 2 * m.box
    back = (round(left + ((right - left) - width) / 2.0 - m.box), top - m.top - bh, round(width + 2 * m.box), bh)
    return placed, back


def hit(context, region, area, mx, my):
    '''(group, value) of the button at region pixel (mx, my); ('bar', None) on the bar off a button; None off it.'''
    items, (bx, by, bw, bh) = layout(context, region, area)
    for kind, group, value, _text, x, y, w, h in items:
        if kind == 'button' and x <= mx < x + w and y <= my < y + h:
            return group, value
    if bx <= mx < bx + bw and by <= my < by + bh:
        return 'bar', None
    return None


def region_at(context, event):
    '''(area, region): the 3D view's viewport under the mouse, else (None, None).'''
    x, y = getattr(event, 'mouse_x', None), getattr(event, 'mouse_y', None)
    win = getattr(context, 'window', None)
    screen = win.screen if win is not None else None
    if x is None or screen is None:
        return None, None
    for a in screen.areas:
        if a.type != 'VIEW_3D':
            continue
        for r in a.regions:
            if r.type == 'WINDOW' and r.x <= x < r.x + r.width and r.y <= y < r.y + r.height:
                return a, r
    return None, None


def set_hover(region, on):
    '''The button under the mouse; True when it changed (the view wants a redraw).'''
    new = [region.as_pointer() if region is not None else 0, on if on and on[0] != 'bar' else None]
    if new == _HOVER:
        return False
    _HOVER[:] = new
    return True


def _rounded(x, y, w, h, r, seg=5):
    r = max(0.0, min(r, w / 2.0, h / 2.0))
    pts = []
    for cx, cy, a0 in ((x + w - r, y + h - r, 0.0), (x + r, y + h - r, 90.0), (x + r, y + r, 180.0),
                       (x + w - r, y + r, 270.0)):
        for i in range(seg + 1):
            a = math.radians(a0 + 90.0 * i / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _fill(pts, color):
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    n = len(pts)
    sh.bind()
    sh.uniform_float('color', color)
    batch_for_shader(sh, 'TRIS', {'pos': [(cx, cy)] + pts},
                     indices=[(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]).draw(sh)


def _outline(pts, color):
    '''A smooth 1 px line round a button, as Blender's widgets have.'''
    sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    sh.bind()
    sh.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
    sh.uniform_float('lineWidth', float(bpy.context.preferences.system.pixel_size))
    sh.uniform_float('color', color)
    batch_for_shader(sh, 'LINE_STRIP', {'pos': [(px, py, 0.0) for px, py in pts + pts[:1]]}).draw(sh)


def _lit(s, group, value):
    if group == 'decal':
        return bool(s['decal'])
    if group in ('reset', 'fold'):
        return False
    return s.get(group) == value


def draw_bar(context):
    '''The bar in this region (a POST_PIXEL draw); raises on a draw error (the tests call it straight).'''
    region, area = context.region, context.area
    if region is None or area is None or not getattr(context.window_manager, 'meshworks_mirror_active', False):
        return
    items, (bx, by, bw, bh) = layout(context, region, area)
    th = context.preferences.themes[0]
    ui = th.user_interface
    head = tuple(th.view_3d.space.header)
    # Blender 5.3 renamed header_text → text on ThemeSpaceGradient. Fall back for older builds.
    names = tuple(getattr(th.view_3d.space, 'header_text', None) or th.view_3d.space.text)
    s = current(context.scene)
    decal_ok = decal_possible(context)
    hover = _HOVER[1] if _HOVER[0] == region.as_pointer() else None
    m = _Sizes(_scale())
    blf.size(_FONT, m.font)
    cap = blf.dimensions(_FONT, 'H')[1]
    gpu.state.blend_set('ALPHA')
    try:
        _fill(_rounded(bx, by, bw, bh, ui.wcol_radio.roundness * m.h + m.box), head[:3] + (max(0.85, head[3]),))
        for kind, group, value, text, x, y, w, h in items:
            grey = greyed(s, group, decal_ok)
            fade = 0.4 if grey else 1.0
            ty = round(y + (h - cap) / 2.0)
            if kind != 'button':
                k = 0.55 if kind == 'key' else 0.78   # the key letters a darker grey than the group names
                blf.color(_FONT, names[0] * k, names[1] * k, names[2] * k, fade)
                blf.position(_FONT, x, ty, 0)
                blf.draw(_FONT, text)
                continue
            wc = ui.wcol_tool if group in ('reset', 'fold') else (ui.wcol_toggle if group == 'decal' else ui.wcol_radio)
            on = _lit(s, group, value) and not grey
            inner = tuple(wc.inner_sel if on else wc.inner)
            if hover == (group, value) and not grey:
                inner = tuple(min(1.0, c + 0.06) for c in inner[:3]) + inner[3:]
            pts = _rounded(x, y, w, h, wc.roundness * m.h)
            _fill(pts, inner[:3] + (inner[3] * fade,))
            line = tuple(wc.outline)
            _outline(pts, line[:3] + ((line[3] if len(line) > 3 else 1.0) * fade,))
            tc = tuple(wc.text_sel if on else wc.text)
            blf.color(_FONT, tc[0], tc[1], tc[2], fade)
            blf.position(_FONT, round(x + (w - blf.dimensions(_FONT, text)[0]) / 2.0), ty, 0)
            blf.draw(_FONT, text)
    finally:
        gpu.state.blend_set('NONE')
    if SHOW_LEGEND[0]:
        from . import ot
        ot._draw_shortcuts_box(context, 'MIRROR', LEGEND)


_DRAW_ERR = [None]


def _draw():
    try:
        draw_bar(bpy.context)
    except Exception as e:   # once in the console, not every redraw
        if _DRAW_ERR[0] != str(e):
            _DRAW_ERR[0] = str(e)
            print(F'MeshWorks: mirror bar draw failed: {e}')


def show():
    if not _HANDLE:
        _HANDLE.append(bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL'))


def hide():
    while _HANDLE:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_HANDLE.pop(), 'WINDOW')
        except (ValueError, RuntimeError):
            pass
    _HOVER[:] = [0, None]


def register():
    KEYS.clear()


def unregister():
    hide()
    KEYS.clear()
