'''Q > Array's snapping (Ryuu, 2026-11-24: "when you're arraying ... if you press Control, gonna start snapping. If you
release Control, gonna stop snapping. But you could also permanently turn on snapping in Control tilde, or in this menu
up top ... If you press Tab, you can see the menu on the top, just the same menu as we have for ... Smart Scale. And
you're gonna just have snapping options on and off ... and just measurements"): a straight array's gap between its
copies, a round one's radius, in whole steps of the scene's unit — cm, m, in or ft, as Smart Scale's bar sets it, each
with a step of its own, kept in the Preferences (Ctrl+` shows them; Save Preferences keeps them). Ctrl while dragging
flips it; Tab's pause shows the bar at the top.'''
import bpy

UNIT_PROPS = {'CENTIMETERS': 'array_inc_cm', 'METERS': 'array_inc_m', 'INCHES': 'array_inc_in', 'FEET': 'array_inc_ft'}
UNIT_TEXT = (('CENTIMETERS', 'cm'), ('METERS', 'm'), ('INCHES', 'in'), ('FEET', 'ft'))
PRESETS = (1, 2, 5, 10, 25, 50, 100)


def _ts():
    from . import to_shape   # (here, not at the top: to_shape imports ot, which imports this)
    return to_shape


def _prefs():
    from .qui import _prefs as get
    return get()


def unit(context):
    '''The scene's length unit as Smart Scale reads it: CENTIMETERS / METERS / INCHES / FEET.'''
    return _ts()._active_length_unit(context)


def symbol(context):
    return _ts()._UNIT_INFO[unit(context)][0]


def on():
    '''Snapping switched on for good (Ctrl then drags free).'''
    p = _prefs()
    return bool(getattr(p, 'array_snap', False)) if p is not None else False


def set_on(value):
    p = _prefs()
    if p is not None:
        p.array_snap = bool(value)


def count(context):
    '''How many of the unit one step is.'''
    u = unit(context)
    p = _prefs()
    if p is None:
        return float(_ts()._UNIT_INFO[u][2])
    return float(getattr(p, UNIT_PROPS[u]))


def set_count(context, n):
    p = _prefs()
    if p is not None:
        setattr(p, UNIT_PROPS[unit(context)], max(0.01, float(n)))


def step(context):
    '''One step in Blender units (the scene's unit scale minded).'''
    metres = count(context) * _ts()._UNIT_INFO[unit(context)][1]
    s = context.scene.unit_settings.scale_length
    return metres / s if s > 0.0 else metres


def label(context):
    v = count(context)
    n = F'{int(round(v))}' if abs(v - round(v)) < 1e-3 else F'{v:g}'
    return F'{n} {symbol(context)}'


def set_unit(context, key):
    '''The scene's length unit, as Smart Scale's bar sets it.'''
    us = context.scene.unit_settings
    us.system = 'IMPERIAL' if key in _ts()._IMPERIAL_UNITS else 'METRIC'
    try:
        us.length_unit = key
    except Exception:
        pass


def snapped(value, st):
    '''value to the nearest whole step.'''
    return round(value / st) * st if st > 0.0 else value


class Bar:
    '''The snap bar on Tab's pause, at the top as Smart Scale's: Snap, cm / m / in / ft, the step and its list.'''

    def __init__(self):
        self.rects = {}        # key -> (x1, y1, x2, y2), from the last draw
        self.list_rects = {}   # preset count -> rect, while the list is open
        self.backdrop = None
        self.open = False
        self.mx = self.my = -1

    def items(self, context):
        u = unit(context)
        return ([('snap', 'Snap', on())] + [(k, t, u == k) for k, t in UNIT_TEXT]
                + [('inc', label(context), False), ('inc_arrow', '▾', False)])

    def hit(self, mx, my):
        '''The button (or a step in the open list) under the mouse, or None.'''
        for k, (x1, y1, x2, y2) in list(self.list_rects.items()) + list(self.rects.items()):
            if x1 <= mx <= x2 and y1 <= my <= y2:
                return k
        return None

    def over(self, mx, my):
        '''Anywhere on the bar's backdrop.'''
        b = self.backdrop
        return b is not None and b[0] <= mx <= b[2] and b[1] <= my <= b[3]

    def press(self, context, key):
        '''A click on key (a button, a step in the open list, or None: elsewhere). True: the bar took it.'''
        if isinstance(key, (int, float)) and not isinstance(key, bool):
            set_count(context, key)
            self.open = False
            return True
        if key == 'snap':
            set_on(not on())
            self.open = False
            return True
        if key in UNIT_PROPS:
            set_unit(context, key)
            self.open = False
            return True
        if key in ('inc', 'inc_arrow'):
            self.open = not self.open
            return True
        if self.open:
            self.open = False   # (a click off the open list closes it, nothing else)
            return True
        return False

    def wheel(self, context, key, direction, ctrl=False):
        '''Scroll over the step: one more or less (Ctrl: ten).'''
        if key not in ('inc', 'inc_arrow'):
            return False
        set_count(context, max(1.0, count(context) + direction * (10.0 if ctrl else 1.0)))
        return True

    def draw(self, context):
        '''Smart Scale's bar, its look and place: centred under the header, the theme's header backdrop and toggles.'''
        import blf
        import gpu
        from . import mirror_bar as _mb
        region, area = context.region, context.area
        if region is None or area is None:
            return
        m = _mb._Sizes(_mb._scale())
        font = _mb._FONT
        blf.size(font, m.font)
        th = context.preferences.themes[0]
        ui = th.user_interface
        head = tuple(th.view_3d.space.header)
        wc_tog, wc_num = ui.wcol_toggle, ui.wcol_num
        items = self.items(context)
        pad = m.pad
        ws = [round(blf.dimensions(font, t)[0] + 2 * pad) for _k, t, _on in items]
        gaps = [m.gap] * (len(items) - 1)
        gaps[0] = m.group      # Snap, then the units
        gaps[4] = m.group      # the units, then the step
        gaps[-1] = 0           # the arrow hugs the step
        total = sum(ws) + sum(gaps)
        left, right, top = _mb._free(region, area)
        y = top - m.top - m.box - m.h
        x0 = left + ((right - left) - total) / 2.0
        bx, by = round(x0 - m.box), top - m.top - (m.h + 2 * m.box)
        bw, bh = round(total + 2 * m.box), m.h + 2 * m.box
        self.backdrop = (bx, by, bx + bw, by + bh)
        cap = blf.dimensions(font, 'H')[1]
        self.rects = {}
        gpu.state.blend_set('ALPHA')
        try:
            _mb._fill(_mb._rounded(bx, by, bw, bh, ui.wcol_radio.roundness * m.h + m.box),
                      head[:3] + (max(0.85, head[3]),))

            def button(x, w, text, wc, lit):
                fx, fy, fw, fh = round(x), y, w, m.h
                hov = fx <= self.mx < fx + fw and fy <= self.my < fy + fh
                base = tuple(wc.inner_sel if lit else wc.inner)
                if hov:
                    base = tuple(min(1.0, c + 0.06) for c in base[:3]) + base[3:]
                pts = _mb._rounded(fx, fy, fw, fh, wc.roundness * fh)
                _mb._fill(pts, base[:3] + (base[3] if len(base) > 3 else 1.0,))
                line = tuple(wc.outline)
                _mb._outline(pts, line[:3] + ((line[3] if len(line) > 3 else 1.0),))
                tc = tuple(wc.text_sel if lit else wc.text)
                blf.color(font, tc[0], tc[1], tc[2], 1.0)
                blf.position(font, round(fx + (fw - blf.dimensions(font, text)[0]) / 2.0),
                             round(fy + (fh - cap) / 2.0), 0)
                blf.draw(font, text)
                return (fx, fy, fx + fw, fy + fh)

            x = x0
            for i, ((key, text, lit), w) in enumerate(zip(items, ws)):
                self.rects[key] = button(x, w, text, wc_num if key in ('inc', 'inc_arrow') else wc_tog,
                                         lit or (key in ('inc', 'inc_arrow') and self.open))
                x += w + (gaps[i] if i < len(gaps) else 0)
            self.list_rects = {}
            if self.open:
                sym = symbol(context)
                rows = [(n, F'{n} {sym}') for n in PRESETS]
                it_w = max(round(blf.dimensions(font, t)[0] + 2 * pad) for _n, t in rows)
                right_edge = self.rects['inc_arrow'][2]
                dx, dy_top = right_edge - it_w, by - m.row
                dh = len(rows) * m.h + 2 * m.box
                _mb._fill(_mb._rounded(dx - m.box, dy_top - dh, it_w + 2 * m.box, dh,
                                       ui.wcol_radio.roundness * m.h + m.box), head[:3] + (max(0.92, head[3]),))
                for n_i, (n, text) in enumerate(rows):
                    iy = dy_top - m.box - (n_i + 1) * m.h
                    r = (dx, iy, dx + it_w, iy + m.h)
                    self.list_rects[n] = r
                    hov = r[0] <= self.mx < r[2] and r[1] <= self.my < r[3]
                    inner = tuple(wc_tog.inner_sel if hov else wc_tog.inner)
                    _mb._fill(_mb._rounded(r[0], r[1], it_w, m.h, wc_tog.roundness * m.h),
                              inner[:3] + (inner[3] if len(inner) > 3 else 1.0,))
                    tc = tuple(wc_tog.text_sel if hov else wc_tog.text)
                    blf.color(font, tc[0], tc[1], tc[2], 1.0)
                    blf.position(font, round(r[0] + (it_w - blf.dimensions(font, text)[0]) / 2.0),
                                 round(r[1] + (m.h - cap) / 2.0), 0)
                    blf.draw(font, text)
        finally:
            gpu.state.blend_set('NONE')


class MESHWORKS_OT_array_snap_unit(bpy.types.Operator):
    '''Array snapping's unit: the scene's own'''
    bl_idname = 'meshworks.array_snap_unit'
    bl_label = 'Unit'
    bl_options = {'INTERNAL'}

    unit: bpy.props.EnumProperty(items=[(k, t, '') for k, t in UNIT_TEXT], default='CENTIMETERS')

    @classmethod
    def description(cls, context, properties):
        return {'CENTIMETERS': 'Scene units: centimetres', 'METERS': 'Scene units: metres',
                'INCHES': 'Scene units: inches', 'FEET': 'Scene units: feet'}.get(properties.unit, '')

    def execute(self, context):
        set_unit(context, self.unit)
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        return {'FINISHED'}


_CLASSES = (MESHWORKS_OT_array_snap_unit,)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
