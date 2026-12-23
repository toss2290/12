'''Smart Bevel's click (Ryuu, 2026-11-25: "a bevel on an edge that's going to be procedural ... adjusting to the topology
... like a live bevel, but just on one or two edges"): Edit Mode Q > Smart Bevel on picked edges. Each click marks them
in a hidden edge float of its own (nt.EDGE_MARKS and a tag: 1 on the picked edges) and adds a Bevel of its own reading
it (MW Edge Bevel, numbered when there are several: Weight limit, shown in Edit Mode). The mark rides the mesh, so the
bevel forms again wherever the edges go: moved, a loop cut across them, a cut through them. Then the width drag, as Q >
Bevel's (mouse left bigger, Scroll segments, P / A profile / width, Click approves; Right-click leaves nothing: no
modifier, no mark). Picked edges all in one MW Edge Bevel already: that one is adjusted instead. Ctrl+W stays the bevel
through the topology (topo_pacman.py: "When you press Control W, it's going to add this kind of like a Pac-Man type
bevel"); Object Mode Q > Bevel adjusts the MW Edge Bevels too, Q stepping through every bevel of the part (ot.py).
- Sort Modifiers puts it before the cuts (ot._sort_modifiers): its round on the straight edge, the cuts going into
  it, MW Bevel's small one over everything (2026-11-26: sorted under a later cut it fanned out into the cut's rim).
- Bool AutoShade: the twin's copy of it reads the mark on the twin's mesh (nt.edge_marks, in this tool's undo step).
- Undo: its changes made in Object Mode as it finishes and back into Edit Mode, as Q > Bevel's from Edit Mode.'''
import os

import bmesh
import bpy
from bpy import props
from . import qui as _qui

_START_W = 0.04       # a new edge bevel's width: twice a new MW Bevel's, at most a quarter of the shortest picked edge
_START_SEG = 6        # its segments: each turn 15 deg on a square edge, clear of MW Bevel's 30 deg angle limit
_START_PROFILE = 0.5  # a round


def _ot():
    from . import ot
    return ot


def _nt():
    from . import nt
    return nt


def _edit_objects(context):
    '''The meshes in Edit Mode this file owns: each object (two sharing a mesh share its mark, each has its modifier).'''
    return [o for o in context.objects_in_mode if o.type == 'MESH' and o.library is None
            and o.data is not None and o.data.library is None]


def _picked(bm):
    '''bm's picked edges (shown ones).'''
    return [e for e in bm.edges if e.select and not e.hide]


def _free_name(obj):
    '''MW Edge Bevel, else MW Edge Bevel 2, 3 … — the first free on obj.'''
    base = _ot()._EDGE_BEVEL
    if obj.modifiers.get(base) is None:
        return base
    k = 2
    while obj.modifiers.get(F'{base} {k}') is not None:
        k += 1
    return F'{base} {k}'


def _new_mark(bm):
    '''A mark name no layer of bm has: the prefix and a random tag (a cutter's mark riding its boolean onto the part, or
       two meshes joined, never meet one of the part's own).'''
    while True:
        name = F'{_ot()._EDGE_BEVEL_MARK}_{os.urandom(3).hex()}'
        if bm.edges.layers.float.get(name) is None:
            return name


def _set_up(m, mark, width):
    '''A new MW Edge Bevel's settings: the mark's edges alone, a round, MW Bevel's miters, no clamp, no loop slide.'''
    m.limit_method = 'WEIGHT'
    m.edge_weight = mark
    m.width = width
    m.segments = _START_SEG
    m.profile = _START_PROFILE
    m.miter_outer = 'MITER_ARC'
    m.use_clamp_overlap = False
    m.loop_slide = False
    m.harden_normals = False
    m.show_in_editmode = True
    m.show_on_cage = False


class MESHWORKS_OT_edge_bevel(bpy.types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: live bevel on the picked edges.\n𝗖𝘁𝗿𝗹+𝗪: bevel through the topology.\n𝗣 𝘁𝗵𝗲𝗻 𝟭: reset the profile'''
    # (the third line: both drags', the click's and Ctrl+W's; Ryuu, 2026-12-03: "add this to the ... tooltip, right? For
    # the Control W menu")
    bl_idname = 'meshworks.edge_bevel'
    bl_label = 'Smart Bevel'
    bl_options = {'REGISTER', 'UNDO'}

    # No redo panel (as Q > Bevel's): the drag sets the bevel; a script sets these (execute)
    width: props.FloatProperty(name='Width', default=_START_W, min=0.0, subtype='DISTANCE',
                               options={'HIDDEN', 'SKIP_SAVE'})
    segments: props.IntProperty(name='Segments', default=_START_SEG, min=1, max=100, options={'HIDDEN', 'SKIP_SAVE'})
    profile: props.FloatProperty(name='Profile', default=_START_PROFILE, min=0.0, max=1.0,
                                 options={'HIDDEN', 'SKIP_SAVE'})

    _SHORTCUTS = [
        ('Mouse', 'Width / Profile'),
        ('Scroll', 'Segments'),
        ('P', 'Profile'),
        ('A', 'Width'),
        ('Ctrl+P', 'Profile as it was'),
        ('R', 'Reset the profile'),
        ('P then 1', 'Reset the profile'),
        ('Shift', 'Slow'),
        ('H', 'Hide this panel'),
        ('Click', 'Approve'),
        ('Right-click', 'Cancel'),
    ]

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'

    # ── start ──────────────────────────────────────────────────────────────────

    def _start(self, context):
        '''Each picked edge set its bevel: the MW Edge Bevel that has them all already, else a new mark and a new MW Edge
           Bevel reading it. None when started, else the operator's return.'''
        ot = _ot()
        objs = _edit_objects(context)
        picks = {}   # mesh -> (its edit BMesh, the shortest picked edge)
        for o in objs:
            me = o.data
            if me in picks:
                continue
            bm = bmesh.from_edit_mesh(me)
            lengths = [e.calc_length() for e in _picked(bm)]
            if lengths:
                picks[me] = (bm, min(lengths))
        if not picks:
            self.report({'WARNING'}, 'Smart Bevel: pick an edge first')
            return {'CANCELLED'}
        self._edit = [o.name for o in context.objects_in_mode]
        self._active = context.view_layer.objects.active.name
        self._selected = [o.name for o in context.selected_objects]
        self._select_mode = tuple(context.tool_settings.mesh_select_mode)
        self._new = []        # (object, modifier) this click added: Right-click takes them off
        self._layers = []     # (mesh, mark) this click added: Right-click takes them off
        self._was = {}        # (object, modifier): (width, segments, profile) of one adjusted: Right-click puts it back
        self._bevels = []
        made = {}             # mesh -> the mark this click made on it
        held = {}             # mesh -> its picked edges (fetched again once a layer is added: it frees their wrappers)
        for o in objs:
            if o.data not in picks:
                continue
            bm, short = picks[o.data]
            if o.data not in held:
                held[o.data] = _picked(bm)
            have = None
            for m in reversed(ot._edge_bevels(o)):
                layer = bm.edges.layers.float.get(m.edge_weight)
                if layer is not None and all(e[layer] > 0.5 for e in held[o.data]):
                    have = m
                    break
            if have is not None:
                self._was[(o.name, have.name)] = (have.width, have.segments, have.profile)
                self._bevels.append(have)
                continue
            mark = made.get(o.data)
            if mark is None:
                mark = _new_mark(bm)
                bm.edges.layers.float.new(mark)
                layer = bm.edges.layers.float.get(mark)
                held[o.data] = _picked(bm)   # (fetched again: a new layer frees the BMesh's element wrappers)
                for e in held[o.data]:
                    e[layer] = 1.0
                made[o.data] = mark
                self._layers.append((o.data, mark))
            m = o.modifiers.new(_free_name(o), 'BEVEL')
            _set_up(m, mark, min(_START_W, 0.25 * short) if short > 0.0 else _START_W)
            ot._sort_modifiers(o)
            ot._enforce_tail_order(o)
            self._new.append((o.name, m.name))
            self._bevels.append(m)
        # the box's edge count: the edges the first one's mark takes (an adjusted one's, not just the picked)
        first = self._bevels[0]
        bm = picks[first.id_data.data][0]
        layer = bm.edges.layers.float.get(first.edge_weight)
        self._edges = sum(1 for e in bm.edges if e[layer] > 0.5) if layer is not None else 0
        for me in made:
            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
        # Bool AutoShade: the twin's mesh marked too, so its copy of the bevel rounds as the part does (nt.edge_marks)
        for o in objs:
            if o.data in made:
                _nt().edge_marks(o, picks[o.data][0])
        return None

    # ── finish / cancel ────────────────────────────────────────────────────────

    def _targets(self):
        out = []
        for b in self._bevels:
            try:
                o = b.id_data
            except ReferenceError:
                continue
            if o not in out:
                out.append(o)
        return out

    def _finish(self, context):
        '''Approved: Object Mode for the rest (its mark into the mesh's own data, Sort Modifiers, Bool AutoShade's twin
           and settle, 5.2's object step), then back into Edit Mode on the same meshes, the select mode as it was.'''
        ot, nt = _ot(), _nt()
        targets = self._targets()
        last = {}
        for b in self._bevels:
            try:
                last[b.id_data.name] = b.name
            except ReferenceError:
                pass
        vl = context.view_layer
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception as e:
            print(F'MeshWorks: Smart Bevel: out of Edit Mode failed: {e}')
        for o in targets:
            ot._sort_modifiers(o)
            ot._enforce_tail_order(o)
            if o.name in last:
                ot._BEVEL_TURN[o.session_uid] = last[o.name]   # (Object Mode Q > Bevel opens on it next)
            nt.edge_marks(o)
        ot._autoshade_settle(targets)
        ot._push_object_step(self.bl_label)
        edit = [o for o in (bpy.data.objects.get(n) for n in self._edit) if o is not None and o.name in vl.objects]
        if edit:
            for o in vl.objects:
                if o.select_get() != (o in edit):
                    o.select_set(o in edit)
            a = bpy.data.objects.get(self._active)
            vl.objects.active = a if a in edit else edit[0]
            try:
                bpy.ops.object.mode_set(mode='EDIT')
            except Exception as e:
                print(F'MeshWorks: Smart Bevel: back into Edit Mode failed: {e}')
            for n in self._selected:
                o = vl.objects.get(n)
                if o is not None and not o.select_get():
                    o.select_set(True)
        context.tool_settings.mesh_select_mode = self._select_mode
        return {'FINISHED'}

    def _cancel(self, context):
        '''As if it never ran: the modifiers it added taken off, the marks it made taken out of the edit meshes (and off
           the twins), an adjusted bevel's width, segments and profile put back, the select mode as it was.'''
        ot, nt = _ot(), _nt()
        ot._remove_hud_handler(self, context)
        for on, mn in getattr(self, '_new', ()):
            o = bpy.data.objects.get(on)
            m = o.modifiers.get(mn) if o is not None else None
            if m is not None:
                o.modifiers.remove(m)
        for (on, mn), (w, s, p) in getattr(self, '_was', {}).items():
            o = bpy.data.objects.get(on)
            m = o.modifiers.get(mn) if o is not None else None
            if m is not None:
                m.width, m.segments, m.profile = w, s, p
        for me, mark in getattr(self, '_layers', ()):
            try:
                if not me.is_editmode:
                    continue
            except ReferenceError:
                continue
            bm = bmesh.from_edit_mesh(me)
            layer = bm.edges.layers.float.get(mark)
            if layer is not None:
                bm.edges.layers.float.remove(layer)
                bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
            for o in context.objects_in_mode:
                if o.data == me:
                    nt.edge_marks(o, bm)
        self._new, self._layers, self._was, self._bevels = [], [], {}, []
        if getattr(self, '_select_mode', None):
            context.tool_settings.mesh_select_mode = self._select_mode

    # ── run ────────────────────────────────────────────────────────────────────

    def execute(self, context):
        '''The click with no drag (a script's): the bevel at the width, segments and profile given.'''
        opts = getattr(self, 'options', None)
        if opts is not None and opts.is_repeat:
            return {'CANCELLED'}   # (a redo would rewind it: the step stays)
        r = self._start(context)
        if r is not None:
            return r
        for b in self._bevels:
            b.width, b.segments, b.profile = self.width, self.segments, self.profile
        return self._finish(context)

    def invoke(self, context, event):
        r = self._start(context)
        if r is not None:
            return r
        first = self._bevels[0]
        self._w0, self._acc_w = first.width, 0.0
        self._p0, self._acc_p = first.profile, 0.0
        self._p_orig = [b.profile for b in self._bevels]   # (as they started: Ctrl+P puts them back)
        self._last_x = event.mouse_x
        self._mode = 'WIDTH'
        self._show_shortcuts = _qui.key_panels_shown()
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw_hud, (context,), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        ot = _ot()
        try:
            if ot._is_view_nav_event(event):
                return {'PASS_THROUGH'}
            if event.type == 'MOUSEMOVE':
                dx = event.mouse_x - self._last_x
                self._last_x = event.mouse_x
                if self._mode == 'PROFILE':
                    # (as Q > Bevel's: left squarer, right rounder, held at 0 and 1)
                    rate = (1.0 / 3000.0) if event.shift else (1.0 / 300.0)
                    p = min(1.0, max(0.0, self._p0 + self._acc_p - dx * rate))
                    self._acc_p = p - self._p0
                    for b in self._bevels:
                        b.profile = p
                else:
                    # mouse left bigger, right smaller, as Q > Bevel's (Ryuu, 2026-11-08: "if you move to the left, it
                    # makes bigger, to the right smaller")
                    self._acc_w -= dx * (0.0005 if event.shift else 0.005)
                    w = max(0.0, self._w0 + self._acc_w)
                    for b in self._bevels:
                        b.width = w
            elif event.value != 'PRESS':
                return {'RUNNING_MODAL'}
            elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
                up = event.type == 'WHEELUPMOUSE'
                for b in self._bevels:
                    b.segments = min(100, b.segments + 1) if up else max(1, b.segments - 1)
            elif event.type == 'P' and event.ctrl:
                # Ctrl+P: each bevel's profile back as it started, the mouse on the width again — as if P had never
                # been pressed (Ryuu, 2026-11-30: "When you press P and adjust the profile and press Control P, it just snaps back to what it was originally and locks it there, like as if you never pressed P")
                for b, p in zip(self._bevels, self._p_orig):
                    b.profile = p
                self._p0, self._acc_p = (self._p_orig[0] if self._p_orig else self._p0), 0.0
                self._mode = 'WIDTH'
                self._last_x = event.mouse_x   # (no jump: the drag goes on from here)
            elif event.type in {'P', 'A'}:
                self._mode = 'PROFILE' if event.type == 'P' else 'WIDTH'
                self._last_x = event.mouse_x   # (no jump: the drag goes on from here)
            elif event.type == 'R' or (event.type == 'ONE' and self._mode == 'PROFILE' and not (event.ctrl or event.alt)
                                       and not getattr(event, 'is_repeat', False)):
                # R, and 1 while P is on (as every bevel's: Ryuu, 2026-12-03, "if you press P and 1, it's going to
                # reset it to the original profile"): the profile back to a new one's round, and with P on the mouse
                # back on the width (12-04: "reset that to our default value and stop adjusting profile"). Outside P,
                # 1 does nothing here
                for b in self._bevels:
                    b.profile = _START_PROFILE
                self._p0, self._acc_p = _START_PROFILE, 0.0
                if self._mode == 'PROFILE':
                    self._mode = 'WIDTH'
                    self._last_x = event.mouse_x   # (no jump: the drag goes on from here)
            elif event.type == 'H':
                self._show_shortcuts = _qui.flip_key_panels(self._show_shortcuts)
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                ot._remove_hud_handler(self, context)
                if not self._was and all(b.width <= 1e-6 for b in self._bevels):
                    self._cancel(context)   # (a new bevel at no width: nothing left, as Right-click)
                    return {'CANCELLED'}
                return self._finish(context)
            elif event.type in {'RIGHTMOUSE', 'ESC'}:
                self._cancel(context)
                return {'CANCELLED'}
        except Exception:
            self._cancel(context)
            raise
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self._cancel(context)

    def _draw_hud(self, context):
        ot = _ot()
        try:
            b = self._bevels[0]
            width, profile, segments = b.width, b.profile, b.segments
        except (IndexError, ReferenceError):
            return
        prof = self._mode == 'PROFILE'
        n = len(self._targets())
        ot._draw_hud_box(context, [
            [('title', 'Smart Bevel'), ('Width', ot._length_str(context, width)), ('Profile', F'{profile:.2f}'),
             ('Segments', str(segments)), ('Edges', str(self._edges))] + ([('Objects', str(n))] if n > 1 else []),
            [('Move mouse', 'profile' if prof else 'width'), ('Scroll', 'segments')]
            + ([('A', 'width'), ('Ctrl+P', 'profile as it was'), ('R / 1', 'reset the profile')] if prof
               else [('P', 'profile')])
            + [('Click', 'approve')]])
        ot._draw_shortcuts_box(context, 'SMART BEVEL', self._SHORTCUTS, self._show_shortcuts)


_CLASSES = (MESHWORKS_OT_edge_bevel,)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
