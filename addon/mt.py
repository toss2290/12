from operator import attrgetter
import time

import bpy
import numpy as np
from bpy import types

from . ot import (_rebool_ready, _bool_scroll_route,
                  _booldepth_wheel_region, _booldepth_wheel_start, _booldepth_wheel_stop,
                  MESHWORKS_OT_reprimitive, _curve_pick)


def _current_select_type(context):
    if context.mode != 'EDIT_MESH':
        return ''
    ms = context.tool_settings.mesh_select_mode
    if ms[0]: return 'VERT'
    if ms[1]: return 'EDGE'
    if ms[2]: return 'FACE'
    return ''


def _any_smooth(me):
    '''Any face of the mesh shaded smooth, as its faces' use_smooth says (smooth unless the face's sharp_face is on; no
       sharp_face, every face smooth): the attribute read in one go — face by face it took 72 ms on a flat 200k part,
       on every Tab pie draw (fuzz, 2026-12-05).'''
    n = len(me.polygons)
    if not n:
        return False
    a = None if me.is_editmode else me.attributes.get('sharp_face')
    if a is not None and a.domain == 'FACE' and a.data_type == 'BOOLEAN':
        flat = np.empty(n, dtype=bool)
        a.data.foreach_get('value', flat)
        return not flat.all()
    if a is None and not me.is_editmode:
        return True
    # (rare: a mesh another object edits, or a sharp_face of another kind) Blender's own read, face by face
    return any(p.use_smooth for p in me.polygons)


class MESHWORKS_MT_mode_pie(types.Menu):
    bl_label = 'MeshWorks Mode'
    bl_idname = 'MESHWORKS_MT_mode_pie'


    def draw(self, context):
        in_object = context.mode == 'OBJECT'
        sel = _current_select_type(context)

        pie = self.layout.menu_pie()

        # Order: W, E, S, N, NW, NE, SW, SE
        # Cardinals: direct pie.operator() — gesture-friendly, depress=orange highlight
        # Diagonals: pie.split() for compound slots (checkbox + op)

        # W — Vert
        op = pie.operator('meshworks.set_mesh_mode', text='Vert', depress=sel == 'VERT')
        op.select_type = 'VERT'

        # E — Face
        op = pie.operator('meshworks.set_mesh_mode', text='Face', depress=sel == 'FACE')
        op.select_type = 'FACE'

        # S — Edge
        op = pie.operator('meshworks.set_mesh_mode', text='Edge', depress=sel == 'EDGE')
        op.select_type = 'EDGE'

        # N — Solid / Edit toggle (depress stays off; it's a toggle, not a state)
        if in_object:
            pie.operator('object.editmode_toggle', text='Edit')
        else:
            pie.operator('object.editmode_toggle', text='Solid')

        # NW — Apply Scale (grey when scale is already identity)
        box = pie.split()
        column = box.column(align=True)
        row = column.row(align=True)
        obj = context.active_object
        row.enabled = bool(obj) and any(abs(s - 1.0) > 1e-6 for s in obj.scale)
        op = row.operator('object.transform_apply', text='Apply Scale')
        op.location = False
        op.rotation = False
        op.scale = True
        op.properties = True
        # Origin Gizmo — toggle the origin/axes display on every selected object
        # so you can read each origin's ORIENTATION (a bare dot hides its
        # rotation). The active object's state shows as the button's state.
        if obj is not None:
            row_giz = column.row(align=True)
            row_giz.operator('meshworks.toggle_origin_gizmo', text='Origin Gizmo',
                             depress=obj.mw_origin_gizmo)

        # NE — Recalc Outside + Face Orientation checkbox, Copy Modifiers under
        box = pie.split()
        column = box.column(align=True)
        row = column.row(align=True)
        if context.space_data and hasattr(context.space_data, 'overlay'):
            row.prop(context.space_data.overlay, 'show_face_orientation', text='')
        row.operator('meshworks.recalc_outside', text='Recalc Outside')
        row_copy = column.row(align=True)
        row_copy.operator('meshworks.copy_modifiers', text='Copy Modifiers')

        # SW — the Shade toggle (Flatten + Preserve Walls moved to the Edit Mode Align pie, Alt + A; Ryuu, 2026-11-03:
        # "we're going to remove flatten from there, and we're going to move it to Alt-A menu", then "you can move
        # shade smooth to the left on the tab menu, so you're gonna have more space over there")
        box = pie.split()
        column = box.column(align=True)
        row3 = column.row(align=True)
        obj = context.active_object
        is_smooth = False
        if obj is not None and obj.type == 'MESH' and obj.mode == 'EDIT':
            # Edit Mode: obj.data is the copy saved on entering — the live edit
            # mesh is what Toggle Shade will shade (no read in one go there: one
            # walk, to the first smooth face)
            try:
                import bmesh
                is_smooth = any(map(attrgetter('smooth'), bmesh.from_edit_mesh(obj.data).faces))
            except Exception:
                is_smooth = _any_smooth(obj.data)
        elif obj is not None and obj.type == 'MESH':
            is_smooth = _any_smooth(obj.data)
        shade_label = 'Shade Flat' if is_smooth else 'Shade Smooth'
        row3.operator('meshworks.toggle_shade', text=shade_label)

        # SE — Auto-Merge + Show Wireframe stacked
        box = pie.split()
        column = box.column(align=True)
        row = column.row(align=True)
        row.operator('meshworks.toggle_automerge', text='Auto-Merge',
                     depress=context.tool_settings.use_mesh_automerge)
        row2 = column.row(align=True)
        wire_on = bool(obj and obj.show_wire)
        row2.operator('meshworks.toggle_shade_wire', text='Show Wireframe', depress=wire_on)


class MESHWORKS_MT_settings_menu(types.Menu):
    bl_label = 'Settings'
    bl_idname = 'MESHWORKS_MT_settings_menu'


    def draw(self, context):
        layout = self.layout
        # (the scene's setting through its WindowManager twin: 2026-11-22, a click was an undo step and Ctrl+Z took it
        # back — __init__._menu_twin)
        layout.prop(context.window_manager, 'meshworks_auto_sort')
        layout.separator()
        layout.operator('meshworks.tool_settings', text='Tool Settings', icon='TOOL_SETTINGS')
        layout.operator('meshworks.quick_ui', text='UI Works', icon='PREFERENCES')


class MESHWORKS_MT_modifiers_menu(types.Menu):
    bl_label = 'Modifiers'
    bl_idname = 'MESHWORKS_MT_modifiers_menu'


    def draw(self, context):
        layout = self.layout
        items = [
            ('BOOLEAN', 'Boolean'),
            ('MIRROR', 'Mirror'),
            ('SOLIDIFY', 'Solidify'),
            ('ARRAY', 'Array'),
            ('SUBSURF', 'Subdivision Surface'),
            ('SHRINKWRAP', 'Shrinkwrap'),
        ]
        for mod_type, label in items:
            op = layout.operator('meshworks.add_modifier', text=label)
            op.modifier_type = mod_type
            op.display_name = label


class MESHWORKS_MT_favorites(types.Menu):
    bl_label = 'Favorites'
    bl_idname = 'MESHWORKS_MT_favorites'


    def draw(self, context):
        # Blender's Quick Favorites, as its own Q shows them: this mode's list (Object Mode, Edit Mode ...); with none,
        # Blender's own line on how to add them
        self.layout.menu_contents('SCREEN_MT_user_menu')


# Favorites stay without Save Preferences (Ryuu, 2026-12-07: "if someone adds a favorite to this menu, it needs to stay
# persistent even though they're not gonna save preferences"). Blender keeps Quick Favorites in its preferences, written
# only by Save Preferences or, with Auto-Save Preferences on, at quit (BB UI turns that off; a crash loses them either
# way). Python can't see the favorites themselves, so the right-click menu that adds and removes them is watched: a
# change to the preferences while it's open (a favorite added or removed) saves them at once. Blender saves its
# preferences as a whole, so a change still waiting (a MeshWorks toggle: AutoShade, Knife Lock ...) is kept with it.
_FAV_WATCH = 20.0   # seconds a right-click menu is watched (nothing says when it closes)
_fav = {'until': 0.0, 'first': False, 'put_back': False}


def _fav_save_on():
    '''Never in the background or with factory settings loaded: Blender itself doesn't save those.'''
    return not (bpy.app.background or bpy.app.factory_startup
                or getattr(bpy.app, 'use_userpref_skip_save_on_exit', False))


def _fav_auto_save(prefs):
    return any(getattr(prefs, p, False) for p in ('use_preferences_save', 'use_preferences_auto_save'))


def _fav_save():
    from .qui import _save_prefs
    _save_prefs()   # (as MeshWorks' Save Preferences buttons do: the view-nav heal first)


def _fav_put_back(prefs):
    '''A change mark hidden while the menu was open (Auto-Save Preferences off) back on.'''
    if _fav['put_back']:
        _fav['put_back'] = False
        if not prefs.is_dirty:
            prefs.is_dirty = True


def _fav_tick():
    '''A right-click menu is open: the preferences saved the moment it changes them.'''
    try:
        prefs = bpy.context.preferences
        if not _fav_save_on():
            _fav_put_back(prefs)
            return None
        if _fav['first']:
            # the first look, before any click in the menu: a change already waiting isn't the menu's
            _fav['first'] = False
            if prefs.is_dirty:
                if _fav_auto_save(prefs):
                    _fav_save()   # (Blender saves it at quit anyway)
                else:
                    # Auto-Save Preferences off: that one is the user's to save, so it's only hidden while the menu is
                    # open (a favorite added sets the mark again), then put back
                    _fav['put_back'] = True
                    prefs.is_dirty = False
            return 0.2
        if prefs.is_dirty:
            _fav['put_back'] = False   # (saved with it)
            _fav_save()
            return None
        if time.monotonic() < _fav['until']:
            return 0.2
        _fav_put_back(prefs)
    except Exception as e:
        print(F'MeshWorks: Favorites save skipped: {e}')
    return None


def _fav_menu_opened(self, context):
    '''Draws nothing: a right-click menu just opened (Add to / Remove from Quick Favorites is in it), so _fav_tick
       watches it. Not in Blender's own Preferences: a change there is the user's to save.'''
    try:
        area = context.area
        if (area is not None and area.type == 'PREFERENCES') or not _fav_save_on():
            return
        _fav['until'] = time.monotonic() + _FAV_WATCH
        if not bpy.app.timers.is_registered(_fav_tick):
            _fav['first'] = True
            bpy.app.timers.register(_fav_tick, first_interval=0.0, persistent=True)
    except Exception as e:
        print(F'MeshWorks: Favorites save skipped: {e}')


def _fav_stop():
    '''MeshWorks turned off: the watch ends, a hidden change mark back on.'''
    try:
        if bpy.app.timers.is_registered(_fav_tick):
            bpy.app.timers.unregister(_fav_tick)
        _fav['first'] = False
        _fav_put_back(bpy.context.preferences)
    except Exception as e:
        print(F'MeshWorks: Favorites save stop: {e}')


class MESHWORKS_MT_q_menu(types.Menu):
    bl_label = 'MeshWorks'
    bl_idname = 'MESHWORKS_MT_q_menu'


    def draw(self, context):
        layout = self.layout
        # Force INVOKE context so Alt/Ctrl/Shift state reaches operator invoke
        layout.operator_context = 'INVOKE_DEFAULT'

        active = context.active_object
        from .to_shape import is_shape as _is_shape
        is_wire = bool(active and active.type == 'MESH' and active.display_type == 'WIRE')
        bool_ready = _bool_poll(context)
        # Bool Scroll: a click scrolls the cutters on this mesh, Ctrl + click
        # changes a cutter's boolean (ReBool's old item)
        bool_scroll_shows = _bool_scroll_poll(context)
        # ReVert (a primitive with a vert count; a cube has none) is asked only
        # where it can show, through its own poll: the test reads the whole mesh.

        # Edit-mode selection flags for Panel / Pipe
        in_edit = context.mode == 'EDIT_MESH' and active is not None and active.type == 'MESH'
        has_face_sel = False
        has_edge_sel = False
        if in_edit:
            # The edit mesh's own selection counts: no walk over every face / edge
            ms = context.tool_settings.mesh_select_mode
            if ms[2]:  # face mode
                has_face_sel = active.data.total_face_sel > 0
            if ms[1]:  # edge mode
                has_edge_sel = active.data.total_edge_sel > 0

        if in_edit:
            # Face to Bool (Ryuu, 2026-11-08: "don't call it selection to boolean, call it face to bool"): the picked
            # faces' outline, inset by the mouse, then cut as the cut tool cuts; any select mode
            if active.data.total_face_sel > 0:
                layout.operator('meshworks.face_to_bool', text='Face to Bool')
            # Smart Bevel on top (Ryuu, 2026-11-14: "Smart Bevel should be on the top, mate. Top feature... this is what
            # they're going to be using mostly in edit mode"). Split in two, 2026-11-26 (his 11-25 note): a click is the
            # live bevel of the picked edges (edge_bevel.py: "procedural ... like a live bevel, but just on one or two
            # edges"); Ctrl+W stays the bevel through the topology (topo_pacman.py, the pref binds Ctrl+B too), told in
            # the row's tooltip ("when you hover over, it's going to show it"). No key in the text: with the Ctrl+W
            # operator here Blender added its own hint after ours ("Smart Bevel  Ctrl+W  Ctrl W").
            if has_edge_sel:
                layout.operator('meshworks.edge_bevel', text='Smart Bevel')
            # Edit-mode menu — Panel (faces) or Pipe (edges)
            if has_face_sel:
                layout.operator('meshworks.panel', text='Panel')
            # Smart Inset, as I (Ryuu, 2026-11-08: "call it Smart Inset. In the Q menu, it needs to be under edit");
            # Ctrl + click on picked straight edges: their corners laid round at one width, Scroll to set it ("if you go
            # into click on these two edges, and Control click, you can scroll your mouse up and down to adjust them")
            if active.data.total_face_sel > 0 or active.data.total_edge_sel > 0:
                layout.operator('meshworks.smart_inset', text='Smart Inset')
            # ReBevel on any selected face; Ctrl + click: Unbevel (Ryuu, 2026-11-07: "click on rebevel, and that would
            # rebevel the bevel. Control clicking on it would just remove it completely, would just nuke it"); Alt +
            # click: Spread, on picked edges too ("alt-click would be to unfuck ... spread them and fix them")
            if active.data.total_face_sel > 0 or active.data.total_edge_sel > 0:
                layout.operator('meshworks.rebevel', text='ReBevel')
            # Modifiers here, Thread under it, TopoFix after (Ryuu, 2026-11-10: "Thread should be under modifiers here.
            # And modifiers should be above the topofix")
            layout.menu('MESHWORKS_MT_modifiers_menu', text='Modifiers')
            # Thread (Ryuu, 2026-11-09: "loop of faces, select them, and run a thread"): a closed band of faces round a
            # round part made a screw thread, live — mouse depth, Scroll turns, Ctrl+Scroll spacing
            if active.data.total_face_sel > 0:
                layout.operator('meshworks.thread', text='Thread')
            if has_edge_sel:
                layout.operator('meshworks.pipe', text='Pipe')
            # Smart Rim (2026-11-13) and Smart Offset (pulled 2026-11-14) stay out of the menu till after the launch
            # (Ryuu, 2026-11-24: "Boolean cleanup, smart rim, and all this nonsense should be removed at the moment ...
            # Shouldn't be even visible ... We're gonna do it separately after we're gonna launch this"); their
            # operators stay registered.
            # TopoFix: the tool on / off (Ryuu, 2026-11-03: "a toggle when you toggle it on ... Topofix") — and with it
            # everything, TopoGlide and VertMerge too ("Topofix on, done. And it turns the lot"). Drawn as Shift+Q's
            # toggles are, a grey button that goes blue while on ("It needs to have like blue highlight that it's
            # on"): a menu's own toggles are plain items with a checkbox, so it sits in an embossed layout, as an
            # operator (a property there still gets the checkbox)
            from .topofix import topofix_on, topoglide_on
            tf = layout.column(align=True)
            tf.emboss = 'NORMAL'
            tf.operator('meshworks.topofix_toggle', text='TopoFix', depress=topofix_on(context))
            if topofix_on(context):
                # TopoGlide, its own toggle under it while TopoFix is on (Ryuu, 2026-11-03: "when you enable TopoFix,
                # a menu should pop underneath, and call it topoglide ... toggleable ... because I want it separate")
                tf.operator('meshworks.topoglide_toggle', text='TopoGlide', depress=topoglide_on(context))
        elif active is not None and active.type == 'CURVE':
            # Object mode on a curve — Ctrl+click converts pipe to mesh. A CableWorks cable gets Cable instead (below:
            # it adjusts it; its thickness is its geometry nodes', not a bevel's)
            from .cable import is_cable
            if not is_cable(active):
                layout.operator('meshworks.pipe', text='Pipe')
                # a mesh picked with the curve: Array lays it along the curve (Ryuu, 2026-12-02: "click on a mesh, shift
                # click on a curve, and then click on the array")
                if _curve_pick(context)[0] is not None:
                    layout.operator('meshworks.array', text='Array')
                # Duplicate: the curve with its arrays along it, then move (Ryuu, 2026-12-02: "the duplication would be
                # duplicating the curve with the arrays parented to it"); the copy and its move one step
                layout.operator('meshworks.duplicate', text='Duplicate').move = True
        elif context.mode == 'OBJECT' and _is_shape(active):
            pass   # a To Shape box (12 edges, no faces): To Shape below sizes it again; no Pipe / Bevel on it
        elif (active is not None and active.type == 'MESH'
              and context.mode == 'OBJECT'
              and len(active.data.edges) > 0
              and len(active.data.polygons) == 0):
            # Object mode on a WIRE-only mesh (no faces — a pipe that was
            # reverted back from curve with the bevel stripped, OR a flat circle
            # with NOTHING fill). Normal meshes with faces skip this.
            layout.operator('meshworks.pipe', text='Pipe')
            # A faceless circle is still a re-vertable primitive — offer ReVert
            # too (it was being hidden because this branch ran before the check).
            if MESHWORKS_OT_reprimitive.poll(context):
                layout.operator('meshworks.reprimitive', text='ReVert')
        elif bool_ready:
            # 2+ meshes selected → bool workflow is primary
            layout.operator('meshworks.bool', text='Bool')
            layout.operator('meshworks.array', text='Array')
            layout.operator('meshworks.mirror_pick', text='Mirror')
            layout.operator('meshworks.bevel', text='Bevel')
        else:
            # Single-mesh menu
            layout.operator('meshworks.bevel', text='Bevel')
            layout.operator('meshworks.array', text='Array')
            # Solidify: any mesh — an open one gets its shell, a closed one an
            # inner (or outer) wall
            layout.operator('meshworks.solidify', text='Solidify')
            if bool_scroll_shows:
                layout.operator('meshworks.bool_scroll', text='Bool Scroll')
            if is_wire:
                layout.operator('meshworks.bool2solid', text='ReSolid')
            if MESHWORKS_OT_reprimitive.poll(context):
                layout.operator('meshworks.reprimitive', text='ReVert')
            # Duplicate: full mesh + all parented cutters, re-wired, then move (the copy and its move one step)
            layout.operator('meshworks.duplicate', text='Duplicate').move = True

        if not in_edit:
            # Modifiers closes the first block, above Cable's (Ryuu, 2026-11-10: "Modifiers should be above the cable");
            # in Edit Mode it sits above Thread (above)
            layout.menu('MESHWORKS_MT_modifiers_menu', text='Modifiers')
        if not in_edit and context.mode == 'OBJECT':
            # Cable and To Shape, a section of their own (Ryuu, 2026-11-10: "Cable to shape smartcam should be actually
            # in a different section"; Smart Cam went down to Smart Save's)
            layout.separator()
            # CableWorks: click a face, then another (Ryuu, 2026-11-04: "the cable will be activated through the queue
            # menu ... Just cable"; Alt + C too). On a selected cable it adjusts that one
            layout.operator('meshworks.cable', text='Cable')
            # To Shape (Ryuu, 2026-11-02 / 11-04 / 11-08: "a ToShape kind of a box and you can scale it ... which will
            # show you dimensions"; "Yes, build it"): a box round the picked objects, the mouse sizes them, a number
            # typed is the longest side exactly; with the box active it sizes it again
            if context.selected_objects:
                layout.operator('meshworks.to_shape', text='Smart Scale')
        layout.separator()
        layout.operator('meshworks.apply', text='Apply Bools')
        # AutoShade (his name for it, 2026-11-05: "Autoshade is nice"): Bool AutoShade's shading back, from the surface kept when the cuts were applied (Ryuu,
        # 2026-11-05: "we apply the Boolean, we go in and fix topology, we run a feature through Q menu, and it fixes
        # the shading"). On every mesh: where it can't run it says why in a line — hidden on one applied with Bool
        # AutoShade off, it looked removed (Ryuu, 2026-11-06: "I don't see that. Am I blind?")
        if active is not None and active.type == 'MESH':
            from . import nt as _nt
            if not _nt.is_twin(active):
                layout.operator('meshworks.bool_reshade', text='AutoShade')
        layout.operator('meshworks.unmark_edges', text='Unmark Edges')
        # Align shows alongside Apply Bools when 2+ meshes are selected
        if bool_ready:
            layout.operator('meshworks.align', text='Align')
        layout.separator()
        # Clean Mesh in a section of its own, its two options right under it as one block, grey off / blue on as
        # TopoFix (a menu's own toggle is a checkbox item) — Ryuu, 2026-11-04: "Could we have a clean mesh option here
        # on the menu? And have a sort of like a section for it? Because we would need knife lock for clean mesh. And
        # also clean normals"; of the layouts drawn, "B is the best". Knife Lock is the one preference still, so it
        # keeps the knife lines live and on Apply too
        layout.operator('meshworks.clean_mesh', text='Clean Mesh')
        from .qui import _prefs
        prefs = _prefs()
        if prefs is not None:
            co = layout.column(align=True)
            co.emboss = 'NORMAL'
            co.operator('meshworks.knife_lock_toggle', text='Knife Lock', depress=prefs.knife_lock)
            co.operator('meshworks.fix_normals_toggle', text='Fix Normals', depress=prefs.clean_normals)
        # Bool Doctor (Bool Cleanup, 2026-11-05: a cut's rim evened out; Ctrl + click and a loop of clean quads) stays
        # out of the menu till after the launch (Ryuu, 2026-11-24: "Forget the fucking Boolean cleanup ... We're gonna
        # do it separately after we're gonna launch this"); the operator stays registered.
        layout.separator()
        if not in_edit and context.mode == 'OBJECT':
            # Smart Cam (Ryuu, 2026-11-09: "if the camera is in a scene ... you're just gonna see a menu. But if the
            # camera isn't in a scene, it's going to add one ... alt click on it, then you're gonna get a second"): the
            # view through the scene's camera (a new one if none, a picked camera instead) and its menu; Alt + click a
            # new camera from the view; Page Down the same. Above Smart Save (Ryuu, 2026-11-10: "Smartcam should be
            # where the smart save is at the bottom. Above smart save")
            layout.operator('meshworks.smartcam', text='Smart Cam')
        # Smart Save: one more copy of the file, <name>_1, _2 ... (Ryuu, 2026-11-10: "on the Q menu, just only keep smart
        # save"); Keep Saving, how often and Open Last File are in the Ctrl+S Save pie (smart_save.py).
        # The row shows Ctrl S (Ryuu, 2026-11-14: "add a shortcut here as well in the Q menu, so they can actually see
        # that") as Blender shows its own keys (Alt C, Ctrl Q, I): dimmed, in their column (Ryuu, 2026-12-08: "I want
        # the opacity drop ... unified ... align properly"). Blender draws that only for a key it finds in the keymap,
        # so the row runs the Save pie's operator, the one on Ctrl + S, as EXEC: the key always invokes it (the pie),
        # its execute is Smart Save (smart_save.py). Text after a '|' is drawn as it is, not as a key.
        prev = layout.operator_context
        layout.operator_context = 'EXEC_DEFAULT'
        layout.operator('meshworks.save_pie', text='Smart Save')
        layout.operator_context = prev
        layout.separator()
        layout.menu('MESHWORKS_MT_settings_menu', text='Settings')
        # Favorites: Blender's own Quick Favorites (Q opens them in Blender; this menu took Q), the last row in every mode
        # (a tester, 2026-12-07: "i still need to access my fav short cuts"; Ryuu: "so at the bottom", then "Just call
        # it favorites"). Q twice opens it: Blender gives each row the first free first letter of its words, and "Quick"
        # is the only word starting with Q. The "Q Q" dimmed in the keys' column (Ryuu, 2026-12-08: "this QQ needs to be
        # dimmed the same way as the other ones") comes from a look-only keymap item (km.py). The name has to hold the Q:
        # Blender takes each row's letter from its name before it adds the key, so a Q only in the key opens nothing
        # ("Favorites        QQ" had it as a word of the name, bright and out of the column).
        layout.menu('MESHWORKS_MT_favorites', text='Quick Favorites')


def _bool_poll(context):
    '''Q menu context test: are at least 2 meshes selected with one active?'''
    if context.mode != 'OBJECT':
        return False
    sel = [o for o in context.selected_objects if o.type == 'MESH']
    return len(sel) >= 2 and context.active_object in sel


def _rebool_poll(context):
    '''Q menu context test: active is a cutter actually used by some Boolean
       — its own, or the Inset it makes (an Inset helper stands for its cutter)?'''
    return context.mode == 'OBJECT' and _rebool_ready(context.active_object)


def _bool_scroll_poll(context):
    '''Q menu context test: Bool Scroll has a job here — cutters on the active
       mesh to scroll, or (Ctrl + click, or a plain one on a cutter with none of
       its own) a cutter's boolean to change?'''
    if context.mode != 'OBJECT':
        return False
    obj = context.active_object
    return _bool_scroll_route(obj, False) is not None or _bool_scroll_route(obj, True) is not None


class MESHWORKS_MT_cursor_pie(types.Menu):
    bl_label = 'MeshWorks Cursor'
    bl_idname = 'MESHWORKS_MT_cursor_pie'


    def draw(self, context):
        pie = self.layout.menu_pie()
        # Grouped layout:
        #   W slot  = stacked Cursor column    (right-aligned)
        #   E slot  = stacked Selection column (left-aligned)
        #   S slot  = Origin pair side-by-side
        # Slot order Blender assigns: W, E, S, N, NW, NE, SW, SE

        in_edit = context.mode == 'EDIT_MESH'
        cursor_sel_label = 'Cursor to Selected'
        origin_sel_label = 'Origin to Geometry'
        if in_edit:
            ms = context.tool_settings.mesh_select_mode
            if ms[2]:
                cursor_sel_label = 'Cursor to Face'
                origin_sel_label = 'Origin to Face'
            elif ms[1]:
                cursor_sel_label = 'Cursor to Edge'
                origin_sel_label = 'Origin to Edge'
            else:
                cursor_sel_label = 'Cursor to Vert'
                origin_sel_label = 'Origin to Vert'

        # W — Cursor stack (right edges line up: items are the right-flush
        # labels appearing at the pie's left wing)
        col = pie.column(align=True)
        col.alignment = 'RIGHT'
        col.scale_y = 1.5
        col.operator('view3d.snap_cursor_to_center', text='Cursor to Origin')
        col.operator('meshworks.cursor_to_selected', text=cursor_sel_label)

        # E — Selection stack (left-aligned on the right wing)
        col = pie.column(align=True)
        col.alignment = 'LEFT'
        col.scale_y = 1.5
        op = col.operator('view3d.snap_selected_to_cursor', text='Selection → Cursor (Offset)')
        op.use_offset = True
        op = col.operator('view3d.snap_selected_to_cursor', text='Selection to Cursor')
        op.use_offset = False

        # S — Origin pair, side by side on the bottom
        row = pie.row(align=True)
        row.scale_y = 1.5
        row.operator('meshworks.origin_to_selection', text=origin_sel_label)
        row.operator('meshworks.origin_to_cursor', text='Origin to Cursor')

        # Remaining slots empty
        pie.separator()  # N
        pie.separator()  # NW
        pie.separator()  # NE
        pie.separator()  # SW
        pie.separator()  # SE


_BOOLWORKS_MODE_ROWS = [
    # (mode_id, label, builtin_icon, custom_icon_key) — custom icons come
    # from icons.py; the built-in name is the fallback if one fails to load.
    ('DIFFERENCE', 'Difference', 'SELECT_SUBTRACT',  None),
    ('SLICE',      'Slice',      None,               'slice'),
    ('UNION',      'Union',      'SELECT_EXTEND',    None),
    ('INSET',      'Inset',      'MOD_SOLIDIFY',     None),
    ('INTERSECT',  'Intersect',  'SELECT_INTERSECT', None),
    ('KNIFE',      'Knife',      None,               'knife'),
]

_BOOLWORKS_SHAPE_ROWS = [
    # (shape_id, label, builtin_icon)
    ('BOX',    'Box',    'MESH_PLANE'),
    ('CIRCLE', 'Circle', 'MESH_CIRCLE'),
    ('NGON',   'N-gon',  'MOD_SIMPLIFY'),
]


def _draw_boolworks_body(layout, context):
    '''Icons on the LEFT (cursor lands near them when the popup opens),
       a compact label on the RIGHT showing the current selection. Text size
       is theme-fixed in Blender, so labels under tiny icon cells don't fit —
       the label gets its own narrow cell at the end of each row instead.'''
    from . import icons as _mw_icons
    scene = context.scene
    # The settings' rows through their WindowManager twins (__init__._menu_twin; 2026-11-22: the scene's own made every
    # click an undo step, and Ctrl+Z took it back): what they show and set is still the scene's
    wm = context.window_manager
    current_mode = getattr(scene, 'meshworks_boolworks_mode', 'DIFFERENCE')
    current_shape = getattr(scene, 'meshworks_boolworks_shape', 'BOX')

    # Header — BoolWorks is a named sub-tool of MeshWorks (the Q menu). The
    # version string will sit beside it later.
    header = layout.row()
    header.label(text='BoolWorks', icon='MOD_BOOLEAN')
    # (No Edit Mode switch on top since 2026-11-12 — Ryuu: "there's too many toggles. It's just confusing even for me
    # ... remove this edit mode feature from the top of the menu, because this is not needed": BoolWorks: ON at the
    # bottom does it, per mode)
    layout.separator(factor=0.25)

    # --- Mode row: [ icons tight | spacer | current-mode name ] ---
    # No grid_flow / split with even_columns — those stretched each icon
    # cell wide so the icons were marooned with big gaps between them. Plain
    # row.row(align=True) with each icon wrapped in its own narrow cell keeps
    # them bunched up, then separator_spacer() pushes the label to the right.
    mode_row = layout.row(align=True)
    mode_row.scale_y = 1.4
    for mode_id, _, builtin, custom in _BOOLWORKS_MODE_ROWS:
        kwargs = {'text': '', 'depress': (mode_id == current_mode)}
        if custom:
            icon_id = _mw_icons.get(custom)
            if icon_id:
                kwargs['icon_value'] = icon_id
            elif builtin:
                kwargs['icon'] = builtin
        elif builtin:
            kwargs['icon'] = builtin
        op = mode_row.row(align=True).operator('meshworks.set_boolworks_mode', **kwargs)
        op.mode = mode_id
    if current_mode == 'KNIFE':
        # Knife: Cut Through sits by its name, as the shape row's own setting
        # does — every knife cut straight through the mesh, no Ctrl+Space
        # (Ryuu, 2026-10-31: "control-space is a really long span")
        krest = mode_row.split(factor=0.4, align=True)
        mright = krest.box()
        mright.scale_y = 0.55
        mright.alignment = 'CENTER'
        mright.label(text=_mode_label(current_mode))
        krest.prop(wm, 'meshworks_knife_through', text='Cut Through', toggle=True)
    else:
        mode_row.separator_spacer()
        mright = mode_row.box()
        mright.scale_y = 0.55
        mright.alignment = 'CENTER'
        mright.label(text=_mode_label(current_mode))

    # --- Shape row: [ icons tight | current-shape name | Circle Verts ] ---
    shape_row = layout.row(align=True)
    shape_row.scale_y = 1.4
    for shape_id, _, builtin in _BOOLWORKS_SHAPE_ROWS:
        cell = shape_row.row(align=True)   # each icon in its own cell keeps them bunched
        op = cell.operator('meshworks.set_boolworks_shape', text='',
                           icon=builtin, depress=(shape_id == current_shape))
        op.shape = shape_id
    # The space right of the icons, split in two: the shape name, and the
    # circle verts field (5 at least; greyed out for the other shapes). A
    # spacer + box here squeezed the field down to an empty sliver.
    rest = shape_row.split(factor=0.4, align=True)
    sright = rest.box()
    sright.scale_y = 0.55
    sright.alignment = 'CENTER'
    sright.label(text=_shape_label(current_shape))
    # Right slot adapts to the shape: circle verts, the N-gon's Ctrl angle-snap
    # increment, or the box's Wedge Cut (2026-11-04: every box cut a wedge).
    if current_shape == 'CIRCLE':
        rest.prop(wm, 'meshworks_boolworks_shape_verts', text='Circle Verts')
    elif current_shape == 'NGON':
        rest.prop(wm, 'meshworks_boolworks_angle_snap', text='Angle Snap')
    else:
        rest.prop(wm, 'meshworks_boolworks_wedge', text='Wedge Cut', toggle=True)

    layout.separator()

    # --- Bool Align: shown for every shape, sitting between the cutters and the
    # BoolWorks on/off (with room to grow as that menu expands). It drives the
    # BOX cut's alignment — a circle has no orientation, and the N-gon gets its
    # own live guidance. Off (default) = the object's local orientation, ignores
    # topology; On = snap the box cut to the nearest / longest edge of the face.
    ba = layout.column(align=True)
    ba.prop(wm, 'meshworks_bool_align', text='Bool Align', toggle=True)
    if getattr(scene, 'meshworks_bool_align', False):
        ba.row(align=True).prop(wm, 'meshworks_bool_align_mode', expand=True)
    # --- Auto Ortho Align, its own toggle under it (Ryuu, 2026-11-03: "you need to be able to turn it on even though
    # Bool Align is turned off"): in an orthographic view every cut faces the view, over any other alignment
    layout.column(align=True).prop(wm, 'meshworks_auto_ortho', text='Auto Ortho Align', toggle=True)

    # --- Bool Snap: snapping for every cutter. On = Ctrl shows the face's dots
    # (box / circle start, size and depth snap to them; N-gon points with
    # Ctrl+Shift); the N-gon arms on the opening drag so the first point can snap
    # too. Under it (Ryuu, 2026-11-02: "when you open bool snap, the three menus
    # gonna pop"): Topo Snap — the cut held on the corners / edges you can see,
    # a corner's marker picking the face —, Guide Snap — a Shift-tap over an edge
    # you can see lays a guide line the cut snaps to (box, circle, N-gon) —, and
    # Xray Snap — the same off the edges you can't see —, in one row ("Xray, just
    # one word"). Off = free drawing (the N-gon draws immediately, no sampling).
    # Separate from Bool Align — you may want both.
    bs = layout.column(align=True)
    bs.prop(wm, 'meshworks_boolsnap', text='Bool Snap', toggle=True)
    if getattr(scene, 'meshworks_boolsnap', False):
        sr = bs.row(align=True)
        sr.prop(wm, 'meshworks_toposnap', text='Topo Snap', toggle=True)
        sr.prop(wm, 'meshworks_edgesnap', text='Guide Snap', toggle=True)
        sr.prop(wm, 'meshworks_xraysnap', text='Xray Snap', toggle=True)

    # --- Bool Measure (Ryuu, 2026-11-02 / 11-09): the cutter's sizes on it as it's drawn; under it the scene's cm /
    # inch, Lock Increments (on as it comes: "if you turn it on, we'll be locking them in") and the increment
    if hasattr(scene, 'meshworks_boolmeasure'):
        bm = layout.column(align=True)
        bm.prop(wm, 'meshworks_boolmeasure', text='Bool Measure', toggle=True)
        if scene.meshworks_boolmeasure:
            us = scene.unit_settings
            r = bm.row(align=True)
            op = r.operator('meshworks.boolmeasure_unit', text='cm',
                            depress=us.system == 'METRIC' and us.length_unit == 'CENTIMETERS')
            op.unit = 'CM'
            op = r.operator('meshworks.boolmeasure_unit', text='inch',
                            depress=us.system == 'IMPERIAL' and us.length_unit == 'INCHES')
            op.unit = 'INCH'
            r = bm.row(align=True).split(factor=0.55, align=True)
            r.prop(wm, 'meshworks_boolmeasure_lock', text='Lock Increments', toggle=True)
            r.prop(wm, 'meshworks_boolmeasure_step', text='')

    # --- Bool Depth: every cut goes exactly this deep into the face it starts
    # on, and Space while drawing cuts straight to it. On, the depth sits on
    # the toggle's own line as a plain number field: Ctrl+Scroll steps it 10 cm,
    # a click types one; a plain scroll over the menu steps it 1 cm
    # (meshworks.booldepth_wheel — a field only takes Ctrl+Scroll).
    if getattr(scene, 'meshworks_booldepth', False):
        bd = layout.row(align=True).split(factor=0.62, align=True)
        bd.prop(wm, 'meshworks_booldepth', text='Bool Depth', toggle=True)
        bd.prop(wm, 'meshworks_booldepth_value', text='')
    else:
        layout.column(align=True).prop(wm, 'meshworks_booldepth', text='Bool Depth', toggle=True)
    # --- Bool AutoClean: every cut cleaned live (MW Clean + MW Clean Planar,
    # after the bools and Mirror, before MW Bevel) so bevels run clean, each
    # cut joined to its face by straight lines (Bool Anchor, always part of it
    # since 2026-11-04). Off hides them. Named so it isn't read as Clean Mesh
    # (Ryuu, 2026-11-04: "just put bool in front of autoclean, because it needs
    # to be more defined"); Knife Lock went under Clean Mesh in the Q menu.
    layout.column(align=True).prop(scene, 'meshworks_autoclean', text='Bool AutoClean', toggle=True)
    # --- Bool AutoShade (nt.py; Ryuu, 2026-11-05: "a toggle for this ... in a shift Q ... on the cutters"): every cut
    # keeps the surface's shading round it, live (his name for it: "Bool autoshade. I like that"). Per object since
    # 2026-11-21 (Ryuu: "This should be per object, mate"): blue / grey as the active part has it, else as new parts get
    # it; a click sets the selected parts and new ones, the rest keep theirs
    from . import nt as _nt
    layout.column(align=True).operator('meshworks.autoshade_toggle', text='Bool AutoShade',
                                       depress=_nt.shown_on(context))
    # (No Exact Cutters toggle since 2026-10-30: every cutter lands exactly,
    # its origin in its middle — ot.py _reframe_cutter. Nothing to switch.)
    layout.separator()

    # Tool toggle + settings at the bottom.
    try:
        from bl_ui.space_toolsystem_common import ToolSelectPanelHelper
        tool = ToolSelectPanelHelper.tool_active_from_context(context)
        is_on = bool(tool and tool.idname == 'meshworks.boolworks')
    except Exception:
        is_on = False
    # Object Mode's switch: both modes; Edit Mode's: Edit Mode alone, and it says so (Ryuu, 2026-11-12: "The button for
    # bulwarks on off is gonna be the same in edit mode, but in brackets after on off is gonna be edit mode only")
    layout.operator(
        'meshworks.boolworks_toggle',
        text=F'BoolWorks: {"ON" if is_on else "OFF"}' + (' (Edit Mode only)' if context.mode == 'EDIT_MESH' else ''),
        icon='CHECKBOX_HLT' if is_on else 'CHECKBOX_DEHLT',
        depress=is_on,
    )
    layout.label(text='Settings (coming soon)', icon='PREFERENCES')
    # Save Preferences (Ryuu, 2026-11-09: "add save preferences button at the bottom under settings. So they don't have
    # to go to edit menu ... Just don't make it huge"): Shift+Q as it is now comes back after a restart
    layout.operator('meshworks.save_prefs', text='Save Preferences', icon='FILE_TICK')


class MESHWORKS_OT_boolmeasure_unit(types.Operator):
    '''Bool Measure's units: the scene's own'''
    bl_idname = 'meshworks.boolmeasure_unit'
    bl_label = 'Units'
    bl_options = {'INTERNAL'}

    unit: bpy.props.EnumProperty(items=[('CM', 'cm', ''), ('INCH', 'inch', '')], default='CM')

    @classmethod
    def description(cls, context, properties):
        return 'Scene units: centimetres' if properties.unit == 'CM' else 'Scene units: inches'

    def execute(self, context):
        from . import _boolmeasure_unit_update
        sc = context.scene
        if sc.meshworks_boolmeasure_unit != self.unit:
            sc.meshworks_boolmeasure_unit = self.unit   # (its update sets the scene's units and the increment)
        else:
            _boolmeasure_unit_update(sc, context)   # (the same pick again: the units put back if changed by hand)
        for area in context.screen.areas if context.screen else ():
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return {'FINISHED'}


class MESHWORKS_OT_save_prefs(types.Operator):
    '''Remember the Shift+Q settings after a restart'''
    bl_idname = 'meshworks.save_prefs'
    bl_label = 'Save Preferences'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        from . import _keep_bw
        from .qui import _prefs, _save_prefs
        _keep_bw(context.scene, context)   # Shift+Q as it is now, whatever set it
        p = _prefs()
        key = {'OBJECT': 'boolworks_tool_on', 'EDIT_MESH': 'boolworks_tool_on_edit'}.get(context.mode)
        if p is not None and key is not None and hasattr(p, key):   # (this mode's own; the other's as last set)
            try:
                from bl_ui.space_toolsystem_common import ToolSelectPanelHelper
                tool = ToolSelectPanelHelper.tool_active_from_context(context)
                setattr(p, key, bool(tool is not None and tool.idname == 'meshworks.boolworks'))
            except Exception as e:
                print(F'MeshWorks: BoolWorks on / off not kept: {e}')
        _save_prefs()
        self.report({'INFO'}, 'Preferences saved')
        return {'FINISHED'}


def _mode_label(mode_id):
    for mid, label, _, _ in _BOOLWORKS_MODE_ROWS:
        if mid == mode_id:
            return label
    return mode_id.title()


def _shape_label(shape_id):
    for sid, label, _ in _BOOLWORKS_SHAPE_ROWS:
        if sid == shape_id:
            return label
    return shape_id.title()


class MESHWORKS_OT_boolworks_popup(types.Operator):
    '''BoolWorks cutter menu'''
    # Shift+Q. A fixed-width invoke_popup rather than a Menu — in a Menu the
    # depressed mode button stretched across the whole row.
    bl_idname = 'meshworks.boolworks_popup'
    bl_label = 'BoolWorks'
    bl_options = {'REGISTER'}

    def invoke(self, context, event):
        wm = context.window_manager
        _booldepth_wheel_stop(forget=True)   # the last menu's watcher and region go
        ret = wm.invoke_popup(self, width=320)
        _booldepth_wheel_start()   # after the popup: in front of it
        return ret

    def execute(self, context):
        _booldepth_wheel_stop()
        return {'FINISHED'}

    def cancel(self, context):
        # The menu closed: its plain-scroll Bool Depth goes with it
        _booldepth_wheel_stop()

    def draw(self, context):
        _booldepth_wheel_region(context)   # the menu's region, on its first build
        _draw_boolworks_body(self.layout, context)


class MESHWORKS_OT_tool_settings(types.Operator):
    '''Mark Edges, Array snapping and Cable caps settings'''
    # Ctrl+` and Q > Settings > Tool Settings (Ryuu, 2026-11-18)
    bl_idname = 'meshworks.tool_settings'
    bl_label = 'Tool Settings'
    bl_options = {'REGISTER'}

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=260)

    def execute(self, context):
        return {'FINISHED'}

    def draw(self, context):
        from .qui import _prefs
        p = _prefs()
        col = self.layout.column()
        col.label(text='Tool Settings', icon='TOOL_SETTINGS')
        if p is None:
            return
        col.separator()
        col.label(text='Mark Edges: Shift+Ctrl+click Bevel')
        col.prop(p, 'mark_angle')
        col.prop(p, 'mark_sharp')
        col.prop(p, 'mark_crease')
        col.prop(p, 'mark_bevel_weight')
        col.separator()
        # Q > Array's snapping (array_snap; Ryuu, 2026-11-24: "you can either flip a switch in Control tilde, or you can
        # hold Control when you're arraying"): Snap, the unit as Smart Scale's bar sets it, the step in that unit
        from . import array_snap as _asnap
        col.label(text='Array Snapping: Ctrl while arraying')
        col.prop(p, 'array_snap', text='Snap', toggle=True)
        u = _asnap.unit(context)
        row = col.row(align=True)
        for key, text in _asnap.UNIT_TEXT:
            op = row.operator('meshworks.array_snap_unit', text=text, depress=u == key)
            op.unit = key
        col.prop(p, _asnap.UNIT_PROPS[u], text=F'Gap step ({_asnap.symbol(context)})')
        col.separator()
        # My Caps, as in the Preferences (Ryuu, 2026-11-21: "in preferences ... and under control tilde")
        col.label(text='Cable Caps')
        col.operator('meshworks.cable_caps_export', text='Export Caps', icon='EXPORT')
        col.operator('meshworks.cable_caps_import', text='Import Caps', icon='IMPORT')
        col.operator('meshworks.cable_caps_restore', text='Restore Presets', icon='LOOP_BACK')
        col.separator()
        # My Arrays the same (Ryuu, 2026-12-01: "caps going to be for caps, array for array")
        col.label(text='Cable Arrays')
        col.operator('meshworks.cable_arrays_export', text='Export Arrays', icon='EXPORT')
        col.operator('meshworks.cable_arrays_import', text='Import Arrays', icon='IMPORT')
        col.operator('meshworks.cable_arrays_restore', text='Restore Presets', icon='LOOP_BACK')
        col.separator()
        col.operator('meshworks.save_prefs', text='Save Preferences', icon='FILE_TICK')


classes = [
    MESHWORKS_MT_mode_pie,
    MESHWORKS_MT_cursor_pie,
    MESHWORKS_MT_settings_menu,
    MESHWORKS_MT_modifiers_menu,
    MESHWORKS_OT_boolworks_popup,
    MESHWORKS_OT_boolmeasure_unit,
    MESHWORKS_OT_save_prefs,
    MESHWORKS_OT_tool_settings,
    MESHWORKS_MT_favorites,
    MESHWORKS_MT_q_menu,
]


def register():
    for c in classes:
        bpy.utils.register_class(c)
    menu = getattr(types, 'UI_MT_button_context_menu', None)   # (Blender's right-click menu, open to add-ons)
    if menu is not None:
        menu.append(_fav_menu_opened)
    else:
        print('MeshWorks: no right-click menu to watch, Favorites need Save Preferences')


def unregister():
    menu = getattr(types, 'UI_MT_button_context_menu', None)
    if menu is not None:
        menu.remove(_fav_menu_opened)
    _fav_stop()
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
