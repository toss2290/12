'''Quick UI — one-click Blender Bros setup (ported from UiWorks v1.0).
   Exposed via Q menu > Settings > UI Works: a panel drawn in the 3D view
   like the H list (Blender's popup outside a 3D view).

   Reset design: every op SNAPSHOTS the original value of each setting it
   changes into a JSON stored on the addon preferences (survives .blend
   reloads and Blender restarts). Reset restores from that snapshot, so the
   user's pre-BB-UI setup is preserved.'''

import bpy
import json
import os
import math
import re
import textwrap
import addon_utils
from bpy import types, props

# The addon's module name ("MeshWorks" — or e.g. "MeshWorks-main" when
# installed from a renamed folder); AddonPreferences must use exactly this.
_ADDON_ID = __package__.partition('.')[0]


# ---------------------------------------------------------------------------
# Addon preferences — persistent qui state
# ---------------------------------------------------------------------------

def _cutter_hex_get(self):
    return '#' + ''.join('%02X' % round(max(0.0, min(1.0, c)) * 255) for c in self.cutter_custom_color)


def _cutter_hex_set(self, value):
    '''Paste a hex code (#RRGGBB, RRGGBB or #RGB) into the custom colour; anything else is ignored.'''
    h = value.strip().lstrip('#')
    if len(h) == 3:
        h = ''.join(c * 2 for c in h)
    try:
        rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] if len(h) == 6 else None
    except ValueError:
        rgb = None
    if rgb is not None:
        self.cutter_custom_color = rgb


class MESHWORKS_AddonPreferences(types.AddonPreferences):
    bl_idname = _ADDON_ID

    qui_snapshot: props.StringProperty(default='')
    qui_defaults_done: props.BoolProperty(default=False)
    qui_optix_done: props.BoolProperty(default=False)
    qui_colors_done: props.BoolProperty(default=False)
    # once: BB UI Colors as applied before 0.12 left the unselected verts white (_black_verts_once)
    qui_colors_black_verts: props.BoolProperty(default=False, options={'HIDDEN'})
    qui_extensions_done: props.BoolProperty(default=False)
    qui_startup_done: props.BoolProperty(default=False)

    # BoolWorks: the cutter preview's colour. White is the soft grey-white;
    # a colour lies over it at Opacity, 0% being the grey-white itself.
    cutter_color: props.EnumProperty(
        name='Cutter Color',
        description='Color of the cutter while you draw it',
        items=[('WHITE', 'White', 'The soft grey-white, the default'),
               ('RED', 'Red', 'Red over the grey-white, at Opacity'),
               ('BLUE', 'Blue', 'Blue over the grey-white, at Opacity'),
               ('YELLOW', 'Yellow', 'Yellow over the grey-white, at Opacity'),
               ('CUSTOM', 'Custom', 'Your own color: pick it or paste a hex code')],
        default='WHITE')
    cutter_opacity: props.FloatProperty(
        name='Opacity',
        description='How strong the cutter color is',
        subtype='PERCENTAGE', min=0.0, max=100.0, precision=0, default=25.0)
    cutter_custom_color: props.FloatVectorProperty(
        name='Custom Color',
        description='Your own cutter color',
        subtype='COLOR_GAMMA', size=3, min=0.0, max=1.0,
        default=(0.40, 1.00, 0.50))
    cutter_hex: props.StringProperty(
        name='Hex',
        description='Hex code: copy it or paste one in',
        get=_cutter_hex_get, set=_cutter_hex_set)

    # Bool AutoClean / Clean Mesh / Apply leave the knife lines MeshWorks' Knife
    # tagged (ot.py _KNIFE_TAG); the update brings every live clean in line.
    # Under Clean Mesh in the Q menu since 2026-11-04 (out of Shift+Q).
    knife_lock: props.BoolProperty(
        name='Knife Lock',
        description="Cleaning won't remove your Knife cuts",
        default=False, update=lambda self, context: _knife_lock_update())
    # Fix Normals: Clean Mesh also turns faces facing against the rest of their part back round (ot._turn_flipped);
    # under Clean Mesh in the Q menu with Knife Lock (Ryuu, 2026-11-04: "we would need knife lock for clean mesh. And
    # also clean normals"; his pick of the layouts kept its toggle, on by default)
    clean_normals: props.BoolProperty(
        name='Fix Normals',
        description='Clean Mesh also flips faces that face the wrong way',
        default=True)
    # Mark Edges (Shift+Ctrl+click Q > Bevel), set in Tool Settings (Ctrl+`)
    mark_angle: props.FloatProperty(
        name='Angle',
        description='Edges sharper than this get marked',
        subtype='ANGLE', min=0.0, max=math.radians(180.0), default=math.radians(30.0))
    mark_sharp: props.BoolProperty(name='Sharp', description='Mark them sharp', default=True)
    mark_crease: props.BoolProperty(name='Crease', description='Give them a full crease', default=False)
    mark_bevel_weight: props.BoolProperty(name='Bevel Weight', description='Give them a full bevel weight',
                                          default=False)
    # Bool Snap's row as last set — Bool Snap, Topo / Guide / Xray Snap — {scene setting: on} as JSON (Ryuu,
    # 2026-11-04: "why is my Topo Snap turning itself off by default? ... If I turn it on, it should stay on"): a Scene
    # setting lives in the file, so every new file and restart came up with Bool Snap off (its default) and Topo Snap
    # with it; __init__._apply_snaps_kept puts these back on each file MeshWorks opens
    snaps_kept: props.StringProperty(default='', options={'HIDDEN'})
    # Bool AutoShade for NEW parts, as Shift+Q's toggle last set it (Ryuu, 2026-11-21: "off by default ... if someone
    # turns it on and saves preferences, fair enough, it should stay on"): a part's first cut takes it, each part keeps
    # its own after (nt.new_parts_on); every file the same — till 2026-11-21 new files only, a saved one its own
    autoshade_kept: props.BoolProperty(default=False, options={'HIDDEN'})
    # The rest of Shift+Q as last set — the cutter, its mode and options, Bool Align, Auto Ortho Align, Bool Depth, Edit
    # Mode, Bool AutoClean — {scene setting: value} as JSON (__init__._keep_bw / _apply_bw_kept; Ryuu, 2026-11-09: "I
    # want to set my Shift Q menu the way I want it, and then when I save preferences, it should persist when I open
    # Blender again"), and BoolWorks on or off as a new file opens ("Leave it on ... That should be the initial setup")
    boolworks_kept: props.StringProperty(default='', options={'HIDDEN'})
    boolworks_tool_on: props.BoolProperty(default=True, options={'HIDDEN'})
    # …and Edit Mode's on its own (Ryuu, 2026-11-09: "keep it separately, because some people may want to have BoolWorks
    # on in edit, not in object, and vice versa"); off as it comes (Edit Mode's drag box-selects)
    boolworks_tool_on_edit: props.BoolProperty(default=False, options={'HIDDEN'})
    # (Bool Anchor — each cut joined to its flat face by straight lines — had its own switch here until 2026-11-04; it
    # is always on now, part of Bool AutoClean, Clean Mesh and Apply: Ryuu, "bool anchor is going to be always in")
    # The Bool Cursor (id guide_dot; Ryuu, 2026-11-02: "I would extend it to
    # literally the entire bool snap tool. We could allow them to disable it, in
    # preferences, but I'd rather have it on by default"; "toggle in prefs
    # BoolCursor"): with Bool Snap on, a square where a cut starts by an edge or
    # corner — Topo Snap's hold, a Ctrl dot on a face's edge or corner — or on
    # the guide lines, on the face / plane the cut goes on, and the cut goes
    # there ("there's no need to have a square ... In the middle, not near an
    # edge or a corner"; ot._draw_lock_planes)
    guide_dot: props.BoolProperty(
        name='Bool Cursor',
        description='Show a square where a cut starts and the face it goes on',
        default=True)
    # …one colour for it and the snapping dots (Ryuu, 2026-11-02: "make it yellow ... blue and red. And then ... a
    # custom color they can play with"; "we're gonna have this square and dots colors in one setting ... Otherwise,
    # it's gonna be Disney"; the name for now: "naming whatever you want at the moment, we can fix it later";
    # ot._bool_cursor_color)
    bool_cursor_color: props.EnumProperty(
        name='Highlight Color',
        description='Color of the Bool Cursor and snapped Bool Snap dots',
        items=[('YELLOW', 'Yellow', "The N-gon's yellow, the default"),
               ('BLUE', 'Blue', 'Blue'),
               ('RED', 'Red', 'Red'),
               ('CUSTOM', 'Custom', 'Your own color: pick it below')],
        default='YELLOW')
    bool_cursor_custom: props.FloatVectorProperty(
        name='Custom', description='Your own Bool Cursor color',
        subtype='COLOR_GAMMA', size=3, min=0.0, max=1.0, default=(1.0, 0.85, 0.10))
    # …and how big Topo Snap's corner / edge marker and white square draw, and how near a corner the marker takes hold (Ryuu,
    # 2026-11-02: "small, medium, big. And the big one should be twice as big,
    # medium should be like maybe in between"; ot._guide_scale)
    guide_size: props.EnumProperty(
        name='Guide Size',
        description="Size of Topo Snap's corner marker",
        items=[('SMALL', 'Small', 'The size it comes with'),
               ('MEDIUM', 'Medium', '1.5 times as big'),
               ('BIG', 'Big', 'Twice as big')],
        default='SMALL')
    # Legacy LoopTools menu pref removed 2026-11-14 — bundled legacy nuked, Blender 5.3 has its own LoopTools extension.
    # CableWorks: your own cable parts (My Caps, and My Arrays since 2026-12-01), outside the add-on so an update leaves
    # them (Ryuu, 2026-11-04: "what if ppl wanna add to that library ... we'll need a path or something ... an easy way
    # of managing it"; "so you basically link a folder with caps"); empty: Documents\MeshWorks\Cable (cable.parts_dir).
    # Not "Cable Parts" since 2026-12-01 (Ryuu: "tf is cable parts ... be clear its Caps"; then "there should be cable
    # ... cable caps and cable arrays": one Cable folder for both); the setting's own name stays, so a folder someone
    # set keeps working
    cable_parts_dir: props.StringProperty(
        name='Cable Folder',
        description='Where your caps and arrays are kept.\nEmpty: Documents\\MeshWorks\\Cable',
        subtype='DIR_PATH', default='')
    # Smart Save's Keep Saving and its clock (smart_save.py; Ryuu, 2026-11-10: "if you have this tick on, it's gonna
    # keep saving to that file until you click on power save again"; "the interval ... one, two, three, four, whatever
    # minutes"), kept as the rest here
    smart_save_keep: props.BoolProperty(
        name='Keep Saving', description='Save your Smart Save version every few minutes',
        default=False, update=lambda self, context: _smart_save_keep_update())
    smart_save_minutes: props.EnumProperty(
        name='Every', description='How often Keep Saving saves',
        items=[('1', '1 Minute', ''), ('2', '2 Minutes', ''), ('3', '3 Minutes', ''), ('4', '4 Minutes', ''),
               ('5', '5 Minutes', ''), ('10', '10 Minutes', ''), ('15', '15 Minutes', '')],
        default='1')   # (Ryuu, 2026-11-10: "if you enable this, the default should be 1 minute, not 2 minutes")

    # Smart Bevel (topo_pacman.py, renamed 2026-11-14): default keymap Ctrl+W. With this on, ALSO bind Ctrl+B to
    # Smart Bevel so it overrides Blender's native bevel for people who prefer our one. Off by default — if Smart
    # Bevel misbehaves on their mesh, Blender's own bevel stays available. Ryuu 2026-11-14: "they can just run it
    # under Control B everything. But if it doesn't work, you can flip it off."
    smart_bevel_ctrl_b: props.BoolProperty(
        name='Smart Bevel on Ctrl+B',
        description="Ctrl+B runs Smart Bevel instead of Blender's bevel",
        default=False, update=lambda self, context: _smart_bevel_ctrl_b_update())
    # Align's, the clean keys' and the Cursor pie's switches, on as they come (km.SWITCHED; Ryuu, 2026-12-01: "allow
    # them to turn it on and off, the Alt A, so the alignment, the cleanup, and the Shift S menu ... just in preferences,
    # and by default, all these three should be on"; then "don't allow them to change the shortcut key"). Named Smart
    # Align / Smart Clean / Cursor and Origin Pie since 2026-12-03 (Ryuu: "it's going to be like smart align, smart
    # clean, and call it cursor and origin pie")
    align_keys: props.BoolProperty(
        name='Smart Align', description="Alt+A runs Align and the Align pie.\nOff: Blender's Select None again",
        default=True, update=lambda self, context: _key_switches_update())
    clean_keys: props.BoolProperty(
        name='Smart Clean', description="3: Clean Mesh. 4: Light Clean.\nOff: 3 and 4 are Blender's own again",
        default=True, update=lambda self, context: _key_switches_update())
    cursor_pie_keys: props.BoolProperty(
        name='Cursor and Origin Pie', description="Shift+S opens the MeshWorks Cursor pie.\nOff: Blender's Snap pie again",
        default=True, update=lambda self, context: _key_switches_update())

    # HUD scale (ot._draw_hud_box + ot._draw_shortcuts_box). Ryuu 2026-11-14: "an option in preferences to make it
    # larger... Edge menu scale. Like small, large, whatever, and font". Applies to both the bottom status box and
    # the bottom-right shortcuts box — same base font so they match in size. 2026-11-30, x1 / x1.5 / x2, the whole box
    # (Ryuu: "scale up the menus to make them easy to see ... the menu on the bottom and the H menu ... times 1, times
    # 2, whatever"; "this flip switch in preferences ... click whichever we want, and save preferences ... Just under
    # preferences", not Ctrl+`). The numbers are the saved ones from before: Medium (1) and Extra Large (3) read as x1
    # and x1.5 as they were; Small (0) and Large (2) stay readable for a preference saved with one, never shown.
    hud_scale: props.EnumProperty(
        name='HUD Size',
        description='Size of the bottom box and the key list',
        items=[('M', '×1', 'As it comes', 1),
               ('XL', '×1.5', '1.5 times as big', 3),
               ('XXL', '×2', 'Twice as big', 4),
               ('S', 'Small', 'From before: smaller than ×1', 0),
               ('L', 'Large', 'From before: between ×1 and ×1.5', 2)],
        default='M')

    # Q > Array's snapping (array_snap.py; Ryuu, 2026-11-24): on, the gap between copies (a round array's radius) goes in
    # whole steps all the time, Ctrl while arraying flips it; a step for each unit Smart Scale's bar sets
    array_snap: props.BoolProperty(
        name='Array Snapping', description='The gap between copies goes in whole steps.\n𝗖𝘁𝗿𝗹: flips it while arraying',
        default=False)
    array_inc_cm: props.FloatProperty(name='Step', description='One step of the gap, in centimetres', default=10.0, min=0.01,
                                      soft_max=1000.0, precision=2)
    array_inc_m: props.FloatProperty(name='Step', description='One step of the gap, in metres', default=1.0, min=0.01,
                                     soft_max=100.0, precision=2)
    array_inc_in: props.FloatProperty(name='Step', description='One step of the gap, in inches', default=1.0, min=0.01,
                                      soft_max=1000.0, precision=2)
    array_inc_ft: props.FloatProperty(name='Step', description='One step of the gap, in feet', default=1.0, min=0.01,
                                      soft_max=1000.0, precision=2)

    def draw(self, context):
        layout = self.layout
        col = layout.column()
        col.label(text='BoolWorks')   # the headings plain, no icons (Ryuu, 2026-12-01: "we dont need icons man")

        def line(label):
            split = col.split(factor=0.3)
            lab = split.row()
            lab.alignment = 'RIGHT'
            lab.label(text=label)
            return split.row(align=True)

        line('Cutter Color').prop(self, 'cutter_color', expand=True)
        row = line('Opacity')
        row.active = self.cutter_color != 'WHITE'   # White has no colour to lay over itself
        row.prop(self, 'cutter_opacity', text='', slider=True)
        if self.cutter_color == 'CUSTOM':
            row = line('Custom')
            row.prop(self, 'cutter_custom_color', text='')
            row.prop(self, 'cutter_hex', text='')
        col.separator()
        # Clean Mesh's own options, as under it in the Q menu (Knife Lock keeps the knife lines live and on Apply too)
        row = line('Clean Mesh')
        row.prop(self, 'knife_lock', toggle=True)
        row.prop(self, 'clean_normals', toggle=True)
        col.separator()
        # the Bool Cursor with the general options, not Bool Snap's (Ryuu, 2026-11-02: "should be under a general
        # options"); it shows with Bool Snap on
        line('Bool Cursor').prop(self, 'guide_dot', text='')
        line('Highlight Color').prop(self, 'bool_cursor_color', expand=True)
        if self.bool_cursor_color == 'CUSTOM':
            line('Custom').prop(self, 'bool_cursor_custom', text='')
        line('Guide Size').prop(self, 'guide_size', expand=True)
        col.separator()
        # the headings BoolWorks / Smart Cable / Tools / HUD (Ryuu, 2026-12-03: "should be bulwarks, smart cable, tools,
        # and HUD"; Cable was his 11-12 "cable as cable")
        col.label(text='Smart Cable')
        # Caps: Export / Import / Restore Presets (My Caps carried over a reinstall, the presets brought back: Ryuu,
        # 2026-11-21), then the folder it lives in (2026-12-01: "don't be clever be clear its Caps and then export import
        # restore presets and the folder"); words, no icons. Arrays the same for My Arrays (2026-12-01: "caps going to
        # be for caps, array for array"; "remember to make them editable, just like you did with caps")
        row = line('Caps')
        row.operator('meshworks.cable_caps_export', text='Export')
        row.operator('meshworks.cable_caps_import', text='Import')
        row.operator('meshworks.cable_caps_restore', text='Restore Presets')
        row = line('Arrays')
        row.operator('meshworks.cable_arrays_export', text='Export')
        row.operator('meshworks.cable_arrays_import', text='Import')
        row.operator('meshworks.cable_arrays_restore', text='Restore Presets')
        row = line('Folder')
        row.prop(self, 'cable_parts_dir', text='')
        row.operator('meshworks.cable_parts_open', text='Open')
        if not self.cable_parts_dir.strip():
            from .cable import parts_dir
            line('').label(text=parts_dir())   # where they go while it's empty

        # Shortcuts (Ryuu, 2026-11-14: "in preferences, key shortcuts, and add the smart bevel Ctrl+W and add
        # integration with Control B for their own responsibility, right? ... just flip switch in preferences")
        col.separator()
        col.label(text='Tools')
        row = line('Smart Bevel')
        row.label(text='Ctrl+W')
        row = line('Smart Bevel on Ctrl+B')
        row.prop(self, 'smart_bevel_ctrl_b', toggle=True,
                 text='On' if self.smart_bevel_ctrl_b else 'Off')
        row.label(text="(overrides Blender's native bevel)")
        # Align, the clean keys and the Cursor pie: a switch each, on as they come (km.SWITCHED); their keys stay as
        # they are (Ryuu, 2026-12-01: "don't allow them to change the shortcut key, but allow them to turn it on and off")
        row = line('Smart Align')
        row.prop(self, 'align_keys', toggle=True, text='On' if self.align_keys else 'Off')
        row.label(text='(Alt+A: Align, the Align pie in Edit Mode)')
        row = line('Smart Clean')
        row.prop(self, 'clean_keys', toggle=True, text='On' if self.clean_keys else 'Off')
        row.label(text='(3: Clean Mesh. 4: Light Clean)')
        row = line('Cursor and Origin Pie')
        row.prop(self, 'cursor_pie_keys', toggle=True, text='On' if self.cursor_pie_keys else 'Off')
        row.label(text='(Shift+S)')

        # HUD Size — scales both the bottom status box and the bottom-right shortcuts box in modals (×1 / ×1.5 / ×2;
        # the two sizes from before stay off the row)
        col.separator()
        col.label(text='HUD')
        row = line('HUD Size')
        for v in ('M', 'XL', 'XXL'):
            row.prop_enum(self, 'hud_scale', v)


def _knife_lock_update():
    from . import ot
    ot._knife_lock_sync()


def _smart_save_keep_update():
    from . import smart_save
    smart_save.keep_changed()


def _smart_bevel_ctrl_b_update():
    '''Flip Blender's Ctrl+B between the native bevel and Smart Bevel.'''
    from . import km
    km.sync_smart_bevel_ctrl_b()


def _key_switches_update():
    '''Align's / the clean keys' / the Cursor pie's switch: their keys on or off (km.sync_key_switches).'''
    from . import km
    km.sync_key_switches()


def _prefs():
    try:
        return bpy.context.preferences.addons[_ADDON_ID].preferences
    except Exception:
        return None


# H in any tool hides its key panel ("H: Hide this panel") in every tool until H shows it again, after a restart
# too (Ryuu 2026-11-19: "if someone presses H, it should hide that menu permanently"). Kept in a small file of its
# own in Blender's config folder, not in the add-on preferences: it holds with Auto-Save Preferences off, writes
# nothing else, and survives the add-on being turned off and on.
_KEY_PANELS = {}


def _ui_state_path():
    return os.path.join(bpy.utils.user_resource('CONFIG'), 'meshworks_ui.json')


def key_panels_shown():
    '''Whether a tool's key panel starts shown: not once H hid it, in any tool.'''
    if 'hidden' not in _KEY_PANELS:
        hidden = False
        try:
            with open(_ui_state_path(), encoding='utf-8') as fh:
                hidden = bool(json.load(fh).get('key_panels_hidden', False))
        except Exception:
            pass
        _KEY_PANELS['hidden'] = hidden
    return not _KEY_PANELS['hidden']


def flip_key_panels(shown):
    '''H in a tool: flip its key panel and remember it for every tool, after a restart too. Returns the new
       state.'''
    shown = not shown
    _KEY_PANELS['hidden'] = not shown
    try:
        path = _ui_state_path()
        try:
            with open(path, encoding='utf-8') as fh:
                data = json.load(fh)
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        data['key_panels_hidden'] = not shown
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
    except Exception as e:
        print(F'MeshWorks: key panel state not kept: {e}')
    return shown


def _save_prefs():
    '''Write userprefs to disk — once, at the end of each BB UI operator. The
       view-nav heal runs first so a keyconfig missing MMB rotate / move /
       zoom never gets persisted.'''
    try:
        from . import km as _km
        _km._heal_view_navigation()
    except Exception as e:
        print(F'MeshWorks: view-nav pre-save heal skipped: {e}')
    try:
        bpy.ops.wm.save_userpref()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Snapshot helpers (stored in addon preferences, written to disk by the
# operator's final _save_prefs)
# ---------------------------------------------------------------------------

def _snap_load():
    p = _prefs()
    if p is None:
        return {}
    try:
        return json.loads(p.qui_snapshot or '{}')
    except Exception:
        return {}


def _snap_save(snap):
    p = _prefs()
    if p is None or snap is None:
        return
    try:
        p.qui_snapshot = json.dumps(snap)
    except Exception:
        pass


def _snap_add(path, value):
    '''Record an original value under `path` if not already stored.'''
    snap = _snap_load()
    if path in snap:
        return
    if isinstance(value, (tuple, list)):
        value = list(value)
    snap[path] = value
    _snap_save(snap)


def _resolve(path):
    '''Walk a dotted path like "prefs.view.ui_scale" or "scene.render.engine"
       and return (owner, final_attr). Returns (None, None) on failure.'''
    try:
        if path.startswith('prefs.'):
            root = bpy.context.preferences
            parts = path.split('.')[1:]
        elif path.startswith('scene.'):
            root = bpy.context.scene
            parts = path.split('.')[1:]
        elif path.startswith('theme.'):
            root = bpy.context.preferences.themes[0]
            parts = path.split('.')[1:]
        elif path.startswith('cycles_prefs.'):
            root = bpy.context.preferences.addons['cycles'].preferences
            parts = path.split('.')[1:]
        else:
            return None, None

        for p in parts[:-1]:
            root = getattr(root, p)
        return root, parts[-1]
    except Exception:
        return None, None


def _restore_value(path, value):
    '''Set a snapshotted value back to its original location.'''
    if path == 'spacebar_3dview':
        try:
            wm = bpy.context.window_manager
            kc = wm.keyconfigs.user
            km = kc.keymaps.get('3D View')
            if km:
                for kmi in km.keymap_items:
                    if kmi.type == 'SPACE' and kmi.value == 'PRESS':
                        kmi.idname = value
                        break
        except Exception:
            pass
        return
    owner, attr = _resolve(path)
    if owner is None:
        return
    try:
        setattr(owner, attr, value)
    except Exception:
        pass


def _set_and_snap(path, new_value, log=None, label=None):
    '''Snap the original value then set the new value — and note it in
       log as label when it changed (the popup's box, _Log).'''
    owner, attr = _resolve(path)
    if owner is None:
        return
    old = None
    try:
        old = getattr(owner, attr)
        _snap_add(path, old)
    except Exception:
        pass
    try:
        setattr(owner, attr, new_value)
    except Exception:
        return
    if log is not None and label:
        try:
            log.change(label, old, getattr(owner, attr))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# What a click changed: the popup's box (Ryuu, 2026-11-05: "we should
# actually tell them in a window here what we're adjusting. So each time you
# click, there should be a display information showing them what changes
# this introduces"; of the box: "This tooltip needs to update")
# ---------------------------------------------------------------------------

# the last step clicked while UI Works is open: {'title', 'lines', 'runs', 'icon'} — lines the plain text (the popup's),
# runs each line's names marked (the panel draws them blue: _report_set)
_report = {}
_WRAP = 52     # characters a line of the box holds at the popup's width (both scale with the UI)

_NAMES = {'CYCLES': 'Cycles', 'BLENDER_EEVEE': 'EEVEE', 'BLENDER_EEVEE_NEXT': 'EEVEE',
          'BLENDER_WORKBENCH': 'Workbench', 'CUDA': 'CUDA', 'OPTIX': 'OptiX', 'HIP': 'HIP', 'METAL': 'Metal',
          'ONEAPI': 'oneAPI', 'NONE': 'none', 'GPU': 'GPU', 'CPU': 'CPU', 'TIFF': 'TIFF', 'PNG': 'PNG',
          'OPEN_EXR': 'OpenEXR', 'OPEN_EXR_MULTILAYER': 'OpenEXR', 'JPEG': 'JPEG'}


def _text(v):
    '''A setting's value as the box shows it: on / off, 1.4, Cycles, #A3F9FF.'''
    if isinstance(v, bool):
        return 'on' if v else 'off'
    if isinstance(v, float):
        return F'{v:g}'
    if isinstance(v, str):
        return _NAMES.get(v, v)
    try:
        c = [float(x) for x in v]
    except TypeError:
        return str(v)
    if len(c) in (3, 4):
        h = '#' + ''.join('%02X' % round(max(0.0, min(1.0, x)) * 255) for x in c[:3])
        return h + (F' at {round(c[3] * 100)}%' if len(c) == 4 and c[3] < 0.999 else '')
    return str(v)


def _same(a, b):
    if isinstance(a, (str, bool)) or isinstance(b, (str, bool)):
        return a == b
    try:
        la, lb = [float(x) for x in a], [float(x) for x in b]
        return len(la) == len(lb) and all(abs(x - y) < 1e-4 for x, y in zip(la, lb))
    except TypeError:
        pass
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a == b


def _split_names(text, names):
    '''text as runs [(part, is_name)]: each of names, looked for in order (each after the one before), a name; the
       rest plain words. The runs read as text again, whatever is or isn't found.'''
    runs, at = [], 0
    for n in names:
        i = text.find(n, at) if n else -1
        if i < 0:
            continue
        runs += [(text[at:i], False), (n, True)]
        at = i + len(n)
    return _join_runs(runs + [(text[at:], False)])


def _join_runs(runs):
    '''Runs with the empty ones dropped and two of a kind side by side made one.'''
    out = []
    for t, k in runs:
        if not t:
            continue
        if out and out[-1][1] == bool(k):
            out[-1] = (out[-1][0] + t, bool(k))
        else:
            out.append((t, bool(k)))
    return out


class _Marked:
    '''A line of the box with its names marked — the settings, keys, nodes and steps it names, and its title (Render,
       Put back ...), blue in the panel (the H list's blue: Ryuu, 2026-12-03, "run these shortcut keys ... in the same
       blue that we have a H menu ... all the like key features that were changed", "the titles here should be blue");
       the popup shows its plain text. runs: [(text, is_name)]; sub: an item under the line before.'''

    def __init__(self, runs, sub=False):
        self.runs = _join_runs(runs)
        self.sub = sub

    @property
    def text(self):
        return ''.join(t for t, _k in self.runs)


def _marked(text, *names, sub=False):
    '''A _Marked line: text, each of names in it a name.'''
    return _Marked(_split_names(text, names), sub)


class _Log:
    '''One click's changes, grouped: "Interface: Resolution Scale 1.4 (was 1), Splash Screen off". Only what really
       changed. A change's label is its name (blue in the panel); lines() the plain text, marked() with the names.'''

    def __init__(self):
        self.groups = {}
        self.at = ''

    def group(self, name):
        self.at = name
        self.groups.setdefault(name, [])

    def add(self, text, group=None, names=()):
        '''A change as text; names: the parts of it that are names — a setting, a key, a node — in order.'''
        self.groups.setdefault(self.at if group is None else group, []).append(_marked(text, *names))

    def change(self, label, old, new, group=None):
        if old is None or _same(old, new):
            return
        if isinstance(new, bool):
            self.add(F'{label} {_text(new)}', group, (label,))
        else:
            self.add(F'{label} {_text(new)} (was {_text(old)})', group, (label,))

    def lines(self):
        return [m.text for m in self.marked()]

    def marked(self):
        '''Each group as a _Marked line: "Group: " then its changes, a comma between two. The group's name is blue in
           the panel too, its colon white, as the H list draws "Key: words" (Ryuu, 2026-12-03: "the titles here should
           be blue, so render output scene 3d view etc").'''
        out = []
        for g, items in self.groups.items():
            if not items:
                continue
            runs = [(g, True), (': ', False)] if g else []
            for i, m in enumerate(items):
                runs += ([(', ', False)] if i else []) + m.runs
            out.append(_Marked(runs))
        return out


def _report_set(title, lines, icon='CHECKMARK'):
    '''The popup's box from now on: title, then each line — a str: a bullet; ('sub', text): an item under the one
       before; a _Marked: either, its names marked. _report['lines'] keeps the plain text (the popup's, the tests'),
       _report['runs'] each line's runs (the panel's: _box_runs).'''
    plain, runs = [], []
    for ln in lines:
        if isinstance(ln, _Marked):
            plain.append(('sub', ln.text) if ln.sub else ln.text)
            runs.append(ln.runs)
        else:
            plain.append(ln)
            runs.append([(ln[1] if isinstance(ln, tuple) else str(ln), False)])
    _report.clear()
    _report.update(title=title, lines=plain, runs=runs, icon=icon)
    try:
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                a.tag_redraw()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def _hex_to_rgba(hex_str, alpha=1.0):
    hex_str = hex_str.lstrip('#')
    r = int(hex_str[0:2], 16) / 255.0
    g = int(hex_str[2:4], 16) / 255.0
    b = int(hex_str[4:6], 16) / 255.0
    return (r, g, b, alpha)


def _enable_extension(module_name):
    '''Turn an add-on on; True only when Blender did (addon_utils.enable gives None when it fails).'''
    if module_name.startswith('bl_ext'):
        return False
    try:
        return addon_utils.enable(module_name, default_set=True, persistent=True) is not None
    except Exception:
        return False


def _apply_accent_color(log=None):
    try:
        accent = _hex_to_rgba('A3F9FF')[:3]
        accent4 = accent + (0.2,)
        white = (1.0, 1.0, 1.0)
        white4 = white + (0.2,)
        black = (0.0, 0.0, 0.0)
        for attr, val, label in [   # (labels: the theme's own names, Preferences > Themes > 3D Viewport)
            ('object_selected', accent, 'Object Selected'),
            ('object_active', white, 'Active Object'),
            # unselected verts black (Ryuu, 2026-11-04: "I want the verts to be black, not white, because otherwise I
            # can't see shit"), the picked ones white
            ('vertex', black, 'Vertex'),
            ('vertex_select', white, 'Vertex Select'),
            ('edge_select', white, 'Edge Select'),
            ('edge_mode_select', accent, 'Edge Mode Selection'),
            ('face_select', white4, 'Face Selected'),
            ('face_mode_select', accent4, 'Face Mode Selection'),
        ]:
            path = F'theme.view_3d.{attr}'
            owner, a = _resolve(path)
            if owner is not None:
                try:
                    old = list(getattr(owner, a))
                    _snap_add(path, old)
                    setattr(owner, a, val)
                    if log is not None:
                        log.change(label, old, list(getattr(owner, a)))
                except (AttributeError, ValueError):
                    pass
    except Exception:
        pass


def _extension_names(version=None):
    '''The extensions BB UI's step 4 lists to install (Preferences > Extensions). Loop Tools on every version: 5.3
       doesn't ship it either (Ryuu, 2026-12-03, on a clean 5.3: "loop tools extension also needs to be enabled").
       Bool Tool with no Hard Ops note ("no one's going to be using Hardops with our add-on"; MeshWorks' Ctrl+numpad
       booleans step aside while Bool Tool is on, ot._booltool_on). Node Wrangler comes with Blender: step 4 turns it
       on itself (_NODE_WRANGLER). `version` is kept for the tests' calls.'''
    return ('Loop Tools', 'F2', 'Edit Mesh Tools', 'Copy Attributes Menu', '3D Print Toolbox', 'Bool Tool')


_NODE_WRANGLER = 'node_wrangler'   # ships with Blender (scripts/addons_core): step 4 turns it on, nothing to install
_TEX_PAD = 40.0                    # Node Wrangler's Ctrl+T: 40 between two nodes, their tops 40 under the shader's


def _plain_material(mat):
    '''A material as it comes (the startup cube's Material, a fresh New): a Principled BSDF into a Material Output and
       nothing else, its Base Color free. Its BSDF, else None.'''
    try:
        if mat is None or mat.library is not None or mat.node_tree is None:
            return None
        nodes = mat.node_tree.nodes
        if len(nodes) != 2:
            return None
        bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None or not any(n.type == 'OUTPUT_MATERIAL' for n in nodes):
            return None
        base = bsdf.inputs.get('Base Color')
        return bsdf if base is not None and not base.is_linked else None
    except Exception:
        return None


def _add_texture_setup(scene, log=None):
    '''Texture Coordinate > Mapping > Image Texture into the Base Color of each plain material on the scene's objects
       (_plain_material), left of the BSDF as Node Wrangler's Ctrl+T lays them out (Ryuu, 2026-12-03: "injecting
       these three nodes to the left of the principled BSDF" — an image of their own on it when they don't use
       MaterialWorks). The snapshot's entries: [{'material', 'nodes'}]; Undo takes them off (_remove_texture_setup).'''
    mats = []
    for ob in scene.objects:
        for slot in getattr(ob, 'material_slots', ()):
            if slot.material is not None and slot.material not in mats:
                mats.append(slot.material)
    added = []
    for mat in mats:
        bsdf = _plain_material(mat)
        if bsdf is None:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        made = []
        try:
            x, y = bsdf.location.x, bsdf.location.y - _TEX_PAD
            for kind in ('ShaderNodeTexImage', 'ShaderNodeMapping', 'ShaderNodeTexCoord'):
                n = nodes.new(kind)
                made.append(n)
                x -= n.width + _TEX_PAD
                n.location = (x, y)
            img, mapping, coord = made
            links.new(img.outputs['Color'], bsdf.inputs['Base Color'])
            links.new(mapping.outputs['Vector'], img.inputs['Vector'])
            links.new(coord.outputs['UV'], mapping.inputs['Vector'])
            nodes.active = img
            added.append({'material': mat.name, 'nodes': [coord.name, mapping.name, img.name]})
        except Exception as e:
            for n in made:
                try:
                    nodes.remove(n)
                except Exception:
                    pass
            print(F'MeshWorks: texture nodes on {mat.name} skipped: {e}')
    if added and log is not None:
        names = [a['material'] for a in added]
        more = len(names) - 3
        log.add('Texture Coordinate, Mapping, Image Texture added to ' + ', '.join(names[:3])
                + (F' and {more} more' if more > 0 else ''), names=('Texture Coordinate', 'Mapping', 'Image Texture'))
    return added


def _remove_texture_setup(entries):
    '''Undo BB UI Changes for _add_texture_setup: its nodes come off where they still are. True if any did.'''
    gone = False
    for e in entries or ():
        try:
            mat = bpy.data.materials.get(e.get('material', ''))
            if mat is None or mat.node_tree is None:
                continue
            nodes = mat.node_tree.nodes
            for name in e.get('nodes', ()):
                n = nodes.get(name)
                if n is not None:
                    nodes.remove(n)
                    gone = True
        except Exception:
            pass
    return gone


def _black_verts_once():
    '''Once, after the add-on comes on: where BB UI Colors was applied before 0.12, which set the unselected verts
       WHITE (Ryuu, 2026-11-04: "I asked you three times about the verts and changing the color, and it still ...
       white"), they go black as the step sets them now — only if they are still exactly that white (a colour picked
       since stays). A timer: the preferences aren't there yet while the add-on registers.'''
    try:
        p = _prefs()
        if p is None or not p.qui_colors_done or p.qui_colors_black_verts:
            return None
        v3d = bpy.context.preferences.themes[0].view_3d
        if all(abs(c - 1.0) < 1e-4 for c in v3d.vertex):
            v3d.vertex = (0.0, 0.0, 0.0)
        setattr(p, 'qui_colors_black_verts', True)
        bpy.context.preferences.is_dirty = True
    except Exception as e:
        print(F'MeshWorks: the black verts fix skipped: {e}')
    return None


# ---------------------------------------------------------------------------
# BB UI keymaps — ADDON keyconfig only. Mutating a user-keyconfig kmi and then
# saving userprefs was tied to the viewport-nav strip bug. The addon keyconfig
# is rebuilt every session, so register() re-adds whatever the snapshot says
# was applied (otherwise Space → Search silently vanished after a restart
# while the popup still showed step 1 as done).
# ---------------------------------------------------------------------------

_bb_keymap_items = []   # [(km, kmi)] we added, removed on unregister / reset


def _bb_view3d_keymap(create=True):
    kc = getattr(bpy.context.window_manager.keyconfigs, 'addon', None)
    if kc is None:
        return None
    km = kc.keymaps.get('3D View')
    if km is None and create:
        km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
    return km


def _is_spacebar_search(kmi):
    return kmi.type == 'SPACE' and kmi.value == 'PRESS' and kmi.idname == 'wm.search_menu'


def _is_hide_coll_key(kmi):
    '''One of the Shift+number collection keys BB UI's step 1 added before 2026-12-03 (Undo still takes them off).'''
    return (kmi.idname == 'object.hide_collection'
            and kmi.shift and not kmi.ctrl and not kmi.alt)


def _add_spacebar_search():
    '''Space → Search menu in the 3D View. True if we added it.'''
    km = _bb_view3d_keymap()
    if km is None or any(_is_spacebar_search(k) for k in km.keymap_items):
        return False
    kmi = km.keymap_items.new('wm.search_menu', 'SPACE', 'PRESS')
    _bb_keymap_items.append((km, kmi))
    return True


def _remove_kmi(km, kmi):
    '''Remove one keymap item and drop it from our tracked list (so
       unregister never touches a freed item).'''
    _bb_keymap_items[:] = [(k, i) for k, i in _bb_keymap_items if i != kmi]
    km.keymap_items.remove(kmi)


def _restore_bb_keymaps():
    '''Re-add the BB UI keymaps recorded in the snapshot (each session): Space → Search. (An older snapshot's
       Shift+1, 3-9 collection keys are not put back: 1 to 4 are MeshWorks' own keys, Shift+2 Toggle Cutters —
       Ryuu, 2026-12-03.)'''
    snap = _snap_load()
    if snap.get('_bb_keymap_spacebar_addon'):
        _add_spacebar_search()


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class MESHWORKS_OT_qui_apply_defaults(types.Operator):
    '''Blender Bros settings: UI 1.4, 256 undo steps.\nCycles 2560 x 1440'''
    bl_idname = 'meshworks.qui_apply_defaults'
    bl_label = 'Apply Blender Bros UI Settings'

    def execute(self, context):
        prefs = context.preferences
        log = _Log()

        # (each named as Blender's Preferences / Properties name it, to find it there)
        log.group('Interface')
        _set_and_snap('prefs.view.show_splash', False, log, 'Splash Screen')
        _set_and_snap('prefs.view.ui_scale', 1.4, log, 'Resolution Scale')

        # auto-save prefs (name differs by version)
        for p in ('use_preferences_auto_save', 'use_preferences_save'):
            if hasattr(prefs, p):
                try:
                    old = getattr(prefs, p)
                    _snap_add(F'prefs.{p}', old)
                    setattr(prefs, p, False)
                    log.change('Auto-Save Preferences', old, False)
                except Exception:
                    pass
                break

        # Spacebar -> Search, on the ADDON keyconfig (see _add_spacebar_search).
        log.group('Keys')
        try:
            if _add_spacebar_search():
                _snap_add('_bb_keymap_spacebar_addon', True)
                log.add('Space opens Search', names=('Space',))
        except Exception:
            pass

        # Navigation
        log.group('Navigation')
        for path, val, label in [
            ('prefs.inputs.use_rotate_around_active', True, 'Orbit Around Selection'),
            ('prefs.inputs.use_auto_perspective', False, 'Auto Perspective'),
            ('prefs.inputs.use_mouse_depth_navigate', True, 'Auto Depth'),
            ('prefs.inputs.use_zoom_to_mouse', True, 'Zoom to Mouse Position'),
        ]:
            _set_and_snap(path, val, log, label)

        log.group('Editing')
        _set_and_snap('prefs.edit.undo_steps', 256, log, 'Undo Steps')

        # (Preferences > System is left as Blender has it — Cycles Render Devices None, Vulkan, Auto: Ryuu, 2026-12-03,
        # "by default would be just the Vulkan. And then if someone wants to enable OptiX, they can just click on
        # Enable OptiX". Render > Device GPU below falls back to the CPU till a device is picked there or by step 2.)

        # Scene render settings
        log.group('Render')
        _set_and_snap('scene.render.engine', 'CYCLES', log, 'Engine')
        for path, val, label in [
            ('scene.cycles.device', 'GPU', 'Device'),
            ('scene.cycles.preview_samples', 128, 'Viewport Samples'),
            ('scene.cycles.samples', 300, 'Render Samples'),
            ('scene.cycles.use_denoising', True, 'Denoise'),
            ('scene.cycles.max_bounces', 18, 'Total Bounces'),
            ('scene.cycles.diffuse_bounces', 16, 'Diffuse'),
            ('scene.cycles.glossy_bounces', 16, 'Glossy'),
            ('scene.cycles.transmission_bounces', 16, 'Transmission'),
            ('scene.cycles.volume_bounces', 0, 'Volume'),
            ('scene.cycles.transparent_max_bounces', 16, 'Transparent'),
        ]:
            _set_and_snap(path, val, log, label)
        log.group('Output')
        r = bpy.context.scene.render
        res0 = F'{r.resolution_x} x {r.resolution_y}'
        img = r.image_settings
        fmt0 = F'{_text(img.file_format)} {img.color_depth}-bit'
        for path, val, label in [
            ('scene.render.film_transparent', True, 'Film Transparent'),
            ('scene.render.resolution_x', 2560, None),
            ('scene.render.resolution_y', 1440, None),
            ('scene.render.image_settings.file_format', 'TIFF', None),
            ('scene.render.image_settings.color_depth', '16', None),
            ('scene.render.image_settings.compression', 0, None),
            ('scene.render.image_settings.tiff_codec', 'NONE', None),
        ]:
            _set_and_snap(path, val, log, label)
        log.change('Resolution', res0, F'{r.resolution_x} x {r.resolution_y}')
        log.change('File Format', fmt0, F'{_text(img.file_format)} {img.color_depth}-bit')

        # Delete camera + light (snapshot their names so we can note what was removed)
        log.group('Scene')
        removed_objs = []
        for obj in list(bpy.context.scene.objects):
            if obj.type in {'CAMERA', 'LIGHT'}:
                removed_objs.append(obj.name)
                bpy.data.objects.remove(obj, do_unlink=True)
        if removed_objs:
            _snap_add('_removed_objects', removed_objs)
            more = len(removed_objs) - 4
            log.add('deleted ' + ', '.join(removed_objs[:4]) + (F' and {more} more' if more > 0 else ''))

        # the startup cube's material: an Image Texture setup, as Node Wrangler's Ctrl+T makes it
        log.group('Shader Editor')
        try:
            added = _add_texture_setup(bpy.context.scene, log)
            if added:
                snap = _snap_load()
                snap['_texture_nodes'] = (snap.get('_texture_nodes') or []) + added
                _snap_save(snap)
        except Exception as e:
            print(F'MeshWorks: texture nodes skipped: {e}')

        # Viewport overlays — snapshot per-space state
        log.group('3D views')
        viewport_snaps = []
        views = 0
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for space in area.spaces:
                    if space.type != 'VIEW_3D':
                        continue
                    snap = {
                        'screen': screen.name,
                        'show_face_orientation': space.overlay.show_face_orientation,
                        'shading_type': space.shading.type,
                        'show_cavity': space.shading.show_cavity,
                        'cavity_type': space.shading.cavity_type,
                        'clip_start': space.clip_start,
                    }
                    viewport_snaps.append(snap)
                    if not (snap['show_face_orientation'] and snap['shading_type'] == 'SOLID' and snap['show_cavity']
                            and snap['cavity_type'] == 'SCREEN' and abs(snap['clip_start'] - 0.1) < 1e-6):
                        views += 1
                    space.overlay.show_face_orientation = True
                    space.shading.type = 'SOLID'
                    space.shading.show_cavity = True
                    space.shading.cavity_type = 'SCREEN'
                    space.clip_start = 0.1
        if viewport_snaps:
            _snap_add('_viewport_states', viewport_snaps)
        if views:
            log.add('solid with cavity, face orientation on, clip start 0.1 m'
                    + (F' (in {views} 3D views)' if views > 1 else ''),
                    names=('solid', 'cavity', 'face orientation', 'clip start'))

        # Theme sizes
        log.group('Theme')
        try:
            v3d = bpy.context.preferences.themes[0].view_3d
            for name, label in (('vertex_size', 'Vertex Size'), ('facedot_size', 'Face Dot Size'),
                                ('object_origin_size', 'Object Origin Size')):
                path = F'theme.view_3d.{name}'
                owner, a = _resolve(path)
                if owner is not None:
                    try:
                        old = getattr(owner, a)
                        _snap_add(path, old)
                        setattr(owner, a, 7)
                        log.change(label, old, getattr(owner, a))
                    except (AttributeError, TypeError):
                        pass
            try:
                old = v3d.outline_width
                _snap_add('theme.view_3d.outline_width', old)
                v3d.outline_width = 1
                log.change('Outline Width', old, v3d.outline_width)
            except (AttributeError, TypeError):
                pass
        except Exception:
            pass

        # (Node Wrangler is step 4's now, with the extensions; no Shift+number collection keys any more — 1 to 4 are
        # MeshWorks' own and Shift+2 is Toggle Cutters: Ryuu, 2026-12-03, "just go Shift 2 ... which is going to be
        # cutters")

        p = _prefs()
        if p: p.qui_defaults_done = True
        _save_prefs()
        lines = log.marked()
        if lines:
            _report_set('1. Apply Blender Bros UI Settings changed:',
                        lines + [_marked('Undo Blender Bros UI Changes puts these back (deleted objects stay deleted)',
                                         'Undo Blender Bros UI Changes')])
        else:
            _report_set('1. Apply Blender Bros UI Settings: all set already', ['Nothing needed changing'])
        self.report({'INFO'}, 'Blender Bros UI Settings applied (snapshot saved for undo)')
        return {'FINISHED'}


class MESHWORKS_OT_qui_enable_optix(types.Operator):
    '''Cycles renders with OptiX: faster on NVIDIA RTX cards'''
    bl_idname = 'meshworks.qui_enable_optix'
    bl_label = 'Enable OptiX'

    def execute(self, context):
        prefs = context.preferences
        try:
            cp = prefs.addons['cycles'].preferences
            old = cp.compute_device_type
            _snap_add('cycles_prefs.compute_device_type', old)
            cp.compute_device_type = 'CUDA'
            cp.get_devices()
            cp.compute_device_type = 'OPTIX'
            cp.get_devices()
            cards = []
            for d in cp.devices:
                if d.type != 'CPU':
                    d.use = True
                    if d.type == 'OPTIX':
                        cards.append(d.name)
            p = _prefs()
            if p: p.qui_optix_done = True
            _save_prefs()
            log = _Log()
            log.group('Cycles')
            log.change('Render Devices', old, cp.compute_device_type)
            lines = log.marked()
            if cards:
                lines.append('Renders on ' + ', '.join(dict.fromkeys(cards)))
                _report_set('2. Enable OptiX changed:' if log.lines() else '2. Enable OptiX: on already', lines)
            else:
                _report_set('2. Enable OptiX: no OptiX card found',
                            lines + ['OptiX needs an NVIDIA RTX card: Cycles renders on the CPU without one'],
                            icon='ERROR')
            self.report({'INFO'}, 'OptiX enabled')
        except Exception as e:
            _report_set('2. Enable OptiX failed', [str(e), 'OptiX needs an NVIDIA card'], icon='ERROR')
            self.report({'WARNING'}, F'OptiX failed: {e}')
        return {'FINISHED'}


class MESHWORKS_OT_qui_apply_colors(types.Operator):
    '''Blender Bros theme colors: selection in cyan #A3F9FF'''
    bl_idname = 'meshworks.qui_apply_colors'
    bl_label = 'Apply Blender Bros UI Colors'

    def execute(self, context):
        log = _Log()
        log.group('Theme')
        _apply_accent_color(log)
        p = _prefs()
        if p:
            p.qui_colors_done = True
            p.qui_colors_black_verts = True   # (this step sets them black itself now)
        _save_prefs()
        lines = log.marked()
        if lines:
            _report_set('3. Apply Blender Bros UI Colors changed:',
                        lines + [_marked('Undo Blender Bros UI Changes puts these back', 'Undo Blender Bros UI Changes')])
        else:
            _report_set('3. Apply Blender Bros UI Colors: all set already', ['Nothing needed changing'])
        self.report({'INFO'}, 'Blender Bros UI Colors applied')
        return {'FINISHED'}


class MESHWORKS_OT_qui_open_extensions(types.Operator):
    '''Open Extensions to install the add-ons below.\nNode Wrangler comes with Blender: this turns it on'''
    bl_idname = 'meshworks.qui_open_extensions'
    bl_label = 'Install Extensions'

    def execute(self, context):
        lines = []
        try:
            if not context.preferences.system.use_online_access:
                context.preferences.system.use_online_access = True
                lines.append(_marked('Allow Online Access on', 'Allow Online Access'))   # (Preferences > System's name)
        except Exception:
            pass
        # Node Wrangler: with the extensions, the last step (Ryuu, 2026-12-03: "enable Node Wrangler with the last
        # option"); it's in Blender already, so it's turned on here, not installed. Undo leaves it on, as before. The
        # box lists it last with the others, on already or not (_box_names; Ryuu, 12-03: "where is node wrangler",
        # then "just run it as the other 5 dot aname and that it")
        try:
            if _NODE_WRANGLER not in context.preferences.addons:
                if _enable_extension(_NODE_WRANGLER):
                    _snap_add('_enabled_node_wrangler', True)
                else:
                    print('MeshWorks: Node Wrangler could not be turned on')
        except Exception as e:
            print(F'MeshWorks: Node Wrangler not turned on: {e}')
        try:
            bpy.ops.screen.userpref_show('INVOKE_DEFAULT')
            def _switch_section():
                try:
                    bpy.context.preferences.active_section = 'EXTENSIONS'
                except Exception:
                    pass
                return None
            bpy.app.timers.register(_switch_section, first_interval=0.1)
            p = _prefs()
            if p: p.qui_extensions_done = True
            _report_set('4. Install Extensions',
                        lines + [_marked('Preferences > Extensions opened: install these', 'Preferences > Extensions')]
                        + [_marked(n, n, sub=True) for n in _box_names()])
        except Exception as e:
            _report_set('4. Install Extensions: Preferences did not open', [str(e)], icon='ERROR')
            self.report({'WARNING'}, F'Could not open Preferences: {e}')
        _save_prefs()
        return {'FINISHED'}


class MESHWORKS_OT_qui_save_startup(types.Operator):
    '''Save this file as Blender's startup file'''
    bl_idname = 'meshworks.qui_save_startup'
    bl_label = 'Save Startup File'

    def execute(self, context):
        try:
            bpy.ops.wm.save_homefile()
            p = _prefs()
            if p: p.qui_startup_done = True
            _save_prefs()
            _report_set('Save Startup File: saved', [_marked('Blender and File > New > General open like this file now: '
                                                             'its objects, its 3D views and its render settings',
                                                             'File > New > General')])
            self.report({'INFO'}, 'Startup file saved')
        except Exception as e:
            _report_set('Save Startup File failed', [str(e)], icon='ERROR')
            self.report({'WARNING'}, F'Save failed: {e}')
        return {'FINISHED'}


# what Undo BB UI Changes names for each snapshot entry it puts back (the popup's box)
_UNDO_NAMES = {
    'prefs.view.show_splash': 'Splash Screen', 'prefs.view.ui_scale': 'Resolution Scale',
    'prefs.use_preferences_auto_save': 'Auto-Save Preferences', 'prefs.use_preferences_save': 'Auto-Save Preferences',
    '_bb_keymap_spacebar_addon': 'Space opens Search',
    'prefs.inputs.use_rotate_around_active': 'navigation', 'prefs.inputs.use_auto_perspective': 'navigation',
    'prefs.inputs.use_mouse_depth_navigate': 'navigation', 'prefs.inputs.use_zoom_to_mouse': 'navigation',
    'prefs.edit.undo_steps': 'Undo Steps', 'cycles_prefs.compute_device_type': 'Render Devices',
    'cycles_prefs._devices_use': 'GPU devices', '_viewport_states': '3D view shading',
    '_texture_nodes': 'texture nodes',
}
_UNDO_KEYS = {'Space opens Search': 'Space'}   # a name's blue part in the panel when it isn't the whole name


def _undo_name(path):
    if path in _UNDO_NAMES:
        return _UNDO_NAMES[path]
    if path.startswith('scene.'):
        return 'render settings'
    if path.startswith('theme.view_3d.') and path.endswith(('_size', '_width')):
        return 'theme sizes'
    if path.startswith('theme.'):
        return 'theme colors'
    return None


class MESHWORKS_OT_qui_reset_all(types.Operator):
    '''Put back what UI Works changed.\nDeleted cameras and lights stay gone'''
    bl_idname = 'meshworks.qui_reset_all'
    bl_label = 'Undo Blender Bros UI Changes'
    bl_options = {'REGISTER'}

    def execute(self, context):
        snap = _snap_load()
        if not snap:
            _report_set('Undo Blender Bros UI Changes: nothing to undo', ['No UI Works step has changed anything yet'],
                        icon='INFO')
            self.report({'WARNING'}, 'Nothing to undo: no snapshot found')
            return {'CANCELLED'}
        names = list(dict.fromkeys(n for n in (_undo_name(k) for k in snap) if n))
        gone = snap.get('_removed_objects') or []

        restored = 0
        for path, value in snap.items():
            # Special-case entries that aren't plain path-restores
            if path == '_viewport_states':
                for s in value:
                    screen = bpy.data.screens.get(s.get('screen', ''))
                    if screen is None:
                        continue
                    for area in screen.areas:
                        if area.type != 'VIEW_3D':
                            continue
                        for space in area.spaces:
                            if space.type != 'VIEW_3D':
                                continue
                            try:
                                space.overlay.show_face_orientation = s['show_face_orientation']
                                space.shading.type = s['shading_type']
                                space.shading.show_cavity = s['show_cavity']
                                space.shading.cavity_type = s['cavity_type']
                                space.clip_start = s['clip_start']
                            except Exception:
                                pass
                restored += 1
                continue
            if path == 'cycles_prefs._devices_use':
                try:
                    cp = context.preferences.addons['cycles'].preferences
                    for d in cp.devices:
                        if d.name in value:
                            d.use = value[d.name]
                    restored += 1
                except Exception:
                    pass
                continue
            if path == '_removed_objects':
                # Can't restore deleted objects — just note
                continue
            if path == '_enabled_node_wrangler':
                # Leave Node Wrangler enabled (user may rely on it)
                continue
            if path.startswith('_bb_keymap_hide_coll_'):
                # an older step 1's Shift+1, 3-9: not added since 2026-12-03, so not named or counted — any still in
                # the keymap (an older version's this session) come off
                cfg_name = path[len('_bb_keymap_hide_coll_'):]
                try:
                    wm = bpy.context.window_manager
                    kc = getattr(wm.keyconfigs, cfg_name, None)
                    if kc:
                        km = kc.keymaps.get('3D View')
                        if km:
                            targets = {(a['key'], a['collection_index']) for a in value}
                            for kmi in list(km.keymap_items):
                                if _is_hide_coll_key(kmi) and (
                                        kmi.type, getattr(kmi.properties, 'collection_index', None)
                                        ) in targets:
                                    _remove_kmi(km, kmi)
                except Exception:
                    pass
                continue
            if path == '_texture_nodes':
                if _remove_texture_setup(value):
                    restored += 1
                continue
            if path == '_bb_keymap_spacebar_addon':
                try:
                    vkm = _bb_view3d_keymap(create=False)
                    if vkm is not None:
                        for kmi in list(vkm.keymap_items):
                            if _is_spacebar_search(kmi):
                                _remove_kmi(vkm, kmi)
                    restored += 1
                except Exception:
                    pass
                continue

            _restore_value(path, value)
            restored += 1

        # Clear snapshot + done flags on the addon prefs
        p = _prefs()
        if p:
            p.qui_snapshot = ''
            p.qui_defaults_done = False
            p.qui_optix_done = False
            p.qui_colors_done = False
            p.qui_extensions_done = False
            p.qui_startup_done = False
        _save_prefs()

        lines = []
        if names:   # (each name blue in the panel: Space alone of Space opens Search; the line's title blue too)
            runs = [('Put back', True), (': ', False)]
            for i, n in enumerate(names):
                runs += ([(', ', False)] if i else []) + _split_names(n, (_UNDO_KEYS.get(n, n),))
            lines.append(_Marked(runs))
        if gone:
            more = len(gone) - 4
            lines.append(_marked('Still deleted: ' + ', '.join(gone[:4]) + (F' and {more} more' if more > 0 else ''),
                                 'Still deleted'))
        _report_set(F'Undo Blender Bros UI Changes put back {restored} settings', lines)
        self.report({'INFO'}, F'Restored {restored} settings from snapshot')
        return {'FINISHED'}


# the box before any click: this heading and the list, a dot and a name each — Node Wrangler too, last (Ryuu,
# 2026-12-03: "just run it as the other 5 dot aname and that it", "make it uniform", "and top is extensions & addons:",
# "and thats it wtf is a store man")
_EXT_TITLE = 'Extensions & Add-ons:'
_NW_NAME = 'Node Wrangler'


def _box_names():
    '''The box's list, before a click and after step 4: the extensions step 4 asks for, then Node Wrangler (it comes
       with Blender: step 4 turns it on).'''
    return tuple(_extension_names()) + (_NW_NAME,)


def _box_lines():
    '''The popup box's lines as (text, icon): the last click's report, each
       line wrapped to the box (a bullet, its run-on indented), or before any
       click the extensions and add-ons (_box_names).'''
    if not _report:
        return [(_EXT_TITLE, 'NONE')] + [('  • ' + n, 'NONE') for n in _box_names()]
    out = [(_report.get('title', ''), _report.get('icon', 'INFO'))]
    for line in _report.get('lines', ()):
        sub = isinstance(line, tuple)
        text = line[1] if sub else line
        first, rest = ('        ', '        ') if sub else ('  • ', '     ')
        for i, piece in enumerate(textwrap.wrap(text, _WRAP - len(first)) or ['']):
            out.append(((first if i == 0 else rest) + piece, 'NONE'))
    return out


# ---------------------------------------------------------------------------
# The panel: Q > UI Works over a 3D view, drawn in the viewport as Blender's popup draws it — its theme's colours, its
# buttons (blue once done), their icons, its box — with only the box's words drawn the way the H list's are (Ryuu,
# 2026-12-03: the popup's font "smaller ... the same as the H menu", the names and keys "in the same blue that we have
# a H menu"; then, of a first panel drawn all like the H list, "revert those buttons man the blue one those were good,
# can make them smaller", "i said only the text that describes shit"). Blender's own popup can't colour or size its
# text, so the panel is drawn. Blender's popup (MESHWORKS_OT_quick_ui.draw) is still what opens anywhere else.
# Dragged by anything but its buttons it moves, and it opens where it was dropped from then on, after a restart too
# (Ryuu, 2026-12-03: "can i move that window mate, can you unlock it perma"; _panel_spot).
# ---------------------------------------------------------------------------

_PANEL_TITLE = 'UI Works'
_ROWS = (   # (operator, name, its done flag on the add-on preferences): the four steps, top to bottom
    ('meshworks.qui_apply_defaults', '1. Apply Blender Bros UI Settings', 'qui_defaults_done'),
    ('meshworks.qui_enable_optix', '2. Enable OptiX  (NVIDIA)', 'qui_optix_done'),
    ('meshworks.qui_apply_colors', '3. Apply Blender Bros UI Colors', 'qui_colors_done'),
    ('meshworks.qui_open_extensions', '4. Install Extensions', 'qui_extensions_done'),
)
_SAVE_ROW = ('meshworks.qui_save_startup', 'Save Startup File', 'qui_startup_done')
_UNDO_OP, _UNDO_TEXT, _UNDO_NONE = 'meshworks.qui_reset_all', 'Undo Blender Bros UI Changes', 'Nothing to Undo'
_FLAGS = tuple(r[2] for r in _ROWS) + (_SAVE_ROW[2],)
# the popup's measures in Blender's widget units (20 px at x1, grown with its Resolution Scale): its edge, the title's
# row, the gap between two buttons, a separator, the buttons' heights — the steps 1.3 (the popup's 1.5), Save Startup
# File 1.15 (1.3), Undo 1.1 (1.2): a little smaller, his "can make them smaller" — an icon, the room it takes at a
# button's left (the name centred in the rest), the title's name in from the panel's edge; width: the popup's 380 px
# at x1 (invoke_popup's), grown with the Resolution Scale as Blender grows it
_UI = dict(pad=0.3, title=1.0, gap=0.27, sep=0.8, step=1.3, save=1.15, undo=1.1, icon=0.8, icon_room=1.0,
           title_text=1.4, width=380)
_BUTTON_H = {0: 'step', 1: 'save', 2: 'undo'}   # (a row's group: its height in _UI)
# the box's words at the H list's size (16 px at x1, grown with the HUD Size as the H list's are: ot._hud_room): the
# box's pad round them, the gaps between their lines and paragraphs, the room its lines need (406 px: the width he
# saw and liked on 12-03, when the box still had a "Node Wrangler comes with Blender: step 4 turns it on" line), the
# view's margin
_PX = dict(box_pad=10, line_gap=3, para_gap=5, text_w=406, margin=8)
# Blender 5.3's own theme (Menu Back, Tool, Box, State's Error and the menu shadow), when the theme can't be read
_THEME = dict(back=(0.094, 0.094, 0.094, 1.0), back_line=(0.141, 0.141, 0.141, 1.0), label=(0.6, 0.6, 0.6, 1.0),
              back_round=0.4, inner=(0.329, 0.329, 0.329, 1.0), inner_sel=(0.278, 0.447, 0.702, 1.0),
              line=(0.239, 0.239, 0.239, 1.0), line_sel=(0.239, 0.239, 0.239, 1.0), text=(0.902, 0.902, 0.902, 1.0),
              text_sel=(1.0, 1.0, 1.0, 1.0), round=0.4, box=(0.114, 0.114, 0.114, 0.502),
              box_line=(0.239, 0.239, 0.239, 1.0), box_round=0.4, alert=(0.902, 0.0, 0.0, 0.6), shadow_fac=0.2,
              shadow_w=6.0)
_PASS_TYPES = frozenset({'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE', 'WHEELOUTMOUSE', 'MOUSESMARTZOOM'})
_MOVE_TYPES = frozenset({'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'})
_INPUT_VALUES = frozenset({'PRESS', 'RELEASE', 'CLICK', 'DOUBLE_CLICK', 'CLICK_DRAG'})
_PANEL = {'gen': 0}   # the open panel: gen (one more each opening), region (its pointer), anchor, spot, place, hover,
                      # lay, key; while it's dragged drag (the grab: the mouse less its top left), drag_at, drag_from,
                      # moved
_HANDLE = []          # its draw handler while it's open
# where the panel was last dropped (Ryuu, 2026-12-03: "can i move that window mate, can you unlock it perma"): kept in
# meshworks_ui.json as the key panels' H is (_ui_state_path: it holds with Auto-Save Preferences off and saves nothing
# else), read once: 'spot' None (never moved: it opens at the mouse) or {'x': ['L' or 'R', gap], 'y': ['T' or 'B', gap]}
_PANEL_SPOT = {}
_DRAW_ERR = [None]    # the last draw error printed (each new one once)


def _hud():
    '''The H list's text size, room (its gaps and pads, x1 at 16 px) and colours: (size, k, key, text, title, dim).'''
    from . import ot
    size = ot._hud_base_font_size()
    return size, ot._hud_room(size), ot._HUD_KEY, ot._HUD_TEXT, ot._HUD_TITLE, ot._HUD_DIM


def _ui_unit():
    '''Blender's own UI size as its widgets have it: (scale — its Resolution Scale with the screen's DPI —, the widget
       unit in pixels, 20 at x1, the label text in pixels, 11 at x1, a line's width in pixels). A background Blender
       has no window (its scale 0): the Resolution Scale.'''
    try:
        prefs = bpy.context.preferences
        sf = float(prefs.system.ui_scale) or float(prefs.view.ui_scale) or 1.0
        px = float(prefs.system.pixel_size) or 1.0
        pts = float(prefs.ui_styles[0].widget.points) or 11.0
    except Exception:
        sf, px, pts = 1.0, 1.0, 11.0
    return sf, round(18.0 * sf) + 2.0 * px, pts * sf, px


_THEME_FROM = (   # (its key in _THEME, the theme's widget colours or None for User Interface's own, the property)
    ('back', 'wcol_menu_back', 'inner'), ('back_line', 'wcol_menu_back', 'outline'), ('label', 'wcol_menu_back', 'text'),
    ('back_round', 'wcol_menu_back', 'roundness'), ('inner', 'wcol_tool', 'inner'),
    ('inner_sel', 'wcol_tool', 'inner_sel'), ('line', 'wcol_tool', 'outline'), ('line_sel', 'wcol_tool', 'outline_sel'),
    ('text', 'wcol_tool', 'text'), ('text_sel', 'wcol_tool', 'text_sel'), ('round', 'wcol_tool', 'roundness'),
    ('box', 'wcol_box', 'inner'), ('box_line', 'wcol_box', 'outline'), ('box_round', 'wcol_box', 'roundness'),
    ('alert', 'wcol_state', 'error'), ('shadow_fac', None, 'menu_shadow_fac'), ('shadow_w', None, 'menu_shadow_width'))


def _theme():
    '''The colours and roundness Blender draws its popup, buttons and boxes with — its theme's Menu Back, Tool, Box,
       State's Error and menu shadow — as _THEME has them (RGBA). One this Blender's theme doesn't have stays as
       _THEME has it (a selected Tool outline with none of its own: the Tool outline).'''
    out = dict(_THEME)
    try:
        ui = bpy.context.preferences.themes[0].user_interface
    except Exception:
        return out
    for key, group, prop in _THEME_FROM:
        try:
            v = getattr(getattr(ui, group) if group else ui, prop)
            if isinstance(out[key], tuple):
                v = tuple(float(x) for x in v)
                out[key] = v if len(v) == 4 else v + (1.0,)
            else:
                out[key] = float(v)
        except Exception:
            if key == 'line_sel':
                out[key] = out['line']
    return out


def _mix(a, b, f):
    '''a's colour f of the way to b's, a's alpha kept.'''
    return tuple(a[i] + (b[i] - a[i]) * f for i in range(3)) + (a[3],)


def _hsl(c, s_fac, l_fac):
    '''c with its saturation and lightness scaled (Blender's color_mul_hsl_v3), its alpha kept.'''
    import colorsys
    h, lt, s = colorsys.rgb_to_hls(*c[:3])
    return colorsys.hls_to_rgb(h, min(1.0, lt * l_fac), min(1.0, s * s_fac)) + (c[3],)


def _button_colors(th, row, lit):
    '''A button's fill, outline and text as Blender draws them: done (depressed) its theme's blue, else its grey; Undo
       with something to undo (alert) its fill and outline mixed with the theme's error red as far as its alpha says;
       the mouse over it lighter (widget_active_color); Nothing to Undo (off) at half alpha.'''
    done = row['marker'] == 'done'
    fill, line = (th['inner_sel'], th['line_sel']) if done else (th['inner'], th['line'])
    text = th['text_sel'] if done else th['text']
    if row['marker'] == 'undo' and row['on']:
        a = th['alert'][3]
        fill, line = _mix(fill, th['alert'], a), _mix(line, th['alert'], a)
    if lit and row['on']:
        dark = sum(text[:3]) > sum(fill[:3])
        fill = _hsl(fill, 1.15, 1.2 if dark else 1.1)
        line = _hsl(line, 1.15, 1.15)
        text = _hsl(text, 1.15, 1.25 if dark else 0.8)
    if not row['on']:
        fill, line, text = [c[:3] + (c[3] * 0.5,) for c in (fill, line, text)]
    return fill, line, text


def _tw(text):
    '''text's width in pixels at blf font 0's size, its spaces too (measured with a bar after it, the bar taken off).'''
    import blf
    return blf.dimensions(0, text + '|')[0] - blf.dimensions(0, '|')[0] if text else 0.0


def _box_runs():
    '''The box as the panel draws it: [(kind, runs)] — kind 'title' (the report's title or the extensions heading),
       'bullet' (a line), 'sub' (an item under the line before) or 'note' (a line with no bullet); runs
       [(text, is_name)], the names blue. The same words as _box_lines.'''
    if not _report:
        return [('title', [(_EXT_TITLE, False)])] + [('bullet', [(n, True)]) for n in _box_names()]
    runs = _report.get('runs') or []
    out = [('title', [(_report.get('title', ''), False)])]
    for i, line in enumerate(_report.get('lines', ())):
        sub = isinstance(line, tuple)
        plain = line[1] if sub else line
        mine = runs[i] if i < len(runs) and ''.join(t for t, _k in runs[i]) == plain else [(plain, False)]
        out.append(('sub' if sub else 'bullet', mine))
    return out


def _words(runs):
    '''Runs as the words a line breaks between: [(gap, parts)] — gap the spaces before the word, parts its
       [(text, is_name)] (a word can change colour part way: "Space," the key blue, the comma white).'''
    words, gap, cur = [], '', []
    for text, name in runs:
        for piece in re.split(r'( +)', text):
            if not piece:
                continue
            if piece[0] == ' ':
                if cur:
                    words.append((gap, cur))
                    cur, gap = [], ''
                gap += piece
            else:
                cur.append((piece, name))
    if cur:
        words.append((gap, cur))
    return words


def _wrap_runs(runs, width, indent=0.0):
    '''Runs wrapped to width pixels at blf's size: a list per line of (x, text, is_name), x from the line's left; the
       lines after the first start at indent. A word longer than a line is cut where it fills it.'''
    lines, cur, x = [], [], 0.0

    def new_line():
        nonlocal cur, x
        lines.append(cur)
        cur, x = [], indent

    for gap, parts in _words(runs):
        ww = _tw(''.join(t for t, _n in parts))
        if cur:
            gw = _tw(gap)
            if x + gw + ww <= width:
                # (a gap between two names is a name's: "Splash Screen" one run; else a plain word's)
                cur.append((gap, cur[-1][1] and parts[0][1]))
                x += gw
            else:
                new_line()
        if x + ww <= width:
            cur += parts
            x += ww
            continue
        for t, name in parts:   # (longer than a line: cut by characters)
            for ch in t:
                cw = _tw(ch)
                if cur and x + cw > width:
                    new_line()
                cur.append((ch, name))
                x += cw
    lines.append(cur)
    out = []
    for i, line in enumerate(lines):
        segs, pen = [], (indent if i else 0.0)
        for t, name in _join_runs(line):
            segs.append((pen, t, name))
            pen += _tw(t)
        out.append(segs)
    return out


def _panel_rows(p):
    '''The panel's buttons, top to bottom: (operator, name, marker, clickable, group) — marker its icon, as the popup's:
       'done' (a tick, the button blue), 'todo' (play), 'save' (Save Startup File's floppy disk) or 'undo' (an arrow
       looping back); group 0 the steps, 1 Save Startup File, 2 Undo. Undo reads Nothing to Undo, greyed and not
       clickable, till a step has changed something (a snapshot); then it's red, the popup's alert row.'''
    rows = [(op, name, 'done' if getattr(p, flag, False) else 'todo', True, 0) for op, name, flag in _ROWS]
    op, name, flag = _SAVE_ROW
    rows.append((op, name, 'done' if getattr(p, flag, False) else 'save', True, 1))
    snap = bool(getattr(p, 'qui_snapshot', ''))
    rows.append((_UNDO_OP, _UNDO_TEXT if snap else _UNDO_NONE, 'undo', snap, 2))
    return rows


def _free_box(region, area):
    '''The part of the region no header, toolbar, sidebar or asset shelf lies over (with Region Overlap they lie over
       the viewport): (left, bottom, right, top) in region pixels.'''
    left, bottom, right, top = 0, 0, region.width, region.height
    for r in (getattr(area, 'regions', None) or ()):
        if r.type == 'WINDOW' or r.width <= 1 or r.height <= 1:
            continue
        if (r.x >= region.x + region.width or r.x + r.width <= region.x
                or r.y >= region.y + region.height or r.y + r.height <= region.y):
            continue
        al = getattr(r, 'alignment', '')
        if al == 'TOP':
            top = min(top, r.y - region.y)
        elif al == 'BOTTOM':
            bottom = max(bottom, r.y + r.height - region.y)
        elif al == 'LEFT':
            left = max(left, r.x + r.width - region.x)
        elif al == 'RIGHT':
            right = min(right, r.x - region.x)
    return left, bottom, right, top


def _panel_layout(region, area=None, anchor=(0, 0), place=None, spot=None):
    '''The panel in region pixels: a dict of
         size, k       the box's text size (blf font 0) and room: the H list's at the HUD Size
         font, unit    the buttons' and the title's text size and Blender's widget unit (its Resolution Scale);
                       lw a line's width, cap a capital's height at font
         rect, place   (x0, y0, x1, y1) and its top left
         title, gear   the title's baseline start and its icon's middle; icon an icon's size
         rows          [{op, name, marker, on, group, rect, text (its name's baseline start: centred in the button
                       right of its icon), mark (its icon's middle)}]
         box           the box's rect (between the steps and Save Startup File); info [(x, baseline, text, is_name)]
                       its words, line_h their line's height
       It opens the way a popup does, its title row's middle at anchor (the mouse) and centred on it — or at spot,
       where it was last dropped (_panel_spot), or with its top left at place — kept inside the free part of the
       region (_free_box); too tall for it, the box is laid out wider.'''
    import blf
    size, k = _hud()[:2]
    sf, unit, font, lw = _ui_unit()
    u = {n: v * unit for n, v in _UI.items() if n != 'width'}
    px = {n: round(v * k) for n, v in _PX.items()}
    pad, margin, gap, sep = round(u['pad']), px['margin'], round(u['gap']), round(u['sep'])
    title_h = round(u['title'])
    box_pad = max(px['box_pad'], round(0.4 * unit))
    fl, fb, fr, ft = _free_box(region, area)
    free_w, free_h = max(1, fr - fl - 2 * margin), max(1, ft - fb - 2 * margin)
    rows = _panel_rows(_prefs())
    paras = _box_runs()
    blf.size(0, font)
    cap = blf.dimensions(0, 'H')[1]
    names_w = max(_tw(r[1]) for r in rows) + u['icon_room'] + unit
    blf.size(0, size)   # (the box's words are measured at the H list's size from here on)
    h0g = blf.dimensions(0, '0g')[1]
    line_h = max(h0g, size)
    desc = max(0.0, h0g - blf.dimensions(0, '0')[1])
    bw = _tw('•  ')   # (a bullet's text starts this far in)
    heights = [round(u[_BUTTON_H[r[4]]]) for r in rows]
    n_steps = sum(1 for r in rows if r[4] == 0)
    fixed = 2 * pad + title_h + 4 * sep + sum(heights) + gap * (n_steps - 1)   # (its height but the box's)

    def info(tw):
        items, y = [], 0.0   # (y: down from the box's text top)
        for i, (kind, runs) in enumerate(paras):
            if i:
                y += px['line_gap'] + px['para_gap']
            first, rest, dot = {'title': (0.0, bw, None), 'note': (0.0, bw, None), 'bullet': (bw, bw, 0.0),
                                'sub': (2 * bw, 2 * bw, bw)}[kind]
            for j, segs in enumerate(_wrap_runs(runs, tw - first, rest - first)):
                if j:
                    y += px['line_gap']
                base = y + line_h - desc
                if j == 0 and dot is not None:
                    items.append((dot, base, '•', False))
                items += [(first + x, base, t, name) for x, t, name in segs]
                y += line_h
        return items, y

    cw = base = max(1, min(max(round(_UI['width'] * sf), px['text_w'] + 2 * box_pad, round(names_w)),
                           free_w - 2 * pad))   # (the width inside the panel's edge)
    items, info_h = info(cw - 2 * box_pad)
    total = fixed + 2 * box_pad + round(info_h)
    for f in (1.5, 2.0, 2.5):   # (too tall for the view: wider, so the box takes fewer lines)
        wider = min(round(base * f), free_w - 2 * pad)
        if total <= free_h or wider <= cw:
            continue
        cw = wider
        items, info_h = info(cw - 2 * box_pad)
        total = fixed + 2 * box_pad + round(info_h)
    width = cw + 2 * pad
    if place is None and spot:   # (where it was last dropped: its gaps to the free view's nearer edges)
        (ex, gx), (ey, gy) = spot['x'], spot['y']
        x0 = fl + gx if ex == 'L' else fr - gx - width
        top = ft - gy if ey == 'T' else fb + gy + total
    elif place is None:
        x0, top = anchor[0] - width / 2.0, anchor[1] + pad + title_h / 2.0
    else:
        x0, top = place
    x0 = round(max(fl + margin, min(x0, fr - margin - width)))
    top = min(top, ft - margin)
    if top - total < fb + margin:
        top = min(fb + margin + total, ft - margin)
    top = round(top)
    x1, y0 = x0 + width, top - total
    mid = top - pad - title_h / 2.0
    gear = (x0 + pad + unit / 2.0, mid)
    title = (x0 + pad + round(u['title_text']), round(mid - cap / 2.0))
    bx0, bx1 = x0 + pad, x1 - pad
    out_rows, box, y = [], None, top - pad - title_h - sep
    blf.size(0, font)
    for i, ((op, name, marker, on, group), h) in enumerate(zip(rows, heights)):
        if i and group != rows[i - 1][4]:
            y -= sep
            if rows[i - 1][4] == 0:   # (the box: between the steps and Save Startup File, a separator either side)
                bh = 2 * box_pad + round(info_h)
                box = (bx0, y - bh, bx1, y)
                y -= bh + sep
        elif i:
            y -= gap
        r = (bx0, y - h, bx1, y)
        room = u['icon_room']
        out_rows.append(dict(op=op, name=name, marker=marker, on=on, group=group, rect=r,
                             text=(round(r[0] + room + (r[2] - r[0] - room - _tw(name)) / 2.0),
                                   round(r[1] + (h - cap) / 2.0)),
                             mark=(r[0] + 0.62 * unit, r[1] + h / 2.0)))
        y -= h
    blf.size(0, size)
    info_out = []
    if box is not None:
        info_out = [(round(box[0] + box_pad + x), round(box[3] - box_pad - dy), t, name) for x, dy, t, name in items]
    return dict(size=size, k=k, sf=sf, font=font, unit=unit, lw=lw, cap=cap, rect=(x0, y0, x1, top), place=(x0, top),
                title=title, gear=gear, icon=round(u['icon']), rows=out_rows, box=box, line_h=line_h, info=info_out)


def _panel_hit(lay, x, y):
    '''What is at (x, y) in region pixels: a clickable row's operator, 'panel' elsewhere on the panel, None off it.'''
    if not lay:
        return None
    x0, y0, x1, y1 = lay['rect']
    if not (x0 <= x < x1 and y0 <= y < y1):
        return None
    for row in lay['rows']:
        rx0, ry0, rx1, ry1 = row['rect']
        if row['on'] and rx0 <= x < rx1 and ry0 <= y < ry1:
            return row['op']
    return 'panel'


def _panel_current(region, area):
    '''The open panel's layout in region, laid out again only when something it shows has changed.'''
    p = _prefs()
    key = (region.width, region.height, _free_box(region, area), _hud()[0], _ui_unit(),
           tuple(bool(getattr(p, f, False)) for f in _FLAGS), bool(getattr(p, 'qui_snapshot', '')),
           _report.get('title'), repr(_report.get('lines')))
    lay = _PANEL.get('lay')
    if lay is None or _PANEL.get('key') != key:
        # (it stays where it is while the box changes: moved up only when a longer box would go off the view, never
        # back down — its rows don't jump under the mouse)
        lay = _panel_layout(region, area, _PANEL.get('anchor', (0, 0)), _PANEL.get('place'), _PANEL.get('spot'))
        _PANEL.update(key=key, lay=lay, place=lay['place'])
    return lay


def _panel_region():
    '''The open panel's (area, region), found again by the region's pointer (a Region isn't kept between events);
       (None, None) when it isn't open or its view has gone.'''
    ptr = _PANEL.get('region')
    if not ptr:
        return None, None
    try:
        for win in bpy.context.window_manager.windows:
            for a in win.screen.areas:
                if a.type != 'VIEW_3D':
                    continue
                for r in a.regions:
                    if r.type == 'WINDOW' and r.as_pointer() == ptr:
                        return a, r
    except Exception:
        pass
    return None, None


def _panel_hover(lay, x, y):
    '''The row under (x, y) lights up; True when that changed (the view wants a redraw).'''
    hit = _panel_hit(lay, x, y)
    hover = None if hit in (None, 'panel') else hit
    if hover == _PANEL.get('hover'):
        return False
    _PANEL['hover'] = hover
    return True


def _panel_open(area, region, x, y):
    '''Show the panel in region (a 3D view's viewport), its title at (x, y) in region pixels — or where it was last
       dropped, once it has been dragged.'''
    _panel_close(redraw=False)
    _PANEL['gen'] += 1
    _PANEL.update(region=region.as_pointer(), anchor=(x, y), spot=_panel_spot_load(), place=None, key=None, lay=None,
                  hover=None)
    _HANDLE.append(bpy.types.SpaceView3D.draw_handler_add(_panel_draw_cb, (), 'WINDOW', 'POST_PIXEL'))
    _panel_hover(_panel_current(region, area), x, y)
    region.tag_redraw()


def _panel_close(redraw=True):
    '''Take the panel away: its draw handler off, its view redrawn.'''
    region = _panel_region()[1] if redraw else None
    if _PANEL.get('moved'):   # (closed while it was dragged: the move cursor goes)
        _drag_cursor(getattr(bpy.context, 'window', None), False)
    while _HANDLE:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_HANDLE.pop(), 'WINDOW')
        except Exception:   # (gone already)
            pass
    gen = _PANEL.get('gen', 0)
    _PANEL.clear()
    _PANEL['gen'] = gen
    if region is not None:
        try:
            region.tag_redraw()
        except Exception:
            pass


def _panel_click(op):
    '''Run a row's step as its button in the popup does; one that fails says so in the box.'''
    mod, _dot, name = op.partition('.')
    try:
        getattr(getattr(bpy.ops, mod), name)()
    except Exception as e:
        label = next((r[1] for r in _ROWS + (_SAVE_ROW,) if r[0] == op), _UNDO_TEXT)
        print(F'MeshWorks: UI Works {label} failed: {e}')
        _report_set(F'{label} failed', [str(e)], icon='ERROR')


def _spot_ok(spot):
    '''A kept spot as _panel_layout takes it — {'x': ['L' or 'R', gap], 'y': ['T' or 'B', gap]} — or None.'''
    try:
        (ex, gx), (ey, gy) = spot['x'], spot['y']
        if ex in ('L', 'R') and ey in ('T', 'B'):
            return {'x': [ex, float(gx)], 'y': [ey, float(gy)]}
    except Exception:
        pass
    return None


def _panel_spot_load():
    '''Where the panel was last dropped; None till it's first dragged (it opens at the mouse).'''
    if 'spot' not in _PANEL_SPOT:
        spot = None
        try:
            with open(_ui_state_path(), encoding='utf-8') as fh:
                spot = _spot_ok(json.load(fh).get('ui_works_spot'))
        except Exception:
            pass
        _PANEL_SPOT['spot'] = spot
    return _PANEL_SPOT['spot']


def _panel_spot_keep(spot):
    '''Open the panel at spot from now on, after a restart too (the file's other settings kept as they are).'''
    _PANEL_SPOT['spot'] = spot
    try:
        path = _ui_state_path()
        try:
            with open(path, encoding='utf-8') as fh:
                data = json.load(fh)
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        data['ui_works_spot'] = spot
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
    except Exception as e:
        print(F'MeshWorks: UI Works panel spot not kept: {e}')


def _panel_spot(lay, region, area):
    '''The panel's spot as kept: its gap to the free view's nearer edge left or right, and top or bottom — left in a
       corner, it opens in that corner in a view of any size.'''
    fl, fb, fr, ft = _free_box(region, area)
    x0, y0, x1, y1 = lay['rect']
    gx = ('L', x0 - fl) if x0 - fl <= fr - x1 else ('R', fr - x1)
    gy = ('T', ft - y1) if ft - y1 <= y0 - fb else ('B', y0 - fb)
    return {'x': [gx[0], float(gx[1])], 'y': [gy[0], float(gy[1])]}


def _drag_cursor(window, on):
    '''Blender's move cursor while the panel is dragged (none in a background Blender).'''
    if window is None or bpy.app.background:
        return
    try:
        if on:
            window.cursor_modal_set('SCROLL_XY')
        else:
            window.cursor_modal_restore()
    except Exception:
        pass


def _panel_drag_start(lay, x, y):
    '''A press on the panel off its buttons: it may be a drag (the panel follows once the mouse has gone past
       Blender's drag threshold, so a click never moves it).'''
    _PANEL.update(drag=(x - lay['place'][0], y - lay['place'][1]), drag_at=(x, y), drag_from=lay['place'],
                  moved=False, hover=None)


def _panel_drag_move(context, x, y):
    '''The panel kept under the mouse where it was grabbed (laid out there again, inside the view: _panel_current);
       True when it moved.'''
    if not _PANEL.get('moved'):
        sx, sy = _PANEL['drag_at']
        try:
            th = float(bpy.context.preferences.inputs.drag_threshold_mouse)
        except Exception:
            th = 3.0
        if math.hypot(x - sx, y - sy) < max(1.0, th) * _ui_unit()[0]:
            return False
        _PANEL['moved'] = True
        _drag_cursor(getattr(context, 'window', None), True)
    dx, dy = _PANEL['drag']
    place = (x - dx, y - dy)
    if place == _PANEL.get('place'):
        return False
    _PANEL.update(place=place, key=None)
    return True


def _panel_drag_end(context, region, area, x, y, cancel=False):
    '''The drag over: the panel dropped where it is, its spot kept for every opening from now on — or, cancelled
       (Esc, right-click), back where it was.'''
    moved = _PANEL.get('moved')
    if moved:
        _drag_cursor(getattr(context, 'window', None), False)
        if cancel:
            _PANEL.update(place=_PANEL.get('drag_from'), key=None)
    for k in ('drag', 'drag_at', 'drag_from', 'moved'):
        _PANEL.pop(k, None)
    lay = _panel_current(region, area)
    if moved and not cancel:
        _panel_spot_keep(_panel_spot(lay, region, area))
    _panel_hover(lay, x, y)
    region.tag_redraw()


def _round_pts(rect, r):
    '''rect's outline with its corners rounded to r pixels (kept to half its smaller side): points anticlockwise.'''
    x0, y0, x1, y1 = rect
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    if r < 0.5:
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    n = max(2, min(12, int(r / 1.2) + 1))   # (a corner's steps: about one a 1.2 px of its radius)
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90.0), (x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, 90.0), (x0 + r, y0 + r, 180.0)):
        for i in range(n + 1):
            a = math.radians(a0 + 90.0 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _fan(pts):
    '''A convex outline's triangles, fanned from its middle.'''
    cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return [((cx, cy), pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def _segs(pts, closed=True):
    '''A path's segments [(a, b)]; closed: back to its first point.'''
    n = len(pts)
    return [(pts[i], pts[(i + 1) % n]) for i in range(n if closed else n - 1)]


def _stroke(pts, w, closed=False):
    '''A path's segments for smooth lines w pixels wide: where it turns sharply (past 30°) the two segments are made
       longer by half the width, so the corner has no notch.'''
    segs = _segs(pts, closed)
    n, sharp = len(segs), math.cos(math.radians(30.0))
    out = []
    for i, (a, b) in enumerate(segs):
        ln = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
        ux, uy = (b[0] - a[0]) / ln, (b[1] - a[1]) / ln
        ext = []
        for j in (i - 1, i + 1):   # (the segment before its start, the one after its end)
            if not closed and not 0 <= j < n:
                ext.append(0.0)
                continue
            c, d = segs[j % n]
            lv = math.hypot(d[0] - c[0], d[1] - c[1]) or 1.0
            ext.append(w / 2.0 if (ux * (d[0] - c[0]) + uy * (d[1] - c[1])) / lv < sharp else 0.0)
        out.append(((a[0] - ux * ext[0], a[1] - uy * ext[0]), (b[0] + ux * ext[1], b[1] + uy * ext[1])))
    return out


def _over(top, under):
    '''top (with its alpha) laid over under: the colour seen, opaque.'''
    return tuple(under[i] + (top[i] - under[i]) * top[3] for i in range(3)) + (1.0,)


def _icon(kind, cx, cy, s):
    '''Blender's icons as shapes in a box of s pixels round (cx, cy): (triangles to fill, [(path, closed)] drawn as
       smooth lines, their width) — 'done' its CHECKMARK (a tick), 'todo' PLAY, 'save' FILE_TICK (a floppy disk),
       'undo' LOOP_BACK (an arrow looping back), 'gear' PREFERENCES.'''
    def at(pts):
        return [(cx + x * s, cy + y * s) for x, y in pts]

    thin = max(1.2, 0.08 * s)
    if kind == 'done':
        return [], [(at(((-0.3, 0.0), (-0.1, -0.2), (0.3, 0.2))), False)], max(1.5, 0.12 * s)
    if kind == 'todo':
        tri = at(((-0.3, -0.38), (-0.3, 0.38), (0.36, 0.0)))
        return [tuple(tri)], [(tri, True)], 1.0
    if kind == 'save':
        return [], [(at(((-0.38, -0.38), (0.38, -0.38), (0.38, 0.24), (0.24, 0.38), (-0.38, 0.38))), True),
                    (at(((-0.2, 0.38), (-0.2, 0.12), (0.16, 0.12), (0.16, 0.38))), False)], thin
    if kind == 'undo':
        arc = [(0.08 + 0.26 * math.cos(a), -0.05 + 0.26 * math.sin(a))
               for a in (math.pi / 2.0 - i * math.pi / 12.0 for i in range(13))]
        return [], [(at(((-0.12, 0.39), (-0.32, 0.21), (-0.12, 0.03))), False),
                    (at([(-0.32, 0.21)] + arc + [(-0.24, -0.31)]), False)], thin
    # the gear: 8 teeth round a hole, its outline sampled round its middle (each tooth's flanks sloped)
    m, per = 96, 12
    outer, hole = [], []
    for i in range(m):
        a = 2.0 * math.pi * i / m
        f = abs((i % per) / per - 0.5)   # (0: a tooth's middle; 0.5: between two)
        r = 0.47 if f < 0.16 else (0.35 if f > 0.3 else 0.47 - (f - 0.16) / 0.14 * 0.12)
        outer.append((cx + r * s * math.cos(a), cy + r * s * math.sin(a)))
        hole.append((cx + 0.15 * s * math.cos(a), cy + 0.15 * s * math.sin(a)))
    tris = []
    for i in range(m):
        j = (i + 1) % m
        tris += [(hole[i], outer[i], outer[j]), (hole[i], outer[j], hole[j])]
    return tris, [(outer, True), (hole, True)], 1.0


def _panel_draw(context):
    '''Draw the panel, in its own view only (the handler runs in every 3D view), as Blender's popup draws it in its
       theme's colours (_theme): its shadow, back and outline; the gear and the title; each button filled — blue once
       done, red for Undo with something to undo, greyed for Nothing to Undo, lighter under the mouse — with its
       outline, icon and name; the box; the box's words as the H list's are, the names blue, the words white.'''
    region = context.region
    if region is None or region.as_pointer() != _PANEL.get('region'):
        return
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    lay = _panel_current(region, context.area)
    key_c, text_c = _hud()[2:4]
    th = _theme()
    unit, lw = lay['unit'], lay['lw']
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    smooth = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    view = gpu.state.viewport_get()[2:]

    def fill(color, tris):
        if tris:
            batch = batch_for_shader(flat, 'TRIS', {'pos': [p for t in tris for p in t]})
            flat.bind()
            flat.uniform_float('color', color)
            batch.draw(flat)

    def lines(color, segs, width):
        if segs:
            batch = batch_for_shader(smooth, 'LINES', {'pos': [(x, y, 0.0) for s in segs for x, y in s]})
            smooth.bind()
            smooth.uniform_float('viewportSize', view)
            smooth.uniform_float('lineWidth', width)
            smooth.uniform_float('color', color)
            batch.draw(smooth)

    def widget(rect, roundness, inner, outline):
        '''A box as Blender draws its widgets: its corners rounded (its theme roundness x half a unit), filled, its
           outline a line wide just inside its edge (a smooth line: the corners never jagged).'''
        r = roundness * unit * 0.5
        fill(inner, _fan(_round_pts(rect, r)))
        h = lw / 2.0
        lines(outline, _segs(_round_pts((rect[0] + h, rect[1] + h, rect[2] - h, rect[3] - h), r - h)), lw)

    def icon(kind, mid, color):
        tris, paths, w = _icon(kind, mid[0], mid[1], lay['icon'])
        fill(color, tris)
        for pts, closed in paths:
            lines(color, _stroke(pts, w, closed), w)

    hover = _PANEL.get('hover')
    words = [(lay['title'], _PANEL_TITLE, th['label'])]
    gpu.state.blend_set('ALPHA')
    try:
        x0, y0, x1, y1 = lay['rect']
        n = max(1, round(th['shadow_w'] * lay['sf']))   # (the menu shadow, its width grown with the UI scale)
        if th['shadow_fac'] > 0.0:
            a, drop, r = th['shadow_fac'] / n * 0.7, n * 0.25, th['back_round'] * unit * 0.5
            for i in range(n, 0, -1):   # (layered: darker toward the panel, a little lower than it)
                fill((0.0, 0.0, 0.0, a), _fan(_round_pts((x0 - i, y0 - i - drop, x1 + i, y1 + i - drop), r + i)))
        widget(lay['rect'], th['back_round'], th['back'], th['back_line'])
        icon('gear', lay['gear'], th['label'])
        for row in lay['rows']:
            f, o, t = _button_colors(th, row, row['on'] and row['op'] == hover)
            widget(row['rect'], th['round'], f, o)
            seen = t if t[3] >= 1.0 else _over(t, _over(f, th['back']))   # (greyed: drawn opaque, no overlaps)
            icon(row['marker'], row['mark'], seen)
            words.append((row['text'], row['name'], seen))
        if lay['box']:
            widget(lay['box'], th['box_round'], th['box'], th['box_line'])
    finally:
        gpu.state.blend_set('NONE')
    blf.size(0, lay['font'])
    for (x, y), t, color in words:
        blf.color(0, *color)
        blf.position(0, x, y, 0)
        blf.draw(0, t)
    blf.size(0, lay['size'])
    for x, y, t, name in lay['info']:
        blf.color(0, *(key_c if name else text_c))
        blf.position(0, x, y, 0)
        blf.draw(0, t)


def _panel_draw_cb():
    try:
        _panel_draw(bpy.context)
    except Exception as e:
        msg = F'{type(e).__name__}: {e}'
        if _DRAW_ERR[0] != msg:
            _DRAW_ERR[0] = msg
            print(F'MeshWorks: UI Works panel draw failed: {msg}')


def _panel_modal(self, context, event):
    '''The open panel's events: a click on a row runs its step (the panel stays, its box says what changed); a drag
       anywhere else on it moves it, and it opens where it was dropped from then on (Esc or right-click while
       dragging puts it back); Esc, right-click or a click off it closes it; view navigation goes through; any other
       key does nothing.'''
    if getattr(self, '_gen', None) != _PANEL.get('gen') or not _HANDLE:
        return {'CANCELLED', 'PASS_THROUGH'}   # (closed from outside: the add-on going off, another opening)
    area, region = _panel_region()
    if region is None:   # (its view has gone)
        _panel_close()
        return {'CANCELLED', 'PASS_THROUGH'}
    from .ot import _is_view_nav_event
    t, v = event.type, event.value
    x, y = event.mouse_x - region.x, event.mouse_y - region.y
    lay = _panel_current(region, area)
    if _PANEL.get('drag') is not None:   # (dragged: it follows the mouse till the button comes up)
        if t in _MOVE_TYPES:
            if _panel_drag_move(context, x, y):
                region.tag_redraw()
            return {'RUNNING_MODAL'}
        if t == 'LEFTMOUSE' and v == 'RELEASE':
            _panel_drag_end(context, region, area, x, y)
            return {'RUNNING_MODAL'}
        if v == 'PRESS' and t in {'ESC', 'RIGHTMOUSE'}:
            _panel_drag_end(context, region, area, x, y, cancel=True)
            return {'RUNNING_MODAL'}
        if v in _INPUT_VALUES:   # (anything else drops it where it is — its release went missing — and goes on)
            _panel_drag_end(context, region, area, x, y)
            lay = _panel_current(region, area)
    if t in _MOVE_TYPES:
        if _panel_hover(lay, x, y):
            region.tag_redraw()
        return {'PASS_THROUGH'}
    if _is_view_nav_event(event) or t in _PASS_TYPES:
        return {'PASS_THROUGH'}
    if v == 'PRESS' and t in {'ESC', 'RIGHTMOUSE'}:
        _panel_close()
        return {'CANCELLED'}
    if t == 'LEFTMOUSE' and v in {'PRESS', 'DOUBLE_CLICK'}:
        hit = _panel_hit(lay, x, y)
        if hit is None:
            _panel_close()
            return {'CANCELLED'}
        if hit == 'panel':   # (off its buttons — the title, the box, a gap, Nothing to Undo: a drag moves it)
            _panel_drag_start(lay, x, y)
            return {'RUNNING_MODAL'}
        # (a double click runs one step: its second press runs nothing — a longer box can have moved the rows)
        if v == 'PRESS':
            _panel_click(hit)
            area, region = _panel_region()   # (a step can change the view: Resolution Scale)
            if region is not None:
                _panel_hover(_panel_current(region, area), x, y)
                region.tag_redraw()
        return {'RUNNING_MODAL'}
    if v in _INPUT_VALUES:
        return {'RUNNING_MODAL'}   # (any other key or button: nothing while it's open, as in a popup)
    return {'PASS_THROUGH'}        # (timers and the like)


def _guarded(modal):
    '''modal run through ot._guard_modal (cleanup through cancel() when it raises); ot is imported at the first event
       (ot imports this module).'''
    def guarded(self, context, event):
        from .ot import _guard_modal
        return _guard_modal(modal)(self, context, event)
    return guarded


class MESHWORKS_OT_quick_ui(types.Operator):
    '''UI Works: one-click Blender setup'''
    bl_idname = 'meshworks.quick_ui'
    bl_label = 'UI Works'   # (was Blender Bros UI: Ryuu, 2026-12-03, "uniform branding")

    def execute(self, context):
        return {'FINISHED'}

    def invoke(self, context, event):
        _report.clear()   # each opening starts on the extensions list; a click shows what it changed
        area = region = None
        if _prefs() is not None:
            try:
                from .mirror_bar import region_at
                area, region = region_at(context, event)
            except Exception as e:
                print(F'MeshWorks: UI Works panel skipped: {e}')
        if region is not None:   # (over a 3D view: the panel; anywhere else Blender's popup, drawn by draw())
            try:
                _panel_open(area, region, event.mouse_x - region.x, event.mouse_y - region.y)
                self._gen = _PANEL['gen']
                context.window_manager.modal_handler_add(self)
                return {'RUNNING_MODAL'}
            except Exception as e:
                _panel_close(redraw=False)
                print(F'MeshWorks: UI Works panel failed, the popup instead: {e}')
        return context.window_manager.invoke_popup(self, width=380)

    modal = _guarded(_panel_modal)

    def cancel(self, context):
        if getattr(self, '_gen', None) == _PANEL.get('gen'):
            _panel_close()

    def draw(self, context):
        p = _prefs()
        if p is None:
            self.layout.label(text='MeshWorks addon prefs not found')
            return

        layout = self.layout
        layout.label(text='UI Works', icon='PREFERENCES')
        layout.separator()

        for op_id, label, flag in _ROWS:
            done = getattr(p, flag)
            row = layout.row(); row.scale_y = 1.5
            row.operator(op_id,
                         text=label,
                         icon='CHECKMARK' if done else 'PLAY',
                         depress=done)

        # the box: what the last click changed (Ryuu, 2026-11-05: "each time you click, there should be a display
        # information showing them what changes this introduces"), till then the extensions step 4 installs
        layout.separator()
        box = layout.box()
        col = box.column(align=True)
        col.scale_y = 0.85
        for text, icon in _box_lines():
            col.label(text=text, icon=icon)

        layout.separator()
        op_id, label, flag = _SAVE_ROW
        done = getattr(p, flag)
        row = layout.row(); row.scale_y = 1.3
        row.operator(op_id,
                     text=label,
                     icon='CHECKMARK' if done else 'FILE_TICK',
                     depress=done)

        # Undo row — only enabled when a snapshot exists
        layout.separator()
        has_snap = bool(p.qui_snapshot)
        row = layout.row(); row.scale_y = 1.2
        row.enabled = has_snap
        row.alert = has_snap
        row.operator(_UNDO_OP,
                     text=_UNDO_TEXT if has_snap else _UNDO_NONE,
                     icon='LOOP_BACK')


classes = [
    MESHWORKS_AddonPreferences,
    MESHWORKS_OT_qui_apply_defaults,
    MESHWORKS_OT_qui_enable_optix,
    MESHWORKS_OT_qui_apply_colors,
    MESHWORKS_OT_qui_open_extensions,
    MESHWORKS_OT_qui_save_startup,
    MESHWORKS_OT_qui_reset_all,
    MESHWORKS_OT_quick_ui,
]


def register():
    for c in classes:
        bpy.utils.register_class(c)
    try:
        _restore_bb_keymaps()
    except Exception as e:
        print(F'MeshWorks: BB UI keymap restore skipped: {e}')
    if not bpy.app.timers.is_registered(_black_verts_once):
        bpy.app.timers.register(_black_verts_once, first_interval=1.0)


def unregister():
    try:
        _panel_close()   # (an open UI Works panel: its draw handler never outlives the add-on)
    except Exception as e:
        print(F'MeshWorks: UI Works panel cleanup skipped: {e}')
    if bpy.app.timers.is_registered(_black_verts_once):
        bpy.app.timers.unregister(_black_verts_once)
    for km, kmi in _bb_keymap_items:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _bb_keymap_items.clear()
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
