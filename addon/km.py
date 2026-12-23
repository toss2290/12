import bpy


keymap_items = []
# NOTE: all MeshWorks bindings live on the ADDON keyconfig; where one overlaps
# a default binding, the addon one wins. We never disable or rebind a default
# item in the USER keyconfig: that (the Day 2 Shift+S disable) was tied to the
# saved user keyconfig losing its default view3d.rotate / move / zoom, which
# locks MMB navigation (root cause unknown). The deliberate USER-keyconfig
# writes:
#   1. _heal_view_navigation() below re-enables / re-adds default view-nav
#      items that are disabled or missing there (also one switched off or
#      remapped on purpose). It runs deferred after register and before every
#      BB UI save_userpref (qui._save_prefs); a healthy keyconfig is only read.
#   2. Undo BB UI Changes (qui.py) reverts what a pre-0.4 BB UI wrote there:
#      the 'spacebar_3dview' idname (_restore_value) and the
#      '_bb_keymap_hide_coll_user' items (MESHWORKS_OT_qui_reset_all).


def _bind_menu(km, key, menu_name, pie=False):
    op = 'wm.call_menu_pie' if pie else 'wm.call_menu'
    kmi = km.keymap_items.new(op, key, 'PRESS')
    kmi.properties.name = menu_name
    keymap_items.append((km, kmi))


def _bind_add_mirror(km):
    kmi = km.keymap_items.new('meshworks.mirror_pick', 'X', 'PRESS', alt=True)
    keymap_items.append((km, kmi))


def _bind_align(km):
    kmi = km.keymap_items.new('meshworks.align', 'A', 'PRESS', alt=True)
    keymap_items.append((km, kmi))


_VIEW_NAV_OPS = frozenset({
    'view3d.rotate', 'view3d.move', 'view3d.zoom', 'view3d.view_pan',
    'view3d.dolly', 'view3d.rotate_canvas', 'view3d.ndof_orbit',
    'view3d.ndof_orbit_zoom', 'view3d.ndof_pan', 'view3d.ndof_all',
    'view3d.view_persportho', 'view3d.view_axis',
})


def _heal_view_navigation():
    '''Scan the USER keyconfig and copy any default view-nav bindings that are
       missing or disabled back from the keymap preset in use (the DEFAULT
       keyconfig for a keymap the preset doesn't have). Fixes viewport
       lock-ups caused by whatever strips these entries from userprefs.blend
       between sessions (unknown root cause — self-healing is the pragmatic
       workaround).'''
    wm = bpy.context.window_manager
    default_kc = getattr(wm.keyconfigs, 'default', None)
    user_kc = getattr(wm.keyconfigs, 'user', None)
    if default_kc is None or user_kc is None:
        return
    # each keymap as the preset in use has it, Blender's only where it has none (what the user keymap is built
    # from) — 2026-11-19: on Industry Compatible it added 26 Blender navigation keys to the 3D View keymap
    active_kc = getattr(wm.keyconfigs, 'active', None) or default_kc
    for b_km in default_kc.keymaps:
        d_km = active_kc.keymaps.get(b_km.name) or b_km
        u_km = user_kc.keymaps.get(d_km.name)
        if u_km is None:
            continue
        for d_kmi in d_km.keymap_items:
            if d_kmi.idname not in _VIEW_NAV_OPS:
                continue
            found = None
            for u_kmi in u_km.keymap_items:
                if (u_kmi.idname == d_kmi.idname and u_kmi.type == d_kmi.type
                        and u_kmi.value == d_kmi.value
                        and u_kmi.shift == d_kmi.shift
                        and u_kmi.ctrl == d_kmi.ctrl
                        and u_kmi.alt == d_kmi.alt
                        and u_kmi.oskey == d_kmi.oskey):
                    found = u_kmi
                    break
            if found is not None:
                if not found.active:
                    try: found.active = True
                    except Exception: pass
                continue
            try:
                new_kmi = u_km.keymap_items.new(
                    d_kmi.idname, d_kmi.type, d_kmi.value,
                    shift=d_kmi.shift, ctrl=d_kmi.ctrl, alt=d_kmi.alt,
                    oskey=d_kmi.oskey, any=d_kmi.any,
                )
                for p in d_kmi.properties.rna_type.properties:
                    if p.identifier == 'rna_type':
                        continue
                    try:
                        setattr(new_kmi.properties, p.identifier,
                                getattr(d_kmi.properties, p.identifier))
                    except Exception:
                        pass
            except Exception as e:
                print(F'MeshWorks: view-nav heal skipped {d_kmi.idname}: {e}')


def register():
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if not kc:
        return

    km = kc.keymaps.new(name='Object Mode', space_type='EMPTY')
    _bind_menu(km, 'TAB', 'MESHWORKS_MT_mode_pie', pie=True)
    _bind_menu(km, 'Q', 'MESHWORKS_MT_q_menu', pie=False)
    _bind_add_mirror(km)
    _bind_align(km)
    # Shift+Q → BoolWorks popup (the "D menu": mode + shape pickers). An
    # invoke_popup operator, not a Menu — a Menu let the depressed mode
    # button stretch across the row.
    kmi = km.keymap_items.new('meshworks.boolworks_popup', 'Q', 'PRESS', shift=True)
    keymap_items.append((km, kmi))
    # Ctrl + numpad: Bool Tool's boolean keys, as MeshWorks cuts — the selected mesh into the active one at once (Ryuu,
    # 2026-11-03: "ctrl - is diff, + is union / is slice"); with Bool Tool on they pass to its own
    for key, mode in (('NUMPAD_MINUS', 'DIFFERENCE'), ('NUMPAD_PLUS', 'UNION'), ('NUMPAD_SLASH', 'SLICE')):
        kmi = km.keymap_items.new('meshworks.bool', key, 'PRESS', ctrl=True)
        kmi.properties.instant = mode
        keymap_items.append((km, kmi))
    # 3: Clean Mesh, here and in Edit Mode alike, a key of its own, not TopoFix's (Ryuu, 2026-11-03: "clean mesh and
    # key number 3, it's the same thing ... always usable in edit mode and in object mode"). It takes the third
    # collection's key here (no mesh picked: Clean Mesh can't run and Blender's own 3 does) and Face select's in Edit
    # Mode (still on the Tab pie); rebound or turned off under Preferences > Keymap ("We can give them opportunity to
    # actually bind this key. Or they can just use a menu")
    kmi = km.keymap_items.new('meshworks.clean_mesh', 'THREE', 'PRESS')
    keymap_items.append((km, kmi))
    # 4: Light Clean, only what overlaps merged, as Ctrl+click Q > Clean Mesh (Ryuu, 2026-11-23: "a lighter version of
    # cleanup ... key number 4"); here and in Edit Mode alike (free in both; inside the TopoFix tool its own Fill)
    kmi = km.keymap_items.new('meshworks.light_clean', 'FOUR', 'PRESS')
    keymap_items.append((km, kmi))
    # Alt + C: CableWorks, as Q > Cable (Ryuu, 2026-11-04: "Alt-C for cable"; free in Object Mode: Blender's own Alt + C
    # closes a curve in curve Edit Mode only)
    kmi = km.keymap_items.new('meshworks.cable', 'C', 'PRESS', alt=True)
    keymap_items.append((km, kmi))
    # Shift + 2: toggle every cutter in the scene visible / hidden, no need to select them
    # one by one and press H (Ryuu, 2026-11-16).
    kmi = km.keymap_items.new('meshworks.toggle_cutters_hidden', 'TWO', 'PRESS', shift=True)
    keymap_items.append((km, kmi))

    # Edit mode: Tab pie + Q menu. (Alt+X here is Symmetrize, below — the
    # mirror pick is an object-mode tool; its poll rejects edit mode.)
    km = kc.keymaps.new(name='Mesh', space_type='EMPTY')
    _bind_menu(km, 'TAB', 'MESHWORKS_MT_mode_pie', pie=True)
    _bind_menu(km, 'Q', 'MESHWORKS_MT_q_menu', pie=False)
    # Shift+Q: the BoolWorks popup here too, now the cut tool works in Edit Mode (2026-11-08); its BoolWorks: ON / OFF
    # there is Edit Mode's alone (2026-11-12)
    kmi = km.keymap_items.new('meshworks.boolworks_popup', 'Q', 'PRESS', shift=True)
    keymap_items.append((km, kmi))
    # Alt + A: the Align pie (edit_align.py; Ryuu, 2026-11-03: Alt + A, as Object Mode's Align) — it passes to
    # MACHIN3tools' own when that's in
    kmi = km.keymap_items.new('meshworks.align_pie_call', 'A', 'PRESS', alt=True)
    keymap_items.append((km, kmi))
    # Alt + X: Symmetrize (edit_symmetrize.py; as Object Mode's Alt + X mirror) — MESHmachine's own when that's in
    kmi = km.keymap_items.new('meshworks.edit_symmetrize', 'X', 'PRESS', alt=True)
    keymap_items.append((km, kmi))
    # Ctrl + W: Smart Bevel (renamed from Topo Pac-Man on 2026-11-14), a bevel through the topology in its way
    # (topo_pacman.py; Ryuu, 2026-11-07: "Control-B should allow you to actually go through other topology"; moved off
    # Ctrl+B on 2026-11-14: "I think what we should do is call it Smart Bevel... we're gonna add a shortcut to it
    # Alt B... integrated with Control B with a flip of a switch"; landed on Ctrl+W: "it's fucking easier to use").
    # Blender's native Ctrl+B stays as-is; a Preferences toggle (smart_bevel_ctrl_b) also binds Ctrl+W's op onto Ctrl+B
    # for users who want it. Where Smart Bevel can't run (3+ edges at a corner …) it starts Blender's own bevel itself
    # (2026-11-19: passing the key on did nothing on Ctrl+W, where nothing of Blender's is bound in Edit Mode).
    kmi = km.keymap_items.new('meshworks.smart_bevel', 'W', 'PRESS', ctrl=True)
    keymap_items.append((km, kmi))
    # I: Smart Inset, Blender's inset that never folds (smart_inset.py; Ryuu, 2026-11-07: "when you inset ... it's not
    # going to collapse the vertices. It's going to actually slide them and kind of arrange them"); with no faces
    # selected it passes to Blender's own
    kmi = km.keymap_items.new('meshworks.smart_inset', 'I', 'PRESS')
    keymap_items.append((km, kmi))
    # K, Shift+K: Blender's own Knife, as its own two keys start it, its lines kept by Knife Lock (ot.MESHWORKS_OT_knife_k;
    # Ryuu, 2026-12-13: "make sure that the knife used in Blender, like the K tool, is also locked if the knife lock is
    # enabled"). Knife Lock off: its poll fails and the key goes on to Blender's own
    for shift, occlude, only in ((False, True, False), (True, False, True)):
        kmi = km.keymap_items.new('meshworks.knife_k', 'K', 'PRESS', shift=shift)
        kmi.properties.use_occlude_geometry = occlude
        kmi.properties.only_selected = only
        keymap_items.append((km, kmi))
    # 3: Clean Mesh, as in Object Mode (above)
    kmi = km.keymap_items.new('meshworks.clean_mesh', 'THREE', 'PRESS')
    keymap_items.append((km, kmi))
    # 4: Light Clean, as in Object Mode (above)
    kmi = km.keymap_items.new('meshworks.light_clean', 'FOUR', 'PRESS')
    keymap_items.append((km, kmi))
    # Alt + click (Shift + Alt + click: add / take away): loop select on through n-gons (loop_through.py; Ryuu,
    # 2026-11-05: "click on edge THEN alt click" — a cut's rim all the way round). Blender's own is a CLICK too: this
    # one in its place, never both (Blender's after ours would put its shorter loop back)
    kmi = km.keymap_items.new('meshworks.loop_select_through', 'LEFTMOUSE', 'CLICK', alt=True)
    keymap_items.append((km, kmi))
    kmi = km.keymap_items.new('meshworks.loop_select_through', 'LEFTMOUSE', 'CLICK', shift=True, alt=True)
    kmi.properties.toggle = True
    keymap_items.append((km, kmi))

    # Shift+S cursor pie — ADDON keyconfig only. Addon-keyconfig items take
    # precedence over default bindings for the same key, so we don't need to
    # disable the default Shift+S snap pie (and must not: disabling a default
    # in the user keyconfig was tied to the view-nav strip bug, NOTE above).
    km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
    kmi = km.keymap_items.new('wm.call_menu_pie', 'S', 'PRESS', shift=True)
    kmi.properties.name = 'MESHWORKS_MT_cursor_pie'
    keymap_items.append((km, kmi))
    # Ctrl + Q: SmartCam and its menu, as Q > SmartCam (smart_cam.py; Ryuu, 2026-11-11: "change it to Control Q and
    # override Blender settings ... Control Q is gonna be the smart camera ... page down is too far"): over the 3D View
    # it takes Blender's Ctrl + Q (Quit), which still works everywhere else; it passes to another add-on's pie on Ctrl + Q
    # (SmartCam registers after this: no properties set here). Alt + click Q > SmartCam: a new camera (Ctrl + Alt + Q
    # stays Blender's Quad View)
    kmi = km.keymap_items.new('meshworks.smartcam', 'Q', 'PRESS', ctrl=True)
    keymap_items.append((km, kmi))
    # Ctrl + `: Tool Settings, as Q > Settings > Tool Settings (Ryuu, 2026-11-18); takes Blender's gizmo on / off here
    kmi = km.keymap_items.new('meshworks.tool_settings', 'ACCENT_GRAVE', 'PRESS', ctrl=True)
    keymap_items.append((km, kmi))

    # Ctrl + S: the Save pie — Save, Save As, Smart Save, Open Last File, Keep Saving and how often (smart_save.py; Ryuu,
    # 2026-11-10: "Control-S, just like in machine tools ... we're gonna make it for smart save"); everywhere, as
    # Blender's own Save; another add-on's pie on Ctrl + S (MACHIN3tools' Save pie) opens instead (Smart Save registers
    # after this: no properties set here)
    km = kc.keymaps.new(name='Window', space_type='EMPTY')
    kmi = km.keymap_items.new('meshworks.save_pie', 'S', 'PRESS', ctrl=True)
    keymap_items.append((km, kmi))
    # Q > Quick Favorites shows "Q Q" as Blender shows its own keys, dimmed in their column (Ryuu, 2026-12-08: "this QQ
    # needs to be dimmed the same way as the other ones"). Blender draws that only for a key it finds in the keymap, so
    # this item is there for the look alone: Q with Q held never comes (Blender drops a key as its own modifier), so it
    # never runs. Q twice opens the row through the Q of its name (mt.py).
    kmi = km.keymap_items.new('wm.call_menu', 'Q', 'PRESS', key_modifier='Q')
    kmi.properties.name = 'MESHWORKS_MT_favorites'
    keymap_items.append((km, kmi))

    # Defer the view-nav heal to after Blender finishes loading — at register
    # time wm.keyconfigs.user can still be mid-init so a direct call to the
    # heal might find nothing to walk.
    def _deferred_heal():
        try:
            _heal_view_navigation()
        except Exception as e:
            print(F'MeshWorks: deferred view-nav heal failed: {e}')
        return None
    # persistent: a .blend opened at launch (double-click, Open With, command
    # line) loads before the event loop runs, and that load drops every
    # non-persistent timer, so the heal never ran on those launches.
    try:
        bpy.app.timers.register(_deferred_heal, first_interval=0.5, persistent=True)
    except Exception:
        _deferred_heal()
    # Smart Bevel on Ctrl+B as the saved preference says (only its update callback bound it, which never runs as
    # preferences load: after a restart it read On with Ctrl+B unbound; 0.4 round 1). qui registers before km.
    sync_smart_bevel_ctrl_b()
    sync_key_switches()   # Align's, the clean keys' and the Cursor pie's as their saved switches say (same reason)


# Keys people may switch off (Preferences > Shortcuts; Ryuu, 2026-12-01: "allow them to turn it on and off, the Alt A,
# so the alignment, the cleanup, and the Shift S menu ... just in preferences, and by default, all these three should
# be on"; then "don't allow them to change the shortcut key"): each switch (a preference) and the (keymap, operator,
# menu) of each of MeshWorks' own keys it covers
SWITCHED = {
    'align_keys': (('Object Mode', 'meshworks.align', None), ('Mesh', 'meshworks.align_pie_call', None)),
    'clean_keys': (('Object Mode', 'meshworks.clean_mesh', None), ('Mesh', 'meshworks.clean_mesh', None),
                   ('Object Mode', 'meshworks.light_clean', None), ('Mesh', 'meshworks.light_clean', None)),
    'cursor_pie_keys': (('3D View', 'wm.call_menu_pie', 'MESHWORKS_MT_cursor_pie'),),
}


def _is_item(kmi, idname, menu):
    return kmi.idname == idname and (menu is None or getattr(kmi.properties, 'name', None) == menu)


def sync_key_switches():
    '''Each switched key (SWITCHED) on or off as its Preferences switch says, on the add-on's own item: Blender
       builds the one it runs from it (a key someone moved in Blender's Preferences > Keymap is off with it too,
       and back with it).'''
    try:
        from . qui import _prefs
        p = _prefs()
    except Exception:
        p = None
    for pref, items in SWITCHED.items():
        on = bool(getattr(p, pref, True)) if p is not None else True
        for km_name, idname, menu in items:
            for km, kmi in keymap_items:
                try:
                    if km.name == km_name and _is_item(kmi, idname, menu) and kmi.active != on:
                        kmi.active = on
                except ReferenceError:
                    pass


# Smart Bevel's optional Ctrl+B override (Preferences > Smart Bevel on Ctrl+B).
# Kept separate from `keymap_items` so unregister leaves it alone and the preference
# toggle can add/remove it on the fly without touching the rest.
_smart_bevel_ctrl_b_items = []
_bevel_modal_items = []   # each R put in Blender's own Bevel Modal Map (ensure_bevel_r): found again by address only


def _held_bevel_r(km):
    '''The R ensure_bevel_r put in key map km, if it's there: found among km's own items by its address, never read
       through an item held (a key configuration made again — a keymap preference changed, a preset picked — frees its
       items, and the active one may be another configuration since) (review 2026-12-04).'''
    held = {kmi.as_pointer() for _km, kmi in _bevel_modal_items}
    for kmi in km.keymap_items:
        if kmi.as_pointer() in held and kmi.type == 'R' and kmi.propvalue == 'VALUE_OFFSET':
            return kmi
    return None


def ensure_bevel_r():
    '''R in Blender's own bevel (Ctrl+B): its Bevel Modal Map's width action (the mouse off the profile), so MeshWorks'
       R in front of it (topo_pacman.MESHWORKS_OT_blender_bevel) puts the profile back to a round and the mouse on the
       width. Add-on key configurations can't hold modal keys (Blender: "Modal key-maps not supported for add-on
       key-config"; that stopped MeshWorks loading at all, 2026-12-04's first try): it goes in the active one, in
       memory only — Blender keeps a key map change of his as the difference from that one, so nothing of it is ever
       saved — and out again when MeshWorks is turned off. An R of his own there is left as it is. True when R is
       Blender's width key there.'''
    try:
        kc = bpy.context.window_manager.keyconfigs.active
        km = kc.keymaps.get('Bevel Modal Map') if kc else None
        if km is None:
            return False
        if _held_bevel_r(km) is not None:
            return True
        for kmi in km.keymap_items:
            if kmi.type == 'R' and kmi.value == 'PRESS' and not (kmi.any or kmi.shift or kmi.ctrl or kmi.alt
                                                                 or kmi.oskey):
                return kmi.propvalue == 'VALUE_OFFSET'
        kmi = km.keymap_items.new_modal('VALUE_OFFSET', 'R', 'PRESS')
        _bevel_modal_items.append((km, kmi))
        return True
    except Exception as ex:
        print('MeshWorks: R in Blender\'s bevel not set:', ex)
        return False


def sync_smart_bevel_ctrl_b():
    '''Ctrl+B as the preference says: Smart Bevel, or Blender's own bevel with R (MeshWorks' Bevel); and R in
       Blender's Bevel Modal Map (ensure_bevel_r).'''
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if not kc:
        return
    # Read preference; silent off if anything is up.
    on = False
    try:
        from . qui import _prefs
        p = _prefs()
        on = bool(p and p.smart_bevel_ctrl_b)
    except Exception:
        on = False

    # Remove any existing override items first.
    for km, kmi in _smart_bevel_ctrl_b_items:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _smart_bevel_ctrl_b_items.clear()

    # On: Ctrl+B is Smart Bevel. Off: Blender's own bevel, with MeshWorks in front of it for R, the profile back to a
    # round (topo_pacman.MESHWORKS_OT_blender_bevel; Ryuu, 2026-12-04: "Control B, P, and you adjust the profile. If
    # you want to reset it, press R")
    km = kc.keymaps.get('Mesh') or kc.keymaps.new(name='Mesh', space_type='EMPTY')
    kmi = km.keymap_items.new('meshworks.smart_bevel' if on else 'meshworks.blender_bevel', 'B', 'PRESS', ctrl=True)
    _smart_bevel_ctrl_b_items.append((km, kmi))
    ensure_bevel_r()   # (again on each Ctrl+B: the key configuration may not be filled in yet at Blender's start)


def unregister():
    for km, kmi in keymap_items:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    keymap_items.clear()
    for km, kmi in _smart_bevel_ctrl_b_items:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _smart_bevel_ctrl_b_items.clear()
    try:   # each R put in a Bevel Modal Map, in whichever configuration it's still in (_held_bevel_r)
        kcs = bpy.context.window_manager.keyconfigs
        for kc in kcs:
            if kc == kcs.user:
                continue   # (Blender's merged copy, made again from the others; an R of his own lives there)
            m = kc.keymaps.get('Bevel Modal Map')
            kmi = _held_bevel_r(m) if m is not None else None
            while kmi is not None:
                m.keymap_items.remove(kmi)
                kmi = _held_bevel_r(m)
    except Exception:
        pass
    _bevel_modal_items.clear()
