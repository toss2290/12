'''Smart Save (Ryuu, 2026-11-10 — his name for the PowerSave item: "We're not going to be calling a power save ... call
   it smart save"). Smart Save saves the file as its next version, <name>_1.blend, then _2 ..., and you go on working in
   that one; a file never saved asks where the first time ("Untitled Project_1"), never after ("The first time it should
   ask you. The second time it shouldn't, because it will know"). Keep Saving, ticked, saves the version you're in again
   on its clock while anything changed (on a file that isn't a version yet, the first time makes its next version), so a
   crash loses at most that much. A file whose newest version is newer than itself asks, as it opens, to load that one.
   Q > Smart Save; Ctrl+S opens the Save pie, as MACHIN3tools' Ctrl+S does: Save As left, Smart Save right, Open Recent
   File up, Keep Saving and how often down ("Save as on the left side. Smart save on the right side. And open most
   recent on the top"; "keep saving is fine").
   His words: "you save a file first, and then you turn on this power save feature. It's going to save files with
   suffixes, so the Blender name, the Blender file name plus, you know, _1 ... And it's going to simply overwrite to
   that file until you're going to click save again"; "untitled project _1, and it should be saving to that file all
   the time"; "if Blender crashes, you'll load the most recent. And then ... it's going to ask you if you want to load in
   the auto-saved file"; "on the Q menu, just only keep smart save".'''
import os
import re
import time

import bpy
import bpy.utils.previews
from bpy.app.handlers import persistent

_TICK = 5.0        # how often Keep Saving looks at its clock (s)
_BUSY = 2.0        # a tool running: look again this soon (s)
_NEWER_BY = 2.0    # a version newer than the file opened by more than this (s) is offered
_UNTITLED = 'Untitled Project'   # a file never saved: its versions' name (Ryuu: "untitled project _1")
# main: the open file Keep Saving's clock belongs to; changed: anything updated since the last save (a save itself
# updates nothing, in Object or Edit Mode); my_caps: the Cable tool's My Caps.blend as this Blender opened or last saved
# it ((mtime, size); None while another file is open)
_STATE = {'main': None, 'last': 0.0, 'changed': False, 'offered': None, 'my_caps': None}


def _prefs():
    from .qui import _prefs as p
    return p()


def _family(path):
    '''(folder, stem) of the file's versions: model_3.blend is one of model's (a number at the end is the version's).'''
    folder, name = os.path.split(path)
    stem = name[:-6] if name.lower().endswith('.blend') else name
    m = re.fullmatch(r'(.+)_(\d+)', stem)
    return folder, (m.group(1) if m else stem)


def _is_version(path):
    '''A file named as a version: <stem>_<n>.blend.'''
    name = os.path.basename(path)
    return re.fullmatch(r'.+_\d+\.blend', name, re.IGNORECASE) is not None


def _my_caps(path):
    '''The Cable tool's My Caps.blend (its My Caps box opens it in a second Blender), or My Arrays.blend (since
       2026-12-01, its arrays' own library, opened the same way): saved where it is, never as a version (2026-11-21:
       Smart Save and Keep Saving wrote My Caps_1.blend, which the Cable tool never reads). Its name ('My Caps' /
       'My Arrays'), or '' for any other file.'''
    if not path:
        return ''
    try:
        from .cable import lib_path, _KINDS
        p = os.path.normcase(os.path.abspath(path))
        return next((K.title for kind, K in _KINDS.items()
                     if p == os.path.normcase(os.path.abspath(lib_path(kind)))), '')
    except Exception:
        return ''


def _stat(path):
    '''(mtime, size) of a file, None when it isn't there.'''
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _versions(folder, stem):
    '''The versions <stem>_<n>.blend in folder as [(n, path)], lowest n first.'''
    rx = re.compile(re.escape(stem) + r'_(\d+)\.blend', re.IGNORECASE)
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return sorted((int(m.group(1)), os.path.join(folder, n)) for n in names for m in [rx.fullmatch(n)] if m)


def _next_path(path):
    '''Where the file's next version goes: one past the highest _n there, never over an older one.'''
    folder, stem = _family(path)
    vs = _versions(folder, stem)
    return os.path.join(folder, F'{stem}_{vs[-1][0] + 1 if vs else 1}.blend')


def _busy():
    '''A tool (a modal) running in a window: no save under it, as Blender's own Auto Save.'''
    try:
        return any(len(w.modal_operators) for w in bpy.context.window_manager.windows)
    except Exception:
        return True


def _write(path=None, keep=False):
    '''Save the open file — as path (and go on in it) or, with none, where it is; no .blend1 kept (the versions are the
       history; keep: kept, as File > Save does). The error's text, or None.'''
    prefs = bpy.context.preferences
    fp = prefs.filepaths
    versions, dirty = fp.save_version, prefs.is_dirty
    wm = bpy.context.window_manager
    win = bpy.context.window or (wm.windows[0] if wm.windows else None)
    try:
        if not keep:
            fp.save_version = 0
        with bpy.context.temp_override(window=win) if win is not None else _nothing():
            if path is None:
                bpy.ops.wm.save_mainfile()
            else:
                bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False, compress=fp.use_file_compression)
    except Exception as e:
        return str(e).strip() or 'not saved'
    finally:
        fp.save_version = versions
        prefs.is_dirty = dirty
    return None


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def save_now():
    '''The open file saved as its next version, worked in from now; My Caps where it is, never over a change made to
       it since this Blender opened or saved it (2026-11-21: this window's old copy went over the strip's Saves).
       (path, error)'''
    mine = _my_caps(bpy.data.filepath)   # ('My Caps' / 'My Arrays': saved where it is)
    if mine and _STATE['my_caps'] is not None and _stat(bpy.data.filepath) != _STATE['my_caps']:
        return bpy.data.filepath, F'{mine} changed since it was opened: File > Revert first'
    dst = bpy.data.filepath if mine else _next_path(bpy.data.filepath)
    was = _STATE['changed']
    _STATE['changed'] = False
    err = _write(None, keep=True) if mine else _write(dst)
    if err is None:
        _STATE.update(main=bpy.data.filepath, last=time.monotonic())
    else:
        _STATE['changed'] = was
    return dst, err


def keep_changed():
    '''Keep Saving ticked or unticked: its clock starts now (the first save one interval on); the header's disk shows
       it at once.'''
    _STATE.update(main=bpy.data.filepath, last=time.monotonic())
    _tag_headers()


def _keep_saving():
    p = _prefs()
    path = bpy.data.filepath
    if _STATE['main'] != path:   # another file open (or just registered again): its clock from now, its changes kept
        _STATE.update(main=path, last=time.monotonic(), changed=bool(path) and bpy.data.is_dirty)
        return _TICK
    if p is None or not p.smart_save_keep or not path or _my_caps(path):
        return _TICK   # (My Caps saved only when you save it — 2026-11-21: on the clock it went over the strip's Saves)
    wait = _STATE['last'] + 60.0 * int(p.smart_save_minutes) - time.monotonic()
    if wait > 0.0:
        return max(0.5, min(_TICK, wait))
    if _busy():             # a tool running (its change not in yet): look again once it's done, the clock kept
        return _BUSY
    if not (_STATE['changed'] and bpy.data.is_dirty):
        _STATE['last'] = time.monotonic()   # nothing new: the next round
        return _TICK
    if _is_version(path):   # the version you're in, saved again
        _STATE['changed'] = False
        err = _write()
        if err:
            _STATE['changed'] = True   # the next round tries again
    else:                   # not a version yet: its next one, worked in from now
        dst, err = save_now()
    if err:
        print(F'MeshWorks Smart Save: not saved: {err}')
    _STATE.update(main=bpy.data.filepath, last=time.monotonic())
    return _TICK


def _tick():
    try:
        return _keep_saving()
    except Exception as e:
        print(F'MeshWorks Smart Save: {e}')
        return _TICK


def _newer_save(path):
    '''The newest of the file's family (its versions, its main file) when that is newer than the file itself (My Caps
       has none).'''
    if not path or not os.path.isfile(path) or _my_caps(path):
        return None
    folder, stem = _family(path)
    fam = [q for _n, q in _versions(folder, stem)]
    main = os.path.join(folder, stem + '.blend')
    if os.path.isfile(main):
        fam.append(main)
    try:
        best = max(fam, key=os.path.getmtime, default=None)
        if (best and os.path.normcase(best) != os.path.normcase(path)
                and os.path.getmtime(best) > os.path.getmtime(path) + _NEWER_BY):
            return best
    except OSError:
        pass
    return None


def _last_file():
    '''The newest file in Blender's own Open Recent list that is still there and isn't the one open.'''
    cur = os.path.normcase(bpy.data.filepath) if bpy.data.filepath else None
    try:
        with open(os.path.join(bpy.utils.user_resource('CONFIG'), 'recent-files.txt'), encoding='utf-8') as fh:
            for line in fh:
                p = line.strip()
                if p and os.path.normcase(p) != cur and os.path.isfile(p):
                    return p
    except OSError:
        pass
    return None


def _open(path):
    '''Open a file as File > Open does: Blender asks first when the open one has changes not saved.'''
    bpy.ops.wm.open_mainfile('INVOKE_DEFAULT', filepath=path, display_file_selector=False)


def _offer_newer():
    newer = _newer_save(bpy.data.filepath)
    wm = bpy.context.window_manager
    if newer and wm.windows:
        try:
            with bpy.context.temp_override(window=wm.windows[0]):
                bpy.ops.meshworks.smart_save_newer('INVOKE_DEFAULT', filepath=newer)
        except Exception as e:
            print(F'MeshWorks Smart Save: {e}')
    return None


@persistent
def _on_load(*_args):
    _STATE.update(main=bpy.data.filepath, last=time.monotonic(), changed=False)
    _STATE['my_caps'] = _stat(bpy.data.filepath) if _my_caps(bpy.data.filepath) else None
    if bpy.data.filepath and not bpy.app.background:
        bpy.app.timers.register(_offer_newer, first_interval=0.5)


@persistent
def _on_saved(*_args):
    '''(My Caps as this Blender saved it: what its next Smart Save checks the file against.)'''
    _STATE['my_caps'] = _stat(bpy.data.filepath) if _my_caps(bpy.data.filepath) else None


@persistent
def _on_change(*_args):
    _STATE['changed'] = True


_ICONS = [None]   # the header's two floppy disks (a previews collection of this module's own)


def _load_icons():
    if _ICONS[0] is not None:
        return
    pc = bpy.utils.previews.new()
    folder = os.path.join(os.path.dirname(__file__), 'icons')
    for key in ('on', 'off'):
        path = os.path.join(folder, F'ops.meshworks.smart_save_{key}.png')
        if os.path.isfile(path):
            pc.load(key, path, 'IMAGE')
        else:
            print(F'MeshWorks Smart Save: missing {path}')
    _ICONS[0] = pc


def _free_icons():
    if _ICONS[0] is not None:
        try:
            bpy.utils.previews.remove(_ICONS[0])
        except Exception:
            pass
        _ICONS[0] = None


def _header_button(self, context):
    '''Smart Save in the 3D view's header, after its menus (Ryuu, 2026-11-10, of PowerSave's: "could you add one thing to
       the top bar near object?"; "something that's going to be not intrusive ... not really ... in your face"), drawn as
       the menus' are, no box. Since 11-12 just a tiny floppy disk, no word ("make a tiny icon for smart save in the form
       of a disk ... instead of this dot, put the icon. We don't even need a name"), in the logo's colours ("keep the
       branding consistent"): blue #2F7BFF while Keep Saving is on, grey #8B93A3 while it's off (his, 11-12: "when the
       smart save is on, the icon's gonna be blue. When the keep saving is off, it's gonna be gray because it's gonna be
       way more intuitive"; it first showed the file saved / not saved) (icons\\ops.meshworks.smart_save_on / _off.png,
       made by _claude\\logo\\save_icon.py).'''
    row = self.layout.row()
    row.emboss = 'PULLDOWN_MENU'
    p = _prefs()
    on = p is not None and p.smart_save_keep
    pc = _ICONS[0]
    key = 'on' if on else 'off'
    if pc is not None and key in pc:
        row.operator(MESHWORKS_OT_smart_save.bl_idname, text='', icon_value=pc[key].icon_id)
    else:   # (the icon files missing: the old dot)
        row.operator(MESHWORKS_OT_smart_save.bl_idname, text='', icon='RECORD_ON' if on else 'RECORD_OFF')


def _tag_headers():
    '''The 3D views' headers drawn again (the disk shows Keep Saving).'''
    try:
        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == 'VIEW_3D':
                    for r in a.regions:
                        if r.type == 'HEADER':
                            r.tag_redraw()
    except (AttributeError, ReferenceError, RuntimeError):
        pass


def _mod_ok(v, held):
    '''A key map item's modifier (-1: any) against the event's.'''
    return v == -1 or bool(v) == bool(held)


def _pie_elsewhere(context, event):
    '''Another add-on's pie or menu on this key (MACHIN3tools' Save pie is on Ctrl+S): that one opens, never two on one
       key.'''
    wm = context.window_manager
    for kc in (wm.keyconfigs.user, wm.keyconfigs.addon):
        if kc is None:
            continue
        for km in kc.keymaps:
            for kmi in km.keymap_items:
                if (kmi.type != event.type or not kmi.active
                        or kmi.idname not in {'wm.call_menu_pie', 'wm.call_menu'}):
                    continue
                if not kmi.any and not (_mod_ok(kmi.alt, event.alt) and _mod_ok(kmi.ctrl, event.ctrl)
                                        and _mod_ok(kmi.shift, event.shift) and _mod_ok(kmi.oskey, event.oskey)):
                    continue
                name = getattr(kmi.properties, 'name', '') or ''
                if name and name != MESHWORKS_MT_save_pie.bl_idname and hasattr(bpy.types, name):
                    return True
    return False


class MESHWORKS_MT_save_pie(bpy.types.Menu):
    # Ctrl+S (Ryuu, 2026-11-10: "Save as on the left side. Smart save on the right side"; 11-11: "on the top it's gonna
    # be left, open the recent file, and on the right ... browse ... so they can actually open whatever the hell they
    # want"): Keep Saving down, and while it's on how often under it
    '''Save As, Smart Save, Open Recent File, Browse, Keep Saving'''
    bl_idname = 'MESHWORKS_MT_save_pie'
    bl_label = 'Save'

    def draw(self, context):
        pie = self.layout.menu_pie()
        pie.operator('wm.save_as_mainfile', text='Save As', icon='FILE_TICK')                           # left
        pie.operator('meshworks.smart_save', text='Smart Save', icon='DUPLICATE')                       # right
        p = _prefs()      # down (it grows downward, clear of the rest): the tick, its intervals in a column under it
        if p is not None:
            col = pie.box().column(align=True)
            col.prop(p, 'smart_save_keep', text='Keep Saving', toggle=True, icon='TIME')
            if p.smart_save_keep:
                col.prop(p, 'smart_save_minutes', expand=True)
        else:
            pie.separator()
        pie.separator()                                                                                 # up
        pie.operator('meshworks.smart_save_open_last', text='Open Recent File', icon='RECOVER_LAST')    # up left
        pie.operator('wm.open_mainfile', text='Browse', icon='FILE_FOLDER')                             # up right


class MESHWORKS_OT_save_pie(bpy.types.Operator):
    '''Save As, Smart Save, Open Recent File, Browse, Keep Saving'''
    bl_idname = 'meshworks.save_pie'
    bl_label = 'Save Pie'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        if _pie_elsewhere(context, event):
            return {'PASS_THROUGH'}
        bpy.ops.wm.call_menu_pie('INVOKE_DEFAULT', name=MESHWORKS_MT_save_pie.bl_idname)
        return {'FINISHED'}

    # The Q menu's Smart Save row runs this operator as EXEC (Ctrl + S always invokes it), so Blender finds the row's key
    # in the keymap and draws "Ctrl S" as its own hints, dimmed in their column (Ryuu, 2026-12-08); run that way it's
    # Smart Save, and the row's tooltip is Smart Save's.
    def execute(self, context):
        res = bpy.ops.meshworks.smart_save('INVOKE_DEFAULT')
        return {'FINISHED'} if 'FINISHED' in res else {'CANCELLED'}

    @classmethod
    def description(cls, context, properties):
        return MESHWORKS_OT_smart_save.__doc__


class MESHWORKS_OT_smart_save(bpy.types.Operator):
    '''Save as the next version: name_1, name_2 …'''
    bl_idname = 'meshworks.smart_save'
    bl_label = 'Smart Save'
    bl_options = {'REGISTER'}

    def invoke(self, context, event):
        if not bpy.data.filepath:
            # never saved: where it goes, asked once, the name ready (the folder of the last file worked on)
            last = _last_file()
            folder = os.path.dirname(last) if last else os.path.expanduser('~')
            bpy.ops.wm.save_as_mainfile('INVOKE_DEFAULT', filepath=_next_path(os.path.join(folder, _UNTITLED + '.blend')))
            return {'FINISHED'}
        return self.execute(context)

    def execute(self, context):
        if not bpy.data.filepath:
            self.report({'WARNING'}, 'Save the file first')
            return {'CANCELLED'}
        dst, err = save_now()
        if err:
            self.report({'ERROR'}, F'Smart Save: {err}')
            return {'CANCELLED'}
        self.report({'INFO'}, F'Smart Save: {os.path.basename(dst)}')
        return {'FINISHED'}


class MESHWORKS_OT_smart_save_newer(bpy.types.Operator):
    '''Load the newer version'''
    bl_idname = 'meshworks.smart_save_newer'
    bl_label = 'Load Newer Version'
    bl_options = {'INTERNAL'}

    filepath: bpy.props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        _STATE['offered'] = self.filepath
        when = time.strftime('%H:%M', time.localtime(os.path.getmtime(self.filepath)))
        return context.window_manager.invoke_confirm(
            self, event, title='Smart Save', message=F'{os.path.basename(self.filepath)} is newer ({when})',
            confirm_text='Load', icon='QUESTION')

    def execute(self, context):
        if not os.path.isfile(self.filepath):
            self.report({'WARNING'}, 'Not there anymore')
            return {'CANCELLED'}
        _open(self.filepath)
        return {'FINISHED'}


class MESHWORKS_OT_smart_save_open_last(bpy.types.Operator):
    '''Open the last file you worked on'''
    bl_idname = 'meshworks.smart_save_open_last'
    bl_label = 'Open Recent File'

    @classmethod
    def poll(cls, context):
        return _last_file() is not None

    def execute(self, context):
        p = _last_file()
        if p is None:
            self.report({'WARNING'}, 'No recent file')
            return {'CANCELLED'}
        _open(p)
        return {'FINISHED'}


_CLASSES = (MESHWORKS_MT_save_pie, MESHWORKS_OT_save_pie, MESHWORKS_OT_smart_save, MESHWORKS_OT_smart_save_newer,
            MESHWORKS_OT_smart_save_open_last)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    if _on_saved not in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.append(_on_saved)
    if _on_change not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_change)
    # (no bpy.data while add-ons register: the first tick takes the open file and starts its clock)
    _STATE.update(main=None, last=time.monotonic(), changed=False)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=_TICK, persistent=True)
    if not bpy.app.timers.is_registered(_on_saved):
        # (My Caps open here as MeshWorks is reloaded: its check taken again — 2026-11-21, none till its next save)
        bpy.app.timers.register(_on_saved, first_interval=0.0)
    _load_icons()
    bpy.types.VIEW3D_MT_editor_menus.append(_header_button)


def unregister():
    try:
        bpy.types.VIEW3D_MT_editor_menus.remove(_header_button)
    except Exception:
        pass
    _free_icons()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if bpy.app.timers.is_registered(_offer_newer):
        bpy.app.timers.unregister(_offer_newer)
    if bpy.app.timers.is_registered(_on_saved):
        bpy.app.timers.unregister(_on_saved)
    while _on_change in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_change)
    while _on_saved in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.remove(_on_saved)
    while _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    for c in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except RuntimeError:
            pass
