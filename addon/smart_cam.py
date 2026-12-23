'''Smart Cam (Ryuu, 2026-11-09: "we're gonna call it SmartCam ... when you click on it, we're gonna add a camera from
view. When you alt click on it, you're gonna add second camera from view"; its key: "use page down, same as machine
tools"; then, its pie tried: "it's not going to be traditional pie ... more like a pop-up menu when you can just set
things up ... if the camera is in a scene, you go to smartcam ... you're just gonna see a menu. But if the camera isn't
in a scene, it's going to add one ... camera focal length, then maybe depth of field on off ... select the object from
this menu, click on the object in the scene ... set to origin or cursor ... when you hover over this menu and you
scroll, you're gonna be scrolling through all the cameras in the scene"; the menu tried: "Don't put it full screen like
this ... Give it a bit of a buffer"; "[focal] length should be scrollable ... when you scroll, it's gonna go through
them if you click on it and change the value, then you can change it manually").

Q menu > Smart Cam (Object Mode), or Ctrl+Q over the 3D View (Ryuu, 2026-11-11: "change it to Control Q and override
Blender settings ... page down is too far"; Blender's Quit keeps Ctrl+Q everywhere else): the view looks through the
camera last looked through — the scene's, a new one too (his 11-11: "it should jump to the last one we've been in");
the first camera when the scene has none set; a new one, seeing just what the view sees, when there are none — its frame
with a margin round it, and the Smart Cam menu opens. Alt + click: a new camera from the view (looking through a camera:
a copy of it), then the menu.

The menu: the camera — with more than one a dropdown of them, Blender's Camera, Camera.001 ... shown as Camera 1,
Camera 2 ... (Ryuu, 2026-11-11: "don't say camera 001 ... Camera one, or camera two"); Focal Length (an orthographic
camera's size), drag or type any; Lock to View | Depth of Field; while Depth of Field is on, Focus: an object (Blender
focuses on its origin), picked from the list or clicked in the view with the field's eyedropper; Distance with no
object; Focus on Cursor (the camera's MW Focus empty put on the 3D cursor); F-Stop. Over the menu, Scroll steps the focal
length through his presets, 24 to 600 (any other is typed); over the camera's name (or Ctrl+Scroll anywhere on it) it
goes through the scene's cameras, the view looking through each ("when you hover over the camera name window and you
scroll up and down, you're gonna be jumping between cameras"). Where another add-on's MACHIN3tools pie holds the key,
that one opens (never two on one key). Our own build: MACHIN3tools' Smart Cam was studied for its behaviour only (its
docs).'''
import math
import re

import bpy
from bpy import types
from bpy.props import BoolProperty, EnumProperty
from mathutils import Matrix, Vector

FOCUS_TAG = 'mw_focus'
FOCUS_NAME = 'MW Focus'
_VIEW_SENSOR = 72.0   # the 3D view's lens is on a 72 mm sensor: Blender's 36 mm, doubled outside a camera
# The focal lengths Scroll lands on (Ryuu, 2026-11-09: "Just when you scroll, it's gonna go through them if you click
# on it and change the value, then you can change it manually"; then "also 250, 300, 600. So 600 is orthographic. So
# go actually 24, 35, 50, 85, 135, 200, 250, 300, maybe 400 and 600"; earlier: "when you start scrolling, it's going
# to pop again to set numbers"); any other is typed or dragged in the field
_LENSES = (24.0, 35.0, 50.0, 85.0, 135.0, 200.0, 250.0, 300.0, 400.0, 600.0)
_ORTHO_STEP = 1.25    # an orthographic camera's size per Scroll step
# The camera's frame at this share of Blender's Frame Camera Bounds, which fills the view (Ryuu, 2026-11-09: "Don't put
# it full screen like this ... Give it a bit of a buffer ... zoom it out a tad"; his own view: 83 %)
_FRAME_FILL = 0.83
_MENU_WIDTH = 260
_NAME_ROW_PX = 42   # the menu's top row (the camera) ends this far below its region's top edge (UI scale 1)


def _space_ok(context):
    return (context.area is not None and context.area.type == 'VIEW_3D' and context.region is not None
            and context.region.type == 'WINDOW' and context.region_data is not None)


def _cameras(context):
    '''The scene's cameras (its view layer's), by name.'''
    return sorted((o for o in context.view_layer.objects if o.type == 'CAMERA'), key=lambda o: o.name)


_DEFAULT_CAM = re.compile(r'Camera(\.\d+)?')


def _labels(cams):
    '''Each camera's name in the menu: Blender's own Camera, Camera.001 ... read Camera 1, Camera 2 ... in name order
       (Ryuu, 2026-11-11: "don't say camera 001 ... Camera one, or camera two, camera three"); one named by hand keeps
       its name.'''
    out, k = {}, 0
    for c in cams:
        if _DEFAULT_CAM.fullmatch(c.name):
            k += 1
            out[c] = F'Camera {k}'
        else:
            out[c] = c.name
    return out


_PICK_ITEMS = []   # the camera dropdown's items, kept alive while Blender shows them


def _pick_items(self, context):
    cams = _cameras(context) if context is not None else []
    labels = _labels(cams)
    _PICK_ITEMS[:] = [(c.name, labels[c], '') for c in cams] or [('NONE', 'No camera', '')]
    return _PICK_ITEMS


def _pick_get(self):
    ctx = bpy.context
    cams = _cameras(ctx)
    cam = _menu_cam(ctx)
    return cams.index(cam) if cam in cams else 0


def _pick_set(self, value):
    '''The camera picked in the menu's dropdown: the menu's view looks through it (its zoom kept in a camera view).'''
    cams = _cameras(bpy.context)
    v = _find_view(_MENU['view'])
    if not (0 <= value < len(cams)) or v is None:
        return
    win, area, region = v
    with bpy.context.temp_override(window=win, area=area, region=region):
        _look_through(bpy.context, cams[value], frame=bpy.context.region_data.view_perspective != 'CAMERA')
    area.tag_redraw()


def _viewed_in(v3d, scene):
    '''The camera a 3D view looks through (or would): its own local camera, else the scene's.'''
    if v3d is not None and getattr(v3d, 'use_local_camera', False) and v3d.camera is not None:
        return v3d.camera
    return scene.camera


def _viewed(context):
    return _viewed_in(context.space_data, context.scene)


def _view_frame(rv3d):
    '''(location, rotation) the view looks from.'''
    loc, rot, _s = rv3d.view_matrix.inverted().decompose()
    return loc, rot


def _zoom_fac(z):
    '''A camera view's zoom (RegionView3D.view_camera_zoom) as its frame's size factor: Blender's own formula.'''
    return (math.sqrt(2.0) + z / 50.0) ** 2 / 4.0


def _frame(context):
    '''The camera's frame centred in the view with a margin round it: Blender's Frame Camera Bounds (the frame filling
       the view), then zoomed out to _FRAME_FILL of that.'''
    rv3d = context.region_data
    try:
        bpy.ops.view3d.view_center_camera()
    except RuntimeError:
        return
    f = _zoom_fac(rv3d.view_camera_zoom) * _FRAME_FILL
    rv3d.view_camera_zoom = min(max((2.0 * math.sqrt(f) - math.sqrt(2.0)) * 50.0, -30.0), 600.0)


def _look_through(context, cam, frame=True):
    '''The view through cam; frame: its frame centred with a margin round it (_frame) when the view wasn't a
       camera's already.'''
    v3d, rv3d = context.space_data, context.region_data
    if getattr(v3d, 'use_local_camera', False):
        v3d.camera = cam
    else:
        context.scene.camera = cam
    was = rv3d.view_perspective
    rv3d.view_perspective = 'CAMERA'
    context.view_layer.update()   # (a new camera evaluated before the view reads it)
    if frame and was != 'CAMERA':
        _frame(context)
    try:
        rv3d.update()   # the view's matrices now, for a click read before the next redraw
    except Exception:
        pass


def _fit_to_view(context, data):
    '''A new camera's lens (an orthographic one's size) and clipping, to see just what the view sees.'''
    v3d, rv3d = context.space_data, context.region_data
    data.sensor_fit = 'AUTO'
    if rv3d.is_perspective:
        data.type = 'PERSP'
        data.lens = v3d.lens * data.sensor_width / _VIEW_SENSOR
    else:
        data.type = 'ORTHO'
        data.ortho_scale = rv3d.view_distance * _VIEW_SENSOR / v3d.lens
    data.clip_start, data.clip_end = v3d.clip_start, v3d.clip_end


def _new_camera(context, like=None):
    '''A new camera seeing what the view sees, or a copy of `like` (the camera looked through), in the active
       collection.'''
    sc = context.scene
    lc = context.view_layer.active_layer_collection
    col = sc.collection
    if lc is not None and not lc.exclude and not getattr(lc.collection, 'library', None):
        col = lc.collection
    copy = like is not None and like.type == 'CAMERA'
    data = like.data.copy() if copy else bpy.data.cameras.new('Camera')
    cam = bpy.data.objects.new('Camera', data)
    col.objects.link(cam)
    if like is not None:
        cam.matrix_world = like.matrix_world.copy()
    if not copy:
        rv3d = context.region_data
        if like is None:
            loc, rot = _view_frame(rv3d)
            if not rv3d.is_perspective:
                # Ortho view has no implicit "eye" offset — view_matrix's position
                # sits on the view plane, so placing the camera there puts the
                # mesh right at clip_start and gets clipped (Razer tester,
                # 2026-11-16: "Adding smart CAM in orthographic mode fails to see
                # the mesh"). Push back along the view axis so the mesh lands
                # safely inside clip_start..clip_end.
                back = max(rv3d.view_distance * 10.0, 10.0)
                loc = loc + (rot @ Vector((0.0, 0.0, back)))
            cam.matrix_world = Matrix.LocRotScale(loc, rot, None)
        _fit_to_view(context, data)
        data.display_size = min(max(rv3d.view_distance * 0.08, 0.01), 100.0)
    return cam


def _next_stop(stops, v, up):
    '''The next of stops above (up) or below v; v itself past the ends.'''
    if up:
        return next((s for s in stops if s > v + 1e-6), v)
    return next((s for s in reversed(stops) if s < v - 1e-6), v)


def _is_focus(ob):
    try:
        return ob is not None and ob.type == 'EMPTY' and bool(ob.get(FOCUS_TAG))
    except ReferenceError:
        return False


def _mod_ok(v, held):
    '''A key map item's modifier (-1: any) against the event's.'''
    return v == -1 or bool(v) == bool(held)


def _machin3_holds(context, event):
    '''A MACHIN3tools pie on this key and that add-on in: that one opens there (never two on one key).'''
    wm = context.window_manager
    for kc in (wm.keyconfigs.user, wm.keyconfigs.addon):
        if kc is None:
            continue
        for km in kc.keymaps:
            for kmi in km.keymap_items:
                if kmi.type != event.type or kmi.idname != 'wm.call_menu_pie' or not kmi.active:
                    continue
                if not kmi.any and not (_mod_ok(kmi.alt, event.alt) and _mod_ok(kmi.ctrl, event.ctrl)
                                        and _mod_ok(kmi.shift, event.shift)):
                    continue
                name = getattr(kmi.properties, 'name', '') or ''
                if name.startswith('MACHIN3_') and hasattr(bpy.types, name):
                    return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# The menu: a popup (invoke_popup, so it stays open while its fields are set). Blender tells an add-on nothing of a
# scroll over a popup, so, as Shift+Q's Bool Depth does, MESHWORKS_OT_smartcam_wheel sits in front of it while it is
# open: Scroll over it steps the focal length, Ctrl+Scroll goes through the cameras, everything else passes on to the
# menu and the view. A value set from Python doesn't rebuild a popup, so the watcher refreshes the menu's own region,
# kept from its first build (the one time Context.region_popup is set), after checking it is still in the screen.
_MENU = {'open': False, 'gen': 0, 'region': None, 'window': 0, 'view': None}


def _window(ptr):
    for w in bpy.context.window_manager.windows:
        if w.as_pointer() == ptr:
            return w
    return None


def _find_view(ptrs):
    '''(window, area, region) of the 3D view the menu was opened on, found by pointer; None once it's gone.'''
    if not ptrs:
        return None
    wptr, aptr, rptr = ptrs
    win = _window(wptr)
    if win is None:
        return None
    for a in win.screen.areas:
        if a.as_pointer() == aptr and a.type == 'VIEW_3D':
            for r in a.regions:
                if r.as_pointer() == rptr and r.type == 'WINDOW':
                    return win, a, r
    return None


def _menu_region():
    '''The open menu's region, or None once it has closed. temp_override looks the region up by pointer in the
       screen's region list, so a freed one is never read.'''
    region = _MENU['region']
    win = _window(_MENU['window']) if region is not None else None
    if win is None:
        return None
    try:
        with bpy.context.temp_override(window=win, screen=win.screen, region=region):
            pass
    except (TypeError, ReferenceError, RuntimeError):
        _MENU['region'] = None
        return None
    return region


def _menu_v3d(context):
    '''The 3D view the menu belongs to.'''
    v3d = context.space_data if getattr(context.space_data, 'type', '') == 'VIEW_3D' else None
    if v3d is None:
        v = _find_view(_MENU['view'])
        v3d = v[1].spaces.active if v else None
    return v3d


def _menu_cam(context):
    '''The camera the menu sets up: its 3D view's.'''
    cam = _viewed_in(_menu_v3d(context), context.scene)
    return cam if cam is not None and cam.type == 'CAMERA' else None


def _step_camera(context, up):
    '''The view through the next camera by name (Scroll down) or the one before (up), round.'''
    cams = _cameras(context)
    if len(cams) < 2:
        return False
    cur = _viewed(context)
    i = (cams.index(cur) + (-1 if up else 1)) % len(cams) if cur in cams else 0
    _look_through(context, cams[i], frame=context.region_data.view_perspective != 'CAMERA')
    return True


def _step_lens(context, up):
    '''The next preset lens, longer (up) or wider; an orthographic camera closer (up) or wider by _ORTHO_STEP. False
       when nothing changes (past the presets' ends).'''
    cam = _viewed(context)
    if cam is None or cam.type != 'CAMERA':
        return False
    data = cam.data
    if data.type == 'PERSP':
        v = _next_stop(_LENSES, data.lens, up)
        if abs(v - data.lens) < 1e-6:
            return False
        data.lens = v
    elif data.type == 'ORTHO':
        s = min(max(data.ortho_scale / _ORTHO_STEP if up else data.ortho_scale * _ORTHO_STEP, 1e-3), 1e5)
        if abs(s - data.ortho_scale) < 1e-9:
            return False
        data.ortho_scale = s
    else:
        return False
    return True


def _wheel_start():
    '''The menu opened: its scroll runs till it closes.'''
    _MENU['gen'] += 1   # a watcher left from an earlier menu ends itself
    _MENU['open'] = True
    try:
        bpy.ops.meshworks.smartcam_wheel('INVOKE_DEFAULT')
    except Exception as e:
        print(F'MeshWorks: Smart Cam scroll not started: {e}')


class MESHWORKS_OT_smartcam_wheel(types.Operator):
    '''𝗦𝗰𝗿𝗼𝗹𝗹: focal length.\n𝗖𝘁𝗿𝗹+𝗦𝗰𝗿𝗼𝗹𝗹: switch cameras'''
    # Lives only while the menu is open: it ends when the menu's region leaves the screen (every way a menu closes),
    # on the menu's cancel, a newer menu, or (the menu never built) the cursor going far off.
    bl_idname = 'meshworks.smartcam_wheel'
    bl_label = 'Smart Cam Scroll'
    bl_options = {'INTERNAL', 'UNDO'}

    _FAR_PX = 900.0   # UI scale 1

    def invoke(self, context, event):
        self._gen = _MENU['gen']
        self._xy0 = (event.mouse_x, event.mouse_y)
        self._seen = False
        self._changed = False
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _over(self):
        if _MENU['gen'] == self._gen:
            _MENU['open'] = False
        return {'FINISHED' if self._changed else 'CANCELLED', 'PASS_THROUGH'}

    def modal(self, context, event):
        st = _MENU
        if not st['open'] or st['gen'] != self._gen:
            return self._over()
        region = _menu_region()
        if region is not None:
            self._seen = True
        elif self._seen or math.hypot(event.mouse_x - self._xy0[0], event.mouse_y - self._xy0[1]) > (
                self._FAR_PX * context.preferences.system.ui_scale):
            return self._over()
        if (event.type not in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} or event.value != 'PRESS'
                or event.alt or event.shift or event.oskey):
            return {'PASS_THROUGH'}   # clicks, typing, drags: the menu's own fields
        if region is None or not (region.x <= event.mouse_x < region.x + region.width
                                  and region.y <= event.mouse_y < region.y + region.height):
            return {'PASS_THROUGH'}   # off the menu: the view zooms as usual
        v = _find_view(st['view'])
        if v is None:
            return {'PASS_THROUGH'}
        win, area, vregion = v
        try:
            # over the camera's name (the menu's top row), or with Ctrl: the cameras; anywhere else: the focal length
            on_name = (region.y + region.height - event.mouse_y) < _NAME_ROW_PX * context.preferences.system.ui_scale
            with context.temp_override(window=win, area=area, region=vregion):
                step = _step_camera if (event.ctrl or on_name) else _step_lens
                done = step(bpy.context, event.type == 'WHEELUPMOUSE')
        except (ReferenceError, RuntimeError, TypeError) as e:
            print(F'MeshWorks: Smart Cam scroll: {e}')
            done = False
        if done:
            self._changed = True
            try:
                region.tag_refresh_ui()   # rebuild the menu: it shows the new camera / lens
            except RuntimeError:
                pass
            area.tag_redraw()
        return {'RUNNING_MODAL'}


class MESHWORKS_OT_smartcam_focus_cursor(types.Operator):
    '''Focus on the 3D cursor'''
    bl_idname = 'meshworks.smartcam_focus_cursor'
    bl_label = 'Focus on Cursor'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return _menu_cam(context) is not None

    def execute(self, context):
        cam = _menu_cam(context)
        if cam is None:
            return {'CANCELLED'}
        p = context.scene.cursor.location.copy()
        data = cam.data
        e = data.dof.focus_object
        # The camera's own MW Focus empty (a new one if it has none, or shares one with another camera): the focus
        # stays on the spot when the camera moves
        if not _is_focus(e) or any(c != data and c.dof.focus_object == e for c in bpy.data.cameras):
            e = bpy.data.objects.new(FOCUS_NAME, None)
            e[FOCUS_TAG] = 1
            e.empty_display_type = 'SPHERE'
            e.hide_render = True
            cols = [c for c in cam.users_collection if not getattr(c, 'library', None)] or [context.scene.collection]
            cols[0].objects.link(e)
        e.empty_display_size = max((p - cam.matrix_world.translation).length * 0.015, 1e-3)
        e.matrix_world = Matrix.Translation(p)
        data.dof.focus_object = e
        data.dof.use_dof = True
        return {'FINISHED'}


def _draw_menu(layout, context):
    cam = _menu_cam(context)
    col = layout.column()
    if cam is None:
        col.label(text='No camera')
        return
    cams = _cameras(context)
    n = len(cams)
    # The camera: with more than one, a dropdown to pick from, and Scroll over it jumps between them (Ryuu, 2026-11-11:
    # "one of them is going to be drop-down menu, so you can choose camera, or you can just hover over and scroll to
    # jump from one camera view to another very quickly")
    if n > 1 and cam in cams:
        col.prop(context.window_manager, 'meshworks_smartcam_pick', text='')
    else:
        col.label(text=_labels(cams).get(cam, cam.name))
    col.separator()
    data = cam.data
    if data.type == 'PERSP':
        col.prop(data, 'lens', text='Focal Length')
    elif data.type == 'ORTHO':
        col.prop(data, 'ortho_scale', text='Orthographic Scale')
    col.separator()
    dof = data.dof
    # Lock to View (the view's Lock Camera to View: moving the view moves the camera) left, Depth of Field right (Ryuu,
    # 2026-11-10: "depth of field gonna be on the right-hand side ... on the left-hand side, you should have lock to
    # view. So you can lock to view")
    row = col.row()
    v3d = _menu_v3d(context)
    if v3d is not None:
        row.prop(v3d, 'lock_camera', text='Lock to View')
    row.prop(dof, 'use_dof', text='Depth of Field')
    # Depth of Field's own rows only while it's on (Ryuu: "if depth of field isn't ticked on, this shit underneath
    # should be fucking hidden")
    if dof.use_dof:
        col.prop(dof, 'focus_object', text='Focus')
        row = col.row()
        row.active = dof.focus_object is None
        row.prop(dof, 'focus_distance', text='Distance')
        col.operator(MESHWORKS_OT_smartcam_focus_cursor.bl_idname, text='Focus on Cursor')
        col.prop(dof, 'aperture_fstop', text='F-Stop')
    col.separator()
    hint = col.column()
    hint.active = False
    if data.type == 'PERSP':
        hint.label(text=F'Scroll: {_LENSES[0]:g} to {_LENSES[-1]:g} mm')
    elif data.type == 'ORTHO':
        hint.label(text='Scroll: Orthographic Scale')
    if n > 1:
        hint.label(text='Scroll on the camera: switch')


class MESHWORKS_OT_smartcam_menu(types.Operator):
    '''The camera's focal length and depth of field'''
    bl_idname = 'meshworks.smartcam_menu'
    bl_label = 'Smart Cam'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _space_ok(context)

    def invoke(self, context, event):
        _MENU.update(open=False, region=None, window=0,
                     view=(context.window.as_pointer(), context.area.as_pointer(), context.region.as_pointer()))
        ret = context.window_manager.invoke_popup(self, width=_MENU_WIDTH)
        _wheel_start()   # after the popup: in front of it
        return ret

    def execute(self, context):
        _MENU['open'] = False
        return {'FINISHED'}

    def cancel(self, context):
        _MENU['open'] = False   # the menu closed: its scroll goes with it

    def draw(self, context):
        region = getattr(context, 'region_popup', None)
        if region is not None:   # (set on its first build only)
            _MENU['region'], _MENU['window'] = region, context.window.as_pointer()
        _draw_menu(self.layout, context)


class MESHWORKS_OT_smartcam(types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: look through the last camera.\n𝗔𝗹𝘁+𝗰𝗹𝗶𝗰𝗸: add a new camera'''
    bl_idname = 'meshworks.smartcam'
    bl_label = 'Smart Cam'
    bl_options = {'UNDO'}   # (no redo panel: a redo would start from the camera's view)

    new: BoolProperty(name='New Camera', description='A new camera from the view', default=False,
                      options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return _space_ok(context)

    def invoke(self, context, event):
        if event.type in {'Q', 'PAGE_DOWN'} and _machin3_holds(context, event):
            return {'PASS_THROUGH'}   # (never two on one key)
        if event.alt:
            self.new = True
        ret = self.execute(context)
        if _viewed(context) is not None:
            try:
                bpy.ops.meshworks.smartcam_menu('INVOKE_DEFAULT')
            except RuntimeError as e:
                print(F'MeshWorks: Smart Cam menu not opened: {e}')
        return ret

    def execute(self, context):
        rv3d = context.region_data
        cur = _viewed(context)
        looking = rv3d.view_perspective == 'CAMERA' and cur is not None   # (a camera view with no camera: none)
        if self.new:
            cam = _new_camera(context, like=cur if looking else None)
            _look_through(context, cam, frame=not looking)
            return {'FINISHED'}
        # the camera last looked through (the scene's: every look through, a new camera too, sets it), never a picked
        # one (Ryuu, 2026-11-11: "when you press Control Q again, it jumps to the active camera ... I think you should
        # jump to the last ... if I was adding the second camera last, it should jump to the last one we've been in")
        if cur is None:
            cams = _cameras(context)   # the first camera (none set as the scene's), a new one if there are none
            _look_through(context, cams[0] if cams else _new_camera(context))
            return {'FINISHED'}
        if not looking:
            _look_through(context, cur)
        return {'CANCELLED'}   # (only the view changed: nothing to undo)


_CLASSES = (MESHWORKS_OT_smartcam_wheel, MESHWORKS_OT_smartcam_focus_cursor, MESHWORKS_OT_smartcam_menu,
            MESHWORKS_OT_smartcam)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    types.WindowManager.meshworks_smartcam_pick = EnumProperty(
        name='Camera', description='The camera to look through', items=_pick_items, get=_pick_get, set=_pick_set,
        options={'SKIP_SAVE'})


def unregister():
    _MENU['open'] = False   # a watcher still running ends itself
    try:
        del types.WindowManager.meshworks_smartcam_pick
    except AttributeError:
        pass
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
