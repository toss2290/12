'''BoolWorks as a Blender WorkSpaceTool.

Shows up in the 3D View toolbar (T panel). While the tool is active, a
click-DRAG on a selected mesh starts the Box Cutter and a plain click selects
as usual. Switching to another tool disables it — no modal state tracking
needed.'''

import os
import bpy
from bpy.types import WorkSpaceTool


def _tool_icon_path(name):
    '''Return the icon path for a WorkSpaceTool. Blender looks for `<name>.dat`
       in each registered icon directory; we return the stem without .dat and
       drop the file in icons/ next to this file.'''
    return os.path.join(os.path.dirname(__file__), 'icons', name)


class VIEW3D_T_boolworks(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_idname = 'meshworks.boolworks'
    bl_label = 'BoolWorks'
    bl_description = '𝗗𝗿𝗮𝗴: draw a cut on the mesh'
    # Custom BW icon lives next to this file at: icons/ops.meshworks.boolworks.dat
    bl_icon = _tool_icon_path('ops.meshworks.boolworks')
    bl_widget = None
    bl_keymap = (
        # Drag triggers the box cutter (checked FIRST so a press+drag doesn't
        # also fire the plain-CLICK select on release). Modifier variants let
        # the user hold Ctrl / Shift / Alt as the drag starts — BoolSnap uses
        # Ctrl for anchor-dot snap, Alt for mirror, Shift for aspect lock.
        ('meshworks.box_cutter',
         {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG'},
         None),
        ('meshworks.box_cutter',
         {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG', 'ctrl': True},
         None),
        ('meshworks.box_cutter',
         {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG', 'ctrl': True, 'alt': True},
         None),
        ('meshworks.box_cutter',
         {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG', 'ctrl': True, 'shift': True},
         None),
        ('meshworks.box_cutter',
         {'type': 'LEFTMOUSE', 'value': 'CLICK_DRAG', 'ctrl': True, 'shift': True, 'alt': True},
         None),
        # Shift+click = extend selection (more specific; must come before plain CLICK)
        ('view3d.select',
         {'type': 'LEFTMOUSE', 'value': 'CLICK', 'shift': True},
         {'properties': [('extend', True)]}),
        # Plain click = normal single-select
        ('view3d.select',
         {'type': 'LEFTMOUSE', 'value': 'CLICK'},
         {'properties': [('deselect_all', True)]}),
        # Ctrl over the viewport: BoolSnap's dots for the face under the cursor,
        # for as long as it's held (a modal that stayed up would block autosave).
        ('meshworks.boolsnap_overlay',
         {'type': 'LEFT_CTRL', 'value': 'PRESS', 'any': True},
         None),
        ('meshworks.boolsnap_overlay',
         {'type': 'RIGHT_CTRL', 'value': 'PRESS', 'any': True},
         None),
        # Topo Snap: light up the vert / edge a box /
        # circle cut would start on, a marker on the spot, as the cursor
        # moves (it passes every move on — no modal).
        ('meshworks.topo_hover',
         {'type': 'MOUSEMOVE', 'value': 'ANY', 'any': True},
         None),
        # Guide Snap (under Bool Snap): the edge a Shift-tap would lay a guide
        # line along lights up as the cursor moves (it passes every move on);
        # a Shift-tap lays the line (up only while Shift is down), and the next
        # cut starts on it — on two lines' crossing, a corner. Esc takes them up.
        ('meshworks.edge_hover',
         {'type': 'MOUSEMOVE', 'value': 'ANY', 'any': True},
         None),
        ('meshworks.edge_guide',
         {'type': 'LEFT_SHIFT', 'value': 'PRESS', 'any': True},
         None),
        ('meshworks.edge_guide',
         {'type': 'RIGHT_SHIFT', 'value': 'PRESS', 'any': True},
         None),
        ('meshworks.edge_guides_clear',
         {'type': 'ESC', 'value': 'PRESS'},
         None),
    )

    def draw_settings(context, layout, tool):
        pass


class VIEW3D_T_boolworks_edit(VIEW3D_T_boolworks):
    '''The same cut tool in Edit Mode (Ryuu, 2026-11-08: "Other than applying scale and whatever you cannot do in edit
       mode, I think it should be the same": live cuts; BoxCutter's way, our code). A plain click selects verts / edges
       / faces as usual; Shift+Q's BoolWorks: ON / OFF (Edit Mode only) turns it on / off here, Object Mode's in both
       (2026-11-12).'''
    bl_context_mode = 'EDIT_MESH'


def register():
    # Appended at the very BOTTOM of the Object Mode and Edit Mode toolbars, after a separator.
    for cls in (VIEW3D_T_boolworks, VIEW3D_T_boolworks_edit):
        try:
            bpy.utils.register_tool(cls, separator=True, group=False)
        except Exception as e:
            print(F'MeshWorks: BoolWorks tool register failed ({cls.bl_context_mode}): {e}')


def unregister():
    for cls in (VIEW3D_T_boolworks_edit, VIEW3D_T_boolworks):
        try:
            bpy.utils.unregister_tool(cls)
        except Exception:
            pass
