'''Smart Offset (Ryuu, 2026-11-13): wraps Blender's native bevel with segments=2 — two new
edges get pulled away from the picked rim, middle stays as the beveable ridge, and the whole
thing is modal (drag mouse left/right for width, scroll for segments) because that's what
mesh.bevel already gives you.

Ctrl+click still delegates to Smart Rim to straighten the loop first. No bmesh gymnastics, no
bridge_loops disaster, no normal-flip guessing — Blender's bevel code already handles the
topology cleanly.'''
import bpy


class MESHWORKS_OT_smart_offset(bpy.types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: offset the picked rim.\n𝗖𝘁𝗿𝗹+𝗰𝗹𝗶𝗰𝗸: Smart Rim first, to straighten the loop'''
    # Offset Cut: Blender's bevel on the picked rim with segments=2, two edges pulled away from the rim, the middle
    # left as the ridge for a second bevel; modal (drag left / right for width, scroll for segments). (The docstring
    # is the tooltip: the house rule's key-first lines, 0.4 round 1.)
    bl_idname = 'meshworks.smart_offset'
    bl_label = 'Smart Offset'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return (context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'
                and o.data.total_edge_sel > 0)

    def invoke(self, context, event):
        if event.ctrl and not event.alt and not event.shift:
            try:
                return bpy.ops.meshworks.smart_rim('INVOKE_DEFAULT')
            except RuntimeError as e:
                self.report({'WARNING'}, F'Smart Offset: {e}')
                return {'CANCELLED'}

        return bpy.ops.mesh.bevel(
            'INVOKE_DEFAULT',
            offset_type='OFFSET',
            offset=0.05,
            segments=2,
            profile=0.5,
            affect='EDGES',
            clamp_overlap=False,
            loop_slide=False,
        )

    def execute(self, context):
        return bpy.ops.mesh.bevel(
            offset_type='OFFSET',
            offset=0.05,
            segments=2,
            profile=0.5,
            affect='EDGES',
            clamp_overlap=False,
            loop_slide=False,
        )


def register():
    bpy.utils.register_class(MESHWORKS_OT_smart_offset)


def unregister():
    bpy.utils.unregister_class(MESHWORKS_OT_smart_offset)
