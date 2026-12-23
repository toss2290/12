'''CableWorks' cap pictures, drawn in a background Blender: each cap alone, a three-quarter view from above, light grey
on a transparent background, 128 px. MeshWorks starts it for your own caps (cable.py _thumbs_make), and
dev/build_cable_parts.py uses render_objects for the shipped ones, so all of them look alike.
    blender -b --factory-startup --python cable_thumbs.py -- job.json        job.json: [[blend, object, png], ...]
Never imported by the add-on: it only runs as a background Blender's script.'''
import json
import os
import sys

import bpy
from mathutils import Matrix, Vector

GREY = (0.78, 0.78, 0.80, 1.0)   # light: the strip they show in is dark (Ryuu, 2026-11-04: "really dark")
SIZE = 128


def render_objects(obs, pngs):
    '''Each of obs alone into its png (written whole: a half-written picture is never read).'''
    sc = bpy.context.scene
    for ob in obs:
        if ob.name not in sc.collection.all_objects:
            sc.collection.objects.link(ob)
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'OBJECT'
    sc.display.shading.show_cavity = True
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = SIZE
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.render.use_file_extension = False
    cam_d = bpy.data.cameras.new('MW Picture Camera')
    cam = bpy.data.objects.new('MW Picture Camera', cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam_d.type = 'ORTHO'
    for ob, png in zip(obs, pngs):
        for o in obs:
            o.hide_render = o is not ob
        ob.color = GREY
        bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        lo = Vector([min(c[k] for c in bb) for k in range(3)])
        hi = Vector([max(c[k] for c in bb) for k in range(3)])
        mid = (lo + hi) * 0.5
        size = max((hi - lo).length, 1e-6)
        d = Vector((1.0, -1.3, 0.9)).normalized()
        cam.location = mid + d * size * 3.0
        cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
        cam_d.ortho_scale = size * 1.05
        cam_d.clip_end = size * 10.0
        os.makedirs(os.path.dirname(png), exist_ok=True)
        part = png + '.part'
        sc.render.filepath = part
        try:
            bpy.ops.render.render(write_still=True)
            os.replace(part, png)
        except Exception as e:
            print(F'MeshWorks: no picture for {ob.name}: {e}')
    for o in obs:
        o.hide_render = False
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.cameras.remove(cam_d)


def _main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if not argv:
        return
    bpy.context.preferences.use_preferences_save = False
    with open(argv[0], encoding='utf-8') as fh:
        items = json.load(fh)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    obs, pngs = [], []
    for blend, name, png in items:
        try:
            with bpy.data.libraries.load(blend, link=False) as (src, dst):
                dst.objects = [name] if name in src.objects else []
            ob = dst.objects[0] if dst.objects else None
        except Exception as e:
            print(F'MeshWorks: {name} not read from {blend}: {e}')
            ob = None
        if ob is None or ob.type not in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
            continue
        # as the cable has it: its own shape and size, not where it stands or how it's turned
        ob.matrix_world = Matrix.Diagonal((*ob.matrix_world.to_scale(), 1.0))
        obs.append(ob)
        pngs.append(png)
    if obs:
        render_objects(obs, pngs)
    try:
        os.remove(argv[0])
    except OSError:
        pass


if __name__ == '__main__':
    _main()
