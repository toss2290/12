'''The node groups MeshWorks ships built (mw_nodes.blend, next to this file; dev/build_nodes_blend.py makes it),
appended on first use. Building MW Clean Corners node by node took 1.45 s of a first cut, MW Clean 0.16 s (a link
costs more the bigger the tree is; Ryuu, 2026-11-01: "you drag a cutter and nothing happens, and then the cutter
appears"). A shipped group whose version tag isn't the code's (the file built before a change) is taken back out, and
the caller builds it as before.'''
import os

import bpy

PATH = os.path.join(os.path.dirname(__file__), 'mw_nodes.blend')
_busy = 0   # an append of ours under way: the add-on's blend_import_post handler leaves it alone (busy)


def busy():
    '''MeshWorks appending its own shipped groups right now: the append handler's upgrades (Clean Corners on every
       mesh with MW Clean, ...) aren't for it — mid-cut they put a second, unrecorded Clean Corners on the mesh.'''
    return _busy > 0


def append(name, tag, version):
    '''The shipped group `name` appended, its helper groups with it, when it carries `tag` == version; None when it
       can't be (no file, no such group, another version) — nothing of it left then.'''
    if not os.path.exists(PATH):
        return None
    global _busy
    before = set(bpy.data.node_groups)
    _busy += 1
    try:
        with bpy.data.libraries.load(PATH, link=False) as (src, dst):
            if name not in src.node_groups:
                return None
            dst.node_groups = [name]
    except Exception as e:
        print(F'MeshWorks: shipped {name} not loaded: {e}')
        return None
    finally:
        _busy -= 1
    new = [g for g in bpy.data.node_groups if g not in before]
    ng = next((g for g in new if tag in g), None)
    if ng is None or ng[tag] != version:
        for g in new:
            try:
                bpy.data.node_groups.remove(g)
            except ReferenceError:
                pass
        return None
    for g in new:
        g.use_fake_user = False   # (written with one so the file keeps them: a file of the user's needn't)
    return ng
