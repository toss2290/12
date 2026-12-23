'''
Copyright (C) 2026 Ponte Ryuurui, Josh Gambrell (Blender Bros)
All Rights Reserved
'''

bl_info = {
    'name': 'MeshWorks',
    'author': 'Ponte Ryuurui, Josh Gambrell',
    'version': ('1', '0', '0'),
    'blender': (5, 2, 0),
    'location': 'View3D > Tab',
    'description': 'BlenderBros MeshWorks Addon',
    'category': '3D View'}


# 2026-12-06: Blender runs this file again, in the module it already has, when MeshWorks is ticked after Install from
# Disk put a new zip in (this file changed on disk), and on F3 Reload Scripts. `from . import addon` then handed back
# the old build's modules, still loaded, so every tool kept running the old code till a restart while Preferences
# showed the new version (seen 12-02 with S88's 0.8.0 zip). Blender has run the old build's unregister by then, so its
# modules are dropped here and the import below loads the new build from disk, as a restart does. The same when this
# file runs in a new module after a tick that failed (Blender drops only this module then; the failed build's add-on
# modules stay loaded and would be handed back to the next zip). Not while MeshWorks is still on (started with
# --addons, Reload Scripts runs this file with it registered): its classes and handlers belong to the loaded modules.
# The exact cutters' memories in ot go on into the new build's ot (_KEEP): cleared as a file opens and never by
# unregister, they go with the file's undo history, which a reload keeps. Dropped, Ctrl+Z back across a drawn
# cutter's bake after Blender's Apply Scale, made before the reload, brought the cut back the wrong size (1.25 times
# as big after a 0.8 scale: ot._exact_baked_heal had nothing to go on; review 12-06).
_KEEP = {}
if not globals().get('__addon_enabled__'):
    import sys
    _ot = sys.modules.get(__name__ + '.addon.ot')
    for _k in ('_EXACT_MEM', '_EXACT_PRE_SEEN', '_EXACT_SCALE_SEEN', '_EXACT_BAKED_MEM'):
        if type(getattr(_ot, _k, None)) is dict:
            _KEEP[_k] = getattr(_ot, _k)
    del _ot
    for _name in [n for n in sys.modules if n.startswith(__name__ + '.')]:
        del sys.modules[_name]
    globals().pop('addon', None)

from . import addon

if _KEEP:
    from .addon import ot as _ot
    for _k, _v in _KEEP.items():
        if type(getattr(_ot, _k, None)) is dict:
            getattr(_ot, _k).update(_v)
    del _ot
    _KEEP.clear()


def register():
    addon.register()


def unregister():
    addon.unregister()
