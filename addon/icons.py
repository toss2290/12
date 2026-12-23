'''Custom icon previews for MeshWorks (BoolWorks mode icons).

Blender ships only a handful of boolean-shaped icons (SELECT_SUBTRACT /
EXTEND / SET / INTERSECT, MOD_BOOLEAN, MOD_SOLIDIFY). We ship two custom
PNGs — bool_slice (hollow square-in-corner) and bool_knife (blue outlined
square with cut-path line) — so the Shift+Q menu's mode row reads as one
coherent icon family.

Icons are loaded as a bpy.utils.previews collection at register and freed
at unregister. Access via `icons.get(key)` → `icon_id` for use with
`layout.operator(..., icon_value=icon_id)`.
'''

import os
import bpy
import bpy.utils.previews


# Icons shipped as PNGs in this addon's icons/ folder. Add new keys here
# when new custom icons land.
_FILES = {
    'slice': 'ops.meshworks.bool_slice.png',
    'knife': 'ops.meshworks.bool_knife.png',
}

_pcoll = None


def _icons_dir():
    return os.path.join(os.path.dirname(__file__), 'icons')


def register():
    global _pcoll
    if _pcoll is not None:
        return
    _pcoll = bpy.utils.previews.new()
    base = _icons_dir()
    for key, fname in _FILES.items():
        path = os.path.join(base, fname)
        if not os.path.isfile(path):
            print(F'MeshWorks icons: missing {path}')
            continue
        try:
            _pcoll.load(key, path, 'IMAGE')
        except Exception as e:
            print(F'MeshWorks icons: load {key} failed: {e}')


def unregister():
    global _pcoll
    if _pcoll is not None:
        try:
            bpy.utils.previews.remove(_pcoll)
        except Exception:
            pass
        _pcoll = None


def get(key):
    '''Return the Blender icon_id for a custom key, or 0 (no icon) if missing.
       Safe to call before register / after unregister.'''
    if _pcoll is None or key not in _pcoll:
        return 0
    try:
        return _pcoll[key].icon_id
    except Exception:
        return 0
