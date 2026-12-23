'''My Caps: your cable caps in one .blend in your Cable folder (Ryuu, 2026-11-21: "stored in one file ... and you could
edit them in Blender"), a scene of them in rows, each cap an object "Cap <name>" on a guide that shows how a cap sits on
a cable: its bottom on the face at 0, round a radius-1 cable's line, +Z along the cable. My Arrays the same for the
parts the Cable tool's arrays copy along a cable (Ryuu, 2026-12-01: "caps going to be for caps, array for array"),
objects "Array <name>", each on a guide that's a radius-1 cable running through it along Z, centred. Only a background
Blender running this file writes them, so the session you work in is never touched (cable.py queues the jobs):
    blender -b --factory-startup --python cable_library.py -- job.json
job.json: {"kind", "lib", "caps", "pics", "moved", "shipped", "shipped_pics", "presets", "ops", "result"}. kind: 'caps'
(My Caps, the default) or 'arrays' (My Arrays); caps: that library's folder (Caps\\, Arrays\\). The ops run in order:
seed (made the first time: the shipped ones, and for caps the per-cap files in Caps\\ merged, the files moved aside;
arrays have no old files: "moved" None), save, rename, delete, import, restore, export. What came of them goes to
"result" as JSON. cable.py's tests call run() in their own Blender, the caps and array parts there renamed out of the
way first. A library is replaced only while it's still the file the job read and no Blender has it open (HOLD), the
one it replaces kept as My Caps.blend1 (My Arrays.blend1).'''
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import uuid

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

# each library's (the job's "kind"): its scene, its hold file (cable.py's _KINDS hold), its objects' prefix, its guide
# mesh's marker. The job's are set on this module as run() starts (_kind)
KINDS = {
    'caps': ('My Caps', '.My Caps open', 'Cap ', 'mw_cap_guide_mesh'),
    'arrays': ('My Arrays', '.My Arrays open', 'Array ', 'mw_arr_guide_mesh'),
}
KIND = 'caps'
SCENE = 'My Caps'
PREFIX = 'Cap '                 # "Cap <name>" (My Arrays: "Array <name>")
GUIDE = 'mw_cap_guide'          # on a guide: the name of its cap (no "Cap " in its own name: never read as a cap)
GUIDE_MESH = 'mw_cap_guide_mesh'
GUIDES = 'Guides'               # their collection in the scene: one eye hides them all
PER_ROW = 6
GAP = 1.5                       # between caps in a row
DEPTH = 7.0                     # row to row
HOLD = '.My Caps open'          # (cable.py's _LIB_HOLD) beside My Caps while a Blender has it open: never written then
HOLD_LIVE = 60.0                # (cable.py's _HOLD_LIVE) one untouched this long is a crashed Blender's
ID = 'mw_cap_id'                # a cap's own id, kept through a rename and a Save over it: a file whose copy has
#                                 another under that name keeps its copy (cable.py's cap_object)
FIRST = 'mw_cap_first'          # its name as My Caps was made (a preset, a file of yours merged): a file's copy from
#                                 before the ids takes the cap of its name only while it has this one
SIZE = 'mw_cap_size'            # (cable.py's _SAVED_AT) how big a cap Save made was on its cable


def _kind(kind):
    '''The job's library set on this module: My Caps ('caps', also for a job that names none) or My Arrays ('arrays').
       Every run() sets it, so tests running jobs of both kinds in one Blender get each its own.'''
    global KIND, SCENE, HOLD, PREFIX, GUIDE_MESH
    KIND = kind if kind in KINDS else 'caps'
    SCENE, HOLD, PREFIX, GUIDE_MESH = KINDS[KIND]
    return KIND


def _id(ob, caps, keep=True):
    '''ob given an id no other cap in caps has: its own (keep) when it has one, else a new one.'''
    taken = {o.get(ID) for o in caps.values() if o is not ob}
    have = ob.get(ID)
    if not (keep and isinstance(have, str) and have and have not in taken):
        ob[ID] = uuid.uuid4().hex
    return ob[ID]


def _ids_apart(caps, order):
    '''Caps sharing an id (one duplicated in My Caps' window: Blender copies it) set apart, the first in the strip's
       order keeping it (2026-11-21: a Save over one gave it a new id, so every other file took it for another cap).'''
    seen = set()
    for n in [n for n in order if n in caps] + sorted(n for n in caps if n not in order):
        have = caps[n].get(ID)
        if isinstance(have, str) and have:
            if have in seen:
                caps[n][ID] = uuid.uuid4().hex
                if FIRST in caps[n]:
                    del caps[n][FIRST]   # (the original's first-use name: 2026-11-21, a copy kept it)
            seen.add(caps[n][ID])


def _key(n):
    return n.casefold()


def _caps(data):
    '''{name: object} of the caps, "Cap <name>" objects of this file's own (My Arrays: its "Array <name>" ones).'''
    n0 = len(PREFIX)
    return {ob.name[n0:]: ob for ob in data.objects
            if ob.name.startswith(PREFIX) and len(ob.name) > n0 and ob.library is None}


def _find(caps, name):
    '''The cap of that name, any case ("hex" is "Hex": one picture file each on Windows), or None.'''
    k = _key(name)
    return next((n for n in caps if _key(n) == k), None)


def _safe(n):
    '''A name from a file as a cap's (cable.py's _cap_name_ok): no characters a file name can't take, 60 at most
       (2026-11-21: an imported "Cap ..\\..\\photo" was a picture path out of the thumbs folder).'''
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', re.sub(r'\s+', ' ', n or '')).strip(' .')
    return n[:60].strip(' .') or PREFIX.strip()


def _unique(name, taken):
    '''name, or "name 2", "name 3" ... when it's taken.'''
    keys = {_key(n) for n in taken}
    if _key(name) not in keys:
        return name
    i = 2
    while _key(F'{name} {i}') in keys:
        i += 1
    return F'{name} {i}'


def _load(data, blend, names=None):
    '''[(its name there, object)]: those objects (every "Cap ..." one when None; My Arrays: "Array ...") appended from
       blend, each under a name of its own till it's given its cap's ("Cap Hex.001" next to ours, or a name another
       one coming in has).'''
    n0 = len(PREFIX)
    with data.libraries.load(blend, link=False) as (src, dst):
        want = [n for n in src.objects if (n in names if names is not None else n.startswith(PREFIX) and len(n) > n0)]
        dst.objects = list(want)   # (a list of its own: Blender fills it with the objects)
    got = [(n, ob) for n, ob in zip(want, dst.objects) if ob is not None]
    for i, (_n, ob) in enumerate(got):
        ob.name = F'~mw incoming {i}'
    return got


def _name(ob, name):
    ob.name = PREFIX + name
    return ob.name[len(PREFIX):]


def _drop(data, ob):
    me = ob.data if ob.type == 'MESH' else None
    data.objects.remove(ob, do_unlink=True)
    if me is not None and me.users == 0:
        data.meshes.remove(me)


def _clean(ob):
    '''A cap as the library keeps it: no tool's marks on it, selectable, shown, on its own.'''
    for k in [k for k in ob.keys() if k.startswith('mw_cable') or k in (GUIDE, FIRST)]:
        del ob[k]
    ob.hide_select = ob.hide_render = ob.hide_viewport = False
    ob.display_type = 'TEXTURED'
    ob.use_fake_user = False
    if ob.parent is not None:
        ob.parent = None


def _coords(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    return co.reshape(-1, 3) * np.array(ob.scale)


def _same(a, b, tol=1e-5):
    '''Two caps alike: the same mesh at the same size (where they stand or how they're turned the cable never reads).'''
    if a.type != 'MESH' or b.type != 'MESH' or len(a.modifiers) != len(b.modifiers):
        return False
    ma, mb = a.data, b.data
    if (len(ma.vertices), len(ma.edges), len(ma.polygons)) != (len(mb.vertices), len(mb.edges), len(mb.polygons)):
        return False
    return not len(ma.vertices) or float(np.abs(_coords(a) - _coords(b)).max()) <= tol


def _width(ob):
    if ob.type != 'MESH' or not len(ob.data.vertices):
        return 2.0
    co = _coords(ob)
    return float(max(co[:, 0].max() - co[:, 0].min(), co[:, 1].max() - co[:, 1].min()))


def _guide_mesh(data):
    '''The guide every cap stands on: a radius-1 cable stub up out of the face (0 to 5), an arrow on up along +Z, a
       ring on the face. My Arrays': _guide_mesh_array.'''
    me = next((m for m in data.meshes if m.get(GUIDE_MESH)), None)
    if me is not None:
        return me
    if KIND == 'arrays':
        return _guide_mesh_array(data)
    me = data.meshes.new('MW Cap Guide')
    bm = bmesh.new()
    n = 16
    low = [bm.verts.new((math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), 0.0)) for i in range(n)]
    top = [bm.verts.new((v.co.x, v.co.y, 5.0)) for v in low]
    for i in range(n):
        bm.faces.new((low[i], low[(i + 1) % n], top[(i + 1) % n], top[i]))
    a, b = bm.verts.new((0.0, 0.0, 5.4)), bm.verts.new((0.0, 0.0, 6.6))
    bm.edges.new((a, b))
    tip = bm.verts.new((0.0, 0.0, 7.4))
    head = [bm.verts.new((0.35 * math.cos(2 * math.pi * i / 8), 0.35 * math.sin(2 * math.pi * i / 8), 6.6))
            for i in range(8)]
    for i in range(8):
        bm.faces.new((head[i], head[(i + 1) % 8], tip))
    ring = [bm.verts.new((2.2 * math.cos(2 * math.pi * i / 32), 2.2 * math.sin(2 * math.pi * i / 32), 0.0))
            for i in range(32)]
    for i in range(32):
        bm.edges.new((ring[i], ring[(i + 1) % 32]))
    bm.to_mesh(me)
    bm.free()
    me[GUIDE_MESH] = 1
    return me


def _guide_mesh_array(data):
    '''The guide every array part sits on (My Arrays): a radius-1 cable running through it along Z, centred (-3 to 3:
       the array puts each copy's middle on the cable's line), an arrow on along +Z, the way the cable runs.'''
    me = data.meshes.new('MW Array Guide')
    bm = bmesh.new()
    n = 16
    low = [bm.verts.new((math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), -3.0)) for i in range(n)]
    top = [bm.verts.new((v.co.x, v.co.y, 3.0)) for v in low]
    for i in range(n):
        bm.faces.new((low[i], low[(i + 1) % n], top[(i + 1) % n], top[i]))
    a, b = bm.verts.new((0.0, 0.0, 3.4)), bm.verts.new((0.0, 0.0, 4.6))
    bm.edges.new((a, b))
    tip = bm.verts.new((0.0, 0.0, 5.4))
    head = [bm.verts.new((0.35 * math.cos(2 * math.pi * i / 8), 0.35 * math.sin(2 * math.pi * i / 8), 4.6))
            for i in range(8)]
    for i in range(8):
        bm.faces.new((head[i], head[(i + 1) % 8], tip))
    bm.to_mesh(me)
    bm.free()
    me[GUIDE_MESH] = 1
    return me


def _layout(data, scene, order):
    '''Every cap in rows of PER_ROW (the strip's order), round the scene's middle, on its guide; turned back square
       (the cable keeps a cap's shape and size, not how it stands); guides whose cap is gone go.'''
    caps = _caps(data)
    names = [n for n in order if n in caps] + sorted(n for n in caps if n not in order)
    for n in names:
        if not caps[n].get(ID):
            _id(caps[n], caps)   # (one added in its own window: an id of its own)
    guides = {}
    for ob in [o for o in data.objects if GUIDE in o]:
        if ob.get(GUIDE) in caps and ob.get(GUIDE) not in guides:
            guides[ob.get(GUIDE)] = ob
        else:
            data.objects.remove(ob, do_unlink=True)
    gcoll = next((c for c in data.collections if c.get(GUIDE)), None)
    if gcoll is None:
        gcoll = data.collections.new(GUIDES)
        gcoll[GUIDE] = 1
    if gcoll.name not in scene.collection.children:
        scene.collection.children.link(gcoll)
    gme = _guide_mesh(data)
    rows = [names[i:i + PER_ROW] for i in range(0, len(names), PER_ROW)]
    seen = set(scene.collection.all_objects)
    for r, row in enumerate(rows):
        ws = [max(_width(caps[n]), 2.0) for n in row]
        x = -0.5 * (sum(ws) + GAP * (len(row) - 1))
        y = (0.5 * (len(rows) - 1) - r) * DEPTH
        for n, w in zip(row, ws):
            ob = caps[n]
            at = Matrix.Translation((x + 0.5 * w, y, 0.0))
            s = tuple(ob.scale)
            ob.matrix_basis = at
            ob.scale = s   # (its own: the setter takes a Delta Scale off it — 2026-11-21, one of 2 halved every job)
            if ob not in seen:
                scene.collection.objects.link(ob)
            g = guides.get(n)
            if g is None:
                g = data.objects.new('Guide ' + n, gme)
                g[GUIDE] = n
            elif g.name != 'Guide ' + n:
                g.name = 'Guide ' + n
            g.data = gme
            g.display_type = 'WIRE'
            g.hide_select = True
            g.hide_render = True
            g.matrix_basis = at
            if g.name not in gcoll.objects:
                for c in list(g.users_collection):
                    c.objects.unlink(g)
                gcoll.objects.link(g)
            x += w + GAP
    return names


def _png(d, name):
    '''A cap's picture in folder d, its name file-safe (cable.py's _pic); None for a path that would leave d.'''
    p = os.path.join(d, (re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip(' .') or 'Cap') + '.png')
    inside = os.path.normcase(os.path.dirname(os.path.abspath(p))) == os.path.normcase(os.path.abspath(d))
    return p if inside else None


def _stat(path):
    '''(mtime, size) of a file, None when it isn't there.'''
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _held(lib):
    '''My Caps (My Arrays) open in a Blender (a fresh hold file of one beside it): a save there would put back the file
       it opened over this job's change (2026-11-21), so nothing is written.'''
    d = os.path.dirname(lib)
    try:
        names = [f for f in os.listdir(d) if f.startswith(HOLD + ' ')]
    except OSError:
        return False
    now = time.time()
    for f in names:
        try:
            if now - os.path.getmtime(os.path.join(d, f)) < HOLD_LIVE:
                return True
        except OSError:
            pass
    return False


def _replace(tmp, lib, was):
    '''tmp put in place of My Caps, only while My Caps is still the file this job read (was: its _stat): changed
       meanwhile (saved in its own window, another Blender's job), the job fails and the add-on runs it again on the
       new file (2026-11-21: the job put back the file it read, an edit saved meanwhile gone). The one replaced is kept
       as My Caps.blend1. Windows refuses the replace while another Blender reads My Caps: tried for 5 s.'''
    try:
        if _stat(lib) != was:
            raise RuntimeError('it changed meanwhile')
        if was is not None:
            try:
                shutil.copy2(lib, lib + '1')
            except OSError as e:
                print(F'MeshWorks: {os.path.basename(lib)}1 not kept: {e}')
        for i in range(20):
            if _stat(lib) != was:
                raise RuntimeError('it changed meanwhile')
            try:
                os.replace(tmp, lib)
                return
            except PermissionError:
                if i == 19:
                    raise
                time.sleep(0.25)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def run(job, data=None):
    '''The job's ops on My Caps (My Arrays: its kind 'arrays'), written once at the end: {'ok', 'names', 'notes', what
       each op did}.'''
    _kind(job.get('kind'))
    data = data or bpy.data
    lib = job['lib']
    pics = job['pics']
    res = {'ok': False, 'names': [], 'notes': [], 'created': False, 'seeded': [], 'merged': [], 'moved': [],
           'saved': [], 'renamed': [], 'deleted': [], 'imported': [], 'same': [], 'restored': [], 'exported': None,
           'pics': [], 'ids': {}}
    post = []         # file work once the library is written: (what, a, b)
    changed = seeded = False
    scene = None
    scenes = []
    was = _stat(lib)  # (the file as this job reads it: replaced only while it's still that one)
    if was is not None:
        with data.libraries.load(lib, link=False) as (src, dst):
            dst.scenes = list(src.scenes)
            dst.objects = list(src.objects)
        scenes = [s for s in dst.scenes if s is not None]
        scene = next((s for s in scenes if s.name == SCENE), scenes[0] if scenes else None)
        _ids_apart(_caps(data), job.get('presets', []))   # (before the ops: a Save over one keeps its id)
    if scene is None:
        scene = data.scenes.new(SCENE)
        scenes.append(scene)
        changed = True
    created = was is None
    res['created'] = created
    for op in job['ops']:
        kind = op.get('op')
        caps = _caps(data)
        if kind == 'seed':
            if not created or seeded:
                continue   # (there already: a second first use has nothing to do)
            seeded = True
            for src_name, ob in _load(data, job['shipped']):
                name = src_name[len(PREFIX):]
                if _find(caps, name):
                    _drop(data, ob)
                    continue
                name = _name(ob, name)
                _clean(ob)
                _id(ob, caps, keep=False)
                ob[FIRST] = name
                caps[name] = ob
                res['seeded'].append(name)
                post.append(('copy', _png(job['shipped_pics'], name), _png(pics, name)))
            # the per-cap files Save made before My Caps (and any of your own there): merged, then moved aside. My
            # Arrays has none ("moved" None: Save never made per-part files for the arrays)
            d = job['caps']
            try:
                files = sorted(f for f in os.listdir(d) if f.lower().endswith('.blend')
                               and os.path.isfile(os.path.join(d, f))) if job.get('moved') else []
            except OSError:
                files = []
            for f in files:
                path = os.path.join(d, f)
                try:
                    got = _load(data, path)
                except Exception as e:
                    res['notes'].append(F'{f} not read: {e}')
                    continue
                for src_name, ob in got:
                    raw = os.path.splitext(f)[0] if len(got) == 1 else src_name[len(PREFIX):]
                    want = _safe(raw)
                    have = _find(caps, want)
                    if have is not None and _same(ob, caps[have]):
                        _drop(data, ob)
                        res['same'].append(want)
                        continue
                    name = _name(ob, _unique(want, caps))
                    _clean(ob)
                    _id(ob, caps)
                    ob[FIRST] = name
                    caps[name] = ob
                    res['merged'].append(name)
                    if name != raw:
                        res['renamed'].append([raw, name])
                        post.append(('copy', _png(pics, raw), _png(pics, name)))
                if got:
                    post.append(('move', path, job['moved']))   # (a file with no caps in it stays where it is)
            changed = True
        elif kind == 'save':
            got = _load(data, op['blend'], [op['object']])
            if not got:
                res['notes'].append(F"{op['name']} not saved: nothing in {op['blend']}")
                continue
            new = got[0][1]
            have = _find(caps, op['name'])
            if have is not None:
                ob = caps[have]
                old = ob.data
                ob.data = new.data
                # (saved as the cable shows it: its size is in the mesh — its scale, Delta Scale and parent with it,
                # 2026-11-21: a parent's or a Delta Scale left on made it twice the size again)
                ob.scale = ob.delta_scale = (1.0, 1.0, 1.0)
                if ob.parent is not None:
                    ob.parent = None
                ob.modifiers.clear()          # (and its modifiers: they're in it too)
                if new.get(SIZE) is not None:
                    ob[SIZE] = new[SIZE]      # (the size it was saved at, as the new one's)
                elif SIZE in ob:
                    del ob[SIZE]
                if not ob.get(ID):
                    ob[ID] = new.get(ID) or ''   # (one without: the saving file's copy's, the add-on gets it back)
                res['ids'][have] = _id(ob, caps)
                data.objects.remove(new, do_unlink=True)
                if old is not None and old.users == 0:
                    data.meshes.remove(old)
                res['saved'].append(have)
            else:
                name = _name(new, op['name'])
                _clean(new)
                res['ids'][name] = _id(new, caps)
                caps[name] = new
                res['saved'].append(name)
            post.append(('remove', op['blend'], None))
            changed = True
        elif kind == 'rename':
            have = _find(caps, op['old'])
            clash = _find(caps, op['new'])
            if have is None:
                res['notes'].append(F"{op['old']} not renamed: it isn't in {SCENE}")
                continue
            if clash is not None and clash != have:
                res['notes'].append(F"{op['old']} not renamed: {op['new']} is taken")
                continue
            new = _name(caps[have], op['new'])
            for g in [o for o in data.objects if o.get(GUIDE) == have]:
                g[GUIDE] = new
                g.name = 'Guide ' + new
            res['renamed'].append([have, new])
            post.append(('rename', _png(pics, have), _png(pics, new)))
            changed = True
        elif kind == 'delete':
            have = _find(caps, op['name'])
            if have is None:
                res['notes'].append(F"{op['name']} not deleted: it isn't in {SCENE}")
                continue
            for g in [o for o in data.objects if o.get(GUIDE) == have]:
                data.objects.remove(g, do_unlink=True)
            _drop(data, caps[have])
            res['deleted'].append(have)
            post.append(('remove', _png(pics, have), None))
            changed = True
        elif kind == 'import':
            path = op['blend']
            if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(lib)):
                res['notes'].append(F'That is {SCENE} itself')
                continue
            try:
                got = _load(data, path)
            except Exception as e:
                res['notes'].append(F'{os.path.basename(path)} not read: {e}')
                continue
            for src_name, ob in got:
                raw = src_name[len(PREFIX):]
                want = _safe(raw)
                have = _find(caps, want)
                if have is not None and _same(ob, caps[have]):
                    _drop(data, ob)
                    res['same'].append(want)
                    continue
                name = _name(ob, _unique(want, caps))
                _clean(ob)
                _id(ob, caps)   # (its own kept: an export brought back over a reinstall is the same cap)
                caps[name] = ob
                res['imported'].append(name)
                if name != raw:
                    res['renamed'].append([raw, name])
                changed = True
        elif kind == 'restore':
            for src_name, ob in _load(data, job['shipped']):
                name = src_name[len(PREFIX):]
                if _find(caps, name):
                    _drop(data, ob)   # (never over one of that name)
                    continue
                name = _name(ob, name)
                _clean(ob)
                _id(ob, caps, keep=False)   # (a new one: never the id a preset edited, then renamed, still has)
                caps[name] = ob
                res['restored'].append(name)
                post.append(('copy', _png(job['shipped_pics'], name), _png(pics, name)))
                changed = True
        elif kind == 'export':
            post.append(('export', lib, op['path']))
    if changed:
        if _held(lib):
            raise RuntimeError('it is open in Blender')
        res['names'] = _layout(data, scene, job.get('presets', []))
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        tmp = os.path.join(os.path.dirname(lib), F'.{SCENE} writing {os.getpid()}.blend')
        # (every scene it has: one you added in its own window stays)
        data.libraries.write(tmp, set(scenes), path_remap='ABSOLUTE', fake_user=False, compress=True)
        _replace(tmp, lib, was)
    else:
        caps = _caps(data)
        order = job.get('presets', [])
        res['names'] = [n for n in order if n in caps] + sorted(n for n in caps if n not in order)
    for what, a, b in post:
        if a is None or (what in ('copy', 'rename') and b is None):
            continue   # (a picture path out of its folder: never touched)
        try:
            if what == 'copy':
                if os.path.exists(a) and not os.path.exists(b):
                    os.makedirs(os.path.dirname(b), exist_ok=True)
                    shutil.copy2(a, b)
            elif what == 'rename':
                if os.path.exists(a):
                    os.replace(a, b)
            elif what == 'remove':
                if os.path.exists(a):
                    os.remove(a)
            elif what == 'move':
                os.makedirs(b, exist_ok=True)
                to = os.path.join(b, os.path.basename(a))
                i = 2
                while os.path.exists(to):
                    stem, ext = os.path.splitext(os.path.basename(a))
                    to = os.path.join(b, F'{stem} ({i}){ext}')
                    i += 1
                os.replace(a, to)
                res['moved'].append(to)
            elif what == 'export':
                if os.path.normcase(os.path.abspath(a)) != os.path.normcase(os.path.abspath(b)):
                    os.makedirs(os.path.dirname(os.path.abspath(b)), exist_ok=True)
                    shutil.copy2(a, b)
                res['exported'] = b
        except OSError as e:
            res['notes'].append(F'{what} {os.path.basename(a)}: {e}')
    # the caps that have no picture yet (yours, imported, merged under a new name): drawn by the add-on afterwards
    res['pics'] = [n for n in res['names'] if _png(pics, n) is not None and not os.path.exists(_png(pics, n))]
    res['ok'] = True
    return res


def _main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if not argv:
        return
    bpy.context.preferences.use_preferences_save = False
    job = {}
    try:
        with open(argv[0], encoding='utf-8') as fh:
            job = json.load(fh)
        res = run(job)
    except Exception:
        res = {'ok': False, 'error': traceback.format_exc()[-2000:]}
    out = job.get('result') or argv[0] + '.result.json'
    try:
        with open(out + '.part', 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=1)
        os.replace(out + '.part', out)
    except OSError:
        pass
    try:
        os.remove(argv[0])
    except OSError:
        pass


if __name__ == '__main__':
    _main()
