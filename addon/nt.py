'''Bool AutoShade — Normal Transfer (Ryuu, 2026-11-04: "run booleans on surfaces that are curved, like ... a really big
... structural bevel ... and the faces break"; "a live shrink wrap"): a cut keeps the shading the surface had before
it, live, on each part it's on for. His first look, 2026-11-05: "that looks clean. That looks perfect."

Per object (Ryuu, 2026-11-21: "it's important, first of all, that it works per object ... This should be per object,
mate"): each part keeps its own on / off (_STATE_KEY, saved with it). Shift+Q's toggle shows the active part's and a
click sets the selected parts — the rest keep theirs — and new parts: a part's first cut takes that (new_parts_on: in
the preferences, off as installed — "off by default ... if someone turns it on and saves preferences ... it should stay
on"). No scene switches its parts any more, and nothing is switched as a file opens.

What it puts on an object:
- its twin, "<object> MW Normal Twin": an object in no scene (nothing to select, duplicate or delete along with the
  object), its mesh its own copy of the object's, with the object's stack minus the cuts and what cleans them up
  (booleans, MW Clean steps, MW Half Guards) — the surface as it was before any cut, shaded as the object shades it
  (MW Bevel, MW Smooth by Angle, MW Weighted Normal, and a Mirror / Solidify / Array before them). Its mesh follows the
  object's while the cuts are live; once Apply has baked cuts in, it's kept as it was (the stash: is_stashed);
- once it keeps that surface, its base twin too, "<object> MW Base Twin" (v21, _keep_base): the object as it is, minus
  its live cuts — in no scene, its mesh following the object's — read where the kept surface isn't (an applied cut's
  walls, a round made on them in Edit Mode) as the twin is read on the surface;
- MW Surface Normal Apply, last (after MW Weighted Normal, pinned). The surface is found by position: a face with
  every corner on the twin (within a thousandth of the object's size) and facing as the twin does there. Per corner:
    the surface (not a bevel face)                -> the twin's normal there — but where the twin there is one of
                                                    its bevel's faces (a Union carried the face past an edge the
                                                    twin still rounds), what MW Weighted Normal made;
    a strip of MW Bevel's round a cut's rim (the whole strip within reach of both the surface and a wall: twice the
      bevel's width, kept up with it)            -> its own look (MW Weighted Normal's, as with AutoShade off), but
                                                    on its edge with the surface the twin's normal, so it meets the
                                                    surface;
    the object's own bevel, away from every wall -> the twin's normal where the twin is there (the corner on it), else
                                                    what MW Weighted Normal made;
    a face off the surface the base twin holds (an applied cut's wall, a round on it)
                                                 -> the base twin's normal there (a strip of a cut through one meets
                                                    it on that edge as a rim strip meets the surface);
    the rest (the live cuts' walls, the bevel's corner patches, a strip down a cut's inside corner)
                                                 -> what MW Weighted Normal made.
  A bevel's corner lying outside the twin (past its surface along its normal there: what a Union added — a cut only
  takes away) reads no twin either: the twin has nothing there, MW Weighted Normal's stands in for its normal.
  Round a fold (MW Bevel folded over itself: a face of the bevel turned more than 90 deg from a neighbour of another
  kind across an edge — a strip and a corner patch, the bevel and a face it didn't make —, more than 170 from one of its
  own kind, a strip's face more than 90 from two of its strip's, or more than 50 from every one) every corner at its
  verts keeps what MW Weighted Normal made, as with AutoShade off: the fold shows as back faces and spreads no further.
  It reads no cutter (a node pointing at one kept a deleted cutter alive, its cut with it: Ryuu, 2026-11-05): any cut,
  a new one too, a Union as well as a Difference, is handled as it comes;
- every Bevel's face strength All, on the object and its twin: its strips Medium, its corner patches Weak, the faces it
  didn't make Strong — how a strip is told (Bevel's New flags only the patches); MW Weighted Normal reads none of it
  (its face influence off). Under a Half Bevel's level the faces an earlier level's bevel made are kept in '.mw_round'
  (MW Round Mark, which drops face strength: the Half Bevel then marks its own faces alone, every other face Strong),
  read as that bevel's faces too, its corner patches in '.mw_round_patch' (MW Round Mark 2) as its patches.
Kept up from a timer after an update (refresh): the twin's stack copied again when the object's changes, its mesh when
the object's mesh does (not a stash's); a part's first cut takes the new parts' on / off; a twin whose object is gone
is removed. The timer works in place only — values, geometry into the meshes there, the step muted or shown — and
clears pointers and removes what nothing uses; a block made, a pointer written or a block in use removed happens in a
MeshWorks tool before it finishes (settle: every cut, Apply, Shift+Q, Q > AutoShade and the rest; and as a file
opens), its undo step taking it. 2026-11-21: the timer made twins, groups and meshes and re-pointed them outside any
undo step; memfile undo kept an old part pointing at one it freed, and Ryuu's Blender crashed on Ctrl+Z (a Face to
Bool, a Tab out, a Q > Array). Till a tool comes, a part waits (pending), its step muted where its shading could be
wrong.

Apply (Ryuu, 2026-11-05: "apply this Boolean and then clean topology and make sure that the shading gonna come back"):
MeshWorks' Apply keeps the twin's mesh as it is just before the cuts bake in (keep_for_apply), the rest it bakes with
them (a Mirror, the bevels above the last) baked into the twin too; Blender's own Apply of a boolean is caught the same
way (a cut gone, the mesh changed). From then on the transfer reads that surface by position — through any cleanup by
hand and every cut after.

With Bool AutoShade off (Ryuu, 2026-11-21: "hushed in the background ... when you turn on auto shade at any time, it's
going to be kicking in"): MeshWorks' Apply keeps that surface all the same on a part it would take, and the timer keeps
it up as with the step on (_hushed_look) — nothing shown: no step, no group, each bevel's face strength as set, the twin
read by nothing. Switched on, the shading is what it would have been with it on from the start.

0.13's first take (c6fea92) had a tag step first in the stack (MW Surface Normal Store) and the twin a hidden child
sharing the object's mesh: the step held every cut from a plain Apply and the shared mesh refused any modifier apply
(Ryuu, 2026-11-05: "at the moment I cannot apply booleans"). A file from then is brought up to this on its next
refresh: the step taken off, the twin out of the scene with a mesh of its own.'''

import hashlib
import json
import math
import os
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

STORE = 'MW Surface Normal Store'     # c6fea92's tag step: taken off wherever it's still there
APPLY = 'MW Surface Normal Apply'
_TEMPLATE = '.%s template' % APPLY   # the Apply group built once ahead of a part's first cut: each part's a copy (_template)
_TWIN_NODE = 'MW twin'                # the Apply group's Object Info: its object the part's twin (_part_apply)
_BASE_NODE = 'MW base twin'           # (v21) its second: a part keeping its surface, as it is minus its live cuts (_keep_base)
BASE_SUFFIX = ' MW Base Twin'
_BT_KEY = 'mw_nt_base'        # on the object, its surface kept: its base twin (a pointer, written by a MeshWorks tool: _keep_base)
_BT_MARK = 'mw_nt_base_of'    # on a base twin: its object's name (not a pointer)
_BT_STACK = 'mw_nt_base_stack'  # on a base twin: its object's stack as its last copy took it (_base_sig)
TAG = 'mw_on_surface'                 # (its attribute)
TAG_GROUP = 'MW Surface Tag'          # (its group)
TWIN_SUFFIX = ' MW Normal Twin'
_FW = '__mod_weightednormals_faceweight'
_ROUND = '.mw_round'          # (halfguard.ROUND: the faces an earlier level's bevel made, kept by MW Round Mark)
_ROUND_PATCH = '.mw_round_patch'   # (halfguard.ROUND_PATCH: of those, its corner patches)
_TWIN_KEY = 'mw_nt_twin'      # on the object: its twin (a pointer: the object keeps it)
_OF_KEY = 'mw_nt_twin_of'     # on the twin: its object's name (not a pointer: one back would keep a deleted object)
_STACK_KEY = 'mw_nt_stack'    # on the object: the stack its twin was copied from
_FSM_KEY = 'mw_nt_fsm'        # on the object: each bevel's face strength before ({modifier: mode}), put back when off
_STASH_KEY = 'mw_nt_stash'    # on the object: its twin's mesh kept — the surface before the cuts that were applied
_CUTS_KEY = 'mw_nt_cuts'      # on the object: its booleans at the last look (one gone, the mesh's counts changed: applied)
_CUTTERS_KEY = 'mw_nt_cutters'  # on the object: those booleans' cutters, as this session knows them (_cutters_noted)
_COUNT_KEY = 'mw_nt_counts'   # on the object: its mesh's vertex and face counts at the last look
_SUBD_KEY = 'mw_nt_subd'      # on the object: its step taken off for a Subdivision Surface (back when it goes)
_AC_KEY = 'mw_ac_subd'        # on the object: a Subdivision Surface's switch ({'on': [viewport, render], 'hid': {name: [v, r]}})
_RENDER_KEY = 'mw_nt_render_off'  # on the object: its step taken out of renders for a renders-only Subdivision Surface
_SNAP_KEY = 'mw_nt_snap_pos'  # on the object: main's vertex positions at stash time — delta against current = what Edit Mode added, which gets grafted onto the twin so a new Ctrl+B bevel has a matching reference (its first form, one [x, y, z] list a vert: read still, taken over at the next write)
_BASE_KEY = 'mw_nt_snap'      # on the object: the same baseline, one flat array (x, y, z a vert, their float32 bits as ints: 12 bytes) — 2026-11-21: the lists took 200 bytes a vert in the file and in every undo step (10 MB on a 50k-face part)
_TOPO_KEY = 'mw_nt_snap_topo'  # on the object: the mesh's counts and faces when the baseline was taken vert for vert (_topology) — none when it wasn't
_MESH_KEY = 'mw_nt_mesh'      # on the object, Bool AutoShade off: the mesh it keeps its surface for (_settle_mesh)
_SNAP_DECIMALS = 4             # rounding for position hashing (4 = 0.1 mm precision at 1 m scale)
_BAND_KEY = '.mw_nt_band'     # face int on the twin's mesh: 1 on a band (_add_bands) — its shading only, never the kept surface
_SIDE_KEY = '.mw_nt_side'     # face int on the object's mesh while its surface is kept: 1 on the kept surface, 2 a wall (an applied cut's, or made from one in Edit Mode), 0 not known (a face made from nothing: Fill; one MW Clean Corners built again)
_ON, _WALL = 1, 2
_REBASE_KEY = 'mw_nt_rebase'  # on the object: an Apply baked into its kept mesh — the next look takes the mesh as the bake left it as the baseline, nothing of it grafted
_FRAME_KEY = 'mw_nt_frame'    # on the object: its matrix at the last look while its surface is kept — the frame its kept mesh and the baseline are in (Blender's own Apply Scale / Set Origin moves the mesh into a new one: _frame_moved)
_EDIT_BASE = 'mw_nt_edit_base'  # (0.4.5 / 0.4.6) on the object in Edit Mode: a pointer at a copy of its twin's mesh made from the timer — 2026-11-24: an undo kept the object, freed the copy, Ctrl+Z crashed; dropped (_old_edit_copies, _edit_drop)
_EDIT_SNAP = 'mw_nt_edit_snap'  # on the object in Edit Mode, with _EDIT_NOTE: the graft's baseline as Edit Mode found it (_BASE_KEY's ints)
_EDIT_TOPO = 'mw_nt_edit_topo'  # and its faces then (_TOPO_KEY; '' for none)
_EDIT_NOTE = 'mw_nt_edit_note'  # on the object in Edit Mode and on its twin's mesh: '<mark>:<session_uid> <verts> <edges> <faces> <corners> <digest>', that mesh as Edit Mode found it (a look's graft only adds to it: cut back to it) — plain values an undo brings back (_edit_found)
_STATE_KEY = 'mw_autoshade'   # on a part: its own Bool AutoShade, 1 on / 0 off (Shift+Q's toggle; its first cut: the new parts') — none before its first cut, or once it's no part any more (not mw_nt_: none of the memory)
_SET_KEY = 'mw_autoshade_set'  # on a part: its own set by hand (Shift+Q's toggle, Q > AutoShade, its step taken off) — kept with its last cut gone too, not only a first cut's
_NEW_KEY = 'mw_autoshade_new'  # on each scene: Bool AutoShade for new parts as this undo step had it, '<_NEW_MARK>:<the scene's session_uid>:1' / ':0' (the preferences aren't undone: _new_parts_undone)
_MUTE_KEY = 'mw_nt_muted'     # on the object: its step muted by Bool AutoShade (a Subdivision Surface, its last cut gone, waiting for a tool) — 1, + 2 / 4 when it showed in the viewport / renders before (_unmute); one hidden by hand has none
_PEND_KEY = 'mw_nt_pending'   # on the object: its AutoShade waiting for the next MeshWorks tool (settle) — kept through a reload
_ADOPT_KEY = 'mw_nt_adopt'    # on the object, Bool AutoShade off: the name of the twin it keeps its surface in from now on, named by the timer (_point) — its pointer written by the next MeshWorks tool
EDGE_MARKS = '.mw_edge_bevel'  # (2026-11-26) Smart Bevel's edge marks: a hidden edge float on the part's mesh, 1 on the edges its MW Edge Bevel takes — on the twin's mesh too (edge_marks)
_FLAT = math.cos(math.radians(1.0))
_GROUP_VERSION = 21           # on the Apply's group (mw_nt_version): built again when it's older
_T_STRAIGHT = 1e-3            # a corner on a straight edge of its face: its two edges this far from a line at most (sine)
_TOL = 1e-3                   # on the surface: within this part of the object's size (its bounding box's diagonal)
_FACING = math.cos(math.radians(30.0))
_ROW_BEND = math.radians(40.0)   # a round's row: bent under this to the faces either side of it (_round_rows)
_FOLD = math.radians(90.0)    # a fold: a face of MW Bevel's turned more than this from one of another kind (_build_apply)
_FOLD_SAME = math.radians(170.0)  # or more than this from one of its own kind (strip and strip, patch and patch)
_SLIVER = math.radians(50.0)  # or more than this from every one (a sliver turned sideways)
_NO_COPY = {'name', 'type', 'show_expanded', 'is_override_data_editable', 'persistent_uid', 'use_pin_to_last',
            'is_active'}


def _ui_only(k):
    '''A modifier setting the interface keeps, nothing the result reads: the active one, a panel open or shut (the
       windowed test Blender's redraws changed them: the twin's stack read as behind when nothing was, 2026-11-05).'''
    return k in _NO_COPY or k.startswith('open_')


def _ot():
    from . import ot
    return ot


# ─── what's what ──────────────────────────────────────────────────────────────

def is_on(obj):
    '''Normal Transfer on obj: its step there, not muted by Bool AutoShade (_MUTE_KEY — one hidden by hand is on).'''
    try:
        return (obj is not None and obj.type == 'MESH' and obj.modifiers.get(APPLY) is not None
                and not obj.get(_MUTE_KEY))
    except ReferenceError:
        return False


def _has_step(obj):
    '''obj's step there, muted or not.'''
    try:
        return obj is not None and obj.type == 'MESH' and obj.modifiers.get(APPLY) is not None
    except ReferenceError:
        return False


def is_twin(obj):
    try:
        return obj is not None and obj.get(_OF_KEY) is not None
    except ReferenceError:
        return False


def is_stashed(obj):
    try:
        return bool(obj.get(_STASH_KEY))
    except ReferenceError:
        return False


def _owner_name(tw):
    v = tw.get(_OF_KEY)
    if isinstance(v, bpy.types.ID):   # (c6fea92's twin: a pointer)
        return v.name
    return v if isinstance(v, str) else None


def _ptr(o):
    '''The twin o points at: one the timer named for it (_ADOPT_KEY, Bool AutoShade off) before its own pointer.'''
    n = o.get(_ADOPT_KEY)
    if n:
        t = bpy.data.objects.get(n)
        if t is not None and is_twin(t):
            return t
    return o.get(_TWIN_KEY)


def _point(o, t):
    '''o's twin set to t — from the timer only named (_ADOPT_KEY, a value; the part kept pointing at the one it had:
       2026-11-21, an older part pointed at a block the last undo step lacked crashed a later Ctrl+Z), the pointer
       written by the next MeshWorks tool (settle: _adopt). A twin the timer made keeps a fake user till then (a save).'''
    if _UPKEEP[0]:
        if o.get(_TWIN_KEY) == t:
            if _ADOPT_KEY in o:
                del o[_ADOPT_KEY]
        elif o.get(_ADOPT_KEY) != t.name:
            o[_ADOPT_KEY] = t.name
        _pend(o)
        return
    if o.get(_TWIN_KEY) != t:
        o[_TWIN_KEY] = t
    if _ADOPT_KEY in o:
        del o[_ADOPT_KEY]
    if t.use_fake_user:
        t.use_fake_user = False


def _adopt(o):
    '''From a MeshWorks tool: the twin the timer named for o (_point) pointed at now; a name left by an undo, gone.'''
    n = o.get(_ADOPT_KEY)
    if n is None:
        return
    t = bpy.data.objects.get(n) if n else None
    if t is not None and is_twin(t):
        _point(o, t)
    else:
        del o[_ADOPT_KEY]


def _pointed(obj):
    '''The twin obj's pointer names (its own, or — a duplicate's — the original's), or None.'''
    try:
        tw = _ptr(obj)
        if isinstance(tw, bpy.types.Object) and tw.name in bpy.data.objects and is_twin(tw):
            return tw
    except ReferenceError:
        pass
    return None


def twin_of(obj):
    '''obj's twin, or None: none made, removed, or another object's (a duplicate's copied pointer names the original's
       twin, while the original still points at it). One whose object was renamed is its still.'''
    tw = _pointed(obj)
    if tw is None:
        return None
    owner = _owner_name(tw)
    if owner != obj.name:
        other = bpy.data.objects.get(owner) if owner else None
        if other is not None and other != obj and _ptr(other) == tw:
            return None
        tw[_OF_KEY] = obj.name
    elif not isinstance(tw.get(_OF_KEY), str):
        tw[_OF_KEY] = obj.name
    return tw


# ─── what the timer may do ─────────────────────────────────────────────────────
# A timer or a handler runs outside any undo step, and memfile undo keeps an ID whose data is the same in the two steps
# it goes between as it is in memory. 2026-11-21: the timer pointed old IDs at blocks it had just made (a part at its
# new twin, a twin at a new mesh, a step at a new group, a twin's Array at a new pivot); an undo kept the old ID, freed
# the block, and the next undo read it: Ryuu's Blender crashed (0x20). So from the timer: values, geometry into a mesh
# that's there, a step muted or shown, a pointer cleared, a block nothing uses removed — and a pointer written only to
# an ID its owner holds already. The rest is done by a MeshWorks tool before it finishes (settle; a cancelled one takes
# back what it made: retire_added); till then the part waits (_PENDING, its mark _PEND_KEY).

_UPKEEP = [False]    # in the timer: in place only (_structure)
_FRESH = set()       # names of the twins this timer run made (new blocks: set up whole in the same run)
_PENDING = set()     # names of the parts waiting for the next MeshWorks tool (settle)
_PEND_SCAN = [True]  # their marks to read back first (a file opened, MeshWorks turned on, an undo)
_HELD = set()        # Face to Bool's targets while its preview runs: no look at all (note_cut's preview)
_AFTER_SETTLE = []   # what else waits for a MeshWorks tool (__init__: a mesh added into MW Cutters)


class _Later(Exception):
    '''Structure asked for from the timer: the part waits for the next MeshWorks tool (_pend).'''


def _pend(obj, mute=False):
    '''obj waits for the next MeshWorks tool's settle; mute: its step muted till then (its shading could be wrong).'''
    try:
        _PENDING.add(obj.name)
        if obj.get(_PEND_KEY) != 1:
            obj[_PEND_KEY] = 1
        if mute:
            _mute(obj)
    except (ReferenceError, AttributeError, TypeError):
        pass


def _unpend(obj):
    _PENDING.discard(obj.name)
    if _PEND_KEY in obj:
        del obj[_PEND_KEY]


def _structure(obj, mute=False):
    '''A block made, a pointer written or a block in use removed for obj: from the timer obj waits (_pend) and the work
       stops there (_Later); from a MeshWorks tool, go on.'''
    if _UPKEEP[0]:
        _pend(obj, mute)
        raise _Later()


def _mute(obj):
    '''obj's step muted by Bool AutoShade (a value: the timer may), what it showed noted for _unmute.'''
    m = obj.modifiers.get(APPLY)
    if m is None:
        return False
    if not obj.get(_MUTE_KEY):
        obj[_MUTE_KEY] = 1 | (2 if m.show_viewport else 0) | (4 if m.show_render else 0)
    if m.show_viewport:
        m.show_viewport = False
    if m.show_render:
        m.show_render = False
    return True


def _unmute(obj):
    '''obj's step shown again as it was before _mute.'''
    v = obj.get(_MUTE_KEY)
    if not v:
        return False
    del obj[_MUTE_KEY]
    m = obj.modifiers.get(APPLY)
    if m is not None:
        if m.show_viewport != bool(v & 2):
            m.show_viewport = bool(v & 2)
        if m.show_render != bool(v & 4):
            m.show_render = bool(v & 4)
    return True


def _ids_of(owner):
    '''The session pointers of the IDs owner's modifiers and constraints point at, its data with them: what the timer
       may point it at again (_sync_twin).'''
    out = set()
    if owner.data is not None:
        out.add(owner.data.as_pointer())
    for m in owner.modifiers:
        out.update(v.as_pointer() for v in _id_ptrs(m).values())
    for c in owner.constraints:
        t = getattr(c, 'target', None)
        if t is not None:
            out.add(t.as_pointer())
    return out


def _id_ptrs(m):
    '''Each ID a modifier points at, {setting: ID}: its own (an Array's offset object and caps, a Mirror's object, a
       Geometry Nodes group) and each Geometry Nodes input that takes one.'''
    out = {}
    for p in m.bl_rna.properties:
        if p.type == 'POINTER' and not p.is_readonly:
            try:
                v = getattr(m, p.identifier)
            except Exception:
                continue
            if isinstance(v, bpy.types.ID):
                out[p.identifier] = v
    if m.type == 'NODES' and m.node_group is not None:
        for key, ins in _inputs(m):
            v = _input_value(ins, key)
            if isinstance(v, bpy.types.ID):
                out['input ' + key] = v
    return out


# ─── on / off: each part its own ───────────────────────────────────────────────
# 2026-11-21: the toggle was the scene's — switched on, every part with cuts in the scene got it, off it came off all of
# them, a file opened with one part on came up on for all, and a part in two scenes went by whichever had it on.

def new_parts_on():
    '''Bool AutoShade for new parts: a part's first cut takes it (_state_noted) — the preferences' (autoshade_kept), off
       as installed.'''
    from .qui import _prefs
    p = _prefs()
    return bool(getattr(p, 'autoshade_kept', False)) if p is not None else False


def set_new_parts(on):
    '''Bool AutoShade for new parts set, kept with the preferences (Save Preferences takes it to the next start) — and
       noted on every scene, for an undo to take back (_new_parts_undone). The parts there as MeshWorks was turned on
       given their own first (_old_noted), while the new parts' are still as then.'''
    on = bool(on)
    if _OLD[0] is _UNREAD:
        _old_noted()   # (2026-11-22: left for the first look, a part made after the turn-on and before that look counted as there before it)
    _note_new_parts(on)
    from .qui import _prefs
    p = _prefs()
    if p is None or bool(getattr(p, 'autoshade_kept', False)) == on:
        return
    try:
        setattr(p, 'autoshade_kept', on)   # (setattr: a dict set on the preferences crashes a fresh install)
        bpy.context.preferences.is_dirty = True
    except Exception as e:
        print(F'MeshWorks: keeping Bool AutoShade skipped: {e}')


_NEW_SEEN = [None]   # the new parts' Bool AutoShade as last noted on the scenes (an undo changing it went past a click)
_NEW_MARK = [os.urandom(8).hex()]   # what the scenes' copies of it are noted under: new as each file opens (_states_on_load), where its undo history starts, and as MeshWorks is turned on


def _note_new_parts(on):
    '''on noted on every scene as the new parts' Bool AutoShade (_NEW_KEY), under this file's mark (_NEW_MARK) and the
       scene's own session id: each undo step holds it as it was.'''
    b = 1 if on else 0
    _NEW_SEEN[0] = bool(on)
    for s in bpy.data.scenes:
        try:
            if s.library is None:
                v = F'{_NEW_MARK[0]}:{s.session_uid}:{b}'
                if s.get(_NEW_KEY) != v:
                    s[_NEW_KEY] = v
        except Exception:
            pass


def _noted_new_parts():
    '''The new parts' Bool AutoShade the scenes note (the scene worked in first), None where none does — only a copy
       noted since this file opened (_NEW_MARK) on that scene itself (its session id: an undo keeps it, an appended
       scene gets a new one), never a linked scene's: 2026-11-21: a scene appended or linked from another file kept the
       copy that file was saved with, and an undo made in it that went past no click switched new parts to that (the
       preferences auto-save kept it); one appended from a copy of this file (Save Copy, the autosave, a .blend1) still
       did with the mark alone.'''
    sc = getattr(bpy.context, 'scene', None)
    for s in ([sc] if sc is not None else []) + list(bpy.data.scenes):
        if s.library is not None:
            continue
        v = s.get(_NEW_KEY)
        pre = F'{_NEW_MARK[0]}:{s.session_uid}:'
        if isinstance(v, str) and v.startswith(pre) and v[len(pre):] in ('0', '1'):
            return v[len(pre):] == '1'
    return None


def own_on(obj):
    '''obj's own Bool AutoShade: True on, False off, None not set yet (its first cut not looked at). One from before
       per-object states: on with its step (or with it aside for a Subdivision Surface).'''
    v = obj.get(_STATE_KEY)
    if v is not None:
        return bool(v)
    if is_on(obj) or obj.get(_SUBD_KEY):
        return True
    return None


def is_part(obj):
    '''An object with its own Bool AutoShade: a solid mesh with cuts or a kept surface — never a cutter, a twin, or
       linked (the object or its mesh).'''
    try:
        return obj is not None and obj.data is not None and obj.data.library is None and _wants(obj, subd_ok=True)
    except (ReferenceError, AttributeError):
        return False


def _kept_own(obj):
    '''obj no part any more (its last cut gone, nothing kept) that keeps its own Bool AutoShade set by hand (_SET_KEY)
       for its next cut — Shift+Q's toggle shows and sets it as a part's: 2026-11-21: it showed the new parts' and a
       click passed it by, so its next cut (or a Shift+D copy's first) ignored what the row showed.'''
    try:
        return bool(obj is not None and obj.get(_SET_KEY) and _STATE_KEY in obj and obj.type == 'MESH'
                    and obj.library is None and obj.data is not None and obj.data.library is None
                    and not is_twin(obj) and _solid(obj))
    except (ReferenceError, AttributeError):
        return False


def set_own(obj, on):
    '''obj's own Bool AutoShade switched on / off and kept on it (_STATE_KEY): no look, cut, Apply or file load switches
       it back, the other parts keep theirs. Under a Subdivision Surface on waits for it to go, as the step would; with
       no cut (_kept_own) only noted for its next one. Whether obj is a part (or one of those).'''
    v = 1 if on else 0
    if not is_part(obj):
        if not _kept_own(obj):
            return False
        if obj.get(_STATE_KEY) != v:
            obj[_STATE_KEY] = v   # (nothing to put on till its next cut)
        if not on and (is_on(obj) or obj.get(_SUBD_KEY)):
            disable(obj)   # (2026-11-21: its step left aside for a Subdivision Surface switched it on again when that went)
        return True
    if obj.get(_STATE_KEY) != v:
        obj[_STATE_KEY] = v
    _set_by_hand(obj)
    if on and not is_on(obj):
        enable(obj)   # (under a Subdivision Surface all set up, muted: shown again in place as it goes)
    elif not on and (_has_step(obj) or obj.get(_SUBD_KEY)):
        disable(obj)   # (a muted step too: off for good)
    return True


def _set_by_hand(obj):
    '''obj's own Bool AutoShade marked as set by hand (_SET_KEY): it stays with its last cut gone — 2026-11-21: dropped
       then (_state_noted), a part switched off took the new parts' on at its next cut.'''
    if obj.get(_SET_KEY) != 1:
        obj[_SET_KEY] = 1


def switch_parts(objs, on):
    '''Shift+Q's Bool AutoShade clicked to on / off: each part among objs (the selected objects) set so (set_own), and
       new parts with them (set_new_parts). How many parts it set.'''
    n = 0
    _BUSY[0] = True
    try:
        for o in objs:
            try:
                n += bool(set_own(o, on))
            except Exception as e:
                print(F'MeshWorks: Bool AutoShade on {o.name} skipped: {e}')
    finally:
        _BUSY[0] = False
    set_new_parts(on)
    return n


def shown_on(context):
    '''What Shift+Q's Bool AutoShade shows, blue on / grey off: the active object's own when it's a selected part (or
       keeps one set by hand for its next cut: _kept_own), else the new parts' (an active part not selected isn't what a
       click sets).'''
    o = getattr(context, 'active_object', None)
    try:
        if o is not None and o.select_get() and (is_part(o) or _kept_own(o)):
            v = own_on(o)
            if v is not None:
                return v
    except (ReferenceError, RuntimeError):
        pass
    return new_parts_on()


_OLD = [None]   # session ids of the parts there as MeshWorks was turned on with a file open: their own given first
_UNREAD = object()   # (_OLD from register till the first look reads the parts — 2026-11-21: read in register, inside addon_utils' RestrictBlend, it was always None)


def _parts_now():
    '''The session ids of the parts with no state of their own yet, read at the first look after MeshWorks is turned
       on (_UNREAD) — None when bpy.data can't be read (RestrictBlend).'''
    try:
        return {o.session_uid for o in bpy.data.objects
                if o.type == 'MESH' and _STATE_KEY not in o and (_has_cuts(o) or is_stashed(o))}
    except Exception:
        return None


def _note_states(old=None):
    '''Each part from before per-object states (no _STATE_KEY) takes its own from its step — on with it (or with it
       aside for a Subdivision Surface), off without (a kept surface then kept up unseen) — so nothing is switched on as
       a file opens or MeshWorks is turned on with one (2026-11-21: a file with any part on came up on, and every part
       with cuts in its scenes got it); one cut later takes the new parts' at its first cut (_state_noted). old: only
       these (session ids: _OLD), else every one (a file opened).'''
    cutters = set()   # (one pass: _is_cutter looks through every object for each one)
    for o in bpy.data.objects:
        if o.type != 'MESH':
            continue
        for m in o.modifiers:
            if m.type != 'BOOLEAN':
                continue
            if getattr(m, 'operand_type', 'OBJECT') == 'COLLECTION':
                if m.collection is not None:
                    cutters.update(c.as_pointer() for c in m.collection.all_objects if c != o)
            elif m.object is not None and m.object != o:
                cutters.add(m.object.as_pointer())
    for o in list(bpy.data.objects):
        try:
            if (o.type == 'MESH' and _STATE_KEY not in o and (old is None or o.session_uid in old)
                    and o.library is None and o.data is not None and o.data.library is None and not is_twin(o)
                    and (_has_cuts(o) or is_stashed(o)) and o.as_pointer() not in cutters):
                o[_STATE_KEY] = 1 if (is_on(o) or o.get(_SUBD_KEY)) else 0
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade state on {o.name} skipped: {e}')


def _old_noted():
    '''The parts there as MeshWorks was turned on given their own, once (again after an undo to a step from before
       it: _new_parts_undone) — before any first cut is told from them or the new parts' change (set_new_parts). The
       new parts' aren't noted here (2026-11-22: written outside any undo step, the copy stayed on a scene an undo kept,
       so a step from before the turn-on read as noted); a file open (_states_on_load) or a click notes them.'''
    old = _OLD[0]
    if old is _UNREAD:
        old = _parts_now()   # (MeshWorks just turned on: the parts read here, as register can't)
        if old is None:
            return
    if old is not None:
        _OLD[0] = None
        if old:
            _note_states(old)


_NOT_PARTS = set()   # session ids of the meshes with cuts a look found no part (a cutter with a boolean of its own: a Union fill's hole, an Inset's helper) — not looked at again till the number of objects changes (_tick)


def _state_look(o):
    '''o's own Bool AutoShade wants a look (note_updates): a first cut not looked at yet (not one found a cutter — a G
       of a Union fill's hole cost a look with a scan of every object at each mouse move, 2026-11-21), a part on without
       its step, a mesh no part any more still noting one from its first cut.'''
    v = o.get(_STATE_KEY)
    cut = _has_cuts(o) or is_stashed(o)
    if v is None:
        return cut and o.session_uid not in _NOT_PARTS
    return bool(v) if cut else _SET_KEY not in o


def _taken_off(o):
    '''o's step gone while it's on by its own, not by switching it off (on sets _FSM_KEY, only disable takes it away):
       taken off by hand — the X on MW Surface Normal Apply, the rest still there (a live cut, or the rest of the stack
       as the twin last copied it): off from now on, not put straight back. Not a bake of the whole stack (Object >
       Convert > Mesh, Visual Geometry to Mesh): that part stays on, its step back on what the bake left.'''
    if _FSM_KEY not in o:
        return False
    if _has_cuts(o):
        return True
    sig = o.get(_STACK_KEY)
    return sig not in (None, '', '[]') and sig == _stack_sig(o)


def _state_noted(o):
    '''o's own Bool AutoShade at a look: a first cut takes the new parts' (on with a step it came with: an append, a
       copied stack); a mesh no part any more — its last cut gone with nothing kept: a draw cancelled, its cutters
       deleted — drops one its first cut gave, its next cut a first one again (else a draw cancelled kept the new parts'
       of then, and the cut after it ignored the toggle as it showed); one set by hand it keeps (_SET_KEY).'''
    v = o.get(_STATE_KEY)
    if v is None:
        if is_part(o):
            o[_STATE_KEY] = 1 if (is_on(o) or o.get(_SUBD_KEY) or new_parts_on()) else 0
        elif _has_cuts(o) or is_stashed(o):
            _NOT_PARTS.add(o.session_uid)   # (a cutter with a boolean of its own: _state_look)
    elif o.library is None and _SET_KEY not in o and not (_has_cuts(o) or is_stashed(o)):
        del o[_STATE_KEY]


def note_cut(obj, preview=False, added=None):
    '''A MeshWorks cut just put on obj (ot._sort_cut_target): a first cut's Bool AutoShade noted now, in the cut's own
       undo step — 2026-11-21: noted from the timer after it, so Ctrl+Z of a Shift+Q click made right after a
       Ctrl+numpad cut gave the part the new parts' as the click had left them. Its AutoShade put on in that step too,
       with every part waiting for a tool (settle) — 2026-11-21: the timer put it on after the cut's undo step, and
       Ctrl+Z crashed. added: a cut that's still running (a draw, Q > Bool's modal) — only what's missing made
       (_enable_live), what the part had noted in added for a cancel to put back (retire_added), the rest settled as it
       finishes (settle(added=...)). preview: Face to Bool's live preview — no AutoShade on it, nothing looked at till
       its click (held).'''
    try:
        if obj is None or obj.type != 'MESH' or is_twin(obj) or obj.library is not None:
            return
        if preview:
            _HELD.add(obj.name)
            return
        _HELD.discard(obj.name)
        _state_noted(obj)
        if added is None:
            settle([obj])
        elif own_on(obj) and _wants(obj, subd_ok=True):
            if all(e[0] != obj.name for e in added):
                added.append((obj.name, _snapshot(obj)))
            _enable_live(obj)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade on {getattr(obj, "name", "?")} skipped: {e}')


def _has_cuts(obj):
    return any(m.type == 'BOOLEAN' for m in obj.modifiers)


def _cut_names(obj):
    return [m.name for m in obj.modifiers if m.type == 'BOOLEAN']


def _cutter_ids(obj):
    '''Each boolean's cutter (as _cut_names lists them) by this session's id of it — the same through a rename and an
       undo, a new one after a file load — None with none.'''
    out = []
    for m in obj.modifiers:
        if m.type == 'BOOLEAN':
            c = m.collection if getattr(m, 'operand_type', 'OBJECT') == 'COLLECTION' else m.object
            out.append(getattr(c, 'session_uid', None) if c is not None else None)
    return out


_RUN = os.urandom(8).hex()   # this session's own mark (_cutters_mark)


def _cutters_mark(obj):
    '''What obj's cutters are noted under: this session, obj's id in it (another after a file load, on a copy).'''
    return F'{_RUN}:{getattr(obj, "session_uid", "")}'


def _cutters_noted(obj, before):
    '''The cutters noted with before (obj's booleans at the last look) — None when they can't tell: noted before a file
       load, by another session or on the object obj was copied from, or none noted (a file from before them).'''
    try:
        d = json.loads(obj.get(_CUTTERS_KEY, ''))
        ids = d['ids'] if d['at'] == _cutters_mark(obj) else None
    except (TypeError, ValueError, KeyError):
        return None
    return ids if isinstance(ids, list) and len(ids) == len(before) else None


def _note_cutters(obj, ids):
    v = json.dumps({'at': _cutters_mark(obj), 'ids': ids})
    if obj.get(_CUTTERS_KEY) != v:
        obj[_CUTTERS_KEY] = v


def _counts(obj):
    '''obj's mesh's vertex and face counts — None in Edit Mode (its mesh is the one from before till it leaves).'''
    if obj.mode == 'EDIT':
        return None
    return [len(obj.data.vertices), len(obj.data.polygons)]


def _note_counts(obj):
    c = _counts(obj)
    if c is not None:
        obj[_COUNT_KEY] = c


def _wants(obj, subd_ok=False, cut=False):
    '''An object Bool AutoShade puts the transfer on: a solid mesh with cuts, or with a kept surface (cuts applied) —
       not a cutter, not a twin, not linked. subd_ok: one with a Subdivision Surface too (on, it takes the transfer
       and steps it aside at once). cut: a cut a tool bakes into its mesh, no boolean of it there, counts as one (Face
       to Bool's pocket).'''
    if obj is None or obj.type != 'MESH' or obj.library is not None or is_twin(obj):
        return False
    if not (cut or _has_cuts(obj) or is_stashed(obj)):
        return False
    if _subd(obj)[0] and not subd_ok:
        return False   # (a Subdivision Surface shades it: _step_aside)
    try:
        return not _ot()._is_cutter(obj)
    except Exception:
        return obj.display_type not in {'WIRE', 'BOUNDS'}


def _hushed(obj):
    '''Bool AutoShade off on obj with its surface kept all the same (Ryuu, 2026-11-21: "hushed in the background ... so
       when you turn on auto shade at any time, it's going to be kicking in"): a kept surface, no step, no Subdivision
       Surface holding it aside — kept up unseen (_hushed_look), its twin read by nothing.'''
    try:
        return (obj is not None and obj.type == 'MESH' and obj.library is None and is_stashed(obj)
                and not is_twin(obj) and obj.modifiers.get(APPLY) is None and not obj.get(_SUBD_KEY))
    except ReferenceError:
        return False


def _solid(obj):
    '''obj no cutter (_wants' test).'''
    try:
        return not _ot()._is_cutter(obj)
    except Exception:
        return obj.display_type not in {'WIRE', 'BOUNDS'}


def _live(obj):
    '''obj gets the view layer's updates, so a look after each change to its mesh: in this view layer, not disabled in
       viewports, in at least one collection that isn't excluded or disabled (itself or a parent) — shown, hidden (H)
       or in a collection hidden with its eye: those are still evaluated (2026-11-21: the eye one was taken for one with
       no updates — a part there got the whole mesh grafted on as an island through its copy's Origin to Selection, a
       deleted part's memory went to none of its copies there). Not one disabled in viewports, excluded, or only in
       another scene (2026-11-21, 5.3: no update reaches those).'''
    try:
        vl = bpy.context.view_layer
        if vl.objects.get(obj.name) != obj or obj.hide_viewport:
            return False
        alive = set()

        def walk(lc, dead):
            dead = dead or lc.exclude or lc.collection.hide_viewport
            if not dead:
                alive.add(lc.collection.as_pointer())
            for ch in lc.children:
                walk(ch, dead)

        walk(vl.layer_collection, False)
        return any(c.as_pointer() in alive for c in obj.users_collection)
    except (AttributeError, RuntimeError, ReferenceError):
        return False


def _subd(obj):
    '''(shown in the viewport, in renders): a Subdivision Surface (or Multiresolution) on obj that subdivides there —
       switched on, its levels above 0 (Ctrl + 1 / 2 / 3 add one, Ctrl + 0 leaves it at 0: no subdivision).'''
    v = r = False
    for m in obj.modifiers:
        if m.type in {'SUBSURF', 'MULTIRES'}:
            v = v or (m.show_viewport and m.levels > 0)
            r = r or (m.show_render and m.render_levels > 0)
    return v, r


def _step_aside(obj):
    '''A Subdivision Surface on obj: the transfer's step taken off, the twin and its kept surface left for it to come
       back when the Subdivision Surface goes (Ryuu, 2026-11-05: support loops and a Subdivision Surface shade clean on
       their own — the transfer put a hard line where each rounded edge starts, 648 creases on his sphere, none
       without it — "Yes, fix it ... and nuke it when subd is removed"). Muted, not taken off: 2026-11-21, taken off
       from the timer and made again when the Subdivision Surface went, outside any undo step (_mute).'''
    _mute(obj)
    if not obj.get(_SUBD_KEY):
        obj[_SUBD_KEY] = True


def _is_planar(m):
    return m.type == 'DECIMATE' and m.name.startswith(_ot()._CLEAN_PLANAR)


def _subd_targets(obj):
    """What a Subdivision Surface actively hides when switched on: only MW Clean
       Planar (the n-gons it makes right before it warp the subdivided surface —
       his sphere's hole streaky and dented in Object Mode, clean in Edit Mode
       where it doesn't run). Bevels used to be hidden too (Ryuu, 2026-11-05:
       "it will automatically flip to subdivision, hash the bevel"), but 2026-11-17
       he reversed that call: people shouldn't typically run Bevel + Subdivision
       together, but they can if they know what they're doing (a procedural bevel
       that secures loops before a subdivision smooths the cage) — so MW no longer
       auto-hides the bevel."""
    return [m for m in obj.modifiers if _is_planar(m)]


def _clean_aside(obj):
    """A Subdivision Surface switched on (Ctrl + 1 / 2 / 3, or added): the mesh flips to it — _subd_targets hidden, Bool
       AutoShade's step off (_step_aside); switched off (Ctrl + 0, or removed): back as they were (Ryuu, 2026-11-05:
       "press Ctrl+1, 2, or 3, it will automatically flip to subdivision, hash the bevel, and hash the other nodes").
       Only at the switch, the viewport and renders each on their own: a bevel shown again by hand under it stays (bevel
       and subdivision both), one hidden by hand before stays hidden."""
    sub = list(_subd(obj))
    try:
        st = json.loads(obj.get(_AC_KEY, '{}'))
    except (TypeError, ValueError):
        st = {}
    if 'hid' not in st:   # (its first form: {name: [viewport, render]}, kept while the Subdivision Surface was on)
        st = {'on': [any(h[0] for h in st.values()), any(h[1] for h in st.values())] if st else [False, False],
              'hid': st}
    was = list(st.get('on', [False, False]))
    hid = {n: list(h) for n, h in st.get('hid', {}).items()}
    before = json.dumps(st, sort_keys=True)
    for k, attr in ((0, 'show_viewport'), (1, 'show_render')):
        if sub[k] and not was[k]:
            for m in _subd_targets(obj):
                if getattr(m, attr):
                    setattr(m, attr, False)
                    hid.setdefault(m.name, [False, False])[k] = True
        elif not sub[k] and was[k]:
            for name, h in hid.items():
                m = obj.modifiers.get(name)
                if h[k] and m is not None:
                    setattr(m, attr, True)
                h[k] = False
    hid = {n: h for n, h in hid.items() if (h[0] or h[1]) and obj.modifiers.get(n) is not None}
    st = {'on': sub, 'hid': hid}
    if json.dumps(st, sort_keys=True) != before:
        if hid or any(sub):
            obj[_AC_KEY] = json.dumps(st)
        elif _AC_KEY in obj:
            del obj[_AC_KEY]


def flip_to_bevel(obj):
    """Q > Bevel on a mesh switched to a Subdivision Surface: back to the bevel — its Subdivision Surfaces removed (a
       Multiresolution only hidden: it holds sculpting), what the switch hid shown again, Bool AutoShade's step back
       (Ryuu, 2026-11-05: "if subdivision is added, it is going to literally replace the bevel ... And if you click on a
       bevel, it's going to [switch back]"). Removed, not hidden: Ctrl + 1 / 2 / 3 can't show a hidden one again.
       Whether it flipped."""
    if not any(_subd(obj)):
        return False
    # (only a mesh the switch flipped: a bevel it hid still hidden — one shown again by hand under the Subdivision
    # Surface is bevel and subdivision both, on purpose: Q > Bevel there adjusts the bevel and leaves the subdivision)
    try:
        st = json.loads(obj.get(_AC_KEY, '{}'))
    except (TypeError, ValueError):
        st = {}
    hid = st.get('hid', st) if isinstance(st, dict) else {}
    ot = _ot()
    flipped = False
    for name, h in hid.items():
        m = obj.modifiers.get(name)
        if m is not None and ot._closing_bevel(m) and isinstance(h, list) and h and h[0] and not m.show_viewport:
            flipped = True
    if not flipped:
        return False
    for m in list(obj.modifiers):
        if m.type == 'SUBSURF':
            obj.modifiers.remove(m)
        elif m.type == 'MULTIRES':
            m.show_viewport = m.show_render = False
    _clean_aside(obj)
    if obj.get(_SUBD_KEY) and not _subd(obj)[0]:
        _note_applied(obj)
        enable(obj)
    return True


def _note_applied(obj):
    '''A cut gone with the mesh's vertex or face count changed was applied (Blender's own Apply of the boolean — a
       cancelled cut can touch the mesh too, its counts it doesn't): the twin's mesh, from before it, kept from then on;
       one already kept takes the mesh as the Apply left it as the graft's new baseline (_REBASE_KEY: what it baked is
       no Edit Mode change). On a kept surface a cut is told by its cutter too: a new one can take the name of one gone
       before a look saw it go. The cuts, their cutters and the counts noted for the next look. Whether obj's surface
       is kept.'''
    stashed = is_stashed(obj)
    cuts = _cut_names(obj)
    ids = _cutter_ids(obj)
    try:
        before = json.loads(obj.get(_CUTS_KEY, '[]'))
    except (TypeError, ValueError):
        before = []
    counts = _counts(obj)
    was = obj.get(_COUNT_KEY)
    was = list(was) if was is not None else None
    gone = set(before) - set(cuts)
    if not gone and stashed:
        # (a script: Blender's own Apply of 'MW Bool', a new cut named 'MW Bool' again, no look between — by name
        # nothing went, Q > Apply or the look took the bake for an Edit Mode change: 2026-11-20, the baked cut's walls
        # went into the kept surface, 29.95 deg off the live look. Names alone after a file load; and only on a kept
        # surface: a cutter swapped along with a change of the mesh never locks one onto a part's live cuts)
        noted = _cutters_noted(obj, before)
        if noted is not None:
            gone = set(zip(before, noted)) - set(zip(cuts, ids))
    first_in_edit = counts is None and obj.name not in _EDIT_SEEN
    if counts is None:
        _EDIT_SEEN.add(obj.name)
    else:
        _EDIT_SEEN.discard(obj.name)
    if gone and counts is not None and was is not None and counts != was:
        if stashed:
            obj[_REBASE_KEY] = 1
        else:
            # (a first surface kept: any side marks on the mesh came from elsewhere — a cutter whose surface MeshWorks'
            # Apply kept brings its own onto the new walls, mostly 'surface'. 2026-11-21: trusted, the first look marked
            # only the faces with none and a wall edited later went into the kept surface. Gone, it marks every face)
            me = obj.data
            a = me.attributes.get(_SIDE_KEY) if me is not None and not me.is_editmode else None
            if a is not None:
                me.attributes.remove(a)
            obj[_STASH_KEY] = True
            stashed = True
    elif gone and stashed and first_in_edit and was is not None and obj.data is not None:
        # (the first look of an Edit Mode visit: its mesh is still the one Edit Mode was made from — after Blender's
        # own Apply with no look between (a script, a macro) the one the Apply left. Missed here, the cut's name went
        # and the bake was read at Tab out as an Edit Mode change: 2026-11-19, its walls and floor grafted, 4.96 deg off
        # the same Apply looked at in Object Mode. Only the visit's first look — a tool can write the mesh Edit Mode
        # works on into it later (update_from_editmode) — and only a kept surface: a first stash waits for Object Mode)
        if [len(obj.data.vertices), len(obj.data.polygons)] != was:
            obj[_REBASE_KEY] = 1
    if cuts != before:
        obj[_CUTS_KEY] = json.dumps(cuts)
    _note_cutters(obj, ids)
    if counts is not None and counts != was:
        obj[_COUNT_KEY] = counts
    return stashed


# ─── the twin ─────────────────────────────────────────────────────────────────

def _twin_skips(m):
    '''Not on the twin: the cuts, what cleans them up, the transfer's own steps.'''
    ot = _ot()
    try:
        half = ot._half_kind(m)
    except Exception:
        half = None
    return (m.type == 'BOOLEAN' or ot._clean_kind(m) is not None or m.name in (STORE, APPLY)
            or half == getattr(ot, '_HALF_GUARD', None))


def _inputs(mod):
    ins = getattr(getattr(mod, 'properties', None), 'inputs', None)
    if ins is None or mod.node_group is None:
        return []
    return [(it.identifier, ins) for it in mod.node_group.interface.items_tree
            if getattr(it, 'in_out', '') == 'INPUT' and it.socket_type != 'NodeSocketGeometry']


def _input_value(ins, key):
    try:
        return ins[key]['value']
    except Exception:
        try:
            return getattr(ins, key).value
        except Exception:
            return None


def _copy_mod(src, dst_obj):
    d = dst_obj.modifiers.new(src.name, src.type)
    for p in src.bl_rna.properties:
        k = p.identifier
        if p.is_readonly or _ui_only(k):
            continue
        try:
            setattr(d, k, getattr(src, k))
        except Exception:
            pass
    if src.type == 'NODES' and src.node_group is not None:
        d.node_group = src.node_group
        di = getattr(getattr(d, 'properties', None), 'inputs', None)
        for key, si in _inputs(src):
            v = _input_value(si, key)
            if v is None or di is None:
                continue
            try:
                di[key]['value'] = v
            except Exception:
                try:
                    getattr(di, key).value = v
                except Exception:
                    pass
    return d


def _value_sig(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, bpy.types.ID):
        return 'ID:' + v.name
    try:
        return [round(x, 6) if isinstance(x, float) else x for x in v]
    except TypeError:
        return str(v)


def _stack_sig(obj, anim=None):
    '''What the twin is copied from: every modifier it takes, each setting — compared after an update. Not a setting
       obj's animation or drivers set (anim: _anim_mask): the twin follows those by itself (_drive_twin) — 2026-11-25:
       a keyed MW Bevel width read as a new stack at every frame.'''
    return json.dumps(_stack_rows(obj, anim=anim), default=str)


def _stack_rows(obj, every=False, anim=None):
    '''_stack_sig's rows: each modifier the twin takes (every: each one obj has), its settings — none in anim (obj's
       own _anim_mask when not given; an array's animated parts None).'''
    if anim is None:
        anim = _anim_mask(obj)
    out = []
    for m in obj.modifiers:
        if not every and _twin_skips(m):
            continue
        row = [m.name, m.type]
        skip = anim.get(m.name)
        for p in m.bl_rna.properties:
            k = p.identifier
            if p.is_readonly or _ui_only(k) or k == 'face_strength_mode':
                continue
            try:
                v = _value_sig(getattr(m, k))
            except Exception:
                continue
            if skip and k in skip:
                if not (getattr(p, 'is_array', False) and isinstance(v, list)):
                    continue
                v = [None if i in skip[k] else x for i, x in enumerate(v)]
            row.append((k, v))
        if m.type == 'NODES':
            row += [(key, _value_sig(_input_value(ins, key))) for key, ins in _inputs(m)
                    if not (skip and key in skip)]
        out.append(row)
    return out


_SYNCED_KEY = 'mw_nt_synced'   # on the twin: its part's stack and its own as its last copy left them, one digest (_stack_key) — saved with it, undone with it
_SYNCED = {}   # each twin's session id: its part's _stack_sig when its own stack was last copied or read as what a copy makes of that one (a look reads it no further till an undo, a cancel or a file opened)


def _stack_key(sig, mine):
    '''A part's _stack_sig and its twin's own rows (JSON) in one digest — what _SYNCED_KEY keeps (a stack's settings run
       to kilobytes).'''
    return hashlib.blake2b((sig + '\n' + mine).encode('utf-8'), digest_size=16).hexdigest()


def _twin_rows(obj):
    '''obj's _stack_rows as its twin holds them once copied: MW Smooth by Angle, then MW Weighted Normal, last
       (_sync_twin's _enforce_tail_order).'''
    rows = _stack_rows(obj)
    for n in ('MW Smooth by Angle', 'MW Weighted Normal'):
        i = next((k for k, r in enumerate(rows) if r[0] == n), None)
        if i is not None:
            rows.append(rows.pop(i))
    return rows


def _stack_behind(obj, tw, look=False):
    '''tw's stack behind obj's: copied from an older one (the note, _STACK_KEY), or its own modifiers not what a copy
       makes of obj's now — 2026-11-24: only the note was read; a cut cancelled on a part scaled but not applied put
       the note from before back while the twin kept the cut's doubled MW Bevel width (bands on every bevel up to
       21 deg, Q > AutoShade "already up to date"), and Sort Modifiers sorted a twin's Solidify under its Array. A twin
       as its last copy left it counts as copied (_SYNCED_KEY: a setting no copy carries over, a vertex group its mesh
       doesn't have, never copies it again, the file opened again too). look: the timer's — a twin read as obj's since
       obj's stack last changed isn't read again till an undo, a cut cancelled or a file opened (_SYNCED: read at every
       look, a 10-modifier part's look took 0.8 ms, not 0.4). What obj's animation sets read on neither side: its
       value moves at every frame, the twin's follows it by a driver (_drive_twin).'''
    anim = _anim_mask(obj)
    sig = _stack_sig(obj, anim)
    if obj.get(_STACK_KEY) != sig or any(m.type == 'BEVEL' and m.face_strength_mode != 'FSTR_ALL'
                                         for m in tw.modifiers):
        return True
    if look and _SYNCED.get(tw.session_uid) == sig:
        return False
    mine = json.dumps(_stack_rows(tw, every=True, anim=anim), default=str)
    if tw.get(_SYNCED_KEY) != _stack_key(sig, mine) and mine != json.dumps(_twin_rows(obj), default=str):
        return True
    _SYNCED[tw.session_uid] = sig
    return False


# ─── animated settings: the twin follows them by drivers ───────────────────────
# 2026-11-25: a keyed or driven modifier value (MW Bevel's width, an Array's count, a Solidify's thickness) moved on the
# part at every frame while its twin kept the value of its last look — no look runs on a frame change, and a copy takes
# values, not keys: the bevels and the rims of the cuts shaded in streaks on every other frame (29 deg at the far one),
# an Array's new copies had no AutoShade, a render was wrong the same way. Each such setting is driven on the twin by
# the part's own (_drive_twin, by a MeshWorks tool): the depsgraph hands it over at every frame, a render's too. Till a
# tool has driven it (keys just added), a frame change in the viewport writes it in (follow_frame).

_ANIM_PARTS = set()   # names of the parts with an animated setting their twin has no driver for yet (follow_frame)
_DVAR = 'mw'          # (the twin's driver's one variable: the part's own setting)
_ALIAS = {('BEVEL', 'width'): 'width_pct', ('BEVEL', 'width_pct'): 'width',
          ('SIMPLE_DEFORM', 'factor'): 'angle', ('SIMPLE_DEFORM', 'angle'): 'factor'}
# (one value under two names: a keyed MW Bevel width moves its width_pct too — read as a new stack at every frame)


def _mod_path(dp):
    '''(modifier name, the rest) of a data path into an object's modifiers — 'modifiers["MW Bevel"].width' ->
       ('MW Bevel', 'width') — or None.'''
    if not dp.startswith('modifiers["'):
        return None
    i, name = 11, []
    while i < len(dp) and dp[i] != '"':
        if dp[i] == '\\':
            i += 1
        if i < len(dp):
            name.append(dp[i])
        i += 1
    if dp[i:i + 2] != '"]':
        return None
    rest = dp[i + 2:]
    return ''.join(name), rest[1:] if rest.startswith('.') else rest


def _setting(rest):
    '''The setting a modifier path's rest names, as _stack_rows keys it: 'width'; a node input's key from
       'properties.inputs.Socket_2.value' (an older file's '["Socket_2"]') — None for anything deeper.'''
    if rest.isidentifier():
        return rest
    if rest.startswith('properties.inputs.') and rest.endswith('.value'):
        k = rest[18:-6]
        return k if k.isidentifier() else None
    if rest.startswith('["') and rest.endswith('"]'):
        return rest[2:-2]
    return None


def _anim_curves(ad):
    '''Every F-Curve that sets a value on ad's owner: its drivers, its action's keys for its slot, its NLA strips' (not
       on a muted track or strip).'''
    out = list(ad.drivers)
    acts = [(ad.action, getattr(ad, 'action_slot', None))]
    todo = [s for t in ad.nla_tracks if not t.mute for s in t.strips]
    while todo:
        s = todo.pop()
        if s.mute:
            continue
        acts.append((s.action, getattr(s, 'action_slot', None)))
        todo.extend(s.strips)
    for act, slot in acts:
        if act is None:
            continue
        if slot is None or not hasattr(act, 'layers'):
            out.extend(getattr(act, 'fcurves', ()))   # (an action from before slots)
            continue
        for ly in act.layers:
            for st in ly.strips:
                cb = st.channelbag(slot) if hasattr(st, 'channelbag') else None
                if cb is not None:
                    out.extend(cb.fcurves)
    return out


def _anim_paths(obj):
    '''The modifier settings obj's own animation sets — keyed, driven, on an NLA strip — on a modifier its twin takes:
       {(data path, array index)}. Nothing read on one with no animation data.'''
    ad = obj.animation_data
    if ad is None:
        return frozenset()
    out = set()
    for fc in _anim_curves(ad):
        dp = fc.data_path
        mp = _mod_path(dp) if dp.startswith('modifiers[') else None
        if mp is None or fc.mute or (fc.driver is None and not len(fc.keyframe_points) and not len(fc.modifiers)):
            continue   # (a muted curve, or one with every key deleted, sets nothing)
        m = obj.modifiers.get(mp[0])
        if m is not None and not _twin_skips(m):
            out.add((dp, fc.array_index))
    return frozenset(out)


def _anim_mask(*objs):
    '''What _stack_rows leaves out for the settings objs' animation sets: {modifier name: {setting: {array index}}} —
       a setting's other name too (_ALIAS).'''
    out = {}
    for o in objs:
        for dp, i in _anim_paths(o):
            name, rest = _mod_path(dp)
            k = _setting(rest)
            if k is None:
                continue
            ks = out.setdefault(name, {})
            ks.setdefault(k, set()).add(i)
            m = o.modifiers.get(name)
            a = _ALIAS.get((m.type, k)) if m is not None else None
            if a is not None:
                ks.setdefault(a, set()).add(i)
    return out


def _own_driver(obj, fc):
    '''obj's own driver of the setting fc sets — copied whole onto the twin (_drive_twin) — or None (keys, an NLA strip,
       or one reading obj itself as 'self': read by a variable then).'''
    ad = obj.animation_data
    src = ad.drivers.find(fc.data_path, index=fc.array_index) if ad is not None else None
    return src if src is not None and src.driver is not None and not src.driver.use_self else None


def _driver_sig(fc):
    '''A driver F-Curve as a value: its driver (kind, expression, each variable and what it reads), its own curve.'''
    d = fc.driver
    vs = tuple((v.name, v.type, tuple((t.id_type, t.id.session_uid if t.id is not None else None, t.data_path,
                                       t.bone_target, t.transform_type, t.transform_space, t.rotation_mode)
                                      for t in v.targets)) for v in d.variables)
    return (d.type, d.expression, d.use_self, vs, fc.mute, fc.extrapolation, tuple(m.type for m in fc.modifiers),
            tuple((tuple(k.co), tuple(k.handle_left), tuple(k.handle_right), k.interpolation)
                  for k in fc.keyframe_points))


def _drives(fc, obj):
    '''Driver fc on a twin hands over obj's same setting as _drive_twin makes it: a copy of obj's own driver of it, or
       one variable reading it on obj (keys), no keys or modifiers of its own, not muted, not given up on.'''
    d = fc.driver
    if d is None:
        return False
    src = _own_driver(obj, fc)
    if src is not None:
        return _driver_sig(fc) == _driver_sig(src) and (d.is_valid or not src.driver.is_valid)
    if (not d.is_valid or d.type != 'AVERAGE' or fc.mute or len(d.variables) != 1 or len(fc.keyframe_points)
            or len(fc.modifiers)):
        return False
    v = d.variables[0]
    t = v.targets[0]
    return (v.type == 'SINGLE_PROP' and t.id_type == 'OBJECT' and t.id == obj
            and t.data_path in (fc.data_path, '%s[%d]' % (fc.data_path, fc.array_index)))


def _drive_twin(obj, tw):
    '''Each setting obj's animation sets (_anim_paths) driven on its twin by obj's own — the depsgraph then hands it
       over at every frame, a render's too, with no look — and nothing else animated on the twin (a driver left from
       keys taken off, one reading another part, an action). A MeshWorks tool's, its undo step taking them, never the
       timer's (what the timer may do). None while obj has no step (Bool AutoShade off: the twin read by nothing).'''
    if _UPKEEP[0]:
        return
    want = _anim_paths(obj) if _has_step(obj) else frozenset()
    ad = tw.animation_data
    if ad is None and not want:
        return
    if ad is None:
        ad = tw.animation_data_create()
    if ad.action is not None:
        ad.action = None
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    have = set()
    for fc in list(ad.drivers):
        k = (fc.data_path, fc.array_index)
        if k in want and k not in have and _drives(fc, obj):
            have.add(k)
        else:
            ad.drivers.remove(fc)
    own = obj.animation_data
    for dp, i in sorted(want - have):
        try:
            v = tw.path_resolve(dp)
        except ValueError:
            continue   # (not on the twin: its stack waits for a copy)
        src = own.drivers.find(dp, index=i) if own is not None else None
        if src is not None and src.driver is not None and not src.driver.use_self:
            # (obj's own driver: copied whole, reading what it reads — 2026-11-25: a variable reading the value that
            # driver sets isn't read again at a frame change, the twin kept the width of the tool's frame: 27.5 deg)
            fc = ad.drivers.from_existing(src_driver=src)
            if fc is not None:
                fc.driver.type = fc.driver.type   # (the depsgraph told of it)
            continue
        arr = hasattr(v, '__len__') and not isinstance(v, str)
        try:
            fc = tw.driver_add(dp, i if arr else -1)
        except (TypeError, ValueError, RuntimeError) as e:
            print(F'MeshWorks: Bool AutoShade: {dp} not driven on {tw.name}: {e}')
            continue
        fc.keyframe_points.clear()   # (driver_add's two keys: a 1:1 curve, read exactly with none)
        for fm in list(fc.modifiers):
            fc.modifiers.remove(fm)
        d = fc.driver
        d.type = 'AVERAGE'
        for x in list(d.variables):
            d.variables.remove(x)
        x = d.variables.new()
        x.name, x.type = _DVAR, 'SINGLE_PROP'
        t = x.targets[0]
        t.id_type = 'OBJECT'
        t.id = obj
        t.data_path = '%s[%d]' % (dp, i) if arr else dp
    if not len(ad.drivers):
        tw.animation_data_clear()


def _put(owner, dp, v):
    '''Value v written at data path dp on owner ('….width', a node input's '….value', an older file's '…["X"]').'''
    if dp.endswith('"]'):
        j = dp.rfind('["')
        owner.path_resolve(dp[:j])[dp[j + 2:-2]] = v
        return
    j = dp.rfind('.')
    setattr(owner.path_resolve(dp[:j]), dp[j + 1:], v)


def _follow_values(obj, tw, write=True):
    '''obj's animated settings its twin has no driver of _drive_twin's for (keys added since the last MeshWorks tool)
       written into the twin as they read now — and the rim reach of a width obj's own driver sets while its group's
       reach driver is no copy of that one yet (_reach_other), or of an animated width its group has no reach driver
       for yet (built while the width was a plain value) — values, in place: the timer may, and a frame change
       (follow_frame). write False: only told. Whether there are any.'''
    paths = _anim_paths(obj)
    if not paths:
        return False
    ad = tw.animation_data
    left = False
    for dp, i in paths:
        fc = ad.drivers.find(dp, index=i) if ad is not None else None
        if fc is not None and _drives(fc, obj):
            continue
        try:
            v = obj.path_resolve(dp)
            cur = tw.path_resolve(dp)
        except ValueError:
            continue   # (not on the twin: its stack waits for a copy)
        if not write:
            return True
        left = True
        if hasattr(v, '__len__') and not isinstance(v, str):
            if 0 <= i < len(v) and cur[i] != v[i]:
                cur[i] = v[i]
        elif cur != v:
            _put(tw, dp, v)
    am = obj.modifiers.get(APPLY)
    g = am.node_group if am is not None else None
    if g is not None and _reach_driven(obj) and _width_driver(obj) is not None and _reach_other(obj, g):
        left = True
        n = g.nodes.get('MW rim reach')
        r = 2.0 * obj.modifiers['MW Bevel'].width
        if write and n is not None and abs(n.outputs[0].default_value - r) > 1e-7:
            n.outputs[0].default_value = r   # (a float32: compared, not written again every frame)
    elif g is not None and _reach_driven(obj) and _reach_fc(g) is None and _reach_keyed(obj):
        left = True   # (keys on a width its group has no reach driver for: built while the width was a value)
        n = g.nodes.get('MW rim reach')
        r = _reach_want(obj)
        if write and n is not None and n.outputs[0].default_value != r:
            n.outputs[0].default_value = r
    return left


def _note_follow(obj, tw):
    '''After a look or a tool: obj's animated settings its twin doesn't follow by a driver yet written in, and obj
       followed at each frame change till a MeshWorks tool drives them; from the timer it waits for one (_pend) — one
       whose twin has a driver left over (keys taken off) too.'''
    left = _follow_values(obj, tw)
    if left:
        _ANIM_PARTS.add(obj.name)
    else:
        _ANIM_PARTS.discard(obj.name)
    if _UPKEEP[0] and (left or _anim_behind(obj, tw)):
        _pend(obj)


def _anim_behind(obj, tw):
    '''obj's twin not animated as _drive_twin leaves it: a setting obj's animation sets with no driver from obj on the
       twin, or anything else animated there.'''
    if _follow_values(obj, tw, write=False):
        return True
    ad = tw.animation_data
    if ad is None:
        return False
    if ad.action is not None or len(ad.nla_tracks):
        return True
    want = _anim_paths(obj) if _has_step(obj) else frozenset()
    return any((fc.data_path, fc.array_index) not in want or not _drives(fc, obj) for fc in ad.drivers)


def _anim_left():
    '''The parts whose twin isn't animated as they want (_anim_behind), for a MeshWorks tool's settle to take with the
       parts waiting — keys deleted reach no look (2026-11-25: the twin kept a driver of a width no longer keyed). Only
       objects with animation data are read: a part or its twin.'''
    out = []
    for x in bpy.data.objects:
        if x.animation_data is None or x.type != 'MESH' or x.library is not None:
            continue
        if is_twin(x):
            o, tw = bpy.data.objects.get(_owner_name(x) or ''), x
        else:
            o, tw = x, (twin_of(x) if _has_step(x) else None)
        if o is not None and tw is not None and twin_of(o) == tw and _anim_behind(o, tw):
            out.append(o.name)
    return out


def follow_frame():
    '''A frame change in the viewport (__init__'s frame handler — never a render's: its frames are the drivers'): each
       part waiting for its drivers (_ANIM_PARTS) gets its animated settings written into its twin, in place, before the
       frame is drawn (Blender evaluates again what a frame handler changed). Nothing for a part with no animation.'''
    for n in list(_ANIM_PARTS):
        try:
            o = bpy.data.objects.get(n)
            tw = twin_of(o) if o is not None and is_on(o) else None
            if tw is None or tw.data is None or not _follow_values(o, tw):
                _ANIM_PARTS.discard(n)
        except Exception as e:
            _ANIM_PARTS.discard(n)
            print(F'MeshWorks: Bool AutoShade animated values on {n} skipped: {e}')


def _mesh_copy(obj, src=None):
    me = (src if src is not None else obj.data).copy()
    me.name = obj.name + TWIN_SUFFIX
    return me


_FOLLOW = 'MW Twin Follow'


def _fit_twin(obj, tw):
    '''The twin in no scene (a c6fea92 one: taken out of the object's collections, off its parent), placed where the
       object is (a Copy Transforms on it: a Mirror over an object, an Array's object offset read the same there).'''
    for c in list(tw.users_collection):
        try:
            c.objects.unlink(tw)
        except Exception:
            pass
    if tw.parent is not None:
        tw.parent = None
    if not _fitted(obj, tw):
        _structure(obj)   # (its Copy Transforms made or pointed at obj: a MeshWorks tool's)
        c = tw.constraints.get(_FOLLOW)
        if c is None:
            c = tw.constraints.new('COPY_TRANSFORMS')
            c.name = _FOLLOW
        c.target = obj


def _fitted(obj, tw):
    '''tw's Copy Transforms on obj (_fit_twin).'''
    c = tw.constraints.get(_FOLLOW)
    return c is not None and c.target == obj


def _new_twin(obj, kept=None):
    '''In no scene, its mesh a copy of the object's — or of kept's (a duplicate of an object with a kept surface: the
       original's twin), the surface before the cuts it had applied, its Copy Transforms on obj. From the timer too (a
       duplicate's own at its first look: its memory taken as its original's is then, not once that one moved on) — a
       new block nothing older points at (an undo frees it with nothing left pointing at it), obj only naming it till
       a MeshWorks tool points it at it (_point), set up whole in that same run (_FRESH).'''
    tw = bpy.data.objects.new(obj.name + TWIN_SUFFIX, _mesh_copy(obj, kept.data if kept is not None else None))
    tw.hide_render = True
    tw[_OF_KEY] = obj.name
    c = tw.constraints.new('COPY_TRANSFORMS')
    c.name = _FOLLOW
    c.target = obj
    if _UPKEEP[0]:
        tw.use_fake_user = True   # (kept through a save till a tool points obj at it)
        _FRESH.add(tw.name)
    _point(obj, tw)
    return tw


def _kept_from(obj):
    '''For a new twin of an object with a kept surface: the twin its pointer names (the original's, for a duplicate).'''
    return _pointed(obj) if is_stashed(obj) else None


def _own_mesh(obj, tw):
    '''The twin's mesh a fresh copy of the object's (the old one dropped when nothing else uses it) — a MeshWorks tool's
       (_structure; the timer's is _follow_mesh).'''
    _structure(obj, mute=True)
    old = tw.data
    tw.data = _mesh_copy(obj)
    try:
        if old is not None and old != obj.data and old.users == 0:
            bpy.data.meshes.remove(old)
    except ReferenceError:
        pass


# (how each kind of attribute reads: its setting, its numpy type, its numbers per element)
_ATTR = {'FLOAT': ('value', np.float32, 1), 'INT': ('value', np.int32, 1), 'INT8': ('value', np.int32, 1),
         'BOOLEAN': ('value', bool, 1), 'FLOAT2': ('vector', np.float32, 2), 'FLOAT_VECTOR': ('vector', np.float32, 3),
         'FLOAT_COLOR': ('color', np.float32, 4), 'BYTE_COLOR': ('color', np.float32, 4),
         'INT32_2D': ('value', np.int32, 2), 'INT16_2D': ('value', np.int32, 2), 'QUATERNION': ('value', np.float32, 4)}


def _attr_rows(me, a):
    '''Attribute a of mesh me, its numbers in a flat array — None for a kind not read this way.'''
    kind = _ATTR.get(a.data_type)
    if kind is None:
        return None
    n = {'POINT': len(me.vertices), 'EDGE': len(me.edges), 'FACE': len(me.polygons),
         'CORNER': len(me.loops)}.get(a.domain)
    if n is None or len(a.data) != n:
        return None
    out = np.empty(n * kind[2], kind[1])
    try:
        a.data.foreach_get(kind[0], out)
    except Exception:
        return None
    return out


_COPIED = {}   # each twin mesh's last copy, by its session id: the object's mesh's faces then (_topology)
_SHADED = {}   # each part keeping its surface, by its session id: its counts, its faces' flat / smooth, its kept surface's face count and flat / smooth at its last look, and whether an undo or redo came since (_take_shading)


def _copy_values(me, tm, layers=False, skip=()):
    '''tm made me again in place where only the values differ: the same faces (each corner's vert, as _topology tells
       them: the twin mesh's noted at its last copy, _COPIED) and the same attributes — each that differs written over
       (positions, sharp edges, bevel weights, UVs …). layers: the attributes themselves made me's too, in tm (one only
       tm has removed, one only me has added — 2026-11-21: a Tab in and out drops an all-smooth mesh's sharp_face).
       skip: attributes left as they are in tm (none compared, written, made or removed: _edit_follow).
       False where it isn't (a BMesh copy then: _follow_mesh); True when done, or nothing differed. Hidden attributes
       (a leading dot) are left alone, but for Smart Bevel's edge marks (EDGE_MARKS — 2026-11-26: the twin's copy of
       an MW Edge Bevel reads them on the twin's mesh).'''
    if (len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)) != (
            len(tm.vertices), len(tm.edges), len(tm.loops), len(tm.polygons)):
        return False

    def shown(a):
        return (not a.name.startswith('.') or a.name.startswith(EDGE_MARKS)) and a.name not in skip
    ours = {a.name: a for a in me.attributes if shown(a)}
    theirs = {a.name: a for a in tm.attributes if shown(a)}
    if set(ours) != set(theirs) and not layers:
        return False
    topo = _topology(me)
    if _COPIED.get(tm.session_uid) != topo:
        if _topology(tm) != topo:
            return False
        _COPIED[tm.session_uid] = topo
    if set(ours) != set(theirs):
        try:
            for name in set(theirs) - set(ours):
                tm.attributes.remove(tm.attributes[name])
            for name in set(ours) - set(theirs):
                tm.attributes.new(name, ours[name].data_type, ours[name].domain)
        except Exception:
            return False
        theirs = {a.name: a for a in tm.attributes if shown(a)}
        if set(ours) != set(theirs):
            return False
        tm.update()
    todo = []
    for name, a in ours.items():
        b = theirs[name]
        if a.data_type != b.data_type or a.domain != b.domain:
            return False
        x, y = _attr_rows(me, a), _attr_rows(tm, b)
        if x is None or y is None:
            return False
        if not np.array_equal(x, y):
            todo.append((b, x))
    try:
        for b, x in todo:
            b.data.foreach_set(_ATTR[b.data_type][0], x)
    except Exception:
        return False
    if todo:
        tm.update()
    return True


def _follow_mesh(obj, tw):
    '''The twin's mesh made the object's again IN the mesh it has (2026-11-21: a fresh copy swapped in from the timer,
       the old one removed — memfile undo kept the twin pointing at the new one, freed: Ryuu's crash on Ctrl+Z after a
       Tab out): nothing written when it's the same already, only what differs while its faces are the same and it has
       no vertex groups, else the whole mesh through a BMesh (its vertex group names first: a BMesh copies the weights,
       not the names). A mesh with shape keys, or one the twin shares: nothing when it's the object's already (_alike),
       else a fresh copy, by a MeshWorks tool (_own_mesh). Whether it's the object's now.'''
    me, tm = obj.data, tw.data
    if (me is None or tm is None or tm == me or tm.users > 1 or me.shape_keys is not None
            or tm.shape_keys is not None):
        if _alike(me, tm):
            return True   # (2026-11-21: a part with shape keys was muted at every look, its twin its mesh already)
        try:
            _own_mesh(obj, tw)
        except _Later:
            return False
        return True
    if me.is_editmode:
        return False   # (its mesh is the one from before till it leaves Edit Mode)
    names = [g.name for g in obj.vertex_groups]
    if not names and _copy_values(me, tm):
        return True
    if [g.name for g in tw.vertex_groups] != names:
        tw.vertex_groups.clear()
        for n in names:
            tw.vertex_groups.new(name=n)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.to_mesh(tm)
    finally:
        bm.free()
    tm.update()
    _COPIED[tm.session_uid] = _topology(me)   # (what it was copied from: the next look reads only the object's)
    return True


def _alike(me, tm):
    '''The twin's mesh tm the object's mesh me already where the timer can't copy it (shape keys): its own, every vert
       where me's is, the same shape keys and faces — an attribute that differs written in (values, never positions:
       the shape keys hold those). Vertex group weights: a tool's copy (enable).'''
    return (me is not None and tm is not None and tm != me and tm.users == 1 and not me.is_editmode
            and len(me.vertices) == len(tm.vertices) and np.array_equal(_coords(me), _coords(tm))
            and _keys_alike(me, tm) and _copy_values(me, tm, layers=True))


def _keys_alike(a, b):
    '''Meshes a and b's shape keys the same: none on either, or each key's name, value, mute, base and positions.'''
    ka, kb = a.shape_keys, b.shape_keys
    if ka is None or kb is None:
        return ka is None and kb is None
    if ka.use_relative != kb.use_relative or len(ka.key_blocks) != len(kb.key_blocks):
        return False
    for x, y in zip(ka.key_blocks, kb.key_blocks):
        if ((x.name, x.mute, x.vertex_group, x.relative_key.name, round(x.value, 6))
                != (y.name, y.mute, y.vertex_group, y.relative_key.name, round(y.value, 6))
                or len(x.data) != len(y.data)):
            return False
        p, q = np.empty(len(x.data) * 3, np.float32), np.empty(len(y.data) * 3, np.float32)
        x.data.foreach_get('co', p)
        y.data.foreach_get('co', q)
        if not np.array_equal(p, q):
            return False
    return True


# ─── Smart Bevel's edge marks on the twin ──────────────────────────────────────
# 2026-11-26: Smart Bevel's click (edge_bevel.py) marks the picked edges in a hidden edge float of the part's mesh
# (EDGE_MARKS and a tag), read by its own MW Edge Bevel; the twin's copy of that modifier reads the same name on the
# twin's mesh — with nothing there it rounds nothing, and the part's round read the twin's sharp edge (89.8 deg off a
# fresh Q > AutoShade). A live part's twin follows its mesh, the marks with it (_copy_values); a kept surface is marked
# by the tool along the marked edges, by position (edge_marks), the copy Edit Mode keeps of it too, and a graft carries
# the marks of what it copies.

def _edge_rows(me=None, bm=None):
    '''(verts (n, 3), edges (m, 2), {mark: values (m,)}) of mesh me or BMesh bm — Smart Bevel's marks only.'''
    if bm is not None:
        bm.verts.index_update()
        V = np.array([v.co[:] for v in bm.verts], np.float64).reshape(-1, 3)
        E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges], np.int64).reshape(-1, 2)
        marks = {n: np.array([e[layer] for e in bm.edges], np.float32)
                 for n, layer in bm.edges.layers.float.items() if n.startswith(EDGE_MARKS)}
        return V, E, marks
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', V)
    E = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', E)
    marks = {}
    for a in me.attributes:
        if a.name.startswith(EDGE_MARKS) and a.domain == 'EDGE' and a.data_type == 'FLOAT':
            v = _attr_rows(me, a)
            if v is not None:
                marks[a.name] = v
    return V.reshape(-1, 3).astype(np.float64), E.reshape(-1, 2).astype(np.int64), marks


def _along(TV, TE, ends, tol):
    '''Which of edges TE (verts TV) lie along one of the segments ends (a, b: (k, 3) each): both their ends within tol
       of its line, overlapping it by more than half the shorter of the two (an edge a cut split, a piece of it).'''
    out = np.zeros(len(TE), bool)
    a, b = ends
    if not len(TE) or not len(a):
        return out
    P0, P1 = TV[TE[:, 0]], TV[TE[:, 1]]
    for s, t in zip(a, b):
        d = t - s
        L = float(np.linalg.norm(d))
        if L <= tol:
            continue
        u = d / L
        t0, t1 = (P0 - s) @ u, (P1 - s) @ u
        r0 = np.linalg.norm(P0 - s - np.outer(t0, u), axis=1)
        r1 = np.linalg.norm(P1 - s - np.outer(t1, u), axis=1)
        lo, hi = np.minimum(t0, t1), np.maximum(t0, t1)
        over = np.minimum(hi, L) - np.maximum(lo, 0.0)
        out |= (r0 <= tol) & (r1 <= tol) & (over > tol) & (over > 0.5 * np.minimum(hi - lo, L))
    return out


def _put_marks(tm, want):
    '''Mesh tm's edge marks made want ({mark: values}): each written where it differs, one tm has and want hasn't
       removed. Whether anything changed.'''
    changed = False
    for a in [a for a in tm.attributes if a.name.startswith(EDGE_MARKS) and a.name not in want]:
        tm.attributes.remove(a)
        changed = True
    for n, v in want.items():
        a = tm.attributes.get(n)
        if a is not None and (a.domain != 'EDGE' or a.data_type != 'FLOAT'):
            tm.attributes.remove(a)
            a = None
        if a is None:
            a = tm.attributes.new(n, 'FLOAT', 'EDGE')
            changed = True
        cur = _attr_rows(tm, a)
        if cur is None or not np.array_equal(cur, v):
            a.data.foreach_set('value', np.ascontiguousarray(v, np.float32))
            changed = True
    if changed:
        tm.update()
    return changed


def edge_marks(obj, bm=None):
    '''From a MeshWorks tool only (Smart Bevel's click, edge_bevel.py), never the timer: obj's edge marks (read from bm,
       the BMesh Edit Mode holds, else from its mesh) on its twin's mesh too, a mark gone from obj gone from it. A live
       part's twin a copy of its mesh, value for value (out of Edit Mode all of it, _follow_mesh; in Edit Mode while
       it has the same edges, else its next look copies them); a kept surface marked where its edges lie along a marked
       edge (by position), in the copy of it Edit Mode keeps too (_EDIT_KEPT: that look puts it back).'''
    if _UPKEEP[0]:
        return
    try:
        tw = twin_of(obj)
        me = obj.data
        if (tw is None or me is None or tw.data is None or tw.data == me or tw.library is not None
                or tw.data.library is not None):
            return
        tm = tw.data
        if bm is None and me.is_editmode:
            return   # (its mesh's own data is the one from before Edit Mode: nothing to read the marks from)
        if bm is None and not is_stashed(obj):
            _follow_mesh(obj, tw)
            return
        V, E, marks = _edge_rows(me, bm)
        if not is_stashed(obj):
            TE = _edge_rows(tm)[1]
            if len(TE) == len(E) and np.array_equal(TE, E):
                _put_marks(tm, marks)
            return
        # (a mark the kept surface has already stays as it is — one an Apply took over with the mesh is the edges as they
        # were: only a new one is found by position)
        span = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) if len(V) else 0.0
        tol = max(span * 1e-5, 1e-6)
        ends = {n: (V[E[v > 0.5, 0]], V[E[v > 0.5, 1]]) for n, v in marks.items()}
        TV, TE, had = _edge_rows(tm)
        _put_marks(tm, {n: had[n] if n in had else _along(TV, TE, e, tol).astype(np.float32)
                        for n, e in ends.items()})
        kept = _EDIT_KEPT.get(obj.session_uid)
        if kept is not None and kept.get('mesh') == tm.session_uid:
            kb = kept['bm']
            for n in [n for n in kb.edges.layers.float.keys() if n.startswith(EDGE_MARKS) and n not in ends]:
                kb.edges.layers.float.remove(kb.edges.layers.float[n])
            KV, KE, kh = _edge_rows(bm=kb)
            new = [n for n in ends if n not in kh]
            for n in new:
                kb.edges.layers.float.new(n)
            for n in new:
                layer = kb.edges.layers.float[n]   # (each fetched after the last layer made: a layer's own index)
                for edge, on in zip(kb.edges, _along(KV, KE, ends[n], tol).tolist()):
                    edge[layer] = 1.0 if on else 0.0
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade: the edge marks on the twin of {getattr(obj, "name", "?")} skipped: {e}')


def _remove_twin(tw):
    '''The twin removed, its mesh with it when nothing else uses it — from the timer only once nothing uses the twin
       (an undo then brings back a part that still points at it, read again with it). Whether it went.'''
    if _UPKEEP[0] and tw.use_fake_user and tw.users == 1 and not any(
            o.get(_ADOPT_KEY) == tw.name for o in bpy.data.objects):
        tw.use_fake_user = False   # (one the timer made, named by none now: nothing uses it)
    if _UPKEEP[0] and tw.users:
        return False
    me = tw.data
    bpy.data.objects.remove(tw, do_unlink=True)
    try:
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    except ReferenceError:
        pass
    return True


# ─── the base twin (v21) ──────────────────────────────────────────────────────
# A part keeping its surface (cuts applied) has faces its twin never holds: an applied cut's walls and floor, and what
# Edit Mode made on them (a Ctrl+B round between two of them, its faces walls too: _mark_sides). They took MW Weighted
# Normal's look, and a live cut through them moved its weights all along their faces (Ryuu, 2026-12-03, his Cube.003: a
# cut through a round on an applied notch's walls — "That's a clear shading problem ... There should be proper shading
# here"). The base twin is the part as it is, minus its live cuts (its stack but the booleans and the transfer's own
# steps), read by the Apply group there as the twin is on the surface: in no scene, its mesh its own copy of the part's.
# Made, pointed at and removed by a MeshWorks tool (_keep_base from enable; disable; _sweep); from the timer kept up in
# place only — its mesh written into the one it has, its settings — else the part waits for a tool (_base_look), the
# group reading what it has meanwhile: where that no longer lies on the part, nothing (the look v20 gave).

def _base_skips(m, obj=None):
    '''Not on the base twin: the live cuts, the transfer's own steps — and a step reading obj (the base twin read by
       obj's own step: a loop).'''
    if m.type == 'BOOLEAN' or m.name in (STORE, APPLY):
        return True
    return obj is not None and any(v == obj for v in _id_ptrs(m).values())


def _base_want(obj):
    '''The modifiers obj's base twin takes, in obj's order.'''
    return [m for m in obj.modifiers if not _base_skips(m, obj)]


def _wants_base(obj):
    '''obj takes a base twin: it keeps its surface and has live cuts. With none the base twin would be the part itself,
       nothing to read from it (2026-12-03: one kept for every part keeping its surface waited on a tool after each
       Subdivision Surface added or taken off, bg_autoshade_subd_apply k / ck).'''
    return is_stashed(obj) and any(m.type == 'BOOLEAN' for m in obj.modifiers)


def _base_sig(obj):
    '''What obj's base twin is copied from: every modifier it takes, each setting (_stack_rows), in one digest.'''
    rows = [r for r, m in zip(_stack_rows(obj, every=True, anim={}), obj.modifiers) if not _base_skips(m, obj)]
    return hashlib.blake2b(json.dumps(rows, default=str).encode('utf-8'), digest_size=16).hexdigest()


def base_of(obj):
    '''obj's base twin, or None: none made, removed, or another part's (a Shift+D copy's pointer names its original's
       while the original still points at it). One whose part was renamed is its still.'''
    try:
        b = obj.get(_BT_KEY)
        if not isinstance(b, bpy.types.Object) or b.name not in bpy.data.objects:
            return None
        owner = b.get(_BT_MARK)
        if owner is None:
            return None
        if owner != obj.name:
            other = bpy.data.objects.get(owner)
            if other is not None and other != obj and other.get(_BT_KEY) == b:
                return None
            b[_BT_MARK] = obj.name   # (renamed)
        return b
    except ReferenceError:
        return None


def _new_base(obj):
    '''obj's base twin made (a MeshWorks tool's): in no scene, its mesh a copy of obj's, its Copy Transforms on obj (a
       Mirror over an object, an Array's object offset read the same there), obj pointing at it; its stack copied
       after (_copy_base_stack).'''
    me = obj.data.copy()
    me.name = obj.name + BASE_SUFFIX
    bt = bpy.data.objects.new(obj.name + BASE_SUFFIX, me)
    bt.hide_render = True
    bt[_BT_MARK] = obj.name
    c = bt.constraints.new('COPY_TRANSFORMS')
    c.name = _FOLLOW
    c.target = obj
    obj[_BT_KEY] = bt
    return bt


def _copy_base_stack(obj, bt):
    '''bt's stack copied again from obj's (_base_want; every Bevel's face strength All, MW Smooth by Angle then MW
       Weighted Normal last, as on obj) — a MeshWorks tool's.'''
    for m in list(bt.modifiers):
        bt.modifiers.remove(m)
    for m in _base_want(obj):
        _copy_mod(m, bt)
    for m in bt.modifiers:
        if m.type == 'BEVEL':
            m.face_strength_mode = 'FSTR_ALL'
    _ot()._enforce_tail_order(bt)
    bt[_BT_STACK] = _base_sig(obj)


def _base_values(obj, bt):
    '''From the timer: bt's stack made obj's in place — its settings (_set_mod), or copied again when a modifier was
       added, taken off or moved, as _sync_twin does from the timer (2026-12-03: a Subdivision Surface added and set to 0
       left it behind till a tool) — False only when a copy would point at an ID bt doesn't already (the next MeshWorks
       tool's).'''
    want = _base_want(obj)
    held = _ids_of(bt)
    if any(v.as_pointer() not in held for m in want for v in _id_ptrs(m).values()):
        return False
    if _same_stack(bt, want):
        for m in want:
            _set_mod(m, bt.modifiers[m.name], None)
    else:
        for m in list(bt.modifiers):
            bt.modifiers.remove(m)
        for m in want:
            _copy_mod(m, bt)
        _ot()._enforce_tail_order(bt)
    for m in bt.modifiers:
        if m.type == 'BEVEL' and m.face_strength_mode != 'FSTR_ALL':
            m.face_strength_mode = 'FSTR_ALL'
    bt[_BT_STACK] = _base_sig(obj)
    return True


def _follow_base(obj, bt):
    '''bt's mesh made obj's again in the one it has (_follow_mesh's ways: nothing written when it's the same, only what
       differs while the faces are the same, else a BMesh copy — no new block) — False where it can't (obj's mesh in
       Edit Mode, shape keys, a mesh bt shares): the next MeshWorks tool's (_keep_base).'''
    me, tm = obj.data, bt.data
    if (me is None or tm is None or tm == me or tm.users > 1 or me.shape_keys is not None
            or tm.shape_keys is not None or me.is_editmode):
        return False
    names = [g.name for g in obj.vertex_groups]
    if not names and _copy_values(me, tm):
        return True
    if [g.name for g in bt.vertex_groups] != names:
        bt.vertex_groups.clear()
        for n in names:
            bt.vertex_groups.new(name=n)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.to_mesh(tm)
    finally:
        bm.free()
    tm.update()
    _COPIED[tm.session_uid] = _topology(me)
    return True


def _keep_base(obj, force=False):
    '''From a MeshWorks tool (enable): obj's base twin made when it has none, else its mesh and stack brought up to obj's
       (force: copied again all the same), in no scene, its Copy Transforms on obj — while obj keeps its surface and has
       live cuts (_wants_base); else none, one left from before removed. Returns it, or None.'''
    mine = base_of(obj)
    if not _wants_base(obj):
        if _BT_KEY in obj:
            del obj[_BT_KEY]
        if mine is not None:
            _remove_twin(mine)
        return None
    bt, fresh = mine, mine is None
    if fresh:
        bt = _new_base(obj)
    for c in list(bt.users_collection):
        try:
            c.objects.unlink(bt)
        except Exception:
            pass
    if bt.parent is not None:
        bt.parent = None
    if not _fitted(obj, bt):
        c = bt.constraints.get(_FOLLOW) or bt.constraints.new('COPY_TRANSFORMS')
        c.name = _FOLLOW
        c.target = obj
    me = obj.data
    if not fresh and me is not None and not me.is_editmode and obj.mode != 'EDIT':
        if force or not _follow_base(obj, bt):
            old = bt.data
            bt.data = me.copy()
            bt.data.name = obj.name + BASE_SUFFIX
            try:
                if old is not None and old != me and old.users == 0:
                    bpy.data.meshes.remove(old)
            except ReferenceError:
                pass
    if fresh or force or bt.get(_BT_STACK) != _base_sig(obj) or not _same_stack(bt, _base_want(obj)):
        _copy_base_stack(obj, bt)
    return bt


def _base_off(obj, g):
    '''obj's Apply group g doesn't read the base twin it should: obj's own while it takes one (_wants_base; none made
       yet counts), else none. An older group, with no such node: no (_group_state's 'old' builds it again).'''
    n = g.nodes.get(_BASE_NODE) if g is not None else None
    if n is None:
        return False
    try:
        cur = n.inputs['Object'].default_value
    except (KeyError, AttributeError):
        return False
    if not _wants_base(obj):
        return cur is not None
    want = base_of(obj)
    return want is None or cur != want


def _set_base(g, obj):
    '''g's base twin node given obj's (none while obj takes none: _wants_base) — a MeshWorks tool's (_part_apply,
       _set_group).'''
    n = g.nodes.get(_BASE_NODE)
    if n is None:
        return
    want = base_of(obj) if _wants_base(obj) else None
    sk = _sock(n, 'Object')
    if sk.default_value != want:
        sk.default_value = want


def _base_drop(g):
    '''From the timer: g's base twin node reading nothing (a pointer cleared, in place: the look v20 gave) — its part
       taking none any more (its last live cut gone, its surface no longer kept); the base twin itself taken off by the
       next MeshWorks tool (_keep_base).'''
    n = g.nodes.get(_BASE_NODE) if g is not None else None
    if n is None:
        return
    try:
        sk = n.inputs['Object']
    except (KeyError, AttributeError):
        return
    if sk.default_value is not None:
        sk.default_value = None


def _base_look(obj, g, mesh_changed):
    '''From the timer (refresh), obj taking a base twin (_wants_base): it kept up in place — its mesh written in when obj's
       changed, its settings when obj's stack's did — else obj waits for the next MeshWorks tool (none yet, the group
       reading another, a modifier added, a mesh with shape keys): the group reads what it has meanwhile.'''
    bt = base_of(obj)
    if bt is None or _base_off(obj, g):
        _pend(obj)
        return
    if mesh_changed and obj.mode != 'EDIT' and not _follow_base(obj, bt):
        _pend(obj)
    if bt.get(_BT_STACK) != _base_sig(obj) and not _base_values(obj, bt):
        _pend(obj)


# ─── the hybrid twin: snapshot at stash, graft Edit Mode deltas onto the twin ────
# The twin's mesh is locked once cuts are applied (the stash: preserves the pre-cut
# surface memory for smooth-carve on cut rims). But a Ctrl+B bevel the user adds in
# Edit Mode after Apply has no matching geometry in the twin — SNA transfers the
# twin's bevel-at-that-corner normal onto the user's vanilla Ctrl+B bevel face, and
# the shape mismatch reads as a wave. The fix: snapshot main's vertex positions at
# the moment of stashing, and every time the mesh changes while stashed, graft the
# delta (verts not in the snapshot + their faces) onto the twin as an extra island.
# For old cut rims the lookup still hits the pre-cut outer surface (smooth-carve);
# for the new Ctrl+B bevel it hits the identity-matching grafted island (clean).
# Only the surface's faces go in: an applied cut's walls and floor stay out wherever Edit Mode moves them (each face's
# side, _mark_sides), and what an Apply bakes in later is no Edit Mode change (the baseline taken again: _REBASE_KEY).


def _coords(me):
    '''The mesh's vert positions (n x 3, float32) — out of Edit Mode read from its position attribute (0.02 ms a
       50k-vert mesh, 1.5 through its verts; in Edit Mode a mesh's own attributes read empty).'''
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    a = None if me.is_editmode else me.attributes.get('position')
    if a is not None and a.domain == 'POINT' and a.data_type == 'FLOAT_VECTOR' and len(a.data) == n:
        a.data.foreach_get('vector', co)
    else:
        me.vertices.foreach_get('co', co)
    return co.reshape(-1, 3)


def _rounded(co):
    '''Positions as the graft's baseline holds them: rounded (_SNAP_DECIMALS) in float32 as read, -0.0 as 0.0 (a set of
       tuples took the two for one).'''
    return np.round(np.asarray(co, np.float32).reshape(-1, 3), _SNAP_DECIMALS) + np.float32(0.0)


_GRID = 2 ** 20   # (a rounded coordinate's steps, each axis in 21 bits: up to 104 m out)


def _grid(rows):
    '''Each rounded position as one integer (its rounding steps on each axis: one integer per position the rounding
       gives) — None with one too far out for that.'''
    k = np.rint(np.asarray(rows, np.float64).reshape(-1, 3) * 10.0 ** _SNAP_DECIMALS)
    if len(k) and float(np.abs(k).max()) >= _GRID:
        return None
    k = k.astype(np.int64) + _GRID
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def _rows_in(a, b):
    '''Which of the rounded positions a are among the rounded positions b — as a set of b's tuples tells it, all at
       once (2026-11-21: a tuple a vert, each looked up on its own, was most of a look's time on a big part).'''
    a = np.asarray(a, np.float32).reshape(-1, 3)
    b = np.asarray(b, np.float32).reshape(-1, 3)
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    ka, kb = _grid(a), _grid(b)
    if ka is None or kb is None:
        s = frozenset(map(tuple, b.tolist()))
        return np.fromiter((r in s for r in map(tuple, a.tolist())), bool, len(a))
    kb = np.sort(kb)
    i = np.searchsorted(kb, ka)
    i[i == len(kb)] = 0
    return kb[i] == ka


def _union(a, b):
    '''The rounded positions of a and of b, each once (a set's union).'''
    rows = np.concatenate([np.asarray(a, np.float32).reshape(-1, 3), np.asarray(b, np.float32).reshape(-1, 3)])
    k = _grid(rows)
    if k is None:
        return np.array(sorted(set(map(tuple, rows.tolist()))), np.float32).reshape(-1, 3)
    return rows[np.sort(np.unique(k, return_index=True)[1])]


def _topology(me):
    '''The mesh's counts and each corner's vert in a line, to tell a change of its faces by (nothing of them kept) —
       never in Edit Mode.'''
    lv = np.empty(len(me.loops), np.int32)
    a = me.attributes.get('.corner_vert')
    if a is not None and a.domain == 'CORNER' and a.data_type == 'INT' and len(a.data) == len(lv):
        a.data.foreach_get('value', lv)   # (8 ms a 200k-corner mesh, 13 through its loops)
    else:
        me.loops.foreach_get('vertex_index', lv)
    h = hashlib.blake2b(lv.tobytes(), digest_size=16).hexdigest()
    return F'{len(me.vertices)} {len(me.polygons)} {len(me.loops)} {h}'


def _put_snap(obj, rows, topo=None):
    '''The graft's baseline written (rows: rounded positions) as one flat array (_BASE_KEY: each x, y, z's float32 bits
       as an int — exact, 12 bytes a vert; written from a list — 2026-11-21: a float32 array handed over whole crashed
       Blender 5.3 on a later update), with topo when it's the mesh as it is vert for vert (_snap_main) — else none. One
       in the first form (a file from before) taken over.'''
    obj[_BASE_KEY] = np.ascontiguousarray(rows, np.float32).reshape(-1).view(np.int32).tolist()
    if _SNAP_KEY in obj:
        del obj[_SNAP_KEY]
    if topo is None:
        if _TOPO_KEY in obj:
            del obj[_TOPO_KEY]
    elif obj.get(_TOPO_KEY) != topo:
        obj[_TOPO_KEY] = topo
    if not _EDIT_LOOK[0] and (_EDIT_NOTE in obj or _EDIT_BASE in obj):
        _edit_drop(obj)   # (a baseline from anything but Edit Mode's look — Apply from Edit Mode: the look's kept)


def _snapped(obj):
    '''Whether obj keeps a graft's baseline.'''
    return _BASE_KEY in obj or _SNAP_KEY in obj


def _snap_main(obj):
    '''Record main's current vert positions on obj, as the baseline for delta detection — vert for vert, its faces
       noted with them (_topology; not while the mesh is in Edit Mode: its own arrays are the ones from before).'''
    me = obj.data
    _put_snap(obj, _rounded(_coords(me)), None if me.is_editmode else _topology(me))


def _get_snap(obj):
    '''The graft's baseline: its rounded positions (n x 3, float32: a copy) — None with none kept. One in the first
       form read as it is (written by MeshWorks before 2026-11-21, or by an older one over this one's: taken over at the
       next write).'''
    old = obj.get(_SNAP_KEY)
    if old is not None:
        if not len(old):
            return np.zeros((0, 3), np.float32)
        return _rounded(np.array([r[:] for r in old], np.float64).reshape(-1, 3))
    data = obj.get(_BASE_KEY)
    if data is None:
        return None
    return np.array(data, np.int32).view(np.float32).reshape(-1, 3)


def _as_baseline(obj):
    '''obj's mesh still the one its baseline was taken from (_snap_main): the same counts and faces (_topology), every
       vert where it was (rounded), each face's side known — a look then has nothing to take in (2026-11-21: it read,
       diffed and wrote the whole baseline all the same: 0.14 s a Tab out with nothing changed on a 50k-face part,
       every part at every file open).'''
    topo = obj.get(_TOPO_KEY)
    if topo is None or _SNAP_KEY in obj:
        return False
    me = obj.data
    data = obj.get(_BASE_KEY)
    if me.is_editmode or data is None or len(data) != 3 * len(me.vertices) or not topo.startswith(
            F'{len(me.vertices)} {len(me.polygons)} {len(me.loops)} '):
        return False
    marks = _side_marks(me)
    if marks is None or not marks.all():
        return False
    if not np.array_equal(_rounded(_coords(me)).reshape(-1).view(np.int32), np.array(data, np.int32)):
        return False
    return _topology(me) == topo


def _bm_positions(bm):
    '''A BMesh's rounded vert positions, as _snap_main reads a mesh's (Edit Mode's too, before Tab out).'''
    co = np.array([v.co[:] for v in bm.verts], np.float32).reshape(-1, 3)
    return _rounded(co)


def _keeper(obj):
    '''Whose baseline obj's mesh has: obj's own — with Bool AutoShade off a linked copy's is the part's (_copy_of). Read
       only (a tool's start and its cancel ask: 2026-11-21, a copy's own twin made here stayed after a cancel, in no
       undo step); one whose part gets no look keeps its own from its next look or tool (_hushed_twin).'''
    if _hushed(obj):
        k = _copy_of(obj, write=False)
        if k is not None:
            return k
    return obj


def snap_start(obj, bm):
    '''Before a tool of MeshWorks' own rewrites obj's kept mesh (bm: the mesh as it is — the one Edit Mode works on
       too): (the graft's baseline, bm's positions) for snap_made — None with no surface kept or no baseline yet (the
       next look takes the mesh as it is then).'''
    try:
        obj = _keeper(obj)
        snap = _get_snap(obj) if is_stashed(obj) else None
        return None if snap is None else (snap, _bm_positions(bm))
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade: baseline not read: {e}')
        return None


def snap_made(obj, bm, start):
    '''The tool's write into obj's kept mesh taken as no Edit Mode change: the verts it made (in bm — the mesh as it
       left it, the one Edit Mode works on too, read before Tab out — at no position the mesh had at snap_start) added
       to the graft's baseline, and the baseline from then put back with them (a look meanwhile takes a write as the
       baseline: a Scroll's run from the start or a cancel brings back the verts it took out). bm None: the write
       undone. What Edit Mode changed before the tool in the same visit stays a change, grafted at Tab out.
       — 2026-11-19: Bool Doctor's loop (its verts on the kept surface, its quads across its facets) was read as an
       Edit Mode change and grafted into the kept surface as islands: the loop shaded faceted, 8.42 deg off the uncut
       sphere.'''
    if start is None:
        return
    try:
        obj = _keeper(obj)
        cur = _get_snap(obj) if is_stashed(obj) else None
        if cur is None:
            return
        snap, was = start
        if bm is None:
            add = snap
        else:
            now = _bm_positions(bm)
            add = np.concatenate([snap, now[~_rows_in(now, was)]])
        if not _rows_in(add, cur).all():
            _put_snap(obj, _union(cur, add))
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade: baseline not kept up: {e}')


def _find_delta_verts(obj, snap):
    '''Indices of main's verts whose rounded positions are not in snap (= added since stash).'''
    me = obj.data
    if not len(me.vertices):
        return []
    return np.flatnonzero(~_rows_in(_rounded(_coords(me)), snap)).tolist()


_TREE = {'key': None, 'tree': None}   # the kept surface's BVH while the twin's mesh stays the same (_kept_tree)


def _kept_tree(tw):
    '''The kept surface — the twin's own mesh, its grafted islands with it — as a BVH (None with no faces), built once
       while that mesh stays the same (0.13 s on a 32k-face sphere: a Tab out that grafts nothing reads the last one).'''
    me = tw.data
    if me is None or not len(me.polygons):
        return None
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    key = (me.as_pointer(), len(me.vertices), len(me.loops), len(me.polygons), hash(co.tobytes()))
    if _TREE['key'] != key:
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get('vertices', tri)
        tri = tri.reshape(-1, 3)
        # (a band is the twin's shading only, never the kept surface: a wall a band lies on stays a wall)
        a = me.attributes.get(_BAND_KEY)
        if a is not None and a.domain == 'FACE' and a.data_type == 'INT':
            band = np.zeros(len(me.polygons), np.int32)
            a.data.foreach_get('value', band)
            if band.any():
                tp = np.empty(len(me.loop_triangles), np.int32)
                me.loop_triangles.foreach_get('polygon_index', tp)
                tri = tri[band[tp] == 0]
        _TREE['tree'] = BVHTree.FromPolygons(co.reshape(-1, 3).tolist(), tri.tolist(),
                                             all_triangles=True) if len(tri) else None
        _TREE['key'] = key
    return _TREE['tree']


class _Kept:
    '''obj's mesh read against its kept surface (the twin's own mesh, its grafted islands with it), both before their
       stacks — as MW Surface Normal Apply reads the two after them (_build_apply): each vert's distance to it, each
       face's middle and normal, which faces share an edge. Read once per look.'''

    def __init__(self, obj, tw):
        me = self.me = obj.data
        nv, nf = len(me.vertices), len(me.polygons)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get('co', co)
        self.co = co.reshape(-1, 3)
        self.lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', self.lv)
        self.ls = np.empty(nf, np.int32)
        me.polygons.foreach_get('loop_start', self.ls)
        self.lt = np.empty(nf, np.int32)
        me.polygons.foreach_get('loop_total', self.lt)
        span = float(np.linalg.norm(self.co.max(axis=0) - self.co.min(axis=0))) if nv else 0.0
        self.lim = 10.0 * max(span * _TOL, 1e-6)   # (MW Surface Normal Apply's: on the surface)
        self.eps = max(span * 1e-5, 1e-6)           # lying in it
        # part of it (_mark_sides): every corner and the middle within a ten-thousandth of the size — above what Apply's
        # clean merges (as the live MW Clean: verts closer than 2e-6 x the farthest coordinate, 0.5 mm only 250 m out),
        # below any cut's depth; a mesh far from its origin widens it no further than one 5 m out
        reach = max(span, min(float(np.abs(self.co).max()), 5.0)) if nv else 0.0
        self.tin = max(reach * 1e-4, 1e-6)
        self.dv = np.full(nv, -1.0)                 # each vert's distance to the kept surface (-1: not read yet)
        self.tw = tw
        self._tree = self._ef = self._le = None

    @property
    def tree(self):
        if self._tree is None:
            self._tree = (_kept_tree(self.tw),)   # (read when first asked: a look that needs none builds none)
        return self._tree[0]

    def faces_using(self, verts):
        '''The faces that use any of verts.'''
        hit = np.zeros(len(self.co), bool)
        hit[np.asarray(verts, np.int64)] = True
        if not len(self.ls):
            return np.zeros(0, np.int64)
        return np.flatnonzero(np.logical_or.reduceat(hit[self.lv], self.ls))

    def verts(self, f):
        return self.lv[self.ls[f]:self.ls[f] + self.lt[f]]

    def edges(self, f):
        if self._le is None:
            self._le = np.empty(len(self.lv), np.int32)
            self.me.loops.foreach_get('edge_index', self._le)
        return self._le[self.ls[f]:self.ls[f] + self.lt[f]]

    def middles(self, faces):
        '''faces' middles and normals (lists).'''
        ps = self.me.polygons
        if len(faces) > 2000:
            cen = np.empty(len(ps) * 3, np.float32)
            ps.foreach_get('center', cen)
            nor = np.empty(len(ps) * 3, np.float32)
            ps.foreach_get('normal', nor)
            return cen.reshape(-1, 3)[faces].tolist(), nor.reshape(-1, 3)[faces].tolist()
        return [ps[f].center[:] for f in faces.tolist()], [ps[f].normal[:] for f in faces.tolist()]

    def dist(self, vs):
        '''Verts vs' distances to the kept surface (each read once).'''
        vs = np.asarray(vs, np.int64)
        todo = vs[self.dv[vs] < 0.0]
        if len(todo):
            find = self.tree.find_nearest if self.tree is not None else None
            out = np.full(len(todo), np.inf)
            for k, p in enumerate(self.co[todo].tolist() if find else ()):
                hit = find(p)
                if hit[0] is not None:
                    out[k] = hit[3]
            self.dv[todo] = out
        return self.dv[vs]

    def sides(self, faces):
        '''(on, flat, part) for faces: on — on the kept surface as MW Surface Normal Apply tells it (its corners on
           average and its middle within ten thousandths of the size, facing as the surface does there within 30 deg);
           flat — lying in it (every corner and its middle within a hundred-thousandth of the size, facing as it does
           within a degree): a face a cut or a knife only split, or an edit only slid along it; part — a piece of it
           (every corner and the middle within a ten-thousandth, facing within 30 deg: what a cut split of it, through
           Apply's clean). A cut's own face is never part of it, however near: a chamfer under 30 deg, a floor or a
           step within the transfer's reach are 'on' it.'''
        faces = np.asarray(faces, np.int64)
        on = np.zeros(len(faces), bool)
        flat = np.zeros(len(faces), bool)
        if self.tree is None or not len(faces):
            return on, flat, flat.copy()
        if len(faces) == len(self.ls):
            self.dist(np.arange(len(self.co)))
        else:
            self.dist(np.unique(np.concatenate([self.verts(f) for f in faces.tolist()])))
        dl = self.dv[self.lv]   # (per corner; a vert not read sits only in faces not asked about)
        mean = (np.add.reduceat(dl, self.ls) / self.lt)[faces].tolist()
        top = np.maximum.reduceat(dl, self.ls)[faces].tolist()
        find, lim, eps, tin = self.tree.find_nearest, self.lim, self.eps, self.tin
        on, flat, part = [False] * len(faces), [False] * len(faces), [False] * len(faces)
        for k, (c, m, d, t) in enumerate(zip(*self.middles(faces), mean, top)):
            loc, n, _i, dm = find(c)
            if loc is None:
                continue
            facing = m[0] * n[0] + m[1] * n[1] + m[2] * n[2]
            on[k] = d < lim and dm < lim and facing > _FACING
            flat[k] = t <= eps and dm <= eps and facing > _FLAT
            part[k] = t <= tin and dm <= tin and facing > _FACING
        return np.array(on, bool), np.array(flat, bool), np.array(part, bool)

    def neighbours(self, f):
        '''The faces that share an edge with face f.'''
        if self._ef is None:
            self.edges(0)
            le = self._le
            order = np.argsort(le, kind='stable')
            lf = np.repeat(np.arange(len(self.ls), dtype=np.int32), self.lt)[order]
            self._ef = (lf, np.searchsorted(le[order], np.arange(len(self.me.edges) + 1)))
        lf, start = self._ef
        out = set()
        for e in self.edges(f).tolist():
            out.update(lf[start[e]:start[e + 1]].tolist())
        out.discard(f)
        return out

    def faces_of(self, e):
        '''The faces that use edge e.'''
        if self._ef is None:
            self.neighbours(0)
        lf, start = self._ef
        return lf[start[e]:start[e + 1]].tolist()


def _round_rows(look, starts, walls):
    '''Of walls, the rows of a round run on from the surface's faces starts: a wall reached across an edge bent under
       _ROW_BEND whose edge across from that one (sharing no point with it) is bent under it too — and on across that
       edge. Blender's bevel gives each row the side of the face it came from, so a round made on the edge between an
       applied cut's wall and the surface read half wall: half of it went into the kept surface (2026-11-29, his Cube:
       his 19-row round to 47 deg; at its end the transfer read an end wall past it, a streak down the round, 90 deg
       off). The wall it runs into stays one (no bent edge across: the round meets it at its tangent alone), and a
       round hole's wall too (reached across its sharp rim, or across a round's last row from its top edge: its bottom
       edge, on the floor, is sharp).'''
    ps, eds = look.me.polygons, look.me.edges
    todo = [(g, e, f) for f in starts for e in look.edges(f).tolist() for g in look.faces_of(e) if g in walls]
    out = set()
    while todo:
        g, e, f = todo.pop()
        if g in out or ps[g].normal.angle(ps[f].normal, math.pi) >= _ROW_BEND:
            continue
        ev = set(eds[e].vertices)
        on = []
        for e2 in look.edges(g).tolist():
            if e2 == e or ev & set(eds[e2].vertices):
                continue
            for h in look.faces_of(e2):
                if h != g and ps[g].normal.angle(ps[h].normal, math.pi) < _ROW_BEND:
                    on.append((h, e2))
        if not on:
            continue
        out.add(g)
        todo += [(h, e2, g) for h, e2 in on if h in walls and h not in out]
    return out


def _round_rest(look, rows, surface):
    '''Of surface, the rest of each round whose rows by a wall _round_rows found (rows): a face reached from one of
       them across a long edge of its own (half its longest at least) bent under _ROW_BEND — a long thin strip (_strip:
       a row, not the face the round runs into at its tangent) with a long edge across from that one (sharing no point
       with it) bent under it too — and on across that edge. The round goes in whole though every point of it is one a
       wall uses too: 2026-11-29, his Cube with live cuts, ReBevel'd — the round's ends on its end walls, only its rows
       by the cut's wall went in (_round_rows), the twin kept the old round's rows by the top face: 2.83 deg all along
       the top edge.'''
    ps, eds = look.me.polygons, look.me.edges
    out = set()
    todo = [(h, e, g) for g in rows for e in look.edges(g).tolist() for h in look.faces_of(e)
            if h in surface and h not in rows]
    while todo:
        h, e, g = todo.pop()
        if h in out or ps[h].normal.angle(ps[g].normal, math.pi) >= _ROW_BEND:
            continue
        s = _strip(look, h)
        if s is None or s[0][e] < 0.5 * s[1]:
            continue
        ls, longest = s
        ev = set(eds[e].vertices)
        on = [(q, e2) for e2, n in ls.items() if e2 != e and n >= 0.5 * longest and not ev & set(eds[e2].vertices)
              for q in look.faces_of(e2) if q != h and ps[h].normal.angle(ps[q].normal, math.pi) < _ROW_BEND]
        if not on:
            continue
        out.add(h)
        todo += [(q, e2, h) for q, e2 in on if q in surface and q not in rows and q not in out]
    return out


def _strip(look, f):
    '''Face f's edges' lengths ({edge: length}) and its longest, when it's a long thin strip (its area over its longest
       edge a quarter of that edge at most: a round's row), else None.'''
    eds, vs = look.me.edges, look.me.vertices
    ls = {}
    for e in look.edges(f).tolist():
        a, b = eds[e].vertices
        ls[e] = (vs[a].co - vs[b].co).length
    longest = max(ls.values(), default=0.0)
    if longest < 1e-12 or look.me.polygons[f].area / longest > 0.25 * longest:
        return None
    return ls, longest


def _sides_there(me):
    '''Whether obj's mesh has its faces' sides (_side_marks not None), none of them read: every look asks — 2026-11-21:
       read whole each time, a cutter moved over a 50k-face part read all its faces at every step.'''
    a = me.attributes.get(_SIDE_KEY)
    return a is not None and a.domain == 'FACE' and a.data_type == 'INT'


def _side_marks(me):
    '''Each face's side (_SIDE_KEY) as obj's mesh keeps it, or None: none written yet (a file from before).'''
    a = me.attributes.get(_SIDE_KEY)
    if a is None or a.domain != 'FACE' or a.data_type != 'INT':
        return None
    out = np.zeros(len(me.polygons), np.int32)
    a.data.foreach_get('value', out)
    return out


def _write_sides(me, marks):
    '''Each face's side into obj's mesh (never while it's in Edit Mode: its own mesh is written over as it leaves) —
       only when they changed (a write is a change to the mesh: the next look set off for nothing).'''
    a = me.attributes.get(_SIDE_KEY)
    if a is not None and (a.domain != 'FACE' or a.data_type != 'INT'):
        me.attributes.remove(a)
        a = None
    if a is None:
        me.attributes.new(_SIDE_KEY, 'INT', 'FACE')
        a = me.attributes[_SIDE_KEY]
    else:
        cur = np.zeros(len(me.polygons), np.int32)
        a.data.foreach_get('value', cur)
        if np.array_equal(cur, marks):
            return
    a.data.foreach_set('value', np.ascontiguousarray(marks, np.int32))


def _side_marks_edit(obj):
    '''Each face's side as the mesh Edit Mode works on has them (in Edit Mode a mesh's own attributes read empty), or
       None: none there, or its faces aren't the mesh's.'''
    try:
        bm = bmesh.from_edit_mesh(obj.data)
    except Exception:
        return None
    layer = bm.faces.layers.int.get(_SIDE_KEY)
    if layer is None or len(bm.faces) != len(obj.data.polygons):
        return None
    return np.array([f[layer] for f in bm.faces], np.int32)


def _write_sides_edit(obj, marks):
    '''Each face's side into the mesh Edit Mode works on — made from obj's mesh as it was (the same faces in its order,
       while nothing there has changed yet): the sides go with the faces Edit Mode moves, splits and copies, as they do
       from a mesh that had them going in. Whether they went in.'''
    me = obj.data
    try:
        bm = bmesh.from_edit_mesh(me)
    except Exception:
        return False
    nv = len(me.vertices)
    if len(bm.faces) != len(me.polygons) or len(bm.verts) != nv or len(marks) != len(bm.faces):
        return False
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    bm.verts.ensure_lookup_table()
    for i in range(0, nv, max(1, nv // 64)):
        if (bm.verts[i].co - Vector(co[i].tolist())).length > 1e-6:
            return False   # (changed there already)
    layer = bm.faces.layers.int.get(_SIDE_KEY)
    if layer is None:
        layer = bm.faces.layers.int.new(_SIDE_KEY)
    for f, m in zip(bm.faces, marks.tolist()):
        f[layer] = m
    return True


def _mark_sides(obj, tw, snap=None, every=False, late=None, into_edit=False):
    '''Which faces of obj's mesh lie on its kept surface (1) and which are walls (2), written on them (_SIDE_KEY) for
       the graft to read after Edit Mode moved, split or copied them (a move keeps a face's side; a split, a bevel, an
       extrude, an inset, a Symmetrize copy it to the faces they make): the faces not known yet (made from nothing; all
       of them on a file from before it, or with every), and with snap (the baseline from before an Apply baked in)
       those the bake made or cut — what uses a vert the baseline didn't have (a cutter's faces come out of the boolean
       with its own sides, or none). On it: a piece of the kept surface (_Kept.sides' part); a face only near it and
       facing as it does keeps the side it carries (a piece of the surface an earlier edit bent) — of the bake's faces
       only one that keeps a vert of the mesh from before it (a piece of a face that was there: a cutter copied from a
       kept mesh brings that mesh's sides on faces of new verts only) — else it's a wall: a cut's own face however near
       (2026-11-19: a 20 deg chamfer cut and a 3 cm step's floor read 'on' the surface, were taken for it and grafted
       once Edit Mode moved them: 67 and 90 deg off the same cut made at Apply). With late (the baseline of the last
       look), a face using a vert it didn't have — an Edit Mode change not taken in yet (a file saved in Edit Mode) —
       is left not known: the graft reads it at Tab out, as the change it is. Never into a mesh in Edit Mode (it's
       written over as it leaves); a file saved in Edit Mode opens with its mesh still out of it (_mark_old). With
       into_edit (obj in Edit Mode, nothing changed there yet): read from obj's mesh as it was, written into the mesh
       Edit Mode works on (_write_sides_edit) — whether they went in.'''
    me = obj.data
    if me.is_editmode and not into_edit:
        return False
    marks = _side_marks_edit(obj) if into_edit else _side_marks(me)
    if marks is None:
        marks, every = np.zeros(len(me.polygons), np.int32), True
    new = ()
    if every:
        todo = np.arange(len(marks))
        look = _Kept(obj, tw)
        pending = _find_delta_verts(obj, late) if late is not None else ()
        if len(pending):
            todo = np.setdiff1d(todo, look.faces_using(pending))
    else:
        todo = marks == 0
        new = _find_delta_verts(obj, snap) if snap is not None else ()
        look = _Kept(obj, tw) if len(new) or todo.any() else None
        if len(new):
            todo[look.faces_using(new)] = True
        todo = np.flatnonzero(todo)
    if not len(todo):
        return _write_sides_edit(obj, marks) if into_edit else True
    on, _flat, part = look.sides(todo)
    marks = marks.copy()
    had = marks[todo]
    keep = on & (had != 0)
    if len(new):
        fresh = np.zeros(len(look.co), bool)
        fresh[np.asarray(new, np.int64)] = True
        keep &= ~np.logical_and.reduceat(fresh[look.lv], look.ls)[todo]   # (a vert of the mesh from before kept)
    marks[todo] = np.where(part, _ON, np.where(keep, had, _WALL))
    if into_edit:
        return _write_sides_edit(obj, marks)
    _write_sides(me, marks)
    return True


def _graft_delta_to_twin(obj, tw, new_vert_indices):
    '''Main's faces that use any delta vert, appended into the twin's mesh as a new island — the surface's that changed
       shape only (2026-11-19: every face touching a moved vert went in — moving one end wall of an applied notch 1 cm
       put its walls and floor into the kept surface, the transfer read them as the surface before the cut: 14 deg off
       on the far side of the notch, 22 against the notch made there in the first place). Left out:
         a wall — a face its side says came from one (_mark_sides: wherever Edit Mode moved it, whatever it split or
           copied it into); one not known, off the kept surface and joined to a wall through faces like it, or with a
           vert that didn't move off it;
         a face of the surface that only a wall's edit bent (the rim verts it dragged);
         a group of the surface's other faces (joined by edges) that still lies on the kept surface — a knife, a cut
           across it only split it, an edit slid it along.
       What's left goes in whole, each group with the faces of it that didn't change shape (the twin's stack reads its
       neighbours at its edges: MW Weighted Normal's corners there as the object's). Each face's side written after.
       Returns the number of faces appended.'''
    me = obj.data
    new_set = set(new_vert_indices)
    look = _Kept(obj, tw)
    F = look.faces_using(new_vert_indices)
    if not len(F):
        return 0
    fset = set(F.tolist())
    marks = _side_marks(me)
    known = marks[F] if marks is not None else np.zeros(len(F), np.int32)
    walls = set(F[known == _WALL].tolist())
    surface = set(F[known == _ON].tolist())
    unknown = F[(known != _WALL) & (known != _ON)]
    if len(unknown):
        on = look.sides(unknown)[0]
        surface.update(unknown[on].tolist())
        off = unknown[~on].tolist()
        # a face off the kept surface: a wall when it holds a vert that didn't move and is off it too, or sits next to
        # a wall — one known, or one that didn't change and is off the kept surface (an applied cut's) — and the faces
        # off it joined to those; the rest moved off it (a corner pulled out, an extrude): the surface's
        near = {f: look.neighbours(f) for f in off}
        ask = sorted({g for f in off for g in near[f]
                      if g not in fset and (marks is None or marks[g] not in (_ON, _WALL))})
        old_wall = set(np.asarray(ask, np.int64)[~look.sides(ask)[0]].tolist()) if ask else set()
        seeds = []
        for f in off:
            # (a known wall the same change moved counts too — 2026-11-19: the notch's floor deleted, its rim 5 mm
            # down, filled again (F): the new floor sat only by walls that moved with it, was taken for the surface and
            # marked so, and an inset pocket in it later went into the kept surface, 78 deg off the same pocket on a
            # floor that was only moved)
            still = [v for v in look.verts(f).tolist() if v not in new_set]
            if ((still and bool((look.dist(still) > look.lim).any()))
                    or any(g in old_wall or (marks is not None and marks[g] == _WALL) for g in near[f])):
                seeds.append(f)
        offset = set(off)
        found = set(seeds)
        while seeds:
            f = seeds.pop()
            for g in near.get(f, ()):
                if g in offset and g not in found:
                    found.add(g)
                    seeds.append(g)
        walls |= found
        surface.update(offset - found)
    # a round's rows by a wall (_round_rows): the surface's, each in with the rest of the round (_round_rest) — though
    # every point of it the change made is one a wall uses too (the round's ends on the walls that end it)
    rows = _round_rows(look, surface, walls) if surface and walls else set()
    walls -= rows
    surface |= rows
    if rows:
        rows |= _round_rest(look, rows, surface)
    # the surface's faces in groups joined by edges: a group goes in when a face of it changed shape through a vert of
    # the change no wall uses — one still lying on the kept surface stays out. A face whose verts of the change are all
    # a wall's (its rim verts dragged) is in no group: on its own it stays out (a floor moved 5 mm deeper tilted the
    # round face under it 3 deg — grafted, the round read flat there, 1.9 deg off the notch cut that deep in the first
    # place; left out, 0.04), and no surface edit of the same visit takes it in with its group (2026-11-19: joined
    # through it, the notch's end wall moved and the +X bottom edge bevelled in one visit grafted the top face and the
    # round's faces by the notch — 4.96 deg on the round by the far wall, 3.93 with the two edits in two visits)
    graft = []
    if surface:
        rim = set()
        for f in walls:
            rim.update(look.verts(f).tolist())
        own = new_set - rim
        order = sorted(f for f in surface if f in rows or any(v in own for v in look.verts(f).tolist()))
        flat = dict(zip(order, look.sides(order)[1].tolist())) if order else {}
        moved = {f: not flat[f] for f in order}
        by_edge = {}
        for f in order:
            for e in look.edges(f).tolist():
                by_edge.setdefault(e, []).append(f)
        seen = set()
        for f in order:
            if f in seen:
                continue
            group, stack = [f], [f]
            seen.add(f)
            while stack:
                for g in (h for e in look.edges(stack.pop()).tolist() for h in by_edge[e]):
                    if g not in seen:
                        seen.add(g)
                        group.append(g)
                        stack.append(g)
            if any(moved[g] for g in group):
                graft += group
    bands = _rail_bands(look, graft) if graft else {}
    new_face_indices = sorted(graft)
    added = 0
    if new_face_indices:
        # Collect all verts of those faces (new OR shared with pre-stash) so faces close properly
        verts_needed = set()
        for fi in new_face_indices:
            verts_needed.update(me.polygons[fi].vertices)
        tw_bm = bmesh.new()
        try:
            tw_bm.from_mesh(tw.data)
            # (Smart Bevel's edge marks carried onto the edges copied — 2026-11-26: an edge of an applied part with an
            # MW Edge Bevel moved in Edit Mode went in unmarked, the twin's copy kept it sharp under the part's round)
            ebm = [(a.name, _attr_rows(me, a)) for a in me.attributes
                   if a.name.startswith(EDGE_MARKS) and a.domain == 'EDGE' and a.data_type == 'FLOAT']
            ebm = [(n, v) for n, v in ebm if v is not None]
            for n, _v in ebm:
                if tw_bm.edges.layers.float.get(n) is None:
                    tw_bm.edges.layers.float.new(n)   # (all made before any is read, and before the new verts)
            blay = None
            if bands:
                blay = tw_bm.faces.layers.int.get(_BAND_KEY) or tw_bm.faces.layers.int.new(_BAND_KEY)
            ebm = [(tw_bm.edges.layers.float[n], v) for n, v in ebm]
            vmap = {}
            for vi in sorted(verts_needed):
                vmap[vi] = tw_bm.verts.new(me.vertices[vi].co)
            for fi in new_face_indices:
                try:
                    p = me.polygons[fi]
                    nf = tw_bm.faces.new([vmap[v] for v in p.vertices])
                    # (flat / smooth as the face it copies — 2026-11-25: always flat, a Ctrl+B in the smooth faces of a
                    # part shaded some of each read faceted, 7.35 deg off the same part with Bool AutoShade off)
                    nf.smooth = p.use_smooth
                    added += 1
                except Exception:
                    continue   # duplicate or self-intersecting face: skip
                for layer, v in ebm:
                    for lp, li in zip(nf.loops, range(p.loop_start, p.loop_start + p.loop_total)):
                        x = float(v[me.loops[li].edge_index])
                        if x > lp.edge[layer]:
                            lp.edge[layer] = x
            added += _add_bands(me, tw_bm, vmap, bands, blay)
            if added:
                tw_bm.to_mesh(tw.data)
                tw.data.update()
        finally:
            tw_bm.free()
    if obj.mode != 'EDIT':
        out = marks.copy() if marks is not None else np.zeros(len(me.polygons), np.int32)
        if walls:
            out[sorted(walls)] = _WALL
        if surface:
            out[sorted(surface)] = _ON
        _write_sides(me, out)
    return added


def _rail_bands(look, graft):
    """The faces a grafted round runs on into past its edges that stay out of the graft: {face: those edges} — across a
       long edge of a grafted face (half its longest at least: a rail, not a row's end), bent under _ROW_BEND: a cut's
       wall the round runs into at its tangent, or the surface past its other edge when that stayed out. The twin gets a
       band of each (_add_bands), so its MW Weighted Normal reads the round's edge there with the face past it, as the
       part's does. 2026-11-29, his Cube.001: no wall ever went in (its side marks a wall), the twin's last row met
       nothing at the round's bottom edge — a crease all along it, half a segment (85.5 deg against the wall's 90); his
       Cube with live cuts: ReBevel'd, the top face stayed out of the graft (none of its points the change's but the
       rail's two ends, which the end walls use too) — 2.74 deg all along the top edge. An end wall (met at a corner,
       across a row's short edge) stays out: the streak of S60."""
    ps = look.me.polygons
    gset = set(graft)
    out = {}
    for f in graft:
        s = _strip(look, f)
        if s is None:
            continue   # (a round's row is a long thin strip: not a big face the graft took — its neighbours stay as they are)
        ls, longest = s
        for e, n in ls.items():
            if n < 0.5 * longest:
                continue
            for h in look.faces_of(e):
                if h not in gset and ps[h].normal.angle(ps[f].normal, math.pi) < _ROW_BEND:
                    out.setdefault(h, set()).add(e)
    return out


def _add_bands(me, tw_bm, vmap, bands, layer=None):
    """For each face a grafted round runs on into (bands: {face: the edges it meets the round across}), a band of it on
       the twin's island along those edges: in its plane, wound as it is (the edge shared with the round's row the other
       way round: one smooth surface, MW Weighted Normal blends across it), reaching in 0.9 of the way to the face's
       nearest other edge alongside (_band_reach) — nearly its area, clear of its other edges. Not the whole face: a
       wall whole in the twin read as the surface, and so did MW Bevel's strip along an outside corner of it, which took
       the twin's hard normals for Weighted Normal's blend (bg_autoshade_graft A6: a notch's rim Ctrl+B'd, 24 deg on the
       cube's round by the notch wall, was 7.65); a top face whole met the part past its other edges (tangent to the
       bigger rounds) as the kept surface's does, two normals for one point. Returns the faces added."""
    added = 0
    for h, es in sorted(bands.items()):
        p = me.polygons[h]
        n = p.normal
        if n.length < 0.5:
            continue
        loop = list(p.vertices)
        k = len(loop)
        for e in sorted(es):
            a, b = me.edges[e].vertices
            if a not in loop or b not in loop or a not in vmap or b not in vmap:
                continue
            if (loop.index(a) + 1) % k != loop.index(b):   # (as the face's loop runs: a, then b)
                a, b = b, a
            pa, pb = me.vertices[a].co, me.vertices[b].co
            u = pb - pa
            L = u.length
            t = n.cross(u)   # (into the face, its loop running a, b round n)
            if L < 1e-12 or t.length < 1e-12:
                continue
            u /= L
            t.normalize()
            hb = _band_reach(me, loop, e, pa, u, t, L)
            if hb < 1e-9:
                continue
            va, vb = tw_bm.verts.new(pa + t * hb), tw_bm.verts.new(pb + t * hb)
            try:
                f = tw_bm.faces.new([vmap[a], vmap[b], vb, va])
                if layer is not None:
                    f[layer] = 1   # (a band: the twin's shading only — never read as the kept surface, _BAND_KEY)
            except Exception:
                tw_bm.verts.remove(va)
                tw_bm.verts.remove(vb)
                continue
            f.smooth = p.use_smooth
            added += 1
    return added


def _band_reach(me, loop, rail_edge, pa, u, t, L):
    """How far a band may reach into a face (its outline loop) from its edge rail_edge (from pa along u, L long, t into
       the face): 0.9 of the way to the nearest of its other edges alongside that edge (within its length: one past its
       ends never meets the band), else 0.9 of the face's own reach."""
    k = len(loop)
    near, far = None, 0.0
    for i in range(k):
        v1, v2 = loop[i], loop[(i + 1) % k]
        q1, q2 = me.vertices[v1].co - pa, me.vertices[v2].co - pa
        s1, s2, d1, d2 = q1.dot(u), q2.dot(u), q1.dot(t), q2.dot(t)
        far = max(far, d1, d2)
        if {v1, v2} == set(me.edges[rail_edge].vertices):
            continue
        # the part of this edge alongside the rail (s within 0..L, clipped in a hair at each end): its least reach
        lo, hi = 1e-4 * L, L * (1.0 - 1e-4)
        if max(s1, s2) <= lo or min(s1, s2) >= hi:
            continue
        pts = []
        for s, d in ((s1, d1), (s2, d2)):
            if lo <= s <= hi:
                pts.append(d)
        if abs(s2 - s1) > 1e-12:
            for sc in (lo, hi):
                w = (sc - s1) / (s2 - s1)
                if 0.0 <= w <= 1.0:
                    pts.append(d1 + (d2 - d1) * w)
        for d in pts:
            if d > 1e-9 and (near is None or d < near):
                near = d
    return 0.9 * (near if near is not None else far)


def _symmetrized(obj, snap, delta):
    '''Edit Mode's change a Symmetrize (MeshWorks' Alt + X, Blender's Mesh > Symmetrize) — or one per axis, in one visit:
       one side of a plane square to a mesh axis (through the origin, or the mesh's middle) a mirror copy of the other
       (every vert there that didn't move has its mirror, as the mesh is now or as it was) and new verts there copies of
       verts the snapshot had on the other side. Edits after it in the same visit stay new, on either side. ([(axis,
       sign, centre), ...], what of delta is still new) — sign: the side that got the copy; the copies and the seam on
       the plane aren't new — or ([], delta). (Ryuu, 2026-11-19: Alt+X -Y to +Y "broke on -y", a Mirror modifier
       didn't: the copy's verts were grafted with every face they touch — the applied cut's walls, the big faces across
       the plane — and the transfer read those as the surface before the cut.)'''
    me = obj.data
    n = len(me.vertices)
    if n == 0 or not delta or snap is None or not len(snap):
        return [], delta
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3).astype(np.float64)
    lo, hi = co.min(axis=0), co.max(axis=0)
    tol = max(float(np.linalg.norm(hi - lo)) * 1e-4, 2.0 * 10.0 ** -_SNAP_DECIMALS)

    def tree(pts):
        t = KDTree(len(pts))
        for i, p in enumerate(pts):
            t.insert(p, i)
        t.balance()
        return t

    cur = []   # (the mesh's own tree: built only when a side has copies)
    was = np.asarray(snap, dtype=np.float64).reshape(-1, 3)   # the snapshot, as each Symmetrize found leaves it
    planes = []
    while delta and len(was) and len(planes) < 3:
        old = tree(was.tolist())
        moved = set(delta)
        best = None
        for a in range(3):
            if any(p[0] == a for p in planes):
                continue
            for c in {0.0, float(lo[a] + hi[a]) / 2.0}:
                m = co.copy()
                m[:, a] = 2.0 * c - m[:, a]
                d = co[:, a] - c
                hit = [i for i in delta if abs(d[i]) > tol and old.find(m[i])[2] <= tol]
                up = sum(1 for i in hit if d[i] > 0.0)
                if bool(up) == bool(len(hit) - up):
                    continue   # no copy, or copies both ways (a Flip): no Symmetrize
                s, k = (1.0, up) if up else (-1.0, len(hit))
                if not cur:
                    cur.append(tree(co.tolist()))
                if any(i not in moved and cur[0].find(m[i])[2] > tol and old.find(m[i])[2] > tol
                       for i in np.flatnonzero(d * s > tol)):
                    continue   # a vert there that didn't move has no mirror: that side is no copy of the other
                if best is None or k > best[0]:
                    best = (k, a, s, c)
        if best is None:
            break
        _n, a, s, c = best
        planes.append((a, s, c))
        rest = []
        for i in delta:
            dd = (co[i, a] - c) * s
            if abs(dd) <= tol:
                continue   # on the plane: the seam
            if dd > 0.0:
                q = co[i].copy()
                q[a] = 2.0 * c - q[a]
                if old.find(q)[2] <= tol:
                    continue   # a copy of a vert the other side had
            rest.append(i)
        delta = rest
        keep = (was[:, a] - c) * s <= tol   # (the side it copied from, and its mirror: the snapshot after it)
        mir = was[keep].copy()
        mir[:, a] = 2.0 * c - mir[:, a]
        was = np.concatenate([was[keep], mir])
    return planes, delta


def _take_edits(obj, tw, snap):
    '''Edit Mode's change since the baseline (snap) taken into the kept surface: a Symmetrize done on it too, what's left
       grafted (the surface's that changed shape: _graft_delta_to_twin), a face still not known given its side, the
       baseline taken again so the next change is only what's made from here on.'''
    delta = _find_delta_verts(obj, snap)
    planes, delta = _symmetrized(obj, snap, delta)   # a Symmetrize: done on the twin, its copy not grafted
    for sym in planes:
        _mirror_twin(obj, tw, *sym)
    if delta:
        _graft_delta_to_twin(obj, tw, delta)
    _mark_sides(obj, tw)
    _snap_main(obj)


# ─── a face shaded flat / smooth: the kept surface shaded with it ────────────────────────────────────────────────
# 2026-11-24: Shade Flat (the Tab pie's, Blender's own) on a part whose cuts were applied took MW Smooth by Angle off it
# and off its twin, but the kept surface kept the smooth faces it had at Apply — with no Smooth by Angle those decided
# the twin's normals, and the part's surface read them: 54.5 deg off on a cube, its normals blended across its hard
# edges. A look takes in moved or new verts only (_as_baseline), never a face shaded otherwise.

def _flat_faces(me):
    '''Each face of mesh me flat (sharp_face), a bool array — none flat with no such attribute (never in Edit Mode: its
       own attributes read empty).'''
    out = np.zeros(len(me.polygons), bool)
    a = me.attributes.get('sharp_face')
    if a is not None and a.domain == 'FACE' and a.data_type == 'BOOLEAN' and len(a.data) == len(out):
        a.data.foreach_get('value', out)
    return out


def _write_flat(me, flat):
    '''Mesh me's faces flat where flat says, smooth elsewhere — in place (the timer may), only when that changes it.
       Whether it wrote.'''
    if np.array_equal(_flat_faces(me), flat):
        return False
    if me.attributes.get('sharp_face') is None:
        me.attributes.new('sharp_face', 'BOOLEAN', 'FACE')
    me.attributes['sharp_face'].data.foreach_set('value', np.ascontiguousarray(flat, bool))
    me.update()
    return True


def _surface_flat(me):
    '''(flat, on) for mesh me: each face flat (_flat_faces), each one on the kept surface (its side _ON; every face,
       none known).'''
    on = np.ones(len(me.polygons), bool)
    a = me.attributes.get(_SIDE_KEY)
    if a is not None and a.domain == 'FACE' and a.data_type == 'INT' and len(a.data) == len(on):
        marks = np.empty(len(on), np.intc)   # (np.intc: read whole — np.int32 is a long on Windows, read one by one: 0.8 ms a 28k-face part at every look)
        a.data.foreach_get('value', marks)
        on = marks == _ON
    return _flat_faces(me), on


def _bits(flags):
    '''A bool array's digest, its length in it (_SHADED).'''
    return hashlib.blake2b(len(flags).to_bytes(8, 'little') + np.packbits(flags).tobytes(),
                           digest_size=12).hexdigest()


def _take_shading(obj, tw, search=True):
    '''obj's faces shaded flat / smooth taken into its kept surface (the twin's own mesh, its grafted islands with it):
       every face of it flat when every face of obj on it (its side _ON; every face, none known) is flat, smooth when
       every one is smooth — Shade Flat / Shade Smooth, the whole part. Some flat, some smooth (Edit Mode's Shade Flat
       on some faces): each face of it as obj's faces lying on it (the one under each one's middle) where they agree —
       one with both, or none, keeps its own — searched only when obj's shading or the kept surface's own faces changed
       (an undo can keep a twin as it is in memory) with obj's counts as they were (an edit's look adds no search of
       every face), when they changed through an undo or redo (the twin as the step gone to has it: 2026-11-25, Ctrl+Z
       back over a Ctrl+B to the Tab out that mapped it read the twin from before), or nothing is noted yet and search
       (False: noted only — a file opening, an Apply's first look) — never for islands an edit added after its faces:
       they come shaded as obj's faces they copy (_graft_delta_to_twin; 2026-11-25: each Tab out after a vert moved on
       a 28k-face part shaded some of each searched every face, 0.2 s). Whether it wrote.'''
    me, tm = obj.data, tw.data
    if me is None or tm is None or me.is_editmode or tm == me or tm.users > 1 or not len(tm.polygons):
        return False
    flat, on = _surface_flat(me)
    f = flat[on]
    counts = (len(me.vertices), len(me.edges), len(me.polygons), len(me.loops))
    uid = obj.session_uid
    was = _SHADED.get(uid)
    if not len(f) or f.all() or not f.any():
        _SHADED[uid] = (counts, None, 0, None, False)
        return bool(len(f)) and _write_flat(tm, np.full(len(tm.polygons), bool(f[0])))
    sig = hashlib.blake2b(np.packbits(flat).tobytes() + np.packbits(on).tobytes(), digest_size=12).hexdigest()
    have = _flat_faces(tm)
    if was is None:
        skip = not search
    elif was[0] != counts:
        skip = not was[4]
    else:
        skip = was[1] == sig and len(have) >= was[2] and _bits(have[:was[2]]) == was[3]
    if skip:
        _SHADED[uid] = (counts, sig, len(have), _bits(have), False)
        return False
    tm.calc_loop_triangles()
    tri = np.empty(len(tm.loop_triangles), np.intc)
    tm.loop_triangles.foreach_get('polygon_index', tri)
    if not len(tri):
        _SHADED[uid] = (counts, sig, len(have), _bits(have), False)
        return False
    # (a tree of its own, its triangles as tri numbers them: _kept_tree's is kept while the verts stay where they are,
    # and a Symmetrize's look can give the same verts with the faces in another order — 2026-11-25: read through it,
    # Ctrl+Shift+Z back to that Tab out gave the round's faces other faces' flags, 11.2 deg)
    tv = np.empty(len(tri) * 3, np.intc)
    tm.loop_triangles.foreach_get('vertices', tv)
    co = np.empty(len(tm.vertices) * 3, np.float32)
    tm.vertices.foreach_get('co', co)
    tree = BVHTree.FromPolygons(co.reshape(-1, 3).tolist(), tv.reshape(-1, 3).tolist(), all_triangles=True)
    look = _Kept(obj, tw)
    faces = np.flatnonzero(on)
    votes = np.zeros((len(tm.polygons), 2), np.int32)
    for fi, c, n in zip(faces.tolist(), *look.middles(faces)):
        loc, hn, i, d = tree.find_nearest(c)
        if loc is None or i is None or i >= len(tri) or d > look.lim or hn.dot(Vector(n)) <= _FACING:
            continue
        votes[tri[i], int(flat[fi])] += 1
    want = have.copy()
    want[(votes[:, 1] > 0) & (votes[:, 0] == 0)] = True
    want[(votes[:, 0] > 0) & (votes[:, 1] == 0)] = False
    _SHADED[uid] = (counts, sig, len(want), _bits(want), False)
    return _write_flat(tm, want)


def _shading_behind(obj, tw):
    '''obj's surface all flat or all smooth, its kept surface not (_take_shading's whole part: one shaded with a
       MeshWorks from before 2026-11-24, or while its look waited) — what Q > AutoShade puts right (needs).'''
    me, tm = obj.data, tw.data
    if me is None or tm is None or me.is_editmode or tm == me or not len(tm.polygons):
        return False
    flat, on = _surface_flat(me)
    f = flat[on]
    if not len(f) or (f.any() and not f.all()):
        return False
    have = _flat_faces(tm)
    return not (have.all() if f[0] else not have.any())


def take_shading(objs):
    '''Shade Flat / Shade Smooth just run on objs by a MeshWorks tool (the Tab pie's Flat / Smooth, in Object Mode
       then): each one's kept surface shaded with it in the tool's undo step (_take_shading). Blender's own: the timer's
       look (_keep_up).'''
    for o in objs:
        try:
            if (o is None or o.type != 'MESH' or o.library is not None or o.mode == 'EDIT' or is_twin(o)
                    or not is_stashed(o)):
                continue
            tw = twin_of(o)
            if tw is not None:
                _take_shading(o, tw)
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade shading on {getattr(o, "name", "?")} skipped: {e}')


# ─── a change of frame: the mesh rewritten where it lies in the world (an Apply Scale, an origin moved) ─────────
# The kept surface is in the mesh's own coordinates (the twin copies the object's transform): an Apply Scale or an origin
# moved rewrites every vert of the mesh and none of the kept mesh — it lay off the mesh, the next look took the whole
# mesh for an Edit Mode change and grafted it on as an island, and an applied cut's rim read that island's open edge
# (2026-11-19: 17.75 deg round the cut after Q > Bevel on a part scaled 2, the twin 12 faces -> 28; Origin to Cursor,
# Origin to Geometry and Blender's own Apply Scale / Set Origin the same). The kept mesh takes the same change.

def _note_frame(obj):
    '''obj's matrix noted as its kept surface's frame (_FRAME_KEY) — only when it changed (a write each look else).'''
    f = [v for row in obj.matrix_world for v in row]
    was = obj.get(_FRAME_KEY)
    if was is None or len(was) != 16 or not isinstance(was[0], float):
        obj[_FRAME_KEY] = f
    elif was.to_list() != f:
        was[:] = f   # (in place: a G moves it at every step)


def _frame_change(obj):
    '''The change of frame since obj's frame was noted (_note_frame): m, each vertex v -> m @ v where it stays put in
       the world — or None (none noted, or the same matrix).'''
    was = obj.get(_FRAME_KEY)
    if was is None or len(was) != 16:
        return None
    now = obj.matrix_world
    w = list(was)
    if all(a == b for a, b in zip(w, (v for row in now for v in row))):
        return None
    return now.inverted_safe() @ Matrix([w[0:4], w[4:8], w[8:12], w[12:16]])


def _in_frame(obj, snap, m):
    '''Which of obj's verts, read back through the change of frame m, lie where the baseline (snap) has one — within
       its rounding and a float step (a mesh far from its origin: one of its size).'''
    me = obj.data
    n = len(me.vertices)
    if not n or snap is None or not len(snap):
        return np.zeros(n, bool)
    inv = np.array(m.inverted_safe(), np.float64)
    back = _coords(me).astype(np.float64) @ inv[:3, :3].T + inv[:3, 3]
    reach = max(float(np.linalg.norm(back.max(axis=0) - back.min(axis=0))), float(np.abs(back).max()))
    tol = max(reach * 1e-5, 2.0 * 10.0 ** -_SNAP_DECIMALS)
    base = np.asarray(snap, np.float64).reshape(-1, 3)
    if len(base) == n:
        # (a baseline taken vert for vert (_snap_main): every vert well inside the reach of its own entry is in it —
        # the tree not built at all; 2026-11-21: built and asked for every vert at each Origin / Apply Scale, 0.1 s a
        # 50k-face part)
        own = np.linalg.norm(back - base, axis=1) <= 0.5 * tol
        if own.all():
            return own
    tree = KDTree(len(base))
    for i, p in enumerate(base.tolist()):
        tree.insert(p, i)
    tree.balance()
    return np.array([tree.find(p)[2] <= tol for p in back.tolist()], bool)


def _frame_moved(obj, snap):
    '''Blender's own Apply Scale (the Tab pie's too) or Set Origin since the last look: obj's matrix changed and its mesh
       with it, every vert where it was in the world (read back through the change each one lies in the baseline, as
       it is not). The change (_frame_change), or None: a move of the object, an edit, both.'''
    m = _frame_change(obj)
    if m is None or snap is None or not len(snap) or not len(_find_delta_verts(obj, snap)):
        return None
    return m if _in_frame(obj, snap, m).all() else None


def _reframe(obj, tw, m, flip, was=None):
    '''The kept surface (the twin's own mesh, its grafted islands with it) given the change of frame m obj's mesh just
       took (flip: its faces turned too, as Blender's Apply Scale turns a negative one's), and the graft's baseline taken
       again where it lay: the verts of the mesh it had (read back through m, or was) — an Edit Mode change not taken
       in yet (Q > Bevel, Origin to Selection from Edit Mode) stays one for the next look.'''
    tw.data.transform(m, shape_keys=True)   # (as an Apply Scale takes a mesh's shape keys along)
    if flip:
        tw.data.flip_normals()
    tw.data.update()
    if was is None:
        snap = _get_snap(obj)
        if snap is None or obj.data.is_editmode:
            return
        was = _in_frame(obj, snap, m)
    if np.all(was):
        _snap_main(obj)
        return
    _put_snap(obj, _rounded(_coords(obj.data)[was]))


def reframe(obj, m, flip=False):
    '''obj's mesh just took the change of frame m — each vertex v -> m @ v, where it lies in the world kept (MeshWorks'
       Apply Scale and its RMB back, Origin to Cursor / Selection, a circular Q > Array's origin on the 3D cursor; flip:
       its faces turned too, as Blender's Apply Scale turns a negative one's). With its surface kept, that surface
       takes the same and the graft's baseline is taken again (_reframe); its frame noted at the next look. Whether
       it did.'''
    try:
        if obj is None or obj.type != 'MESH' or not is_stashed(obj):
            return False
    except ReferenceError:
        return False
    try:
        if _hushed(obj):
            return _reframe_hushed(obj, m, flip)
    except _Later:
        return False
    tw = twin_of(obj)
    if tw is None or tw.data is None or tw.data == obj.data:
        return False
    _reframe(obj, tw, m, flip)
    if _FRAME_KEY in obj:
        del obj[_FRAME_KEY]
    return True


class upkeep:
    '''Inside a cut still running — its start, its cancel (with upkeep(): ...): Bool AutoShade's work done as the timer
       does it, in place (a hushed copy's twin a new block, only named), so nothing a cancel leaves points at a block
       in no undo step; the cut's settle as it finishes does the rest.'''

    def __enter__(self):
        self._was = _UPKEEP[0]
        _UPKEEP[0] = True
        return self

    def __exit__(self, *_exc):
        _UPKEEP[0] = self._was
        if not self._was:
            _FRESH.clear()
        return False


def _reframe_hushed(obj, m, flip):
    '''reframe with Bool AutoShade off: the memory obj's mesh is kept by moved with it — a linked copy's is the part's
       (_copy_of; 2026-11-21: one made through a copy was dropped, the part's look grafted the whole surface on as an
       island, every copy 0.7 deg off round the cut once on), a copy on a mesh of its own now its own first — once
       for a mesh: each selected copy of it reports the same change (Origin to Selection), taken by the first.'''
    k = _copy_of(obj) or obj
    tw = _hushed_twin(k)
    if tw is None or tw.data is None or tw.data == k.data:
        return False
    me = k.data
    snap = _get_snap(k)
    if me.users > 1 and snap is not None and len(snap) and not me.is_editmode:
        cur = _rows_in(_rounded(_coords(me)), snap)
        if not cur.all():   # (every vert in the baseline as it is: taken already — 2026-11-21: a tree built each copy)
            was = _in_frame(k, snap, m)
            if int(was.sum()) > int(cur.sum()):
                _reframe(k, tw, m, flip, was=was)
    else:
        _reframe(k, tw, m, flip)
    if _FRAME_KEY in obj:
        del obj[_FRAME_KEY]
    return True


def _mirror_twin(obj, tw, axis, sign, centre):
    '''The Symmetrize done on the kept surface too (its grafted islands with it), as a Mirror modifier is (the twin
       copies the stack): the side that got the copy reads what the side it came from reads.'''
    from .edit_symmetrize import symmetrize
    pivot = Vector((0.0, 0.0, 0.0))
    pivot[axis] = centre
    bm = bmesh.new()
    try:
        bm.from_mesh(tw.data)
        symmetrize(obj, bm, axis, sign, pivot)
        bm.to_mesh(tw.data)
        tw.data.update()
    finally:
        bm.free()


def _sync_twin(obj, tw, mesh=False):
    '''The twin's stack copied again from the object's; its mesh too when asked (never a kept one) or still shared.
       From the timer only when every ID the copies point at is one the twin points at already (2026-11-21: a pivot,
       a group copied onto it there — Q > Array circular, the origin tools — an undo kept the twin, freed the new one,
       and the next one crashed): else it waits for the next MeshWorks tool, the stack not noted — its step muted when
       the object's stack moved on (the note behind), shown on when the twin fell behind by itself (kept by an undo, a
       cut cancelled: 2026-11-24, muted, X on the only Half Bevel then Ctrl+Z hid the step till the next tool, 88 deg
       round the cuts). Its mesh from the timer written into the one it has (_follow_mesh). Whether it's copied.'''
    if tw.data == obj.data:
        _own_mesh(obj, tw)
    elif mesh and not is_stashed(obj):
        if _UPKEEP[0]:
            if not _follow_mesh(obj, tw):
                return False
        else:
            _own_mesh(obj, tw)
    want = [m for m in obj.modifiers if not _twin_skips(m)]
    if _UPKEEP[0] and tw.name not in _FRESH:
        held = _ids_of(tw)
        if any(v.as_pointer() not in held for m in want for v in _id_ptrs(m).values()):
            _pend(obj, mute=obj.get(_STACK_KEY) != _stack_sig(obj))
            return False
    ad = tw.animation_data
    if _UPKEEP[0] and ad is not None and len(ad.drivers) and _same_stack(tw, want):
        # (a twin its part's animation drives: written in place — a modifier removed takes its drivers with it, and
        # the timer makes none: 2026-11-25, a value set by hand on an animated part left its twin frozen till a tool)
        for m in want:
            _set_mod(m, tw.modifiers[m.name], ad)
    else:
        for m in list(tw.modifiers):
            tw.modifiers.remove(m)
        for m in want:
            _copy_mod(m, tw)
    for m in tw.modifiers:
        if m.type == 'BEVEL':
            m.face_strength_mode = 'FSTR_ALL'
    _ot()._enforce_tail_order(tw)   # MW Smooth by Angle, then MW Weighted Normal, last and pinned, as on the object
    anim = _anim_mask(obj)
    sig = _stack_sig(obj, anim)
    obj[_STACK_KEY] = sig
    key = _stack_key(sig, json.dumps(_stack_rows(tw, every=True, anim=anim), default=str))
    if tw.get(_SYNCED_KEY) != key:
        tw[_SYNCED_KEY] = key
    _SYNCED[tw.session_uid] = sig
    _drive_twin(obj, tw)   # (its animated settings driven again: a copy takes values only — a tool's)
    return True


def _same_stack(tw, want):
    '''tw's modifiers already those a copy of want makes, in its order (MW Smooth by Angle, then MW Weighted Normal,
       last).'''
    names = [m.name for m in want]
    for n in ('MW Smooth by Angle', 'MW Weighted Normal'):
        if n in names:
            names.append(names.pop(names.index(n)))
    kinds = {m.name: m.type for m in want}
    return [(m.name, m.type) for m in tw.modifiers] == [(n, kinds[n]) for n in names]


def _set_mod(src, d, ad):
    '''_copy_mod into the twin's own d, in place: each setting that differs, none a driver of ad's sets (a driven
       twin's, from the timer: _sync_twin; ad None: every one — a base twin's, _base_values).'''
    base = d.path_from_id()

    def free(rest, i=0):
        if ad is None:
            return True
        a = _ALIAS.get((d.type, rest))
        return all(ad.drivers.find('%s.%s' % (base, r), index=i) is None for r in ((rest, a) if a else (rest,)))

    for p in src.bl_rna.properties:
        k = p.identifier
        if p.is_readonly or _ui_only(k) or k == 'face_strength_mode':
            continue
        try:
            v = getattr(src, k)
            if getattr(p, 'is_array', False):
                cur = getattr(d, k)
                for i in range(len(v)):
                    if cur[i] != v[i] and free(k, i):
                        cur[i] = v[i]
            elif getattr(d, k) != v and free(k):
                setattr(d, k, v)
        except Exception:
            pass
    if src.type == 'NODES' and src.node_group is not None:
        if d.node_group != src.node_group:
            d.node_group = src.node_group
        di = getattr(getattr(d, 'properties', None), 'inputs', None)
        for key, si in _inputs(src):
            v = _input_value(si, key)
            if (v is None or di is None or _input_value(di, key) == v
                    or not free('properties.inputs.%s.value' % key)):
                continue
            try:
                di[key]['value'] = v
            except Exception:
                try:
                    getattr(di, key).value = v
                except Exception:
                    pass


def _bake_twin(tw, names):
    '''The twin's first modifiers that are in names (what Apply bakes into the object with its cuts: a Mirror, the
       bevels above the last one) baked into its mesh as well, so it stays the object's surface minus the cuts.'''
    mods = list(tw.modifiers)
    k = 0
    while k < len(mods) and mods[k].name in names:
        k += 1
    if k == 0:
        return 0
    shown = [(m, m.show_viewport) for m in mods[k:]]
    for m, _s in shown:
        m.show_viewport = False
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        me = bpy.data.meshes.new_from_object(tw.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    finally:
        for m, s in shown:
            m.show_viewport = s
    old = tw.data
    me.name = old.name
    tw.data = me
    for m in mods[:k]:
        tw.modifiers.remove(m)
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return k


# ─── the step on the object ───────────────────────────────────────────────────

def _drop_store(obj):
    '''c6fea92's tag step, first in the stack (it held every cut from a plain Apply): off.'''
    m = obj.modifiers.get(STORE)
    if m is None:
        return
    obj.modifiers.remove(m)
    g = bpy.data.node_groups.get(TAG_GROUP)
    if g is not None and g.users == 0:
        bpy.data.node_groups.remove(g)


def _bevels_all(obj):
    '''Every Bevel's face strength All (the old one kept, to put back when it's off).'''
    try:
        kept = json.loads(obj.get(_FSM_KEY, '{}'))
    except (TypeError, ValueError):
        kept = {}
    for m in obj.modifiers:
        if m.type == 'BEVEL' and m.face_strength_mode != 'FSTR_ALL':
            kept.setdefault(m.name, m.face_strength_mode)
            m.face_strength_mode = 'FSTR_ALL'
    obj[_FSM_KEY] = json.dumps(kept)


def _place(obj):
    '''MW Surface Normal Apply last (after MW Weighted Normal, pinned).'''
    am = obj.modifiers.get(APPLY)
    if am is None:
        return
    if not am.use_pin_to_last:
        am.use_pin_to_last = True
    i = obj.modifiers.find(APPLY)
    if i != len(obj.modifiers) - 1:
        _ot()._enforce_tail_order(obj)
        i = obj.modifiers.find(APPLY)
        if i != len(obj.modifiers) - 1:
            obj.modifiers.move(i, len(obj.modifiers) - 1)


def _sock(node, nm, out=False, kind=None):
    for s in (node.outputs if out else node.inputs):
        if s.name == nm and getattr(s, 'enabled', True) and (kind is None or s.type == kind):
            return s
    raise KeyError((node.bl_idname, nm, [(s.name, s.type) for s in (node.outputs if out else node.inputs)]))


_REACH = 'nodes["MW rim reach"].outputs[0].default_value'   # (the Apply group's rim reach: the driver's path)


def _reach_driven(obj):
    '''The Apply group's rim reach follows MW Bevel's width: MW Bevel there, its width a length (in percent: a fixed
       5 cm; none: _reach_want).'''
    bev = obj.modifiers.get('MW Bevel')
    return bev is not None and bev.type == 'BEVEL' and bev.offset_type != 'PERCENT'


def _reach_fc(g):
    '''g's rim reach driver, or None.'''
    ad = g.animation_data
    return ad.drivers.find(_REACH) if ad is not None else None


def _reach_keyed(obj):
    '''MW Bevel's width set by obj's own animation (keys, a driver, an NLA strip: _anim_mask): the rim reach follows it
       by a driver on the group then, else it's a value kept up in place (_reach_want) — 2026-11-25: on Blender 5.3 a
       driver on a node group, muted too, re-evaluated every part using the group at each frame change (20 static parts:
       250 ms a frame change, 0.006 ms on 5.2).'''
    bev = obj.modifiers.get('MW Bevel')
    return bev is not None and bev.type == 'BEVEL' and 'width' in _anim_mask(obj).get('MW Bevel', ())


def _reach_want(obj):
    '''The rim reach as a value, as the group's float holds it: twice MW Bevel's width (a length), 5 cm in percent —
       None with no MW Bevel: kept as it is (an Apply under a Half Bevel bakes MW Bevel, the reach of its width
       stays).'''
    bev = obj.modifiers.get('MW Bevel')
    if bev is None or bev.type != 'BEVEL':
        return None
    return float(np.float32(0.05 if bev.offset_type == 'PERCENT' else 2.0 * bev.width))


def _reach_stale(obj, g):
    '''g's rim reach a value (no driver) not the one obj's MW Bevel wants now: written in place, the timer may (a hand
       edit of the width, Q > Bevel's drag, percent and back, an undo) — _drop_reach. Never a linked group's.'''
    if g.library is not None or _reach_fc(g) is not None:
        return False
    r = _reach_want(obj)
    n = g.nodes.get('MW rim reach')
    return r is not None and n is not None and n.outputs[0].default_value != r


def _reach_behind(obj, g):
    '''MW Bevel there, its width a length, but g's rim reach driven by a driver Blender gave up on (none at all is a
       value kept up in place: _reach_stale — 2026-11-19, Q > Bevel after the first cut left the reach at 5 cm with no
       driver, the group never built again, and plain Q > AutoShade called it up to date). Only that way: built again
       once MW Bevel is gone (an Apply under a Half Bevel bakes it), the fixed 5 cm put a 20 cm part's rims 12-18 deg
       off the look they had live.'''
    if not _reach_driven(obj):
        return False
    fc = _reach_fc(g)
    return fc is not None and not fc.driver.is_valid


def _width_driver(obj):
    '''obj's own driver of MW Bevel's width (not muted, not reading obj as 'self', no modifiers on its curve: a copy is
       doubled through its keys, _doubled), or None.'''
    ad = obj.animation_data
    fc = ad.drivers.find('modifiers["MW Bevel"].width') if ad is not None else None
    if fc is None or fc.mute or fc.driver is None or fc.driver.use_self or len(fc.modifiers):
        return None
    return fc


def _reach_other(obj, g):
    '''g's rim reach not the kind _build_apply makes for obj now: a driver where no animation sets MW Bevel's width (a
       value then: _reach_keyed), none where it does; else a doubled copy of obj's own driver of MW Bevel's width when
       it has one, else 2 x the width read off obj (keys: read again at every frame).'''
    fc = _reach_fc(g)
    if fc is None or fc.driver is None:
        return _reach_keyed(obj)   # (none: its values written meanwhile, _follow_values)
    if not _reach_keyed(obj):
        return True
    src = _width_driver(obj)
    if src is not None:
        return _driver_sig(fc)[:4] != _driver_sig(src)[:4]
    d = fc.driver
    if d.type != 'SCRIPTED' or d.expression != '2.0 * w' or len(d.variables) != 1:
        return True
    t = d.variables[0].targets[0]
    return t.id != obj or t.data_path != 'modifiers["MW Bevel"].width'


def _doubled(fc):
    '''Driver fc's value doubled through its own curve (none of its modifiers: _width_driver): its keys' values (a
       curve scales with them), or a Generator when it has none.'''
    if len(fc.keyframe_points):
        for k in fc.keyframe_points:
            k.co[1] *= 2.0
            k.handle_left[1] *= 2.0
            k.handle_right[1] *= 2.0
        fc.update()
    else:
        fc.modifiers.new('GENERATOR').coefficients = (0.0, 2.0)


def _template():
    '''The Apply group built once ahead of a part's first cut (preload_template), or None — none of this build: a part's
       own group is a copy of it (_build_apply), Blender's work, a few ms; built node by node from here, 0.3 s.'''
    t = bpy.data.node_groups.get(_TEMPLATE)
    if (t is None or t.library is not None or t.bl_idname != 'GeometryNodeTree'
            or t.get('mw_nt_version') != _GROUP_VERSION):
        return None
    return t


def preload_template():
    '''The template (_template) built when there's none of this build — from the add-on's preload timer (no undo step,
       the file not marked changed; nothing uses it, so a save leaves it out). Whether one was.'''
    if _template() is not None:
        return False
    old = bpy.data.node_groups.get(_TEMPLATE)
    if old is not None:
        if old.library is not None or old.users:
            return False   # (not ours to take out: the cut builds its group as before)
        bpy.data.node_groups.remove(old)
    t = bpy.data.node_groups.new(_TEMPLATE, 'GeometryNodeTree')
    try:
        _fill_apply(t, None)
    except Exception:
        bpy.data.node_groups.remove(t)
        raise
    return True


def _build_apply(obj, tw, ng=None):
    '''The Apply's node group for obj and its twin (v7: the module docstring's rules) — built again into ng when given
       (its nodes and driver made afresh: 2026-11-21, a new group each time, the step re-pointed at it); a new one a copy
       of the template built ahead of the first cut (_template — 2026-11-30: built here node by node it held a part's
       first cut up 0.3 s, Ryuu: "the first cutter is a bit delayed ... It's like half a second").'''
    name = '%s (%s)' % (APPLY, obj.name)
    sockets = [('INPUT', 'NodeSocketGeometry'), ('OUTPUT', 'NodeSocketGeometry')]
    kept = None   # (its rim reach as it was: kept with MW Bevel gone, _reach_want)
    if ng is None:
        t = _template()
        if t is not None:
            ng = t.copy()
            ng.name = name
            _part_apply(ng, obj, tw, None)
            return ng
        ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    else:
        ad = ng.animation_data
        if ad is not None:
            for fc in list(ad.drivers):
                ad.drivers.remove(fc)
        n = ng.nodes.get('MW rim reach')
        kept = n.outputs[0].default_value if n is not None else None
        ng.nodes.clear()
        if sorted((it.in_out, it.socket_type) for it in ng.interface.items_tree
                  if getattr(it, 'item_type', 'SOCKET') == 'SOCKET') != sockets:
            ng.interface.clear()
        if not ng.name.startswith(name):
            ng.name = name
    _fill_apply(ng, kept)
    _part_apply(ng, obj, tw, kept)
    return ng


def _fill_apply(ng, kept=None):
    '''The Apply group's nodes into ng (none in it yet) — no part's own: its twin's Object Info (_TWIN_NODE) reading
       nothing, the rim reach kept (else 5 cm), no driver; _part_apply gives it a part's.'''
    if not len(ng.interface.items_tree):
        ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, L = ng.nodes, ng.links
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    G = gi.outputs[0]

    def new(idname, **props):
        n = N.new(idname)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def compare(a, op, b, dtype='FLOAT'):
        n = new('FunctionNodeCompare', data_type=dtype, operation=op)
        L.new(a, n.inputs[0] if dtype == 'FLOAT' else _sock(n, 'A', kind='INT'))
        if isinstance(b, (int, float)):
            (n.inputs[1] if dtype == 'FLOAT' else _sock(n, 'B', kind='INT')).default_value = b
        else:
            L.new(b, n.inputs[1])
        return _sock(n, 'Result', True)

    def boolean(op, a, b=None):
        n = new('FunctionNodeBooleanMath', operation=op)
        L.new(a, n.inputs[0])
        if b is not None:
            L.new(b, n.inputs[1])
        return n.outputs[0]

    def on_domain(field, domain, dtype='FLOAT'):
        n = new('GeometryNodeFieldOnDomain', data_type=dtype, domain=domain)
        L.new(field, _sock(n, 'Value'))
        return _sock(n, 'Value', True)

    def fmath(op, a, b):
        n = new('ShaderNodeMath', operation=op)
        for k, x in enumerate((a, b)):
            if isinstance(x, (int, float)):
                n.inputs[k].default_value = x
            else:
                L.new(x, n.inputs[k])
        return n.outputs[0]

    def normalize(v):
        n = new('ShaderNodeVectorMath', operation='NORMALIZE')
        L.new(v, n.inputs[0])
        return _sock(n, 'Vector', True)

    def position():
        return new('GeometryNodeInputPosition').outputs[0]

    def inset_position(k):
        '''Each corner's position k (0-1) of the way to its face's middle.'''
        mx = new('ShaderNodeMix', data_type='VECTOR', factor_mode='UNIFORM')
        _sock(mx, 'Factor', kind='VALUE').default_value = k
        L.new(position(), _sock(mx, 'A', kind='VECTOR'))
        L.new(on_domain(position(), 'FACE', 'FLOAT_VECTOR'), _sock(mx, 'B', kind='VECTOR'))
        return _sock(mx, 'Result', True, kind='VECTOR')

    def normal_of(geometry, at):
        sn = new('GeometryNodeSampleNearestSurface', data_type='FLOAT_VECTOR')
        L.new(geometry, _sock(sn, 'Mesh'))
        L.new(new('GeometryNodeInputNormal').outputs[0], _sock(sn, 'Value'))
        L.new(at, _sock(sn, 'Sample Position'))
        return normalize(_sock(sn, 'Value', True))

    def value_of(geometry, value, at):
        '''A float field of geometry (evaluated on it) at its face nearest to at.'''
        sn = new('GeometryNodeSampleNearestSurface', data_type='FLOAT')
        L.new(geometry, _sock(sn, 'Mesh'))
        L.new(value, _sock(sn, 'Value'))
        L.new(at, _sock(sn, 'Sample Position'))
        return _sock(sn, 'Value', True)

    def part(selection):
        sep = new('GeometryNodeSeparateGeometry', domain='FACE')
        L.new(G, sep.inputs[0])
        L.new(selection, _sock(sep, 'Selection'))
        return _sock(sep, 'Selection', True)

    def distance_to(geometry):
        '''(distance, there): to the nearest face of geometry; there False when it has none (its distance reads 0).'''
        gp = new('GeometryNodeProximity', target_element='FACES')
        L.new(geometry, _sock(gp, 'Geometry'))
        L.new(position(), _sock(gp, 'Sample Position'))
        return _sock(gp, 'Distance', True), _sock(gp, 'Is Valid', True)

    def switch(cond, if_false, if_true):
        n = new('GeometryNodeSwitch', input_type='VECTOR')
        L.new(cond, _sock(n, 'Switch'))
        L.new(if_false, _sock(n, 'False'))
        L.new(if_true, _sock(n, 'True'))
        return _sock(n, 'Output', True)

    def fval(cond, if_false, if_true):
        n = new('GeometryNodeSwitch', input_type='FLOAT')
        L.new(cond, _sock(n, 'Switch'))
        for nm, x in (('False', if_false), ('True', if_true)):
            sk = _sock(n, nm)
            if isinstance(x, (int, float)):
                sk.default_value = x
            else:
                L.new(x, sk)
        return _sock(n, 'Output', True)

    def ramp(d, lo, hi):
        '''0 up to lo, 1 from hi on, smooth between (lo, hi: sockets or numbers).'''
        mr = new('ShaderNodeMapRange', data_type='FLOAT', interpolation_type='SMOOTHSTEP', clamp=True)
        L.new(d, _sock(mr, 'Value', kind='VALUE'))
        for nm, x in (('From Min', lo), ('From Max', hi)):
            sk = _sock(mr, nm, kind='VALUE')
            if isinstance(x, (int, float)):
                sk.default_value = x
            else:
                L.new(x, sk)
        _sock(mr, 'To Min', kind='VALUE').default_value = 0.0
        _sock(mr, 'To Max', kind='VALUE').default_value = 1.0
        return _sock(mr, 'Result', True, kind='VALUE')

    def vmix(fac, a, b):
        n = new('ShaderNodeMix', data_type='VECTOR', factor_mode='UNIFORM')
        L.new(fac, _sock(n, 'Factor', kind='VALUE'))
        L.new(a, _sock(n, 'A', kind='VECTOR'))
        L.new(b, _sock(n, 'B', kind='VECTOR'))
        return _sock(n, 'Result', True, kind='VECTOR')

    def vmath(op, a, b):
        n = new('ShaderNodeVectorMath', operation=op)
        L.new(a, n.inputs[0])
        L.new(b, n.inputs[1])
        return _sock(n, 'Value' if op == 'DOT_PRODUCT' else 'Vector', True)

    def corner_at(off):
        '''Each corner's neighbour off corners round its face (1: the next, -1: the one before): its position.'''
        oc = new('GeometryNodeOffsetCornerInFace')
        L.new(new('GeometryNodeInputIndex').outputs[0], _sock(oc, 'Corner Index'))
        _sock(oc, 'Offset').default_value = off
        vc = new('GeometryNodeVertexOfCorner')
        L.new(_sock(oc, 'Corner Index', True), _sock(vc, 'Corner Index'))
        ev = new('GeometryNodeFieldAtIndex', data_type='FLOAT_VECTOR', domain='POINT')
        L.new(_sock(vc, 'Vertex Index', True), _sock(ev, 'Index'))
        L.new(position(), _sock(ev, 'Value'))
        return _sock(ev, 'Value', True)

    def vlen(v):
        n = new('ShaderNodeVectorMath', operation='LENGTH')
        L.new(v, n.inputs[0])
        return _sock(n, 'Value', True)

    def inward_position(k):
        '''inset_position(k) — but at a corner the way to its face's middle leaves (an n-gon bent round a cut: its
           middle lies outside that corner) along the corner's own inward bisector, k of its shortest edge (or of the
           way to the middle, when shorter): inside the corner, next to it. Read per corner. — 2026-11-21: toward the
           middle, a big flat face's corners by an applied cut read the twin's bevel strip across the face's edge:
           15.4 deg triangle streaks over the front face.'''
        c = position()
        fn = on_domain(new('GeometryNodeInputNormal').outputs[0], 'FACE', 'FLOAT_VECTOR')
        e_in, e_out = vmath('SUBTRACT', c, corner_at(-1)), vmath('SUBTRACT', corner_at(1), c)
        # (into the face from each edge: a face runs counter-clockwise round its normal)
        l_in, l_out = vmath('CROSS_PRODUCT', fn, e_in), vmath('CROSS_PRODUCT', fn, e_out)
        to_mid = vmath('SUBTRACT', on_domain(position(), 'FACE', 'FLOAT_VECTOR'), c)
        a_in = compare(vmath('DOT_PRODUCT', l_in, to_mid), 'GREATER_THAN', 0.0)
        a_out = compare(vmath('DOT_PRODUCT', l_out, to_mid), 'GREATER_THAN', 0.0)
        convex = compare(vmath('DOT_PRODUCT', vmath('CROSS_PRODUCT', e_in, e_out), fn), 'GREATER_THAN', 0.0)
        # (inside a convex corner: in from both edges; a reflex one: from either)
        inside = boolean('OR', boolean('AND', a_in, a_out),
                         boolean('AND', boolean('NOT', convex), boolean('OR', a_in, a_out)))
        # (the shortest edge, not the way to the middle: 1 % of that went 45 deg across a strip of a round, up to
        # 0.8 deg off the round's own look)
        step = fmath('MULTIPLY', fmath('MINIMUM', vlen(to_mid), fmath('MINIMUM', vlen(e_in), vlen(e_out))), k)
        sc = new('ShaderNodeVectorMath', operation='SCALE')
        L.new(normalize(vmath('ADD', normalize(l_in), normalize(l_out))), sc.inputs[0])
        L.new(step, _sock(sc, 'Scale'))
        along = vmath('ADD', c, _sock(sc, 'Vector', True))
        return on_domain(switch(inside, along, inset_position(k)), 'CORNER', 'FLOAT_VECTOR')

    far = 1.0e4

    # the twin's normal at each corner: the uncut look
    oi = new('GeometryNodeObjectInfo', transform_space='ORIGINAL')
    oi.name = oi.label = _TWIN_NODE   # (its object the part's twin: _part_apply)
    tw_geo = _sock(oi, 'Geometry', True)
    # 1 % in toward the face's middle: a corner right on the twin's sharp edge could read the other face (90° streak);
    # never out of the face (inward_position)
    twinN = normal_of(tw_geo, inward_position(0.01))
    # v18: the kept surface read without the twin's bands (_BAND_KEY: the twin's shading only) — where a face lies and
    # which way the twin faces at its middle (Ryuu, 2026-11-29, his Cube.003: a band of the recess's back wall under
    # its round made the wall read as the surface, its bottom corners 4 mm from the twin's end walls took their
    # normals: a dark fan over the wall, none with AutoShade off)
    tw_bd = new('GeometryNodeInputNamedAttribute', data_type='INT')
    _sock(tw_bd, 'Name').default_value = _BAND_KEY
    tw_sep = new('GeometryNodeSeparateGeometry', domain='FACE')
    L.new(tw_geo, tw_sep.inputs[0])
    L.new(boolean('NOT', boolean('AND', _sock(tw_bd, 'Exists', True),
                                 compare(_sock(tw_bd, 'Attribute', True), 'GREATER_THAN', 0, 'INT'))),
          _sock(tw_sep, 'Selection'))
    tw_core = _sock(tw_sep, 'Selection', True)
    twin_mid = normal_of(tw_core, inset_position(0.01))   # (a face's own read, at its middle: as it always was)
    # v14: the twin's face read there one of its bevel's (face strength Medium / Weak, read on the twin) — a flat face
    # of the surface reading it lies past an edge the twin rounds and the object no longer has (Ryuu, 2026-11-23: a
    # Union flush with the top and out past the side, the top face's corners at the old edge read the twin's round
    # 0.01 off it, 18 deg wedges over the face, none with AutoShade off)
    tw_fn = new('GeometryNodeInputNamedAttribute', data_type='INT')
    _sock(tw_fn, 'Name').default_value = _FW
    tw_rd = new('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    _sock(tw_rd, 'Name').default_value = _ROUND
    tw_bevel_f = fval(boolean('OR', boolean('AND', _sock(tw_fn, 'Exists', True),
                                            compare(_sock(tw_fn, 'Attribute', True), 'LESS_THAN', 1000, 'INT')),
                              boolean('AND', _sock(tw_rd, 'Exists', True), _sock(tw_rd, 'Attribute', True))), 0.0, 1.0)
    tw_round = compare(value_of(tw_geo, tw_bevel_f, inward_position(0.01)), 'GREATER_THAN', 0.5)
    # MW Bevel's faces (face strength All: strips Medium, corner patches Weak, the rest Strong; no bevel, no face
    # strength: every face Strong)
    fn = new('GeometryNodeInputNamedAttribute', data_type='INT')
    _sock(fn, 'Name').default_value = _FW
    fw, fw_there = _sock(fn, 'Attribute', True), _sock(fn, 'Exists', True)
    # v14: and under a Half Bevel's level the faces MW Bevel made, kept in '.mw_round' (MW Round Mark drops face
    # strength; the Half Bevel marks only its own, every other face Strong — read alone, MW Bevel's strips were
    # surface or walls: 80 creases up to 25 deg on his cube with a Half Bevel, none with AutoShade off, 2026-11-23)
    rd = new('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    _sock(rd, 'Name').default_value = _ROUND
    rounded = boolean('AND', _sock(rd, 'Exists', True), _sock(rd, 'Attribute', True))
    bevel = boolean('OR', boolean('AND', fw_there, compare(fw, 'LESS_THAN', 1000, 'INT')), rounded)
    # v15: and its corner patches, kept by MW Round Mark 2 in '.mw_round_patch' (read as strips, the rim's blend went
    # onto them: 24.6 deg off in his Cube.003's pocket corners, a bright spot, 2026-11-23)
    rdp = new('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    _sock(rdp, 'Name').default_value = _ROUND_PATCH
    patch = boolean('OR', boolean('AND', fw_there, compare(fw, 'LESS_THAN', -1000, 'INT')),
                    boolean('AND', _sock(rdp, 'Exists', True), _sock(rdp, 'Attribute', True)))
    # the surface before the cuts, found by position (v7: c6fea92's tag, stored before the cuts, was every face's once
    # the cuts were applied): a face facing as the twin does there (within 30 deg: a wall faces across it) and lying on
    # it, on average within ten thousandths of the object's size (v9: every point within one thousandth left the faces
    # round a vertex merged by hand 2.2 cm off his sphere as walls, 2026-11-05 — their shading plain, the rim's blend
    # beside them thrown); each corner of one then the twin's normal the nearer it lies to the twin (on it within a
    # thousandth: the twin's; five thousandths off and more: what MW Weighted Normal made), smooth between
    d_tw, tw_there = distance_to(tw_core)
    bb = new('GeometryNodeBoundBox')
    L.new(G, _sock(bb, 'Geometry'))
    span = new('ShaderNodeVectorMath', operation='DISTANCE')
    L.new(_sock(bb, 'Min', True), span.inputs[0])
    L.new(_sock(bb, 'Max', True), span.inputs[1])
    tol = fmath('MAXIMUM', fmath('MULTIPLY', _sock(span, 'Value', True), _TOL), 1e-6)
    d_on = fval(tw_there, far, d_tw)
    # (and its middle on it too, v11: a flat cut across his sphere's top left one cap face of 35 sides, every corner
    # on the rim — on the sphere — its middle 29 cm inside it: read as surface, the cap took the sphere's normals and
    # the bevel between them none of its own, 2026-11-05 "the bevel is not beveling")
    lim = fmath('MULTIPLY', tol, 10.0)
    # v14: outside the twin — past its surface along its normal there, more than two thousandths of the object's size:
    # what a Union added (a cut only takes away). The twin, the surface before the cuts, has nothing there: a bevel's
    # corner reads MW Weighted Normal's instead of the twin's normal (Ryuu, 2026-11-23: a Union out past the cube's
    # side, its bevel's corners read the twin's side wall, 65 deg creases against the top face)
    gp_o = new('GeometryNodeProximity', target_element='FACES')
    L.new(tw_geo, _sock(gp_o, 'Geometry'))
    L.new(position(), _sock(gp_o, 'Sample Position'))
    out_d = vmath('DOT_PRODUCT', vmath('SUBTRACT', position(), _sock(gp_o, 'Position', True)),
                  normal_of(tw_geo, position()))
    outside = boolean('AND', tw_there, compare(out_d, 'GREATER_THAN', fmath('MULTIPLY', tol, 2.0)))
    twinB = switch(outside, twinN, new('GeometryNodeInputNormal').outputs[0])
    near_f = boolean('AND', compare(on_domain(on_domain(d_on, 'POINT'), 'FACE'), 'LESS_THAN', lim),
                     compare(on_domain(d_on, 'FACE'), 'LESS_THAN', lim))
    dot = new('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    L.new(new('GeometryNodeInputNormal').outputs[0], dot.inputs[0])
    L.new(twin_mid, dot.inputs[1])
    facing = compare(on_domain(_sock(dot, 'Value', True), 'FACE'), 'GREATER_THAN', _FACING)
    tagged_f = boolean('AND', near_f, facing)
    off_tw = ramp(d_on, tol, fmath('MULTIPLY', tol, 5.0))
    surface = part(boolean('AND', tagged_f, boolean('NOT', bevel)))
    walls = part(boolean('AND', boolean('NOT', tagged_f), boolean('NOT', bevel)))
    (d_s, s_there), (d_w, w_there) = distance_to(surface), distance_to(walls)
    # v21: the part as it is, minus its live cuts — its base twin (_keep_base: only a part keeping its surface has one;
    # with none every read below finds nothing, the look v20 gave). A face off the kept surface lying on it (a wall of a
    # cut applied, a round made on one in Edit Mode) takes its normal there, as a face of the surface takes the twin's
    # (Ryuu, 2026-12-03, his Cube.003: a live cut through a Ctrl+B round between an applied notch's walls split the
    # round's long faces and MW Weighted Normal's weights moved all along them — "a clear shading problem", AutoShade
    # 0.78 deg off it at most there); a rim strip of a cut through one meets it on that edge (rimN below). Read a
    # thousandth of the way in, not a hundredth: where nothing cuts, the base twin is the part itself, a corner's normal
    # there its own (a hundredth in, a strip's corner read 0.3 deg off it).
    ob = new('GeometryNodeObjectInfo', transform_space='ORIGINAL')
    ob.name = ob.label = _BASE_NODE   # (its object the part's base twin: _part_apply)
    bt_geo = _sock(ob, 'Geometry', True)
    in_b = inward_position(0.001)
    btN = normal_of(bt_geo, in_b)
    bt_mid = normal_of(bt_geo, inset_position(0.01))
    d_bt, bt_there = distance_to(bt_geo)
    d_bo = fval(bt_there, far, d_bt)
    lim_b = fmath('MULTIPLY', tol, 2.0)   # (on it: the same mesh — where nothing cuts, the very same points)
    near_b = boolean('AND', compare(on_domain(on_domain(d_bo, 'POINT'), 'FACE'), 'LESS_THAN', lim_b),
                     compare(on_domain(d_bo, 'FACE'), 'LESS_THAN', lim_b))
    facing_b = compare(on_domain(vmath('DOT_PRODUCT', new('GeometryNodeInputNormal').outputs[0], bt_mid), 'FACE'),
                       'GREATER_THAN', _FACING)
    bsurf_f = boolean('AND', boolean('AND', near_b, facing_b),
                      boolean('AND', boolean('NOT', tagged_f), boolean('NOT', bevel)))
    d_b, b_there = distance_to(part(bsurf_f))
    # (and where the base twin there is one of MW Bevel's faces, or faces 30 deg or more off the corner's own face, what
    # MW Weighted Normal made — the surface's v14 / v18 rules: a Union carried the face past an edge it rounds)
    bt_fn = new('GeometryNodeInputNamedAttribute', data_type='INT')
    _sock(bt_fn, 'Name').default_value = _FW
    bt_rd = new('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    _sock(bt_rd, 'Name').default_value = _ROUND
    bt_bevel_f = fval(boolean('OR', boolean('AND', _sock(bt_fn, 'Exists', True),
                                            compare(_sock(bt_fn, 'Attribute', True), 'LESS_THAN', 1000, 'INT')),
                              boolean('AND', _sock(bt_rd, 'Exists', True), _sock(bt_rd, 'Attribute', True))), 0.0, 1.0)
    bt_round = compare(value_of(bt_geo, bt_bevel_f, in_b), 'GREATER_THAN', 0.5)
    b_away = compare(vmath('DOT_PRODUCT', btN, on_domain(new('GeometryNodeInputNormal').outputs[0], 'FACE',
                                                         'FLOAT_VECTOR')), 'LESS_THAN', _FACING)
    off_b = ramp(d_bo, fmath('MULTIPLY', tol, 0.5), lim_b)
    on_bt = fval(bt_there, 0.0, fmath('SUBTRACT', 1.0, off_b))
    cur_b = new('GeometryNodeInputNormal').outputs[0]
    bsurfN = switch(boolean('OR', bt_round, b_away), normalize(vmix(off_b, btN, cur_b)), cur_b)
    # the walls' own shading, apart from the rest (MW Weighted Normal's corner normals drift inside a wall, toward the
    # floor's bevel — read there the rim's wall side jumped 4 deg off the wall): smooth by angle on their own, sharp
    # past 30 deg — a box's walls flat, each its own, a round hole's facets smooth into one (their flat normals, 11
    # deg apart round a 32-sided hole, gave the rim a 13 deg crease from strip to strip); read 10 % in toward the
    # strip's middle (where two walls meet at a corner of the cut: the one the strip runs along)
    flat = new('GeometryNodeSetMeshNormal', mode='SHARPNESS')
    L.new(walls, _sock(flat, 'Mesh'))
    try:
        _sock(flat, 'Remove Custom').default_value = True
    except KeyError:
        pass
    ea = new('GeometryNodeInputMeshEdgeAngle')
    try:
        L.new(compare(_sock(ea, 'Unsigned Angle', True), 'GREATER_THAN', math.radians(30.0)),
              _sock(flat, 'Edge Sharpness'))
    except KeyError:
        pass
    wallN = normal_of(_sock(flat, 'Mesh', True), inset_position(0.1))
    # the reach: twice MW Bevel's width (a rim strip lies within about 1.4 widths of both its sides), kept up with the
    # bevel (a bevel measured in percent: 5 cm; none: the reach it had, else 5 cm) — a value (_reach_want, the look
    # writes it in place), driven only where the part's animation sets the width: 2026-11-25, on Blender 5.3 any
    # driver on the group re-evaluated its part at every frame change
    rv = new('ShaderNodeValue')
    rv.name = rv.label = 'MW rim reach'
    rv.outputs[0].default_value = 0.05 if kept is None else kept   # (the part's own: _part_apply)
    reach = rv.outputs[0]
    # v16: across the rim's bevel, the strip's own look — MW Weighted Normal's, as with AutoShade off: inside a strip
    # every face round a vertex is the strip's, its normal their mean by area (to 0.03 deg on his Cube.004), the same
    # however the rest is split, on mirrored halves, live or applied; at the wall it meets the walls, which keep that
    # look too — and on its edge with the surface the twin's normal, so it meets the surface. (v6-v15 blended the twin's
    # normal into the wall's flat one by the share of the distances — a profile's own turn lost: Ryuu, 2026-11-23, his
    # Cube.004, 5 segments at 0.7, "it inflates the bevel ... puffs it up", 5.2 deg toward the surface by the wall.)
    # On the edge: within a hundredth of the rim's reach of the surface (the strip's first vertex in lies a segment away)
    cur_r = new('GeometryNodeInputNormal').outputs[0]
    # v20: a bevel's corner reads the twin's normal only where the twin is there — the corner on it (within half a
    # thousandth of the object's size; none past two): where the kept surface no longer has that shape, what MW Weighted
    # Normal made — on the rim's edge with the surface as on the object's own bevel below (Ryuu, 2026-12-01, his Cube: a
    # Ctrl+W chamfer from a cut's floor down to the front made again narrower, the kept surface still holding the first
    # one 1.5 cm deeper — the bevel along the chamfer's foot read the twin's front face past it, 45 deg creases against
    # the chamfer, none with AutoShade off)
    on_tw = fval(tw_there, 0.0, fmath('SUBTRACT', 1.0, ramp(_sock(gp_o, 'Distance', True),
                                                             fmath('MULTIPLY', tol, 0.5), fmath('MULTIPLY', tol, 2.0))))
    e_s = fmath('MULTIPLY', fmath('SUBTRACT', 1.0, ramp(fval(s_there, far, d_s), 0.0, fmath('MULTIPLY', reach, 0.01))),
                on_tw)

    def sc(v, f):
        n_ = new('ShaderNodeVectorMath', operation='SCALE')
        L.new(v, n_.inputs[0])
        L.new(f, _sock(n_, 'Scale'))
        return _sock(n_, 'Vector', True)
    # v21: and on its edge with a face the base twin holds (a cut through an applied wall, a round made on one), the
    # base twin's normal there — the kept surface's twin first where both. With no base twin, v20's to the bit.
    e_b = fmath('MULTIPLY', fmath('SUBTRACT', 1.0, ramp(fval(b_there, far, d_b), 0.0, fmath('MULTIPLY', reach, 0.01))),
                on_bt)
    e_bs = fmath('MULTIPLY', e_b, fmath('SUBTRACT', 1.0, e_s))
    rimN = normalize(vmath('ADD', vmath('ADD', sc(cur_r, fmath('MULTIPLY', fmath('SUBTRACT', 1.0, e_s),
                                                                       fmath('SUBTRACT', 1.0, e_b))),
                                        sc(twinB, e_s)), sc(btN, e_bs)))
    # MW Bevel's faces, blended per corner by how far it lies from a wall and from the surface (v8: whole faces sorted
    # into rim strips, the object's own bevels and corner patches, each its own normal, made the normal jump wherever
    # two kinds met — Ryuu's sphere with a round hole: 66 creases over 5 deg in its bevel, the worst 85, none with the
    # transfer off, 2026-11-05 "the bevel is so fucked up"): near both the surface and a wall, the rim's blend; away
    # from every wall, the twin's normal (the object's own bevels: a cut splits a long face of the surface, and MW
    # Weighted Normal's weights shift with it far from the cut — a 27.7 deg line along the cube's edge otherwise); near
    # a wall but away from the surface (a strip down a pocket's inside corner, its floor's), what MW Weighted Normal
    # made. A corner both faces share reads the same distances: the same normal on both.
    # (no wall at all — a cutter being drawn that doesn't reach the mesh yet, or none: the distance to nothing reads
    # 0, which read as near, black lines, Ryuu, 2026-11-05 — so no wall reads far; the same for the surface)
    def fade(d):
        '''0 within reach, 1 past one and a half reaches, smooth between.'''
        return ramp(d, reach, fmath('MULTIPLY', reach, 1.5))

    def vscale(v, s):
        n = new('ShaderNodeVectorMath', operation='SCALE')
        L.new(v, n.inputs[0])
        L.new(s, _sock(n, 'Scale'))
        return _sock(n, 'Vector', True)

    def vadd(a, b):
        n = new('ShaderNodeVectorMath', operation='ADD')
        L.new(a, n.inputs[0])
        L.new(b, n.inputs[1])
        return _sock(n, 'Vector', True)

    # v10: each bevel face weighed as a whole, by its average distances (v6's sorting, soft: a strip down a cut's
    # inside corner, between two walls, only its top end near the surface, is no rim strip — per corner it read as one
    # there, a 23 deg line on the cube), then each vertex the mean of its bevel faces' weights: one weight at a corner
    # the faces share, no jump between them
    m = fval(bevel, 0.0, 1.0)
    away_w = fade(on_domain(fval(w_there, far, d_w), 'FACE'))
    away_s = fade(on_domain(fval(s_there, far, d_s), 'FACE'))
    # (a corner patch is no rim strip: where the rim turns at a corner of the cut, two walls by it, the blend read
    # either: what MW Weighted Normal made there, as v6 had it)
    # (v21: near the kept surface or a face the base twin holds — a strip of a cut through an applied wall a rim strip
    # too, met on that edge by the base twin's normal: rimN)
    away_b = fade(on_domain(fval(b_there, far, d_b), 'FACE'))
    w_rim_f = fmath('MULTIPLY', fmath('MULTIPLY', fmath('SUBTRACT', 1.0, away_w),
                                      fmath('SUBTRACT', 1.0, fmath('MULTIPLY', away_s, away_b))),
                    fval(patch, 1.0, 0.0))

    def bevel_mean(x_f):
        num = on_domain(on_domain(fmath('MULTIPLY', x_f, m), 'FACE'), 'POINT')
        den = on_domain(on_domain(m, 'FACE'), 'POINT')
        return fmath('DIVIDE', num, fmath('MAXIMUM', den, 1e-6))

    w_rim = bevel_mean(w_rim_f)
    # (v20: where the twin is there, as on the rim above; v21: and has this very face there — its face a quarter of the
    # corner's shortest edge in a bevel's of the same kind, a strip or a corner patch, facing as this one does: within
    # 2 deg all of it, none past 8. Elsewhere the twin's shape there isn't the object's: Ryuu, 2026-12-03,
    # his Cube.002, a pocket 2 cm deep in a notch's ceiling, made in Edit Mode — in the twin a graft island under the
    # kept ceiling, no edge there to round: the round along its rim read the twin's flat ceiling and walls, its corner
    # patches the strip down the pocket's corner edge (20.8 deg off), the bevel read narrower, "the bevel is smaller
    # with AutoShade on" — what MW Weighted Normal made there instead, as with AutoShade off)
    tw_rdp = new('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    _sock(tw_rdp, 'Name').default_value = _ROUND_PATCH
    tw_patch_f = fval(boolean('OR', boolean('AND', _sock(tw_fn, 'Exists', True),
                                            compare(_sock(tw_fn, 'Attribute', True), 'LESS_THAN', -1000, 'INT')),
                              boolean('AND', _sock(tw_rdp, 'Exists', True), _sock(tw_rdp, 'Attribute', True))),
                      0.0, 1.0)
    # (a quarter in, not a hundredth: where a cut split an edge before MW Bevel rounded it, the bevel's corner there
    # lies 0.7 mm along the profile off the twin's row line, a hundredth in read the twin's next row, 42 deg off — the
    # faces round a cube's corner under a Half Bevel left at MW Weighted Normal's, 8 deg off the round's look,
    # bg_autoshade_union_halfbevel K1. Found once, its kind and facing read off it)
    tw_near = new('GeometryNodeSampleNearest', domain='FACE')
    L.new(tw_geo, _sock(tw_near, 'Geometry'))
    L.new(inward_position(0.25), _sock(tw_near, 'Sample Position'))

    def tw_face(value, dtype='FLOAT'):
        si = new('GeometryNodeSampleIndex', data_type=dtype, domain='FACE')
        L.new(tw_geo, _sock(si, 'Geometry'))
        L.new(value, _sock(si, 'Value'))
        L.new(_sock(tw_near, 'Index', True), _sock(si, 'Index'))
        return _sock(si, 'Value', True)
    tw_kind = boolean('AND', compare(tw_face(tw_bevel_f), 'GREATER_THAN', 0.5),
                      boolean('XNOR', compare(tw_face(tw_patch_f), 'GREATER_THAN', 0.5), patch))
    tw_faces = vmath('DOT_PRODUCT', normalize(tw_face(new('GeometryNodeInputNormal').outputs[0], 'FLOAT_VECTOR')),
                     on_domain(new('GeometryNodeInputNormal').outputs[0], 'FACE', 'FLOAT_VECTOR'))
    same = fmath('MULTIPLY', fval(tw_kind, 0.0, 1.0),
                 ramp(tw_faces, math.cos(math.radians(8.0)), math.cos(math.radians(2.0))))
    # (and at a vertex only where every bevel face round it has its own there: the twin's normal at a vertex is its
    # faces' there — a corner patch the twin has the same, the strips beside it not: its strips' (MW Weighted Normal:
    # a strip outweighs a patch), 3.6 deg off the object's there)
    holds_v = ramp(fmath('DIVIDE', on_domain(on_domain(fmath('MULTIPLY', same, m), 'CORNER'), 'POINT'),
                         fmath('MAXIMUM', on_domain(on_domain(m, 'CORNER'), 'POINT'), 1e-6)), 0.9, 0.999)
    w_own = fmath('MULTIPLY', fmath('MULTIPLY', bevel_mean(away_w), holds_v), on_tw)
    w_cur = fmath('MAXIMUM', fmath('SUBTRACT', fmath('SUBTRACT', 1.0, w_rim), w_own), 0.0)
    cur = new('GeometryNodeInputNormal').outputs[0]
    bevN = normalize(vadd(vadd(vscale(rimN, w_rim), vscale(twinB, w_own)), vscale(cur, w_cur)))
    # and one normal per vertex over its bevel faces' corners, their mean: the wall a corner reads its normal from is
    # its face's (read a little in toward the middle, as a cut's corner needs), so two faces at a vertex could read
    # two walls — 28.6 deg on his sphere's messy rim, 11.5 on the cube where the cut's floor meets its side; a bevel is
    # round: no crease inside it anywhere
    bevN = normalize(on_domain(on_domain(vscale(bevN, m), 'CORNER', 'FLOAT_VECTOR'), 'POINT', 'FLOAT_VECTOR'))
    # v21: and on the edge with a face the base twin holds, its normal there — whatever a corner patch at the vertex
    # reads (the mean above took a patch's MW Weighted Normal's in: his Cube.003, 1.9 deg against the round where the
    # cut's corner patch met it). With no base twin, nothing.
    bevN = normalize(vmix(e_bs, bevN, btN))
    # v18: nor a twin normal facing 30 deg or more off the corner's own face (one read past the twin's surface there:
    # his Cube.003's back wall, its bottom corners 90 deg off — twins grafted before bands were marked)
    away = compare(vmath('DOT_PRODUCT', twinN, on_domain(new('GeometryNodeInputNormal').outputs[0], 'FACE',
                                                         'FLOAT_VECTOR')), 'LESS_THAN', _FACING)
    surfN = switch(boolean('OR', tw_round, away), normalize(vmix(off_tw, twinN, cur)), cur)
    out = switch(bevel, cur, bevN)
    out = switch(bsurf_f, out, bsurfN)   # (v21: a face the base twin holds, the kept surface not)
    out = switch(boolean('AND', tagged_f, boolean('NOT', bevel)), out, surfN)
    # never a normal of nothing (a blend of two opposite ones, a twin not evaluated yet): MW Weighted Normal's there
    ln = new('ShaderNodeVectorMath', operation='LENGTH')
    L.new(out, ln.inputs[0])
    out = switch(compare(_sock(ln, 'Value', True), 'GREATER_THAN', 0.5), cur, out)
    # nor one turned more than 90 deg from it (a strip MW Bevel folded over — long thin triangles at a rim: the blend
    # came out inside out, a 180 deg line where MW Weighted Normal alone has none)
    back = new('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    L.new(out, back.inputs[0])
    L.new(cur, back.inputs[1])
    out = switch(compare(_sock(back, 'Value', True), 'GREATER_THAN', 0.0), cur, out)
    # v18: a corner on a straight edge of its face (a point another face put there: where a crossing round's outline
    # meets a row's end) takes the normals the corners at that edge's two ends got, mixed by how far along it lies — the
    # twin can't give it one: there it is a corner of that face alone, and MW Weighted Normal's normal at it the face's
    # own (Ryuu, 2026-11-29, his Cube: ReBevel 0.512 / 12, the row the big round's outline meets at its end 1.07 deg off
    # all along it, "a tad of a wobble"). The normals read once (captured), the two ends' gathered from that.
    cap = new('GeometryNodeCaptureAttribute', domain='CORNER')
    cap.capture_items.new('VECTOR', 'Normal')
    L.new(G, _sock(cap, 'Geometry'))
    L.new(out, _sock(cap, 'Normal'))
    Gc, outc = _sock(cap, 'Geometry', True), _sock(cap, 'Normal', True)

    def at_corner(field, off):
        '''field (a corner's vector) at each corner's neighbour off corners round its face.'''
        oc = new('GeometryNodeOffsetCornerInFace')
        L.new(new('GeometryNodeInputIndex').outputs[0], _sock(oc, 'Corner Index'))
        _sock(oc, 'Offset').default_value = off
        ev = new('GeometryNodeFieldAtIndex', data_type='FLOAT_VECTOR', domain='CORNER')
        L.new(_sock(oc, 'Corner Index', True), _sock(ev, 'Index'))
        L.new(field, _sock(ev, 'Value'))
        return _sock(ev, 'Value', True)

    t_c = position()
    t_in, t_out = vmath('SUBTRACT', t_c, corner_at(-1)), vmath('SUBTRACT', corner_at(1), t_c)
    l_in, l_out = vlen(t_in), vlen(t_out)
    straight = boolean('AND', compare(vlen(vmath('CROSS_PRODUCT', t_in, t_out)), 'LESS_THAN',
                                      fmath('MULTIPLY', fmath('MULTIPLY', l_in, l_out), _T_STRAIGHT)),
                       compare(vmath('DOT_PRODUCT', t_in, t_out), 'GREATER_THAN', 0.0))
    along = fmath('DIVIDE', l_in, fmath('MAXIMUM', fmath('ADD', l_in, l_out), 1e-12))
    outT = switch(straight, outc, normalize(vmix(along, at_corner(outc, -1), at_corner(outc, 1))))
    smn = new('GeometryNodeSetMeshNormal', mode='FREE', domain='CORNER')
    L.new(Gc, _sock(smn, 'Mesh'))
    L.new(outT, _sock(smn, 'Custom Normal'))
    # v17: and round a fold — MW Bevel folded over itself (Clamp Overlap off, a cut's wall nearer an edge than its
    # width): a face of the bevel turned more than 90 deg from a neighbour of another kind across an edge (a strip and a
    # corner patch, the bevel and a face it didn't make), more than 170 from one of its own kind (strip and strip, patch
    # and patch: turned right over), a strip's face more than 90 from two of its strip's, or more than 50 deg from every
    # one (a sliver turned sideways) — every corner at its verts MW Weighted Normal's, as with AutoShade off: the fold
    # shows as back faces, nothing of it spreads (Ryuu, 2026-11-25: his Cylinder, a wall 1.96 cm from its side edge
    # under a 2.68 cm bevel — the vertex mean above took the folded strip's inward normals with the rim's, up to 89 deg
    # off, a dark smear over the rim and down the wall; none with AutoShade off). Two faces of one kind turn past 90 deg
    # in a bevel that holds too: an even segment count round an acute rim, at its middle edge and in its corner patches
    # (2 segments over a 30 deg wedge: 137 deg) — 2026-11-25, read at 90 there, Q > Bevel at 2 segments lost its round
    # down his notch's 118 deg wall, a hard line 65 deg off the step before. A profile's turns go one way, 180 deg at
    # most in all: past 90 at one edge of a face at most. A part with no bevel's faces, or no edge turned past 50 deg,
    # takes the step above as it was, nothing more read: the switch is on the whole mesh
    ea_f = new('GeometryNodeInputMeshEdgeAngle')
    ang_e = _sock(ea_f, 'Unsigned Angle', True)
    apart_e = on_domain(fval(compare(ang_e, 'GREATER_THAN', _SLIVER), 0.0, 1.0), 'EDGE')
    st = new('GeometryNodeAttributeStatistic', data_type='FLOAT', domain='EDGE')
    L.new(G, _sock(st, 'Geometry'))
    L.new(fmath('MULTIPLY', apart_e, fval(boolean('OR', fw_there, _sock(rd, 'Exists', True)), 0.0, 1.0)),
          _sock(st, 'Attribute'))
    # (on an edge, its two faces' mean: 1 where both are a strip's, or both a patch's)
    strip_f = on_domain(fval(boolean('AND', bevel, boolean('NOT', patch)), 0.0, 1.0), 'FACE')
    patch_f = on_domain(fval(patch, 0.0, 1.0), 'FACE')
    strips_e = compare(strip_f, 'GREATER_THAN', 0.999)
    same_e = boolean('OR', strips_e, compare(patch_f, 'GREATER_THAN', 0.999))
    turned = on_domain(on_domain(fval(compare(ang_e, 'GREATER_THAN', fval(same_e, _FOLD, _FOLD_SAME)), 0.0, 1.0),
                                 'EDGE'), 'FACE')
    # (a face's edges between two strips' faces turned past 90 deg, how many: their share times its edges)
    nb = new('GeometryNodeInputMeshFaceNeighbors')
    share = on_domain(on_domain(fval(boolean('AND', strips_e, compare(ang_e, 'GREATER_THAN', _FOLD)), 0.0, 1.0),
                                'EDGE'), 'FACE')
    twice = compare(fmath('MULTIPLY', share, _sock(nb, 'Vertex Count', True)), 'GREATER_THAN', 1.5)
    folded = boolean('OR', boolean('OR', compare(turned, 'GREATER_THAN', 0.0), twice),
                     compare(on_domain(apart_e, 'FACE'), 'GREATER_THAN', 0.999))
    fold_f = on_domain(fval(boolean('AND', bevel, folded), 0.0, 1.0), 'FACE')
    by_fold = compare(on_domain(fold_f, 'POINT'), 'GREATER_THAN', 0.0)
    smf = new('GeometryNodeSetMeshNormal', mode='FREE', domain='CORNER')
    L.new(Gc, _sock(smf, 'Mesh'))
    # v19: MW Bevel's own faces only — a face of the surface at a fold keeps the twin's normal (Ryuu, 2026-11-29, a
    # pocket cut into his concave round: its rim's bevel folded at the pocket's corners, the round's rows there took MW
    # Weighted Normal's at those points and the twin's at their far ends — each row turned 1.7 deg along its length, a
    # break in the stripes; "it's a concave bevel that has issues")
    L.new(switch(boolean('AND', by_fold, bevel), outT, cur), _sock(smf, 'Custom Normal'))
    pick = new('GeometryNodeSwitch', input_type='GEOMETRY')
    L.new(compare(_sock(st, 'Sum', True), 'GREATER_THAN', 0.5), _sock(pick, 'Switch'))   # (Sum: Max sorts them all)
    L.new(_sock(smn, 'Mesh', True), _sock(pick, 'False'))
    L.new(_sock(smf, 'Mesh', True), _sock(pick, 'True'))
    L.new(_sock(pick, 'Output', True), go.inputs[0])
    ng['mw_nt_version'] = _GROUP_VERSION


def _part_apply(ng, obj, tw, kept):
    '''The Apply group ng (_fill_apply's, or a copy of the template) given obj's own: the twin it reads, its rim reach as
       obj's MW Bevel wants it, the driver where the part's animation sets the width; its marks.'''
    oi = ng.nodes.get(_TWIN_NODE) or next((n for n in ng.nodes if n.bl_idname == 'GeometryNodeObjectInfo'), None)
    _sock(oi, 'Object').default_value = tw
    _set_base(ng, obj)   # (v21: its base twin, while it keeps its surface: _keep_base)
    rv = ng.nodes['MW rim reach']
    rv.outputs[0].default_value = 0.05 if kept is None else kept
    bev = obj.modifiers.get('MW Bevel')
    if bev is not None and bev.type == 'BEVEL':
        rv.outputs[0].default_value = _reach_want(obj)
    if bev is not None and bev.type == 'BEVEL' and _reach_keyed(obj):
        # (a width the part's own driver sets: that driver copied, doubled — 2026-11-25: a variable reading the width
        # isn't read again at a frame change then, the reach stayed at the first frame's: 77 deg off at frame 10)
        src = _width_driver(obj)
        fcu = ng.animation_data_create().drivers.from_existing(src_driver=src) if src is not None else None
        if fcu is not None:
            fcu.data_path, fcu.array_index = _REACH, 0
            _doubled(fcu)
            fcu.driver.type = fcu.driver.type   # (the depsgraph told of it)
        else:
            fcu = ng.driver_add(_REACH)
            drv = fcu.driver
            drv.type = 'SCRIPTED'
            var = drv.variables.new()
            var.name, var.type = 'w', 'SINGLE_PROP'
            var.targets[0].id_type = 'OBJECT'
            var.targets[0].id = obj
            var.targets[0].data_path = 'modifiers["MW Bevel"].width'
            drv.expression = '2.0 * w'   # (a simple expression: it runs with Python scripts off too)
        # (muted while the width is in percent, live again once it's a length: _drop_reach — 2026-11-21: none made in
        # percent, a switch back to a length muted the part till the next tool)
        fcu.mute = not _reach_driven(obj)
    ad = ng.animation_data
    if ad is not None and not len(ad.drivers) and ad.action is None and not len(ad.nla_tracks):
        ng.animation_data_clear()   # (its driver taken off as it's built again: nothing left on it)
    ng['mw_nt_version'] = _GROUP_VERSION
    ng['mw_nt_twin'] = tw.name


def _group_twin(g):
    '''The twin group g reads (its Object Info — v21's two: the twin's, never the base twin's), or None.'''
    n = g.nodes.get(_TWIN_NODE)
    if n is None or n.bl_idname != 'GeometryNodeObjectInfo':
        n = next((x for x in g.nodes if x.bl_idname == 'GeometryNodeObjectInfo' and x.name != _BASE_NODE), None)
    if n is None:
        return None
    try:
        return n.inputs['Object'].default_value
    except (KeyError, AttributeError):
        return None


def _group_state(obj, tw, g):
    '''obj's Apply group g for its twin tw: 'ok'; 'marker' (only its note of the twin's name behind: a value); 'loose'
       (its rim reach driver live while MW Bevel's width is in percent, or muted with it a length, or its rim reach a
       value MW Bevel's width has moved from: _drop_reach, in place); 'old' (from an older MeshWorks: it still reads tw
       — or its rim reach not the kind MW Bevel's width wants now, a driver or none, _reach_other: built again by the
       next tool, nothing muted); 'wrong' (none, another twin's, its rim reach's driver one Blender gave up on).'''
    if g is None or _group_twin(g) != tw or _reach_behind(obj, g):
        return 'wrong'
    if g.get('mw_nt_version') != _GROUP_VERSION or _reach_other(obj, g):
        return 'old'
    if _reach_loose(obj, g):
        return 'loose'
    return 'ok' if g.get('mw_nt_twin') == tw.name else 'marker'


def _reach_loose(obj, g):
    '''g's rim reach driven by MW Bevel's width while that's in percent (a fixed 5 cm then, as _build_apply makes it:
       2026-11-21, its group built by Q > Bevel in its own step, before a switch to percent the timer's later build
       caught), or its driver muted while the width is a length again; with no driver, a value not the one MW Bevel
       wants now (_reach_stale).'''
    bev = obj.modifiers.get('MW Bevel')
    ad = g.animation_data
    fc = ad.drivers.find(_REACH) if ad is not None else None
    if fc is None:
        return _reach_stale(obj, g)
    return (bev is not None and bev.type == 'BEVEL' and fc is not None
            and (bev.offset_type == 'PERCENT') != fc.mute)


def _drop_reach(obj, g):
    '''g's rim reach driver muted while obj's MW Bevel width is in percent (the reach a fixed 5 cm), live again once
       it's a length — values: the timer may (2026-11-21: removed, a switch back to a length muted the part till the
       next tool); with no driver, its value written (_reach_want).'''
    ad = g.animation_data
    fc = ad.drivers.find(_REACH) if ad is not None else None
    if fc is None:
        r = _reach_want(obj)
        n = g.nodes.get('MW rim reach')
        if r is not None and n is not None and n.outputs[0].default_value != r:
            n.outputs[0].default_value = r
        return
    bev = obj.modifiers.get('MW Bevel')
    pct = bev is not None and bev.type == 'BEVEL' and bev.offset_type == 'PERCENT'
    if fc.mute != pct:
        fc.mute = pct
    n = g.nodes.get('MW rim reach')
    if pct and n is not None:
        n.outputs[0].default_value = 0.05


def _reach_now(o, g):
    '''From MeshWorks' depsgraph handler (note_updates): o's rim reach, a value no driver sets, written in place as MW
       Bevel's width moves — before the frame is drawn (Blender evaluates again what a depsgraph handler changed), as
       the driver had it: the timer's look comes a frame later (2026-11-25: the first frame after a hand edit of the
       width or a drag's first move showed the old reach). Only o's own group: a copy's reads its original's still.'''
    try:
        if o.library is not None or not _reach_stale(o, g):
            return
        tw = _pointed(o)
        if tw is not None and _owner_name(tw) == o.name and _group_twin(g) == tw:
            _drop_reach(o, g)
    except Exception as e:   # (the rest of the update still noted)
        print(F'MeshWorks: Bool AutoShade rim reach on {getattr(o, "name", "?")} skipped: {e}')


def _set_group(obj, tw, force=False):
    '''obj's step given its group for tw when it has none or it's behind (_group_state; force: all the same) — built
       again into the same one when it's this part's own, else a new one, the old removed once nothing uses it. A
       MeshWorks tool's (_structure).'''
    am = obj.modifiers[APPLY]
    old = am.node_group
    st = _group_state(obj, tw, old)
    if not force and st in ('ok', 'marker', 'loose'):
        if st == 'marker':
            old['mw_nt_twin'] = tw.name
        elif st == 'loose':
            _drop_reach(obj, old)
        if not _base_off(obj, old):
            return
        if old.users == 1:
            _structure(obj)
            _set_base(old, obj)   # (v21: its base twin, made or gone since: _keep_base)
            return
        # (a group another part reads too: one of its own, below)
    _structure(obj)
    if (old is not None and old.users == 1 and old.library is None and old.bl_idname == 'GeometryNodeTree'
            and old.name.startswith(APPLY + ' (')):
        _build_apply(obj, tw, old)
        return
    am.node_group = _build_apply(obj, tw)
    if old is not None and old.users == 0:
        bpy.data.node_groups.remove(old)


# ─── on / off / kept up ───────────────────────────────────────────────────────

def enable(obj, force=False):
    '''Normal Transfer on obj, from a MeshWorks tool (settle, Shift+Q, Q > AutoShade, Q > Bevel, a file opened): what's
       missing made — its twin, the twin's stack, the step, the group — what's behind brought up to date (the group built
       again into the same one), the step shown; a kept surface stays as it is. Under a Subdivision Surface all of it set
       up, the step muted for the Subdivision Surface to go (_step_aside). force: the stack copied and the group built
       again all the same (Ctrl + Q > AutoShade). False when obj can't take it, or its step waits for the Subdivision
       Surface to go.'''
    if obj is None or obj.type != 'MESH' or is_twin(obj) or obj.library is not None:
        return False
    _structure(obj)
    # (a twin the timer named for it: pointed at now — 2026-11-21: Q > AutoShade's enable built the group for it but
    # left the pointer on the original's twin and the named one with its fake user)
    _adopt(obj)
    if obj.get(_STATE_KEY) != 1:
        obj[_STATE_KEY] = 1   # (its own from now on: Q > AutoShade, Shift+Q's toggle, its first cut)
    had_step = _has_step(obj)
    hushed = _hushed(obj)
    if hushed:
        _note_applied(obj)   # (a cut applied since its last look, unseen: the twin still has the surface before it)
        _copy_of(obj)   # (a linked copy whose part was renamed: that part found by its baseline, not taken over here)
    tw = twin_of(obj)
    made = tw is None
    if made:
        kept = _kept_from(obj)
        tw = _new_twin(obj, kept)
        if kept is not None:
            _take_baseline(obj, kept)   # (a linked copy's: the baseline of the part it took the surface from)
    else:
        _fit_twin(obj, tw)
        me = obj.data
        if (not is_stashed(obj) and obj.mode != 'EDIT' and me is not None and not me.is_editmode
                and tw.data is not None and tw.data != me
                and (me.shape_keys is not None or tw.data.shape_keys is not None or tw.data.users > 1)
                and (len(obj.vertex_groups) or not _alike(me, tw.data))):
            # (shape keys, a shared mesh: the copy the timer leaves to a tool — 2026-11-21: never made, the part stayed
            # muted after every edit)
            _own_mesh(obj, tw)
        if hushed:
            # (its linked copies kept none of their own while it was off: each its own now, as on from the start —
            # 2026-11-21: one left off (a Subdivision Surface) took the part's later, after the part's Origin to Cursor
            # had moved it into a new frame: its next edit grafted its whole surface on, 0.7 deg off round the cut)
            for o in list(bpy.data.objects):
                if o != obj and _ptr(o) == tw and o.data == obj.data and _hushed(o):
                    _own_kept(o, tw)
    if made or force or tw.data == obj.data or _stack_behind(obj, tw):
        _sync_twin(obj, tw)
    _drop_store(obj)
    _bevels_all(obj)
    am = obj.modifiers.get(APPLY)
    if am is None:
        am = obj.modifiers.new(APPLY, 'NODES')
        am.show_expanded = False
    _keep_base(obj, force)   # (v21: its surface kept, the part as it is minus its live cuts — read where the twin isn't)
    _set_group(obj, tw, force)
    _place(obj)
    if is_stashed(obj) and obj.get(_REBASE_KEY) is None:
        # (its faces shaded flat / smooth taken into its kept surface in the tool's step too — 2026-11-25: one shaded
        # with a MeshWorks from before, or while its look waited for a tool, stayed so till its mesh changed, and Q >
        # AutoShade said up to date)
        _take_shading(obj, tw, search=False)
    _drive_twin(obj, tw)   # (its animated settings: the twin follows them at every frame, a render's too)
    _note_follow(obj, tw)
    if not had_step:
        # (its first look's notes; one on already keeps those of its last look — 2026-11-21: written at every tool's
        # settle, a cut Blender's own Apply baked since went unseen, its walls grafted into the kept surface)
        obj[_CUTS_KEY] = json.dumps(_cut_names(obj))
        _note_cutters(obj, _cutter_ids(obj))
        _note_counts(obj)
    _unpend(obj)
    if _subd(obj)[0]:
        _step_aside(obj)
        return False
    if _SUBD_KEY in obj:
        del obj[_SUBD_KEY]
    _unmute(obj)
    return True


def _enable_live(obj):
    '''enable inside a cut still running (a draw, Q > Bool's modal; note_cut's added) on a part with none of it yet —
       its twin, the twin's stack, the step, its group made, all new (a cancel removes them: retire_added); a muted step
       shown again once nothing's missing. Anything else the part has is left for the cut's settle as it finishes: a
       cancel then finds it as it was.'''
    if obj.get(_STATE_KEY) != 1:
        obj[_STATE_KEY] = 1
    if _has_step(obj):
        if obj.get(_MUTE_KEY) and not obj.get(_SUBD_KEY) and _ready(obj):
            _unmute(obj)   # (its last cut was gone: shown again with this one)
        return
    if _pointed(obj) is not None:
        return   # (a twin there already, its own or a duplicate's original's)
    tw = _new_twin(obj)
    _sync_twin(obj, tw)
    _bevels_all(obj)
    am = obj.modifiers.new(APPLY, 'NODES')
    am.show_expanded = False
    am.node_group = _build_apply(obj, tw)
    _place(obj)
    obj[_CUTS_KEY] = json.dumps(_cut_names(obj))
    _note_cutters(obj, _cutter_ids(obj))
    _note_counts(obj)
    if _subd(obj)[0]:
        _step_aside(obj)


_LIVE_SKIP = (_BASE_KEY, _SNAP_KEY, _TOPO_KEY, _EDIT_SNAP, _EDIT_TOPO, _EDIT_NOTE, _BT_KEY)
# (v21: nor the base twin's pointer — a running cut never makes one, _keep_base being enable's; deleted by the cancel as
# a key the snapshot didn't hold, the base twin went with the next sweep)
# (the baseline: _enable_live never writes it — not copied for a cancel; nor Edit Mode's notes: they tell the
# twin's mesh, which a cancel doesn't put back — 2026-11-24: a look during a draw cut in Edit Mode took them, the
# cancel stripped them off the part, the next look cut the bevel's graft off the twin for good)


def _snapshot(obj):
    '''What a cut still running may change of obj's AutoShade (_enable_live), for retire_added to put back: its step,
       the step's group and flags, its twin pointer, each Bevel's face strength, its notes (values).'''
    m = obj.modifiers.get(APPLY)
    keys = {}
    for k in obj.keys():
        if (k.startswith('mw_nt_') or k.startswith('mw_autoshade')) and k not in _LIVE_SKIP:
            v = obj[k]
            if isinstance(v, bpy.types.ID):
                continue
            keys[k] = v.to_list() if hasattr(v, 'to_list') else v.to_dict() if hasattr(v, 'to_dict') else v
    return {'step': m is not None, 'group': m.node_group if m is not None else None,
            'flags': (m.show_viewport, m.show_render) if m is not None else None,
            'twin': obj.get(_TWIN_KEY), 'keys': keys,
            'fsm': {b.name: b.face_strength_mode for b in obj.modifiers if b.type == 'BEVEL'}}


def _restore(obj, snap):
    '''obj's AutoShade back as _snapshot found it, what the cut made removed (none of it in an undo step).'''
    m = obj.modifiers.get(APPLY)
    made = []
    if m is not None and not snap['step']:
        made.append(m.node_group)
        obj.modifiers.remove(m)
    elif m is not None:
        if m.node_group != snap['group']:
            made.append(m.node_group)
            m.node_group = snap['group']   # (the one it had)
        if snap['flags'] is not None:
            m.show_viewport, m.show_render = snap['flags']
    for b in obj.modifiers:
        mode = snap['fsm'].get(b.name)
        if b.type == 'BEVEL' and mode is not None and b.face_strength_mode != mode:
            b.face_strength_mode = mode
    tw = obj.get(_TWIN_KEY)
    if tw != snap['twin']:
        if snap['twin'] is None:
            del obj[_TWIN_KEY]
        else:
            obj[_TWIN_KEY] = snap['twin']   # (the one it had)
    for k in [k for k in obj.keys() if (k.startswith('mw_nt_') or k.startswith('mw_autoshade'))
              and k != _TWIN_KEY and k not in _LIVE_SKIP and k not in snap['keys']]:
        del obj[k]
    for k, v in snap['keys'].items():
        if obj.get(k) != v:
            obj[k] = v
    for g in made:
        if g is not None and g.users == 0:
            bpy.data.node_groups.remove(g)
    if isinstance(tw, bpy.types.Object) and tw != snap['twin'] and is_twin(tw):
        try:
            _remove_twin(tw)
        except ReferenceError:
            pass


def disable(obj):
    '''Normal Transfer off obj: its step and its group gone, each Bevel's face strength as it was; its twin too — but
       a kept surface (cuts applied) stays, kept up unseen with its baseline and notes (_hushed_look), for the transfer
       to read again when it's on again. A MeshWorks tool's; from the timer only once its step is gone already (Object
       > Convert, the X on it), in place: the pointer cleared, what nothing uses then removed.'''
    m = obj.modifiers.get(APPLY)
    if m is not None:
        _structure(obj)
        g = m.node_group
        obj.modifiers.remove(m)
        if g is not None and g.users == 0:
            bpy.data.node_groups.remove(g)
    _drop_store(obj)
    stashed = is_stashed(obj)
    tw = twin_of(obj)
    bt = base_of(obj)   # (v21: gone with the step — read by nothing; on again, enable makes it afresh)
    try:
        kept = json.loads(obj.get(_FSM_KEY, '{}'))
    except (TypeError, ValueError):
        kept = {}
    for name, mode in kept.items():
        b = obj.modifiers.get(name)
        if b is not None and b.type == 'BEVEL':
            try:
                b.face_strength_mode = mode
            except Exception:
                pass
    # (a kept surface keeps the graft's baseline and the notes too — 2026-11-21: dropped here, what was done while off
    # was taken as the baseline once it was on again, never grafted)
    kept = ((_TWIN_KEY, _ADOPT_KEY, _CUTS_KEY, _CUTTERS_KEY, _COUNT_KEY, _SNAP_KEY, _BASE_KEY, _TOPO_KEY, _REBASE_KEY,
             _FRAME_KEY, _EDIT_BASE, _EDIT_SNAP, _EDIT_TOPO, _EDIT_NOTE) if stashed else ())
    for k in (_STACK_KEY, _FSM_KEY, _CUTS_KEY, _CUTTERS_KEY, _COUNT_KEY, _SUBD_KEY, _RENDER_KEY, _SNAP_KEY, _BASE_KEY,
              _TOPO_KEY, _REBASE_KEY, _FRAME_KEY, _TWIN_KEY, _ADOPT_KEY, _MUTE_KEY, _PEND_KEY, _EDIT_BASE, _EDIT_SNAP,
              _EDIT_TOPO, _EDIT_NOTE, _BT_KEY):
        if k in obj and k not in kept:
            del obj[k]
    _PENDING.discard(obj.name)
    _ANIM_PARTS.discard(obj.name)
    if bt is not None:
        try:
            _remove_twin(bt)   # (from the timer only once nothing uses it: the step's group and the pointer gone above)
        except ReferenceError:
            pass
    if tw is not None and not stashed:
        if _UPKEEP[0]:
            for g in [g for g in bpy.data.node_groups if g.users == 0 and g.name.startswith(APPLY + ' (')]:
                bpy.data.node_groups.remove(g)   # (one reading tw: tw then used by nothing)
        _remove_twin(tw)
    elif tw is not None:
        _drive_twin(obj, tw)   # (a kept surface read by nothing: its drivers off — a tool's)


def refresh(obj, mesh_changed=False):
    '''After an update: obj's twin made again if it's gone (or a duplicate's points at the original's), its stack
       copied again when obj's changed, its mesh when obj's mesh did (mesh_changed — not a kept one; in Edit Mode the
       one Edit Mode holds: _edit_follow), a new bevel set to face strength All, the group
       built again when it's older, the step in its place. A cut gone with the mesh's vertex or face count changed
       was applied (Blender's own Apply of the boolean — a cancelled cut can touch the mesh too, its counts it
       doesn't): the twin's mesh, from before it, is kept from then on. The group's rim reach kept up with MW Bevel's
       width (a value: _drop_reach), the group built again when its reach driver is one Blender gave up on
       (_reach_behind). All in place, from the timer (what the timer may do): its last
       cut gone (Ryuu, 2026-11-05: "draw and cancel pops those edges"), the step muted, the twin and the group kept for
       a cut put back, taken off by the next MeshWorks tool; a twin to make (gone, a Shift+D copy's still its
       original's), its stack wanting a new pointer, a group to build — the next MeshWorks tool's too, the step muted
       where its shading could be wrong meanwhile (a copy reads its original's twin, the same shape, till its mesh or
       its stack moves on).'''
    if not is_on(obj):
        return
    stashed = _note_applied(obj)
    cuts = _cut_names(obj)
    sub_v, sub_r = _subd(obj)
    if sub_v:
        _step_aside(obj)   # (a Subdivision Surface: it shades itself)
        _aside_look(obj, mesh_changed)
        return
    am = obj.modifiers[APPLY]
    # (one shown in renders only: the step out of them, in the viewport still — and back only if this took it out:
    # set by hand, its render toggle stays as it was)
    if sub_r and am.show_render:
        am.show_render = False
        obj[_RENDER_KEY] = True
    elif not sub_r and obj.get(_RENDER_KEY):
        am.show_render = True
        del obj[_RENDER_KEY]
    if not cuts and not stashed:
        # its last cut gone — a cutter deleted, its boolean taken off: muted (its look off at once), off for good at the
        # next MeshWorks tool (no part any more: _state_noted)
        _pend(obj, mute=True)
        return
    _drop_store(obj)
    tw = twin_of(obj)
    g = am.node_group
    if tw is None:
        # (gone, or a Shift+D copy's still its original's: its own made now, a new block only named — its memory as the
        # original's is now — its step pointed at it by the next MeshWorks tool)
        kept = _kept_from(obj)
        tw = _new_twin(obj, kept)
        if kept is not None:
            _take_baseline(obj, kept)
        _sync_twin(obj, tw)
    if tw.data is None or tw.data == obj.data or not _fitted(obj, tw):
        _pend(obj, mute=tw.data is None or tw.data == obj.data)   # (c6fea92's twin, or one taken over: a tool's)
        return
    _fit_twin(obj, tw)   # (in no scene, on no parent: clears)
    if mesh_changed and not stashed and obj.mode != 'EDIT' and not _follow_mesh(obj, tw):
        return   # (its mesh copied by the next MeshWorks tool: shape keys)
    if mesh_changed and not stashed and obj.mode == 'EDIT':
        _edit_follow(obj, tw)   # (an edit there: shown taken in now, not at Tab out)
    if _stack_behind(obj, tw, look=True) and not _sync_twin(obj, tw) and obj.get(_MUTE_KEY):
        return   # (a new pointer for the twin's stack, the object's moved on: muted, the next MeshWorks tool's)
    _note_follow(obj, tw)   # (keys added since the last tool: values in, drivers by the next tool)
    st = _group_state(obj, tw, g)
    if st == 'marker':
        g['mw_nt_twin'] = tw.name
    elif st == 'loose':
        _drop_reach(obj, g)
    elif st == 'old':
        _pend(obj)   # (an older group still reads its twin: built again as the next tool runs)
    elif st != 'ok':
        # (none, its rim reach not following MW Bevel, or another twin read — a duplicate's original's: muted once that
        # one shades otherwise than its own twin would)
        _pend(obj, mute=g is None or _reach_behind(obj, g) or not _reads_alike(_group_twin(g), tw))
    # Hybrid twin: once stashed, graft any Edit Mode geometry the user added onto the twin as a new island
    # (see _graft_delta_to_twin). Keeps the pre-cut surface memory on the twin's base for smooth-carve on cut
    # rims; new Ctrl+B bevels get an identity-matching reference island so SNA no longer transfers the wrong
    # shape onto them.
    if stashed:
        _keep_up(obj, tw, mesh_changed)
    if _wants_base(obj):
        _base_look(obj, g, mesh_changed)   # (v21: its base twin kept up in place, else made by the next tool)
    elif obj.get(_BT_KEY) is not None or _base_off(obj, g):
        _base_drop(g)   # (none wanted now — its last live cut gone: read no more, taken off by the next tool)
        _pend(obj)
    if any(m.type == 'BEVEL' and m.face_strength_mode != 'FSTR_ALL' for m in obj.modifiers):
        _bevels_all(obj)
    if obj.modifiers.find(APPLY) != len(obj.modifiers) - 1:
        _place(obj)


def _same_shape(a, b):
    '''Meshes a and b alike: the same faces, every vert where the other's is (never one in Edit Mode).'''
    if a == b:
        return True
    if a.is_editmode or b.is_editmode or (len(a.vertices), len(a.loops), len(a.polygons)) != (
            len(b.vertices), len(b.loops), len(b.polygons)):
        return False
    if not np.array_equal(_coords(a), _coords(b)):
        return False
    x, y = a.attributes.get('.corner_vert'), b.attributes.get('.corner_vert')
    return x is not None and y is not None and np.array_equal(_attr_rows(a, x), _attr_rows(b, y))


def _reads_alike(x, tw):
    '''Twin x, read by a group, shades as tw would: the same shape and stack, none of it hanging on an object (each
       twin sits where its own part is).'''
    if x is None or x == tw:
        return x == tw
    try:
        anim = _anim_mask(x, tw)   # (what either twin's drivers set: the same on both once both are driven)
        if x.data is None or tw.data is None or _stack_sig(x, anim) != _stack_sig(tw, anim):
            return False
        if any(isinstance(v, bpy.types.Object) for m in tw.modifiers for v in _id_ptrs(m).values()):
            return False
        return _same_shape(x.data, tw.data)
    except ReferenceError:
        return False


def _ready(obj):
    '''obj's muted step may show again from the timer, nothing to make: on by its own, with cuts or a kept surface and no
       Subdivision Surface, its own twin set up (its mesh its own, no shape keys to copy), its stack the twin's or one
       the timer may copy (no new pointer), its group built for that twin — as refresh then keeps it (else the two
       muted and showed it in turn, each an update setting off the next look).'''
    if own_on(obj) is False or not _wants(obj):
        return False
    tw = twin_of(obj)
    if (tw is None or tw.data is None or tw.data == obj.data or not _fitted(obj, tw) or tw.data.users > 1
            or tw.data.shape_keys is not None or obj.data.shape_keys is not None):
        return False
    am = obj.modifiers.get(APPLY)
    if am is None or _group_state(obj, tw, am.node_group) == 'wrong':
        return False
    if obj.get(_STACK_KEY) != _stack_sig(obj):
        held = _ids_of(tw)
        if any(v.as_pointer() not in held for m in obj.modifiers if not _twin_skips(m)
               for v in _id_ptrs(m).values()):
            return False
    return True


# ─── Edit Mode's look: the graft shown before Tab out ──────────────────────────────────────────────────────────────
# (Ryuu, 2026-11-23: "someone who runs a Bevel shouldn't be running into these issues that they're gonna have this kind
# of like a nasty, weird shading going on here, and they're gonna have to go back to object mode and back to edit mode
# to reset that" — his Cube after Q > Apply and a Ctrl+B of its bottom edge: the bevel's new faces read the kept
# surface's sharp corner till Tab out, 20 creases up to 90 deg where it meets the sides, none once grafted)

_EDIT_LOOK = [False]   # inside _edit_look: its baseline writes are the look's own (_put_snap keeps the visit's)
_EDIT_RETRY = set()    # names waiting for a tool's modal to end before their Edit Mode look (_edit_retry)
_EDIT_LAST = {}        # name -> when its last edit came while a modal ran (_edit_retry)
_EDIT_FORCE = set()    # names whose next Edit Mode look runs though a modal still runs (one still half a second)
_EDIT_STILL = 0.5      # seconds a mesh stays as it is, a modal running, before its look runs all the same
_EDIT_KEPT = {}        # session_uid -> the twin's mesh as Edit Mode found it, in memory (a BMesh: no block, no pointer)


class _EditView:
    '''obj as Edit Mode holds it, for the graft's functions: data is a mesh of its own made from the edit BMesh (an edit
       mesh's own arrays are the ones from before it, its attributes not readable), everything else obj's.'''
    __slots__ = ('_obj', 'data')

    def __init__(self, obj, me):
        object.__setattr__(self, '_obj', obj)
        object.__setattr__(self, 'data', me)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, '_obj'), k)

    def __getitem__(self, k):
        return self._obj[k]

    def __setitem__(self, k, v):
        self._obj[k] = v

    def __delitem__(self, k):
        del self._obj[k]

    def __contains__(self, k):
        return k in self._obj

    def get(self, k, default=None):
        return self._obj.get(k, default)


def _modal_running():
    '''A tool's modal running in any window (a Ctrl+B or a G being dragged): MeshWorks' own snap overlay aside.'''
    try:
        for win in bpy.context.window_manager.windows:
            for op in getattr(win, 'modal_operators', ()):
                if (getattr(op, 'bl_idname', '') or '') != 'MESHWORKS_OT_boolsnap_overlay':
                    return True
    except Exception:
        pass
    return False


def _edit_retry(name):
    '''name's Edit Mode look once no modal runs (its last stroke came while one did: no update may follow it) — or
       once its mesh has been as it is for _EDIT_STILL with one still running (a modal that never ends, as a key
       display's, would hold it off for good; a drag held still gets it too).'''
    _EDIT_LAST[name] = time.monotonic()
    if name in _EDIT_RETRY:
        return
    _EDIT_RETRY.add(name)

    def again():
        o = bpy.data.objects.get(name)
        if o is None or o.mode != 'EDIT':
            _EDIT_RETRY.discard(name)
            _EDIT_LAST.pop(name, None)
            return None
        if _modal_running():
            if time.monotonic() - _EDIT_LAST.get(name, 0.0) < _EDIT_STILL:
                return 0.25
            _EDIT_FORCE.add(name)
        _EDIT_RETRY.discard(name)
        _EDIT_LAST.pop(name, None)
        if o.data is not None:
            _MESHES.add(o.data.name)
        _QUEUE.add(name)
        if not bpy.app.timers.is_registered(_tick):
            bpy.app.timers.register(_tick, first_interval=0.0)
        return None
    bpy.app.timers.register(again, first_interval=0.25)


def _twin_note(me, mark):
    '''Twin mesh me noted as it is (_EDIT_NOTE): mark, its counts, a digest of its verts.'''
    h = hashlib.blake2b(_coords(me).tobytes(), digest_size=12).hexdigest()
    return F'{mark} {len(me.vertices)} {len(me.edges)} {len(me.polygons)} {len(me.loops)} {h}'


def _cut_twin(me, note):
    '''Twin mesh me cut back to what note found — a look's graft only adds verts and faces after its own (whatever undo
       left in it). Whether it's that mesh now; False, me untouched, where its first verts are other ones (a Symmetrize's
       look rewrote it) or fewer.'''
    try:
        _mark, nv, ne, nf, nl, h = note.split()
        nv, ne, nf, nl = int(nv), int(ne), int(nf), int(nl)
    except (AttributeError, ValueError):
        return False
    if len(me.vertices) < nv or hashlib.blake2b(_coords(me)[:nv].tobytes(), digest_size=12).hexdigest() != h:
        return False
    if (len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)) == (nv, ne, nf, nl):
        return True
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=bm.verts[nv:], context='VERTS')
        if (len(bm.verts), len(bm.edges), len(bm.faces)) != (nv, ne, nf):
            return False
        bm.to_mesh(me)
    finally:
        bm.free()
    me.update()
    return True


def _edit_keep(obj, me, note):
    '''Twin mesh me as Edit Mode found it kept in memory for obj's next looks (_EDIT_KEPT, under note's mark).'''
    bm = bmesh.new()
    bm.from_mesh(me)
    _edit_free(obj.session_uid)
    _EDIT_KEPT[obj.session_uid] = {'mark': note.split(' ', 1)[0], 'bm': bm, 'mesh': me.session_uid, 'name': obj.name}
    return bm


def _edit_take(obj, tw):
    '''What Edit Mode found noted for obj's visit (2026-11-24: a copy of the twin's mesh made from the timer and pointed
       at from the part — an undo kept the part as it was, freed the copy and read it: Blender crashed on the first
       Ctrl+Z after one edit): plain values on the part and on the twin's mesh, which an undo brings back with the step
       it goes to — the baseline's numbers, its faces, the twin's mesh by count and digest (_EDIT_NOTE) — and that
       mesh in memory (_edit_keep).'''
    me = tw.data
    note = _twin_note(me, F'{os.urandom(6).hex()}:{obj.session_uid}')
    snap = np.array(obj.get(_BASE_KEY, ()), np.int32)
    topo = obj.get(_TOPO_KEY) or ''
    obj[_EDIT_SNAP] = snap.tolist()
    obj[_EDIT_TOPO] = topo
    obj[_EDIT_NOTE] = note
    me[_EDIT_NOTE] = note
    return {'snap': snap, 'topo': topo, 'bm': _edit_keep(obj, me, note)}


def _edit_found(obj, tw):
    '''What Edit Mode found for obj's visit (_edit_take), read back from the part's notes — an undo, a redo or an Undo
       History jump leave the step's own, the part kept as it is in memory where its chunks are the same in the two
       steps —: the twin's mesh then from memory while it's that mark's, else the twin cut back to it now (_cut_twin).
       None with none noted, or none that holds (a Symmetrize's look rewrote the twin, or another mesh is the twin's:
       noted again from here, its graft added on, as before 2026-11-23's look). A twin's mesh with a visit's note the
       part has no longer (that undo kept the twin, with what the visit's looks wrote in it, and not the part): cut
       back first — else the graft of an edit undone would stay in it for good.'''
    me = tw.data if tw is not None else None
    note, snap = obj.get(_EDIT_NOTE), obj.get(_EDIT_SNAP)
    if me is not None and isinstance(note, str) and snap is not None:
        found = {'snap': np.array(snap, np.int32), 'topo': obj.get(_EDIT_TOPO) or '', 'bm': None}
        kept = _EDIT_KEPT.get(obj.session_uid)
        if kept is not None and kept['mark'] == note.split(' ', 1)[0] and kept['mesh'] == me.session_uid:
            kept['name'] = obj.name
            found['bm'] = kept['bm']
            return found
        _edit_free(obj.session_uid)
        if _cut_twin(me, note):
            if me.get(_EDIT_NOTE) != note:
                me[_EDIT_NOTE] = note
            if obj.mode == 'EDIT':
                _edit_keep(obj, me, note)
            return found   # (the twin cut back already: only the baseline to put back)
    elif (me is not None and isinstance(me.get(_EDIT_NOTE), str)
          and me[_EDIT_NOTE].split(' ', 1)[0].endswith(F':{obj.session_uid}')):
        _cut_twin(me, me[_EDIT_NOTE])   # (obj's own visit's: not a note a copy of another part's twin came with)
    _edit_drop(obj, me)
    return None


def _found_first(me, note):
    '''Twin mesh me still the one note found (_twin_note) with only a look's graft added after it — its first verts
       those (_cut_twin's test): its first faces are the found mesh's. Not once a Symmetrize's look rewrote it.'''
    try:
        _mark, nv, _ne, nf, _nl, h = note.split()
        nv, nf = int(nv), int(nf)
    except (AttributeError, ValueError):
        return False
    return (len(me.vertices) >= nv and len(me.polygons) >= nf
            and hashlib.blake2b(_coords(me)[:nv].tobytes(), digest_size=12).hexdigest() == h)


def _edit_restore(obj, tw, kept):
    '''The kept surface (the twin's mesh) and the graft's baseline put back as Edit Mode found them (kept: _edit_found,
       _edit_take) — into the twin's own mesh (no block swapped in), each face flat / smooth as the twin has it now (a
       Shade Flat / Smooth in the visit, an undo or redo of one: 2026-11-24, the copy's put them back as found): face
       for face while the twin is still the found mesh (_found_first), all alike when they are; else the copy's own
       (2026-11-25: read by index from a twin a Symmetrize's look rewrote, a rounded edge's faces took other faces'
       flags, 11.3 deg off the same Symmetrize with Bool AutoShade off).'''
    if kept['bm'] is not None:
        me = tw.data
        flat = _flat_faces(me)
        first = _found_first(me, obj.get(_EDIT_NOTE))
        kept['bm'].to_mesh(me)
        n = len(me.polygons)
        if first and len(flat) >= n:
            _write_flat(me, flat[:n])
        elif len(flat) and (flat.all() or not flat.any()):
            _write_flat(me, np.full(n, bool(flat[0])))
        me.update()
    obj[_BASE_KEY] = kept['snap'].tolist()
    if _SNAP_KEY in obj:
        del obj[_SNAP_KEY]
    if kept['topo']:
        obj[_TOPO_KEY] = kept['topo']
    elif _TOPO_KEY in obj:
        del obj[_TOPO_KEY]


def _edit_free(uid):
    kept = _EDIT_KEPT.pop(uid, None)
    if kept is not None:
        kept['bm'].free()


def _edit_free_all():
    for uid in list(_EDIT_KEPT):
        _edit_free(uid)


def _edit_drop(obj, me=None):
    '''Edit Mode's look's notes and copy dropped (the part's, its twin's mesh's): the kept surface and the baseline as
       they are now kept. A copy MeshWorks 0.4.5 / 0.4.6 noted on the part goes too (_EDIT_BASE: the pointer cleared,
       its mesh left to nothing — no block removed here: a file drops it as it opens, _old_edit_copies).'''
    _edit_free(obj.session_uid)
    for k in (_EDIT_NOTE, _EDIT_SNAP, _EDIT_TOPO, _EDIT_BASE):
        if k in obj:
            del obj[k]
    if me is None:
        t = _pointed(obj)
        me = t.data if t is not None else None
    if me is not None and _EDIT_NOTE in me:
        del me[_EDIT_NOTE]


def _edit_sweep():
    '''A twin's mesh as Edit Mode found it kept in memory only for a part still there and in Edit Mode (_EDIT_KEPT): its
       part gone or out of Edit Mode, freed (what's left to do, the part's notes say: _edit_found).'''
    every = None
    for uid, kept in list(_EDIT_KEPT.items()):
        o = bpy.data.objects.get(kept['name'])
        if o is None or o.session_uid != uid:
            if every is None:
                every = {x.session_uid: x for x in bpy.data.objects}
            o = every.get(uid)
        if o is None or o.mode != 'EDIT':
            _edit_free(uid)
        else:
            kept['name'] = o.name


def _old_edit_copies(remove=True):
    '''A file saved in Edit Mode by MeshWorks 0.4.5 / 0.4.6 (as it opens, before its first undo step: the one place a
       block may go): each part's copy of its twin's mesh (_EDIT_BASE) put back into the twin with the baseline it
       noted, then removed with the pointer and the notes — 2026-11-24: the copy made from the timer, an undo kept a
       part pointing at it freed and Ctrl+Z crashed. remove False (MeshWorks turned on in a session, from its timer):
       the copy left to nothing, no block removed; a part in Edit Mode looked at again.'''
    for o in bpy.data.objects:
        if o.library is not None or not (_EDIT_BASE in o or _EDIT_SNAP in o or _EDIT_TOPO in o):
            continue
        base = o.get(_EDIT_BASE)
        tw = _pointed(o)
        if (_EDIT_NOTE not in o and isinstance(base, bpy.types.Mesh) and o.get(_EDIT_SNAP) is not None
                and tw is not None and tw.data is not None and tw.data != base):
            # (the twin and the baseline put back as that visit found them: its edits grafted at the next look, as
            # Tab out would have — else added onto that look's graft, a face both edits changed in it twice)
            bm = bmesh.new()
            try:
                bm.from_mesh(base)
                bm.to_mesh(tw.data)
            finally:
                bm.free()
            tw.data.update()
            _edit_restore(o, tw, {'snap': np.array(o[_EDIT_SNAP], np.int32), 'topo': o.get(_EDIT_TOPO) or '',
                                  'bm': None})
            if o.mode == 'EDIT' and o.data is not None:
                _QUEUE.add(o.name)
                _MESHES.add(o.data.name)
                if not bpy.app.timers.is_registered(_tick):
                    bpy.app.timers.register(_tick, first_interval=0.0)
        for k in ((_EDIT_BASE,) if _EDIT_NOTE in o else (_EDIT_BASE, _EDIT_SNAP, _EDIT_TOPO)):
            if k in o:
                del o[k]   # (one saved in Edit Mode since: its notes kept, its next look puts the twin back by them)
        if remove and isinstance(base, bpy.types.Mesh) and base.users == 0 and base.library is None:
            bpy.data.meshes.remove(base)


def _edit_look(obj, tw):
    '''Edit Mode's change since it began shown taken into the kept surface now, as Tab out takes it (_take_edits on what
       Edit Mode holds) — each time from the kept surface and the baseline as Edit Mode found them (noted: _edit_take,
       _edit_found), so a Ctrl+Z, a second edit, a redo-panel change each look as a Tab out then would; at Tab out both
       are put back and the graft done as it always was (_keep_up). What Edit Mode holds read from a copy of its BMesh
       written into a mesh of the twin's own outside bpy.data (to_mesh) — 2026-11-24, 5.3: a mesh block made and
       removed from the timer made the edit's undo push write a memfile step first, and to_mesh from the edit BMesh
       itself renumbered it, so Tab out lost the mesh's vertex parents and hooks. Not while a tool's modal runs (once
       it's done, or still: _edit_retry), not with the step hidden, not on a mesh with shape keys or shared by another
       object (as before: at Tab out).'''
    me = obj.data
    am = obj.modifiers.get(APPLY)
    if (me is None or not me.is_editmode or me.users > 1 or me.shape_keys is not None or am is None
            or not am.show_viewport or obj.get(_MUTE_KEY) or tw.data is None or tw.data.users > 1
            or tw.data.shape_keys is not None):
        return
    if obj.name in _EDIT_FORCE:
        _EDIT_FORCE.discard(obj.name)
    elif _modal_running():
        _edit_retry(obj.name)
        return
    kept = _edit_found(obj, tw)   # (0.4.5 / 0.4.6's copy dropped too: the twin and the baseline as its look left them)
    if kept is None and _SNAP_KEY in obj:
        _put_snap(obj, _get_snap(obj))   # (a baseline in its first form: taken over first)
    snap = kept['snap'].view(np.float32).reshape(-1, 3) if kept is not None else _get_snap(obj)
    if snap is None:
        return
    bm = bmesh.from_edit_mesh(me).copy()
    look = tw.to_mesh()
    _EDIT_LOOK[0] = True
    try:
        bm.to_mesh(look)
        bm.free()
        bm = None
        view = _EditView(obj, look)
        if not len(_find_delta_verts(view, snap)):
            if kept is not None:
                _edit_restore(obj, tw, kept)   # (back where Edit Mode began: an undo)
                _edit_drop(obj, tw.data)
            # (a face shaded flat / smooth taken in now too, in place, as Tab out takes it — 2026-11-25, 5.2: Ctrl+Z
            # back into Edit Mode read the kept surface from the step before the last Tab out's look took the shading
            # in, the faces shaded smooth read flat till Tab out, 7.6 deg)
            _take_shading(view, tw)
            return
        if kept is None:
            _edit_take(obj, tw)
        else:
            _edit_restore(obj, tw, kept)
        _take_edits(view, tw, _get_snap(obj))
        _take_shading(view, tw)   # (as above)
    finally:
        _EDIT_LOOK[0] = False
        if bm is not None:
            bm.free()
        tw.to_mesh_clear()


def _edit_follow(obj, tw):
    '''Edit Mode's change on a part whose cuts are live shown now: the mesh Edit Mode holds written into the twin's own,
       in place, as Tab out writes it (_follow_mesh) — only what differs while the faces are the same, nothing when
       nothing does (2026-11-24: nothing followed there till Tab out, MW Surface Normal Apply read a Ctrl+B's new faces
       against the twin's old corner — Ryuu's arrayed cube, light / dark streaks on the bevel of every copy, 89.84 deg
       off the look after Tab out; the Array played no part). Written from a copy of the edit BMesh, read through a mesh
       of the twin's own outside bpy.data (to_mesh) — 2026-11-24, 5.3: a mesh block made and removed in Edit Mode
       crashed a later Ctrl+Z back across the Tab out, and to_mesh from the edit BMesh itself renumbered it, so Tab out
       lost the mesh's vertex parents. Not while a tool's modal runs (once it's done, or still: _edit_retry), not with
       the step hidden or muted, not on a mesh with shape keys or shared by another object (as before: at Tab out).
       With the same faces, UVs, seams, colours, Freestyle marks and material indices are left to Tab out, and the
       weights too unless a step of the twin reads a vertex group (2026-11-24: a material assigned there, a UV moved,
       wrote the twin and ran the part's whole stack again, no normal changed; on a part with a vertex group a plain Tab
       in wrote it whole).'''
    me, tm = obj.data, tw.data
    am = obj.modifiers.get(APPLY)
    if (me is None or tm is None or not me.is_editmode or me.users > 1 or me.shape_keys is not None or am is None
            or not am.show_viewport or obj.get(_MUTE_KEY) or tm == me or tm.users > 1 or tm.shape_keys is not None):
        return
    if obj.name in _EDIT_FORCE:
        _EDIT_FORCE.discard(obj.name)
    elif _modal_running():
        _edit_retry(obj.name)
        return
    bm = bmesh.from_edit_mesh(me).copy()
    try:
        names = [g.name for g in obj.vertex_groups]
        if (len(bm.verts), len(bm.edges), len(bm.faces)) == (len(tm.vertices), len(tm.edges), len(tm.polygons)) and (
                not names or (names == [g.name for g in tw.vertex_groups] and not _reads_groups(tw))):
            look = tw.to_mesh()
            try:
                bm.to_mesh(look)
                skip = {'material_index', 'uv_seam', 'freestyle_edge', 'freestyle_face'}.union(
                    look.uv_layers.keys(), tm.uv_layers.keys(), (a.name for a in look.color_attributes),
                    (a.name for a in tm.color_attributes))
                if _copy_values(look, tm, layers=True, skip=skip):
                    return   # (the same faces: what shades otherwise written over)
            finally:
                tw.to_mesh_clear()
        if [g.name for g in tw.vertex_groups] != names:
            tw.vertex_groups.clear()
            for n in names:
                tw.vertex_groups.new(name=n)
        bm.to_mesh(tm)
    finally:
        bm.free()
    tm.update()
    _COPIED[tm.session_uid] = _topology(tm)   # (what it holds now: Tab out's look writes only what differs from it)


def _reads_groups(tw):
    '''A step of twin tw names a vertex group (a Bevel's or Weighted Normal's group, a node input read from an
       attribute): its weights may shape the twin's surface.'''
    for m in tw.modifiers:
        for p in m.bl_rna.properties:
            if p.type == 'STRING' and 'vertex_group' in p.identifier and getattr(m, p.identifier, ''):
                return True
        for key, ins in (_inputs(m) if m.type == 'NODES' else ()):
            try:
                a = ins[key].get('attribute_name')
            except Exception:
                a = getattr(getattr(ins, key, None), 'attribute_name', '')
            if a:
                return True
    return False


def _keep_up(obj, tw, mesh_changed):
    '''The graft's look on an object with a kept surface (refresh; _aside_look while a Subdivision Surface has the step
       aside): an Apply's bake taken as the new baseline, or Edit Mode's change since the last look taken in. The
       baseline read only when it's used (2026-11-19: read at every look, each stroke in Edit Mode on a 32k-vert mesh
       took 17 ms, 0.4 ms without).'''
    try:
        if obj.mode != 'EDIT' and (_EDIT_NOTE in obj or _EDIT_BASE in obj or _EDIT_SNAP in obj
                                   or (tw.data is not None and _EDIT_NOTE in tw.data)):
            # (out of Edit Mode after its look showed the graft: the kept surface and the baseline as Edit Mode found
            # them put back, the graft done from there as it always was — whatever that look saw last; an undo or a
            # redo: as the step gone to notes them, _edit_found)
            kept = _edit_found(obj, tw)
            if kept is not None:
                _edit_restore(obj, tw, kept)
            _edit_drop(obj, tw.data)
            mesh_changed = True
        rebase = obj.get(_REBASE_KEY)
        snapped = _snapped(obj)
        if obj.mode == 'EDIT':
            if rebase == 1 and snapped:
                # (in Edit Mode at the first look after it: its mesh is still the one the Apply left, till it leaves —
                # the sides of what the bake made go into the mesh Edit Mode works on now, before anything there moves
                # them, so a wall of the new cut stays one wherever Edit Mode takes it; 2026-11-19: read only at Tab
                # out, the new cut's walls had no side, moved 1 cm they went into the kept surface, 28 deg off the
                # same cut made there. Changed there already: read at Tab out, before the graft reads them)
                ok = _mark_sides(obj, tw, _get_snap(obj), into_edit=True)
                _snap_main(obj)
                obj[_REBASE_KEY] = 2 if ok else 3
            elif rebase is None and snapped and mesh_changed:
                _edit_look(obj, tw)   # (an edit there: shown taken in now, not at Tab out)
        elif obj.data.is_editmode and snapped and rebase is None:
            # (its mesh in Edit Mode through a linked copy: what changes there is read as that one leaves it —
            # 2026-11-21: read and written whole at each stroke there, its mesh still the one from before)
            pass
        else:
            if not snapped or rebase == 1:
                # first refresh after stash: baseline the current mesh (= pre-cut + anything baked by Apply); or an
                # Apply baked into the kept mesh since (keep_for_apply, _note_applied): the mesh as it left it is
                # the new baseline, nothing it baked grafted (2026-11-19: a second cut's verts read as an Edit Mode
                # change, its walls and floor went into the kept surface — 4.3 deg off its live look)
                _mark_sides(obj, tw, _get_snap(obj))   # (what the bake made or cut, against the baseline before it)
                _snap_main(obj)
            elif (mesh_changed or rebase in (2, 3)) and not (rebase is None and _as_baseline(obj)):
                snap = _get_snap(obj)
                m = _frame_moved(obj, snap) if rebase is None else None
                if m is None and rebase is None and _hushed(obj):
                    m = _copies_moved(obj, tw, snap)   # (Blender's Set Origin on a linked copy alone: _frame_through)
                if m is not None:
                    # (Blender's own Apply Scale or Set Origin: the mesh moved into a new frame, nothing of it changed
                    # — the kept surface moved with it, nothing grafted; MeshWorks' own tools do it as they go: reframe)
                    _reframe(obj, tw, m, m.determinant() < 0.0, was=True)
                else:
                    if rebase == 3:
                        _mark_sides(obj, tw)   # (the bake's faces with no side yet: a wall unless a piece of the surface)
                    _take_edits(obj, tw, snap)
            elif not _sides_there(obj.data):
                _mark_sides(obj, tw)   # a surface kept before the sides were (a file from before)
            if rebase is not None:
                del obj[_REBASE_KEY]
            _note_frame(obj)
            if mesh_changed or rebase is not None:
                # (a face shaded flat / smooth: Blender's own Shade Flat, Edit Mode's — a first baseline or an Apply's
                # notes it, nothing to search: the kept surface is that mesh as it was)
                _take_shading(obj, tw, search=snapped and rebase is None)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade: delta graft on {obj.name} skipped: {e}')


def _aside_look(obj, mesh_changed):
    '''A Subdivision Surface has the step aside (_step_aside): the kept surface kept up all the same (_keep_up) — an
       Apply meanwhile taken as the graft's baseline at once (Q > Apply, Blender's own of a boolean — a first one too:
       the surface kept from then on), Edit Mode's change grafted at Tab out — so the step comes back to a twin that
       matches the mesh (2026-11-19: Blender's own Apply under a Subdivision Surface after a Ctrl+B — the bevel went
       into the Apply's baseline with the bake, never grafted, its strips marked walls: 89.9 deg off it once the
       Subdivision Surface was gone). With no surface kept yet, the twin's mesh follows the object's, as refresh's
       does with the step on.'''
    stashed = _note_applied(obj)
    tw = twin_of(obj)
    if tw is None or tw.data is None or tw.data == obj.data:
        return
    if stashed:
        _keep_up(obj, tw, mesh_changed)
    elif mesh_changed and obj.mode != 'EDIT':
        # (after _note_applied: a Blender Apply's look keeps the twin as the look before left it — 2026-11-19: the twin
        # stayed the mesh from before the step went aside, an Edit Mode edit then Blender's own Apply of the cut kept
        # that one for good: 9.79 deg off round the cut, 11.33 deg on the far faces once the Subdivision Surface went)
        _follow_mesh(obj, tw)


def _copy_of(obj, write=True):
    '''A linked copy (Alt+D) of a part keeping its surface: that part, the one its pointer's twin is kept for, when it
       shares obj's mesh — or, its own mesh another one now or it getting no look (_live; 2026-11-21: its part disabled
       in viewports, a Set Origin on obj was lost, 0.7 deg off once on), the part keeping obj's mesh that gets one (obj
       pointed at its twin). None: obj keeps its own, or none is kept for it yet (the first to look). One memory a mesh
       with Bool AutoShade off — 2026-11-21: each copy grew its own twin and baseline, all re-read and written whole at
       every stroke while one copy was in Edit Mode, and each grafted the same change at Tab out. write False: obj's
       pointer left as it is (only read); from the timer it's only named (_point).'''
    tw = _pointed(obj)
    if tw is None:
        return None
    name = _owner_name(tw)
    if name == obj.name:
        return None
    k = bpy.data.objects.get(name) if name else None
    if k is None or _ptr(k) != tw:
        # (renamed: the one pointing at it with a baseline — a copy keeps none; deleted: none, obj takes it over)
        k = next((o for o in bpy.data.objects if o != obj and _ptr(o) == tw and _snapped(o)), None)
        if k is None:
            return None
        tw[_OF_KEY] = k.name
    if k.data == obj.data and _live(k):
        return k
    # (k on another mesh now, or with no look: another part keeping obj's mesh that gets one — the first copy to look
    # keeps it from then, the rest of them its copies)
    other = None
    for o in bpy.data.objects:
        if o != obj and o.type == 'MESH' and o.data == obj.data and is_stashed(o):
            t = _pointed(o)
            if t is not None and _owner_name(t) == o.name:
                if _live(o) and _hushed(o):
                    if write and _ptr(obj) != t:
                        _point(obj, t)
                    return o
                other = other or t
    if other is not None and k.data != obj.data and write and _ptr(obj) != other:
        _point(obj, other)   # (one with no look: obj's own from its, as its mesh's)
    return None


def _take_baseline(obj, kept):
    '''obj's twin just made from kept — another part's (a linked copy's, a duplicate's): that part's baseline with it,
       what it has taken in so far as the twin it was copied from has (a copy keeps none of its own). Not for one on a
       mesh of its own with a baseline of its own (Shift+D): that one is its mesh's — 2026-11-21: the part's newer one
       (an edit grafted since) had the copy's own verts off it, so a Blender Apply Scale there before the copy's next
       look would graft its whole surface on as an island.'''
    k = bpy.data.objects.get(_owner_name(kept) or '')
    if k is None or k == obj or _pointed(k) != kept or (_snapped(obj) and k.data != obj.data):
        return
    snap = _get_snap(k)
    if snap is None:
        for key in (_BASE_KEY, _SNAP_KEY, _TOPO_KEY):
            if key in obj:
                del obj[key]
    else:
        _put_snap(obj, snap, None if _SNAP_KEY in k else k.get(_TOPO_KEY))
    rebase = k.get(_REBASE_KEY)
    if rebase is not None:
        obj[_REBASE_KEY] = rebase
    elif _REBASE_KEY in obj:
        del obj[_REBASE_KEY]


def _own_kept(obj, kept):
    '''A copy keeping its surface unseen on a mesh of its own now (Make Single User, a tool's own copy): its own twin
       of kept, with the baseline of the part it was kept by (_take_baseline).'''
    tw = _new_twin(obj, kept)
    _take_baseline(obj, kept)
    obj[_MESH_KEY] = obj.data.name
    return tw


def _hand_over(obj, tw):
    '''obj keeping its surface unseen on a mesh not the one it kept it for (Make Single User, Origin to Cursor's or an
       Apply's own copy, an exact cutter's): the linked copies still on that one take it over before obj moves on — the
       first on each mesh its own twin of the surface as tw has it now, obj's baseline with it (both still that mesh's),
       the rest pointing at that one.'''
    me = obj.data
    keep = {}
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.data is None or o.data == me or o.library is not None:
            continue
        t = _pointed(o)
        if t is not None and _owner_name(t) == o.name and is_stashed(o):
            keep.setdefault(o.data.name, t)   # (a part keeping that mesh already)
    todo = [o for o in bpy.data.objects
            if not (o == obj or o.type != 'MESH' or o.data is None or o.data == me or o.library is not None
                    or _pointed(o) != tw or not _hushed(o))]
    for o in todo:
        t = keep.get(o.data.name)
        if t is None:
            for key in (_BASE_KEY, _SNAP_KEY, _TOPO_KEY):
                if key in o:
                    del o[key]   # (still on the mesh obj's baseline is of: obj's, not one it came with)
            keep[o.data.name] = _own_kept(o, tw)
        else:
            _point(o, t)


def _settle_mesh(obj, tw):
    '''The mesh obj keeps its surface for noted (_MESH_KEY), Bool AutoShade off — another one than noted: the linked
       copies left on that one take the surface over first (_hand_over).'''
    me = obj.data
    was = obj.get(_MESH_KEY)
    if was == me.name:
        return
    if was is not None:
        _hand_over(obj, tw)
    obj[_MESH_KEY] = me.name


def _hushed_twin(obj):
    '''obj's own twin, Bool AutoShade off — None for a linked copy (_copy_of) or with none kept: a copy on a mesh of its
       own now gets its own (_own_kept), a part on a mesh not the one it kept the surface for hands that on first
       (_settle_mesh).'''
    if _copy_of(obj) is not None:
        return None
    tw = twin_of(obj)
    if tw is None:
        kept = _kept_from(obj)
        return _own_kept(obj, kept) if kept is not None else None
    _settle_mesh(obj, tw)
    return tw


def _orphan(tw, held):
    '''tw's part not among held (the objects pointing at it, _sweep). Renamed: the one of them keeping a baseline (a
       linked copy keeps none) is it, its name written — once (2026-11-21: found by scanning every object at each sweep,
       till its next look). Deleted, linked copies still pointing at it (Bool AutoShade off: they keep none of their
       own): one of them keeps it from here, its mesh as it is now the graft's baseline — taken at once (the deleted
       part's went with it; taken at a later look, an edit through any of them would be the baseline, never grafted).
       One on the mesh most of them share (the part's) that gets a look (_live) — 2026-11-21: the first by name, an
       exact cutter's copy (a mesh of its own, hidden), handed the others its mesh as their baseline.'''
    name = _owner_name(tw)
    if any(o.name == name for o in held):
        return
    snapped = [o for o in held if _snapped(o)]
    if snapped:
        if len(snapped) == 1:
            tw[_OF_KEY] = snapped[0].name   # (renamed)
        return
    on = {}
    for o in held:
        if o.data is not None:
            on[o.data.as_pointer()] = on.get(o.data.as_pointer(), 0) + 1
    most = max(on.values(), default=0)
    k = next((o for o in sorted(held, key=lambda o: o.name)
              if o.data is not None and on[o.data.as_pointer()] == most and _hushed(o) and o.mode != 'EDIT'
              and not o.data.is_editmode and _live(o) and _solid(o)), None)
    if k is None:
        return
    tw[_OF_KEY] = k.name
    _snap_main(k)
    _note_frame(k)
    k[_MESH_KEY] = k.data.name


def _hushed_look(obj, mesh_changed):
    '''Bool AutoShade off on obj, its surface kept (_hushed): kept up as with the step aside (_aside_look) — an Apply
       taken as the graft's baseline, Edit Mode's change grafted at Tab out, Blender's own Apply of a boolean noticed —
       nothing shown, the twin read by nothing; a duplicate's twin its own first (as refresh makes it). Switched on
       later, the shading is what it would have been from the start (2026-11-21: with it off nothing was kept, the
       rims of cuts applied meanwhile took MW Weighted Normal's look). A linked copy keeps none of its own: the part
       it shares its mesh with keeps it for both (_copy_of) — its notes and frame kept up for when it keeps its own.'''
    me = obj.data
    if me is None:
        return
    if obj.mode != 'EDIT' and me.is_editmode and obj.get(_REBASE_KEY) is None:
        return   # (its mesh in Edit Mode through a linked copy: looked at as that one leaves it)
    k = _copy_of(obj)
    if k is not None:
        _note_applied(obj)
        for key in (_BASE_KEY, _SNAP_KEY, _TOPO_KEY, _REBASE_KEY, _MESH_KEY):
            if key in obj:
                del obj[key]   # (Alt+D copied them)
        if mesh_changed and not me.is_editmode:
            # (only when the mesh changed: Blender's Set Origin always changes it, a move never — 2026-11-21: a G of a
            # copy with a live cut read and sorted the whole shared mesh at every mouse move)
            _frame_through(k, obj)
        _note_frame(obj)
        return
    if _hushed_twin(obj) is not None:
        _aside_look(obj, mesh_changed)


def _frame_through(k, o):
    '''Blender's Set Origin on o alone, a linked copy of k keeping none of its own: the mesh moved into a new frame, o's
       matrix with it, k's not (it jumps, as linked copies do) — k's kept surface and baseline taken along, as for one
       made through k (_frame_moved; 2026-11-21: k's look took the whole mesh for an Edit Mode change, grafted its
       surface on as an island, and every copy read it once on: 0.7 deg off round the cut). Whether it was one.'''
    if _frame_change(o) is None or k.get(_REBASE_KEY) is not None:
        return False
    tw = twin_of(k)
    if tw is None or tw.data is None or tw.data == k.data:
        return False
    snap = _get_snap(k)
    m = _frame_moved(o, snap) if snap is not None else None
    if m is None:
        return False
    _reframe(k, tw, m, m.determinant() < 0.0, was=True)
    return True


def _copies_moved(obj, tw, snap):
    '''_frame_through from the part's side (its look first): the change of frame of obj's mesh one of its linked copies
       keeping none of their own took — the first whose frame change explains it — or None.'''
    for o in bpy.data.objects:
        if o != obj and _ptr(o) == tw and o.data == obj.data and _FRAME_KEY in o:
            m = _frame_moved(o, snap)
            if m is not None:
                return m
    return None


def keep_for_apply(obj, names=(), cuts=True, bake=None):
    '''MeshWorks' Apply about to bake obj's cuts in (cuts), with names (all it bakes: a Mirror, the bevels above the last
       one): the twin's mesh — the surface before those cuts — kept from now on, what of names the twin has baked into it
       too. With cuts False (a bake that isn't a cut's), only an already kept surface takes names. An already kept one
       first takes the Edit Mode change that lands with the bake (Apply run from Edit Mode: as a Tab out takes it), then
       waits for the mesh as the bake leaves it as the graft's new baseline (_REBASE_KEY: nothing it bakes is an Edit Mode
       change). With Bool AutoShade off, the same unseen on a part it would take (_wants) or one keeping its surface
       already: its twin made here from the mesh as it is, no step put on, the twin read by nothing (_hushed) —
       2026-11-21: nothing was kept with it off, so switched on after an Apply the applied cuts' rims took MW Weighted
       Normal's look, not AutoShade's. False when obj keeps none. bake: a BMesh of a cut a tool is about to write into
       obj's mesh itself, no boolean of it on obj (Face to Bool's pocket, made from the mesh before this): kept as a cut
       Apply bakes, on a mesh with no cut before too (as a first cut and an Apply keep it) — 2026-11-24: written in with
       nothing kept, a live part's twin copied the pocket and an applied part's grafted its walls and floor as surface,
       the facets AutoShade hides showing round its rim on a round.'''
    hushed = not (_has_step(obj) or obj.get(_SUBD_KEY))   # (a muted step is on: waiting for this tool's settle)
    # (a surface kept already: kept up whatever came since; one under a Subdivision Surface too — 2026-11-21: turned
    # down, though with Bool AutoShade on from the start it was kept, its step aside)
    if hushed and not (_hushed(obj) or _wants(obj, subd_ok=True, cut=bake is not None)):
        return False
    tw = _hushed_twin(obj) if hushed and is_stashed(obj) else twin_of(obj)
    made = tw is None
    if made:
        if not hushed or not (cuts or is_stashed(obj)):
            return False
        tw = _new_twin(obj, _kept_from(obj))
    if hushed:
        _settle_mesh(obj, tw)
    _fit_twin(obj, tw)
    stashed = is_stashed(obj)
    if not stashed and not cuts:
        return False
    if not stashed:
        _sync_twin(obj, tw, mesh=not made)   # the mesh as it is now: before these cuts
        obj[_STASH_KEY] = True
        if obj.mode != 'EDIT':
            # every face on the kept surface (it is the mesh now) and the baseline taken: after the bake only what it
            # made or cut is looked at (_mark_sides), not every face of a big mesh
            _write_sides(obj.data, np.full(len(obj.data.polygons), _ON, np.int32))
            if bake is not None:
                # (and every face of the bake, as a boolean's result carries the mesh's onto what it keeps of them —
                # 2026-11-24: left out, the next look told each face by its shape alone, and the pocket's ring faces
                # across a crease of a round, their middles just under the kept surface, were taken for walls)
                layer = bake.faces.layers.int.get(_SIDE_KEY) or bake.faces.layers.int.new(_SIDE_KEY)
                for f in bake.faces:
                    f[layer] = _ON
            _snap_main(obj)
            obj[_REBASE_KEY] = 1
    else:
        if tw.data == obj.data:
            _own_mesh(obj, tw)
        if obj.mode != 'EDIT':
            try:
                # an earlier bake no look has taken in yet (a script: two Applies with no timer between; Blender's own
                # Apply too, its name taken by a new cut or not: told by the cutter) taken as the baseline first, as the
                # look would have — 2026-11-19: read as an Edit Mode change by the Edit Mode step below, the first
                # one's walls and floor went into the kept surface, 4.31 deg off the same two Applies looked at between
                _note_applied(obj)
                rebase = obj.get(_REBASE_KEY)
                if not _snapped(obj) or rebase == 1:
                    _mark_sides(obj, tw, _get_snap(obj))
                    _snap_main(obj)
                elif rebase == 3:
                    _mark_sides(obj, tw)   # (as _keep_up: the bake's faces with no side yet)
                _take_edits(obj, tw, _get_snap(obj))
            except Exception as e:
                print(F'MeshWorks: Bool AutoShade: delta graft on {obj.name} skipped: {e}')
        obj[_REBASE_KEY] = 1
        if hushed:
            _sync_twin(obj, tw)   # (its stack as the object's for the bake: an unseen twin's isn't kept up)
    try:
        _bake_twin(tw, set(names))
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade: baking {sorted(names)} into the kept surface skipped: {e}')
    obj[_STACK_KEY] = ''   # (copied again on the next refresh: the stack as Apply leaves it)
    return True


def bake_taken(obj):
    '''keep_for_apply's bake just written into obj's mesh by a tool still in Object Mode that goes back to Edit Mode
       (Face to Bool's click): the mesh as it left it taken as the graft's baseline now, what it made given its sides,
       as the look after an Apply does in Object Mode (_keep_up) — 2026-11-24: left to the next look, that came in Edit
       Mode, which leaves the rest of the visit to Tab out: a Ctrl+B there right after the click read the kept surface's
       corner till then (21 deg).'''
    try:
        if obj is None or obj.mode == 'EDIT' or obj.get(_REBASE_KEY) != 1 or not is_stashed(obj):
            return
        tw = _hushed_twin(obj) if _hushed(obj) else twin_of(obj)
        if tw is not None and tw.data is not None and tw.data != obj.data:
            _keep_up(obj, tw, True)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade: the bake not taken on {getattr(obj, "name", "?")}: {e}')


_QUEUE = set()   # names of the objects to look at again from the timer (an update noticed them)
_MOVED = set()   # names of the kept surfaces with no step an update only moved (their frame noted from the timer)
_EDIT_SEEN = set()   # names of the objects in Edit Mode whose visit has had a look already (_note_applied)
_MESHES = set()  # names of the meshes an update changed (their objects' twins copy them again)
_BUSY = [False]
_SWEPT = [-1]    # how many objects there were at the last sweep (_sweep)


def _sweep(force=False):
    '''An Apply group nothing uses, then a twin no object points at any more (its object deleted): removed, with its
       mesh. Only when the number of objects changed (force: a MeshWorks tool's settle). From the timer only what nothing
       uses (_remove_twin).'''
    n = len(bpy.data.objects)
    if n == _SWEPT[0] and not force:
        return
    for g in [g for g in bpy.data.node_groups if g.name.startswith(APPLY + ' (') and g.users == 0]:
        bpy.data.node_groups.remove(g)   # (its object's: deleted with it — first: one reads a twin)
    held, twins = {}, []
    bheld, bases = set(), []   # (v21: the base twins, and those a part points at)
    for o in bpy.data.objects:
        try:
            if o.get(_OF_KEY) is not None:
                twins.append(o)
                continue
            if o.get(_BT_MARK) is not None:
                bases.append(o)
                continue
            b = o.get(_BT_KEY)
            if isinstance(b, bpy.types.Object):
                if o.type != 'MESH' and o.library is None:
                    del o[_BT_KEY]   # (Convert's copy onto a curve: as the twin's below)
                else:
                    bheld.add(b.name)
            t = _ptr(o)
            if isinstance(t, bpy.types.Object):
                if o.type != 'MESH' and o.library is None:
                    # (none on what isn't a mesh: its keys dropped, in place — 2026-11-24: Blender's Convert > Curve with
                    # Keep Original copied an applied part's onto the curve, which held its hidden twin in the file for
                    # good once the part was deleted; an undo brings them back, and no look comes to a curve)
                    for k in [k for k in o.keys() if k.startswith('mw_nt_') or k.startswith('mw_autoshade')]:
                        del o[k]
                    continue
                held.setdefault(t.name, []).append(o)
        except ReferenceError:
            continue
    for tw in twins:
        try:
            if tw.name not in held:
                _remove_twin(tw)
            else:
                _orphan(tw, held[tw.name])   # (its part renamed, or deleted with linked copies pointing at it)
        except ReferenceError:
            continue
    for b in bases:
        try:
            if b.name not in bheld:
                _remove_twin(b)   # (its part deleted, off, or no longer keeping its surface; the timer: once nothing uses it)
        except ReferenceError:
            continue
    _SWEPT[0] = len(bpy.data.objects)


def note_updates(scene, depsgraph):
    '''From MeshWorks' depsgraph handler: the objects with the transfer that changed (their stack may have), the meshes
       that changed, and the parts whose own Bool AutoShade wants a look (_state_look: a first cut), for the timer —
       never changed here, but for a part's rim reach, a value (_reach_now).'''
    if _BUSY[0]:
        return
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Mesh):
            try:
                _MESHES.add(idb.original.name)
            except Exception:
                pass
            continue
        if not isinstance(idb, bpy.types.Object):
            continue
        o = idb.original
        if _HELD and o.name in _HELD:
            continue   # (Face to Bool's target while its preview runs: nothing till its click)
        if not u.is_updated_geometry:
            # (a kept surface with no step: nothing reads its twin, so a move, a turn, a scale is no geometry update —
            # its frame noted all the same, nothing else: one a mouse move in a G drag. 2026-11-21: with Bool AutoShade
            # off its frame stayed the one before an S 2, and Blender's Apply Scale after it (Ctrl+A, the Tab pie's) or
            # Set Origin after a G read the whole mesh as an Edit Mode change: grafted on as an island, 17.75 deg round
            # the cut once switched on)
            if (u.is_updated_transform and o.type == 'MESH' and _ptr(o) is not None
                    and o.modifiers.get(APPLY) is None and is_stashed(o)):
                _MOVED.add(o.name)
            continue
        if o.type != 'MESH':
            continue
        am = o.modifiers.get(APPLY)
        if am is not None and am.node_group is not None:
            _reach_now(o, am.node_group)
        # (the switch only needs a mesh with a Subdivision Surface, or one it switched: not every bevelled mesh on
        # every stroke; one still pointing at its twin with its step gone: _tick turns it off, or keeps its kept
        # surface up unseen — _hushed_look —, not while its mesh is in Edit Mode through a linked copy: each stroke
        # there tags them all, the look waits for Tab out)
        if (o.modifiers.get(APPLY) is not None or o.get(_SUBD_KEY) or o.get(_AC_KEY)
                or (not is_twin(o) and _state_look(o))
                or any(m.type in {'SUBSURF', 'MULTIRES'} for m in o.modifiers)
                or (_ptr(o) is not None
                    and (o.mode == 'EDIT' or not o.data.is_editmode or o.get(_REBASE_KEY) is not None))):
            _QUEUE.add(o.name)
    if ((_QUEUE or _MOVED or len(bpy.data.objects) != _SWEPT[0])
            and not bpy.app.timers.is_registered(_tick)):
        bpy.app.timers.register(_tick, first_interval=0.0)


def _tick():
    '''The timer's look at what an update noticed (note_updates): in place only (what the timer may do).'''
    names = list(_QUEUE)
    _QUEUE.clear()
    moved = _MOVED - set(names)   # (one looked at in full notes its frame there)
    _MOVED.clear()
    meshes = set(_MESHES)
    _MESHES.clear()
    _BUSY[0] = True
    _UPKEEP[0] = True
    _FRESH.clear()
    try:
        if len(bpy.data.objects) != _SWEPT[0]:
            _NOT_PARTS.clear()   # (objects added or deleted since the last look: a cutter's part gone, it may be one)
        try:
            _old_noted()   # (MeshWorks just turned on with a file open: its parts' own first)
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade states skipped: {e}')
        # (many at once — a G of a parent, of a selection: found in one pass, not one name at a time — 2026-11-21: each
        # get walks every object, 6 ms a mouse move for 500 kept parts in a 700-object file)
        find = (bpy.data.objects.get if len(moved) < 16
                else {o.name: o for o in bpy.data.objects if o.library is None}.get)
        for n in moved:
            o = find(n)
            try:
                if (o is not None and o.mode != 'EDIT' and is_stashed(o) and o.modifiers.get(APPLY) is None
                        and not is_twin(o) and o.library is None):
                    _note_frame(o)   # (moved, turned or scaled: its kept surface's frame — note_updates)
            except Exception as e:
                print(F'MeshWorks: Bool AutoShade frame on {n} skipped: {e}')
        if len(names) > 1:
            # (a part reading its own twin first, a copy reading its original's after it — 2026-11-21: in the set's
            # order an Alt+D copy edited with its original was looked at first, read the twin a look behind and was
            # muted till the next MeshWorks tool)
            find = (bpy.data.objects.get if len(names) < 16
                    else {o.name: o for o in bpy.data.objects if o.library is None}.get)
            names.sort(key=lambda n: (_reads_other(find(n)), n))
        for n in names:
            o = bpy.data.objects.get(n)
            if o is None or n in _HELD:
                continue
            try:
                _clean_aside(o)
            except Exception as e:
                print(F'MeshWorks: Bool AutoClean beside a Subdivision Surface on {n} skipped: {e}')
            try:
                _state_noted(o)   # (a first cut: the new parts' on / off; no part any more: its own dropped)
                _look(o, o.data is not None and o.data.name in meshes)
            except _Later:
                pass   # (it waits for the next MeshWorks tool: _pend)
            except Exception as e:
                print(F'MeshWorks: Normal Transfer on {n} skipped: {e}')
        try:
            _sweep()
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade sweep skipped: {e}')
        try:
            if _EDIT_KEPT:
                _edit_sweep()
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade Edit Mode copies skipped: {e}')
    finally:
        _UPKEEP[0] = False
        _FRESH.clear()
        _BUSY[0] = False
    return None


def _reads_other(o):
    '''o's step reads another part's twin (a copy no MeshWorks tool has set up yet: its original's).'''
    try:
        am = o.modifiers.get(APPLY) if o is not None and o.type == 'MESH' else None
        t = _group_twin(am.node_group) if am is not None and am.node_group is not None else None
        return t is not None and _owner_name(t) != o.name
    except ReferenceError:
        return False


def _look(o, mesh_changed):
    '''The timer's look at o, in place: the step kept up (refresh), muted or shown again; what's to make or take off
       noted for the next MeshWorks tool (_pend).'''
    step = o.modifiers.get(APPLY) is not None
    if step and own_on(o) is False:
        _pend(o, mute=True)   # (switched off: a step copied onto it — Copy Modifiers — muted, taken off by a tool)
    elif step and not o.get(_MUTE_KEY):
        refresh(o, mesh_changed)
    elif step:
        if o.get(_SUBD_KEY) and not _subd(o)[0]:
            _note_applied(o)   # (a cut applied meanwhile: the twin still has the surface before it)
            del o[_SUBD_KEY]
        if not o.get(_SUBD_KEY) and _ready(o):
            _unmute(o)   # (its Subdivision Surface gone, a cut put back: shown again)
            refresh(o, True)
        else:
            _aside_look(o, mesh_changed)   # (a kept surface kept up all the same)
            if not o.get(_SUBD_KEY):
                _pend(o)
    elif o.get(_SUBD_KEY):
        if not _subd(o)[0]:
            _note_applied(o)
            _pend(o)   # (its step taken off for it by an older MeshWorks: made again by the next tool)
        else:
            _aside_look(o, mesh_changed)   # (the kept surface kept up)
    elif own_on(o) and o.library is None and _taken_off(o):
        o[_STATE_KEY] = 0   # (its step taken off by hand: off from now on, its twin with it)
        _set_by_hand(o)
        disable(o)   # (its step gone already: in place)
    elif own_on(o) and _wants(o):
        _pend(o)   # (on by its own, no step yet: a boolean added by hand or by another add-on)
        if _hushed(o):
            _hushed_look(o, mesh_changed)   # (a kept surface kept up meanwhile)
    elif _ptr(o) is not None and not is_stashed(o) and o.library is None:
        # its step gone with no surface kept (Object > Convert > Mesh, Ctrl+A > Visual Geometry to Mesh, Delete All):
        # off, its twin with it — 2026-11-20: the twin and a copy of its mesh stayed in the file for good (saved every
        # time, Purge left them)
        disable(o)
    elif _hushed(o):
        _hushed_look(o, mesh_changed)   # (Bool AutoShade off: kept up unseen)


def settle(objs=(), added=None):
    '''From a MeshWorks tool before it finishes, its undo step taking what's done (never from a timer): each of objs
       (objects or names), the parts in added (an operator's list from note_cut, emptied), and every part waiting
       (_PENDING, and the marks a reload or an undo left) given what it needs — its AutoShade put on or taken off, its
       own twin, its twin's new pointers, its group built again, a hushed copy's own twin — and what's left over swept.'''
    if _UPKEEP[0]:
        return
    if _OLD[0] is _UNREAD:
        _old_noted()   # (2026-11-22: a tool run before the first look after a turn-on gave a part from before per-object states the new parts' state)
    names = [o if isinstance(o, str) else getattr(o, 'name', None) for o in (objs or ())]
    if added:
        names += [e[0] for e in added]
        added.clear()
    if _PEND_SCAN[0]:
        _PEND_SCAN[0] = False
        _PENDING.update(o.name for o in bpy.data.objects if o.get(_PEND_KEY))
    names += sorted(_PENDING)
    _PENDING.clear()
    try:
        names += _anim_left()
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade animation check skipped: {e}')
    busy = _BUSY[0]
    _BUSY[0] = True
    try:
        seen = set()
        for n in names:
            if not n or n in seen:
                continue
            seen.add(n)
            _HELD.discard(n)
            o = bpy.data.objects.get(n)
            if o is None:
                continue
            try:
                _settle_one(o)
            except Exception as e:
                print(F'MeshWorks: Bool AutoShade on {n} skipped: {e}')
        try:
            _sweep(force=True)
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade sweep skipped: {e}')
    finally:
        _BUSY[0] = busy
    for f in list(_AFTER_SETTLE):
        try:
            f()
        except Exception as e:
            print(F'MeshWorks: {e}')


def _settle_one(o):
    '''What o needs from a MeshWorks tool, as the timer's look would choose (_look), made here.'''
    if o.type != 'MESH' or o.library is not None or is_twin(o):
        if o.get(_PEND_KEY) is not None:
            _unpend(o)
        return
    _adopt(o)   # (a twin the timer named for it: pointed at now)
    _state_noted(o)
    step = o.modifiers.get(APPLY) is not None
    if step and own_on(o) is False:
        disable(o)   # (switched off: a step copied onto it)
    elif not step and not o.get(_SUBD_KEY) and own_on(o) and _taken_off(o):
        o[_STATE_KEY] = 0
        _set_by_hand(o)
        disable(o)
    elif own_on(o) and _wants(o, subd_ok=True):
        enable(o)   # (put on, made whole or brought up to date; muted under a Subdivision Surface)
    elif step or (_ptr(o) is not None and not is_stashed(o)):
        disable(o)   # (its last cut gone: the muted step off with its twin and group; Convert's leftovers)
    elif _hushed(o):
        _hushed_look(o, False)   # (Bool AutoShade off: a copy's own twin, a handover)
    elif o.get(_SUBD_KEY) and not step and own_on(o) is False:
        del o[_SUBD_KEY]
    if o.modifiers.get(APPLY) is None:
        tw = twin_of(o)
        if tw is not None and tw.animation_data is not None:
            _drive_twin(o, tw)   # (a kept twin of a part off: no drivers, read by nothing — an on one's: enable)
    _unpend(o)


def retire_added(added):
    '''A cut cancelled: what its AutoShade made while it ran (note_cut's added) taken off again and each part put back
       as it was — none of it was in an undo step: 2026-11-21, a part left pointing at it crashed a later Ctrl+Z.'''
    if not added:
        return
    busy = _BUSY[0]
    _BUSY[0] = True
    try:
        for name, snap in added:
            o = bpy.data.objects.get(name)
            if o is None:
                continue
            try:
                _restore(o, snap)
                tw = o.get(_TWIN_KEY)
                if tw is not None:
                    _SYNCED.pop(tw.session_uid, None)   # (its twin as the cut's looks left it: read again)
            except Exception as e:
                print(F'MeshWorks: Bool AutoShade on {name} not put back: {e}')
    finally:
        _BUSY[0] = busy
    added.clear()


def release(obj):
    '''Face to Bool's preview over (note_cut's preview): its target looked at again.'''
    try:
        _HELD.discard(obj if isinstance(obj, str) else obj.name)
    except (ReferenceError, AttributeError):
        pass


def needs(obj):
    '''What Q > AutoShade would put right on obj — in words, [] when its shading is up to date (Ryuu, 2026-11-05: "a
       button that fixes it in one click as in reruns the normals if needed, unless its not needed").'''
    if not is_on(obj):
        return ['the shading was off']
    tw = twin_of(obj)
    if tw is None:
        return ['its twin was missing']
    out = []
    c = tw.constraints.get(_FOLLOW)
    if tw.users_collection or tw.parent is not None or c is None or c.target != obj:
        out.append('its twin was set up the old way')
    if tw.data == obj.data:
        out.append('its twin shared the mesh')
    elif (not is_stashed(obj) and obj.mode != 'EDIT'
          and (len(tw.data.vertices), len(tw.data.polygons)) != (len(obj.data.vertices), len(obj.data.polygons))):
        out.append("its twin's mesh was behind the mesh")
    if obj.modifiers.get(STORE) is not None:
        out.append("0.13's tag step was there")
    am = obj.modifiers[APPLY]
    g = am.node_group
    if (g is None or g.get('mw_nt_version') != _GROUP_VERSION or g.get('mw_nt_twin') != tw.name
            or _reach_behind(obj, g) or _reach_other(obj, g) or _reach_stale(obj, g)):
        out.append('the shading step was out of date')
    if not am.show_viewport:
        out.append('the shading step was hidden')
    if _stack_behind(obj, tw):
        out.append("its twin's stack was behind the mesh's")
    if _anim_behind(obj, tw):
        out.append("its twin didn't follow the animation")
    if any(m.type == 'BEVEL' and m.face_strength_mode != 'FSTR_ALL' for m in obj.modifiers):
        out.append("a bevel's face strength was changed")
    if obj.modifiers.find(APPLY) != len(obj.modifiers) - 1:
        out.append('the shading step was not last')
    if is_stashed(obj) and _shading_behind(obj, tw):
        out.append("its kept surface wasn't shaded as the mesh")   # (2026-11-25: Q > AutoShade said up to date)
    if _wants_base(obj):
        bt = base_of(obj)
        if bt is None or (g is not None and _base_off(obj, g)):
            out.append('its base copy was missing')
        elif bt.get(_BT_STACK) != _base_sig(obj) or not _same_stack(bt, _base_want(obj)):
            out.append("its base copy's stack was behind the mesh's")
        elif obj.mode != 'EDIT' and not obj.data.is_editmode and not _same_shape(obj.data, bt.data):
            out.append("its base copy's mesh was behind the mesh")
    elif obj.get(_BT_KEY) is not None or (g is not None and _base_off(obj, g)):
        out.append('a base copy was left over')
    return out


class MESHWORKS_OT_bool_reshade(bpy.types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸: redo this mesh's AutoShade.\n𝗖𝘁𝗿𝗹+𝗰𝗹𝗶𝗰𝗸: start it over from this mesh'''
    bl_idname = 'meshworks.bool_reshade'
    bl_label = 'AutoShade'   # (Q > AutoShade; first Bool ReShade — his name: "Autoshade is nice")
    bl_options = {'REGISTER', 'UNDO'}

    force: bpy.props.BoolProperty(name='Rebuild All', default=False, options={'SKIP_SAVE'},
                                  description='Start AutoShade over from this mesh')

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and not is_twin(o) and o.library is None

    def invoke(self, context, event):
        self.force = event.ctrl
        return self.execute(context)

    def execute(self, context):
        # (the one picked part when the active one isn't picked, as Q > Array: ot._one_part — 2026-12-05)
        obj = _ot()._one_part(self, context, 'AutoShade: click the one part to AutoShade')
        if obj is None:
            return {'CANCELLED'}
        if not (_has_cuts(obj) or is_stashed(obj)):
            self.report({'WARNING'}, 'AutoShade: nothing to read the shading from (apply with Bool AutoShade on)')
            return {'CANCELLED'}
        try:
            cutter = _ot()._is_cutter(obj)
        except Exception:
            cutter = False
        if cutter:
            self.report({'WARNING'}, 'AutoShade: this is a cutter, select the mesh it cuts')
            return {'CANCELLED'}
        if _subd(obj)[0]:
            self.report({'INFO'}, 'AutoShade: off while a Subdivision Surface is on')
            return {'CANCELLED'}
        reasons = needs(obj)
        if not reasons and not self.force:
            self.report({'INFO'}, 'AutoShade: already up to date (Ctrl+click: redo anyway)')
            return {'CANCELLED'}   # (no undo step for nothing done)
        _BUSY[0] = True
        try:
            tw = twin_of(obj)
            # Ctrl+click (force) resyncs the twin to the current mesh even when stashed, so a bevel added in
            # Edit Mode after Apply has a matching reference (Ryuu, 2026-11-15). The pre-cut smooth-carve memory is
            # lost on this mesh from then on — the cost of being able to edit new geometry on it.
            if (tw is not None and obj.mode != 'EDIT'
                    and (self.force
                         or (not is_stashed(obj) and "its twin's mesh was behind the mesh" in reasons))):
                _own_mesh(obj, tw)
                if is_stashed(obj):
                    # (the mesh is the kept surface now: every face on it, the baseline taken again)
                    _write_sides(obj.data, np.full(len(obj.data.polygons), _ON, np.int32))
                    obj[_REBASE_KEY] = 1
            ok = enable(obj, force=self.force)
            if ok:
                obj.modifiers[APPLY].show_viewport = True
                _set_by_hand(obj)   # (on by its own from now on, as Shift+Q's toggle sets it)
        finally:
            _BUSY[0] = False
        if not ok:
            self.report({'WARNING'}, 'AutoShade: this mesh cannot take it')
            return {'CANCELLED'}
        settle()   # (every part waiting for a MeshWorks tool, with it)
        self.report({'INFO'}, 'AutoShade: shading redone')
        return {'FINISHED'}


class MESHWORKS_OT_autoshade_toggle(bpy.types.Operator):
    '''Cuts keep the surface's smooth shading.\n𝗖𝗹𝗶𝗰𝗸: on / off for the selected parts and new ones'''
    # Shift+Q's Bool AutoShade, blue / grey as shown_on (Ryuu, 2026-11-04: "when you select an object, there's going to
    # be either grayed out or blue. If it's blue, means enabled"; 2026-11-21: "if you're going to turn it on and off on
    # one object selected, the other ones should not be affected")
    bl_idname = 'meshworks.autoshade_toggle'
    bl_label = 'Bool AutoShade'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        on = not shown_on(context)
        n = switch_parts(list(getattr(context, 'selected_objects', None) or ()), on)
        settle()   # (every part waiting for a MeshWorks tool, with it)
        word = 'on' if on else 'off'
        self.report({'INFO'}, F'Bool AutoShade {word}: {n} part{"" if n == 1 else "s"} and new ones' if n
                    else F'Bool AutoShade {word} for new parts')
        return {'FINISHED'}


@bpy.app.handlers.persistent
def _states_on_load(*_args):
    '''A file opened: each of its parts from before per-object states its own from its step (_note_states); the new
       parts' noted on its scenes as the preferences have it (what a file saved doesn't count: every file shows
       those).'''
    _OLD[0] = None
    _NOT_PARTS.clear()
    _SHADED.clear()
    _PENDING.clear()
    _HELD.clear()
    _COPIED.clear()
    _SYNCED.clear()
    _ANIM_PARTS.clear()
    _edit_free_all()   # (what Edit Mode found in the file before: none of it this one's)
    _PEND_SCAN[0] = True
    _NEW_MARK[0] = os.urandom(8).hex()   # (its undo history starts here: no copy noted before is read back)
    try:
        _old_edit_copies()   # (a file saved in Edit Mode by 0.4.5 / 0.4.6)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade Edit Mode copies on load skipped: {e}')
    try:
        _note_states()
        _note_new_parts(new_parts_on())
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade states skipped: {e}')
    return None


def _wants_tool(o):
    '''o's AutoShade needs something only a MeshWorks tool may make (_settle_on_load): its mark, a step from an older
       MeshWorks (its group, its twin set up the old way, the tag step), one with no twin of its own, one switched off,
       one taken off for a Subdivision Surface, a twin left with no step.'''
    if o.get(_PEND_KEY) or o.get(_ADOPT_KEY):
        return True
    am = o.modifiers.get(APPLY)
    if am is None:
        return bool((o.get(_SUBD_KEY) and own_on(o)) or (_ptr(o) is not None and not is_stashed(o)))
    if own_on(o) is False or o.modifiers.get(STORE) is not None:
        return True
    tw = twin_of(o)
    if tw is None or tw.data is None or tw.data == o.data or not _fitted(o, tw) or tw.users_collection:
        return True
    return (_group_state(o, tw, am.node_group) not in ('ok', 'marker') or _anim_behind(o, tw)
            or _base_off(o, am.node_group) or (o.get(_BT_KEY) is not None and not _wants_base(o)))


@bpy.app.handlers.persistent
def _settle_on_load(*_args):
    '''A file opened — before its first undo step, the one place a handler may make blocks (what the timer may do):
       each part needing a MeshWorks tool's work settled now (_wants_tool), so nothing waits for one.'''
    try:
        _PEND_SCAN[0] = False
        todo = [o.name for o in bpy.data.objects
                if o.type == 'MESH' and o.library is None and not is_twin(o) and _wants_tool(o)]
        if todo:
            settle(todo)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade on load skipped: {e}')
    return None


@bpy.app.handlers.persistent
def _new_parts_undone(*_args):
    '''Ctrl+Z / Ctrl+Shift+Z: Bool AutoShade for new parts as the step gone to had it (_NEW_KEY), when that's not as
       last noted (the step is the other side of a Shift+Q click) — 2026-11-21: kept in the preferences only, Ctrl+Z of
       a click took back the parts it set and left new parts as clicked. A step with none noted since this file opened
       or MeshWorks was turned on is from before the turn-on: its parts given their own again, as then.'''
    for uid, was in list(_SHADED.items()):
        _SHADED[uid] = was[:4] + (True,)   # (each kept surface as the step gone to has it: _take_shading)
    try:
        v = _noted_new_parts()
        if v is None:
            _OLD[0] = _UNREAD   # (2026-11-21: Ctrl+Z of the first click after a turn-on took the old parts' own noted then; the look after it gave them the new parts' on)
            _old_noted()
        elif _NEW_SEEN[0] is not None and v != _NEW_SEEN[0]:
            set_new_parts(v)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade for new parts after an undo skipped: {e}')
    # (the parts waiting as the step gone to has them: their marks read again at the next tool; the twins' meshes and
    # stacks as it has them, read again — memfile undo keeps a twin the same in both steps as the timer left it)
    _PENDING.clear()
    _HELD.clear()
    _COPIED.clear()
    _SYNCED.clear()
    _PEND_SCAN[0] = True
    return None


@bpy.app.handlers.persistent
def _mark_old(*_args):
    '''A file opened (or MeshWorks turned on with one open): a surface kept before the sides were (no side marks) gets
       them now. Nothing may look at the object before its first Edit Mode visit (no update reaches it after a load):
       straight in, every vert of an applied cut moved, the graft had no marks to tell its walls by (2026-11-19: Ryuu's
       Cube, kept by 0.4.0, opened and straight into Edit Mode, the whole notch moved 1 cm — its 4 walls went into the
       kept surface). A file saved in Edit Mode too: as it opens its mesh isn't in Edit Mode yet (the marks go into the
       one Edit Mode makes from it), what was changed there since the last look left for the graft (_mark_sides' late).
       MeshWorks turned on with an object in Edit Mode: that one at its first look out of it.'''
    try:
        _old_noted()   # (MeshWorks turned on with the file open: its parts' own Bool AutoShade from their steps)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade states skipped: {e}')
    try:
        _old_edit_copies(remove=False)   # (MeshWorks turned on in a session, 0.4.5 / 0.4.6's copy still on a part)
    except Exception as e:
        print(F'MeshWorks: Bool AutoShade Edit Mode copies skipped: {e}')
    for obj in list(bpy.data.objects):
        try:
            if (obj.type != 'MESH' or obj.library is not None or obj.data is None or obj.data.library is not None
                    or obj.data.is_editmode or not (is_on(obj) or _hushed(obj)) or not is_stashed(obj)):
                continue
            tw = twin_of(obj)
            if tw is None or tw.data is None or tw.data == obj.data:
                continue
            if _side_marks(obj.data) is None:
                _mark_sides(obj, tw, late=_get_snap(obj))
            # (its faces shaded flat / smooth taken into its kept surface, its shading noted for the first visit's
            # Tab out to tell a change by — 2026-11-25: a part shaded with a MeshWorks from before stayed so till its
            # mesh changed; a face shaded flat / smooth in the first visit after a file opened or MeshWorks was turned
            # on never reached it)
            _take_shading(obj, tw, search=False)
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade side marks on {obj.name} skipped: {e}')
    if not bpy.app.timers.is_registered(_note_frames):
        bpy.app.timers.register(_note_frames, first_interval=0.0)
    return None


def _note_frames():
    '''Once the file is read (as it opens its matrices aren't yet: the identity in load_post): a kept surface with no
       frame noted (a file from before it) has its matrix noted, so Blender's own Apply Scale or Set Origin as the
       first thing done to it is caught too (_frame_moved).'''
    for obj in list(bpy.data.objects):
        try:
            if (obj.type == 'MESH' and obj.library is None and _FRAME_KEY not in obj and _snapped(obj)
                    and is_stashed(obj) and (is_on(obj) or obj.get(_SUBD_KEY) or _hushed(obj))):
                _note_frame(obj)
        except Exception as e:
            print(F'MeshWorks: Bool AutoShade frame on {obj.name} skipped: {e}')
    return None


def register():
    bpy.utils.register_class(MESHWORKS_OT_bool_reshade)
    bpy.utils.register_class(MESHWORKS_OT_autoshade_toggle)
    _NEW_MARK[0] = os.urandom(8).hex()   # (the steps from before it was turned on: not read back)
    _OLD[0] = _UNREAD   # (read and given their own at the first look or _mark_old's timer: register can't read)
    if _states_on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_states_on_load)
    if _mark_old not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_mark_old)
    if _settle_on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_settle_on_load)
    _PENDING.clear()
    _PEND_SCAN[0] = True   # (MeshWorks turned on with a file open: its marks read at the first tool)
    for hs in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _new_parts_undone not in hs:
            hs.append(_new_parts_undone)
    bpy.app.timers.register(_mark_old, first_interval=0.5)   # (the file open when MeshWorks is turned on)


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if bpy.app.timers.is_registered(_mark_old):
        bpy.app.timers.unregister(_mark_old)
    if bpy.app.timers.is_registered(_note_frames):
        bpy.app.timers.unregister(_note_frames)
    while _mark_old in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_mark_old)
    while _states_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_states_on_load)
    while _settle_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_settle_on_load)
    _SHADED.clear()
    _PENDING.clear()
    _HELD.clear()
    _COPIED.clear()
    _SYNCED.clear()
    _ANIM_PARTS.clear()
    _edit_free_all()
    _UPKEEP[0] = False
    del _AFTER_SETTLE[:]
    for hs in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        while _new_parts_undone in hs:
            hs.remove(_new_parts_undone)
    _OLD[0] = None
    _NEW_SEEN[0] = None
    _NOT_PARTS.clear()
    _QUEUE.clear()
    _MOVED.clear()
    _MESHES.clear()
    _EDIT_SEEN.clear()
    _TREE['key'] = _TREE['tree'] = None
    for cls in (MESHWORKS_OT_autoshade_toggle, MESHWORKS_OT_bool_reshade):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
