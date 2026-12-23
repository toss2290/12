'''CableWorks: a cable between two faces (Ryuu, 2026-11-04: "click on one face, another face, and you run it").

Q menu > Cable, or Alt + C (Object Mode). Click a face, then a second one: the cable runs between them, leaving each face
along its normal. While the mouse is over a face its Bool Snap dots show (Ctrl + Scroll: their density) and an end lands
on the nearest one, or where you click ("you can choose where you want to run the cable from, or you can just do it
manually"). Then (all under the left hand: "S D X C, because T is far"):
  S  thickness ("scale it with S")
  D  displacement: how far the cable comes out of each face before it bends ("change the displacement with D");
     dropped, the stiff part: how far each end comes out straight before it hangs ("what's the length of the stiff
     part? ... what if I want to make them shorter")
  C  gravity: the cable drops and drapes over the model, live ("drop it down ... and simulate"), the mouse straight on
     its tension; again, it comes back up ("C could be for gravity, for collapsing, and X could be for tension")
  X  tension on a dropped cable: the mouse left / right how much it droops, right tighter ("semi-stiff, and it's sort
     of drooping, but not really"), the wheel how long the stiff parts are ("moving mouse left to right could adjust
     basically the droopiness, but scrolling mouse up and down could basically adjust the how long are the stiff
     parts"); on a cable not dropped yet it drops it first
A value key starts it: the mouse drags it (Shift slower, Ctrl rounds it), the wheel steps it; a click or the key again
sets it, a right-click puts it back. Then a click on a face starts the next cable there, Space or Enter is done, and a
right-click takes the cable back. Each cable is its own undo step. Q > Cable (or Alt + C) on a selected cable adjusts it.
A cable is parented to what its ends are on (Ryuu, 2026-11-05: "by default, I would like this to be parented to the
objects I'm slapping them onto"): move one of those objects and that end goes with it, the cable shaped again between
its ends, a dropped one hanging again; W parents / unparents it.

The cable is a Bezier curve, an object of its own with its origin halfway, carrying the MW Cable geometry nodes (the
profile swept along it). Studied Cablerator 1.6.0 for the ideas: none of its code is here.'''
import math
import time

import bpy
import numpy as np
from bpy import props, types
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from . import qui as _qui

GROUP = 'MW Cable'
TAG = 'mw_cable_version'
VERSION = 14  # 2: the profiles (Ctrl + Scroll); 3: the flat ones thin, tape-like, Ribbon a PC ribbon cable; 4: caps on
#               both ends, the tape thinner still; 5: a model of yours as the cap (its own scale on, its bottom on the
#               face, Cap Base); 6: each end's roll (Roll A / B: square to its face); 7: Cap Flip, the array (Part ...);
#               8: Part Spread; 9: a second array (Part 2 ...); 10: Part Span (E with the mouse); 11: caps and arrays
#               objects of their own (here: the arrays' copies as frames only); 12: an array's row held between the
#               caps (2026-12-01: slid past one, every copy went); 13: each array's part turned a quarter at a time
#               (Part Turn / Part 2 Turn: Y in A's strip), its length on the cable the turned one; 14: the subdivision a
#               modifier of its own (MW Subdivision), the end rims creased for it (crease_edge)
MOD = 'MW Cable'

# The profiles Ctrl + Scroll steps through (Ryuu, 2026-11-04, from his pictures: "reg cable"; "flat"; round wires side by
# side; "flat and one round"; "flat and one round through the middle"; "one multi bunch"; "6 would do"; then: "make it
# much thinner and create kind of like a tape"; the ribbon "like a lot of small cables connected with one ribbon PC
# cable"). Each is drawn 2 across its widest (radius 1): Radius scales it — a round one's thickness, a flat one's width.
PROFILES = ('Round', 'Tape', 'Ribbon', 'Tape + Wire', 'Tape + Core', 'Bundle')
_FLAT = {1, 2, 3, 4}     # S is their width (the HUD says so), and they collide by their thin side
_TAPE = 0.025            # a tape's half thickness, for a tape 2 wide (a fortieth of its width: Ryuu, 2026-11-04, a
#                          twelfth "looks like a handle made of rubber. Cables are really fucking flat")

_SNAP_PX = 14.0          # an end snaps to a dot this near the mouse (screen px, x the UI scale)
_ANCHOR_PX = 16.0        # a press this near a cable's end grabs it
_ARC_RES = 20            # the plain cable's resolution (one Bezier span)
_ROPE_RES = 3            # a dropped cable's, per span
_TICK = 1.0 / 60.0       # the gravity timer
_MULTI_MAX = 6           # M: cables in a bundle, at most (Ryuu, 2026-11-10: "maximum should be like 10"; 11-11, the
#                          layouts: "five is going to be more than enough. Maybe go to ... six")
_MULTI_GAP = 1.1         # M: centre to centre, x the wider of the cable and its caps (a tenth of that between them)
_BUNDLE_KEY = 'mw_cable_bundle'   # on a bundle's cable: {'n', 'gap', 'd' (centre to centre), 'sibs': {'1': copy, ...}}
# M's copies take these of the cable's own properties (its modifier's inputs too, each end's roll in the copy's own
# axes: _sib_roll)
_SIB_PROPS = ('mw_cable_r', 'mw_cable_p', 'mw_cable_d', 'mw_cable_lead', 'mw_cable_g', 'mw_cable_slack',
              'mw_cable_roll_a', 'mw_cable_roll_b')
# the stiff parts on the wheel (X): a notch longer / shorter, Shift finer. Was 1.15 / 1.03 (Ryuu, 2026-11-04: "the
# increments are a bit smaller, so I can dial in a bit more")
_LEAD_STEP = 1.07
_LEAD_STEP_FINE = 1.02


# ─── the MW Cable node group ─────────────────────────────────────────────────

# (name, socket type, default, min, max): the group's inputs in order. A file's older build keeps the ones it has (their
# identifiers, so every cable keeps its values) and gets the new ones
_SOCKETS = (
    ('Radius', 'NodeSocketFloat', 0.01, 0.0, None),
    ('Profile', 'NodeSocketInt', 0, 0, len(PROFILES) - 1),
    ('Resolution', 'NodeSocketInt', 16, 3, 256),
    ('Wires', 'NodeSocketInt', 10, 2, 64),       # Ribbon: how many tiny wires side by side
    ('Cap', 'NodeSocketObject', None, None, None),        # the cap on both ends (C), none when empty
    ('Cap Scale', 'NodeSocketFloat', 1.0, 0.05, 20.0),   # its size, over the cable's (caps are made round a radius 1)
    # a model of yours as the cap: 1 / the cable's radius when it went on, so it shows as big as you made it (and S then
    # grows it with the cable); the library's caps: 1. Not shown on the modifier
    ('Cap Base', 'NodeSocketFloat', 1.0, 0.0, None),
    # the caps turned end for end (F while the caps strip is up; Ryuu, 2026-11-04: "these caps should be the other way
    # round so add f to flip the caps ... back to front")
    ('Cap Flip', 'NodeSocketBool', False, None, None),
    # the array (A): Part Count copies of Part along the cable, rigid (each its own shape: Ryuu's pick, "Rigid copies
    # first"), each centred on the cable's line, Part Spacing of their own lengths apart, the row's middle Part Slide of
    # the way along; Part Base as Cap Base (a model of yours), not shown on the modifier
    ('Part', 'NodeSocketObject', None, None, None),
    ('Part Count', 'NodeSocketInt', 0, 0, 1000),
    ('Part Spacing', 'NodeSocketFloat', 1.0, 0.05, 100.0),
    ('Part Slide', 'NodeSocketFloat', 0.5, -1.0, 2.0),
    # spread evenly over the whole cable between the caps, each in the middle of its share, not a row (E; Ryuu,
    # 2026-11-04: "Sometimes I want like maybe 2 or 3 elements on the whole cable ... an option to space that array")
    ('Part Spread', 'NodeSocketBool', False, None, None),
    # spread (E with the mouse): 0 end to end ... 1 evenly over the whole cable between the caps, round the row's
    # middle (Ryuu, 2026-11-04: "bring these elements closer together, tighter ... move them towards one another")
    ('Part Span', 'NodeSocketFloat', 1.0, 0.0, 1.0),
    ('Part Scale', 'NodeSocketFloat', 1.0, 0.05, 20.0),
    ('Part Base', 'NodeSocketFloat', 1.0, 0.0, None),
    # the part turned in its own mesh, a quarter turn a press (Y in A's strip; Ryuu, 2026-12-03: "X / Y / Z turns the
    # element 90 degrees about that axis, in its mesh"): XYZ Euler radians, read here for its length on the cable (the
    # array's object holds the turned mesh: _turned). Not shown on the modifier
    ('Part Turn', 'NodeSocketVector', (0.0, 0.0, 0.0), None, None),
    # a second array on the same cable (Shift + A; Ryuu, 2026-11-04: "also add A for secondary array"), as the first
    ('Part 2', 'NodeSocketObject', None, None, None),
    ('Part 2 Count', 'NodeSocketInt', 0, 0, 1000),
    ('Part 2 Spacing', 'NodeSocketFloat', 1.0, 0.05, 100.0),
    ('Part 2 Slide', 'NodeSocketFloat', 0.5, -1.0, 2.0),
    ('Part 2 Spread', 'NodeSocketBool', False, None, None),
    ('Part 2 Span', 'NodeSocketFloat', 1.0, 0.0, 1.0),
    ('Part 2 Scale', 'NodeSocketFloat', 1.0, 0.05, 20.0),
    ('Part 2 Base', 'NodeSocketFloat', 1.0, 0.0, None),
    ('Part 2 Turn', 'NodeSocketVector', (0.0, 0.0, 0.0), None, None),
    # each end's roll: the way a flat cable's width (and a cap's X) lies there, in the cable's space, set by the tool
    # from the face's edges (_end_roll); zero: the curve's own, which turns as the cable's shape does (Ryuu,
    # 2026-11-04: his Flat Plug spinning on the cube as he moved its end). Not shown on the modifier
    ('Roll A', 'NodeSocketVector', (0.0, 0.0, 0.0), None, None),
    ('Roll B', 'NodeSocketVector', (0.0, 0.0, 0.0), None, None),
    ('Subdivisions', 'NodeSocketInt', 0, 0, 4),          # 1 / 2 / 3
    ('Fill Caps', 'NodeSocketBool', False, None, None),  # the ends filled (F); hollow by default
    ('Shade Smooth', 'NodeSocketBool', True, None, None),
)


def _iface(ng):
    '''The group's inputs as _SOCKETS has them; [(name, default)] of the ones it had to add.'''
    it = ng.interface
    fresh = []
    have = {(i.name, i.in_out): i for i in it.items_tree if getattr(i, 'item_type', 'SOCKET') == 'SOCKET'}
    want = [('Geometry', 'OUTPUT', 'NodeSocketGeometry', None, None, None),
            ('Geometry', 'INPUT', 'NodeSocketGeometry', None, None, None)]
    want += [(n, 'INPUT', t, d, lo, hi) for n, t, d, lo, hi in _SOCKETS]
    names = {(n, io) for n, io, *_r in want}
    for key, s in list(have.items()):
        if key not in names:
            it.remove(s)   # an input an older build had and this one doesn't (2's Width)
            del have[key]
    for pos, (name, io, stype, dflt, lo, hi) in enumerate(want):
        s = have.get((name, io))
        if s is not None and s.socket_type != stype:
            it.remove(s)
            s = None
        if s is None:
            s = it.new_socket(name, in_out=io, socket_type=stype)
            if io == 'INPUT' and dflt is not None:
                fresh.append((name, dflt))
            if dflt is not None:
                s.default_value = dflt
            if lo is not None:
                s.min_value = lo
            if hi is not None:
                s.max_value = hi
            if name == 'Radius':
                try:
                    s.subtype = 'DISTANCE'
                except Exception:
                    pass
            if name in ('Cap Base', 'Part Base', 'Part 2 Base', 'Part Turn', 'Part 2 Turn', 'Roll A', 'Roll B',
                        'Subdivisions'):   # (14: MW Subdivision's; this one only an older cable's, till it's moved)
                try:
                    s.hide_in_modifier = True
                except Exception:
                    pass
        elif dflt is not None and name == 'Wires':
            s.default_value, s.max_value = dflt, hi   # (2's ribbon had 4 thick wires; a new cable starts at 10 now)
        try:
            it.move(s, pos)
        except Exception:
            pass
    return fresh


def _fresh_values(ng, fresh):
    '''An input the group just got, at its default on every cable using it: a cable's modifier gets a new input at 0,
       its type's own, not the group's default (2026-11-04: Cap Base came in at 0 on Ryuu's other cable, its caps
       shrunk to nothing). And a Cap Base of 0 from then put right (it's never meant: no caps at all).'''
    for ob in bpy.data.objects:
        for m in ob.modifiers:
            if m.type != 'NODES' or m.node_group != ng:
                continue
            ins = _inputs(m)
            if any(name not in ins for name, _d in fresh):
                m.node_group = ng   # (its inputs brought in line with the group's first)
                ins = _inputs(m)
            for name, dflt in fresh:
                if name in ins:
                    try:
                        ins[name].value = dflt
                    except Exception as e:
                        print(F'MeshWorks: {ob.name} {name} not set: {e}')
            cb = ins.get('Cap Base')
            if cb is not None and cb.value <= 0.0:
                cap = ins['Cap'].value if 'Cap' in ins else None
                r = float(ins['Radius'].value) if 'Radius' in ins else 0.0
                cb.value = 1.0 / r if _cap_model(cap) and r > 0.0 else 1.0
            ob.update_tag()   # (a value set from here isn't drawn until the cable is evaluated again)


def _profiles(T, gi):
    '''The Index Switch of the profile curves, by the Profile input. Drawn for a cable 2 high (radius 1).'''
    ng = T.ng
    circ = T.node('GeometryNodeCurvePrimitiveCircle', mode='RADIUS')
    T.put(circ.inputs['Resolution'], gi.outputs['Resolution'])
    circ.inputs['Radius'].default_value = 1.0
    C = circ.outputs['Curve']

    def join(*geos):
        j = T.node('GeometryNodeJoinGeometry')
        for g in geos:
            ng.links.new(g, j.inputs[0])
        return j.outputs[0]

    def moved(geo, x=0.0, s=None):
        '''geo scaled by s (a number or a socket) and moved x along the profile's width.'''
        tr = T.node('GeometryNodeTransform')
        T.put(tr.inputs['Geometry'], geo)
        T.put(tr.inputs['Translation'], T.xyz(x, 0.0, 0.0))
        if isinstance(s, bpy.types.NodeSocket):
            T.put(tr.inputs['Scale'], T.xyz(s, s, 1.0))
        elif s is not None:
            tr.inputs['Scale'].default_value = (s, s, 1.0)
        return tr.outputs['Geometry']

    def stadium(hw, hh):
        '''The unit circle as a flat cable's outline, hw half its width and hh half its height: each side's half
           moved out to its end (the points at the top and bottom stay in the middle of the straight sides).'''
        p = T.sep(T.position())
        x = T.math('ADD', T.math('MULTIPLY', T.math('SIGN', p[0]), T.math('SUBTRACT', hw, hh)),
                   T.math('MULTIPLY', p[0], hh))
        sp = T.node('GeometryNodeSetPosition')
        T.put(sp.inputs['Geometry'], C)
        T.put(sp.inputs['Position'], T.xyz(x, T.math('MULTIPLY', p[1], hh), 0.0))
        return sp.outputs['Geometry']

    def copies(points, inst):
        iop = T.node('GeometryNodeInstanceOnPoints')
        T.put(iop.inputs['Points'], points)
        T.put(iop.inputs['Instance'], inst)
        real = T.node('GeometryNodeRealizeInstances')
        T.put(real.inputs['Geometry'], iop.outputs['Instances'])
        return real.outputs['Geometry']

    n = gi.outputs['Wires']
    # Tape: a thin flat band
    tape = stadium(1.0, _TAPE)
    # Ribbon: a PC ribbon cable, Wires tiny round wires side by side across its width, touching (each drawn with half
    # the resolution, at least 6: there are many)
    wr = T.math('DIVIDE', 1.0, T.math('MAXIMUM', n, 1.0))
    fine = T.node('GeometryNodeCurvePrimitiveCircle', mode='RADIUS')
    T.put(fine.inputs['Resolution'], T.math('MAXIMUM', T.math('FLOOR', T.math('MULTIPLY', gi.outputs['Resolution'],
                                                                                 0.5)), 6.0))
    fine.inputs['Radius'].default_value = 1.0
    line = T.node('GeometryNodeMeshLine')
    T.put(line.inputs['Count'], n)
    T.put(line.inputs['Start Location'], T.xyz(T.math('SUBTRACT', wr, 1.0), 0.0, 0.0))
    T.put(line.inputs['Offset'], T.xyz(T.math('MULTIPLY', wr, 2.0), 0.0, 0.0))
    ribbon = copies(line.outputs['Mesh'], moved(fine.outputs['Curve'], 0.0, wr))
    # Tape + Wire: a tape with a round wire along one side, the pair 2 across
    rho = 0.22
    tape_wire = join(moved(stadium(0.76, _TAPE), -0.24), moved(C, 1.0 - rho, rho))
    # Tape + Core: a tape with a round core through its middle
    core = join(stadium(1.0, _TAPE), moved(C, 0.0, 0.25))
    # Bundle: seven wires a third as thick, one in the middle and six round it
    ring = T.node('GeometryNodeMeshCircle')
    ring.inputs['Vertices'].default_value = 6
    ring.inputs['Radius'].default_value = 2.0 / 3.0
    mid = T.node('GeometryNodePoints')
    mid.inputs['Count'].default_value = 1
    bundle = copies(join(ring.outputs['Mesh'], mid.outputs['Points']), moved(C, 0.0, 1.0 / 3.0))
    sw = T.node('GeometryNodeIndexSwitch', data_type='GEOMETRY')
    while len([s for s in sw.inputs if s.bl_idname == 'NodeSocketGeometry']) < len(PROFILES):
        sw.index_switch_items.new()
    T.put(sw.inputs[0], gi.outputs['Profile'])
    for k, geo in enumerate((C, tape, ribbon, tape_wire, core, bundle)):
        T.put(sw.inputs[1 + k], geo)
    return sw.outputs[0]


def build(ng=None):
    '''MW Cable: the curve swept with the picked profile (Radius x each point's own radius), its ends filled, smooth
       with the cap rims kept sharp; a Bundle twists along it. Built into ng's place when given (its modifiers and
       their values stay on it).'''
    from .corners import _T
    if ng is None:
        ng = bpy.data.node_groups.new(GROUP, 'GeometryNodeTree')
    fresh = _iface(ng)
    ng.nodes.clear()
    T = _T(ng)
    gi = T.node('NodeGroupInput')
    go = T.node('NodeGroupOutput')
    rad = T.node('GeometryNodeInputRadius')
    # each end's roll (Roll A / B): the tilt turning the curve's own normal there onto it — or a half turn less where
    # that's nearer (a flat cable looks the same turned over) — blended along the cable; none where it's zero
    tan0 = T.node('GeometryNodeInputTangent').outputs[0]
    nor0 = T.node('GeometryNodeInputNormal').outputs[0]

    def half(a):
        '''Angle a less whole half turns: within a quarter turn of 0.'''
        return T.math('SUBTRACT', a, T.math('MULTIPLY', math.pi, T.math('ROUND', T.math('DIVIDE', a, math.pi))))

    def roll_to(w):
        wp = T.vmath('SUBTRACT', w, T.vmath('SCALE', tan0, scale=T.vmath('DOT_PRODUCT', w, tan0)))
        return half(T.math('ARCTAN2', T.vmath('DOT_PRODUCT', T.vmath('CROSS_PRODUCT', nor0, wp), tan0),
                           T.vmath('DOT_PRODUCT', nor0, wp)))

    def at_index(value, index):
        nd = T.node('GeometryNodeFieldAtIndex', data_type='FLOAT', domain='POINT')
        T.put(next(s_ for s_ in nd.inputs if s_.name == 'Value' and s_.enabled), value)
        T.put(nd.inputs['Index'], index)
        return next(s_ for s_ in nd.outputs if s_.name == 'Value' and s_.enabled)

    cnt = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
    T.put(cnt.inputs['Geometry'], gi.outputs['Geometry'])
    a0 = at_index(roll_to(gi.outputs['Roll A']), 0)
    b0 = at_index(roll_to(gi.outputs['Roll B']), T.imath('SUBTRACT', cnt.outputs['Point Count'], 1))
    b1 = T.math('ADD', a0, half(T.math('SUBTRACT', b0, a0)))
    fac = T.node('GeometryNodeSplineParameter').outputs['Factor']
    tl0 = T.node('GeometryNodeInputCurveTilt')
    roll = T.node('GeometryNodeSetCurveTilt')
    T.put(roll.inputs['Curve'], gi.outputs['Geometry'])
    T.put(roll.inputs['Tilt'], T.math('ADD', tl0.outputs['Tilt'],
                                      T.math('ADD', a0, T.math('MULTIPLY', T.math('SUBTRACT', b1, a0), fac))))
    # a Bundle's wires wind round each other: a turn every 30 of its radii
    sp = T.node('GeometryNodeSplineParameter')
    tl = T.node('GeometryNodeInputCurveTilt')
    turn = T.math('DIVIDE', 2.0 * math.pi / 30.0, T.math('MAXIMUM', gi.outputs['Radius'], 1e-9))
    tilt = T.node('GeometryNodeSetCurveTilt')
    T.put(tilt.inputs['Curve'], roll.outputs['Curve'])
    T.put(tilt.inputs['Selection'], T.cmp('EQUAL', gi.outputs['Profile'], 5, dtype='INT'))
    T.put(tilt.inputs['Tilt'], T.math('ADD', tl.outputs['Tilt'], T.math('MULTIPLY', sp.outputs['Length'], turn)))
    c2m = T.node('GeometryNodeCurveToMesh')
    T.put(c2m.inputs['Curve'], tilt.outputs['Curve'])
    T.put(c2m.inputs['Profile Curve'], _profiles(T, gi))
    T.put(c2m.inputs['Scale'], T.math('MULTIPLY', gi.outputs['Radius'], rad.outputs[0]))
    T.put(c2m.inputs['Fill Caps'], gi.outputs['Fill Caps'])
    # a filled end inset (its fill an n-gon: the tube's faces are quads), so a subdivision keeps it flat (Ryuu,
    # 2026-11-04: "if you add caps, you need to insert them. So when you add subdivision, they will not collapse")
    fn = T.node('GeometryNodeInputMeshFaceNeighbors')
    ext = T.node('GeometryNodeExtrudeMesh', mode='FACES')
    T.put(ext.inputs['Mesh'], c2m.outputs['Mesh'])
    T.put(ext.inputs['Selection'], T.cmp('GREATER_THAN', fn.outputs['Vertex Count'], 4, dtype='INT'))
    ext.inputs['Offset Scale'].default_value = 0.0
    shrink = T.node('GeometryNodeScaleElements', domain='FACE')
    T.put(shrink.inputs['Geometry'], ext.outputs['Mesh'])
    T.put(shrink.inputs['Selection'], ext.outputs['Top'])
    shrink.inputs['Scale'].default_value = 0.8
    # the subdivision (1 / 2 / 3) is a modifier of its own now (MW Subdivision, 14; Ryuu, 2026-12-08: "a subdivision
    # modifier ... just turned off"): the rims where an end meets the tube creased for it (crease_edge), so the end
    # can't round into a cork. The node below only for a cable from before 14 whose Subdivisions isn't moved yet
    ang0 = T.node('GeometryNodeInputMeshEdgeAngle')
    crease = T.switch('FLOAT', T.cmp('GREATER_THAN', ang0.outputs['Unsigned Angle'], math.radians(40.0)), 0.0, 1.0)
    keep = T.node('GeometryNodeStoreNamedAttribute', data_type='FLOAT', domain='EDGE')
    T.put(keep.inputs['Geometry'], shrink.outputs['Geometry'])
    keep.inputs['Name'].default_value = 'crease_edge'
    T.put(next(s_ for s_ in keep.inputs if s_.name == 'Value' and s_.enabled), crease)
    sub = T.node('GeometryNodeSubdivisionSurface')
    T.put(sub.inputs['Mesh'], keep.outputs['Geometry'])
    T.put(sub.inputs['Level'], gi.outputs['Subdivisions'])
    T.put(sub.inputs['Edge Crease'], crease)
    sm = T.node('GeometryNodeSetShadeSmooth', domain='FACE')
    T.put(sm.inputs['Mesh'], sub.outputs['Mesh'])
    T.put(sm.inputs['Shade Smooth'], gi.outputs['Shade Smooth'])
    # the rim where an end's fill meets the tube stays sharp (a smooth one shades the end disc dark)
    ang = T.node('GeometryNodeInputMeshEdgeAngle')
    sharp = T.node('GeometryNodeSetShadeSmooth', domain='EDGE')
    T.put(sharp.inputs['Mesh'], sm.outputs['Mesh'])
    T.put(sharp.inputs['Selection'], T.cmp('GREATER_THAN', ang.outputs['Unsigned Angle'], math.radians(40.0)))
    sharp.inputs['Shade Smooth'].default_value = False
    # the caps (C) are objects of their own now, placed on the ends by the tool (_parts_place: each its own mesh and
    # material; Ryuu, 2026-11-07: "some people may want to put different mat on the cable, different mat on the
    # connectors, and different mat on the arrays"). Only their height is read here: the arrays keep out of it. The
    # cap with its own scale on (a model of yours), measured on a real copy
    curve = tilt.outputs['Curve']
    real = T.node('GeometryNodeObjectInfo', transform_space='ORIGINAL')
    T.put(real.inputs['Object'], gi.outputs['Cap'])
    real.inputs['As Instance'].default_value = False
    scaled = T.node('GeometryNodeTransform')
    T.put(scaled.inputs['Geometry'], real.outputs['Geometry'])
    T.put(scaled.inputs['Scale'], real.outputs['Scale'])
    bb = T.node('GeometryNodeBoundBox')
    T.put(bb.inputs['Geometry'], scaled.outputs['Geometry'])
    zmin, zmax = T.sep(bb.outputs['Min'])[2], T.sep(bb.outputs['Max'])[2]
    # the arrays (A: Part ...; Shift + A: Part 2 ...): Count copies of the part along the cable, each its own shape,
    # centred on its line, +Z along it, X along its normal (the roll the tube has), Spacing of their own lengths apart,
    # the row's middle Slide of the way along (or Spread: each in the middle of its share); only where a whole copy fits
    # between the caps (none inside a cap's straight run). Each array is an object of its own: here only where its
    # copies go, as instances of nothing (drawn nowhere) tagged mw_arr 1 / 2, which that object's MW Cable Array copies
    # its own part onto
    clen = T.node('GeometryNodeCurveLength')
    T.put(clen.inputs['Curve'], curve)
    L = clen.outputs['Length']
    caph = T.math('MULTIPLY', T.math('SUBTRACT', zmax, zmin),
                  T.math('MULTIPLY', T.math('MULTIPLY', gi.outputs['Radius'], gi.outputs['Cap Scale']),
                         gi.outputs['Cap Base']))   # a cap's height on the cable (0 without one)

    def array(P, which):
        def g(what):
            return gi.outputs[P if what is None else P + ' ' + what]
        preal = T.node('GeometryNodeObjectInfo', transform_space='ORIGINAL')
        T.put(preal.inputs['Object'], g(None))
        preal.inputs['As Instance'].default_value = False
        pscaled = T.node('GeometryNodeTransform')
        T.put(pscaled.inputs['Geometry'], preal.outputs['Geometry'])
        T.put(pscaled.inputs['Scale'], preal.outputs['Scale'])
        # (turned as the array's object holds it: Y in A's strip, a quarter turn a press — its length the turned one)
        e2r = T.node('FunctionNodeEulerToRotation')
        T.put(e2r.inputs['Euler'], g('Turn'))
        pturned = T.node('GeometryNodeTransform')
        T.put(pturned.inputs['Geometry'], pscaled.outputs['Geometry'])
        T.put(pturned.inputs['Rotation'], e2r.outputs['Rotation'])
        pbb = T.node('GeometryNodeBoundBox')
        T.put(pbb.inputs['Geometry'], pturned.outputs['Geometry'])
        pz0, pz1 = T.sep(pbb.outputs['Min'])[2], T.sep(pbb.outputs['Max'])[2]
        pk = T.math('MULTIPLY', T.math('MULTIPLY', gi.outputs['Radius'], g('Scale')), g('Base'))
        plen = T.math('MULTIPLY', T.math('SUBTRACT', pz1, pz0), pk)   # a copy's length on the cable
        step = T.math('MULTIPLY', plen, g('Spacing'))
        n = g('Count')
        pts = T.node('GeometryNodePoints')
        T.put(pts.inputs['Count'], n)
        idx = T.index()

        def between_caps(half):
            '''The row's middle, Slide of the way along, held where the whole row (half its length each way) stays
               between the caps; the cable's middle where it's longer than the room (Ryuu, 2026-12-01: "even if I click
               on one of them, it doesn't really create an array" — the mouse had slid the row past a cap, where every
               copy went; it stops at the caps now). A hair inside, so the end copies pass fits below.'''
            hair = T.math('MULTIPLY', L, 1e-5)
            lo = T.math('ADD', T.math('ADD', caph, half), hair)
            hi = T.math('SUBTRACT', L, T.math('ADD', T.math('ADD', caph, half), hair))
            mid = T.math('MAXIMUM', lo, T.math('MINIMUM', T.math('MULTIPLY', g('Slide'), L), hi))
            return T.switch('FLOAT', T.cmp('GREATER_THAN', lo, hi), mid, T.math('MULTIPLY', L, 0.5))
        rhalf = T.math('MULTIPLY', T.math('ADD', T.math('MULTIPLY', T.math('SUBTRACT', n, 1.0), step), plen), 0.5)
        row = T.math('ADD', between_caps(rhalf),
                     T.math('MULTIPLY', T.math('SUBTRACT', idx, T.math('MULTIPLY', T.math('SUBTRACT', n, 1.0), 0.5)),
                            step))
        # (spread: each copy's share of the cable from its own length, end to end, at Span 0, to an even share of the
        # whole cable between the caps at 1; round the row's middle, Slide of the way along, held as the row is)
        full = T.math('DIVIDE', T.math('SUBTRACT', L, T.math('MULTIPLY', caph, 2.0)), T.math('MAXIMUM', n, 1.0))
        share = T.math('ADD', plen, T.math('MULTIPLY', g('Span'), T.math('SUBTRACT', full, plen)))
        even = T.math('ADD', between_caps(T.math('MULTIPLY', T.math('MULTIPLY', n, share), 0.5)),
                      T.math('MULTIPLY', T.math('SUBTRACT', T.math('ADD', idx, 0.5), T.math('MULTIPLY', n, 0.5)), share))
        s_ = T.switch('FLOAT', g('Spread'), row, even)
        samp = T.node('GeometryNodeSampleCurve', mode='LENGTH')
        T.put(samp.inputs['Curves'], curve)
        T.put(samp.inputs['Length'], s_)
        setp = T.node('GeometryNodeSetPosition')
        T.put(setp.inputs['Geometry'], pts.outputs['Points'])
        T.put(setp.inputs['Position'], samp.outputs['Position'])
        held = T.store(T.store(setp.outputs['Geometry'], 'mw_part_t', samp.outputs['Tangent'], 'FLOAT_VECTOR',
                               'POINT'), 'mw_part_n', samp.outputs['Normal'], 'FLOAT_VECTOR', 'POINT')
        half = T.math('MULTIPLY', plen, 0.5)
        fits = T.b_and(T.cmp('GREATER_EQUAL', T.math('SUBTRACT', s_, half), caph),
                       T.cmp('LESS_EQUAL', T.math('ADD', s_, half), T.math('SUBTRACT', L, caph)))
        kept = T.geo('GeometryNodeDeleteGeometry', held, sel=T.b_not(fits), domain='POINT')
        prot = T.node('FunctionNodeAxesToRotation', primary_axis='Z', secondary_axis='X')
        T.put(prot.inputs['Primary Axis'], T.attr('mw_part_t', 'FLOAT_VECTOR'))
        T.put(prot.inputs['Secondary Axis'], T.attr('mw_part_n', 'FLOAT_VECTOR'))
        # (nothing to instance: where the copies go, and no more; their size is in the array object's own mesh, so its
        # scale stays 1 and an Apply Scale leaves it be)
        frames = T.node('GeometryNodeInstanceOnPoints')
        T.put(frames.inputs['Points'], kept.outputs['Geometry'])
        T.put(frames.inputs['Rotation'], prot.outputs['Rotation'])
        return T.store(frames.outputs['Instances'], 'mw_arr', which, 'INT', 'INSTANCE')

    join = T.node('GeometryNodeJoinGeometry')
    ng.links.new(sharp.outputs['Mesh'], join.inputs[0])
    ng.links.new(array('Part', 1), join.inputs[0])
    ng.links.new(array('Part 2', 2), join.inputs[0])
    T.put(go.inputs['Geometry'], join.outputs[0])
    ng[TAG] = VERSION
    _fresh_values(ng, fresh)
    return ng


ARRAY_GROUP = 'MW Cable Array'
ARRAY_TAG = 'mw_cable_array_version'
ARRAY_VERSION = 1


def build_array(ng=None):
    '''MW Cable Array, on an array's own object: its own mesh (one part) copied onto the cable's frames for it (the
       instances MW Cable leaves tagged mw_arr = Which), each copy exactly as the cable places it. Read relative to the
       object, so its own mesh can sit where the first copy is (_base_fix) and Tab edits a real copy, the rest after it
       (Ryuu, 2026-11-07: "you can also select the cups and arrays separately, and you can just go to edit mode").'''
    from .corners import _T
    if ng is None:
        ng = bpy.data.node_groups.new(ARRAY_GROUP, 'GeometryNodeTree')
    it = ng.interface
    it.clear()
    it.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    it.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    it.new_socket('Cable', in_out='INPUT', socket_type='NodeSocketObject')
    s = it.new_socket('Which', in_out='INPUT', socket_type='NodeSocketInt')
    s.default_value, s.min_value, s.max_value = 1, 1, 2
    try:
        s.hide_in_modifier = True   # (which of the cable's two arrays: the tool's business)
    except Exception:
        pass
    ng.nodes.clear()
    T = _T(ng)
    gi = T.node('NodeGroupInput')
    go = T.node('NodeGroupOutput')
    info = T.node('GeometryNodeObjectInfo', transform_space='RELATIVE')
    T.put(info.inputs['Object'], gi.outputs['Cable'])
    info.inputs['As Instance'].default_value = False
    sep = T.node('GeometryNodeSeparateComponents')
    T.put(sep.inputs[0], info.outputs['Geometry'])
    mine = T.geo('GeometryNodeDeleteGeometry', sep.outputs['Instances'], domain='INSTANCE',
                 sel=T.cmp('NOT_EQUAL', T.attr('mw_arr', 'INT'), gi.outputs['Which'], dtype='INT'))
    cap = T.node('GeometryNodeCaptureAttribute', domain='INSTANCE')
    cap.capture_items.new('MATRIX', 'Transform')
    T.put(cap.inputs['Geometry'], mine.outputs['Geometry'])
    T.put(cap.inputs['Transform'], T.node('GeometryNodeInstanceTransform').outputs[0])
    pts = T.node('GeometryNodeInstancesToPoints')
    T.put(pts.inputs['Instances'], cap.outputs['Geometry'])
    iop = T.node('GeometryNodeInstanceOnPoints')
    T.put(iop.inputs['Points'], pts.outputs['Points'])
    T.put(iop.inputs['Instance'], gi.outputs['Geometry'])
    put = T.node('GeometryNodeSetInstanceTransform')
    T.put(put.inputs['Instances'], iop.outputs['Instances'])
    T.put(put.inputs['Transform'], cap.outputs['Transform'])
    T.put(go.inputs['Geometry'], put.outputs[0])
    ng[ARRAY_TAG] = ARRAY_VERSION
    return ng


def ensure_array():
    ng = next((g for g in bpy.data.node_groups if g.bl_idname == 'GeometryNodeTree' and ARRAY_TAG in g
               and g.library is None), None)
    if ng is not None and ng[ARRAY_TAG] == ARRAY_VERSION:
        return ng
    return build_array(ng)


def ensure():
    '''The file's MW Cable group, built on first use (a few ms) and rebuilt in place when VERSION moves on.'''
    ng = next((g for g in bpy.data.node_groups if g.bl_idname == 'GeometryNodeTree' and TAG in g
               and g.library is None), None)
    if ng is not None and ng[TAG] == VERSION:
        return ng
    if ng is not None:
        _rebuild(ng)   # (its cables' caps and arrays made as objects)
        return ng
    return build(ng)


def _inputs(mod):
    '''{socket name: the modifier's input value holder} (5.2 keeps them on mod.properties.inputs).'''
    ng = mod.node_group
    ins = getattr(getattr(mod, 'properties', None), 'inputs', None)
    if ng is None or ins is None:
        return {}
    out = {}
    for item in ng.interface.items_tree:
        if getattr(item, 'in_out', None) == 'INPUT' and getattr(item, 'socket_type', '') != 'NodeSocketGeometry':
            sock = getattr(ins, item.identifier, None)
            if sock is not None:
                out[item.name] = sock
    return out


def _cable_mod(ob):
    return next((m for m in ob.modifiers if m.type == 'NODES' and m.node_group is not None
                 and TAG in m.node_group), None)


SUBSURF = 'MW Subdivision'   # a cable's own Subdivision Surface modifier (14): 1 / 2 / 3 its level, 0 off


def _subsurf(ob, make=False):
    '''The cable's MW Subdivision (any Subdivision Surface on it, renamed or not); when make and it has none, made
       off, just after its MW Cable.'''
    m = (next((m for m in ob.modifiers if m.type == 'SUBSURF' and m.name == SUBSURF), None)
         or next((m for m in ob.modifiers if m.type == 'SUBSURF'), None))
    if m is None and make:
        m = ob.modifiers.new(SUBSURF, 'SUBSURF')
        m.levels = m.render_levels = 1
        m.show_viewport = m.show_render = False
        cm = _cable_mod(ob)
        if cm is not None:
            mods = list(ob.modifiers)
            i, j = mods.index(m), mods.index(cm) + 1
            if i != j:
                try:
                    ob.modifiers.move(i, j)
                except Exception:
                    pass
    return m


def _subsurf_level(ob):
    '''The cable's subdivision: its MW Subdivision's level while that's on, else 0. A cable from before 14 (none
       yet): its MW Cable's own Subdivisions.'''
    m = _subsurf(ob)
    if m is not None:
        return int(m.levels) if m.show_viewport else 0
    mod = _cable_mod(ob)
    ins = _inputs(mod) if mod is not None else {}
    return int(ins['Subdivisions'].value) if 'Subdivisions' in ins else 0


def _subsurf_set(ob, level):
    '''The cable's subdivision to level (Ryuu, 2026-12-08: "a subdivision modifier enabled and just turned off. And
       when you press 1, 2, 3, just enables different levels of subdivision. 0 turns it off"): its MW Subdivision
       made (off) when missing; on at level, the render as the viewport, or off at 0 (its last level kept). Left as
       it is when it's at level already (a render level set on it by hand stays).'''
    m = _subsurf(ob, make=True)
    if _subsurf_level(ob) != level:
        on = level > 0
        if on:
            m.levels = m.render_levels = level
        m.show_viewport = m.show_render = on
    return m


def _subsurf_state(ob):
    m = _subsurf(ob)
    return None if m is None else (m.levels, m.render_levels, m.show_viewport, m.show_render)


def _subsurf_put(ob, state):
    '''The MW Subdivision as _subsurf_state had it (None: none, so one made since goes).'''
    m = _subsurf(ob)
    if state is None:
        if m is not None:
            ob.modifiers.remove(m)
        return
    m = m or _subsurf(ob, make=True)
    m.levels, m.render_levels, m.show_viewport, m.show_render = state


def is_cable(ob):
    return ob is not None and ob.type == 'CURVE' and bool(ob.get('mw_cable'))


# ─── the parts libraries (caps; the arrays' parts) ────────────────────────────
# Since 2026-12-01 two libraries, the same in every way (_KINDS): My Caps for the caps (C) and My Arrays for the parts
# the arrays copy along a cable (A, Shift + A; Ryuu: "caps going to be for caps, array for array, easy as ... we're
# just going to give them like 7 presets for array"; "you're going to be seeing not caps, but actually, stuff that can
# be arrayed"; "remember to make them editable, just like you did with caps"). Below as written for the caps; My Arrays
# the same with its own file, scene, "Array <name>" objects, Arrays folder, presets (cable_arrays.blend, array_thumbs/;
# dev/build_cable_arrays.py) and 'arr:' tag on this file's copies.
# Shipped in addon/cable_parts/: cable_parts.blend (caps: objects named "Cap <name>") and a picture of each
# (thumbs/<name>.png); dev/build_cable_parts.py makes both. Yours in your Cable folder (MeshWorks' Preferences;
# Documents\MeshWorks\Cable when empty), outside the add-on so an update leaves them (Ryuu, 2026-11-04: "what if
# ppl wanna add to that library ... we'll need a path or something ... an easy way of managing it"). Since 2026-11-21
# all in ONE file there, My Caps.blend (Ryuu: "stored in one file ... and you could edit them in Blender"): a scene of
# every cap, each on a guide showing how a cap sits (cable_library.py writes it, in a background Blender: your session
# is never touched). Made the first time the strip opens: the shipped caps copied in (presets: edit, rename or delete
# them like your own; Restore Presets brings back the ones gone) and the old per-cap files of the Caps folder merged,
# those moved aside into Caps\Moved into My Caps. The strip's Save asks a name (the same name overwrites); a model of
# yours selected with the cable as Q > Cable starts waits till C (into My Caps, on as the caps) or A (into My Arrays,
# the array's part — _mine_take, 2026-12-09), the cable on that one, so the model can go from the scene (_keep_mine:
# its own cap there brought up to date when it's used so again,
# never a second), a double-click renames,
# the x on a tile deletes, the My Caps box opens it in a second Blender; Export /
# Import Caps in the Preferences and Tool Settings (Ctrl+`) carry it over a reinstall. .blend files of your own with
# objects named "Cap <name>" in the Caps folder still list too (a file with one cap by the file's name). A cap in use is
# appended into the file once, into the hidden "MW Cable Parts" collection (hidden: the caps sit at the origin; still
# evaluated, so the cables' geometry nodes can instance them). A model of your own in the scene can be the cap too, as
# it is (_cap_model): never copied there.

import atexit
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid

_PARTS_DIR = os.path.join(os.path.dirname(__file__), 'cable_parts')
_PARTS_BLEND = os.path.join(_PARTS_DIR, 'cable_parts.blend')
_ARRAYS_BLEND = os.path.join(_PARTS_DIR, 'cable_arrays.blend')   # (My Arrays' presets: "Array <name>")
_PARTS_COLL = 'MW Cable Parts'
_THUMBS_PY = os.path.join(os.path.dirname(__file__), 'cable_thumbs.py')
_LIB_PY = os.path.join(os.path.dirname(__file__), 'cable_library.py')
_LIB_FILE = 'My Caps.blend'
_LIB_MOVED = 'Moved into My Caps'
_SAVE, _FOLDER = ('save',), ('folder',)   # the strip's two boxes after the caps: Save, My Caps (was: the folder)
# shipped: {name: entry} (shipped_arrays: My Arrays'); files: {path: ((mtime, size), [object names])} ("Cap ..." ones;
# the "Array ..." ones under path|Array : _cache_key)
_lib_cache = {'shipped': None, 'shipped_arrays': None, 'files': {}}
# My Caps' jobs (cable_library.py in a background Blender, one at a time): proc / run the one going, queue the ops for
# the next; view: My Caps as they'll leave it ({name: entry}, None: as the file is), so the strip shows a Save, rename
# or delete at once; gen: bumped whenever what the strip shows can change; win: (My Caps, when) it was last opened in a
# second Blender; open: open it there once the job going lands (the first time, while it's being made); last: the last
# job's result; pics: pictures to draw once no job is queued
_lib = {'proc': None, 'run': None, 'queue': [], 'view': None, 'gen': 0, 'win': None, 'open': False, 'last': None,
        'n': 0, 'pics': []}
_arr_lib = {'proc': None, 'run': None, 'queue': [], 'view': None, 'gen': 0, 'win': None, 'open': False, 'last': None,
            'n': 0, 'pics': []}   # (My Arrays' jobs, as _lib's for My Caps: one at a time each, side by side)
# what a cap dialog did, for the Cable tool running: ('SAVED', name, 'C' / 'A' (My Arrays'), array), ('RENAMED', old,
# new, kind), ('DELETED', name, kind), ('FAILED', what, renamed back, saves, kind)
_STRIP_DONE = []
_SAVE_SRC = {}     # the part Save keeps, set as it asks the name: {'ob', 'k', 'which', 'ai', 'model', 'kind'}
# on this file's copy of a cap Save made under a new name, till My Caps has it: a Save of that name again from an end
# on it is his own again, not one taken by a deleted cap (2026-11-21: after a failed job Save refused the name, "<name>
# is taken"); from any other end it's taken (2026-11-21: another cable's Save took over that copy, the first cable's
# saved look lost)
_PENDING = 'mw_cable_part_pending'
# Saves My Caps never got (their job failed): {the date of the file the job had: the id this file's copy got then}.
# Kept here, outside undo: an undo / redo back to the Cable step took that id back, or My Caps' cap had none, and the
# next Q > Cable put My Caps' older cap over the saved one, its bevel lost (2026-11-21)
_DROPPED = {}
# on a cap Save made: how big it was on the cable it was saved from (radius x Cap Scale), so an end resized since is
# still found in it (_mods_inside)
_SAVED_AT = 'mw_cap_size'
# a Blender with My Caps open (its window) holds it: "<_LIB_HOLD> <pid>" in the Cable Parts folder, touched every
# _HOLD_BEAT s while it stays open; no job writes My Caps while one is fresh (cable_library.py's HOLD), so a save there
# never puts back the file it opened over a job's change (2026-11-21: Keep Saving there undid the strip's Saves); one
# untouched for _HOLD_LIVE s is a crashed Blender's. _hold: this Blender's (path), how its caps looked (seen), which
# cap had which id (ids), which library it is (kind: one file is open in a Blender, My Caps or My Arrays)
_LIB_HOLD = '.My Caps open'
_HOLD_BEAT = 10.0
_HOLD_LIVE = 60.0
_HELD = 'My Caps is open in Blender: close it first'
_hold = {'path': None, 'seen': None, 'ids': None, 'kind': None}


class _Kind:
    '''One parts library's own names (_KINDS).'''

    def __init__(self, **kw):
        self.__dict__.update(kw)


# The two libraries (Ryuu, 2026-12-01: "caps going to be for caps, array for array"): title (its file, its scene and
# what the HUD calls it), file, prefix (its objects' names: "Cap Hex", "Array Ring"), sub (its folder in the Cable
# folder: your own .blend files there list too, its pictures in thumbs\ there), blend / thumbs (the shipped presets
# and their pictures), hold (the hold file's name), tag (on this file's copies: 'cap:Hex', 'arr:Hex' — both libraries
# have a Hex and a Sleeve, never mixed up), moved (where the seed puts the old per-part files it merged: caps only),
# img (the strip's images' names), saved (on a model of yours kept in it: its name there; + '_from'), scene_prop (the
# remembered last one), job (its jobs' file names), noun / nouns (the HUD's words), default (a name for none)
_KINDS = {
    'caps': _Kind(key='caps', title='My Caps', file=_LIB_FILE, prefix='Cap ', sub='Caps', blend=_PARTS_BLEND,
                  thumbs=os.path.join(_PARTS_DIR, 'thumbs'), hold=_LIB_HOLD, tag='cap:', moved=_LIB_MOVED,
                  img='.mw_cap ', saved='mw_cap_saved', scene_prop='meshworks_cable_cap', job='my_caps',
                  noun='cap', nouns='caps', default='Cap'),
    'arrays': _Kind(key='arrays', title='My Arrays', file='My Arrays.blend', prefix='Array ', sub='Arrays',
                    blend=_ARRAYS_BLEND, thumbs=os.path.join(_PARTS_DIR, 'array_thumbs'), hold='.My Arrays open',
                    tag='arr:', moved=None, img='.mw_arr ', saved='mw_arr_saved', scene_prop='meshworks_cable_part',
                    job='my_arrays', noun='part', nouns='array parts', default='Part'),
}
_LIB_TAGS = ('cap:', 'arr:')   # (this file's copies of either library's)


def _st(kind='caps'):
    '''A library's jobs: _lib (My Caps), _arr_lib (My Arrays).'''
    return _arr_lib if kind == 'arrays' else _lib


def _k(kind):
    '''The arguments a library function takes for kind: none for the caps (as they always took: tests stand in for
       _lib_window and others with functions that take none), the kind for My Arrays.'''
    return () if kind == 'caps' else (kind,)


def _lib_kw(kind):
    '''A cap dialog's own words for kind (_ask): none for the caps, lib='arrays' for My Arrays.'''
    return {} if kind == 'caps' else {'lib': kind}


def _held_msg(kind='caps'):
    return _HELD if kind == 'caps' else F'{_KINDS[kind].title} is open in Blender: close it first'


def _lib_copy(ob):
    '''This file's copy of a library's cap or array part (tagged 'cap:' / 'arr:').'''
    try:
        return ob is not None and str(ob.get('mw_cable_part', '')).startswith(_LIB_TAGS)
    except ReferenceError:
        return False


def _old_cap(p):
    '''A cap as an array's part: this file's copy of one of My Caps' (an old scene's array — before 2026-12-01 the array
       took its part from the caps; kept as it is, its tile in A's strip while it's on: _arr_tiles).'''
    try:
        return p is not None and not isinstance(p, str) and str(p.get('mw_cable_part', '')).startswith('cap:')
    except ReferenceError:
        return False


_OLD_DEFAULT = 'Cable Parts'   # the default folder's name before 2026-12-01 (Ryuu: "tf is cable parts")
_MOVE_TRIED = [False]          # the rename to Cable looked at this session (_move_old_folder): once, never again


def _open_inside(folder):
    '''Is this Blender's own file in folder (My Caps opened from Open Recent: no hold file of it yet)? Also True where
       the file can't be read (an add-on registering): no rename then.'''
    try:
        f = bpy.data.filepath
    except Exception:
        return True
    if not f:
        return False
    a, b = os.path.normcase(os.path.abspath(f)), os.path.normcase(os.path.abspath(folder))
    return a.startswith(b + os.sep)


def _custom_dir():
    '''The Cable folder set in Preferences (Cable Folder), or ''.'''
    try:
        from .qui import _prefs
        p = _prefs()
        return (getattr(p, 'cable_parts_dir', '') or '').strip() if p is not None else ''
    except Exception:
        return ''


def _default_dirs():
    '''(Documents\\MeshWorks\\Cable, the old Documents\\MeshWorks\\Cable Parts).'''
    home = os.path.expanduser('~')
    docs = os.path.join(home, 'Documents')
    base = os.path.join(docs if os.path.isdir(docs) else home, 'MeshWorks')
    return os.path.join(base, 'Cable'), os.path.join(base, _OLD_DEFAULT)


def parts_dir():
    '''Your Cable folder (My Caps and My Arrays, and the Caps and Arrays folders of your own files in it): MeshWorks'
       Preferences (Cable Folder), else Documents\\MeshWorks\\Cable — or the old Documents\\MeshWorks\\Cable Parts
       while there's no Cable yet (the default's name till 2026-12-01; moved to Cable once a session, shortly after
       start-up: _move_old_folder). Never moves anything itself: it's read from load and save handlers too, where a
       file may be being written into that folder (the review of 2026-12-01: a Save As into it lost its folder).'''
    d = _custom_dir()
    if d:
        d = bpy.path.abspath(d)
    else:
        d, old = _default_dirs()
        if not os.path.isdir(d) and os.path.isdir(old):
            d = old
    return os.path.normpath(d)


def _move_old_folder():
    '''The old default Documents\\MeshWorks\\Cable Parts renamed to Cable (Ryuu, 2026-12-01: "tf is cable parts"),
       everything in it along: looked at once a session, from a timer shortly after the add-on starts — never from a
       load or a save — and not while this Blender's own file is in it (My Caps opened from Open Recent: no hold file of
       it yet) or another Blender holds My Caps or My Arrays open there (its hold file), nor with a Cable folder there
       already or a Cable Folder set in Preferences. Refused (a window started in that folder holds it), it stays in
       use as it is: one line printed, not tried again.'''
    if _MOVE_TRIED[0]:
        return None
    _MOVE_TRIED[0] = True
    if _custom_dir():
        return None
    d, old = _default_dirs()
    try:
        if os.path.isdir(d) or not os.path.isdir(old) or _open_inside(old):
            return None
        if any(n.startswith(tuple(K.hold for K in _KINDS.values())) for n in os.listdir(old)):
            return None
        os.rename(old, d)
    except OSError as e:
        print(F'MeshWorks: caps folder left at {old} ({e})')
    return None


def _kind_dir(kind='caps'):
    '''A library's folder in your Cable folder: Caps, Arrays (your own .blend files there list too, its pictures in
       thumbs\\ there).'''
    return os.path.join(parts_dir(), _KINDS[kind].sub)


def caps_dir():
    return _kind_dir('caps')


def lib_path(kind='caps'):
    '''My Caps: every cap of yours, in one .blend in your Cable folder (kind 'arrays': My Arrays, every array part).'''
    return os.path.join(parts_dir(), _KINDS[kind].file)


def pics_dir(kind='caps'):
    return os.path.join(_kind_dir(kind), 'thumbs')


def _pic(name, d=None, kind='caps'):
    '''Your cap's picture: <Caps>\\thumbs\\<name>.png (an array part's: <Arrays>\\thumbs), its name made file-safe as
       cable_library.py makes it (2026-11-21: a name from an imported file, "..\\..\\photo", was a path out of the
       thumbs folder).'''
    return os.path.join(d or pics_dir(kind), _file_safe(name) + '.png')


def _cache_key(path, prefix):
    '''_lib_cache['files']' key for a file's objects of that prefix: the path for the caps (as it always was).'''
    return path if prefix == 'Cap ' else path + '|' + prefix


def _blend_parts(path, prefix='Cap '):
    '''The objects named "<prefix><name>" in one .blend ("Cap Hex", "Array Ring"), read again only when the file
       changes.'''
    try:
        st = os.stat(path)
    except OSError:
        return []
    key = (st.st_mtime, st.st_size)
    ck = _cache_key(path, prefix)
    got = _lib_cache['files'].get(ck)
    if got is not None and got[0] == key:
        return got[1]
    names = []
    try:
        with bpy.data.libraries.load(path, link=False) as (src, _dst):
            names = sorted(n for n in src.objects if n.startswith(prefix))
    except Exception as e:
        print(F'MeshWorks: {path} not read: {e}')
    _lib_cache['files'][ck] = (key, names)
    return names


def _blend_caps(path):
    '''The objects named "Cap <name>" in one .blend, read again only when the file changes.'''
    return _blend_parts(path, 'Cap ')


def _shipped(kind='caps'):
    '''{name: entry} of the caps MeshWorks comes with (My Caps' presets, and what Restore Presets puts back); kind
       'arrays': My Arrays' (Ring, Sleeve, Hex ...).'''
    K = _KINDS[kind]
    ck = 'shipped' if kind == 'caps' else 'shipped_' + kind
    if _lib_cache.get(ck) is None:
        n0 = len(K.prefix)
        _lib_cache[ck] = {n[n0:]: (K.blend, n, os.path.join(K.thumbs, n[n0:] + '.png'))
                          for n in (_blend_parts(K.blend, K.prefix) if os.path.exists(K.blend) else [])}
    return _lib_cache[ck]


def _stray(taken, kind='caps'):
    '''{name: entry} of the caps in .blend files of your own in the Caps folder (not taken by My Caps); kind 'arrays':
       the "Array <name>" objects in the Arrays folder's.'''
    out = {}
    K = _KINDS[kind]
    d = _kind_dir(kind)
    try:
        files = sorted(f for f in os.listdir(d) if f.lower().endswith('.blend'))
    except OSError:
        files = []
    for f in files:
        path = os.path.join(d, f)
        obs = _blend_parts(path, K.prefix)
        for ob_name in obs:
            name = os.path.splitext(f)[0] if len(obs) == 1 else ob_name[len(K.prefix):]
            if name and name not in taken and name not in out:
                out[name] = (path, ob_name, _pic(name, os.path.join(d, 'thumbs')))
    return out


def _entries(path, kind='caps'):
    '''A library file's {name: (blend, object name, picture)}.'''
    K = _KINDS[kind]
    n0 = len(K.prefix)
    pics = pics_dir(kind)
    return {n[n0:]: (path, n, _pic(n[n0:], pics)) for n in _blend_parts(path, K.prefix) if len(n) > n0}


def _lib_entries(kind='caps'):
    '''My Caps (My Arrays) as {name: (blend, object name, picture)}, as the jobs queued will leave it; None while
       there's none.'''
    st = _st(kind)
    if st['view'] is not None:
        return dict(st['view'])
    path = lib_path(kind)
    if not os.path.exists(path):
        return None
    return _entries(path, kind)


def _library(kind='caps'):
    '''{name: (blend, object name, picture)}: My Caps (the shipped caps till it's made), then your other files' caps.
       A name already taken is skipped. kind 'arrays': My Arrays the same way.'''
    lib = _lib_entries(kind)
    if lib is None:
        lib = dict(_shipped(kind))
    lib.update(_stray(lib, kind))
    return lib


def part_names(kind='caps'):
    '''A library's names: the presets first, then yours.'''
    lib = _library(kind)
    pre = _shipped(kind)
    return sorted(n for n in lib if n in pre) + sorted(n for n in lib if n not in pre)


def cap_names():
    '''The caps' names: the presets ("Boot", "Ferrule", ...), then yours.'''
    return part_names('caps')


def array_names():
    '''The arrays' parts' names: the presets ("Ring", "Sleeve", "Hex", ...), then yours.'''
    return part_names('arrays')


def lib_names(kind='caps'):
    '''The caps in My Caps (to come, as the strip shows them): the ones a rename or delete is for. kind 'arrays': My
       Arrays' parts.'''
    return set(_lib_entries(kind) or ())


def _lib_find(name, names=None, kind='caps'):
    '''My Caps' (My Arrays') name for name, any case ("hex" is "Hex": one picture each on Windows), or None.'''
    k = name.casefold()
    return next((n for n in (lib_names(kind) if names is None else names) if n.casefold() == k), None)


def _copy_here(name, own=None, kind='caps'):
    '''This file has a copy of a cap of that name (any case): one deleted from My Caps (or renamed there from another
       file) is still on cables here, so a new cap never takes that name. A Save My Caps never got isn't one for the
       end on it (own: the copy the end Save keeps is on), only for every other end. kind 'arrays': an array part's
       copy, My Arrays'.'''
    k = (_KINDS[kind].tag + name).casefold()
    return any(o.library is None and str(o.get('mw_cable_part', '')).casefold() == k
               and not (o.get(_PENDING) and o == own) for o in bpy.data.objects)


def _save_own():
    '''This file's copy of the cap the end Save keeps (_SAVE_SRC) is on, or None.'''
    p = bpy.data.objects.get(_SAVE_SRC.get('ob') or '')
    return p.get('mw_cable_src') if p is not None else None


def _cap_name_ok(n):
    '''A name as a cap can have it: no characters a file name can't take, 60 at most.'''
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', re.sub(r'\s+', ' ', n or '')).strip(' .')
    return n[:60].strip(' .')


def _caps_sig(kind='caps'):
    '''What the strip lists, cheaply: My Caps' file, the Caps folder's files, the jobs (kind 'arrays': My Arrays',
       the Arrays folder's).'''
    try:
        st = os.stat(lib_path(kind))
        a = (st.st_mtime, st.st_size)
    except OSError:
        a = None
    d = _kind_dir(kind)
    files = []
    try:
        for f in os.listdir(d):
            if f.lower().endswith('.blend'):
                try:
                    files.append((f, os.path.getmtime(os.path.join(d, f))))
                except OSError:
                    pass
    except OSError:
        pass
    return (a, tuple(sorted(files)), _st(kind)['gen'])


def _cap_model(ob):
    '''A model of yours that can be a cable's cap (or an array's part) as it is: a mesh, not a cable, a cutter or one of
       the libraries'.'''
    return (ob is not None and ob.type == 'MESH' and not ob.get('mw_cable') and not ob.get('mw_cable_role')
            and ob.display_type not in {'WIRE', 'BOUNDS'}
            and not str(ob.get('mw_cable_part', '')).startswith(_LIB_TAGS))


def cap_label(cap):
    '''How a cap shows in the HUD / the strip: its name, or a model's.'''
    if isinstance(cap, str):
        return cap
    try:
        return cap.name
    except ReferenceError:
        return ''


# each array's inputs on the group: the first (A) 'Part ...', the second (Shift + A) 'Part 2 ...'
_PN = [{k: ('Part' + ('' if k == 'obj' else ' ' + v)) for k, v in (('obj', ''), ('n', 'Count'), ('gap', 'Spacing'),
                                                                ('slide', 'Slide'), ('s', 'Scale'),
                                                                ('base', 'Base'), ('spread', 'Spread'),
                                                                ('span', 'Span'), ('turn', 'Turn'))}]
_PN.append({k: v.replace('Part', 'Part 2', 1) for k, v in _PN[0].items()})


def _scene_caps(first=None, which=('Cap',)):
    '''Models of yours on the file's cables as caps (the libraries' are tagged), `first` first: C's strip. which
       ('Part', 'Part 2'): as the arrays' parts, A's (_scene_parts; till 2026-12-01 C's strip had both).'''
    out = [first] if first is not None else []
    for ob in bpy.data.objects:
        if ob.type != 'CURVE' or not ob.get('mw_cable'):
            continue
        mod = _cable_mod(ob)
        ins = _inputs(mod) if mod is not None else {}
        for name in which:
            v = ins[name].value if name in ins else None
            if v is not None and _cap_model(v) and v not in out:
                out.append(v)
    return out


def _scene_parts(first=None):
    '''Models of yours on the file's cables as the arrays' parts, `first` first: A's strip (2026-12-01: "array for
       array").'''
    return _scene_caps(first, ('Part', 'Part 2'))


def _open_folder(path):
    '''The folder in Explorer / Finder (made first when it isn't there yet).'''
    try:
        os.makedirs(path, exist_ok=True)
        bpy.ops.wm.path_open(filepath=path)
    except Exception as e:
        print(F'MeshWorks: {path} not opened: {e}')


def _parts_coll(context):
    coll = bpy.data.collections.get(_PARTS_COLL)
    if coll is None or coll.library is not None:
        coll = bpy.data.collections.new(_PARTS_COLL)
    if coll.name not in context.scene.collection.children:
        context.scene.collection.children.link(coll)
    coll.hide_render = False
    lc = _layer_coll(context.view_layer.layer_collection, coll)
    if lc is not None:
        lc.hide_viewport = True   # the eye: not drawn, still evaluated (a disabled one isn't: no caps then)
    return coll


def _layer_coll(lc, coll):
    if lc.collection == coll:
        return lc
    for c in lc.children:
        got = _layer_coll(c, coll)
        if got is not None:
            return got
    return None


def _load_cap(blend, ob_name):
    try:
        with bpy.data.libraries.load(blend, link=False) as (src, dst):
            if ob_name not in src.objects:
                return None
            dst.objects = [ob_name]
    except Exception as e:
        print(F'MeshWorks: {ob_name} not read from {blend}: {e}')
        return None
    return dst.objects[0] if dst.objects else None


def _same_mesh(a, b, tol=1e-6):
    '''Two meshes alike: as many points, edges and faces, each point where the other's is, the same materials (by
       name, ".001" aside: appended again, a material this file has already comes in as "Metal.001").'''
    if a is None or b is None:
        return a is b
    if (len(a.vertices), len(a.edges), len(a.polygons)) != (len(b.vertices), len(b.edges), len(b.polygons)):
        return False
    mat = lambda me: [re.sub(r'\.\d{3,}$', '', m.name) if m else None for m in me.materials]
    if mat(a) != mat(b):
        return False
    if not len(a.vertices):
        return True
    ca = np.empty(len(a.vertices) * 3)
    cb = np.empty(len(b.vertices) * 3)
    a.vertices.foreach_get('co', ca)
    b.vertices.foreach_get('co', cb)
    return float(np.abs(ca - cb).max()) <= tol * max(1.0, float(np.abs(ca).max()))


def cap_object(context, name, kind='caps'):
    '''The file's copy of cap `name` (shipped, or yours), appended into MW Cable Parts the first time; None when it
       can't be. A copy older than its library file takes the new shape (every cable on it with it): an updated
       MeshWorks' caps, or yours saved again (2026-11-04: the caps rebuilt with room round the cable, bevelled); one
       whose id ('mw_cap_id', cable_library.py's) is another cap's than the library's of that name is left alone.
       kind 'arrays': My Arrays' part `name` the same way, its copy tagged 'arr:<name>' (never a cap's).'''
    if not name:
        return None
    K = _KINDS[kind]
    tag = K.tag + name
    entry = _library(kind).get(name)
    stamp = None
    if entry is not None and os.path.exists(entry[0]):
        try:
            stamp = os.path.getmtime(entry[0])
        except OSError:
            stamp = None
    for ob in bpy.data.objects:
        if ob.get('mw_cable_part') == tag and ob.library is None:
            t = float(ob.get('mw_cable_part_t', 0.0))
            if stamp is not None and abs(t - stamp) > 1e-3:
                did = next((i for d, i in _DROPPED.items() if abs(d - t) <= 1e-3), None)
                if did is not None:
                    # a Save My Caps never got: kept as saved, whatever My Caps has under that name, with the id it got
                    # as the job failed (an undo / redo takes that one back)
                    if ob.get('mw_cap_id') != did:
                        ob['mw_cap_id'] = did
                    return ob
                new = _load_cap(entry[0], entry[1])
                nid = new.get('mw_cap_id') if new is not None else None
                oid = ob.get('mw_cap_id')
                if new is not None and nid and oid and nid != oid:
                    # another cap under that name now (this one renamed or deleted from another file, another saved or
                    # imported as it): this copy and its cables left as they are (2026-11-21: they took its shape)
                    raw = new.data
                    bpy.data.objects.remove(new)   # (appended just now: in no undo step)
                    if isinstance(raw, bpy.types.Mesh) and raw.users == 0:
                        bpy.data.meshes.remove(raw)
                elif new is not None and nid and not oid and new.get('mw_cap_first') != name:
                    # a copy from before the ids (0.4.2's) and a cap that hasn't had that name since My Caps was made:
                    # its id only when it looks just as this copy does, the copy and its cables left as they are
                    # (2026-11-21: one deleted or renamed and another saved under its name took over the old files)
                    if _cap_refresh(context, name, ob, new, entry, keep=True, kind=kind):
                        ob['mw_cap_id'] = nid
                elif new is not None:
                    _cap_refresh(context, name, ob, new, entry, kind=kind)
                    if nid:
                        ob['mw_cap_id'] = nid   # (a copy from before the ids: My Caps' from now on)
                ob['mw_cable_part_t'] = stamp
            return ob
    if stamp is None:
        return None
    ob = _load_cap(entry[0], entry[1])
    if ob is None:
        return None
    ob['mw_cable_part'] = tag
    ob['mw_cable_part_t'] = stamp
    ob.use_fake_user = False
    ob.hide_render = True   # the cap itself, at the origin: only the cables' copies render
    ob.hide_select = True
    _parts_coll(context).objects.link(ob)
    return ob


def _cap_look(context, ob):
    '''A cap's shape as a cable copies it (_part_mesh): (its own mesh, False) when it has no modifiers and no scale or
       parent of its own, else (a new mesh with them in it, True), evaluated in MW Cable Parts for that; (None, False)
       when it can't be read.'''
    if (ob.type == 'MESH' and not len(ob.modifiers) and ob.parent is None
            and all(abs(s - 1.0) <= 1e-6 for s in (*ob.scale, *ob.delta_scale))):
        return ob.data, False
    if not ob.users_collection:
        _parts_coll(context).objects.link(ob)   # (an object in no scene is never evaluated: its modifiers not on)
    try:
        dg = context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    except Exception as e:
        print(F'MeshWorks: {ob.name} not read as a cap: {e}')
        return None, False
    me.transform(Matrix.Diagonal((*ev.matrix_world.to_scale(), 1.0)))
    return me, True


# a Q > Cable run's changes outside the cable in hand (2026-11-22: a run ended without Space or a click left a cap copy
# on a new mesh — My Caps' newer shape, or a Save over it — and the sources of the parts on it let go, in no undo step;
# memfile undo kept the old blocks as they were in memory and the next Ctrl+Z crashed Blender). While a run goes:
# swaps: [copy, its mesh, its values, Save's stamp or None, its parent / scale / modifiers] at its first change;
# src: [(part, source)] the sources _parts_again let go; caps: the session ids of the cap copies here as it started;
# rebuilt: an older MW Cable group brought up to date in it (kept: the run ends FINISHED, _out).
# Put back on any other end (_put_back), done with on Space or a click.
_RUN = {'on': False, 'swaps': [], 'src': [], 'caps': set(), 'rebuilt': False}
_CAP_VALS = ('mw_cable_part_t', 'mw_cap_id', _PENDING, _SAVED_AT)


def _run_begin():
    _RUN.update(on=True, swaps=[], src=[], rebuilt=False,
                caps={o.session_uid for o in bpy.data.objects if o.library is None and _lib_copy(o)})


def _run_end():
    _RUN.update(on=False, swaps=[], src=[], caps=set(), rebuilt=False)


def _run_note(ob, saved=None):
    '''A cap copy about to change in a run: as it is, the first time.'''
    if not _RUN['on']:
        return
    for e in _RUN['swaps']:
        if e[0] == ob:
            if saved is not None:
                e[3] = saved
            return
    vals = {k: ((True, ob[k]) if k in ob else (False, None)) for k in _CAP_VALS}
    look = (ob.parent, ob.parent_type, ob.matrix_parent_inverse.copy(), tuple(ob.scale), tuple(ob.delta_scale),
            [(m.name, m.show_viewport, m.show_render) for m in ob.modifiers])
    _RUN['swaps'].append([ob, ob.data, vals, saved, look])


def _run_noted(ob):
    return _RUN['on'] and any(e[0] == ob for e in _RUN['swaps'])


def _run_done():
    '''Space or a click: the modifiers a run only switched off on the cap copies it changed go (in their new shape).'''
    for e in _RUN['swaps']:
        try:
            if e[0].data is not e[1]:
                e[0].modifiers.clear()
        except ReferenceError:
            pass


def _run_back_meshes():
    '''Any other end: the cap copies on the meshes, parents, sizes and modifiers they had (their dates after the cable
       is put back, so nothing brings them up to My Caps meanwhile: _run_back_values); the new meshes go.'''
    for ob, me0, _vals, _saved, look in reversed(_RUN['swaps']):
        try:
            if not _alive(ob):
                continue
            new = ob.data
            if new is not me0 and me0 is not None and me0.name in bpy.data.meshes:
                ob.data = me0
                _PARTS['meshes'] = [m for m in _PARTS['meshes'] if m != me0]
                if new is not None and new.users == 0:
                    _mesh_gone(new, False)
            par, ptype, pinv, scale, dscale, mods = look
            par = par if _alive(par) else None
            if ob.parent != par:
                ob.parent = par
                if par is not None:
                    ob.parent_type = ptype
            if par is not None:
                ob.matrix_parent_inverse = pinv
            ob.scale, ob.delta_scale = scale, dscale
            for name, v, r in mods:
                m = ob.modifiers.get(name)
                if m is not None and (m.show_viewport, m.show_render) != (v, r):
                    m.show_viewport, m.show_render = v, r
            ob.update_tag()
        except (ReferenceError, RuntimeError, TypeError) as e:
            print(F'MeshWorks: a cap copy not put back: {e}')


def _run_back_values():
    '''Any other end, after the cable is put back: the cap copies' dates and ids as they were (My Caps' newer shape
       comes in at the next run; a Save's job no longer marks the copy up to date), the parts' sources let go put back
       (on cap copies the run started with).'''
    for ob, _me0, vals, saved, _look in reversed(_RUN['swaps']):
        try:
            if not _alive(ob):
                continue
            for k, (had, v) in vals.items():
                if had:
                    ob[k] = v
                elif k in ob:
                    del ob[k]
            if saved is not None:
                tag = str(ob.get('mw_cable_part', ''))
                name, st = tag[4:], _st('arrays' if tag.startswith('arr:') else 'caps')
                for op in list(st['queue']) + list((st['run'] or {}).get('ops', [])):
                    if op.get('op') == 'save' and op.get('name') == name and op.get('t') == saved:
                        op['no_stamp'] = 1
        except (ReferenceError, RuntimeError, TypeError) as e:
            print(F'MeshWorks: a cap copy not put back: {e}')
    caps = _RUN['caps']
    for p, src in reversed(_RUN['src']):
        try:
            if _alive(p) and _alive(src) and src.session_uid in caps and p.get('mw_cable_src') is None:
                p['mw_cable_src'] = src
        except (ReferenceError, RuntimeError, TypeError):
            pass


def _cap_plain(ob):
    '''This file's copy of a cap with its shape in its mesh alone: no modifiers, no scale or parent of its own. In a
       Q > Cable run its modifiers are only switched off (cleared once it's done: _run_done; on again on a
       right-click: _run_back_meshes).'''
    if _run_noted(ob):
        for m in ob.modifiers:
            m.show_viewport = m.show_render = False
    else:
        ob.modifiers.clear()
    if ob.parent is not None:
        ob.parent = None
    ob.scale = ob.delta_scale = (1.0, 1.0, 1.0)


def _parts_again(src):
    '''Every cable part here copied from src made again from it the next time its cable's parts are synced (the tool
       on it, a bundle's copies, Shift + D): its source tag gone (noted in a Q > Cable run: _RUN).'''
    for p in bpy.data.objects:
        if p.library is None and p.get('mw_cable_role') and p.get('mw_cable_src') == src:
            if _RUN['on']:
                _RUN['src'].append((p, src))
            del p['mw_cable_src']


def _cap_refresh(context, name, ob, new, entry, keep=False, kind='caps'):
    '''This file's copy ob of cap `name` (kind 'arrays': array part) brought up to the library's (new: appended from
       there just now), by the shape
       the cables read off each, modifiers and scale in it. The same: kept as it is (My Caps is one file, any change
       dates every cap in it). Changed: the copy takes it baked — 2026-11-21: only its mesh was swapped, so its own
       modifiers and scale went on top of a mesh that had them already (bevelled twice, twice the size) and a change
       of the modifiers or the scale alone never came over; every cable here on it gets it again and its picture is
       drawn again (2026-11-21: an edit saved in My Caps' own window never reached the cables already on it). keep:
       only compared, never changed. True when they're the same.'''
    raw = new.data
    at = new.get(_SAVED_AT)
    new_me, made = _cap_look(context, new)
    bpy.data.objects.remove(new)   # (appended just now: in no undo step)
    if (made or new_me is None) and isinstance(raw, bpy.types.Mesh) and raw.users == 0:
        bpy.data.meshes.remove(raw)
    if new_me is None:
        return False
    mine, mine_made = _cap_look(context, ob) if ob.type == 'MESH' else (None, False)
    same = mine is not None and _same_mesh(mine, new_me)
    if mine_made:
        bpy.data.meshes.remove(mine)   # (made just now to compare)
    if same or ob.type != 'MESH' or keep:
        bpy.data.meshes.remove(new_me)
        return same
    _run_note(ob)   # (a Q > Cable run's: put back on a right-click — 2026-11-22)
    old, ob.data = ob.data, new_me
    _cap_plain(ob)
    if at is not None:
        ob[_SAVED_AT] = at   # (the size it was saved at, as My Caps has it)
    elif _SAVED_AT in ob:
        del ob[_SAVED_AT]
    _mesh_gone(old, True)   # (after the tool: an undo step can still point at it)
    ob.update_tag()
    _parts_again(ob)
    pic = entry[2]
    if (entry[0] != _KINDS[kind].blend
            and os.path.normcase(os.path.dirname(pic)) == os.path.normcase(pics_dir(kind))):
        try:
            os.remove(pic)
        except OSError:
            pass
        _jobs['failed'].discard(pic)
        _image_drop(name, kind)
        if _st(kind)['proc'] is None and not _st(kind)['queue']:
            _thumbs_make([entry])


def _parts_tidy():
    '''The caps (and array parts) in MW Cable Parts no cable uses any more (scrolled past) go, and the collection once
       it's empty.'''
    coll = bpy.data.collections.get(_PARTS_COLL)
    if coll is None or coll.library is not None:
        return
    used = set()
    cables = []
    for ob in bpy.data.objects:
        if ob.type != 'CURVE' or not ob.get('mw_cable'):
            continue
        cables.append(ob)
        mod = _cable_mod(ob)
        ins = _inputs(mod) if mod is not None else {}
        for name in ('Cap', 'Part', 'Part 2'):   # (an array's part is kept as a cap is)
            if name in ins and ins[name].value is not None:
                used.add(ins[name].value)
    if any(ob not in used and _lib_copy(ob) for ob in coll.objects):
        # every cable evaluated as it is now before a cap goes: one evaluated before its cap changed still holds copies
        # of the old one, and those pointed at a removed object crash Blender (2026-11-04, a ray cast over the cables)
        for ob in cables:
            ob.update_tag()
        try:
            bpy.context.view_layer.update()
        except Exception:
            pass
    for ob in list(coll.objects):
        if ob not in used and _lib_copy(ob):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
    if not coll.objects and not coll.children:
        bpy.data.collections.remove(coll)


def _thumb(cap, kind='caps'):
    '''A cap's picture as an image of its own ('.mw_cap <name>', '.mw_cap_model <model>'; kind 'arrays': My Arrays'
       part's, '.mw_arr <name>'), loaded once; None while it has none. This file's copy of a library's (an old scene's
       cap as an array's part): its library's picture.'''
    if not isinstance(cap, str) and _lib_copy(cap):
        tag = str(cap.get('mw_cable_part', ''))
        return _thumb(tag[4:], 'arrays' if tag.startswith('arr:') else 'caps')
    if isinstance(cap, str):
        key = _KINDS[kind].img + cap
        entry = _library(kind).get(cap)
        path = entry[2] if entry is not None else None
    else:
        key = '.mw_cap_model ' + cap_label(cap)
        path = _model_pic(cap)
    img = bpy.data.images.get(key)
    if img is not None:
        return img
    if not path or not os.path.exists(path):
        return None
    try:
        img = bpy.data.images.load(path, check_existing=False)
    except Exception:
        return None
    img.name = key
    return img


def _thumbs_drop():
    for img in [i for i in bpy.data.images if i.name.startswith(('.mw_cap', '.mw_arr'))]:
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass


# the pictures of caps that have none (yours, and your models in the scene): drawn by a background Blender the way the
# shipped ones were (cable_thumbs.py), a few seconds each batch; the strip shows each as it lands (_thumb_gen moves on)
_PICS_TMP = os.path.join(tempfile.gettempdir(), 'meshworks_cap_pictures')
_jobs = {'proc': None, 'items': [], 'wait': [], 'pending': set(), 'failed': set(), 'n': 0}
_thumb_gen = [0]


def _file_safe(n):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', n).strip(' .') or 'Cap'


def _cap_name(n, kind='caps'):
    '''A model's name as a cap's: "Plug.001" Plug, "Cap Hex" Hex (kind 'arrays', an array part's: "Array Ring"
       Ring).'''
    n = re.sub(r'\.\d{3,}$', '', n)
    pre = _KINDS[kind].prefix.lower()
    if n.lower().startswith(pre):
        n = n[len(pre):]
    return _file_safe(n)


def _model_pic(ob):
    return os.path.join(_PICS_TMP, _file_safe(cap_label(ob)) + '.png')


def _z_seat(me, centre):
    '''How far a mesh moves along its Z to sit as its library keeps it: its lowest point at 0 (a cap), or centred on 0
       (centre: an array's part, the cable running through its middle).'''
    zs = [v.co.z for v in me.vertices]
    return -(min(zs) + max(zs)) * 0.5 if centre else -min(zs)


def _bake_mesh(context, ob, k, centre=False):
    '''Model ob's mesh as a cap keeps it: its modifiers and its own scale on, its lowest point at 0 along its Z, times
       k (as the cable shows it: see build's seat); centre: as My Arrays keeps a part, centred on 0 along its Z.'''
    dg = context.evaluated_depsgraph_get()
    try:
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    except Exception as e:
        print(F'MeshWorks: {ob.name} not read as a cap: {e}')
        return None
    if not me.vertices:
        bpy.data.meshes.remove(me)
        return None
    me.transform(Matrix.Diagonal((*ob.matrix_world.to_scale(), 1.0)))
    me.transform(Matrix.Scale(k, 4) @ Matrix.Translation((0.0, 0.0, _z_seat(me, centre))))
    return me


def _model_snapshot(context, ob):
    '''A model of yours written to a temporary .blend for its picture: (blend, object, png), or None.'''
    me = _bake_mesh(context, ob, 1.0)
    if me is None:
        return None
    name = _file_safe(cap_label(ob))
    blend = os.path.join(_PICS_TMP, name + '.blend')
    png = os.path.join(_PICS_TMP, name + '.png')
    tmp = bpy.data.objects.new('Cap ' + name, me)
    tmp_name = tmp.name   # (".001" when this file has a "Cap <name>" already: a kept copy of the same model)
    try:
        os.makedirs(_PICS_TMP, exist_ok=True)
        bpy.data.libraries.write(blend, {tmp}, fake_user=True)
        ok = True
    except Exception as e:
        print(F'MeshWorks: no picture for {ob.name}: {e}')
        ok = False
    bpy.data.objects.remove(tmp)
    bpy.data.meshes.remove(me)
    if not ok:
        return None
    try:
        os.remove(png)   # (the model can have changed since its last one)
    except OSError:
        pass
    return blend, tmp_name, png


def _pictures_for(context, caps, done, kind='caps'):
    '''The strip's caps that have no picture: yours without one, each model of yours once a run (`done`: those drawn).
       kind 'arrays': A's strip, My Arrays' parts. This file's copy of a library's (an old scene's cap as an array's
       part): its own library's picture.'''
    libs = {}
    items = []

    def lib_item(name, kind_):
        if kind_ not in libs:
            st = _st(kind_)
            libs[kind_] = (_library(kind_), st['proc'] is not None or bool(st['queue']))
        lib, going = libs[kind_]
        e = lib.get(name) if name else None
        # (a Save not in My Caps yet: drawn from there once it is; none while a My Caps job is going, they're asked
        # as it lands — 2026-11-21: a picture job reading My Caps made Windows refuse the job's replace)
        if (not going and e is not None and e[0] != _KINDS[kind_].blend and not os.path.exists(e[2])
                and e[2] not in _jobs['failed'] and os.path.dirname(e[0]) != _PICS_TMP):
            items.append(e)

    for cap in caps:
        if isinstance(cap, str):
            lib_item(cap, kind)
        elif _lib_copy(cap):
            tag = str(cap.get('mw_cable_part', ''))
            lib_item(tag[4:], 'arrays' if tag.startswith('arr:') else 'caps')
        elif cap is not None and cap not in done:
            done.add(cap)
            got = _model_snapshot(context, cap)
            if got is not None:
                items.append(got)
    _thumbs_make(items)


def _thumbs_make(items):
    items = [tuple(it) for it in items if it[2] not in _jobs['pending']]
    if not items:
        return
    _jobs['pending'].update(it[2] for it in items)
    _jobs['wait'].extend(items)
    if _jobs['proc'] is None:
        _thumbs_next()


def _thumbs_next():
    items, _jobs['wait'] = _jobs['wait'], []
    if not items:
        return
    _jobs['n'] += 1
    job = os.path.join(tempfile.gettempdir(), F'meshworks_cap_pictures_{os.getpid()}_{_jobs["n"]}.json')
    try:
        with open(job, 'w', encoding='utf-8') as fh:
            json.dump([list(it) for it in items], fh)
        env = dict(os.environ)
        # a settings folder of its own: a background Blender never writes its preferences over yours
        env['BLENDER_USER_CONFIG'] = os.path.join(tempfile.gettempdir(), 'meshworks_pictures_config')
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if sys.platform == 'win32' else 0
        _jobs['proc'] = subprocess.Popen([bpy.app.binary_path, '-b', '--factory-startup', '--python', _THUMBS_PY,
                                          '--', job], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         creationflags=flags)
    except Exception as e:
        print(F'MeshWorks: cap pictures not started: {e}')
        _jobs['pending'].difference_update(it[2] for it in items)
        _jobs['proc'] = None
        return
    _jobs['items'] = items
    if not bpy.app.timers.is_registered(_thumbs_poll):
        # (persistent: a file opened meanwhile mustn't stop it, or _jobs['proc'] would block every next batch)
        bpy.app.timers.register(_thumbs_poll, first_interval=0.5, persistent=True)


def _thumbs_poll():
    '''The background Blender's pictures as they land: the strip redrawn with them; then the next batch.'''
    landed = [it for it in _jobs['items'] if it[2] in _jobs['pending'] and os.path.exists(it[2])]
    if landed:
        for it in landed:
            _jobs['pending'].discard(it[2])
            for img in [i for i in bpy.data.images if i.name.startswith(('.mw_cap', '.mw_arr'))
                        and os.path.normcase(bpy.path.abspath(i.filepath)) == os.path.normcase(it[2])]:
                try:
                    bpy.data.images.remove(img)   # (a model's old picture: read again)
                except Exception:
                    pass
        _thumb_gen[0] += 1
        _redraw_views()
    proc = _jobs['proc']
    if proc is not None and proc.poll() is None:
        return 0.5
    for it in _jobs['items']:
        if it[2] in _jobs['pending']:   # done without it: a model that can't be drawn; not tried again this session
            _jobs['pending'].discard(it[2])
            _jobs['failed'].add(it[2])
    _jobs['proc'] = None
    _jobs['items'] = []
    if _jobs['wait']:
        _thumbs_next()
        return 0.5 if _jobs['proc'] is not None else None
    return None


def _redraw_views():
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    except Exception:
        pass


_SOURCES = '.sources.json'   # in the Caps folder: {cap name: the model in a scene it was saved from}


def _sources(d):
    try:
        with open(os.path.join(d, _SOURCES), encoding='utf-8') as fh:
            got = json.load(fh)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _lib_base(kind='caps'):
    '''My Caps as its file has it, or as the first job will make it: the shipped caps and the Caps folder's files (My
       Arrays: its presets alone, the seed merges no files for it).'''
    path = lib_path(kind)
    if os.path.exists(path):
        return _entries(path, kind)
    got = dict(_shipped(kind))
    if _KINDS[kind].moved:
        got.update(_stray(got, kind))
    return got


def _lib_queue(ops, kind='caps'):
    '''ops (cable_library.py's) for My Caps' (kind 'arrays': My Arrays') next job, made first when it isn't there yet;
       the view moved on with them, so the strip shows them straight away.'''
    st = _st(kind)
    if st['view'] is None:
        st['view'] = _lib_base(kind)
    going = list(st['queue']) + list((st['run'] or {}).get('ops', []))
    if not os.path.exists(lib_path(kind)) and not any(o.get('op') == 'seed' for o in going):
        st['queue'].append({'op': 'seed'})
    view = st['view']
    for op in ops:
        what = op.get('op')
        if what == 'save':
            have = _lib_find(op['name'], view) or op['name']
            view.pop(have, None)
            view[have] = (op['blend'], op['object'], _pic(have, kind=kind))
        elif what == 'rename':
            have = _lib_find(op['old'], view)
            if have is not None:
                view[op['new']] = view.pop(have)   # (its picture where it is till the job moves it)
        elif what == 'delete':
            have = _lib_find(op['name'], view)
            if have is not None:
                view.pop(have)
        st['queue'].append(op)
    st['gen'] += 1


def _lib_cmd(job_path):
    return [bpy.app.binary_path, '-b', '--factory-startup', '--python', _LIB_PY, '--', job_path]


def _lib_spawn(job_path):
    '''The background Blender doing a My Caps (My Arrays) job: no window, a settings folder of its own (never your
       preferences).'''
    env = dict(os.environ)
    env['BLENDER_USER_CONFIG'] = os.path.join(tempfile.gettempdir(), 'meshworks_pictures_config')
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if sys.platform == 'win32' else 0
    return subprocess.Popen(_lib_cmd(job_path), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags)


def _lib_next(kind='caps'):
    '''The queued ops' job started, when none is going (kind 'arrays': My Arrays').'''
    st = _st(kind)
    if st['proc'] is not None or not st['queue']:
        return
    K = _KINDS[kind]
    ops, st['queue'] = st['queue'], []
    st['n'] += 1
    base = os.path.join(tempfile.gettempdir(), F'meshworks_{K.job}_{os.getpid()}_{st["n"]}')
    d = _kind_dir(kind)
    job = {'kind': kind, 'lib': lib_path(kind), 'caps': d, 'pics': pics_dir(kind),
           'moved': os.path.join(d, K.moved) if K.moved else None, 'shipped': K.blend, 'shipped_pics': K.thumbs,
           'presets': sorted(_shipped(kind)), 'ops': ops, 'result': base + '.result.json', 'path': base + '.json'}
    try:
        with open(job['path'], 'w', encoding='utf-8') as fh:
            json.dump(job, fh, indent=1)
        proc = _lib_spawn(job['path'])
    except Exception as e:
        _lib_dropped(ops, e, kind)
        return
    st['proc'], st['run'] = proc, job
    if proc.poll() is not None:
        _lib_land(kind)
    elif not bpy.app.timers.is_registered(_lib_poll):
        # (persistent: a file opened meanwhile mustn't stop it)
        bpy.app.timers.register(_lib_poll, first_interval=0.3, persistent=True)


def _lib_poll():
    '''The libraries' jobs going: each landed once it's done (its next started); again in 0.3 s while one goes.'''
    going = False
    for kind in _KINDS:
        st = _st(kind)
        proc = st['proc']
        if proc is None:
            continue
        if proc.poll() is None:
            going = True
            continue
        _lib_land(kind)
        going = going or st['proc'] is not None
    return 0.3 if going else None


def _lib_land(kind='caps'):
    '''The job going done: its result read, My Caps (My Arrays) read again (the strip with it), pictures for the caps
       that have none; the next job started. The result.'''
    st = _st(kind)
    K = _KINDS[kind]
    job, st['run'], st['proc'] = st['run'], None, None
    res = {'ok': False, 'error': 'no job'}
    if job is not None:
        try:
            with open(job['result'], encoding='utf-8') as fh:
                res = json.load(fh)
        except (OSError, ValueError) as e:
            res = {'ok': False, 'error': F'no result ({e})'}
        for f in (job['result'], job['path']):
            try:
                os.remove(f)
            except OSError:
                pass
    st['last'] = res
    lib = job['lib'] if job is not None else lib_path(kind)
    _lib_cache['files'].pop(_cache_key(lib, K.prefix), None)
    if not res.get('ok'):
        # tried once more (My Caps busy in another Blender, or changed while the job ran: read again then), else
        # dropped and said on the HUD (2026-11-21: only the console said it, every op queued behind it was thrown away
        # and the HUD had said Saved already)
        ops = job['ops'] if job is not None else []
        again = [dict(o, again=1) for o in ops if not o.get('again')]
        if again:
            print(F"MeshWorks: {K.title} not changed, trying again: {res.get('error', '')}")
            st['queue'][:0] = again
        else:
            st['open'] = False
        if len(again) < len(ops):
            _lib_dropped([o for o in ops if o.get('again')], res.get('error', ''), kind)
    for n in res.get('notes', []):
        print(F'MeshWorks: {K.title}: {n}')
    if not st['queue']:
        st['view'] = None
    st['gen'] += 1
    _thumb_gen[0] += 1
    if res.get('ok') and job is not None:
        try:
            t = os.path.getmtime(lib)
        except OSError:
            t = None
        # this file's copies of the caps saved are My Caps' now: nothing to read in again (its id with it). One a
        # Q > Cable run put back on its old shape keeps its date: My Caps' comes in at the next run (2026-11-22)
        back = {o.get('name') for o in (job.get('ops') or []) if o.get('no_stamp')}
        for name in res.get('saved', []):
            if name in back:
                continue
            for ob in bpy.data.objects:
                if t is not None and ob.get('mw_cable_part') == K.tag + name and ob.library is None:
                    ob['mw_cable_part_t'] = t
                    if res.get('ids', {}).get(name):
                        ob['mw_cap_id'] = res['ids'][name]
                    if _PENDING in ob:
                        del ob[_PENDING]
        st['pics'].extend((lib, K.prefix + n, _pic(n, job['pics'])) for n in res.get('pics', []))
        if st['open']:
            st['open'] = False
            _lib_window(*_k(kind))
    if st['queue']:
        _lib_next(*_k(kind))
    elif st['pics']:
        # (drawn once no My Caps job is queued: a picture job reading My Caps beside a job replacing it made Windows
        # refuse the replace — 2026-11-21; each once, as the last job left it)
        items = {it[2]: it for it in st['pics'] if it[2] not in _jobs['failed']}
        st['pics'] = []
        _thumbs_make(list(items.values()))
    _redraw_views()
    return res


def _lib_dropped(ops, err, kind='caps'):
    '''ops My Caps (My Arrays) never got (their job failed twice, or never started): the strip back to what the file
       holds (the ops still queued on it), this file's renamed copies named back, a saved cap's copy kept as saved, and
       the Cable tool's HUD says so.'''
    st = _st(kind)
    K = _KINDS[kind]
    print(F'MeshWorks: {K.title} not saved: {err}')
    back = []
    saves = []
    for op in reversed(ops):
        if op.get('op') == 'save':
            try:
                os.remove(op['blend'])   # (its cap as Save made it: nothing reads it now)
            except OSError:
                pass
            # this file's copy keeps the shape Save gave it, under an id of its own, so My Caps' cap of that name never
            # goes back over it (2026-11-21: the next refresh put the old cap back, and the bevel Save had taken off
            # the cable's end into the cap was gone); a Save of that name again sends it to My Caps. Noted by its
            # file's date too (_DROPPED: an undo can take the id back)
            nid = uuid.uuid4().hex
            if isinstance(op.get('t'), (int, float)):
                _DROPPED[float(op['t'])] = nid
            for ob in bpy.data.objects:
                if (ob.get('mw_cable_part') == K.tag + op['name'] and ob.library is None
                        and not op.get('no_stamp')):   # (put back on its old shape by a Q > Cable run: My Caps' still)
                    ob['mw_cap_id'] = nid
            saves.append(op['name'])
            continue
        if op.get('op') != 'rename':
            continue
        old, new = op['old'], op['new']
        for ob in bpy.data.objects:
            if ob.get('mw_cable_part') == K.tag + new and ob.library is None:
                ob['mw_cable_part'] = K.tag + old
                ob.name = K.prefix + old
            elif ob.library is None and ob.get(K.saved) == new:
                ob[K.saved] = old   # (a model of yours kept as it: lib_rename)
        for sc in bpy.data.scenes:
            # (My Caps' the last cap, My Arrays' the last array part: since 2026-12-01 each its own)
            if getattr(sc, K.scene_prop, None) == new:
                setattr(sc, K.scene_prop, old)
        _image_drop(new, kind)
        back.append((new, old))
    ops_left, st['queue'] = st['queue'], []
    st['view'] = None
    if ops_left:
        _lib_queue(ops_left, kind)
    st['gen'] += 1
    line = next((s.strip() for s in reversed(str(err).splitlines()) if s.strip()), '')
    why = ('the file is in use' if 'PermissionError' in line else
           re.sub(r'^\w+(Error|Exception): ', '', line)[:60] or 'the console says why')
    _STRIP_DONE.append(('FAILED', F'{K.title} not saved: {why}', back, saves, kind))


def _lib_wait(kind='caps'):
    '''The job going (and any queued after it) done before this returns: False when it takes too long.'''
    st = _st(kind)
    while st['proc'] is not None:
        try:
            st['proc'].wait(timeout=180)
        except Exception as e:
            print(F'MeshWorks: {_KINDS[kind].title} is busy: {e}')
            return False
        _lib_land(kind)
    return True


def _lib_run_now(ops, kind='caps'):
    '''ops done before this returns (the Preferences' buttons): the job's result.'''
    st = _st(kind)
    busy = {'ok': False, 'error': F'{_KINDS[kind].title} is busy'}
    if not _lib_wait(kind):
        return busy
    st['last'] = None
    _lib_queue(ops, kind)
    _lib_next(*_k(kind))
    if not _lib_wait(kind):
        return busy
    return st['last'] or {'ok': False, 'error': 'no result'}


def lib_ensure(kind='caps'):
    '''My Caps made the first time the strip opens (in the background: the strip lists what it'll hold meanwhile); kind
       'arrays': My Arrays, the first time A's strip opens (seeded with its presets).'''
    st = _st(kind)
    if not os.path.exists(lib_path(kind)) and st['proc'] is None and not st['queue']:
        _lib_queue([], kind)
        _lib_next(*_k(kind))


def _lib_window_cmd(kind='caps'):
    exe = bpy.app.binary_path
    launcher = os.path.join(os.path.dirname(exe), 'blender-launcher.exe')
    if sys.platform == 'win32' and os.path.exists(launcher):
        exe = launcher   # (Blender as from its shortcut: no console window beside it)
    return [exe, lib_path(kind)]


def _lib_window_spawn(cmd):
    return subprocess.Popen(cmd, cwd=os.path.dirname(cmd[1]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _lib_window(kind='caps'):
    '''My Caps (My Arrays) opened in a second Blender, this one carrying on as it is; never from a background one. The
       command, or None.'''
    st = _st(kind)
    cmd = _lib_window_cmd(*_k(kind))
    st['win'] = (os.path.normcase(cmd[1]), time.monotonic())
    if bpy.app.background:
        return cmd
    try:
        _lib_window_spawn(cmd)
    except Exception as e:
        st['win'] = None
        print(F'MeshWorks: {_KINDS[kind].title} not opened: {e}')
        return None
    return cmd


def lib_open(kind='caps'):
    '''The strip's My Caps box (A's: My Arrays): My Caps in a second Blender, made first the first time. 'open',
       'later', 'held' while a Blender has it open, or 'opening' when it was opened under 10 s ago (2026-11-21: a
       second click while Blender was starting opened a second one on the same file, one's save then lost to the
       other's).'''
    st = _st(kind)
    if lib_held(kind=kind):
        return 'held'
    win = st['win']
    if win is not None and win[0] == os.path.normcase(lib_path(kind)) and time.monotonic() - win[1] < 10.0:
        return 'opening'
    if not os.path.exists(lib_path(kind)) or st['proc'] is not None or st['queue']:
        st['open'] = True
        _lib_queue([], kind)
        _lib_next(*_k(kind))
        return 'later' if st['open'] else 'open'   # (a job done at once opened it already)
    return 'open' if _lib_window(*_k(kind)) else None


def lib_held(d=None, kind='caps'):
    '''My Caps (My Arrays) open in a Blender (its window, or this one): a hold file in its folder touched in the last
       _HOLD_LIVE s.'''
    d = d or parts_dir()
    hold = _KINDS[kind].hold + ' '
    try:
        names = [f for f in os.listdir(d) if f.startswith(hold)]
    except OSError:
        return False
    now = time.time()
    for f in names:
        try:
            if now - os.path.getmtime(os.path.join(d, f)) < _HOLD_LIVE:
                return True
        except OSError:
            pass
    return False


def _open_kind():
    '''Which library is the file open in this Blender: 'caps' (My Caps), 'arrays' (My Arrays) or None.'''
    f = bpy.data.filepath
    if not f:
        return None
    f = os.path.normcase(os.path.abspath(f))
    return next((kind for kind in _KINDS if f == os.path.normcase(os.path.abspath(lib_path(kind)))), None)


def _lib_open_here(kind='caps'):
    '''My Caps (My Arrays) is the file open in this Blender.'''
    return _open_kind() == kind


def _hold_tick():
    p = _hold['path']
    if not p:
        return None
    try:
        os.utime(p, None)
    except OSError:
        try:
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(lib_path(_hold.get('kind') or 'caps'))
        except OSError:
            pass
    return _HOLD_BEAT


def _hold_on(kind='caps'):
    '''This Blender holds My Caps (My Arrays: it's open here): its hold file written, touched from now on.'''
    p = os.path.join(parts_dir(), F'{_KINDS[kind].hold} {os.getpid()}')
    if _hold['path'] and _hold['path'] != p:
        _hold_off()
    _hold['path'] = p
    _hold['kind'] = kind
    _hold_tick()
    if not bpy.app.timers.is_registered(_hold_tick):
        bpy.app.timers.register(_hold_tick, first_interval=_HOLD_BEAT, persistent=True)


def _hold_off():
    '''My Caps (My Arrays) let go here (another file open, MeshWorks off, Blender closing): its hold file gone.'''
    p, _hold['path'], _hold['seen'], _hold['ids'], _hold['kind'] = _hold['path'], None, None, None, None
    if p:
        try:
            os.remove(p)
        except OSError:
            pass


def _caps_look(prefix='Cap '):
    '''{cap: how it looks} of the caps in the open file (My Caps in its window; prefix 'Array ': My Arrays' parts):
       their points as evaluated, their materials (by name, as _same_mesh reads them) and their size; None when it
       can't be read.'''
    try:
        dg = bpy.context.evaluated_depsgraph_get()
    except Exception:
        return None
    out = {}
    n0 = len(prefix)
    for ob in bpy.data.objects:
        if ob.library is not None or ob.type != 'MESH' or not ob.name.startswith(prefix) or len(ob.name) <= n0:
            continue
        ev = ob.evaluated_get(dg)
        try:
            me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get('co', co)
            n = (len(me.vertices), len(me.edges), len(me.polygons))
            mats = tuple(re.sub(r'\.\d{3,}$', '', s.material.name) if s.material else '' for s in ob.material_slots)
        except Exception:
            continue
        finally:
            ev.to_mesh_clear()
        size = tuple(round(s, 6) for s in ob.matrix_world.to_scale())
        out[ob.name[n0:]] = hash((n, mats, size, (np.round(co, 6) + 0.0).tobytes()))
    return out


def _caps_ids(prefix='Cap '):
    '''{session id: cap id} of the open file's caps (My Caps in its window; prefix 'Array ': My Arrays' parts): which
       object had which id.'''
    return {ob.session_uid: ob['mw_cap_id'] for ob in bpy.data.objects if ob.library is None
            and ob.name.startswith(prefix) and len(ob.name) > len(prefix) and isinstance(ob.get('mw_cap_id'), str)}


@persistent
def _on_lib_load(*_a):
    '''A file opened: My Caps or My Arrays (the library box's window) held while it's open, how its caps look and their
       ids noted; any other file lets it go.'''
    kind = _open_kind()
    if kind is not None:
        _hold_on(kind)
        pre = _KINDS[kind].prefix
        _hold['seen'] = _caps_look(pre)
        _hold['ids'] = _caps_ids(pre)
    else:
        _hold_off()


@persistent
def _on_lib_save(*a):
    '''My Caps (My Arrays) about to be saved here: caps sharing an id set apart, the one that had it when the file was
       opened (or last saved) keeping it — 2026-11-21: Shift + D copies a cap's id, so the copy counted as the same cap
       in every other file (a Save over one cut it off from them, a delete and a rename swapped them).'''
    saved = a[0] if a and isinstance(a[0], str) and a[0] else bpy.data.filepath
    if not saved:
        return
    saved = os.path.normcase(os.path.abspath(saved))
    kind = next((k_ for k_ in _KINDS if saved == os.path.normcase(os.path.abspath(lib_path(k_)))), None)
    if kind is None:
        return
    pre = _KINDS[kind].prefix
    had = _hold.get('ids') or {}
    by_id = {}
    caps = sorted((o for o in bpy.data.objects if o.library is None and o.name.startswith(pre)
                   and len(o.name) > len(pre)), key=lambda o: o.name)
    for ob in caps:
        if not isinstance(ob.get('mw_cap_id'), str) or not ob['mw_cap_id']:
            # (a cap made here: an id of its own at once — 2026-11-21, it had none till a strip job ran, so every
            # file's copy of a cap of that name took it)
            ob['mw_cap_id'] = uuid.uuid4().hex
        by_id.setdefault(ob['mw_cap_id'], []).append(ob)
    for i, obs in by_id.items():
        keep = next((o for o in obs if had.get(o.session_uid) == i), obs[0])
        for o in obs:
            if o != keep:
                o['mw_cap_id'] = uuid.uuid4().hex
                if 'mw_cap_first' in o:
                    del o['mw_cap_first']   # (the original's first-use name: 2026-11-21, a copy kept it)


@persistent
def _on_lib_saved(*a):
    '''My Caps (My Arrays) saved here: the pictures of the caps changed since it was opened (or last saved) gone, so the
       strip draws them again (2026-11-21: a cap edited in this window kept its old picture); saved as another file:
       let go.'''
    kind = _open_kind()
    if kind is None:
        _hold_off()
        return
    saved = a[0] if a and isinstance(a[0], str) and a[0] else bpy.data.filepath
    if os.path.normcase(os.path.abspath(saved)) != os.path.normcase(os.path.abspath(lib_path(kind))):
        return   # (File > Save Copy: My Caps itself not written, its changes still to come)
    was = _hold['seen'] if _hold['path'] and _hold.get('kind') == kind else None
    _hold_on(kind)
    pre = _KINDS[kind].prefix
    now = _caps_look(pre)
    if was is not None and now is not None:
        d = pics_dir(kind)
        for n in set(was) | set(now):
            if was.get(n) != now.get(n):
                try:
                    os.remove(_pic(n, d))
                except OSError:
                    pass
    _hold['seen'] = now
    _hold['ids'] = _caps_ids(pre)


def _hold_again():
    '''MeshWorks turned on (or reloaded) with My Caps (My Arrays) open here: held again (2026-11-21: unregister let it
       go and only a load or a save took it again, so the strip could write My Caps under this window).'''
    if _open_kind() is not None:
        _on_lib_load()
    return None


def _image_drop(name, kind='caps'):
    '''A cap's (kind 'arrays': an array part's) picture read again next time (the strip's image of it gone).'''
    img = bpy.data.images.get(_KINDS[kind].img + name)
    if img is not None:
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass
    _thumb_gen[0] += 1


def _bake_own(ob, k, centre=False):
    '''An array's part as a cap keeps it: its own mesh (one copy, centred), its own scale on, its lowest point at 0
       along its Z, times k; centre: as My Arrays keeps a part, centred on 0 along its Z.'''
    if ob.type != 'MESH' or ob.data is None or not len(ob.data.vertices):
        return None
    me = ob.data.copy()
    if 'mw_cable_turn' in me:
        del me['mw_cable_turn']   # (saved as it's turned: that's its own shape from here)
    me.transform(Matrix.Diagonal((*ob.matrix_world.to_scale(), 1.0)))
    me.transform(Matrix.Scale(k, 4) @ Matrix.Translation((0.0, 0.0, _z_seat(me, centre))))
    return me


def lib_save(context, name):
    '''Save's OK: the cap Save picked (_SAVE_SRC) kept in My Caps as `name` (_lib_save; an array's part, A's Save: in
       My Arrays, never My Caps). Its name, or None.'''
    src = bpy.data.objects.get(_SAVE_SRC.get('ob', '')) if _SAVE_SRC.get('ob') else None
    model = bpy.data.objects.get(_SAVE_SRC.get('model') or '')
    return _lib_save(context, name, src, float(_SAVE_SRC.get('k', 1.0)), model,
                     done=('SAVED', _SAVE_SRC.get('which', 'C'), _SAVE_SRC.get('ai', 0)),
                     kind=_SAVE_SRC.get('kind', 'caps'))


def _kept_entry(model, kind='caps'):
    '''My Caps' cap a model of yours was kept as (by _keep_mine or Save) while it's still there: by this very model
       (its name as it was kept, so a Shift + D copy of it is another model, never its cap), or by 0.4.2's caps folder
       (the per-cap file kept for it then, merged into My Caps under its name). None. kind 'arrays': My Arrays' part it
       was kept as (its own tags: a model can be a cap and an array part both).'''
    saved = _KINDS[kind].saved
    try:
        if model.get(saved + '_from') == model.name:
            have = _lib_find(str(model.get(saved) or ''), kind=kind)
            if have is not None:
                return have
        cid = model.get('mw_cap_id')   # (0.4.2 kept a model's own id on it, the caps folder's .sources.json said which)
        if kind == 'caps' and isinstance(cid, str) and cid:
            key = F'{cid}|{model.name}'
            old = next((n for n, s in _sources(caps_dir()).items() if s == key), None)
            if old:
                return _lib_find(old)
    except (ReferenceError, TypeError):
        pass
    return None


def _lib_save(context, name, src, k, model=None, done=None, copy=True, kind='caps'):
    '''The cap on a cable's end src (k: scale to the cap at its own size on a radius-1 cable) kept in My Caps as `name`
       (the one of that name replaced), in the background; this file's copy of it has the new shape at once, so a
       cable on it shows it straight away (copy: one made when there's none yet). model: the model of yours it's made
       of, told the name. done: what the Cable tool running hears of it (Save's ('SAVED', which, array)). Its name, or
       None. kind 'arrays': an array's part (or a model of yours as one) kept in My Arrays the same way, centred along
       its Z as My Arrays keeps them, its copy here tagged 'arr:<name>'.'''
    K = _KINDS[kind]
    st = _st(kind)
    name = _cap_name_ok(name)
    if not name or src is None:
        return None
    centre = kind == 'arrays'
    if str(src.get('mw_cable_role', '')).startswith('arr'):
        me = _bake_own(src, k, centre)   # (an array's evaluated mesh is its copies: instances)
    else:
        me = _bake_mesh(context, src, k, centre)
    if me is None:
        return None
    have = _lib_find(name, kind=kind)
    name = have or name
    if have is None and _copy_here(name, src.get('mw_cable_src'), kind):
        # (2026-11-21: a cap deleted from My Caps, still on cables here, was taken over by a new cap of its name)
        print(F'MeshWorks: {K.noun} {name} not saved: {name} is taken')
        bpy.data.meshes.remove(me)   # (made just now)
        return None
    ob = next((o for o in bpy.data.objects if o.get('mw_cable_part') == K.tag + name and o.library is None), None)
    # (a new cap: never the id of one deleted under that name)
    cid = uuid.uuid4().hex if have is None else (ob.get('mw_cap_id') if ob is not None else None)
    # (how big it was on the cable: an end resized since is still found in it — _mods_inside)
    at = 1.0 / max(k, 1e-12)
    # the cap for the job written first, on an object of its own: nothing here has changed when it can't be written
    # (2026-11-21: a failed write left this file's copy changed, with no job to send it)
    tmp = bpy.data.objects.new(K.prefix + name, me)
    if isinstance(cid, str) and cid:
        tmp['mw_cap_id'] = cid
    tmp[_SAVED_AT] = at
    st['n'] += 1
    pre = 'save' if kind == 'caps' else 'save ' + kind   # (each library's own: never one file for two jobs)
    blend = os.path.join(_PICS_TMP, F'{pre} {_file_safe(name)} {os.getpid()} {st["n"]}.blend')
    try:
        os.makedirs(_PICS_TMP, exist_ok=True)
        bpy.data.libraries.write(blend, {tmp}, path_remap='ABSOLUTE', fake_user=True, compress=True)
        stamp = os.path.getmtime(blend)
    except Exception as e:
        print(F'MeshWorks: {K.noun} {name} not saved: {e}')
        stamp = None
    obj_name = tmp.name
    bpy.data.objects.remove(tmp)   # (made just now)
    if stamp is None:
        bpy.data.meshes.remove(me)   # (made just now)
        return None
    if ob is not None:
        _run_note(ob, stamp)   # (a Q > Cable run's: put back on a right-click — 2026-11-22)
        old, ob.data = ob.data, me
        # (its modifiers and scale are in the saved shape: 2026-11-21, left on the copy they went on top again, the
        # cap bevelled twice and twice the size)
        _cap_plain(ob)
        _mesh_gone(old, True)   # (after the tool: an undo step can still point at it)
        ob.update_tag()
        # every cable here on it made again from it (2026-11-21: an overwrite kept the same copy, so the cable's caps
        # were only resized — the other end left unedited, the Cap Scale now in the shape shrinking them). An end
        # whose own modifiers are in the saved shape has them off from then on (parts_sync, _mods_inside)
        _parts_again(ob)
    elif copy:
        ob = bpy.data.objects.new(K.prefix + name, me)
        ob['mw_cable_part'] = K.tag + name
        ob.hide_render = True   # as an appended one: only the cables' copies render
        ob.hide_select = True
        _parts_coll(context).objects.link(ob)
    else:
        bpy.data.meshes.remove(me)   # (made just now: no copy here wants it — a cable on a model of yours)
    if ob is not None:
        if have is None:
            ob['mw_cap_id'] = cid
            ob[_PENDING] = 1   # (till My Caps has it: _lib_land)
        ob['mw_cable_part_t'] = stamp
        ob[_SAVED_AT] = at
    pic = _pic(name, kind=kind)
    try:
        os.remove(pic)   # (an older picture of it: drawn again once it's in My Caps)
    except OSError:
        pass
    _jobs['failed'].discard(pic)
    _image_drop(name, kind)
    if model is not None and model.library is None:
        model[K.saved] = name   # (its name next time it's saved)
        model[K.saved + '_from'] = model.name   # (by this very model: _kept_entry)
    _lib_queue([{'op': 'save', 'name': name, 'blend': blend, 'object': obj_name, 't': stamp}], kind)
    if done is not None:
        _STRIP_DONE.append((done[0], name) + tuple(done[1:]))
    _lib_next(*_k(kind))   # (after: a job that fails at once says so after "Saved")
    return name


def lib_rename(context, old, new, kind='caps'):
    '''A double-click's rename: My Caps' `old` called `new` (in the background), this file's copy of it at once (its
       cables keep it). None, or why not. kind 'arrays': My Arrays' part.'''
    K = _KINDS[kind]
    if lib_held(kind=kind):
        return _held_msg(kind)
    new = _cap_name_ok(new)
    names = lib_names(kind)
    have = _lib_find(old, names)
    if have is None:
        return F'{old} is not in {K.title}'
    if not new:
        return 'Give it a name'
    if new == have:
        return None
    clash = _lib_find(new, names)
    if clash is not None and clash != have:
        return F'{clash} is taken'
    if any(o.get('mw_cable_part') == K.tag + new and o.library is None for o in bpy.data.objects):
        return F'{new} is taken'   # (a copy of a cap of that name, deleted, still on a cable here)
    _lib_queue([{'op': 'rename', 'old': have, 'new': new}], kind)
    for ob in bpy.data.objects:
        if ob.get('mw_cable_part') == K.tag + have and ob.library is None:
            ob['mw_cable_part'] = K.tag + new
            ob.name = K.prefix + new
        elif ob.library is None and ob.get(K.saved) == have:
            ob[K.saved] = new   # (a model of yours kept as it: still its cap — _kept_entry)
    for sc in bpy.data.scenes:
        # (the last cap used, or the last array part: since 2026-12-01 each its own library's name)
        if getattr(sc, K.scene_prop, None) == have:
            setattr(sc, K.scene_prop, new)
    _image_drop(have, kind)
    _STRIP_DONE.append(('RENAMED', have, new, kind))
    _lib_next(*_k(kind))   # (after: a job that fails at once names this file's copies back)
    return None


def lib_delete(context, name, kind='caps'):
    '''The x's OK: `name` gone from My Caps for good, its picture too (in the background); the cables using it in this
       file keep their copy. None, or why not. kind 'arrays': from My Arrays.'''
    K = _KINDS[kind]
    if lib_held(kind=kind):
        return _held_msg(kind)
    have = _lib_find(name, kind=kind)
    if have is None:
        return F'{name} is not in {K.title}'
    _lib_queue([{'op': 'delete', 'name': have}], kind)
    for ob in bpy.data.objects:
        if ob.library is None and ob.get(K.saved) == have:
            # (a model of yours kept as it: kept anew next time, never over another cap given that name since)
            for k_ in (K.saved, K.saved + '_from'):
                if k_ in ob:
                    del ob[k_]
    _image_drop(have, kind)
    _STRIP_DONE.append(('DELETED', have, kind))
    _lib_next(*_k(kind))
    return None


def lib_export(path, kind='caps'):
    '''Export Caps (Export Arrays: kind 'arrays'): My Caps, guides and all, copied to path (made first when it isn't
       there yet). The result.'''
    K = _KINDS[kind]
    st = _st(kind)
    lib = lib_path(kind)
    if os.path.exists(lib) and st['proc'] is None and not st['queue']:
        try:
            if os.path.normcase(os.path.abspath(lib)) != os.path.normcase(os.path.abspath(path)):
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                import shutil
                shutil.copy2(lib, path)
        except OSError as e:
            return {'ok': False, 'error': str(e)}
        return {'ok': True, 'exported': path, 'names': [n[len(K.prefix):] for n in _blend_parts(lib, K.prefix)]}
    return _lib_run_now([{'op': 'export', 'path': path}], kind)


def lib_import(path, kind='caps'):
    '''Import Caps (Import Arrays: kind 'arrays', the "Array <name>" objects into My Arrays): the caps in a .blend (an
       export, or any file with "Cap <name>" objects) added to My Caps; one of a name it has comes in as "<name> 2",
       one just like it isn't added again. The result.'''
    if lib_held(kind=kind):
        return {'ok': False, 'error': _held_msg(kind)}
    return _lib_run_now([{'op': 'import', 'blend': path}], kind)


def lib_restore(kind='caps'):
    '''Restore Presets: the shipped caps My Caps hasn't got (deleted) back in; one of that name is never replaced
       (kind 'arrays': My Arrays' presets).'''
    if lib_held(kind=kind):
        return {'ok': False, 'error': _held_msg(kind)}
    return _lib_run_now([{'op': 'restore'}], kind)


def caps_export(path):
    '''Export Caps: My Caps, guides and all, copied to path (made first when it isn't there yet). The result.'''
    return lib_export(path, 'caps')


def caps_import(path):
    '''Import Caps: the caps in a .blend (an export, or any file with "Cap <name>" objects) added to My Caps; one of
       a name it has comes in as "<name> 2", one just like it isn't added again. The result.'''
    return lib_import(path, 'caps')


def caps_restore():
    '''Restore Presets: the shipped caps My Caps hasn't got (deleted) back in; one of that name is never replaced.'''
    return lib_restore('caps')


def arrays_export(path):
    '''Export Arrays: My Arrays, guides and all, copied to path (made first when it isn't there yet). The result.'''
    return lib_export(path, 'arrays')


def arrays_import(path):
    '''Import Arrays: the array parts in a .blend ("Array <name>" objects) added to My Arrays, as Import Caps does.'''
    return lib_import(path, 'arrays')


def arrays_restore():
    '''Restore Presets for My Arrays: the shipped array parts it hasn't got (deleted) back in.'''
    return lib_restore('arrays')


# ─── picking ─────────────────────────────────────────────────────────────────

def _ray(region, rv3d, coord):
    ro = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    rd = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord).normalized()
    return ro, rd


def _skip(ob):
    '''Clicks pass through it: a cutter (wire / bounds), a cable (MeshWorks' own: no cable starts on one yet), a cable's
       cap or array.'''
    return (ob is None or ob.display_type in {'WIRE', 'BOUNDS'} or bool(ob.get('mw_cable'))
            or bool(ob.get('mw_cable_role')))


def _is_part(ob, mx, models=()):
    '''A hit on a cable's cap: one of the library's (they're only ever seen as a cable's copies), or a copy of a model
       of yours on a cable (not the model itself: a copy is where its matrix isn't the model's).'''
    if _lib_copy(ob):
        return True
    if ob in models:
        mw = ob.matrix_world
        return any(abs(mx[i][j] - mw[i][j]) > 1e-6 for i in range(4) for j in range(4))
    return False


def _real_meshes(context, models=()):
    for ob in context.visible_objects:
        if ob.type == 'MESH' and not _skip(ob) and not _lib_copy(ob):
            yield ob


def _ray_real(context, ro, rd):
    '''The nearest face along the ray on the meshes themselves, one object at a time (never a cable, a cap or a cutter):
       (distance, object, point, normal) or None.'''
    dg = context.evaluated_depsgraph_get()
    best = None
    for ob in _real_meshes(context):
        mw = ob.matrix_world
        try:
            inv = mw.inverted()
        except ValueError:
            continue
        d_l = inv.to_3x3() @ rd
        if d_l.length < 1e-12:
            continue
        ok, loc, nor, _fi = ob.ray_cast(inv @ ro, d_l.normalized(), depsgraph=dg)
        if not ok:
            continue
        w = mw @ loc
        t = (w - ro).dot(rd)
        if t > 0.0 and (best is None or t < best[0]):
            best = (t, ob, w, (inv.transposed().to_3x3() @ nor).normalized())
    return best


def _hit(context, region, rv3d, coord, models=()):
    '''The face under coord: {'obj', 'loc', 'nor' (world, facing the view), 'ro', 'rd'} or None. A cable, its caps
       (models: your models as caps) and cutters let the mouse through.'''
    ro, rd = _ray(region, rv3d, coord)
    dg = context.evaluated_depsgraph_get()
    origin = ro
    passed = False
    for _ in range(32):
        ok, loc, nor, _fi, obj, mx = context.scene.ray_cast(dg, origin, rd)
        if not ok:
            break
        ob = getattr(obj, 'original', obj)
        if _skip(ob) or _is_part(ob, mx, models):
            passed = True
            origin = loc + rd * max(1e-6, (loc - ro).length * 1e-6)
            continue
        if passed:
            break   # (stepping through a cap can step over a face it lies flush on: looked for below)
        n = Vector(nor).normalized()
        if n.dot(rd) > 0.0:
            n = -n   # a face seen from behind: the cable leaves towards the view
        return {'obj': ob, 'loc': Vector(loc), 'nor': n, 'ro': ro, 'rd': rd}
    if not passed:
        return None
    # something of a cable's was in the way: the meshes behind it, one at a time (Ryuu, 2026-11-04: an end dragged
    # over the cube climbed onto its own Flat Plug)
    got = _ray_real(context, ro, rd)
    if got is None:
        return None
    _t, ob, loc, n = got
    if n.dot(rd) > 0.0:
        n = -n
    return {'obj': ob, 'loc': loc, 'nor': n, 'ro': ro, 'rd': rd}


def _end_roll(context, P, n, Q, r, skip=(), dg=None, obs=None):
    '''How a flat cable's width (a cap's X) lies where it leaves P (n: its face's normal; Q: the other end): along one
       of that face's edges, so a connector sits square on it (Ryuu, 2026-11-04: his Flat Plug spun on the cube as its
       end moved) — the edge nearest across the way to Q, so the cable bends over its thin side; the face's longest
       edge when Q is straight out along n; just across the way off every face. World space; zero: nothing to go by.
       dg / obs: the depsgraph and the objects to look on (an end that follows its object: that one, and the
       depsgraph handler's own, never a new evaluation from inside it).'''
    d = Q - P
    across = n.cross(d - n * d.dot(n))
    if dg is None:
        dg = context.evaluated_depsgraph_get()
    # the face it sits on: the nearest on the meshes near it, each on its own (a cap sits flush on it: a ray through
    # the cap steps over it)
    tol = max(r, 1e-4) * 3.0
    best = None
    for ob in (_real_meshes(context) if obs is None else obs):
        if ob in skip:
            continue
        mw = ob.matrix_world
        bb = [mw @ Vector(c) for c in ob.bound_box]
        if any(P[k] < min(c[k] for c in bb) - tol or P[k] > max(c[k] for c in bb) + tol for k in range(3)):
            continue
        try:
            ok, loc, _nor, fi = ob.closest_point_on_mesh(mw.inverted() @ P, distance=tol, depsgraph=dg)
        except Exception:
            continue
        if ok:
            dist = (mw @ loc - P).length
            if best is None or dist < best[0]:
                best = (dist, ob, fi, mw)
    for _once in range(1 if best is not None else 0):
        _dist, ob, fi, mx = best
        try:
            me = ob.evaluated_get(dg).data
            vs = [mx @ me.vertices[i].co for i in me.polygons[fi].vertices]
        except Exception:
            break
        edges = [vs[(i + 1) % len(vs)] - vs[i] for i in range(len(vs))]
        edges = [e - n * e.dot(n) for e in edges]
        top = max((e.length for e in edges), default=0.0)
        cand = [e.normalized() for e in edges if top > 1e-12 and e.length > 0.25 * top]
        if not cand:
            break
        if across.length <= 1e-9 * max(1.0, d.length):
            return max(edges, key=lambda e: e.length).normalized()
        a = across.normalized()
        w = max(cand, key=lambda e: abs(e.dot(a)))
        return w if w.dot(a) >= 0.0 else -w
    return across.normalized() if across.length > 1e-12 else Vector((0.0, 0.0, 0.0))


# ─── shapes ──────────────────────────────────────────────────────────────────

def _bez(p0, p1, p2, p3, t):
    u = 1.0 - t
    return p0 * (u * u * u) + p1 * (3.0 * u * u * t) + p2 * (3.0 * u * t * t) + p3 * (t * t * t)


def _arc(A, nA, B, nB, L, n=48):
    '''The plain cable from A to B, each end leaving its face along its normal for L: n + 1 points on it.'''
    p1, p2 = A + nA * L, B + nB * L
    return [_bez(A, p1, p2, B, i / n) for i in range(n + 1)]


def _resample(pts, count):
    '''count points evenly spaced along the polyline pts (an (n, 3) array or a list of Vectors): an (count, 3) array.'''
    P = np.asarray([tuple(p) for p in pts], dtype=float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    acc = np.concatenate(([0.0], np.cumsum(seg)))
    total = acc[-1]
    if total <= 1e-12:
        return np.repeat(P[:1], count, axis=0)
    want = np.linspace(0.0, total, count)
    out = np.empty((count, 3))
    for k in range(3):
        out[:, k] = np.interp(want, acc, P[:, k])
    return out


def _poly_len(pts):
    return sum((pts[i + 1] - pts[i]).length for i in range(len(pts) - 1))


def _cable_len(ob):
    '''The cable's length as MW Cable's Curve Length has it: the curve as Blender evaluates it (each Bezier span in its
       spline's resolution_u straight steps), in the cable's own space.'''
    total = 0.0
    for sp in ob.data.splines:
        if sp.type == 'BEZIER':
            bps = sp.bezier_points
            res = max(1, sp.resolution_u)
            pts = [_bez(bps[i].co, bps[i].handle_right, bps[i + 1].handle_left, bps[i + 1].co, k / res)
                   for i in range(len(bps) - 1) for k in range(res)]
            if len(bps):
                pts.append(bps[-1].co.copy())
        else:
            pts = [Vector(p.co[:3]) for p in sp.points]
        total += _poly_len(pts)
    return total


def _spline(ob, n):
    '''ob's one Bezier spline, made anew with n points when it has another count (handles FREE: written whole).'''
    cu = ob.data
    sp = cu.splines[0] if len(cu.splines) == 1 else None
    if sp is None or sp.type != 'BEZIER' or len(sp.bezier_points) != n:
        cu.splines.clear()
        sp = cu.splines.new('BEZIER')
        sp.bezier_points.add(n - 1)
        sp.use_smooth = True
    for bp in sp.bezier_points:
        if bp.handle_left_type != 'FREE' or bp.handle_right_type != 'FREE':
            bp.handle_left_type = bp.handle_right_type = 'FREE'
    return sp


def _write(ob, co, hl, hr, res):
    '''World points and handles into ob's spline (its own space).'''
    inv = np.array(ob.matrix_world.inverted_safe())
    sp = _spline(ob, len(co))

    def loc(a):
        a = np.asarray(a, dtype=float)
        return (a @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32).ravel()
    bps = sp.bezier_points
    bps.foreach_set('co', loc(co))
    bps.foreach_set('handle_left', loc(hl))
    bps.foreach_set('handle_right', loc(hr))
    ob.data.resolution_u = res
    ob.data.update_tag()
    ob.update_tag()


def _write_arc(ob, A, nA, B, nB, L, h=0.0):
    '''The plain cable: A to B, each end leaving its face along its normal for L. h: straight out first for that long
       at both ends (through a cap that tall: a bend inside it shows through its walls — Ryuu's Sleeve, 2026-11-04),
       the arc between where those end.'''
    if h <= 0.0:
        co = [A, B]
        hl = [A - nA * (0.66 * L), B + nB * L]
        hr = [A + nA * L, B - nB * (0.66 * L)]
    else:
        A2, B2 = A + nA * h, B + nB * h
        co = [A, A2, B2, B]
        hl = [A - nA * (h / 3.0), A2 - nA * (h / 3.0), B2 + nB * L, B + nB * (h / 3.0)]
        hr = [A + nA * (h / 3.0), A2 + nA * L, B2 - nB * (h / 3.0), B - nB * (h / 3.0)]
    _write(ob, [tuple(v) for v in co], [tuple(v) for v in hl], [tuple(v) for v in hr], _ARC_RES)


def _side_dirs(A, nA, B, nB, up=None):
    '''Which way M's cables sit side by side at each end: across the run, in each end's face (unit), the same way round
       at both ends, so a copy goes from its spot at A to its spot at B without crossing the others. up: the view's up,
       for faces straight across from each other.'''
    d = B - A
    d = d.normalized() if d.length > 1e-12 else Vector((1.0, 0.0, 0.0))
    s = None
    for m in (nA + nB, nA, up, Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0))):
        if m is None or m.length < 1e-6:
            continue
        c = d.cross(m)
        if c.length > 1e-3 * m.length:
            s = c.normalized()
            break
    if s is None:
        s = Vector((1.0, 0.0, 0.0))
    out = []
    for n in (nA, nB):
        w = s - n * s.dot(n)
        if w.length < 1e-6:
            w = n.cross(d)
        if w.length < 1e-6:
            w = n.orthogonal()
        out.append(w.normalized())
    return out[0], out[1]


def _bundle_layout(count):
    '''Where a bundle's copies sit round the cable you placed, in the bundle's cross-section, one spacing between
       neighbours (Ryuu, 2026-11-11: "not ... in a line, but ... more circular"; then "two cables, they're going to be
       side by side. Three cables going to be in a triangular formation. Five's going to be in a circle ... Six going
       to be one in the middle and five around"): up to five a ring with nothing in the middle — two side by side,
       three a triangle, four a square, five a circle — the cable you placed one of them (a flat side at the bottom,
       it on that side's left end); six, it in the middle and five round it. [(x, y)] for copies 1 .. count - 1, the
       placed cable at 0.'''
    n = min(count, _MULTI_MAX)
    if n <= 1:
        return []
    if n <= 5:
        R = 0.5 / math.sin(math.pi / n)     # neighbours one spacing apart round the ring
        a0 = 1.5 * math.pi - math.pi / n    # a flat side at the bottom
        ring = [(R * math.cos(a0 + 2.0 * math.pi * k / n), R * math.sin(a0 + 2.0 * math.pi * k / n)) for k in range(n)]
        x0, y0 = ring[0]
        return [(x - x0, y - y0) for x, y in ring[1:]]
    a0 = 1.5 * math.pi - math.pi / 5.0      # six: five round it, touching it
    return [(math.cos(a0 + 2.0 * math.pi * k / 5.0), math.sin(a0 + 2.0 * math.pi * k / 5.0)) for k in range(5)]


def _bundle_reach(count, d):
    '''How far the bundle's farthest copy sits from its cable (centre to centre): what it adds to the cable's bend and
       to how far it keeps off the meshes as it drops.'''
    return d * max((math.hypot(x, y) for x, y in _bundle_layout(count)), default=0.0)


def _rmf(pts, t_first, t_last, r0):
    '''A frame along the polyline pts that turns as little as it can round it (Wang's double reflection): [(r, s)] at
       each point, r starting as r0 (made square to the first tangent), s = t x r. t_first / t_last: the way along at
       the two ends.'''
    n = len(pts)
    T = []
    for i in range(n):
        t = Vector(t_first) if i == 0 else (Vector(t_last) if i == n - 1 else pts[i + 1] - pts[i - 1])
        T.append(t.normalized() if t.length > 1e-12 else (T[-1].copy() if T else Vector((0.0, 0.0, 1.0))))
    r = Vector(r0) - T[0] * Vector(r0).dot(T[0])
    r = r.normalized() if r.length > 1e-12 else T[0].orthogonal().normalized()
    out = [(r, T[0].cross(r))]
    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = v1.dot(v1)
        if c1 > 1e-18:
            rL = r - v1 * (2.0 / c1 * v1.dot(r))
            tL = T[i] - v1 * (2.0 / c1 * v1.dot(T[i]))
            v2 = T[i + 1] - tL
            c2 = v2.dot(v2)
            r = rL - v2 * (2.0 / c2 * v2.dot(rL)) if c2 > 1e-18 else rL
        r = r - T[i + 1] * r.dot(T[i + 1])
        r = r.normalized() if r.length > 1e-12 else out[-1][0]
        out.append((r, T[i + 1].cross(r)))
    return out


def _sib_roll(cable, sib, v):
    '''An end roll of a bundle's cable (Roll A / B: v, in the cable's own axes) as its copy sib keeps it, in its own
       axes: the same way in the world, through the cable's matrix and back through the copy's — 2026-11-25: copied as
       it was, once the cable's axes weren't the copy's (MeshWorks' Origin to Cursor with a turned 3D cursor, or R, on
       the cable alone) the copies' flat ends and caps turned. v as it is where their axes are the same (give or take
       float noise) and for none (zero: the curve's own).'''
    if not any(v):
        return v
    m3, s3 = cable.matrix_world.to_3x3(), sib.matrix_world.to_3x3()
    if m3 == s3:
        return v
    tol = 1e-6 * max(abs(x) for r_ in m3 for x in r_)   # (float noise, to its own size: a small cable's too)
    if all(abs(a - b) <= tol for ra, rb in zip(m3, s3) for a, b in zip(ra, rb)):
        return v
    try:
        return s3.inverted() @ (m3 @ Vector(v))
    except ValueError:   # (a copy scaled to nothing: no way to keep it)
        return v


def _bundle_write(cable, members, count, d, pts, nA, nB):
    '''M's copies along their cable's own path pts (world): each at its place in the bundle's cross-section
       (_bundle_layout, d apart), carried along by a frame that turns as little as it can, so the bundle keeps its
       shape round every bend and as it hangs; each end square to its face as the cable's is.'''
    if not members or len(pts) < 2 or d <= 0.0:
        return
    pts = [Vector(p) for p in pts]
    wa, _wb = _side_dirs(pts[0], nA, pts[-1], nB)
    frames = _rmf(pts, nA, -nB, wa)
    lay = _bundle_layout(count)
    mod = _cable_mod(cable)
    ins = _inputs(mod) if mod is not None else {}
    rolls = {k_: tuple(ins[k_].value) for k_ in ('Roll A', 'Roll B') if k_ in ins}
    for k, sib in members:
        if not 1 <= k <= len(lay):
            continue
        x, y = lay[k - 1]
        _write_rope(sib, [p + (r * x + s * y) * d for p, (r, s) in zip(pts, frames)], nA, nB)
        smod = _cable_mod(sib)
        sins = _inputs(smod) if smod is not None else {}
        for k_, v_ in rolls.items():
            if k_ in sins:
                sins[k_].value = _sib_roll(cable, sib, v_)
        _parts_place(sib)


def _bundle_members(cable):
    '''[(k, copy)] of a bundle's cable (M), in their places' order: the ones still there.'''
    g = cable.get(_BUNDLE_KEY)
    sibs = g.get('sibs') if g is not None else None
    out = []
    for key in (list(sibs.keys()) if sibs is not None else ()):
        o = sibs.get(key)
        try:
            if _alive(o) and o.users_collection and o.get('mw_cable_bundle_of') == cable:
                out.append((int(key), o))
        except (ReferenceError, ValueError):
            pass
    return sorted(out, key=lambda e: e[0])


def _bundle_regen(cable, tidy=False):
    '''A bundle's copies shaped again round their cable as it is now (it followed its objects, settled, or was moved).
       tidy: their handles as a finished cable's.'''
    g = cable.get(_BUNDLE_KEY)
    if g is None or not len(cable.data.splines):
        return
    members = _bundle_members(cable)
    if not members:
        return
    sp = cable.data.splines[0]
    spans = max(1, len(sp.bezier_points) - 1) if sp.type == 'BEZIER' else 1
    pts = _curve_world(cable, per=max(1, 60 // spans))
    if not pts:
        return
    _A, nA, _B, nB = _ends(cable)
    _bundle_write(cable, members, int(g.get('n', len(members) + 1)), float(g.get('d', 0.0)), pts, nA, nB)
    if tidy:
        gravity = bool(cable.get('mw_cable_g', False))
        for _k, sib in members:
            _tidy_handles(sib, gravity)


def _sig_of(v):
    '''A value as something to compare: an object by its name, numbers rounded.'''
    if isinstance(v, bpy.types.ID):
        return ('id', v.name, getattr(v.library, 'filepath', None))
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return round(v, 9)
    try:
        return tuple(round(float(x), 9) for x in v)
    except TypeError:
        return repr(v)


def _write_rope(ob, P, nA, nB):
    '''The rope's points as a smooth Bezier (Catmull-Rom handles), its ends along their faces' normals.'''
    P = np.asarray(P, dtype=float)
    T = np.empty_like(P)
    T[1:-1] = (P[2:] - P[:-2]) * 0.5
    s0 = np.linalg.norm(P[1] - P[0])
    s1 = np.linalg.norm(P[-1] - P[-2])
    T[0] = np.asarray(tuple(nA)) * s0
    T[-1] = -np.asarray(tuple(nB)) * s1
    _write(ob, P, P - T / 3.0, P + T / 3.0, _ROPE_RES)


def _ends(ob):
    '''(A, nA, B, nB) of a cable, world space, read off its curve: each end's point and the way it leaves its face.'''
    mw = ob.matrix_world
    m3 = mw.to_3x3()
    sp = ob.data.splines[0]
    if sp.type == 'BEZIER':
        p0, p1 = sp.bezier_points[0], sp.bezier_points[-1]
        A, B = mw @ p0.co, mw @ p1.co
        nA, nB = m3 @ (p0.handle_right - p0.co), m3 @ (p1.handle_left - p1.co)
    else:
        q = [mw @ p.co.xyz for p in sp.points]
        A, B, nA, nB = q[0], q[-1], q[1] - q[0], q[-2] - q[-1]
    if nA.length < 1e-12:
        nA = (B - A)
    if nB.length < 1e-12:
        nB = (A - B)
    return A, nA.normalized(), B, nB.normalized()


# ─── gravity ─────────────────────────────────────────────────────────────────

def _colliders(context, lo, hi, skip=()):
    '''One world-space BVH of the visible meshes whose boxes reach into lo..hi (the room the cable can fall into).'''
    dg = context.evaluated_depsgraph_get()
    verts, tris = [], []
    for ob in context.visible_objects:
        if ob.type != 'MESH' or _skip(ob) or ob.name in skip:
            continue
        ev = ob.evaluated_get(dg)
        mw = ev.matrix_world
        bb = [mw @ Vector(c) for c in ev.bound_box]
        if any(max(p[k] for p in bb) < lo[k] or min(p[k] for p in bb) > hi[k] for k in range(3)):
            continue
        try:
            me = ev.to_mesh()
        except RuntimeError:
            continue
        try:
            me.calc_loop_triangles()
            nv, nt = len(me.vertices), len(me.loop_triangles)
            if nv == 0 or nt == 0:
                continue
            co = np.empty(nv * 3)
            me.vertices.foreach_get('co', co)
            co = co.reshape(-1, 3)
            M = np.array(mw)
            co = co @ M[:3, :3].T + M[:3, 3]
            tv = np.empty(nt * 3, dtype=np.int64)
            me.loop_triangles.foreach_get('vertices', tv)
            base = len(verts)
            verts.extend(map(tuple, co))
            tris.extend(map(tuple, tv.reshape(-1, 3) + base))
        finally:
            ev.to_mesh_clear()
    if not tris:
        return None
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


class _Rope:
    '''A hanging cable: points joined by stiff links, each end held straight out of its face for `lead`, falling under
       gravity and kept `radius` off the meshes. Position-based (Verlet steps, links solved red / black), stepped from
       the tool's timer, so it drops and settles live.'''

    def __init__(self, A, nA, B, nB, start_pts, length, lead, radius, down, bvh, rcol=None, rmin=0.0):
        self.A, self.nA, self.B, self.nB = Vector(A), Vector(nA), Vector(B), Vector(nB)
        self.r = max(1e-6, radius)
        self.rc = self.r if rcol is None else max(1e-6, rcol)   # how far it keeps off the meshes
        self.rmin = rmin                                         # its tightest bend
        self.down = np.asarray(tuple(down), dtype=float)
        self.bvh = bvh
        self.damp = 0.985
        self.fric = 0.35       # grip on a surface: more and the spare length froze into squiggles on the floor
        self.bend = 0.35       # stiffness: less and a long cable lying down buckled into tight waves
        self.set(length, lead, start_pts)

    def set(self, length, lead, pts=None):
        '''A new length / lead (the next steps settle into it), the points carried over (or pts).'''
        self.length = length
        self.lead = lead
        N = int(min(80, max(16, round(length / max(3.0 * self.r, 1e-9)))))
        src = self.P if pts is None else pts
        self.N = N
        self.s = length / N
        ka = int(min(N // 3, max(1, round(lead / self.s))))
        self.ka = self.kb = ka
        P = _resample(src, N + 1)
        Q = P.copy() if pts is not None or not hasattr(self, 'Q') else _resample(self.Q, N + 1)
        self.P, self.Q = P, Q
        w = np.ones(N + 1)
        w[:ka + 1] = 0.0
        w[N - ka:] = 0.0
        self.w = w
        self.free = np.nonzero(w > 0.0)[0]
        self.edges = (np.arange(0, N, 2), np.arange(1, N, 2))
        i2 = np.arange(N - 1)
        self.bends = (i2[(i2 % 4) < 2], i2[(i2 % 4) >= 2])
        self.g = self.down * (length / 7200.0)   # per step: about half a second to fall its own half length
        self.vmax = max(0.6 * self.rc, 0.35 * self.s)
        self.still = 0
        self.ticks = 0
        self._pin()

    def _bend_limit(self, passes=3):
        '''No point turns the cable sharper than a bend of radius rmin: a cable can't bend tighter than it's thick (Ryuu,
           2026-11-04: "you cannot bend this first cable so rapidly. It's going to break"). A free point at too sharp a
           turn goes towards the middle of its neighbours; at the end of a stiff part (held) the next free point swings
           round, as far as the turn allowed and no further. (It swung half way to straight on: past the turn allowed
           when that's wide — long links, a thin cable — and gravity took it back each step, so a thin cable hanging
           from a stiff part never settled, its first point twitching a tenth of a metre a step: 2026-11-05.)'''
        if self.rmin <= 0.0 or self.N < 2:
            return
        P, w = self.P, self.w
        th = min(0.5 * math.pi, self.s / self.rmin)   # the turn allowed between two links
        cmax = math.cos(th)
        ct, st = math.cos(0.98 * th), math.sin(0.98 * th)   # (swung to a hair inside it)
        i = np.arange(1, self.N)
        for _ in range(passes):
            a = P[i] - P[i - 1]
            b = P[i + 1] - P[i]
            la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            ok = (la > 1e-12) & (lb > 1e-12)
            c = np.ones_like(la)
            c[ok] = np.einsum('ij,ij->i', a[ok], b[ok]) / (la[ok] * lb[ok])
            sharp = ok & (c < cmax)
            if not sharp.any():
                return
            soft = sharp & (w[i] > 0.0)
            j = i[soft]
            if len(j):
                k = np.minimum(1.0, 0.1 + np.clip((cmax - c[soft]) / (1.0 + cmax), 0.0, 1.0))[:, None]
                P[j] += ((P[j - 1] + P[j + 1]) * 0.5 - P[j]) * k
            for jj in i[sharp & (w[i] == 0.0)]:
                for nb, prev in ((jj + 1, jj - 1), (jj - 1, jj + 1)):
                    if 0 <= nb <= self.N and w[nb] > 0.0:
                        u = P[jj] - P[prev]
                        v = P[nb] - P[jj]
                        ul, vl = float(np.linalg.norm(u)), float(np.linalg.norm(v))
                        if ul <= 1e-12 or vl <= 1e-12:
                            continue
                        u = u / ul
                        side = v / vl - u * float(np.dot(u, v / vl))   # the way it turns, square to straight on
                        sl = float(np.linalg.norm(side))
                        if sl <= 1e-9:   # (straight back on itself: round the way down)
                            side = self.down - u * float(np.dot(u, self.down))
                            sl = float(np.linalg.norm(side))
                            if sl <= 1e-9:
                                continue
                        P[nb] = P[jj] + (u * ct + side * (st / sl)) * vl

    def _pin(self):
        s, N = self.s, self.N
        for i in range(self.ka + 1):
            self.P[i] = self.Q[i] = tuple(self.A + self.nA * (i * s))
        for j in range(self.kb + 1):
            self.P[N - j] = self.Q[N - j] = tuple(self.B + self.nB * (j * s))

    def _links(self, idx, off, rest, k=1.0):
        '''Points idx and idx + off pulled to `rest` apart (k of the way), the held ones left where they are. No two
           pairs in one call share a point, so they're all solved at once.'''
        P, w = self.P, self.w
        jdx = idx + off
        d = P[jdx] - P[idx]
        ln = np.linalg.norm(d, axis=1)
        wa, wb = w[idx], w[jdx]
        ws = wa + wb
        ok = (ws > 0.0) & (ln > 1e-12)
        f = np.zeros_like(ln)
        f[ok] = k * (ln[ok] - rest) / (ln[ok] * ws[ok])
        c = d * f[:, None]
        P[idx] += c * wa[:, None]
        P[jdx] -= c * wb[:, None]

    def _tethers(self):
        '''No point further from either end's last held point than the cable between them is long: the links alone
           stretch a little under their own weight (a longer cable, a deeper sag).'''
        P, s, idx = self.P, self.s, self.free
        if not len(idx):
            return
        for k, reach in ((self.ka, idx - self.ka), (self.N - self.kb, (self.N - self.kb) - idx)):
            d = P[idx] - P[k]
            ln = np.linalg.norm(d, axis=1)
            lim = reach * s
            over = ln > lim
            if over.any():
                P[idx[over]] = P[k] + d[over] * (lim[over] / ln[over])[:, None]

    def _collide(self):
        bvh = self.bvh
        if bvh is None:
            return
        P, Q, r = self.P, self.Q, self.rc
        lim = 2.0 * r + self.vmax
        keep = 1.0 - self.fric
        for i in self.free:
            p = Vector(P[i])
            loc, nor, _f, dist = bvh.find_nearest(p, lim)
            if loc is None:
                continue
            d = p - loc
            if d.dot(nor) < 0.0:
                q = loc + nor * r           # through the surface: back out on its front
            elif dist < r:
                q = loc + (d / dist if dist > 1e-12 else nor) * r
            else:
                continue
            P[i] = tuple(q)
            v = np.asarray(tuple(q)) - Q[i]
            Q[i] = np.asarray(tuple(q)) - v * keep   # it slides on less: friction

    def step(self, subs=4, iters=24):
        '''subs time steps; True once it has settled: next to nothing moved over a whole step, twenty steps running.
           (Measured over the whole step, not its last time step: a point at the end of a stiff part can swing to and
           fro within one, and it never counted as settled — 2026-11-05, a turned cube's cable kept stepping.)'''
        P, Q = self.P, self.Q
        free = self.free
        rest2 = 2.0 * self.s
        start = P.copy()
        for _ in range(subs):
            V = (P - Q) * self.damp
            sp = np.linalg.norm(V, axis=1)
            over = sp > self.vmax
            if over.any():
                V[over] *= (self.vmax / sp[over])[:, None]
            Q[:] = P
            P[free] += V[free] + self.g
            for _ in range(iters):
                self._links(self.edges[0], 1, self.s)
                self._links(self.edges[1], 1, self.s)
            for idx in self.bends:
                self._links(idx, 2, rest2, self.bend)   # stiffness: it bends round, never kinks
            self._tethers()
            self._bend_limit()
            self._collide()
        self.ticks += 1
        moved = float(np.max(np.linalg.norm(P - start, axis=1))) / subs if len(P) else 0.0   # (a time step's worth)
        self.still = self.still + 1 if moved < 6e-5 * self.length else 0
        return self.still >= 20 or self.ticks > 900


# ─── parented: each end follows the object it sits on ────────────────────────
# (Ryuu, 2026-11-05: "by default, I would like this to be parented to the objects I'm slapping them onto ... when I
# attach a cable to the cube and I move the cube, I want this cable to be moving with the cube in a kind of like a
# loose way"; "I wanted this to be by default parented, and there's going to be a toggle that we can toggle on to
# unparent them".) A cable's two ends can sit on two objects, so it isn't a Blender parent: each end is kept in the
# space of the object it's on (ob['mw_cable_end_a'] / '_b': that object, the point, the way out of its face, and the
# object's matrix when the cable was last shaped to it). When one of those objects moves (G, R, S: a depsgraph update),
# that end goes with it and the cable is shaped again between its ends before the step is drawn: a plain one's arc
# anew; a dropped one carried along (each point by its share of the two ends' moves) and hanging again, its rope
# stepped from a timer till it settles. Moved together with its objects, it's already right; the cable moved by itself,
# its ends keep where they are now on their objects (a child moved under its parent). W in the tool parents /
# unparents a cable (ob['mw_cable_follow']); new cables are parented.

_FOLLOW = {'ropes': {}, 'active': set(), 'bvh': {}, 'tool': set(), 'busy': False}
# ropes: cable session_uid -> its _Rope while it settles; active: the names of the cables settling; bvh: mesh
# session_uid -> its own BVH (in its own space); tool: the cable a tool run has in hand (never shaped from here)
_END_KEYS = ('mw_cable_end_a', 'mw_cable_end_b')


def _flat(m):
    return [float(m[i][j]) for i in range(4) for j in range(4)]


def _same_mat(m, flat, eps=1e-6):
    '''Matrix m is the one kept as flat (16 numbers), give or take float noise.'''
    if flat is None:
        return False
    try:
        if len(flat) != 16:
            return False
        tol = eps * max(1.0, max(abs(float(x)) for x in flat))
        return all(abs(m[i][j] - float(flat[4 * i + j])) <= tol for i in range(4) for j in range(4))
    except (TypeError, ValueError):
        return False


def _near(a, b):
    '''Two ends (point, way out) the same, give or take float noise.'''
    return (a[0] - b[0]).length <= 1e-5 * max(1.0, a[0].length) and (a[1] - b[1]).length <= 1e-4


def anchor_set(cable, end, obj, P, n):
    '''End 'a' / 'b' of the cable kept on obj: P (world) and n (world, out of its face) in obj's own space, with obj's
       matrix now (and a few of its vertices, _verts_keep). obj None: that end on nothing (it stays where it is).'''
    key = 'mw_cable_end_' + end
    mw = obj.matrix_world if obj is not None else None
    try:
        inv = mw.inverted() if mw is not None else None
    except ValueError:
        inv = None   # (scaled to nothing)
    if inv is None:
        if key in cable:
            del cable[key]
        return
    nl = mw.to_3x3().transposed() @ Vector(n)   # (a normal: back through the matrix's transpose)
    nl = nl.normalized() if nl.length > 1e-12 else Vector((0.0, 0.0, 1.0))
    g = {'on': obj, 'at': tuple(inv @ Vector(P)), 'n': tuple(nl), 'm': _flat(mw)}
    _verts_keep(g, obj, cable.get(key))
    cable[key] = g


def anchor_obj(cable, end):
    '''The object end 'a' / 'b' is kept on, or None.'''
    g = cable.get('mw_cable_end_' + end)
    try:
        return g.get('on') if g is not None else None
    except (AttributeError, ReferenceError):
        return None


def _anchor_world(cable, end):
    '''(object, point, way out of its face, the object's matrix now), world, of an end kept on an object; None when
       it's on nothing.'''
    g = cable.get('mw_cable_end_' + end)
    if g is None:
        return None
    try:
        obj = g.get('on')
        at, nl = Vector(tuple(g['at'])), Vector(tuple(g['n']))
    except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
        return None
    if obj is None:
        return None
    mw = obj.matrix_world
    try:
        n = mw.inverted().transposed().to_3x3() @ nl
    except ValueError:
        return None
    return obj, mw @ at, (n.normalized() if n.length > 1e-12 else Vector((0.0, 0.0, 1.0))), mw


def _stamp(cable):
    '''The cable as it now stands on its objects: their matrices and its own kept, so the next move of either shows.'''
    for key in _END_KEYS:
        g = cable.get(key)
        obj = g.get('on') if g is not None else None
        if obj is not None:
            g['m'] = _flat(obj.matrix_world)
            _verts_keep(g, obj)
    cable['mw_cable_m'] = _flat(cable.matrix_world)


def _cables_on(obj):
    '''The cables with an end kept on obj that follow their objects (as the follow handler takes them).'''
    if obj is None or not bpy.data.curves:
        return []
    out = []
    for ob in bpy.data.objects:
        if (ob.type != 'CURVE' or not ob.get('mw_cable') or ob.library is not None or not ob.get('mw_cable_follow', 1)
                or ob.session_uid in _FOLLOW['tool'] or not len(ob.data.splines)):
            continue   # (as the follow handler: a cable set not to follow stays)
        if anchor_obj(ob, 'a') == obj or anchor_obj(ob, 'b') == obj:
            out.append(ob)
    return out


def _normal_by(m, n):
    '''A face's way out n (an object's own space) taken through m, a change in that space: m's inverse transpose; n as
       it was where m squashes it.'''
    m3 = m.to_3x3()
    try:
        w = m3.inverted().transposed() @ n
    except ValueError:
        w = m3 @ n
    return w.normalized() if w.length > 1e-12 else n


def _reshape_on(ob, dg, obj):
    '''Cable ob shaped again between its ends as they're kept now (one on obj, whose mesh moved), on dg; stamped.'''
    ea, eb = _anchor_world(ob, 'a'), _anchor_world(ob, 'b')
    A, nA, B, nB = _ends(ob)
    tA = (ea[1], ea[2]) if ea is not None else (A, nA)
    tB = (eb[1], eb[2]) if eb is not None else (B, nB)
    try:
        _follow_shape(bpy.context.scene, bpy.context.view_layer, dg, ob, tA[0], tA[1], tB[0], tB[1],
                      (ea[0] if ea is not None else None, eb[0] if eb is not None else None))
    except Exception as e:
        print(F'MeshWorks: {ob.name} not moved with {obj.name}: {e}')
    _stamp(ob)


def mesh_moved(obj, move, each=None):
    '''obj's mesh moved inside it by `move` (a matrix in obj's own space), its matrix as it was — Ctrl+click Q > Array's
       radius drag and X: every cable end kept on obj goes with its spot on the mesh, the cable shaped again there, as
       when obj itself moves (_follow_check). each(cable, end key, at): that end's own move instead (an end on one of a
       ring's copies goes with its copy), None for `move`; asked after the update below. A move of the matrix alone is
       the follow handler's. Returns where each end on obj is kept now, as ends_kept reads them.'''
    obs = _cables_on(obj)
    out = {}
    if not obs:
        return out
    # one update first, before an end is read (2026-12-04): what went with the mesh by its parent inverse (a knob
    # parented to the part) has its matrix now — read before it, a far end on the knob was shaped to where the knob had
    # been and stamped there for good; the follow handler shapes the cables on those children in it. Every cable here
    # is shaped on this one evaluation (it was one per cable).
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in obs:
        hit = False
        for key in _END_KEYS:
            g = ob.get(key)
            try:
                if g is None or g.get('on') != obj:
                    continue
                at, n = Vector(tuple(g['at'])), Vector(tuple(g['n']))
                m = each(ob, key, at) if each is not None else None
                m = move if m is None else m
                at2, n2 = m @ at, _normal_by(m, n)
                if at2 != at or n2 != n:   # (else not moved: X turned the copies, the part itself stayed)
                    g['at'], g['n'] = tuple(at2), tuple(n2)
                    hit = True
                out[(ob.name, key)] = (tuple(g['at']), tuple(g['n']))
            except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
                continue
        if hit:
            _reshape_on(ob, dg, obj)
    return out


def ends_kept(obj):
    '''Where each following cable's end on obj is kept now, obj's own space: {(cable name, end key): (at, n)}.'''
    out = {}
    for ob in _cables_on(obj):
        for key in _END_KEYS:
            g = ob.get(key)
            try:
                if g is not None and g.get('on') == obj:
                    out[(ob.name, key)] = (tuple(g['at']), tuple(g['n']))
            except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
                continue
    return out


def ends_put(obj, kept):
    '''The ends ends_kept read put back on obj just so, their cables shaped again there on one update (Ctrl+click
       Q > Array's right-click). Put back, not moved back by what moved them: an end something has put back meanwhile
       (as an undo does) isn't moved twice.'''
    obs = [ob for ob in _cables_on(obj) if (ob.name, 'mw_cable_end_a') in kept or (ob.name, 'mw_cable_end_b') in kept]
    if not obs:
        return
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in obs:
        hit = False
        for key in _END_KEYS:
            was = kept.get((ob.name, key))
            g = ob.get(key)
            try:
                if was is None or g is None or g.get('on') != obj:
                    continue
                if tuple(g['at']) == tuple(was[0]) and tuple(g['n']) == tuple(was[1]):
                    continue   # (where it was kept: the cable with it)
                g['at'], g['n'] = was
                hit = True
            except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
                continue
        if hit:
            _reshape_on(ob, dg, obj)


# Ctrl+A > Scale / Rotation, an origin moved (Blender's Set Origin, MeshWorks' Origin to Cursor) and MeshWorks' own
# Apply Scale (Q > Bevel, Q > Solidify, the first Q > Array, Q > Bool, a BoolWorks cut) give an object a new matrix and
# its mesh the change back: its surface stays where it was. Each end keeps a few of its object's own vertices (by index,
# where they lie in the object, and its vertex count) to tell that from a move (_rebased).

def _far_verts(me):
    '''Four of mesh me's vertices far apart and not in one plane (three not in a line on a flat mesh): their indices;
       None without three not in a line.'''
    n = len(me.vertices)
    if n < 3:
        return None
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3).astype(np.float64)
    d = co - co[0]
    i0 = int(np.argmax(np.einsum('ij,ij->i', d, d)))
    d = co - co[i0]
    dd = np.einsum('ij,ij->i', d, d)
    i1 = int(np.argmax(dd))
    span = math.sqrt(float(dd[i1]))
    if span < 1e-12:
        return None
    u = d[i1] / span
    p = d - np.outer(d @ u, u)
    pp = np.einsum('ij,ij->i', p, p)
    i2 = int(np.argmax(pp))
    if math.sqrt(float(pp[i2])) <= 1e-6 * span:
        return None   # (all in a line)
    w = np.cross(d[i1], d[i2])
    h = np.abs(d @ (w / np.linalg.norm(w)))
    i3 = int(np.argmax(h))
    return [i0, i1, i2] + ([i3] if float(h[i3]) > 1e-6 * span else [])


def _verts_keep(g, obj, old=None):
    '''End g kept with a few of obj's own vertices (_far_verts): their indices, where they lie in obj now and its
       vertex count. The indices it had (old: the end as it was, else g itself) while it's on the same object and the
       count holds, so a move never looks for them again. None kept off a mesh.'''
    me = obj.data if obj.type == 'MESH' else None
    n = len(me.vertices) if me is not None else 0
    src = g if old is None else old
    try:
        idx = [int(i) for i in src['vi']] if src.get('on') == obj and int(src['vn']) == n else None
    except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
        idx = None
    if not idx or min(idx) < 0 or max(idx) >= n:
        idx = _far_verts(me) if n >= 3 else None
    if not idx:
        for k in ('vi', 'vl', 'vn'):
            if k in g:
                del g[k]
        return
    vs = me.vertices
    g['vi'] = idx
    g['vl'] = [float(c) for i in idx for c in vs[i].co]
    g['vn'] = n


def _verts_fresh(cable, meshes=None):
    '''The vertices cable's ends keep taken again where they lie now (a mesh changed: Edit Mode left, a modifier
       applied; a file opened, an undo): only on an object that hasn't moved since (its matrix the one kept), so a move
       or re-base still to be seen is read against the ones from before. meshes: only the ends on those.'''
    for key in _END_KEYS:
        g = cable.get(key)
        try:
            obj = g.get('on') if g is not None else None
            if (obj is not None and obj.type == 'MESH' and (meshes is None or obj.data in meshes)
                    and _same_mat(obj.matrix_world, g.get('m'))):
                _verts_keep(g, obj)
        except ReferenceError:
            continue


def _rebased(g, obj):
    '''End g's object has a new matrix (not g's 'm') and its mesh took the change back: the vertices the end keeps have
       changed in the object but lie where they did in the world, give or take float noise. A move (G, R, S) never
       changes the mesh; an end kept without them (before 2026-11-20) is never re-based.'''
    try:
        idx = [int(i) for i in g['vi']]
        was = [float(c) for c in g['vl']]
        n = int(g['vn'])
        m = [float(c) for c in g['m']]
    except (KeyError, TypeError, ValueError):
        return False
    me = obj.data if obj.type == 'MESH' else None
    if (me is None or len(me.vertices) != n or not idx or len(was) != 3 * len(idx) or len(m) != 16
            or min(idx) < 0 or max(idx) >= n):
        return False
    m0 = Matrix((m[0:4], m[4:8], m[8:12], m[12:16]))
    mw = obj.matrix_world
    vs = me.vertices
    changed, off, far = False, 0.0, 0.0
    for k, i in enumerate(idx):
        L, v = Vector(was[3 * k:3 * k + 3]), vs[i].co
        changed = changed or tuple(v) != tuple(L)
        w = m0 @ L
        off = max(off, (mw @ v - w).length)
        far = max(far, w.length)
    # (the noise: a few float steps of the largest coordinates in play, the points and both origins)
    return changed and off <= 1e-5 * (1.0 + far + m0.translation.length + mw.translation.length)


def _meshes_seen(vl):
    '''The view layer's visible meshes a cable can sit on or touch (not a cutter, a cable or one of the caps).'''
    for ob in vl.objects:
        if ob.type == 'MESH' and not _skip(ob) and not _lib_copy(ob) and ob.visible_get(view_layer=vl):
            yield ob


def _box(ob):
    mw = ob.matrix_world
    bb = [mw @ Vector(c) for c in ob.bound_box]
    return (Vector([min(c[k] for c in bb) for k in range(3)]), Vector([max(c[k] for c in bb) for k in range(3)]))


def _min_scale(m):
    s = m.to_scale()
    return max(1e-12, min(abs(s.x), abs(s.y), abs(s.z)))


def _find_on(vl, dg, P, r):
    '''The mesh an end at P sits on: its surface within a quarter of the cable's radius (the nearest), or None.'''
    tol = max(1e-4, 0.25 * r)
    best = None
    for ob in _meshes_seen(vl):
        lo, hi = _box(ob)
        if any(P[k] < lo[k] - tol or P[k] > hi[k] + tol for k in range(3)):
            continue
        mw = ob.matrix_world
        try:
            ok, loc, _n, _fi = ob.closest_point_on_mesh(mw.inverted() @ P, distance=tol / _min_scale(mw), depsgraph=dg)
        except Exception:
            continue
        if ok:
            d = (mw @ loc - P).length
            if d <= tol and (best is None or d < best[0]):
                best = (d, ob)
    return best[1] if best is not None else None


def _cap_height(cap, k, r, cap_s):
    '''How tall a cap stands off its face on a cable (world): as the tool's _cap_h, from the cable's own inputs.'''
    if cap is None:
        return 0.0
    try:
        zs = [c[2] for c in cap.bound_box]
        s = cap.matrix_world.to_scale().z
    except (AttributeError, ReferenceError):
        return 0.0
    return max(0.0, (max(zs) - min(zs)) * s * k * r * cap_s)


def _rope_len_of(A, nA, B, nB, r, cap_h, lead, slack):
    '''(lead, length) of a dropped cable: how far each end runs straight out of its face (never shorter than a cap:
       straight in it), and the rope's length, the straight path between those plus the slack Tension leaves it.'''
    chord = (B - A).length
    lead = max(r, cap_h, min(lead, 0.45 * chord))
    ea, eb = A + nA * lead, B + nB * lead
    base = (eb - ea).length + 2.0 * lead
    return lead, max(base * 1.001, base * (1.0 + slack))


def _spec(ob):
    '''A cable's values as the tool left them (its modifier's inputs and its own properties), to shape it outside the
       tool; None when it has no MW Cable on it.'''
    mod = _cable_mod(ob)
    ins = _inputs(mod) if mod is not None else {}
    if 'Radius' not in ins:
        return None
    r = max(1e-6, float(ins['Radius'].value))
    prof = int(ins['Profile'].value) if 'Profile' in ins else 0
    cap = ins['Cap'].value if 'Cap' in ins else None
    cap_h = _cap_height(cap, float(ins['Cap Base'].value) if 'Cap Base' in ins else 1.0, r,
                        float(ins['Cap Scale'].value) if 'Cap Scale' in ins else 1.0)
    skip = {o for o in (cap, ins['Part'].value if 'Part' in ins else None,
                        ins['Part 2'].value if 'Part 2' in ins else None) if o is not None}
    g = ob.get(_BUNDLE_KEY)   # (a bundle, M: it bends and keeps off the meshes as the whole bundle)
    ext = _bundle_reach(int(g.get('n', 1)), float(g.get('d', 0.0))) if g is not None else 0.0
    return {'ins': ins, 'r': r, 'prof': prof, 'cap_h': cap_h, 'skip': skip,
            'L': float(ob.get('mw_cable_d', 0.0)), 'lead': float(ob.get('mw_cable_lead', 0.0)),
            'g': bool(ob.get('mw_cable_g', False)),
            'slack': min(1.0, max(0.0, float(ob.get('mw_cable_slack', 0.2)))),
            'rmin': 1.15 * r + ext, 'rcol': r * (0.35 if prof in _FLAT else 1.0) + ext}


def _curve_world(ob, per=8):
    '''The cable as it is now: points along its curve, world (None without a Bezier spline).'''
    sp = ob.data.splines[0] if len(ob.data.splines) else None
    if sp is None or sp.type != 'BEZIER' or len(sp.bezier_points) < 2:
        return None
    mw = ob.matrix_world
    bps = sp.bezier_points
    out = []
    for i in range(len(bps) - 1):
        a, b = bps[i], bps[i + 1]
        for k in range(per):
            out.append(mw @ _bez(a.co, a.handle_right, b.handle_left, b.co, k / per))
    out.append(mw @ bps[-1].co)
    return out


def _tidy_handles(ob, gravity):
    '''Its handles as a finished cable has them: Auto in the middle of a dropped one, Aligned elsewhere (a plain
       cable's inner points end its straight runs out of the caps: kept as written).'''
    sp = ob.data.splines[0] if len(ob.data.splines) else None
    if sp is None or sp.type != 'BEZIER':
        return
    bps = sp.bezier_points
    for i, bp in enumerate(bps):
        t = ('AUTO' if gravity else 'ALIGNED') if 0 < i < len(bps) - 1 else 'ALIGNED'
        bp.handle_left_type = bp.handle_right_type = t


def _obj_bvh(ob, dg):
    '''ob's own BVH: its evaluated mesh in its own space, so it stays right wherever ob moves; kept till its geometry
       changes (the depsgraph handler drops it).'''
    key = ob.session_uid
    if key in _FOLLOW['bvh']:
        return _FOLLOW['bvh'][key]
    try:
        bvh = BVHTree.FromObject(ob, dg)
    except Exception:
        bvh = None
    _FOLLOW['bvh'][key] = bvh
    return bvh


class _Colliders:
    '''The meshes near a dropped cable as one BVH to its rope (find_nearest, world): each its own BVH in its own space
       with its matrix as it is now, so the object a cable follows is never where it was.'''

    def __init__(self, items):
        self.items = items   # [(bvh, matrix, inverse, normal matrix, smallest scale, box lo, box hi)]

    def find_nearest(self, p, lim):
        best = None
        for bvh, mw, inv, n3, smin, lo, hi in self.items:
            if (p[0] < lo[0] - lim or p[0] > hi[0] + lim or p[1] < lo[1] - lim or p[1] > hi[1] + lim
                    or p[2] < lo[2] - lim or p[2] > hi[2] + lim):
                continue
            loc, nor, idx, _d = bvh.find_nearest(inv @ p, lim / smin)
            if loc is None:
                continue
            w = mw @ loc
            d = (w - p).length
            if d <= lim and (best is None or d < best[3]):
                best = (w, (n3 @ nor).normalized(), idx, d)
        return best if best is not None else (None, None, None, None)


def _colliders_near(vl, dg, pts, reach):
    '''_Colliders of the visible meshes whose boxes reach into the room round pts (grown by reach: where the cable can
       hang).'''
    lo = Vector([min(p[k] for p in pts) - reach for k in range(3)])
    hi = Vector([max(p[k] for p in pts) + reach for k in range(3)])
    items = []
    for ob in _meshes_seen(vl):
        blo, bhi = _box(ob)
        if any(bhi[k] < lo[k] or blo[k] > hi[k] for k in range(3)):
            continue
        mw = ob.matrix_world.copy()
        try:
            inv = mw.inverted()
        except ValueError:
            continue
        bvh = _obj_bvh(ob, dg)
        if bvh is not None:
            items.append((bvh, mw, inv, inv.transposed().to_3x3(), _min_scale(mw), blo, bhi))
    return _Colliders(items)


def _roll_write(ob, sp, A, nA, B, nB, dg, on=(None, None)):
    '''Each end square to its face again (Roll A / B), as the tool sets them (_apply_roll), on the object it's on.'''
    ins = sp['ins']
    if 'Roll A' not in ins:
        return
    to_ob = ob.matrix_world.inverted().to_3x3()
    for name, P, n, Q, obj in (('Roll A', A, nA, B, on[0]), ('Roll B', B, nB, A, on[1])):
        w = _end_roll(None, P, n, Q, sp['r'], sp['skip'], dg=dg, obs=() if obj is None else (obj,))
        off = float(ob.get('mw_cable_roll_' + name[-1].lower(), 0.0))
        if off and w.length > 0.0:
            w = w * math.cos(off) + n.cross(w) * math.sin(off)   # R: turned from there, round the normal
        ins[name].value = to_ob @ w if w.length > 0.0 else w


def reframe(ob, m):
    '''Cable ob's own axes just changed, its curve given the change m back (each point p -> m @ p, where it lies in the
       world kept: MeshWorks' Origin to Cursor): its end rolls (Roll A / B, kept in those axes) take m too — 2026-11-20:
       left as they were, a turned 3D cursor turned a flat cable on its ends and spun its caps.'''
    mod = _cable_mod(ob) if is_cable(ob) else None
    ins = _inputs(mod) if mod is not None else {}
    m3 = m.to_3x3()
    for name in ('Roll A', 'Roll B'):
        if name in ins and Vector(ins[name].value).length > 0.0:   # (none: the curve's own, nothing to turn)
            ins[name].value = m3 @ Vector(ins[name].value)


def _follow_timer():
    if not bpy.app.timers.is_registered(_follow_tick):
        bpy.app.timers.register(_follow_tick, first_interval=_TICK)


def _rope_carry(rope, A, nA, B, nB, length, lead):
    '''The rope carried with its ends to A / B: each point by its share of the two ends' moves (and its last place
       too: no swing put into it), so it never stretches over the gap, only hangs again; then held at the new ends.'''
    dA = np.asarray(tuple(Vector(A) - rope.A), dtype=float)
    dB = np.asarray(tuple(Vector(B) - rope.B), dtype=float)
    t = np.linspace(0.0, 1.0, len(rope.P))[:, None]
    carry = dA * (1.0 - t) + dB * t
    rope.P += carry
    rope.Q += carry
    rope.A, rope.nA, rope.B, rope.nB = Vector(A), Vector(nA), Vector(B), Vector(nB)
    rope.set(length, lead)


def _follow_shape(scene, vl, dg, ob, A, nA, B, nB, on=(None, None), step=True):
    '''Cable ob shaped again between its ends A / B (world; nA / nB out of their faces; on: the objects they're on):
       a plain one's arc anew; a dropped one carried along and hanging again (a step now, the timer the rest).'''
    sp = _spec(ob)
    if sp is None or (B - A).length < 1e-9:
        return
    A0, nA0, B0, nB0 = _ends(ob)   # where they were: a rope is carried from there
    start = _curve_world(ob) if sp['g'] else None
    # its origin halfway between its ends again, as a new cable has it
    M = ob.matrix_world.copy()
    M.translation = (A + B) * 0.5
    ob.matrix_world = M
    try:
        _roll_write(ob, sp, A, nA, B, nB, dg, on)
    except Exception as e:
        print(F'MeshWorks: {ob.name} ends not squared: {e}')
    uid = ob.session_uid
    if not sp['g']:
        _FOLLOW['ropes'].pop(uid, None)
        _FOLLOW['active'].discard(ob.name)
        h = sp['cap_h']
        L = sp['L'] if sp['L'] > 0.0 else 0.5 * (B - A).length
        _write_arc(ob, A, nA, B, nB, _arc_L_for(A + nA * h, nA, B + nB * h, nB, L, sp['rmin']), h)
        _tidy_handles(ob, False)
        _parts_place(ob)
        _queue_base_fix(ob)
        _bundle_regen(ob, tidy=True)   # (a bundle's copies with it)
        if 'mw_cable_settling' in ob:
            del ob['mw_cable_settling']
        return
    lead, length = _rope_len_of(A, nA, B, nB, sp['r'], sp['cap_h'], sp['lead'] or 0.25 * (sp['L'] or (B - A).length),
                                sp['slack'])
    rope = _FOLLOW['ropes'].get(uid)
    room = (start or []) + [A0, B0, A, B]
    if rope is None:
        rope = _Rope(A0, nA0, B0, nB0, start or [A0, B0], length, lead, sp['r'], _gravity_dir(scene),
                     _colliders_near(vl, dg, room, length), rcol=sp['rcol'], rmin=sp['rmin'])
        _FOLLOW['ropes'][uid] = rope
    else:
        rope.bvh = _colliders_near(vl, dg, room + [Vector(p) for p in rope.P[::4]], length)
    rope.r, rope.rc, rope.rmin = sp['r'], max(1e-6, sp['rcol']), sp['rmin']
    _rope_carry(rope, A, nA, B, nB, length, lead)
    if step:
        rope.step()
    _write_rope(ob, rope.P, nA, nB)
    _parts_place(ob)
    _bundle_regen(ob)
    ob['mw_cable_settling'] = 1   # (an undo step taken now: it hangs again after, _follow_after_reset)
    _FOLLOW['active'].add(ob.name)
    _follow_timer()


_SETTLE_S = 0.006   # each tick, the settling cables' steps for about this long between them (at least one each)


def _follow_tick():
    '''The dropped cables following their objects: steps each (as many as about 6 ms a tick allows, so one settles in a
       moment, not over seconds of redraws), till each has settled (then its handles as a finished cable's).'''
    if not _FOLLOW['active']:
        return None
    names = list(_FOLLOW['active'])
    share = _SETTLE_S / len(names)
    for name in names:
        ob = bpy.data.objects.get(name)
        uid = ob.session_uid if ob is not None else None
        rope = _FOLLOW['ropes'].get(uid) if uid is not None else None
        if rope is None or uid in _FOLLOW['tool']:
            _FOLLOW['active'].discard(name)
            continue
        try:
            t_end = time.perf_counter() + share
            done = rope.step()
            while not done and time.perf_counter() < t_end:
                done = rope.step()
            _write_rope(ob, rope.P, rope.nA, rope.nB)
            _parts_place(ob)
            _bundle_regen(ob, tidy=done)
            if done:
                _tidy_handles(ob, True)
                _queue_base_fix(ob)
                if 'mw_cable_settling' in ob:
                    del ob['mw_cable_settling']
        except Exception as e:
            print(F'MeshWorks: {name} not settled: {e}')
            done = True
        if done:
            _FOLLOW['active'].discard(name)
            _FOLLOW['ropes'].pop(uid, None)
    _redraw_views()
    return _TICK if _FOLLOW['active'] else None


def _follow_settle_now(ob):
    '''A cable still settling from a move, settled at once (a tool run starting on it).'''
    uid = ob.session_uid
    rope = _FOLLOW['ropes'].pop(uid, None)
    _FOLLOW['active'].discard(ob.name)
    if rope is not None:
        for _ in range(900):
            if rope.step():
                break
        _write_rope(ob, rope.P, rope.nA, rope.nB)
        _tidy_handles(ob, True)
        _parts_place(ob)
        _bundle_regen(ob, tidy=True)
    if 'mw_cable_settling' in ob:
        del ob['mw_cable_settling']


def _follow_check(scene, vl, dg, ob):
    '''One cable after an update: an object one of its ends is on moved — that end goes with it, the cable shaped
       again; the cable moved by itself — its ends keep where they are now on their objects.'''
    ea, eb = _anchor_world(ob, 'a'), _anchor_world(ob, 'b')
    if ea is None and eb is None:
        return
    moved_a = ea is not None and not _same_mat(ea[3], ob['mw_cable_end_a'].get('m'))
    moved_b = eb is not None and not _same_mat(eb[3], ob['mw_cable_end_b'].get('m'))
    was = ob.get('mw_cable_m')
    self_moved = was is not None and not _same_mat(ob.matrix_world, was)
    if not (moved_a or moved_b or self_moved) or not len(ob.data.splines):
        return
    A, nA, B, nB = _ends(ob)
    # an object re-based (its mesh where it was in the world): its end stays where it is, kept anew in the object's new
    # frame — 2026-11-20: it went with the matrix, 0.5 m into a 2 m cube scaled 1.5 after Ctrl+A > Scale or Q > Bevel,
    # metres off after an origin change, and followed the object from there
    if moved_a and _rebased(ob['mw_cable_end_a'], ea[0]):
        anchor_set(ob, 'a', ea[0], A, nA)
        ea, moved_a = (ea[0], A, nA, ea[3]), False
    if moved_b and _rebased(ob['mw_cable_end_b'], eb[0]):
        anchor_set(ob, 'b', eb[0], B, nB)
        eb, moved_b = (eb[0], B, nB, eb[3]), False
    if not (moved_a or moved_b or self_moved):
        _stamp(ob)
        return
    if not (moved_a or moved_b):
        # moved by itself (G on the cable alone): its ends with it, kept on their objects there, as a child moved
        # under its parent stays where it's put
        for end, e, P, n in (('a', ea, A, nA), ('b', eb, B, nB)):
            if e is not None:
                anchor_set(ob, end, e[0], P, n)
        _stamp(ob)
        _bundle_regen(ob, tidy=True)   # (a bundle's copies go with it)
        return
    tA = (ea[1], ea[2]) if ea is not None else (A, nA)
    tB = (eb[1], eb[2]) if eb is not None else (B, nB)
    if not (_near(tA, (A, nA)) and _near(tB, (B, nB))):
        _follow_shape(scene, vl, dg, ob, tA[0], tA[1], tB[0], tB[1],
                      (ea[0] if ea is not None else None, eb[0] if eb is not None else None))
    _stamp(ob)   # (moved with them, both selected: already right)


@persistent
def _on_follow_update(scene, depsgraph):
    '''After an update: the cables whose objects moved shaped again on them, before the step is drawn (what's written
       here is evaluated in the same update, so a cable keeps up with a G). A mesh whose geometry changed gets its BVH
       built again when a cable next needs it.'''
    if getattr(depsgraph, 'mode', None) == 'RENDER' or _FOLLOW['busy']:
        return
    moved = False
    bvh = _FOLLOW['bvh']
    snap = set()
    edited = set()   # meshes changed out of Edit Mode (Tab out, a modifier applied): their ends' vertices taken again
    for u in depsgraph.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Object):
            if bvh and u.is_updated_geometry:
                bvh.pop(idb.original.session_uid, None)
            if u.is_updated_transform:
                moved = True
                if idb.original.get('mw_cable_role'):
                    snap.add(idb.original)
        elif isinstance(idb, bpy.types.Mesh) and not idb.original.is_editmode:
            edited.add(idb.original)
    # a cable deleted or copied (the scene's object count changed): its caps / arrays seen to after (_parts_check)
    n_obs = len(scene.objects)
    if _PARTS['seen'].get(scene.name, n_obs) != n_obs:
        _queue_parts_check()
    _PARTS['seen'][scene.name] = n_obs
    if not (moved or edited) or not bpy.data.curves:
        return
    _FOLLOW['busy'] = True
    try:
        # a cap or an array moved by hand (or with its cable): back on its cable (a cap is placed by its end, an
        # array's copies by the cable)
        for p in snap:
            cab = p.get('mw_cable_part_of')
            if cab is not None and parts(cab).get(p.get('mw_cable_role')) == p:
                if p.get('mw_cable_role', '').startswith('cap'):
                    _parts_place(cab)
                else:
                    _queue_base_fix(cab)
        vl = getattr(depsgraph, 'view_layer', None) or bpy.context.view_layer
        for ob in scene.objects:
            if (ob.type != 'CURVE' or not ob.get('mw_cable') or ob.library is not None
                    or not ob.get('mw_cable_follow', 1) or ob.session_uid in _FOLLOW['tool']
                    or not ('mw_cable_end_a' in ob or 'mw_cable_end_b' in ob)):
                continue
            try:
                if moved:
                    _follow_check(scene, vl, depsgraph, ob)
                if edited:
                    _verts_fresh(ob, edited)
            except Exception as e:
                print(F'MeshWorks: {ob.name} not moved with its objects: {e}')
    finally:
        _FOLLOW['busy'] = False


def upgrade_anchors(scene=None):
    '''Cables made before they followed their objects (no ends kept, never parented or not): each end kept on the mesh
       it sits on, parented as a new cable is. How many.'''
    context = bpy.context
    scene = scene or context.scene
    vl = context.view_layer
    old = [ob for ob in scene.objects if ob.type == 'CURVE' and ob.get('mw_cable') and ob.library is None
           and 'mw_cable_follow' not in ob and not any(k in ob for k in _END_KEYS) and len(ob.data.splines)]
    if not old:
        return 0
    dg = context.evaluated_depsgraph_get()
    for ob in old:
        try:
            A, nA, B, nB = _ends(ob)
            sp = _spec(ob)
            r = sp['r'] if sp is not None else float(ob.get('mw_cable_r', 0.01))
            anchor_set(ob, 'a', _find_on(vl, dg, A, r), A, nA)
            anchor_set(ob, 'b', _find_on(vl, dg, B, r), B, nB)
            ob['mw_cable_follow'] = 1
            _stamp(ob)
        except Exception as e:
            print(F'MeshWorks: {ob.name} not parented: {e}')
    return len(old)


def _resettle(scene=None):
    '''The cables an undo step (or a saved file) caught while still settling: hung again from where they are.'''
    context = bpy.context
    scene = scene or context.scene
    obs = [ob for ob in scene.objects if ob.type == 'CURVE' and ob.get('mw_cable') and 'mw_cable_settling' in ob
           and ob.session_uid not in _FOLLOW['tool']]
    if not obs:
        return
    vl = context.view_layer
    dg = context.evaluated_depsgraph_get()
    for ob in obs:
        sp = _spec(ob)
        if sp is None or not sp['g'] or not len(ob.data.splines):
            del ob['mw_cable_settling']
            continue
        A, nA, B, nB = _ends(ob)
        lead, length = _rope_len_of(A, nA, B, nB, sp['r'], sp['cap_h'], sp['lead'] or 0.25 * (B - A).length,
                                    sp['slack'])
        start = _curve_world(ob) or [A, B]
        _FOLLOW['ropes'][ob.session_uid] = _Rope(A, nA, B, nB, start, length, lead, sp['r'], _gravity_dir(scene),
                                                 _colliders_near(vl, dg, start, length), rcol=sp['rcol'],
                                                 rmin=sp['rmin'])
        _FOLLOW['active'].add(ob.name)
        _follow_timer()


def _follow_after_reset():
    # (a file's cables from before their caps / arrays were objects, or before they followed their objects: brought up
    # to date as it opens, before its first undo step — _on_cable_load; appended or pasted, inside that operator —
    # _on_cable_import. 2026-11-22: done here after undo, redo, every cap append and an add-on reload, they made parts
    # and end pointers in no undo step)
    try:
        _parts_check(_copies_fresh())
    except Exception as e:
        print(F'MeshWorks: cable parts not brought up to date: {e}')
    _PARTS['dup'] = None
    try:
        _resettle()
    except Exception as e:
        print(F'MeshWorks: cables not parented after a load / undo: {e}')
    try:   # (the vertices each end keeps, as the step / file has its meshes)
        for ob in bpy.context.scene.objects:
            if ob.type == 'CURVE' and ob.get('mw_cable') and ob.library is None:
                _verts_fresh(ob)
    except Exception as e:
        print(F'MeshWorks: cable ends not kept with their meshes after a load / undo: {e}')
    return None


@persistent
def _on_follow_reset(*_a):
    '''Undo / redo / a file opened: what the timer had in hand is gone (its objects with it); a cable caught still
       settling hangs again, and a file's cables from before parenting get their ends kept (from a timer, after the
       file's first update).'''
    _FOLLOW['ropes'].clear()
    _FOLLOW['active'].clear()
    _FOLLOW['bvh'].clear()
    _PARTS['seen'].clear()
    if not _RUN['on']:
        _PARTS['dup'] = None   # (an undo / redo / load: the copies queued are another step's now)
    _mode_watch()   # (a file opened drops it)
    _wire_sync()   # (the step brought back may hold the other mode's cable wireframes)
    if not bpy.app.timers.is_registered(_follow_after_reset):
        bpy.app.timers.register(_follow_after_reset, first_interval=0.05)


@persistent
def _on_cable_load(*_a):
    '''A file opened: its cables from an older MeshWorks given their caps and arrays as objects, those from before
       they followed their objects their ends kept, a copy's parts made — before its first undo step (2026-11-22).'''
    _run_end()
    _PARTS['dup'] = None
    try:
        _parts_upgrade()
        _parts_check()
    except Exception as e:
        print(F'MeshWorks: cable parts not brought up to date: {e}')
    try:
        upgrade_anchors()
    except Exception as e:
        print(F'MeshWorks: cables not parented after a load: {e}')


_IMPORTING = [False]


def _parts_home(import_ctx):
    '''An append / paste of a cable brings this file's copies of the library caps and array parts its Cap / Part
       inputs use (cap_object's, tagged 'cap:' / 'arr:'), and Blender drops them in the active collection, drawn and
       clickable — 2026-12-05: the full-size models showed at their library spots, picked. Back in the hidden MW Cable
       Parts, unclickable, as cap_object keeps them.'''
    from .ot import _dropped_in
    obs = [ob for ob in _dropped_in(import_ctx) if _lib_copy(ob)]
    if not obs:
        return
    coll = _parts_coll(bpy.context)
    for ob in obs:
        if ob.name not in coll.objects:
            coll.objects.link(ob)
        for c in list(ob.users_collection):
            if c != coll:
                c.objects.unlink(ob)
        ob.hide_select = True


@persistent
def _on_cable_import(*_a):
    '''An append / link / paste: its cables from an older MeshWorks brought up to date inside that operator, in its own
       undo step (2026-11-22: left to Q > Cable, a right-click out kept the caps it made in no undo step and Ctrl+Z
       crashed Blender). Never in a Q > Cable run (its own cap appends).'''
    if _RUN['on'] or _IMPORTING[0]:
        return
    _IMPORTING[0] = True   # (the caps it makes are appends too)
    try:
        try:   # (first: the import's list is good only till an ID it lists is removed — _parts_upgrade can)
            _parts_home(_a[0] if _a else None)
        except Exception as e:
            print(F'MeshWorks: cap and array models not put back in MW Cable Parts: {e}')
        try:
            _parts_upgrade()
        except Exception as e:
            print(F'MeshWorks: cable parts not brought up to date: {e}')
        try:
            upgrade_anchors()
        except Exception as e:
            print(F'MeshWorks: cables not parented after an append: {e}')
    finally:
        _IMPORTING[0] = False


_SAVE_KEPT = []   # (cable, role, part) a save let go: back on the cable once it's written (_on_follow_saved)


@persistent
def _on_follow_save(*_a):
    '''Before a save: an end kept on an object since deleted lets it go. (The pointer holds the object as a user, so
       a deleted one stays in memory, in no collection: saved, it would come back in the file forever.)'''
    _SAVE_KEPT.clear()
    for ob in bpy.data.objects:
        if ob.type != 'CURVE' or not ob.get('mw_cable') or ob.library is not None:
            continue
        for key in _END_KEYS:
            g = ob.get(key)
            obj = g.get('on') if g is not None else None
            if obj is not None and not obj.users_collection:
                del ob[key]
        g = ob.get(_PARTS_KEY)   # (a cap or array you deleted: let go too, back on it once written)
        for role in list(g.keys()) if g is not None else ():
            p = g.get(role)
            if p is None or not p.users_collection:
                if p is not None:
                    _SAVE_KEPT.append((ob, role, p))
                del g[role]
        # a bundle's copy you deleted: let go; a copy whose cable is gone: a cable of its own (its ends kept on what
        # they're on at the next load, upgrade_anchors)
        b = ob.get(_BUNDLE_KEY)
        sibs = b.get('sibs') if b is not None else None
        for key in list(sibs.keys()) if sibs is not None else ():
            p = sibs.get(key)
            if p is None or not p.users_collection:
                del sibs[key]
        m = ob.get('mw_cable_bundle_of')
        try:
            gone = m is not None and not m.users_collection
        except ReferenceError:
            gone = True
        if gone:
            del ob['mw_cable_bundle_of']
            if not any(k in ob for k in _END_KEYS) and 'mw_cable_follow' in ob:
                del ob['mw_cable_follow']


@persistent
def _on_follow_saved(*_a):
    '''After a save (or a failed one): the parts you deleted back on their cables, as the last undo step has them; the
       file never holds them (2026-11-22: let go for good, Ctrl+Z brought a deleted cap back unclaimed and the parts
       check removed it).'''
    kept = list(_SAVE_KEPT)
    _SAVE_KEPT.clear()
    for ob, role, p in kept:
        try:
            if not (_alive(ob) and _alive(p)) or p.get('mw_cable_part_of') != ob:
                continue
            if ob.get(_PARTS_KEY) is None:
                ob[_PARTS_KEY] = {}
            g = ob[_PARTS_KEY]
            if g.get(role) is None:
                g[role] = p
        except (ReferenceError, RuntimeError, TypeError, KeyError) as e:
            print(F'MeshWorks: a deleted cable part not kept after the save: {e}')


def _gravity_dir(scene):
    g = Vector(scene.gravity)
    return g.normalized() if g.length > 1e-9 else Vector((0.0, 0.0, -1.0))


# ─── caps and arrays: objects of their own ───────────────────────────────────
# (Ryuu, 2026-11-07: "you can also select the cups and arrays separately, and you can just go to edit mode and edit,
# edit them ... but also you're gonna be able to add different mats, which is really important"; "if you select the
# cable, you're going to move everything".) Each cap is a mesh object of its own on its end (cap_a, cap_b: its own copy
# of the cap's mesh, placed by _parts_place); each array one object (arr_1, arr_2) whose own mesh is one part, copied by
# its MW Cable Array onto the frames MW Cable leaves for it. All are children of the cable (it moves them), in its
# collections, named after it. Linked both ways: the cable's ['mw_cable_parts'][role], the part's ['mw_cable_part_of']
# and ['mw_cable_role']; ['mw_cable_src'] is the part it was copied from (a new pick: a fresh copy, the material kept;
# the same one: your edits kept).

_PART_ROLES = ('cap_a', 'cap_b', 'arr_1', 'arr_2')
_PART_NAMES = {'cap_a': 'Cap A', 'cap_b': 'Cap B', 'arr_1': 'Array', 'arr_2': 'Array 2'}
_PARTS_KEY = 'mw_cable_parts'
_PARTS = {'gone': [], 'meshes': [], 'fix': set(), 'seen': {}, 'off': {}, 'dup': None}
# gone: parts a tool run took off (out of the scene till it's done: a right-click brings them back as they were);
# meshes: parts' meshes a run replaced (removed after it); fix: cables whose arrays' own mesh goes back onto their first
# copy; seen: scene name -> its object count last time (a change: a cable deleted or copied, _parts_check); off: a
# run's cap ends' modifiers it switched off, in the cap they're a copy of ({(end's session id, modifier): [end,
# (viewport, render) as he had them, {session ids of the caps' copies they're in}]}: _mods_for); dup: the operator kept
# last as a scene's object count first changed, and how many times it changed again before the check ((pointer, n):
# _copies_fresh)


def _left():
    '''Session ids of the cable copies whose parts are left for Q > Cable. Kept in bpy.app.driver_namespace, which a
       MeshWorks reload keeps (2026-11-22: in this module, a reload emptied it and the register timer made a left
       copy's caps in no undo step; Ctrl+Z crashed Blender).'''
    return bpy.app.driver_namespace.setdefault('mw_cable_parts_left', set())


def is_part(ob):
    '''A cable's cap or array object.'''
    try:
        return ob is not None and bool(ob.get('mw_cable_role'))
    except ReferenceError:
        return False


def _alive(o):
    try:
        return o is not None and o.name in bpy.data.objects
    except ReferenceError:
        return False


def parts(cable):
    '''{role: object} of the cable's own caps and arrays.'''
    g = cable.get(_PARTS_KEY)
    out = {}
    if g is None:
        return out
    for role in _PART_ROLES:
        try:
            o = g.get(role)
            if o is not None and o.get('mw_cable_part_of') == cable:
                out[role] = o
        except (AttributeError, ReferenceError):
            pass
    return out


def _part_mesh(src, centre, dg, k):
    '''A part's own mesh from src as the cable showed it (its modifiers and its own scale on): a cap's lowest point at 0
       along its Z, an array's part centred on 0 along it; k times as big (its size on the cable: in the mesh, never
       the object's scale — MeshWorks' bevel and cuts apply scale first).'''
    try:
        me = bpy.data.meshes.new_from_object(src.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    except Exception as e:
        print(F'MeshWorks: {src.name} not copied: {e}')
        return None
    me.transform(Matrix.Diagonal((*src.matrix_world.to_scale(), 1.0)))
    zs = [v.co.z for v in me.vertices]
    if zs:
        me.transform(Matrix.Translation((0.0, 0.0, -(min(zs) + max(zs)) * 0.5 if centre else -min(zs))))
    me.transform(Matrix.Scale(k, 4))
    return me


def _sizes(ins):
    '''{role: how big the cable makes that part}: caps the cable's radius times Cap Scale (Cap Base: a model of yours as
       you made it), arrays times their Part Scale and Base.'''
    def f(name, d):
        return float(ins[name].value) if name in ins else d
    r = f('Radius', 0.01)
    cap = r * f('Cap Scale', 1.0) * f('Cap Base', 1.0)
    return {'cap_a': cap, 'cap_b': cap, 'arr_1': r * f('Part Scale', 1.0) * f('Part Base', 1.0),
            'arr_2': r * f('Part 2 Scale', 1.0) * f('Part 2 Base', 1.0)}


def _resize(ob, k):
    '''A part's own mesh to size k (your edits scaled with it): S, Ctrl + S, the array's S. The size it's at is the
       mesh's own (['mw_cable_size']: a right-click can put an older mesh back).'''
    me = ob.data
    old = float(me.get('mw_cable_size', 0.0)) if me is not None else 0.0
    if old <= 0.0 or k <= 0.0 or abs(k - old) <= 1e-9 * max(k, old) or ob.mode == 'EDIT':
        return
    me.transform(Matrix.Scale(k / old, 4))   # (round its origin: a cap's on its face, a part's in its middle)
    me.update()
    me['mw_cable_size'] = k


_NO_TURN = (0.0, 0.0, 0.0)
# the keys that turn an array's part a quarter turn round its own axis while A's strip is up (Ryuu, 2026-12-03: "X / Y
# / Z turns the element 90 degrees about that axis, in its mesh (as Edit Mode would), each press another 90"). Only Y
# is free there: X is Droop in every stage, Z the view's shading pie; add them here once they're given up for it
_TURN_KEYS = ('Y',)


def _turn_m3(e):
    '''A part's turn (Part Turn: XYZ Euler radians, whole quarter turns) as its 3x3, each entry exactly -1, 0 or 1.'''
    m = Euler(tuple(e), 'XYZ').to_matrix()
    return Matrix([[float(round(m[i][j])) for j in range(3)] for i in range(3)])


def _turn_e(m3):
    '''A quarter-turn 3x3 as Part Turn keeps it: XYZ Euler radians, each a whole number of quarter turns.'''
    q = math.pi * 0.5
    return tuple(round(a / q) * q + 0.0 for a in m3.to_euler('XYZ'))


def _turn_none(e):
    return _turn_m3(e) == Matrix.Identity(3)


def _turns(ins):
    '''{role: how its cable turns that array's part (Part Turn / Part 2 Turn)}.'''
    return {'arr_1': tuple(ins['Part Turn'].value) if 'Part Turn' in ins else _NO_TURN,
            'arr_2': tuple(ins['Part 2 Turn'].value) if 'Part 2 Turn' in ins else _NO_TURN}


def _turned(ob, want):
    '''An array's own mesh at the turn its cable wants (Part Turn: Y in A's strip), your edits turned with it: round
       its own middle (its box's centre), so it stays on its spot along the cable, centred there. The turn it's at is
       the mesh's own (['mw_cable_turn']), as its size is (a right-click can put an older mesh back).'''
    me = ob.data
    if me is None or ob.mode == 'EDIT' or not hasattr(me, 'vertices'):
        return
    old = me.get('mw_cable_turn')
    old = tuple(old) if old is not None and len(old) == 3 else _NO_TURN
    q = _turn_m3(want) @ _turn_m3(old).transposed()
    if q == Matrix.Identity(3):
        return
    if len(me.vertices):
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        mid = Vector(((co.min(axis=0) + co.max(axis=0)) * 0.5).tolist())
        me.transform(Matrix.Translation(mid) @ q.to_4x4() @ Matrix.Translation(-mid))
        me.update()
    me['mw_cable_turn'] = tuple(float(a) for a in want)


def _mesh_gone(me, defer):
    '''An orphaned mesh datablock (a replaced cap / array / snapshot) marked for
       removal. Both branches defer the actual bpy.data.meshes.remove via a timer
       so it runs AFTER the current operator's undo snapshot is taken. Removing
       the datablock inline during a modal / UNDO operator captures a reference
       in the undo stack that crashes on the next Ctrl+Z (same pattern as the
       Smart Bevel orphan-mesh crash — Ryuu, 2026-11-14 / 2026-11-16).'''
    if me is None:
        return
    if defer:
        _PARTS['meshes'].append(me)
        return
    _schedule_mesh_remove(me)


_PENDING_MESH_REMOVES = []


def _schedule_mesh_remove(me):
    try:
        _PENDING_MESH_REMOVES.append(me.name)
    except ReferenceError:
        return
    if not bpy.app.timers.is_registered(_drain_mesh_removes):
        bpy.app.timers.register(_drain_mesh_removes, first_interval=0.0)


def _drain_mesh_removes():
    names = list(_PENDING_MESH_REMOVES)
    _PENDING_MESH_REMOVES.clear()
    for n in names:
        me = bpy.data.meshes.get(n)
        if me is None:
            continue
        try:
            if me.users == 0:
                bpy.data.meshes.remove(me)
        except (ReferenceError, RuntimeError):
            pass
    return None


def _part_link(cable, role, ob):
    '''ob the cable's role: in its collections, its child, linked both ways.'''
    if not ob.users_collection:
        for coll in cable.users_collection:
            coll.objects.link(ob)
        if not ob.users_collection:
            bpy.context.scene.collection.objects.link(ob)
    if ob.parent != cable:
        mw = ob.matrix_world.copy()
        ob.parent = cable
        ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.matrix_world = mw
    ob['mw_cable_part_of'] = cable
    ob['mw_cable_role'] = role
    if cable.get(_PARTS_KEY) is None:
        cable[_PARTS_KEY] = {}
    cable[_PARTS_KEY][role] = ob
    keep = []
    for o in _PARTS['gone']:
        try:
            if o != ob:
                keep.append(o)
        except ReferenceError:
            pass
    _PARTS['gone'] = keep


def _part_remove(cable, role, ob, defer=False):
    '''A cap or array off the cable; a tool run's only out of the scene till it's done.'''
    g = cable.get(_PARTS_KEY)
    if g is not None and role in g:
        del g[role]
    try:
        if defer:
            for coll in list(ob.users_collection):
                coll.objects.unlink(ob)
            _PARTS['gone'].append(ob)
            return
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        _mesh_gone(me, False)
    except ReferenceError:
        pass


def _array_mod(ob, cable, which):
    m = next((m for m in ob.modifiers if m.type == 'NODES' and m.node_group is not None
              and ARRAY_TAG in m.node_group), None)
    if m is None:
        m = ob.modifiers.new(ARRAY_GROUP, 'NODES')
        m.node_group = ensure_array()
    elif m.node_group.get(ARRAY_TAG) != ARRAY_VERSION and m.node_group.library is None:
        build_array(m.node_group)
    ins = _inputs(m)
    if 'Cable' in ins and ins['Cable'].value != cable:
        ins['Cable'].value = cable
    if 'Which' in ins and ins['Which'].value != which:
        ins['Which'].value = which


def _own_mods(p):
    '''A part's modifiers that change how it looks (on, its array's aside): yours, a bevel or a cut.'''
    return [m for m in p.modifiers if m.show_viewport
            and not (m.type == 'NODES' and m.node_group is not None and ARRAY_TAG in m.node_group)]


# A cap end made again from a cap in a tool run whose own modifiers are in that cap already (Save took them into it, or
# it was saved from an end like it): those modifiers off while the end is a copy of such a cap, back as he had them on
# a copy of any other, gone as the tool's done on such a copy (in its mesh now: the cable's caps ARE the saved cap),
# back as he had them on a right-click / Esc. Found by how the end looks, kept for the run alone (2026-11-21: left on,
# a remake bevelled it twice and the next Save baked that in; a tag kept on the end after the run, its modifiers known
# by name alone, then switched off a bevel he had changed since, deleted a bevel whose save had failed and turned
# modifiers back on whatever he had set)

def _mods_change(context, p):
    '''Its modifiers that are on change its shape (a bevel, a cut), not only how it's shaded.'''
    try:
        ev = p.evaluated_get(context.evaluated_depsgraph_get())
        tmp = ev.to_mesh()
    except Exception:
        return False
    try:
        me = p.data
        if tmp is None or me is None:
            return False
        if (len(tmp.vertices), len(tmp.edges), len(tmp.polygons)) != (len(me.vertices), len(me.edges),
                                                                       len(me.polygons)):
            return True
        if not len(me.vertices):
            return False
        a = np.empty(len(me.vertices) * 3)
        b = np.empty(len(me.vertices) * 3)
        tmp.vertices.foreach_get('co', a)
        me.vertices.foreach_get('co', b)
        return float(np.abs(a - b).max()) > 1e-6 * max(1e-9, float(np.abs(b).max()))
    finally:
        try:
            ev.to_mesh_clear()
        except Exception:
            pass


def _same_look(a, b, tol=1e-5):
    '''Two meshes alike as a cable shows them: as many points, edges and faces, each point where the other's is, the
       same faces smooth and edges sharp; their materials aside (each end keeps its own — 2026-11-21: an end with its
       own material was taken for another shape, bevelled twice).'''
    if (len(a.vertices), len(a.edges), len(a.polygons)) != (len(b.vertices), len(b.edges), len(b.polygons)):
        return False
    if not len(a.vertices):
        return True
    ca = np.empty(len(a.vertices) * 3)
    cb = np.empty(len(b.vertices) * 3)
    a.vertices.foreach_get('co', ca)
    b.vertices.foreach_get('co', cb)
    if float(np.abs(ca - cb).max()) > tol * max(1.0, float(np.abs(ca).max())):
        return False
    for ga, gb, prop in ((a.polygons, b.polygons, 'use_smooth'), (a.edges, b.edges, 'use_edge_sharp')):
        fa = np.empty(len(ga), dtype=bool)
        fb = np.empty(len(gb), dtype=bool)
        ga.foreach_get(prop, fa)
        gb.foreach_get(prop, fb)
        if not np.array_equal(fa, fb):
            return False
    return True


def _normals_only(m):
    '''A modifier that only sets custom normals (Weighted Normal, Normal Edit, a Data Transfer of normals alone): a cap's
       look never shows it, so it's never taken for one in it (2026-11-21: one beside a bevel was switched off and
       deleted with it, though the cap didn't have it).'''
    if m.type in {'WEIGHTED_NORMAL', 'NORMAL_EDIT'}:
        return True
    try:
        return (m.type == 'DATA_TRANSFER' and m.use_loop_data and set(m.data_types_loops) <= {'CUSTOM_NORMAL'}
                and not (m.use_vert_data or m.use_edge_data or m.use_poly_data))
    except AttributeError:
        return False


def _mods_inside(context, p, me, at=None, size=None):
    '''A cap end about to be made again from a cap whose copy for it is me: the names of its modifiers already in me —
       on and shaping it, or switched off by the run for the cap it's a copy of now — when it looks just as me does
       (me saved from it, or it from me), here or at the size the cap was saved at (at; me is at size); [] otherwise.
       One that only sets normals is never among them.'''
    if p.type != 'MESH' or p.data is None:
        return []
    uid = p.session_uid
    # (switched off by the run: it's a copy of a cap they're in, its src tag gone or not after a refresh)
    held = [n for (u, n) in _PARTS['off'] if u == uid and p.modifiers.get(n) is not None
            and not p.modifiers[n].show_viewport]
    names = [n for n in held + [m.name for m in _own_mods(p) if m.name not in held]
             if not _normals_only(p.modifiers[n])]
    if not names or (not held and not _mods_change(context, p)):
        return []
    got = _bake_mesh(context, p, 1.0)
    if got is None:
        return []
    try:
        if _same_look(got, me):
            return names
    finally:
        bpy.data.meshes.remove(got)   # (made just now to compare)
    return names if _same_look_at(context, p, me, at, size) else []


def _same_look_at(context, p, me, at, size):
    '''A cap end resized since its cap was saved (S, Ctrl + S) looking just as me does once both are at the size the cap
       was saved at (at; me is at size): 2026-11-21, his bevel (a width of its own) didn't grow with the end as the one
       in the cap did, so it wasn't found in it and the end was bevelled twice.'''
    md = p.data
    s1 = float(md.get('mw_cable_size', 0.0)) if md is not None else 0.0
    if (not at or not size or s1 <= 0.0 or abs(float(at) - s1) <= 1e-6 * max(float(at), s1) or p.mode == 'EDIT'
            or not len(md.vertices)):
        return False
    co = np.empty(len(md.vertices) * 3)
    md.vertices.foreach_get('co', co)
    try:
        md.vertices.foreach_set('co', co * (float(at) / s1))   # (its own points at the size it was saved at)
        md.update()
        got = _bake_mesh(context, p, float(size) / float(at))
    finally:
        md.vertices.foreach_set('co', co)   # (its own points back, exactly)
        md.update()
    if got is None:
        return False
    try:
        return _same_look(got, me)
    finally:
        bpy.data.meshes.remove(got)   # (made just now to compare)


def _mods_for(p, src, inside=()):
    '''A cap end made again from src in a tool run: its modifiers in src off (inside: found just now, noted as he had
       them), the ones the run switched off for another cap back as he had them.'''
    off = _PARTS['off']
    uid, sid = p.session_uid, src.session_uid
    for n in inside:
        m = p.modifiers.get(n)
        if m is None:
            continue
        e = off.get((uid, n))
        if e is None:
            off[(uid, n)] = e = [p, (m.show_viewport, m.show_render), set()]
        e[2].add(sid)
    for (u, n), (_p, vr, caps) in off.items():
        if u != uid:
            continue
        m = p.modifiers.get(n)
        want = (False, False) if sid in caps else vr
        if m is not None and (m.show_viewport, m.show_render) != want:
            m.show_viewport, m.show_render = want


def _mods_done():
    '''The tool done: a cap end's modifiers the run switched off, in the cap it's a copy of now, go; the others stay
       as he had them.'''
    for (_u, n), (p, _vr, caps) in list(_PARTS['off'].items()):
        try:
            m = p.modifiers.get(n)
            src = p.get('mw_cable_src')
            if m is not None and not m.show_viewport and src is not None and src.session_uid in caps:
                p.modifiers.remove(m)
        except ReferenceError:
            pass
    _PARTS['off'] = {}


def _mods_back(exact=()):
    '''A right-click / Esc: the modifiers the run switched off back as he had them on the ends put back as they were
       (exact: their session ids — the cable's and its bundle's copies'); an end not put back keeps them off while it's
       a copy of a cap they're in.'''
    for (u, n), (p, vr, caps) in list(_PARTS['off'].items()):
        try:
            m = p.modifiers.get(n)
            if m is None:
                continue
            src = p.get('mw_cable_src')
            want = vr if u in exact or src is None or src.session_uid not in caps else (False, False)
            if (m.show_viewport, m.show_render) != want:
                m.show_viewport, m.show_render = want
        except ReferenceError:
            pass
    _PARTS['off'] = {}


def parts_sync(cable, context=None, defer=False):
    '''The cable's caps and arrays as objects, as its MW Cable has them: made, given a fresh copy of a newly picked
       part (the material it had kept), or taken off. defer: a tool run's (what it takes off or replaces is kept till
       it's done).'''
    mod = _cable_mod(cable)
    ins = _inputs(mod) if mod is not None else {}
    if 'Cap' not in ins:
        return
    want = {}
    cap = ins['Cap'].value
    if cap is not None:
        want['cap_a'] = want['cap_b'] = (cap, False, 0)
    for i, P in ((1, 'Part'), (2, 'Part 2')):
        src = ins[P].value if P in ins else None
        if src is not None and P + ' Count' in ins and int(ins[P + ' Count'].value) > 0:
            want[F'arr_{i}'] = (src, True, i)
    have = parts(cable)
    sizes = _sizes(ins)
    dg = None
    for role in _PART_ROLES:
        ob = have.get(role)
        if role not in want:
            if ob is not None:
                _part_remove(cable, role, ob, defer)
            continue
        src, is_arr, which = want[role]
        if defer and ob is not None and not ob.users_collection:
            # (you deleted it, still the cable's: Q > Cable shows the very same one again — 2026-11-22)
            _part_link(cable, role, ob)
        if ob is None or ob.get('mw_cable_src') != src:
            dg = dg or (context or bpy.context).evaluated_depsgraph_get()
            me = _part_mesh(src, is_arr, dg, sizes[role])
            if me is None:
                continue
            me.name = F'{cable.name} {_PART_NAMES[role]}'
            # (a tool run's cap end: its modifiers already in src, by how it looks before it's made again)
            inside = (_mods_inside(context or bpy.context, ob, me, src.get(_SAVED_AT), sizes[role])
                      if defer and ob is not None and not is_arr else ())
            if ob is None:
                ob = bpy.data.objects.new(me.name, me)
                ob.matrix_world = cable.matrix_world.copy()
                _part_link(cable, role, ob)
            else:
                old = ob.data
                if old is not None and any(m_ is not None for m_ in old.materials):
                    me.materials.clear()
                    for m_ in old.materials:   # (the material you gave it stays on through a new pick)
                        me.materials.append(m_)
                ob.data = me
                _mesh_gone(old, defer)
            ob['mw_cable_src'] = src
            me['mw_cable_size'] = sizes[role]
            if is_arr:
                me['mw_cable_turn'] = _NO_TURN   # (made as its source is: _parts_place turns it as the cable has it)
            if defer and not is_arr:
                _mods_for(ob, src, inside)   # (off while it's a copy of a cap they're in, else as he had them)
        if is_arr:
            _array_mod(ob, cable, which)
    _parts_place(cable)
    _queue_base_fix(cable)


def _parts_place(cable):
    '''Every part at the size the cable gives it (in its own mesh), and each cap on its end: its +Z out of the face,
       its X the way the end lies (Roll A / B, square to the face: a flat cable's width); flipped (F), turned end for
       end with its top on the face.'''
    ps = parts(cable)
    if not ps:
        return
    mod = _cable_mod(cable)
    ins = _inputs(mod) if mod is not None else {}
    sizes = _sizes(ins)
    turns = _turns(ins)
    for role, ob in ps.items():
        _resize(ob, sizes[role])
        if role in turns:
            _turned(ob, turns[role])
    caps = [(r, ps[r]) for r in ('cap_a', 'cap_b') if r in ps]
    if not caps or not len(cable.data.splines):
        return
    try:
        A, nA, B, nB = _ends(cable)
    except Exception:
        return
    flip = bool(ins['Cap Flip'].value) if 'Cap Flip' in ins else False
    m3 = cable.matrix_world.to_3x3()
    for role, ob in caps:
        P, n, rn = (A, nA, 'Roll A') if role == 'cap_a' else (B, nB, 'Roll B')
        w = m3 @ Vector(ins[rn].value) if rn in ins else Vector((0.0, 0.0, 0.0))
        x = w - n * w.dot(n)
        if x.length < 1e-9:
            x = Vector((n.y, -n.x, 0.0)) if abs(n.x) + abs(n.y) > 1e-4 else Vector((1.0, 0.0, 0.0))
            x -= n * x.dot(n)
        x.normalize()
        M = Matrix.Translation(P) @ Matrix((x, n.cross(x), n)).transposed().to_4x4()
        if flip:
            h = max((c[2] for c in ob.bound_box), default=0.0)
            M = M @ Matrix.Translation((0.0, 0.0, h)) @ Matrix.Rotation(math.pi, 4, 'X')
        par = ob.parent
        if par is not None:
            # (set under the cable, never by the cap's own world matrix: that's stale till it's evaluated once the
            # cable has moved — a follow puts the cable's origin halfway again)
            basis = (par.matrix_world @ ob.matrix_parent_inverse).inverted_safe() @ M
            if not _same_mat(basis, _flat(ob.matrix_basis), 1e-7):
                ob.matrix_basis = basis
        elif not _same_mat(M, _flat(ob.matrix_world), 1e-7):
            ob.matrix_world = M


def _base_fix(ob, dg, editing=False):
    '''An array's own mesh back onto its first copy (its object's matrix that copy's), so Tab edits a real one; the
       copies stay put (MW Cable Array reads the cable relative to it). One in Edit Mode only as it goes in (editing).'''
    if ob.mode == 'EDIT' and not editing:
        return
    try:
        gs = ob.evaluated_get(dg).evaluated_geometry()   # (held: its point cloud goes with it)
        pc = gs.instances_pointcloud()
        if pc is None or not len(pc.points) or 'instance_transform' not in pc.attributes:
            return
        v = pc.attributes['instance_transform'].data[0].value
        L0 = Matrix([list(v[i]) for i in range(4)])
    except Exception:
        return
    mw = ob.matrix_world.copy()
    W0 = mw @ L0
    # (compared in the world, each part to its own size: in the object's own space a far-off cable's float noise is
    # magnified, and every fix would set off another)
    if not _frame_close(W0, mw):
        ob.matrix_world = W0


def _frame_close(a, b):
    '''Two placements the same, give or take float noise: the turn and size to their size, the place to its distance
       from the origin.'''
    s = max(abs(b[i][j]) for i in range(3) for j in range(3)) or 1.0
    if any(abs(a[i][j] - b[i][j]) > 1e-5 * s for i in range(3) for j in range(3)):
        return False
    return (a.translation - b.translation).length <= 1e-6 * max(1.0, b.translation.length) + 1e-5 * s


def _busy_moving():
    for win in bpy.context.window_manager.windows:
        for op in getattr(win, 'modal_operators', ()):
            idn = getattr(op, 'bl_idname', '') or ''
            if idn.startswith('TRANSFORM_OT_') or idn in ('MESHWORKS_OT_cable', 'OBJECT_OT_duplicate_move',
                                                          'OBJECT_OT_duplicate_move_linked',
                                                          'MESHWORKS_OT_duplicate_move'):
                return True
    return False


def _queue_base_fix(cable):
    _PARTS['fix'].add(cable.name)
    if not bpy.app.timers.is_registered(_base_fix_tick):
        bpy.app.timers.register(_base_fix_tick, first_interval=0.05)


def _base_fix_tick():
    try:
        if _busy_moving():
            return 0.1   # (after the move or the tool)
    except Exception:
        pass
    names, _PARTS['fix'] = _PARTS['fix'], set()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        for name in names:
            cable = bpy.data.objects.get(name)
            if cable is not None:
                for role, ob in parts(cable).items():
                    if role.startswith('arr'):
                        _base_fix(ob, dg)
    except Exception as e:
        print(F'MeshWorks: array parts not put back on their copies: {e}')
    return None


def _parts_purge():
    '''After a tool run: the parts it took off, and the meshes it replaced, gone.'''
    for ob in _PARTS['gone']:
        try:
            if not ob.users_collection:
                me = ob.data
                bpy.data.objects.remove(ob, do_unlink=True)
                _mesh_gone(me, False)
        except ReferenceError:
            pass
    _PARTS['gone'] = []
    for me in _PARTS['meshes']:
        _mesh_gone(me, False)
    _PARTS['meshes'] = []


def _parts_check(make=None):
    '''Caps and arrays left behind go (their cable deleted, or the copies Shift + D made of another cable's), and a
       copied cable gets its own; a part you deleted stays deleted, still on its cable (Ctrl+Z brings it back; Q > Cable
       on its cable shows it again; a save leaves it out of the file). make: True, the copies' step is the newest or
       the one before (_copies_fresh); False, it's older (left for Q > Cable); None, after an undo / redo / load: made
       unless left. A linked cable and its parts, or a Library Override's, are left as the library has them: once the
       file is opened again their links back point at the linked originals (custom properties an override can't keep)
       — 2026-12-05: an override's caps and arrays were deleted as its file opened.'''
    scene = bpy.context.scene
    obs = [ob for ob in scene.objects if ob.library is None and ob.override_library is None]
    for ob in obs:
        role = ob.get('mw_cable_role')
        if not role or ob.mode == 'EDIT':
            continue
        cab = ob.get('mw_cable_part_of')
        if cab is None or not cab.users_collection or parts(cab).get(role) is not ob:
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            _mesh_gone(me, False)
    for cab in obs:
        if not _alive(cab) or cab.type != 'CURVE' or not cab.get('mw_cable'):
            continue
        g = cab.get(_PARTS_KEY)
        if g is None:
            continue
        # (a part deleted by hand stays on the cable: 2026-11-22, let go here after Delete's step, Ctrl+Z brought it
        # back unclaimed and this removed it for good; a save leaves it out of the file: _on_follow_save)
        stale = [r for r in list(g.keys()) if g.get(r) is None or g.get(r).get('mw_cable_part_of') != cab]
        if not stale:
            continue
        # a copy of another cable: caps and arrays of its own, made only while the step that made the copy is the
        # newest or the one before it (2026-11-22: made after two more steps, they were linked into a collection
        # memfile undo kept as it was, and Ctrl+Z crashed Blender); else left for Q > Cable on it, from then on
        left = _left()
        if make is False or cab.session_uid in left:
            left.add(cab.session_uid)
            continue
        for r in stale:
            del g[r]
        parts_sync(cab)


# what made a scene's new objects: the operator Blender kept last as they showed up (a copy's parts are made only while
# its step is the newest or the one before: _copies_fresh); None, nothing queued
_DUP_OPS = {'OBJECT_OT_duplicate_move', 'OBJECT_OT_duplicate_move_linked', 'OBJECT_OT_duplicate',
            'VIEW3D_OT_pastebuffer', 'OUTLINER_OT_collection_duplicate', 'OUTLINER_OT_collection_duplicate_linked',
            'OUTLINER_OT_id_paste', 'WM_OT_append', 'WM_OT_link', 'OBJECT_OT_add_named'}
# the operators kept that change the object count (each such change is their own step, not one more)
_COUNT_OPS = _DUP_OPS | {'OBJECT_OT_delete', 'OUTLINER_OT_delete'}


def _ops_now():
    try:
        return list(bpy.context.window_manager.operators)
    except Exception:
        return None


def _redo_open():
    '''A step to redo (this isn't the newest undo step); True when it can't be told.'''
    try:
        wm = bpy.context.window_manager
        win = bpy.context.window or (wm.windows[0] if len(wm.windows) else None)
        if win is None:
            return True
        with bpy.context.temp_override(window=win, screen=win.screen):
            return bool(bpy.ops.ed.redo.poll())
    except Exception:
        return True


def _copies_fresh():
    '''The new objects the parts check was queued for made in the newest undo step or the one before it: nothing to
       redo, and at most one step since the Shift+D / Alt+D / paste that made them (2026-11-22: made one step late
       they're safe, Ctrl+Z reads the blocks that step changed again; held to the newest, a G within 0.2 s left the copy
       with no caps). None: nothing queued.'''
    d = _PARTS['dup']
    if d is None:
        return None
    ops = _ops_now()
    if ops is None or _redo_open():
        return False
    ptrs = [o.as_pointer() for o in ops]
    if d[0] is None:
        since = ops
    elif d[0] in ptrs:
        since = ops[ptrs.index(d[0]) + 1:]
    else:
        return False
    own = 1 if since and since[0].bl_idname in _DUP_OPS else 0
    # the steps since: the operators kept after the copies' own, and the count changes none of them made (Repeat Last
    # pushes a step and keeps no operator — 2026-11-22: Shift+R twice, the caps were made two steps late and Ctrl+Z
    # crashed Blender)
    later = len(since) - own
    later += max(0, d[1] - sum(1 for o in since[own:] if o.bl_idname in _COUNT_OPS))
    return later <= 1


def _queue_parts_check():
    d = _PARTS['dup']
    if d is None:
        ops = _ops_now()
        _PARTS['dup'] = (ops[-1].as_pointer() if ops else None, 0)
    elif not _RUN['on']:
        # (the count changed again before the check ran: one more step; a Q > Cable run's own changes are its one step,
        # its operator kept, or none)
        _PARTS['dup'] = (d[0], d[1] + 1)
    if not bpy.app.timers.is_registered(_parts_check_tick):
        bpy.app.timers.register(_parts_check_tick, first_interval=0.1)


def _parts_check_tick():
    try:
        if _busy_moving():
            return 0.2   # (Shift + D still moving its copies)
        _parts_check(_copies_fresh())
    except Exception as e:
        print(F'MeshWorks: cable parts not checked: {e}')
    _PARTS['dup'] = None
    return None


def _rebuild(ng):
    '''An older MW Cable brought up to date, and every cable on it given its caps and arrays as objects (the group no
       longer draws them itself). In a Q > Cable run that's kept: the run ends FINISHED (_out).'''
    if _RUN['on']:
        _RUN['rebuilt'] = True
    build(ng)
    cables = [ob for ob in bpy.data.objects if ob.type == 'CURVE' and ob.library is None
              and any(m.type == 'NODES' and m.node_group == ng for m in ob.modifiers)]
    for ob in cables:   # (a sync takes parts off: never walk them)
        try:   # (14: the subdivision on MW Subdivision, an older cable's level moved onto it, so it looks the same)
            mod = _cable_mod(ob)
            ins = _inputs(mod) if mod is not None else {}
            lvl = int(ins['Subdivisions'].value) if 'Subdivisions' in ins else 0
            if lvl:
                ins['Subdivisions'].value = 0
                _subsurf_set(ob, lvl)
            elif _subsurf(ob) is None:
                _subsurf_set(ob, 0)
        except Exception as e:
            print(F'MeshWorks: {ob.name} subdivision not moved: {e}')
        try:
            parts_sync(ob)
        except Exception as e:
            print(F'MeshWorks: {ob.name} caps and arrays not made: {e}')


def _parts_upgrade():
    for ng in [g for g in bpy.data.node_groups if g.bl_idname == 'GeometryNodeTree' and TAG in g
               and g.library is None and g[TAG] != VERSION]:
        _rebuild(ng)


_MSG_OWNER = object()
_WIRE_TAG = 'mw_cable_edit_wire'   # on a cable whose wireframe _wire_sync turned on (it alone turns it off again)


def _wire_sync():
    '''While any mesh is in Edit Mode, every procedural cable shows its generated-mesh wireframe
       on top of the shaded view (Ryuu, 2026-11-17: see the cable's topology preview when
       editing a mesh); out of it, the overlay is cleared on the cables turned on here alone, so
       a cable's own Show Wireframe stays — 2026-11-19: any Tab in and out turned it off. Run on
       every mode change and after an undo / redo / file load — 2026-11-19: the Tab-out undo step
       is stored before the mode change is seen, so Ctrl+Z put every cable's wireframe back on in
       Object Mode (and off in Edit Mode).'''
    try:
        on = bpy.context.mode == 'EDIT_MESH'
        for c in bpy.data.objects:
            if c.type != 'CURVE' or c.library is not None or not c.get('mw_cable'):
                continue
            if on:
                if not c.show_wire:
                    c.show_wire = True
                    c[_WIRE_TAG] = 1
            elif _WIRE_TAG in c:
                if c.show_wire:
                    c.show_wire = False
                del c[_WIRE_TAG]
    except Exception as e:
        print(F'MeshWorks: cable wireframe toggle failed: {e}')


def _on_mode(*_a):
    '''Tab into an array: its own mesh onto its first copy first, so the cage is on a real one.
       Then the cables' Edit Mode wireframe (_wire_sync).'''
    try:
        ob = bpy.context.active_object
        if ob is not None and ob.mode == 'EDIT' and str(ob.get('mw_cable_role', '')).startswith('arr'):
            _base_fix(ob, bpy.context.evaluated_depsgraph_get(), editing=True)
    except Exception as e:
        print(F'MeshWorks: array part not put on its copy: {e}')
    _wire_sync()


def _mode_watch():
    bpy.msgbus.clear_by_owner(_MSG_OWNER)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Object, 'mode'), owner=_MSG_OWNER, args=(), notify=_on_mode)


# ─── the tool ────────────────────────────────────────────────────────────────

def _chain(context, a=None, n=None, on=None):
    '''The next cable's tool run, once this one has finished (and pushed its undo step); a / n: its first end, on the
       object on.'''
    from .ot import _defer_adjust
    kw = {'resume': True}
    if a is not None:
        kw.update(has_a=True, start_a=tuple(a), start_n=tuple(n))
        if on is not None:
            kw['start_on'] = on.name
    _defer_adjust(lambda mode: bpy.ops.meshworks.cable(mode, **kw), ctx=context)


class MESHWORKS_OT_cable(types.Operator):
    '''𝗖𝗹𝗶𝗰𝗸 𝘁𝘄𝗼 𝗳𝗮𝗰𝗲𝘀: add a cable.\nOn a picked cable: adjust it. With a model picked: caps.\n𝗖𝘁𝗿𝗹+𝗰𝗹𝗶𝗰𝗸: the model as caps, their strip open.\n𝗔𝗹𝘁+𝗰𝗹𝗶𝗰𝗸: the model as an array, a second if one's on'''
    bl_idname = 'meshworks.cable'
    bl_label = 'Cable'
    bl_options = {'REGISTER', 'UNDO'}

    resume: props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
    has_a: props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
    start_a: props.FloatVectorProperty(size=3, options={'HIDDEN', 'SKIP_SAVE'})
    start_n: props.FloatVectorProperty(size=3, options={'HIDDEN', 'SKIP_SAVE'})
    start_on: props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})   # the object the first end is on

    # the key panel on the right (H), the keys of the mode the tool is in (_keys_now; the bottom box keeps the values
    # — Ryuu, 2026-11-21: "we need the H menu, just like for other tools ... on the right hand side"; the bottom box's
    # key lists were "terrible to read"). The idle keys:
    _KEYS = [
        ('Click a face', 'Next cable'),
        ('Drag an end', 'Move it'),
        ('S', 'Thickness'),
        ('Ctrl+S', 'Cap size'),
        ('D', 'Displacement'),
        ('X', 'Droop'),
        ('C', 'Caps'),
        ('A', 'Array'),
        ('Shift+A', 'Second array'),
        ('M', 'Multi-cable'),
        ('R', 'Turn a cap'),
        ('F', 'Flip caps'),
        ('W', 'Parented on / off'),
        ('1 2 3 0', 'Subdivision'),
        ('Ctrl+Scroll', 'Profile'),
        ('Space', 'Approve'),
        ('Right-click', 'Back a step'),
        ('H', 'Hide this panel'),
    ]

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and context.area is not None and context.area.type == 'VIEW_3D'

    @property
    def _rv3d(self):
        '''The view every pick reads: the tool's region's own, as it is now (Quad View: the quadrant it started in;
           leaving Quad View hands that region the User view and frees its own); the area's for a region with none.'''
        rv = self._region.data
        return rv if rv is not None else self._rv3d_area

    # ── start / end ──
    def invoke(self, context, event):
        from . import _boolsnap_modal_running
        if _boolsnap_modal_running(context, 'MESHWORKS_OT_cable'):
            return {'CANCELLED'}   # already running (Alt + C again passes through it)
        area = context.area
        region = context.region
        if region is None or region.type != 'WINDOW':
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        if region is None:
            return {'CANCELLED'}
        self._region = region
        # (_rv3d: the region's own view — 2026-11-19: it was the area's region_3d, in Quad View always the top-right
        # one's, so in the Top view the dots showed away from the mouse and clicks landed on the wrong face)
        self._rv3d_area = area.spaces.active.region_3d   # (-b: a region never drawn has no view of its own)
        self._state = 'A'
        self._edit = None          # what the mouse drags: 'S', 'D', 'X', 'G' (an end, self._grab) or None
        self._grab = None          # 'A' / 'B': the end being moved
        self._near_end = None      # 'A' / 'B': the end a press would grab (lit)
        self._ob = None            # the cable
        self._made = False         # made by this run (a right-click takes it back) or picked to adjust
        self._A = self._nA = self._B = self._nB = None
        self._A_on = self._B_on = None   # the objects the ends are on (each end follows its own: parented)
        self._follow = True              # parented (W): a new cable is
        self._parts_was = {}             # a cable picked to adjust: its caps / arrays as they were (role: ob, mesh, src)
        self._sib_was = []               # its bundle's copies' the same way: [(copy, {role: (ob, mesh, src)})]
        self._sib_kept = []              # those copies M took out of the scene: [(copy, its collections, its parts')]
        self._finished = False           # Space / a click: set by _finish alone (any other end puts back: _put_back)
        self._restored = False           # _restore done (a right-click or Esc out)
        self._run_start(context)         # what the run may change outside the cable in hand, noted (_RUN)
        self._hover = None
        self._bm = {}              # this run's bevel-less meshes for the dots: session_uid -> (bm, bvh, tol)
        self._dotc = {}            # (session_uid, face, density) -> (dots, world normal)
        self._rope = None
        self._timer = None
        self._bvh = None
        self._show_keys = _qui.key_panels_shown()
        self._last_x, self._last_y = event.mouse_x, event.mouse_y
        self._acc = 0.0
        self._sel = (list(context.selected_objects), context.view_layer.objects.active)
        sc = context.scene
        self._r = sc.meshworks_cable_radius        # 0: from the first face's object
        self._dk = sc.meshworks_cable_d            # displacement as a share of the ends' distance
        self._lk = sc.meshworks_cable_lead         # the dropped cable's stiff part, as a share of it too
        self._prof = max(0, min(len(PROFILES) - 1, sc.meshworks_cable_profile))
        ob = context.active_object
        self._picked_part = None   # a cap of the cable the tool was started from: the one Save keeps
        if not self.resume and is_part(ob) and ob.select_get():
            # a cable's cap or array picked: its cable, as if picked itself (Q > Cable adjusts it)
            self._picked_part = ob
            cab_ = ob.get('mw_cable_part_of')
            if _alive(cab_) and cab_.users_collection:
                try:
                    for o in context.selected_objects:
                        o.select_set(False)
                    cab_.select_set(True)
                    context.view_layer.objects.active = cab_
                    ob = cab_
                except RuntimeError:
                    pass
        main_ = ob.get('mw_cable_bundle_of') if is_cable(ob) else None
        if (main_ is not None and not self.resume and ob.select_get() and _alive(main_) and main_.users_collection
                and any(s_ == ob for _k, s_ in _bundle_members(main_))):
            # one of a bundle's copies picked (M): its cable, the bundle with it
            try:
                for o in context.selected_objects:
                    o.select_set(False)
                main_.select_set(True)
                context.view_layer.objects.active = main_
                ob = main_
            except RuntimeError:
                pass
        # (a cable whose points were all deleted in Edit Mode: a new cable starts, as with nothing selected — adjusting
        # it raised an IndexError and left it out of follow; 0.4 round 1)
        adjust = not self.resume and is_cable(ob) and ob.select_get() and len(ob.data.splines) > 0
        # a model of yours selected with the cable (the cable active): it's the cable's cap, on both ends (Ryuu,
        # 2026-11-04: "Click on the cap, shift click on the cable, Q cable, and this would add caps to both ends")
        src = next((o for o in context.selected_objects if o != ob and _cap_model(o)), None) if adjust else None
        # Q > Cable with a model of yours selected: a plain click (or Alt+C) puts it on as the caps; Ctrl + click the
        # same with C's strip up; Alt + click it's the array's part, A's strip up (Ryuu, 2026-12-01: "control click on
        # cable ... it's going to bring you into that cable menu in caps menu, adding that cap to collection and adding
        # that cap to the cable. Conversely, when you're going to alt click it, then you're going to have this array
        # menu being open"; till then Ctrl + click was the array, his 2026-11-04). A mouse click only: Alt+C holds Alt
        # too, and stays the caps ("that's kind of a quicker way ... usually gonna be adding caps")
        as_part = adjust and src is not None and event.alt and event.type == 'LEFTMOUSE'
        caps_up = adjust and src is not None and event.ctrl and not as_part
        # a plain click (or Alt+C) since 2026-12-09: the model waits, nothing on the cable nor in a library till C (the
        # caps, into My Caps) or A / Shift + A (the array's part, into My Arrays) — Ryuu: "when I press C, that's when
        # it's going to add it to the cable and to the presets. If I'm going to press A, it's going to add it to the
        # array and the array presets" (_mine_take). Ctrl / Alt + click on Q > Cable still do C's / A's at once
        pending = adjust and src is not None and not as_part and not caps_up
        self._mine = {'C': src, 'A': src} if pending else {}
        # C's choices, none first: your models on cables in this file as caps, then the library (shipped, then yours).
        # A cap is a name (the library's) or a model of yours (an object)
        self._caps = [''] + _scene_caps(None if (as_part or pending) else src) + cap_names()
        # A's (Shift + A's), its own library since 2026-12-01 (Ryuu: "you're going to be seeing not caps, but actually,
        # stuff that can be arrayed"): your models on cables here as array parts, then My Arrays' (shipped, then
        # yours); a cap an old scene's array still has shows too while it's on (_arr_tiles)
        self._arrs = [''] + _scene_parts(src if as_part else None) + array_names()
        # the strip read again as My Caps changes (a Save, rename or delete; in Explorer or its own window too —
        # 2026-11-21: caps deleted from the folder stayed in it while the tool ran): _caps_refresh (My Arrays too)
        self._caps_sig = _caps_sig()
        self._arrs_sig = _caps_sig('arrays')
        self._caps_t = 0.0
        self._extra = set()        # caps not in the library that a cable here has (kept in the strip)
        self._extra_arr = set()    # array parts not in My Arrays that a cable here has (kept in A's strip)
        self._strip_last = None    # the last tile clicked: (key, when, mode), for a double-click's rename
        self._strip_del_hover = None
        _STRIP_DONE.clear()
        _PARTS['off'] = {}   # (this run's alone)
        last = sc.meshworks_cable_cap
        if last.startswith('obj:'):
            o = bpy.data.objects.get(last[4:])
            self._cap = o if _cap_model(o) else ''
            if self._cap and self._cap not in self._caps:
                self._caps.insert(1, self._cap)
        else:
            self._cap = last if last in self._caps else ''
        self._cap_s = sc.meshworks_cable_cap_s
        self._scene_k = {}        # a model of yours as the cap: its Cap Base (1 / the cable's radius as it went on)
        self._pics_done = set()   # the models whose pictures were made this run
        self._tex_gen = _thumb_gen[0]
        self._note = None         # (a line for the HUD, until when): Save's answer
        self._fill = sc.meshworks_cable_fill
        self._flip = sc.meshworks_cable_cap_flip
        self._subd = 0   # a new cable starts with no subdivision, not the last one used (Ryuu, 2026-12-08: too much topology out of the gate)
        # the array (A): its part ('' none, a name of My Arrays', a model of yours) as last used; how many, the gap and
        # the slide start fresh on each cable (a new cable gets no array till A)
        lastp = sc.meshworks_cable_part
        if lastp.startswith('obj:'):
            o = bpy.data.objects.get(lastp[4:])
            self._part = o if _cap_model(o) else ''
            if self._part and self._part not in self._arrs:
                self._arrs.insert(1, self._part)
        else:
            self._part = lastp if lastp in self._arrs else ''   # (My Arrays' since 2026-12-01: never a cap's)
        self._part_n = 0
        self._part_gap = max(0.05, sc.meshworks_cable_part_gap)
        self._part_slide = 0.5
        self._part_s = max(0.05, sc.meshworks_cable_part_s)
        self._part_spread = sc.meshworks_cable_part_spread   # (E: spread, not a row)
        self._part_span = 1.0                                # (spread: 0 end to end ... 1 the whole cable)
        # (Y: the part turned in its own mesh, a quarter turn a press; remembered with the part)
        self._part_turn = _turn_e(_turn_m3(sc.meshworks_cable_part_turn)) if self._part else _NO_TURN
        self._part_k = {}         # a model of yours as the part: its Part Base, as _scene_k for caps
        # two arrays (A; Shift + A): the one up in self._part*, both in self._arrays (the other's state kept there)
        self._ai = 0
        self._arrays = [None, {'part': '', 'n': 0, 'gap': 1.0, 'slide': 0.5, 's': 1.0, 'spread': True, 'span': 1.0,
                               'turn': _NO_TURN}]
        self._tex = {}
        self._gravity = sc.meshworks_cable_gravity
        self._slack = min(1.0, max(0.0, sc.meshworks_cable_slack))   # Tension's other side: 0 = tight
        self._L = None
        self._lead = None
        self._orig = None
        # M: a bundle of cables of the same kind between the same two spots — this one and copies packed round it, each a
        # cable of its own that runs along this one's path at its place in the bundle, its values this one's
        self._multi_n = 1          # how many, this one too
        self._multi_gap = 1.0      # their spacing, x the automatic one (Shift + Scroll)
        self._sibs = []            # the copies, in their places' order
        self._sib_sig = None       # the values the copies were last given
        self._orig_multi = (1, 1.0)   # a cable picked to adjust: its bundle as it was (a right-click puts it back)
        if adjust:
            try:
                self._adjust_start(context, ob, None if (as_part or pending) else src)
                if as_part:
                    # no array on it yet: the first; one there already: the second (Shift + A's), the first left as it
                    # is; both there: the second's part swapped for it (Ryuu, 2026-12-01: "If there is an array on a
                    # cable, should create a secondary array with that element ... if there isn't an array, it's going
                    # to add an array")
                    which = 1 if (self._part and self._part_n > 0) else 0
                    self._arr_select(context, which)
                    self._part, self._part_s = src, 1.0
                    self._part_k[src] = 1.0 / max(self._r, 1e-9)
                    self._edit_start(context, 'A', event, which=which)
                elif caps_up:
                    self._edit_start(context, 'C', event)
            except Exception:
                self._put_back(context)   # (what it changed put back before the error shows — 2026-11-22)
                self._cleanup(context)
                raise
            if src is not None and src.library is None and not pending:
                # into My Caps at once, the cable on that cap: the model can go from the scene (_keep_mine); the
                # array's part (Alt + click) into My Arrays, the array on that part (2026-12-01: never into My Caps)
                try:
                    self._keep_mine(context, src, 'A' if as_part else 'C')
                except Exception as e:
                    print(F'MeshWorks: {src.name} not saved to {"My Arrays" if as_part else "My Caps"}: {e}')
        elif self.has_a:
            self._A, self._nA = Vector(self.start_a), Vector(self.start_n).normalized()
            self._A_on = bpy.data.objects.get(self.start_on) if self.start_on else None
            self._state = 'B'
        self._hover_at(context, event)
        self._hud_handler = bpy.types.SpaceView3D.draw_handler_add(self._draw, (), 'WINDOW', 'POST_PIXEL')
        _tag(context)
        self._poll_timer = context.window_manager.event_timer_add(0.5, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _adjust_start(self, context, ob, src=None):
        '''Q > Cable on a cable: straight to its values, the cable as it was kept for a right-click; src: a model of
           yours selected with it, its new cap.'''
        self._ob = ob
        self._made = False
        self._state = 'ADJ'
        # (still settling from a move of its objects: settled first, and never shaped from outside while it's in hand)
        _follow_settle_now(ob)
        self._A, self._nA, self._B, self._nB = _ends(ob)
        _FOLLOW['tool'].add(ob.session_uid)   # (after _ends: a failure there never leaves it marked in hand)
        self._follow = bool(ob.get('mw_cable_follow', 1))
        self._A_on = self._end_on(context, ob, 'a', self._A)
        self._B_on = self._end_on(context, ob, 'b', self._B)
        chord = (self._B - self._A).length
        self._L = float(ob.get('mw_cable_d', 0.5 * chord))
        self._dk = self._L / chord if chord > 1e-12 else self._dk
        mod = _cable_mod(ob)
        if mod is not None and mod.node_group.library is None and mod.node_group.get(TAG) != VERSION:
            # a cable from an older MeshWorks: its group brought up to date in place, its values kept by name.
            # Without it a version-2 cable had no Cap / Cap Scale / Fill Caps / Subdivisions, so C, F and 1 2 3 did
            # nothing on it (Ryuu, 2026-11-04: "I clicked the cap and it didn't appear on the cable"). Every cable on it
            # gets its caps and arrays as objects (11)
            _rebuild(mod.node_group)
        ins = _inputs(mod) if mod is not None else {}
        self._r = float(ins['Radius'].value) if 'Radius' in ins else float(ob.get('mw_cable_r', 0.01))
        self._prof = int(ins['Profile'].value) if 'Profile' in ins else int(ob.get('mw_cable_p', 0))
        self._prof = max(0, min(len(PROFILES) - 1, self._prof))
        cap_ob = ins['Cap'].value if 'Cap' in ins else None
        tag = str(cap_ob.get('mw_cable_part', '')) if cap_ob is not None else ''
        if tag.startswith('cap:'):
            self._cap = tag[4:]
            cap_object(context, self._cap)   # (the file's copy brought up to date when its library file is newer)
        elif _cap_model(cap_ob):
            self._cap = cap_ob   # a model of yours, as big as it went on
            self._scene_k[cap_ob] = float(ins['Cap Base'].value) if 'Cap Base' in ins else 1.0
        else:
            self._cap = ''
        if self._cap and self._cap not in self._caps:
            if isinstance(self._cap, str):
                self._caps.append(self._cap)
                self._extra.add(self._cap)
            else:
                self._caps.insert(1, self._cap)
        self._cap_s = float(ins['Cap Scale'].value) if 'Cap Scale' in ins else 1.0
        self._flip = bool(ins['Cap Flip'].value) if 'Cap Flip' in ins else False
        self._fill = bool(ins['Fill Caps'].value) if 'Fill Caps' in ins else False
        self._subd = _subsurf_level(ob)   # (MW Subdivision's, 14)
        # its array (A), as a cap is read: My Arrays' part (tagged 'arr:'), a model of yours, or (an old scene's: before
        # 2026-12-01 the array took its part from the caps) My Caps' cap, kept on as it is
        part_ob = ins['Part'].value if 'Part' in ins else None
        self._part = self._part_read(context, part_ob, ins, 'Part Base', self._part)
        self._arr_keep(self._part)
        self._part_n = int(ins['Part Count'].value) if 'Part Count' in ins else 0
        if self._part_n:
            self._part_gap = float(ins['Part Spacing'].value)
            # (0 to 1, as A's mouse slides it: an older scene's past an end, -0.38 say, sits where 0 does now — held
            # at the cap — and would leave the mouse a dead stretch back to 0)
            self._part_slide = max(0.0, min(1.0, float(ins['Part Slide'].value)))
            self._part_s = float(ins['Part Scale'].value)
            self._part_spread = bool(ins['Part Spread'].value) if 'Part Spread' in ins else False
            self._part_span = float(ins['Part Span'].value) if 'Part Span' in ins else 1.0
            self._part_turn = _turn_e(_turn_m3(ins['Part Turn'].value)) if 'Part Turn' in ins else _NO_TURN
        # its second array (Shift + A), read the same way
        p2 = ins['Part 2'].value if 'Part 2' in ins else None
        st2 = dict(self._arrays[1])
        st2['part'] = self._part_read(context, p2, ins, 'Part 2 Base', st2['part'])
        self._arr_keep(st2['part'])
        st2['n'] = int(ins['Part 2 Count'].value) if 'Part 2 Count' in ins else 0
        if st2['n']:
            st2.update(gap=float(ins['Part 2 Spacing'].value),
                       slide=max(0.0, min(1.0, float(ins['Part 2 Slide'].value))),   # (0 to 1: as Part's above)
                       s=float(ins['Part 2 Scale'].value), spread=bool(ins['Part 2 Spread'].value),
                       span=float(ins['Part 2 Span'].value) if 'Part 2 Span' in ins else 1.0,
                       turn=_turn_e(_turn_m3(ins['Part 2 Turn'].value)) if 'Part 2 Turn' in ins else _NO_TURN)
        self._arrays[1] = st2
        self._gravity = bool(ob.get('mw_cable_g', False))
        self._slack = min(1.0, max(0.0, float(ob.get('mw_cable_slack', self._slack))))
        self._lead = float(ob.get('mw_cable_lead', 0.25 * self._L))
        self._lk = self._lead / chord if chord > 1e-12 else self._lk
        sp = ob.data.splines[0]
        self._orig = {
            'pts': [(tuple(p.co), tuple(p.handle_left), tuple(p.handle_right), p.handle_left_type,
                     p.handle_right_type) for p in sp.bezier_points] if sp.type == 'BEZIER' else None,
            'res': ob.data.resolution_u, 'r': self._r, 'L': self._L, 'g': self._gravity, 'slack': self._slack,
            'lead': self._lead, 'prof': self._prof, 'cap': self._cap, 'cap_s': self._cap_s, 'fill': self._fill,
            'subd': self._subd, 'subsurf': _subsurf_state(ob),
            'roll': {n_: tuple(ins[n_].value) for n_ in ('Roll A', 'Roll B') if n_ in ins},
            'turn': {k_: ob[k_] for k_ in ('mw_cable_roll_a', 'mw_cable_roll_b') if k_ in ob},
            'flip': self._flip,
            'part': (self._part, self._part_n, self._part_gap, self._part_slide, self._part_s, self._part_spread,
                     self._part_span, getattr(self, '_part_turn', _NO_TURN)),
            'part2': dict(self._arrays[1]),
        }
        # its caps and arrays as they are (a right-click puts these very ones back, your edits and materials on them),
        # then any missing made (one deleted by hand, a cable appended without its own)
        self._parts_was = {r_: (p_, p_.data, p_.get('mw_cable_src')) for r_, p_ in parts(ob).items()}
        # (one you deleted, still the cable's: shown again in the run, deleted again by a right-click — 2026-11-22,
        # a right-click linked it back with no undo step)
        self._parts_off = {p_.session_uid for p_ in parts(ob).values() if not p_.users_collection}
        parts_sync(ob, context, defer=True)
        # its bundle (M): the copies in hand with it, the count and spacing as they were (a right-click puts them back)
        g_ = ob.get(_BUNDLE_KEY)
        self._bundle_was = g_.to_dict() if g_ is not None else None   # (as it was: a copy you deleted kept on it)
        members = _bundle_members(ob) if g_ is not None else []
        if members:
            self._sibs = [s_ for _k, s_ in members]
            # (their caps and arrays as they are: a right-click puts these very ones back too — 2026-11-21, made again
            # from the cable's cap instead, a copy's bevel the run had switched off stayed off for good)
            self._sib_was = [(s_, {r_: (p_, p_.data, p_.get('mw_cable_src')) for r_, p_ in parts(s_).items()})
                             for s_ in self._sibs]
            self._parts_off |= {p_.session_uid for s_ in self._sibs for p_ in parts(s_).values()
                                if not p_.users_collection}
            for s_ in self._sibs:
                _FOLLOW['tool'].add(s_.session_uid)
            self._multi_n = len(self._sibs) + 1
            self._multi_gap = float(g_.get('gap', 1.0))
        self._orig_multi = (self._multi_n, self._multi_gap)
        if src is not None:
            # your model on both ends as big as you made it (S then grows it with the cable); a right-click on the
            # cable still puts it back as it was
            # (kept in My Caps at once and the cable put on that cap: _keep_mine, from invoke — Ryuu, 2026-11-22, his
            # 11-21 "it shouldn't be automatic" turned round: "it's gonna add that cap to the cable and at the same time
            # save it to the file"; 11-23: no Space for it)
            self._cap, self._cap_s = src, 1.0
            self._scene_k[src] = 1.0 / max(self._r, 1e-9)
            self._apply_ends(context)

    def _cleanup(self, context):
        # (2026-11-22: the copies M took out go with Space alone — _finished, set by _finish; every other end has put
        # back what the run changed first: _put_back)
        if getattr(self, '_finished', False):
            self._kept_go()
        else:
            self._kept_back(context)
        _run_done()
        self._timer_stop(context)
        if getattr(self, '_poll_timer', None) is not None:
            try:
                context.window_manager.event_timer_remove(self._poll_timer)
            except Exception:
                pass
            self._poll_timer = None
        h = getattr(self, '_hud_handler', None)
        if h is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
            except Exception:
                pass
            self._hud_handler = None
        for bm, _bvh, _tol in getattr(self, '_bm', {}).values():
            try:
                bm.free()
            except Exception:
                pass
        self._bm = {}
        self._dotc = {}
        self._tex = {}
        _FOLLOW['tool'].clear()   # (its cable out of hand: it follows its objects again, if parented)
        _PARTS['off'] = {}   # (left as they are when the run ends any other way: never kept past it)
        try:
            _parts_purge()   # the caps / arrays the run took off, and the meshes it replaced
        except Exception as e:
            print(F'MeshWorks: cable parts not tidied: {e}')
        _thumbs_drop()   # the cap pictures' images: the tool's alone
        try:
            _parts_tidy()
        except Exception as e:
            print(F'MeshWorks: cable parts not tidied: {e}')
        _run_end()
        try:   # (its own count changes are its one undo step, or none: never more for a copy's parts — _copies_fresh)
            _PARTS['seen'].update({sc.name: len(sc.objects) for sc in bpy.data.scenes})
        except Exception:
            pass
        _tag(context)

    def cancel(self, context):
        self._put_back(context)   # (Blender ending it, a window closed: as a right-click out — 2026-11-22)
        self._cleanup(context)

    # ── the modal ──
    def modal(self, context, event):
        try:
            out = self._modal(context, event)
            if self._sibs and event.type != 'TIMER' and out & {'RUNNING_MODAL', 'PASS_THROUGH'}:
                self._bundle_values(context)   # (M's copies: whatever this event changed on the cable, on them too)
            return out
        except Exception:
            self._put_back(context)   # (an error: as a right-click out, nothing left in no undo step — 2026-11-22)
            self._cleanup(context)
            raise

    def _modal(self, context, event):
        from .ot import _is_view_nav_event
        if self._ob is not None:
            try:
                alive = self._ob.name in bpy.data.objects
            except ReferenceError:
                alive = False
            if not alive:   # undone / deleted under the tool
                self._put_back(context)
                self._cleanup(context)
                return self._out()
        t, v = event.type, event.value
        if _STRIP_DONE:
            self._strip_done(context)   # (a cap dialog's OK: Save, rename, delete)
        if t == 'TIMER':
            if self._edit in ('C', 'A') and self._caps_refresh(context):
                _tag(context)
            if self._rope is not None and self._timer is not None:
                # (only while it drops: the strip's half-second timer stepped a settled cable again — 2026-11-21)
                done = self._rope.step()
                _write_rope(self._ob, self._rope.P, self._nA, self._nB)
                _parts_place(self._ob)
                self._bundle_shape(context)   # (a bundle hangs with it)
                if done:
                    self._timer_stop(context)
                _tag(context)
            return {'PASS_THROUGH'}
        if _is_view_nav_event(event) or (event.alt and t in {'LEFTMOUSE', 'RIGHTMOUSE', 'MIDDLEMOUSE'}):
            return {'PASS_THROUGH'}
        if t in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            step = 1 if t == 'WHEELUPMOUSE' else -1
            if event.ctrl and self._state == 'ADJ':
                # Ctrl + Scroll: the next / last profile, in any mode (Ryuu, 2026-11-04: "control scrolling, going to
                # be scrolling through the profiles on the cable ... it could be in any mode")
                self._prof = (self._prof + step) % len(PROFILES)
                self._apply_prof()
                if self._gravity:
                    self._shape(context)   # a flat one keeps off the meshes by its thin side
                _tag(context)
                return {'RUNNING_MODAL'}
            if event.ctrl and self._edit is None:
                from . import _BOOLSNAP_OVERLAY, _BOOLSNAP_DENSITY_MAX
                st = _BOOLSNAP_OVERLAY
                st['density'] = max(1, min(_BOOLSNAP_DENSITY_MAX, st['density'] + step))
                self._hover_at(context, event)
                _tag(context)
                return {'RUNNING_MODAL'}
            if (event.shift and self._edit == 'A' and not getattr(self, '_part_sizing', False)
                    and not getattr(self, '_part_spreading', False)):
                # Shift + Scroll in A: the strip's next / last part (Ryuu, 2026-12-07: "scrolling through the inserts
                # for the array", a click on each was the only way; not Ctrl, "control scroll changes the cable type";
                # "If you go into shift scroll, you're going to scroll through the elements on the array"). The gap it
                # had went to Alt + Scroll
                self._part_step(context, step)
                _tag(context)
                return {'RUNNING_MODAL'}
            if self._edit is not None and self._edit != 'G':
                self._wheel(step, event.alt if self._edit == 'A' else event.shift)   # (A's gap: Alt; the rest: Shift)
                _tag(context)
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        if t == 'MOUSEMOVE':
            if self._edit == 'G':
                self._grab_move(context, event)
            elif self._edit == 'C':
                # the caps: the mouse alone only lights the picture it's over; a drag on a cap sizes them (Ryuu,
                # 2026-11-04: the mouse sizing them fought reaching for a picture)
                if getattr(self, '_cap_drag', False):
                    self._drag(context, event)
                else:
                    self._caps_refresh(context)
                    self._strip_hover = self._strip_pick(context, event)
                    self._strip_del_hover = self._strip_del_at(context, event)
                    self._near_end = self._end_at(context, event)
            elif self._edit == 'A':
                # the array: the mouse slides the row along the cable (Ryuu: "move your mouse to adjust array sliding"),
                # except over the strip, where it only lights the picture it's over (reaching for one slides nothing)
                over = (self._in_strip(context, event) and not getattr(self, '_part_sizing', False)
                        and not getattr(self, '_part_spreading', False))
                self._caps_refresh(context)
                self._strip_hover = self._strip_pick(context, event) if over else None
                self._strip_del_hover = self._strip_del_at(context, event) if over else None
                if over:
                    self._last_x, self._last_y = event.mouse_x, event.mouse_y
                else:
                    self._drag(context, event)
            elif self._edit == 'M':
                self._last_x, self._last_y = event.mouse_x, event.mouse_y   # (the counter goes with the mouse)
            elif self._edit is not None:
                self._drag(context, event)
            else:
                self._hover_at(context, event)
                self._near_end = self._end_at(context, event) if self._state == 'ADJ' else None
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'LEFTMOUSE' and v == 'RELEASE' and self._edit == 'G':
            self._edit = self._grab = None   # the end set where it was let go
            self._near_end = self._end_at(context, event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'LEFTMOUSE' and v == 'RELEASE' and self._edit == 'C' and getattr(self, '_cap_drag', False):
            self._cap_drag = False   # the caps' size set where it was let go (the strip stays up)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'LEFTMOUSE' and v == 'DOUBLE_CLICK' and self._state == 'ADJ' and self._dbl_rename(context, event):
            # a double-click on a cap of yours: its name (Ryuu, 2026-11-21: "some renaming option ... double click")
            return {'RUNNING_MODAL'}
        if v != 'PRESS':
            return {'RUNNING_MODAL'} if t in {'LEFTMOUSE', 'RIGHTMOUSE'} else {'PASS_THROUGH'}

        if t == 'H':
            self._show_keys = _qui.flip_key_panels(self._show_keys)
            _tag(context)
            return {'RUNNING_MODAL'}
        # undo / redo / undo history stay in the tool: nothing of this run is pushed yet, so Blender's Ctrl+Z went back
        # past the tool's start, the cable in hand lost for good (0.4 round 1)
        if t == 'Z' and (event.ctrl or event.oskey):
            return {'RUNNING_MODAL'}
        # the view's own keys carry on (Z: shading, Alt + Z: X-ray, Ctrl + Space: the area full size); the rest are
        # the tool's, so nothing else (a move, a delete) starts on the cable mid-way
        if (t == 'Z' and not self._turn_key(event)) or event.alt or (t == 'SPACE' and event.ctrl):
            return {'PASS_THROUGH'}

        if self._state in ('A', 'B'):
            out = self._pick_key(context, event)
        else:
            out = self._adjust_key(context, event)
        return {'RUNNING_MODAL'} if out == {'PASS_THROUGH'} else out

    def _pick_key(self, context, event):
        t = event.type
        if t == 'LEFTMOUSE':
            h = self._hover_at(context, event)
            if h is None:
                # a click off every face: out of the tool, as Esc (Ryuu, 2026-11-04: "if you click on an empty space,
                # it should exit the cable operation, just like pressing escape"); a first end placed goes with it
                self._put_back(context)
                self._cleanup(context)
                return self._out()
            if self._state == 'A':
                self._A, self._nA = h['p'], h['n']
                self._A_on = h.get('obj')
                self._state = 'B'
            elif (h['p'] - self._A).length > 1e-6 * max(1.0, self._A.length):
                self._B, self._nB = h['p'], h['n']
                self._B_on = h.get('obj')
                self._make(context, h)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t in {'RIGHTMOUSE', 'ESC'}:
            if self._state == 'B':
                self._state = 'A'
                self._A = self._nA = None
                _tag(context)
                return {'RUNNING_MODAL'}
            self._put_back(context)
            self._cleanup(context)
            return self._out()
        if t in {'SPACE', 'RET', 'NUMPAD_ENTER'}:
            self._put_back(context)
            self._cleanup(context)
            return self._out()
        return {'PASS_THROUGH'}

    def _adjust_key(self, context, event):
        t = event.type
        if self._edit == 'G':
            # an end being dragged: a right-click puts it back, the rest waits for the release
            if t in {'RIGHTMOUSE', 'ESC'}:
                self._grab_back(context)
            elif t in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self._edit = self._grab = None
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'W':
            # parented on / off (Ryuu, 2026-11-05: "I wanted this to be by default parented, and there's going to be a
            # toggle that we can toggle on to unparent them"; "Maybe W"): on, each end moves with the object it's on;
            # set on the cable when it's done (a right-click leaves it as it was)
            self._follow = not self._follow
            self._note = (('Parented: each end moves with its object' if self._follow else
                           'Not parented: it stays put when its objects move'), time.monotonic() + 3.0)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'M':
            # several cables of the same kind side by side between the same two spots (Ryuu, 2026-11-10: "when you
            # click on M, you need to have like a counter on the screen when you can scroll up and down to define how
            # many cables you wanna add. I think maximum should be like 10 ... you press M, then you scroll up and
            # down, and then you click and you confirm"; "if you add caps, you're gonna add the same caps to all these
            # cables"; spacing "uniform"); M again or a click sets it, a right-click puts the count back
            if self._edit == 'M':
                self._edit = None
            else:
                self._edit_start(context, 'M', event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if self._turn_key(event):
            # A's strip up: the array's part a quarter turn round its own axis, in its mesh (_TURN_KEYS: Y; X and Z
            # are Droop and the shading pie)
            self._part_turn_by(context, event, t)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'X':
            # the droop on / off (Ryuu, 2026-11-04: "when I press X, the cable should be droopy. And I can adjust that.
            # And if I press X again, the droopiness is turned off"): it drops with the mouse straight on how much it
            # hangs (the wheel: its stiff parts), or it comes back up ("you can basically bring it back up"). A value
            # being dragged is set first. (C is for caps, A for the array: coming)
            if self._gravity:
                self._edit = None
                self._gravity_off(context)
            else:
                self._edit_start(context, 'X', event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'S' and event.ctrl:
            # the caps' size alone (Ryuu, 2026-11-04: "add ctrl s to adjust just the caps"), never so small the cable
            # doesn't fit their hole; Ctrl + S again or a click sets it
            if self._edit == 'K':
                self._edit = None
            elif not self._cap:
                self._note = ('No caps on this cable yet', time.monotonic() + 3.0)
            else:
                self._edit_start(context, 'K', event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'S' and self._edit == 'A':
            # the array up: S sizes its parts alone, the cable as it is (Ryuu, 2026-11-04: "while you're in array mode, S
            # should be scaling just the array"); S again or a click sets it, the mouse back to sliding them
            if getattr(self, '_part_sizing', False):
                self._part_size_end(context, event)
            else:
                if getattr(self, '_part_spreading', False):
                    self._part_spread_end(context, event)
                self._part_size_start(event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'A':
            # (Ryuu, 2026-11-04: "also add A for secondary array": Shift + A is the second)
            which = 1 if event.shift else 0
            if self._edit == 'A' and which == self._ai:
                self._edit = None                      # its key again sets it
            else:
                self._edit_start(context, 'A', event, which)
                self._mine_take(context, 'A')   # (a model waiting since Alt+C: this array's part, into My Arrays)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t in {'S', 'D', 'C', 'A'}:
            # (C: the caps, picked from the strip of pictures it shows, sized with the mouse — Ryuu, 2026-11-04:
            # "they click on caps and the window pops, and you can choose the cap"; "just simply clicking on it and it
            # scaling it would be enough". A: the array, its parts from the same strip, the wheel how many, the mouse
            # sliding them along)
            if self._edit == t:
                self._edit = None                      # the key again sets it
            else:
                self._edit_start(context, t, event)
                if t == 'C':
                    self._mine_take(context, 'C')   # (a model waiting since Alt+C: the caps, into My Caps)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'E' and self._edit == 'A':
            # the copies spread with the mouse, out to the whole cable or in to end to end (Ryuu, 2026-11-04: "you
            # press E to activate spreading. You move your mouse, you spread them in or out. You press E again, and
            # you're done"); the wheel still how many
            if getattr(self, '_part_spreading', False):
                self._part_spread_end(context, event)
            else:
                if getattr(self, '_part_sizing', False):
                    self._part_size_end(context, event)
                self._part_spread_start(context, event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'R':
            # the cap by the mouse a quarter turn clockwise, as you see it, each press (Ryuu, 2026-11-04: "just press R
            # and gonna flip it by 90 degrees"); the cable's end turns with it
            self._turn_end(context, event)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'F':
            if self._cap:
                # caps on: turned end for end (Ryuu, 2026-11-04: "if you're gonna press F, you're gonna flip them back
                # to front")
                self._flip = not self._flip
            else:
                # none: the ends filled or hollow (Ryuu: "leave them hollow ... key F for adding and removing caps");
                # filled, inset so a subdivision keeps them flat
                self._fill = not self._fill
            self._apply_ends(context)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t in {'ZERO', 'ONE', 'TWO', 'THREE'}:
            # the subdivision (Ryuu: "One, two, three should increase the resolution of the cable. So subdivision");
            # 0 off (Ryuu, 2026-12-08: "1 2 3 0 for turning it off would be nice")
            self._subd = {'ZERO': 0, 'ONE': 1, 'TWO': 2, 'THREE': 3}[t]
            self._apply_ends(context)
            _tag(context)
            return {'RUNNING_MODAL'}
        if self._edit is not None:
            if self._edit == 'A' and getattr(self, '_part_spreading', False) and t in {
                    'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE', 'RIGHTMOUSE', 'ESC'}:
                self._part_spread_end(context, event, back=t in {'RIGHTMOUSE', 'ESC'})
                _tag(context)
                return {'RUNNING_MODAL'}
            if self._edit == 'A' and getattr(self, '_part_sizing', False) and t in {
                    'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE', 'RIGHTMOUSE', 'ESC'}:
                self._part_size_end(context, event, back=t in {'RIGHTMOUSE', 'ESC'})
                _tag(context)
                return {'RUNNING_MODAL'}
            if t == 'LEFTMOUSE' and self._edit in ('C', 'A'):
                gone = self._strip_del_at(context, event)
                if gone is not None:
                    self._ask_delete(context, gone)   # the x in a tile's corner: asked first
                    _tag(context)
                    return {'RUNNING_MODAL'}
                pick = self._strip_pick(context, event)
                if pick == _SAVE:
                    self._save_ask(context)
                    _tag(context)
                    return {'RUNNING_MODAL'}
                if pick == _FOLDER:
                    self._lib_button(context)
                    _tag(context)
                    return {'RUNNING_MODAL'}
                if pick is not None:
                    self._strip_last = (pick, time.monotonic(), self._edit)
            if t == 'LEFTMOUSE' and self._edit == 'A':
                pick = self._strip_pick(context, event)
                if pick is not None:
                    # a picture: that part along the cable, the strip still up (how many and where: the wheel and the
                    # mouse); None: no array. Another part comes in as it's made (Y's turn was the last one's)
                    if pick != self._part:
                        self._part_turn = _NO_TURN
                    self._part = pick
                    if pick and self._part_n <= 0:
                        self._part_n = 5
                    self._apply_parts(context)
                    _tag(context)
                    return {'RUNNING_MODAL'}
                if self._in_strip(context, event):
                    return {'RUNNING_MODAL'}
            if t == 'LEFTMOUSE' and self._edit == 'C':
                pick = self._strip_pick(context, event)
                if pick is not None:
                    # a picture: that cap, and the strip done (Ryuu: "they click on caps and the window pops, and you
                    # can choose the cap, and that's it")
                    self._cap = pick
                    self._apply_ends(context)
                    self._edit = None
                    _tag(context)
                    return {'RUNNING_MODAL'}
                if self._in_strip(context, event):
                    return {'RUNNING_MODAL'}   # between its boxes: nothing (a near miss doesn't close it)
                if self._cap and self._end_at(context, event) is not None:
                    # a press on a cap (at one of the ends): a drag left / right sizes both, the release sets it
                    # (Ryuu: "just simply clicking on it and it scaling it would be enough")
                    self._cap_drag = True
                    self._acc = 0.0
                    self._last_x, self._last_y = event.mouse_x, event.mouse_y
                    self._cap_base = self._cap_s   # (a right-click still goes back to the size before C)
                    _tag(context)
                    return {'RUNNING_MODAL'}
            if t in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'}:
                self._edit = None
            elif t in {'RIGHTMOUSE', 'ESC'}:
                self._edit_back(context)
            _tag(context)
            return {'RUNNING_MODAL'}
        if t == 'LEFTMOUSE':
            last = getattr(self, '_strip_last', None)
            if (last is not None and last[2] == 'C' and time.monotonic() - last[1] < 1.0
                    and self._dbl_rename(context, event)):
                # (a double-click a little slower than Blender's: its second click came as a press, C's strip closed
                # by the first, and finished the tool — 2026-11-21)
                return {'RUNNING_MODAL'}
            end = self._end_at(context, event)
            if end is not None:
                # a press on one of the cable's ends grabs it (Ryuu, 2026-11-04: "these anchors would be showing,
                # and you can just grab them and move them"): it slides over the faces until let go
                self._grab_start(context, end)
                _tag(context)
                return {'RUNNING_MODAL'}
            h = self._hover_at(context, event)
            self._finish(context)
            if h is not None:
                _chain(context, h['p'], h['n'], h.get('obj'))   # on a face: the next cable starts there
            return {'FINISHED'}                   # off every face: this cable kept, the tool done
        if t in {'SPACE', 'RET', 'NUMPAD_ENTER'}:
            self._finish(context)
            return {'FINISHED'}
        if t in {'RIGHTMOUSE', 'ESC'}:
            if self._made:
                self._take_back(context)
                self._state = 'B'
                self._hover_at(context, event)
                _tag(context)
                return {'RUNNING_MODAL'}
            self._restore(context)
            self._put_back(context)   # (the rest the run changed: cap copies, copies M took out — 2026-11-22)
            self._cleanup(context)
            return self._out()
        return {'PASS_THROUGH'}

    # ── the arrays' parts (A, Shift + A: My Arrays since 2026-12-01) ──
    def _part_read(self, context, ob, ins, base, was):
        '''An array's part as its cable has it (ob: the modifier's Part / Part 2), as the tool holds it: My Arrays' name
           (its copy, tagged 'arr:', brought up to date), a model of yours, or an old scene's cap (before 2026-12-01
           the array took its part from the caps: that very object, so the cable keeps it as it is); its Base kept
           for an object (_part_k). was when it has none (invoke's: the last one used).'''
        tag = str(ob.get('mw_cable_part', '')) if ob is not None else ''
        if tag.startswith('arr:'):
            cap_object(context, tag[4:], 'arrays')   # (the file's copy brought up to date when My Arrays is newer)
            return tag[4:]
        if tag.startswith('cap:') or _cap_model(ob):
            if tag.startswith('cap:'):
                cap_object(context, tag[4:])   # (its copy brought up to My Caps' newer shape, as it always was)
            self._part_k[ob] = float(ins[base].value) if base in ins else 1.0
            return ob
        return was

    def _part_k0(self, part):
        '''An object's Part Base when the tool has none for it yet: a library's copy (an old scene's cap) is made round
           a radius-1 cable (1); a model of yours goes on as big as you made it (1 / the cable's radius).'''
        return 1.0 if _lib_copy(part) else 1.0 / max(self._r, 1e-9)

    def _arr_list(self):
        '''A's strip as kept: none, your models as array parts, My Arrays' names (presets first), the extra ones (made
           here the first time for a tool started without invoke's).'''
        arrs = getattr(self, '_arrs', None)
        if arrs is None:
            arrs = self._arrs = [''] + _scene_parts() + array_names()
        return arrs

    def _extra_of(self, kind):
        '''The names a cable here has that its library hasn't (deleted, or another file's), kept in the strip: the
           caps' (_extra), My Arrays' (_extra_arr).'''
        if kind == 'caps':
            return self._extra
        ex = getattr(self, '_extra_arr', None)
        if ex is None:
            ex = self._extra_arr = set()
        return ex

    def _arr_keep(self, part):
        '''An array part this cable has, in A's strip: a name My Arrays hasn't kept as an extra tile, a model of yours
           with the scene's ones; an old scene's cap shows while it's on (_arr_tiles).'''
        tiles = self._arr_list()
        if not part or part in tiles:
            return
        if isinstance(part, str):
            tiles.append(part)
            self._extra_of('arrays').add(part)
        elif not _old_cap(part):
            tiles.insert(1, part)

    def _arr_on(self):
        '''The parts both arrays have now: the one up (self._part) and the other's (kept in self._arrays).'''
        ai = getattr(self, '_ai', 0)
        arrays = getattr(self, '_arrays', None) or ()
        return [getattr(self, '_part', '')] + [st.get('part') for i, st in enumerate(arrays) if st and i != ai]

    def _arr_tiles(self):
        '''A's strip: none, your models as array parts, My Arrays' names (presets first, then yours), the ones this
           cable has that My Arrays hasn't; then a cap an old scene's array still has as its part (before 2026-12-01
           the array took its part from the caps), as an extra tile while one of the arrays has it: till another part
           is picked (Back brings it back with it).'''
        tiles = self._arr_list()
        old = []
        for p in self._arr_on():
            if _old_cap(p) and _alive(p) and p not in tiles and p not in old:
                old.append(p)
        return tiles + old if old else tiles

    def _strip_kind(self):
        '''The library the strip up is for: My Arrays in A (Shift + A), My Caps otherwise.'''
        return 'arrays' if self._edit == 'A' else 'caps'

    def _tiles(self):
        '''The strip's tiles for the mode it's up in: A's (the arrays' parts, never a cap of My Caps'), else C's.'''
        return self._arr_tiles() if self._edit == 'A' else self._caps

    def _part_step(self, context, step):
        '''Shift + Scroll in A: the strip's next part (up) or the one before it (down), from the last round to the
           first; None isn't one (the parts only). Put on as a click on its picture puts it on.'''
        parts = [p for p in self._arr_tiles() if not (isinstance(p, str) and not p)]
        if not parts:
            return
        if self._part in parts:
            i = parts.index(self._part)
        else:
            i = -1 if step > 0 else 0   # (none up: up the first part, down the last)
        pick = parts[(i + step) % len(parts)]
        if pick != self._part:
            self._part_turn = _NO_TURN
        self._part = pick
        if self._part_n <= 0:
            self._part_n = 5
        self._apply_parts(context)

    # ── the cap strip (C) ──
    def _strip(self, context):
        '''The cap strip over the HUD, centred: [(key, x0, y0, x1, y1)] in the region. The caps ('' none, a name, a
           model of yours), then Save (the cap on the cable kept in My Caps) and My Caps; more rows upward when they
           don't fit across. Left of the key panel while it shows (2026-11-21: its last tiles went under it). In A:
           the arrays' parts (_arr_tiles), Save (into My Arrays) and My Arrays.'''
        region = self._region
        k = context.preferences.system.ui_scale
        size, gap = 64.0 * k, 10.0 * k
        items = list(self._tiles()) + [_SAVE, _FOLDER]
        room = max(3.0 * (size + gap), region.width - self._keys_room())
        per = max(3, int((room - 40.0 * k + gap) // (size + gap)))
        y0 = 178.0 * k
        out = []
        for i, key in enumerate(items):
            row, col = divmod(i, per)
            n = min(per, len(items) - row * per)
            x0 = (room - (n * size + (n - 1) * gap)) * 0.5 + col * (size + gap)
            y = y0 + row * (size + 26.0 * k)
            out.append((key, x0, y, x0 + size, y + size))
        return out

    def _keys_room(self):
        '''How wide the key panel on the right is while it shows, its margin with it (as ot._draw_shortcuts_box lays
           it out); 0 while it's hidden (H).'''
        if not getattr(self, '_show_keys', False):
            return 0.0
        try:
            from .ot import _shortcuts_box_layout
            title, keys = self._keys_now()
            return _shortcuts_box_layout(None, title, keys)['box_w'] + 20.0 + 10.0   # (at the HUD Size)
        except Exception:
            return 0.0

    def _strip_pick(self, context, event):
        mx, my = event.mouse_x - self._region.x, event.mouse_y - self._region.y
        for key, x0, y0, x1, y1 in self._strip(context):
            if x0 <= mx <= x1 and y0 <= my <= y1:
                return key
        return None

    def _in_strip(self, context, event):
        '''The mouse over the strip, in a gap between its boxes or on a label (a click there leaves it up).'''
        boxes = self._strip(context)
        if not boxes:
            return False
        k = context.preferences.system.ui_scale
        mx, my = event.mouse_x - self._region.x, event.mouse_y - self._region.y
        return (min(b[1] for b in boxes) <= mx <= max(b[3] for b in boxes)
                and min(b[2] for b in boxes) - 22.0 * k <= my <= max(b[4] for b in boxes))

    def _strip_del_rect(self, context, x0, y0, x1, y1):
        k = context.preferences.system.ui_scale
        return (x1 - 17.0 * k, y1 - 17.0 * k, x1 - 2.0 * k, y1 - 2.0 * k)

    def _strip_del_at(self, context, event):
        '''The cap whose delete icon (the x in its tile's top right corner: My Caps' caps only; in A My Arrays' parts)
           is under the mouse.'''
        mx, my = event.mouse_x - self._region.x, event.mouse_y - self._region.y
        mine = lib_names(self._strip_kind())
        for key, x0, y0, x1, y1 in self._strip(context):
            if isinstance(key, str) and key and key in mine:
                a, b, c, d = self._strip_del_rect(context, x0, y0, x1, y1)
                if a - 2.0 <= mx <= c + 2.0 and b - 2.0 <= my <= d + 2.0:
                    return key
        return None

    def _caps_refresh(self, context, force=False):
        '''The strip as My Caps and the Caps folder have it now (a quarter second apart at most): True when it changed.
           Your models stay in it, and the caps a cable here has that the library hasn't. My Caps' file changed: the
           caps on this cable brought up to it, the pictures taken away meanwhile drawn again (2026-11-21: a cap saved
           in My Caps' own window reached the cable only once its tile was picked, under its old picture). A's strip
           the same way, from My Arrays and the Arrays folder.'''
        now = time.monotonic()
        if not force and now - getattr(self, '_caps_t', 0.0) < 0.25:
            return False
        self._caps_t = now
        a = self._lib_refresh(context, 'caps', force)
        b = self._lib_refresh(context, 'arrays', force)
        return a or b

    def _lib_refresh(self, context, kind, force):
        '''One strip as its library has it now (_caps_refresh): True when it changed.'''
        K = _KINDS[kind]
        sig_at = '_caps_sig' if kind == 'caps' else '_arrs_sig'
        sig = _caps_sig(kind)
        was = getattr(self, sig_at, None)
        if not force and sig == was:
            return False
        setattr(self, sig_at, sig)
        names = part_names(kind)
        cur = self._caps if kind == 'caps' else self._arr_list()
        models = [c for c in cur if c and not isinstance(c, str) and _alive(c)]
        extra = [c for c in sorted(self._extra_of(kind)) if c not in names]
        caps = [''] + models + names + extra
        moved = False
        if was is not None and sig[0] != was[0]:
            if _st(kind)['proc'] is None and not _st(kind)['queue']:
                moved = self._caps_outside(context, kind)
            lib = _library(kind)
            for n in names:
                e = lib.get(n)
                if (e is not None and e[0] != K.blend and not os.path.exists(e[2])
                        and bpy.data.images.get(K.img + n) is not None):
                    _image_drop(n, kind)   # (its picture gone: the old one never shown again)
                    moved = True
            try:
                _pictures_for(context, caps, self._pics_done, kind)
            except Exception as e:
                print(F'MeshWorks: cap pictures not made: {e}')
        if caps == cur:
            return moved
        if kind == 'caps':
            self._caps = caps
        else:
            self._arrs = caps
        return True

    def _caps_outside(self, context, kind='caps'):
        '''The caps this cable has from My Caps brought up to it (kind 'arrays': its arrays' parts, from My Arrays):
           their copies, then the cable's own made again from them (its bundle's too). True when one changed.'''
        K = _KINDS[kind]
        if kind == 'caps':
            # (its caps; and a cap an old scene's array still has as its part)
            names = {self._cap} | {str(p.get('mw_cable_part'))[4:] for p in self._arr_on() if _old_cap(p) and _alive(p)}
        else:
            names = set(self._arr_on())
        names = {c for c in names if isinstance(c, str) and c}
        changed = False
        for n in names:
            ob = next((o for o in bpy.data.objects if o.get('mw_cable_part') == K.tag + n and o.library is None), None)
            if ob is None:
                continue
            me = ob.data
            cap_object(context, n, kind)
            if ob.data != me:
                changed = True
                # (a right-click leaves its parts to be made again, as when it changed before the tool started —
                # 2026-11-21: it put the old ones back as copies of the new cap, never made again)
                self._was_again(ob)
        if changed:
            self._apply_ends(context)
            self._bundle_values(context, force=True)
        return changed

    def _was_again(self, cp):
        '''cp (this file's copy of a cap) changed: the caps and arrays a right-click puts back on it (the cable's, its
           bundle's copies') are made again from it at their next sync, their source let go.'''
        un = lambda was: {r: (o, m, None if s == cp else s) for r, (o, m, s) in was.items()}
        self._parts_was = un(self._parts_was)
        self._sib_was = [(s_, un(w_)) for s_, w_ in getattr(self, '_sib_was', ())]

    def _strip_done(self, context):
        '''What a cap dialog did (Save's name, a rename, a delete), on the tool: the cable on the cap saved, the
           names it holds renamed; the strip read again.'''
        while _STRIP_DONE:
            what = _STRIP_DONE.pop(0)
            if what[0] == 'SAVED':
                _k, name, which, ai = what
                tag = _KINDS['arrays' if which == 'A' else 'caps'].tag + name   # (A's: My Arrays')
                # (a right-click leaves the parts on the copy saved over to be made again from it, as when it changed
                # before the tool started — 2026-11-21: they were put back as copies of its new shape, never made
                # again, so that cable kept the old cap for good)
                cp = next((o for o in bpy.data.objects
                           if o.get('mw_cable_part') == tag and o.library is None), None)
                if cp is not None:
                    self._was_again(cp)
                # (at its Part Scale / Cap Scale still: the shape is saved at the cap's own size — 2026-11-21: with the
                # scale in it and the cable at 1, a right-click put the scale back on top, 2.25 times at 1.5)
                if which == 'A':
                    self._arr_select(context, ai)
                    self._part = name
                    self._part_turn = _NO_TURN   # (saved as it was turned: that's its own shape now)
                    self._apply_parts(context)
                else:
                    self._cap = name
                    self._apply_ends(context)
                self._bundle_values(context, force=True)   # (a bundle's copies at once: the cap may be from one)
                self._note = (F'Saved: {name}', time.monotonic() + 4.0)
            elif what[0] == 'RENAMED':
                self._rename_refs(what[1], what[2], what[3] if len(what) > 3 else 'caps')
                self._note = (F'Renamed: {what[1]} to {what[2]}', time.monotonic() + 4.0)
            elif what[0] == 'DELETED':
                self._extra_of(what[2] if len(what) > 2 else 'caps').discard(what[1])
                self._note = (F'Deleted: {what[1]}', time.monotonic() + 4.0)
            elif what[0] == 'FAILED':
                kind = what[4] if len(what) > 4 else 'caps'
                for a, b in what[2]:
                    self._rename_refs(a, b, kind)   # (a rename My Caps never got: named back)
                # (a Save My Caps never got: the cable keeps this file's copy, so its tile stays in the strip)
                on = [c for c in ((self._cap,) if kind == 'caps' else self._arr_on()) if isinstance(c, str) and c]
                lib = set(part_names(kind))
                for n in (what[3] if len(what) > 3 else ()):
                    if n in on and n not in lib:
                        self._extra_of(kind).add(n)
                self._note = (what[1], time.monotonic() + 6.0)
        self._caps_refresh(context, force=True)
        _tag(context)

    def _rename_refs(self, old, new, kind='caps'):
        '''A cap renamed: every name of it the tool holds (the caps, what a right-click puts back). kind 'arrays': an
           array part of My Arrays' (both arrays' names): a cap and an array part can have the same name.'''
        sw = lambda v: new if isinstance(v, str) and v == old else v
        if kind == 'caps':
            self._cap = sw(self._cap)
        else:
            self._part = sw(self._part)
            for st in self._arrays:
                if st:
                    st['part'] = sw(st['part'])
        for d in (getattr(self, '_was', None), self._orig):
            if not d:
                continue
            if kind == 'caps':
                if 'cap' in d:
                    d['cap'] = sw(d['cap'])
                continue
            if isinstance(d.get('part'), tuple):
                d['part'] = (sw(d['part'][0]),) + tuple(d['part'][1:])
            if isinstance(d.get('part2'), dict):
                d['part2']['part'] = sw(d['part2'].get('part'))
        ex = self._extra_of(kind)
        if old in ex:
            ex.discard(old)
            ex.add(new)

    def _save_source(self, context):
        '''What Save keeps: (object, scale to the cap at its own size on a radius-1 cable, model of yours or None). C:
           the cap you started the tool from, else the one you edited, else the first; A: the array's part (its first
           copy), the same way; a bundle's copies' too (M). Each as the cable shows it, so a cap you edited on your
           cable is saved as you made it (Ryuu, 2026-11-21).'''
        if self._ob is None:
            return None
        # (2026-11-21: a bundle copy's cap edited and picked, the main cable's was saved and the edit lost)
        roles = ('arr_2' if self._ai else 'arr_1',) if self._edit == 'A' else ('cap_a', 'cap_b')
        caps = [p for c in [self._ob] + [s for s in self._sibs if _alive(s)] for r, p in parts(c).items()
                if r in roles and p.users_collection]
        pick = getattr(self, '_picked_part', None)
        if _alive(pick) and pick in caps:
            caps = [pick]
        else:
            edited = [c for c in caps if _part_edited(context, c)]
            caps = edited or caps
        if not caps:
            return None
        ob = caps[0]
        src = ob.get('mw_cable_src')
        model = src if _cap_model(src) else None
        # (without this cable's Cap Scale / Part Scale — 2026-11-21: saved in, every cable on that cap grew by it)
        s = self._part_s if self._edit == 'A' else self._cap_s
        return ob, 1.0 / max(self._r * s, 1e-9), model

    def _save_default(self, ob, model, kind='caps'):
        '''The name Save offers, never one a cap has (2026-11-21: it offered the cap's own, so Save + Enter overwrote it
           for good; typed, the same name still overwrites, the dialog says so): the cap's name, what a model of yours
           was saved as before, or its name, "_1", "_2" ... on when that's taken (Ryuu, 2026-11-21: "a default like
           screws_1"). kind 'arrays': never a name My Arrays' parts have (A's Save).'''
        K = _KINDS[kind]
        names = lib_names(kind) | set(_library(kind))
        src = ob.get('mw_cable_src')
        # (and this file's caps' names: one deleted from My Caps but on cables here was offered — 2026-11-21; a Save
        # of his My Caps never got is offered again to the end on it alone — 2026-11-21, another cable's Save took it
        # over)
        names |= {str(o['mw_cable_part'])[4:] for o in bpy.data.objects
                  if o.library is None and str(o.get('mw_cable_part', '')).startswith(K.tag)
                  and not (o.get(_PENDING) and o == src)}
        tag = str(src.get('mw_cable_part', '')) if src is not None else ''
        if tag.startswith(_LIB_TAGS):
            base = tag[4:]   # (an old scene's cap saved from A: its name, as an array part's)
        elif model is not None:
            was = model.get(K.saved)
            base = (was if isinstance(was, str) and _lib_find(was, kind=kind) is not None
                    else _cap_name(model.name, kind))
        else:
            base = K.default
        keys = {n.casefold() for n in names}
        if base.casefold() not in keys:
            return base
        stem = re.sub(r'_\d+$', '', base) or base   # ("screws_1" offers "screws_2", not "screws_1_1")
        i = 1
        while F'{stem}_{i}'.casefold() in keys:
            i += 1
        return F'{stem}_{i}'

    def _save_ask(self, context):
        '''Save: a name asked for the cap (or the array's part) as it is on the cable; OK keeps it in My Caps (the
           array's part in My Arrays, never My Caps: 2026-12-01).'''
        kind = self._strip_kind()
        if lib_held(kind=kind):
            self._note = (_held_msg(kind), time.monotonic() + 4.0)
            return
        got = self._save_source(context)
        if got is None:
            self._note = ('Nothing to save: no cap on this cable' if self._edit != 'A'
                          else 'Nothing to save: no array on this cable', time.monotonic() + 4.0)
            return
        ob, k, model = got
        _SAVE_SRC.clear()
        _SAVE_SRC.update(ob=ob.name, k=k, which=self._edit, ai=self._ai, model=model.name if model else '', kind=kind)
        _ask('SAVE', name=self._save_default(ob, model, kind), **_lib_kw(kind))
        if _STRIP_DONE:
            self._strip_done(context)   # (a background Blender asks nothing: it's saved already)

    def _mine_take(self, context, which):
        '''A model of yours selected with the cable as Alt+C (or a plain click on Q > Cable) started the tool, waiting
           in self._mine (invoke): C (which 'C') puts it on both ends as the caps and keeps it in My Caps; A / Shift + A
           ('A') makes it the part of the array the key just opened and keeps it in My Arrays (Ryuu, 2026-12-09: "when
           I press C, that's when it's going to add it to the cable and to the presets. If I'm going to press A, it's
           going to add it to the array and the array presets"). The first of the two takes it, the other then opens as
           it always did (a cap model never into My Arrays as well by a look at A). Called after _edit_start: C's / A's
           Right-click or Esc (Cancel) puts the cable back as it was before the key, and the library keeps the model
           however the run ends, as _keep_mine always did. Its library name, or None.'''
        mine = getattr(self, '_mine', None)
        src = mine.get(which) if mine else None
        if mine:
            mine.clear()
        if not _alive(src) or self._ob is None:
            return None
        # its tile in the strip first, as invoke had it before 2026-12-09 (_keep_mine takes it out once My Caps /
        # My Arrays has it; it stays when that can't be, My Caps open in Blender, the cable on the model as it is)
        tiles = self._caps if which == 'C' else self._arr_list()
        if src not in tiles:
            tiles.insert(1, src)
        if which == 'C':
            self._cap, self._cap_s = src, 1.0
            self._scene_k[src] = 1.0 / max(self._r, 1e-9)
            self._apply_ends(context)
        else:
            self._part, self._part_s = src, 1.0
            self._part_k[src] = 1.0 / max(self._r, 1e-9)
            self._part_turn = _NO_TURN
            if self._part_n <= 0:
                self._part_n = 5
            self._apply_parts(context)
        if src.library is not None:
            return None   # (a linked model: on the cable as it is, never into a library, as before)
        try:
            return self._keep_mine(context, src, which)
        except Exception as e:
            print(F'MeshWorks: {src.name} not saved to {"My Arrays" if which == "A" else "My Caps"}: {e}')
            return None

    def _keep_mine(self, context, model, which):
        '''Q > Cable with a model of yours selected with the cable (the cable active): the model kept in My Caps at
           once and the cable put on that cap, as Save does without its name box (Ryuu, 2026-11-23: "shift click with
           this cup selected on a cable, Alt C, and that's gonna add that cup to the cup collection and to the cable,
           and then you can delete this from Blender ... not from the cable because it's a cup already", "the space
           bullshit is not needed"): the model as it is (its modifiers and scale on), at the size it went on with (Cap
           Base / Part Base: a radius-1 cap, as every cap in My Caps), so the cable looks the same; the cap it was kept
           as before brought up to date, every cable here on it with it (_kept_entry), else a new one under its name
           ("_1" on when that's taken). My Caps keeps it however the run ends (a right-click puts the cable back as it
           was; the tile's x deletes the cap). Nothing while My Caps is open in Blender (said: the cable stays on the
           model). which: 'C' its caps, 'A' an array's part (Alt + click; the array up, self._ai): into My Arrays the
           same way, that array on My Arrays' part (2026-12-01: never into My Caps). Its name, or None.'''
        if not _alive(model) or model.library is not None or self._ob is None:
            return None
        kind = 'arrays' if which == 'A' else 'caps'
        title = _KINDS[kind].title
        k = (self._part_k if which == 'A' else self._scene_k).get(model) or 1.0 / max(self._r, 1e-9)
        if lib_held(kind=kind):
            self._say({'WARNING'}, F'{model.name} not saved to {title}: {_held_msg(kind)}')
            self._note = (F'{model.name} not saved: {_held_msg(kind)}', time.monotonic() + 6.0)
            return None
        name = _kept_entry(model, kind) or self._save_default(model, model, kind)
        # (the array it went on: the second when the cable had one already — the Alt + click of 2026-12-01)
        got = _lib_save(context, name, model, k, model, done=('SAVED', which, self._ai if which == 'A' else 0),
                        kind=kind)
        if not got:
            self._say({'WARNING'}, F'{model.name} not saved to {title}: the console says why')
            return None
        # the cable on My Caps' cap (Save's 'SAVED'), the model's tile out of the strip: My Caps' is the one now
        w = getattr(self, '_was', None)
        if w and isinstance(w.get('part'), tuple) and w['part'][0] == model:
            w['part'] = (got,) + tuple(w['part'][1:])   # (A's right-click: back to no array, on My Arrays' part)
        if w and w.get('cap') is model:
            w['cap'] = got   # (C's right-click, its strip up from a Ctrl + click: back on My Caps' cap)
        if kind == 'caps':
            self._caps = [c for c in self._caps if c != model]
        else:
            self._arrs = [c for c in self._arr_list() if c != model]
        self._strip_done(context)
        self._say({'INFO'}, F'Saved to {title}: {got}')
        self._note = (F'Saved to {title}: {got}', time.monotonic() + 5.0)
        return got

    def _say(self, kind, msg):
        '''A line in Blender's status bar (the tool's HUD goes as it ends).'''
        try:
            self.report(kind, msg)
        except Exception:
            print(F'MeshWorks: {msg}')

    def _ask_delete(self, context, name):
        kind = self._strip_kind()
        if lib_held(kind=kind):
            self._note = (_held_msg(kind), time.monotonic() + 4.0)
            return
        _ask('DELETE', name=name, **_lib_kw(kind))
        if _STRIP_DONE:
            self._strip_done(context)

    def _dbl_rename(self, context, event):
        '''A double-click on a cap of My Caps (in A: a part of My Arrays): its name asked. The first click put it on and
           closed C's strip: up again for it.'''
        reopened = False
        if self._edit in ('C', 'A'):
            key = self._strip_pick(context, event)
        else:
            last = getattr(self, '_strip_last', None)
            if self._edit is not None or last is None or time.monotonic() - last[1] > 1.0:
                return False
            self._edit, reopened = last[2], True
            key = self._strip_pick(context, event)
            self._cap_drag = False
            self._strip_hover = key
        kind = self._strip_kind()
        if (key != (self._strip_last or (None,))[0] and reopened) or not isinstance(key, str) or not key \
                or key not in lib_names(kind) or self._strip_del_at(context, event):
            if reopened:
                self._edit = None
            return False
        if lib_held(kind=kind):
            self._note = (_held_msg(kind), time.monotonic() + 4.0)
            _tag(context)
            return True
        _ask('RENAME', name=key, old=key, **_lib_kw(kind))
        if _STRIP_DONE:
            self._strip_done(context)
        _tag(context)
        return True

    def _save_ok(self):
        if self._ob is None:
            return False
        try:
            ps = {r: p for r, p in parts(self._ob).items() if p.users_collection}
        except ReferenceError:
            return False
        if self._edit == 'A':
            return ('arr_2' if self._ai else 'arr_1') in ps
        return 'cap_a' in ps or 'cap_b' in ps

    def _lib_button(self, context):
        '''The My Caps box: My Caps open in a second Blender, to edit them; saved there, the strip has the changes. In
           A: the My Arrays box, My Arrays the same way.'''
        kind = self._strip_kind()
        t = _KINDS[kind].title
        how = lib_open(*_k(kind))
        self._note = ({'open': F'{t} opens in a second Blender', 'later': F'{t} opens once it is made',
                       'opening': F'{t} is opening',
                       'held': F'{t} is open already'}.get(how, F'{t} not opened'), time.monotonic() + 4.0)

    def _part_spread_start(self, context, event):
        '''E with the array up: the mouse spreads its copies from here. A row not spread yet starts spread just as it
           stands (its gap as a share between end to end and the whole cable), so nothing jumps.'''
        self._spread_was = (self._part_spread, self._part_span)
        if not self._part_spread:
            self._part_span = self._span_for_gap()
            self._part_spread = True
        self._part_spreading = True
        self._spread_base = self._part_span
        self._acc = 0.0
        self._last_x, self._last_y = event.mouse_x, event.mouse_y
        self._apply_parts(context)

    def _part_spread_end(self, context, event, back=False):
        '''The spread set (back: as it was before E), the mouse sliding the copies again.'''
        if back:
            self._part_spread, self._part_span = self._spread_was
            self._apply_parts(context)
        self._part_spreading = False
        self._slide_base = self._part_slide
        self._acc = 0.0
        self._last_x, self._last_y = event.mouse_x, event.mouse_y

    def _span_for_gap(self):
        '''The Span a row with this gap spreads at: its copies' share between their own length (0) and an even
           share of the cable between the caps (1).'''
        got = self._part_len_full()
        if got is None:
            return 0.0
        plen, full = got
        if full - plen <= 1e-9:
            return 0.0
        return max(0.0, min(1.0, (plen * self._part_gap - plen) / (full - plen)))

    def _part_src(self):
        '''The array up's part as MW Cable reads it: this file's copy of My Arrays' part (by its name), or the object
           itself (a model of yours, an old scene's cap); None when there's none.'''
        part = self._part
        if isinstance(part, str):
            return next((o for o in bpy.data.objects if o.get('mw_cable_part') == 'arr:' + part
                         and o.library is None), None) if part else None
        return part if _alive(part) else None

    def _part_len_full(self):
        '''(a copy's length along the cable, an even share of the cable between the caps) for the array up at its
           size and count now, as MW Cable works them out; None when its part can't be read.'''
        part, ob = self._part, self._part_src()
        try:
            sc = ob.matrix_world.to_scale()
            m3 = _turn_m3(getattr(self, '_part_turn', _NO_TURN))   # (turned: Y)
            zs = [(m3 @ Vector((c[0] * sc.x, c[1] * sc.y, c[2] * sc.z))).z for c in ob.bound_box]
            k = 1.0 if isinstance(part, str) else self._part_k.get(part, self._part_k0(part))
            plen = (max(zs) - min(zs)) * self._r * self._part_s * k
            L = _cable_len(self._ob)
        except (AttributeError, ReferenceError, ValueError, TypeError):
            return None
        return plen, (L - 2.0 * self._cap_h()) / max(1, self._part_n)

    def _turn_key(self, event):
        '''A key that turns the array's part (_TURN_KEYS), pressed while A's strip is up.'''
        return (event.type in _TURN_KEYS and getattr(self, '_edit', None) == 'A'
                and not (event.ctrl or event.alt or event.oskey))

    def _part_turn_by(self, context, event, axis):
        '''Y with A's strip up: the array's part a quarter turn round its own Y, in its mesh as Edit Mode would turn
           it, each press another (Ryuu, 2026-12-03: "X / Y / Z turns the element 90 degrees about that axis, in its
           mesh (as Edit Mode would), each press another 90"). Each copy stays on its spot, the row spaced by the
           turned length; S or E set first, as they set each other.'''
        if not self._part or self._part_n <= 0:
            self._note = ('No array on this cable yet', time.monotonic() + 3.0)
            return
        if getattr(self, '_part_sizing', False):
            self._part_size_end(context, event)
        if getattr(self, '_part_spreading', False):
            self._part_spread_end(context, event)
        m3 = Matrix.Rotation(math.pi * 0.5, 3, axis) @ _turn_m3(getattr(self, '_part_turn', _NO_TURN))
        self._part_turn = _turn_e(m3)
        self._apply_parts(context)
        self._note = (F'Part turned 90° on {axis}', time.monotonic() + 3.0)

    def _part_size_start(self, event):
        '''S with the array up: the mouse sizes its parts from here, each round its own middle where it sits on the
           cable (Ryuu, 2026-12-03: "they should be scaling off of their origins ... scale them on their individual
           origins"; the gap is in their own lengths, so the row grew and shrank round its middle, or round its first
           copy when held at a cap): _size_keep holds the gap as long as it is.'''
        self._part_sizing = True
        self._size_base = self._part_s
        self._size_was = (self._part_gap, self._part_span)   # (a right-click: back to these too)
        self._size_ref = self._size_hold()
        self._acc = 0.0
        self._last_x, self._last_y = event.mouse_x, event.mouse_y

    def _size_hold(self):
        '''What S holds while it sizes the parts (_size_keep), taken as they are now: their size and gap, and, spread,
           each copy's share of the cable.'''
        ref = {'s': self._part_s, 'gap': self._part_gap, 'share': None}
        got = self._part_len_full() if self._part_spread else None
        if got is not None:
            plen, full = got
            ref.update(plen=plen, full=full, share=plen + self._part_span * (full - plen))
        return ref

    def _size_keep(self):
        '''The parts sized (S): every copy where it was, on its own middle. A row's gap (in their own lengths) the
           other way, so it stays as long; a spread's Span set so each copy's share stays as long (end to end at the
           least: a spread never overlaps). Where a row would run into a cap it stays held between them (MW Cable).'''
        ref = getattr(self, '_size_ref', None)
        if not ref or ref['s'] <= 0.0:
            return
        f = self._part_s / ref['s']
        if not self._part_spread:
            self._part_gap = max(0.05, min(100.0, ref['gap'] / f))
        elif ref['share'] is not None:
            plen = ref['plen'] * f
            room = ref['full'] - plen
            if abs(room) > 1e-12:
                self._part_span = max(0.0, min(1.0, (ref['share'] - plen) / room))

    def _part_size_end(self, context, event, back=False):
        '''The parts' size set (back: as it was before S, the gap and spread with it), the mouse sliding them again
           from where they are.'''
        if back:
            self._part_s = self._size_base
            self._part_gap, self._part_span = getattr(self, '_size_was', (self._part_gap, self._part_span))
            self._apply_parts(context)
        self._part_sizing = False
        self._slide_base = self._part_slide
        self._acc = 0.0
        self._last_x, self._last_y = event.mouse_x, event.mouse_y

    def _draw_strip(self, context, lit_col):
        import blf
        import gpu
        from gpu_extras.batch import batch_for_shader
        from .ot import _draw_wide
        k = context.preferences.system.ui_scale
        quad = ((0, 1, 2), (0, 2, 3))
        blf.size(0, 11 * k)
        th = blf.dimensions(0, 'Ag')[1]   # one baseline for every label (a "g" dropped Plug's)
        hover = getattr(self, '_strip_hover', None)
        if self._tex_gen != _thumb_gen[0]:
            self._tex, self._tex_gen = {}, _thumb_gen[0]   # new pictures landed: all read again
        cur = self._part if self._edit == 'A' else self._cap   # (the array's part, or the caps)
        kind = self._strip_kind()   # (A: My Arrays' parts — a cap "Hex" and an array part "Hex" never one picture)
        save_ok = self._save_ok()
        mine = lib_names(kind)
        del_hover = getattr(self, '_strip_del_hover', None)
        grey = (0.65, 0.65, 0.65, 0.9)
        for key, x0, y0, x1, y1 in self._strip(context):
            tool = key is _SAVE or key is _FOLDER
            on = not tool and key == cur
            live = key is not _SAVE or save_ok   # (Save: with a cap on the cable, or the array's part)
            over = key == hover and live and key != del_hover
            gpu.state.blend_set('ALPHA')
            sh = gpu.shader.from_builtin('UNIFORM_COLOR')
            sh.bind()
            sh.uniform_float('color', (0.30, 0.30, 0.32, 0.92) if over else (0.17, 0.17, 0.18, 0.9))
            batch_for_shader(sh, 'TRIS', {'pos': ((x0, y0), (x1, y0), (x1, y1), (x0, y1))}, indices=quad).draw(sh)
            u = lambda a, b: (x0 + (x1 - x0) * a, y0 + (y1 - y0) * b, 0.0)
            ink = (0.92, 0.92, 0.92, 0.95) if live else (0.38, 0.38, 0.38, 0.9)
            if key is _SAVE:
                _draw_wide('LINES', [u(0.5, 0.28), u(0.5, 0.72), u(0.28, 0.5), u(0.72, 0.5)], 3.0, ink)
                label = 'Save'
            elif key is _FOLDER:
                # My Caps (was the folder): a window with an arrow out of it, a second Blender to edit them in
                _draw_wide('LINE_STRIP', [u(0.56, 0.72), u(0.22, 0.72), u(0.22, 0.28), u(0.66, 0.28), u(0.66, 0.5)],
                           2.0, ink)
                _draw_wide('LINES', [u(0.44, 0.5), u(0.8, 0.86), u(0.62, 0.86), u(0.8, 0.86), u(0.8, 0.86),
                                     u(0.8, 0.68)], 2.0, ink)
                label = _KINDS[kind].title   # (My Caps; in A My Arrays)
            elif key:
                tk = (kind, key) if isinstance(key, str) else key
                tex = self._tex.get(tk)
                if tex is None:
                    img = _thumb(key, kind)
                    try:
                        tex = gpu.texture.from_image(img) if img is not None else False
                    except Exception:
                        tex = False
                    self._tex[tk] = tex
                if tex:
                    m = 3.0 * k
                    ish = gpu.shader.from_builtin('IMAGE')
                    ish.bind()
                    ish.uniform_sampler('image', tex)
                    batch_for_shader(ish, 'TRIS', {'pos': ((x0 + m, y0 + m), (x1 - m, y0 + m), (x1 - m, y1 - m),
                                                           (x0 + m, y1 - m)),
                                                   'texCoord': ((0, 0), (1, 0), (1, 1), (0, 1))}, indices=quad).draw(ish)
                label = cap_label(key)
            else:
                _draw_wide('LINES', [(x0 + 16 * k, y0 + 16 * k, 0.0), (x1 - 16 * k, y1 - 16 * k, 0.0)], 2.0, grey)
                label = 'None'
            _draw_wide('LINE_STRIP', [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0), (x0, y0, 0.0)],
                       2.5 if on else (1.5 if over else 1.0),
                       lit_col if on else ((0.95, 0.95, 0.95, 0.95) if over else (0.45, 0.45, 0.45, 0.9)))
            if isinstance(key, str) and key and key in mine:
                # the delete icon (Ryuu, 2026-11-21: "a tiny delete icon in a corner"): an x in the top right
                a, b, c, d = self._strip_del_rect(context, x0, y0, x1, y1)
                hot = key == del_hover
                sh.bind()
                sh.uniform_float('color', (0.75, 0.2, 0.2, 0.95) if hot else (0.1, 0.1, 0.1, 0.8))
                batch_for_shader(sh, 'TRIS', {'pos': ((a, b), (c, b), (c, d), (a, d))}, indices=quad).draw(sh)
                g_ = 4.0 * k
                _draw_wide('LINES', [(a + g_, b + g_, 0.0), (c - g_, d - g_, 0.0), (a + g_, d - g_, 0.0),
                                     (c - g_, b + g_, 0.0)], 1.5, (1.0, 1.0, 1.0, 0.95) if hot else (0.8, 0.8, 0.8, 0.9))
            blf.size(0, 11 * k)
            room = (x1 - x0) + 8.0 * k
            if blf.dimensions(0, label)[0] > room:   # a long name: shortened to its box
                while len(label) > 1 and blf.dimensions(0, label + '…')[0] > room:
                    label = label[:-1]
                label += '…'
            tw = blf.dimensions(0, label)[0]
            blf.color(0, *((1.0, 1.0, 1.0, 1.0) if on or over else ((0.8, 0.8, 0.8, 1.0) if live
                                                                    else (0.5, 0.5, 0.5, 1.0))))
            blf.position(0, (x0 + x1) * 0.5 - tw * 0.5, y0 - th - 5 * k, 0)
            blf.draw(0, label)
        gpu.state.blend_set('NONE')

    # ── the ends (anchors) ──
    def _end_at(self, context, event):
        '''The cable's end a press here would grab: 'A', 'B' (the nearer, within _ANCHOR_PX) or None.'''
        if self._ob is None or self._A is None or self._B is None:
            return None
        region, rv3d = self._region, self._rv3d
        mx, my = event.mouse_x - region.x, event.mouse_y - region.y
        lim = _ANCHOR_PX * context.preferences.system.ui_scale
        if self._edit == 'C':
            lim *= 3.0   # (C: a press anywhere on a cap, not just at its anchor)
        best, best_d2 = None, lim * lim
        for name, p in (('A', self._A), ('B', self._B)):
            s = view3d_utils.location_3d_to_region_2d(region, rv3d, p)
            if s is None:
                continue
            d2 = (s.x - mx) ** 2 + (s.y - my) ** 2
            if d2 <= best_d2:
                best, best_d2 = name, d2
        return best

    def _grab_start(self, context, end):
        self._edit, self._grab = 'G', end
        self._grab_was = (self._A.copy(), self._nA.copy(), self._B.copy(), self._nB.copy(), self._A_on, self._B_on)

    def _grab_move(self, context, event):
        '''The grabbed end onto the face under the mouse (a dot when near one), the cable after it.'''
        h = self._hover_at(context, event)
        if h is None:
            return
        other = self._B if self._grab == 'A' else self._A
        if (h['p'] - other).length <= 1e-6 * max(1.0, other.length):
            return
        if self._grab == 'A':
            self._A, self._nA = h['p'].copy(), h['n'].copy()
            self._A_on = h.get('obj')
        else:
            self._B, self._nB = h['p'].copy(), h['n'].copy()
            self._B_on = h.get('obj')
        self._ends_moved(context)

    def _grab_back(self, context):
        self._A, self._nA, self._B, self._nB = (v.copy() for v in self._grab_was[:4])
        self._A_on, self._B_on = self._grab_was[4:]
        self._edit = self._grab = None
        self._ends_moved(context)

    def _end_on(self, context, ob, end, P):
        '''The object end 'a' / 'b' of cable ob is on: the one it's kept on while it's there, else the mesh under it now
           (a cable from before parenting, or one moved off its object while unparented), or None.'''
        e = _anchor_world(ob, end)
        if e is not None and (e[1] - P).length <= 1e-4 * max(1.0, P.length):
            return e[0]
        sp = _spec(ob)
        try:
            return _find_on(context.view_layer, context.evaluated_depsgraph_get(), P,
                            sp['r'] if sp is not None else float(ob.get('mw_cable_r', 0.01)))
        except Exception as e_:
            print(F'MeshWorks: {ob.name} end {end.upper()} not found on anything: {e_}')
            return None

    def _keep_ends(self, ob):
        '''Each end kept on the object it's on (parented: it follows that object from here) and W's choice, on the
           cable as it's done.'''
        def alive(o):
            try:
                return o is not None and o.name in bpy.data.objects
            except ReferenceError:
                return False
        try:
            anchor_set(ob, 'a', self._A_on if alive(self._A_on) else None, self._A, self._nA)
            anchor_set(ob, 'b', self._B_on if alive(self._B_on) else None, self._B, self._nB)
            ob['mw_cable_follow'] = int(bool(self._follow))
            _stamp(ob)
        except Exception as e:
            print(F'MeshWorks: {ob.name} not parented: {e}')

    def _ends_moved(self, context):
        if self._rope is not None:
            self._rope.A, self._rope.nA = self._A.copy(), self._nA.copy()
            self._rope.B, self._rope.nB = self._B.copy(), self._nB.copy()
            # the meshes round where it hangs now gathered again, as a followed cable's are (_follow_shape) —
            # 2026-11-19: it kept the ones round its first drop, so it hung through a crate by an end dragged away
            self._bvh = self._rope.bvh = _colliders_near(
                context.view_layer, context.evaluated_depsgraph_get(),
                [Vector(p) for p in self._rope.P[::4]] + [self._A, self._B], self._rope_len()[1])
        elif self._gravity and self._ob is not None:
            self._rope = None   # a cable dropped before this run: dropped again from where it is
        self._shape(context)

    # ── hover / dots ──
    def _hover_at(self, context, event):
        '''Where a click lands: {'p', 'n', 'dots', 'snapped'} on the face under the mouse (None off every face).'''
        region, rv3d = self._region, self._rv3d
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        self._hover = None
        if not (0 <= coord[0] < region.width and 0 <= coord[1] < region.height):
            return None
        h = _hit(context, region, rv3d, coord, {c for c in (*self._caps, *self._arr_list())
                                                if c and not isinstance(c, str)})
        if h is None:
            return None
        p, n, dots, snapped = h['loc'], h['nor'], [], False
        got = self._face_dots(context, h)
        if got is not None:
            dots, fn = got
            best, best_d2 = None, None
            for d, _main in dots:
                s = view3d_utils.location_3d_to_region_2d(region, rv3d, d)
                if s is None:
                    continue
                d2 = (s.x - coord[0]) ** 2 + (s.y - coord[1]) ** 2
                if best_d2 is None or d2 < best_d2:
                    best, best_d2 = d, d2
            lim = _SNAP_PX * context.preferences.system.ui_scale
            if best is not None and best_d2 <= lim * lim:
                p, snapped = best.copy(), True
                n = fn
        if self._r <= 0.0:
            self._r = _auto_radius(h['obj'])
        self._hover = {'p': p, 'n': n, 'dots': dots, 'snapped': snapped, 'obj': h['obj']}
        return self._hover

    def _face_dots(self, context, h):
        '''The hit face's Bool Snap dots ([(world point, main)], world normal facing the view), or None.'''
        ob = h['obj']
        if ob.type != 'MESH':
            return None
        from . import _boolsnap_bmesh, _boolsnap_region_dots, _BOOLSNAP_OVERLAY
        c = self._bm.get(ob.session_uid)
        if c is None:
            try:
                bm0, _bvh0, tol = _boolsnap_bmesh(context, ob)
            except Exception as e:
                print(F'MeshWorks: cable dots skipped on {ob.name}: {e}')
                return None
            bm = bm0.copy()   # ours for the run: Bool Snap's own is dropped on every change (this cable's too)
            for seq in (bm.verts, bm.edges, bm.faces):
                seq.index_update()
                seq.ensure_lookup_table()
            bm.normal_update()
            c = self._bm[ob.session_uid] = (bm, BVHTree.FromBMesh(bm), tol)
        bm, bvh, tol = c
        mw = ob.matrix_world
        inv = mw.inverted_safe()
        lo = inv @ h['ro']
        ld = (inv.to_3x3() @ h['rd']).normalized()
        _loc, _nor, fi, _d = bvh.ray_cast(lo, ld)
        if fi is None:
            return None
        dens = _BOOLSNAP_OVERLAY['density']
        key = (ob.session_uid, fi, dens)
        got = self._dotc.get(key)
        if got is None:
            dots = [(d[0], d[1]) for d in _boolsnap_region_dots(bm, fi, mw, dens, tol)]
            fn = (inv.transposed().to_3x3() @ bm.faces[fi].normal).normalized()
            got = self._dotc[key] = (dots, fn)
        dots, fn = got
        if fn.dot(h['rd']) > 0.0:
            fn = -fn
        return dots, fn

    # ── the cable ──
    def _make(self, context, h):
        A, B = self._A, self._B
        chord = (B - A).length
        self._L = self._dk * chord
        self._lead = self._lk * chord
        cu = bpy.data.curves.new('MW Cable', 'CURVE')
        cu.dimensions = '3D'
        cu.twist_mode = 'MINIMUM'
        ob = bpy.data.objects.new('MW Cable', cu)
        coll = context.collection if context.collection is not None else context.scene.collection
        coll.objects.link(ob)
        ob.matrix_world = Matrix.Translation((A + B) * 0.5)
        ob['mw_cable'] = 1
        _FOLLOW['tool'].add(ob.session_uid)   # (in hand: never shaped from outside the tool till it's done)
        mod = ob.modifiers.new(MOD, 'NODES')
        mod.node_group = ensure()
        self._ob = ob
        self._made = True
        self._state = 'ADJ'
        self._edit = None
        self._apply_r()
        self._apply_prof()
        self._apply_ends(context)
        self._apply_parts(context)
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        self._shape(context)

    def _shape(self, context):
        '''The cable as the values have it: the plain arc, or dropping (gravity on).'''
        ob = self._ob
        ob['mw_cable_d'] = self._L
        ob['mw_cable_lead'] = self._lead
        ob['mw_cable_g'] = int(self._gravity)
        ob['mw_cable_slack'] = self._slack
        self._apply_roll(context)
        self._cap_h_was = self._cap_h()
        if not self._gravity:
            self._rope = None
            self._bvh = None   # (gathered again on the next drop — 2026-11-19: X off and on kept the first drop's)
            self._timer_stop(context)
            # straight out of each face through its cap first; then no tighter than the cable can bend: D's length,
            # or longer where that would kink it
            h = self._cap_h_was
            self._L_eff = _arc_L_for(self._A + self._nA * h, self._nA, self._B + self._nB * h, self._nB, self._L,
                                     self._rmin())
            _write_arc(ob, self._A, self._nA, self._B, self._nB, self._L_eff, h)
            _parts_place(ob)
            self._bundle_shape(context)   # (M's copies the same way, each from its own spots)
            return
        lead, length = self._rope_len()
        if self._rope is None:
            if self._bvh is None:
                self._bvh = self._bvh_for(context, length)
            start = self._current_pts()
            self._rope = _Rope(self._A, self._nA, self._B, self._nB, start, length, lead, self._r,
                               _down(context), self._bvh, rcol=self._col_r(), rmin=self._rmin())
        else:
            self._rope.r = max(1e-6, self._r)
            self._rope.rc = max(1e-6, self._col_r())
            self._rope.rmin = self._rmin()
            self._rope.set(length, lead)
        _write_rope(ob, self._rope.P, self._nA, self._nB)
        _parts_place(ob)
        self._bundle_shape(context)
        self._timer_start(context)

    def _apply_roll(self, context):
        '''Each end square to its face (Roll A / B): _end_roll's way, in the cable's space.'''
        ob = self._ob
        mod = _cable_mod(ob) if ob is not None else None
        ins = _inputs(mod) if mod is not None else {}
        if 'Roll A' not in ins or self._A is None or self._B is None:
            return
        skip = {o for o in (ins['Cap'].value if 'Cap' in ins else None,
                            None if isinstance(self._cap, str) else self._cap,
                            ins['Part'].value if 'Part' in ins else None,
                            ins['Part 2'].value if 'Part 2' in ins else None,
                            None if isinstance(self._part, str) else self._part) if o is not None}
        to_ob = ob.matrix_world.inverted().to_3x3()
        for name, P, n, Q in (('Roll A', self._A, self._nA, self._B), ('Roll B', self._B, self._nB, self._A)):
            try:
                w = _end_roll(context, P, n, Q, self._r, skip)
            except Exception as e:
                print(F'MeshWorks: {name} not found: {e}')
                continue
            off = self._roll_off(name[-1])
            if off and w.length > 0.0:
                w = w * math.cos(off) + n.cross(w) * math.sin(off)   # R: turned from there, round the normal
            ins[name].value = to_ob @ w if w.length > 0.0 else w

    def _cap_min_scale(self):
        '''The smallest Cap Scale whose hole still holds the cable, 1.05 of its radius (Ryuu, 2026-11-04: "make sure
           ... the cable actually fits the inner diameter"): the hole read off the cap at the end the cable leaves by
           (its top; flipped, its bottom); 0.05 for a cap without one.'''
        cap = self._cap
        if not cap:
            return 0.05
        if isinstance(cap, str):
            ob = next((o for o in bpy.data.objects if o.get('mw_cable_part') == 'cap:' + cap and o.library is None),
                      None)
            k = 1.0
        else:
            ob = cap
            k = self._scene_k.get(cap, 1.0 / max(self._r, 1e-9))
        if ob is None or ob.type != 'MESH':
            return 0.05
        key = (ob.name, ob.data.name, len(ob.data.vertices), bool(self._flip))
        cache = self.__dict__.setdefault('_hole_cache', {})
        if key not in cache:
            vs = ob.data.vertices
            zs = [v.co.z for v in vs]
            lo, hi = (min(zs), max(zs)) if zs else (0.0, 0.0)
            band = 0.1 * (hi - lo)
            at = [v for v in vs if (v.co.z <= lo + band if self._flip else v.co.z >= hi - band)]
            rs = [math.hypot(v.co.x, v.co.y) for v in at]
            s_ = ob.matrix_world.to_scale().x if ob in getattr(self, '_caps', []) else 1.0
            hole = min(rs) * s_ if rs and max(rs) > 1e-9 and min(rs) > 0.05 * max(rs) else None
            cache[key] = hole
        hole = cache[key]
        if not hole:
            return 0.05
        return max(0.05, 1.05 / (hole * k))

    def _cap_h(self):
        '''How tall the cable's cap stands off its face (world), so the cable runs straight that far before it bends;
           0 without one. Its bounds as the cable has them: the library's in cable radii, a model of yours its own
           size (Cap Base); times the cable's radius and Cap Scale.'''
        cap = self._cap
        if not cap:
            return 0.0
        if isinstance(cap, str):
            ob = next((o for o in bpy.data.objects if o.get('mw_cable_part') == 'cap:' + cap and o.library is None), None)
            k = 1.0
        else:
            ob = cap
            k = self._scene_k.get(cap, 1.0 / max(self._r, 1e-9))
        try:
            zs = [c[2] for c in ob.bound_box]
            s = ob.matrix_world.to_scale().z
        except (AttributeError, ReferenceError):
            return 0.0
        return max(0.0, (max(zs) - min(zs)) * s * k * self._r * self._cap_s)

    def _cap_w(self):
        '''How wide the cable's cap is across (world), 0 without one: as _cap_h, across instead of up.'''
        cap = self._cap
        if not cap:
            return 0.0
        if isinstance(cap, str):
            ob = next((o for o in bpy.data.objects if o.get('mw_cable_part') == 'cap:' + cap and o.library is None), None)
            k = 1.0
        else:
            ob = cap
            k = self._scene_k.get(cap, 1.0 / max(self._r, 1e-9))
        try:
            bb = ob.bound_box
            s = ob.matrix_world.to_scale()
        except (AttributeError, ReferenceError):
            return 0.0
        w = max((max(c[0] for c in bb) - min(c[0] for c in bb)) * abs(s.x),
                (max(c[1] for c in bb) - min(c[1] for c in bb)) * abs(s.y))
        return max(0.0, w * k * self._r * self._cap_s)

    # ── M: a bundle of cables ──
    def _multi_space(self):
        '''Centre to centre between a bundle's cables (M): a little over the wider of the cable and its caps (they never
           touch as S or the caps grow), times Shift + Scroll's spacing.'''
        return _MULTI_GAP * max(2.0 * self._r, self._cap_w()) * self._multi_gap

    def _bundle_ext(self):
        '''How far the bundle's farthest copy sits from this cable (0: a single cable): the bundle bends and keeps off
           the meshes as a whole.'''
        return _bundle_reach(self._multi_n, self._multi_space()) if self._multi_n > 1 else 0.0

    def _bundle_apply(self, context, reshape=True):
        '''As many cables as M has: copies made or taken off (the outermost first), given this one's values and laid
           round it. reshape: this one shaped again first (its bend and its drop allow for the bundle as it is now).'''
        if self._ob is None:
            return
        want = max(0, self._multi_n - 1)
        while len(self._sibs) > want:
            self._sib_drop(self._sibs.pop())
        while len(self._sibs) < want:
            self._sibs.append(self._sib_new(context))
        self._bundle_values(context, force=True)
        if reshape and self._A is not None and self._B is not None and self._L is not None:
            self._shape(context)   # (the copies laid round it after it)
        else:
            self._bundle_shape(context)

    def _sib_new(self, context):
        '''One of the bundle's copies: one M took out this run back first, the very same one with its own caps and
           arrays; else a cable of its own, in this one's collections, on the same MW Cable group (its values and its
           path come after).'''
        kept = getattr(self, '_sib_kept', None)
        while kept:
            got = self._kept_link(context, *kept.pop())
            if got is not None:
                return got
        main = self._ob
        cu = bpy.data.curves.new('MW Cable', 'CURVE')
        cu.dimensions = '3D'
        cu.twist_mode = main.data.twist_mode
        ob = bpy.data.objects.new('MW Cable', cu)
        for coll in main.users_collection:
            coll.objects.link(ob)
        if not ob.users_collection:
            context.scene.collection.objects.link(ob)
        ob.matrix_world = main.matrix_world.copy()
        ob['mw_cable'] = 1
        _FOLLOW['tool'].add(ob.session_uid)   # (in hand like this one: never shaped from outside the tool)
        mod = ob.modifiers.new(MOD, 'NODES')
        main_mod = _cable_mod(main)
        mod.node_group = main_mod.node_group if main_mod is not None else ensure()
        return ob

    def _sib_drop(self, ob):
        '''One of the bundle's copies gone, its caps and arrays with it. One the run started with only leaves the
           scene with them, kept as it is (M up or a right-click links the very same one back; Space removes it then:
           _cleanup).'''
        # (2026-11-22: removed here and made again by M up / a right-click, the old cable and its collection pointed at
        # copies in no undo step, and the next Ctrl+Z crashed Blender)
        try:
            if any(s_ == ob for s_, _w in getattr(self, '_sib_was', ())):
                ps = [(p, list(p.users_collection)) for p in parts(ob).values()]
                colls = list(ob.users_collection)
                for p, pc in ps:
                    for coll in pc:
                        coll.objects.unlink(p)
                for coll in colls:
                    coll.objects.unlink(ob)
                self.__dict__.setdefault('_sib_kept', []).append((ob, colls, ps))
                return
            for role, p in parts(ob).items():
                _part_remove(ob, role, p)
            _FOLLOW['tool'].discard(ob.session_uid)
            cu = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if cu is not None and cu.users == 0:
                bpy.data.curves.remove(cu)
        except ReferenceError:
            pass

    def _kept_link(self, context, ob, colls, ps):
        '''A copy M took out (_sib_drop) back in its own collections, its caps and arrays in theirs: the copy, or None
           when it's gone.'''
        try:
            for coll in colls:
                try:
                    if coll not in ob.users_collection:
                        coll.objects.link(ob)
                except (ReferenceError, RuntimeError):
                    pass
            if not ob.users_collection:
                for coll in (self._ob.users_collection if _alive(self._ob) else ()):
                    coll.objects.link(ob)
            if not ob.users_collection:
                context.scene.collection.objects.link(ob)
            for p, pc in ps:
                for coll in pc:
                    try:
                        if coll not in p.users_collection:
                            coll.objects.link(p)
                    except (ReferenceError, RuntimeError):
                        pass
            _FOLLOW['tool'].add(ob.session_uid)
            return ob
        except ReferenceError:
            return None

    def _kept_back(self, context):
        '''Any end but Space or a click: the copies M took out and never put back linked again.'''
        kept = getattr(self, '_sib_kept', None) or []
        while kept:
            self._kept_link(context, *kept.pop())

    def _kept_go(self):
        '''Space or a click with fewer copies: the ones M took out go, their caps and arrays with them (inside the
           tool, so its own undo step has it).'''
        kept = getattr(self, '_sib_kept', None) or []
        while kept:
            ob, _colls, ps = kept.pop()
            try:
                if ob.users_collection:
                    continue
                for p, _pc in ps:
                    try:
                        if not p.users_collection:
                            me = p.data
                            bpy.data.objects.remove(p, do_unlink=True)
                            _mesh_gone(me, False)
                    except ReferenceError:
                        pass
                _FOLLOW['tool'].discard(ob.session_uid)
                cu = ob.data
                bpy.data.objects.remove(ob, do_unlink=True)
                if cu is not None and cu.users == 0:
                    bpy.data.curves.remove(cu)
            except ReferenceError:
                pass

    def _put_back(self, context):
        '''Any end but Space or a click (a right-click or Esc out, a click off every face, Blender cancelling it, an
           error, the cable undone under it): every block as the last undo step has it, nothing made this run kept and
           nothing it started with gone (2026-11-22: copies, parts and cap shapes left behind in no undo step crashed
           the next Ctrl+Z).'''
        self._rebuilt = bool(_RUN.get('rebuilt'))   # (kept: _out)
        try:
            _run_back_meshes()   # (first: the cable is put back on the cap shapes it had)
        except Exception as e:
            print(F'MeshWorks: cap copies not put back: {e}')
        ob = getattr(self, '_ob', None)
        if ob is not None and _alive(ob):
            try:
                if self._made:
                    self._take_back(context)
                elif not getattr(self, '_restored', False):
                    self._restore(context)
            except Exception as e:
                print(F'MeshWorks: cable not put back: {e}')
        try:
            # (again: _restore's cap_object can bring a copy up to a My Caps saved while the run went — 2026-11-22,
            # left on that new mesh, Ctrl+Z crashed Blender)
            _run_back_meshes()
        except Exception as e:
            print(F'MeshWorks: cap copies not put back: {e}')
        self._kept_back(context)
        try:
            _run_back_values()
        except Exception as e:
            print(F'MeshWorks: cap copies not put back: {e}')

    def _out(self):
        '''An end without Space or a click, everything put back: CANCELLED; FINISHED when the run brought a cable group
           from an older MeshWorks up to date (an add-on update with the file open), which alone is kept, in the run's
           own undo step (2026-11-22: CANCELLED, the caps that made were in no undo step and Ctrl+Z crashed Blender).'''
        return {'FINISHED'} if getattr(self, '_rebuilt', False) else {'CANCELLED'}

    def _run_start(self, context):
        '''What a run may change outside the cable in hand, noted as it starts (_RUN).'''
        _run_begin()

    def _bundle_drop(self):
        '''Every copy gone (a right-click on a cable just made).'''
        for sib in self._sibs:
            self._sib_drop(sib)
        self._sibs = []
        self._sib_sig = None
        self._multi_n = 1

    def _bundle_shape(self, context):
        '''The copies along this cable's path as it is now (its rope while it drops), each at its place in the
           bundle.'''
        ob = self._ob
        if not self._sibs or ob is None or not len(ob.data.splines):
            return
        if self._gravity and self._rope is not None:
            pts = [Vector(p) for p in self._rope.P]
        else:
            sp = ob.data.splines[0]
            spans = max(1, len(sp.bezier_points) - 1) if sp.type == 'BEZIER' else 1
            pts = _curve_world(ob, per=max(1, 60 // spans))
            if not pts:
                return
        if self._nA is not None and self._nB is not None:
            nA, nB = self._nA, self._nB
        else:
            _A, nA, _B, nB = _ends(ob)
        _bundle_write(ob, list(enumerate(self._sibs, 1)), self._multi_n, self._multi_space(), pts, nA, nB)

    def _bundle_values(self, context, force=False):
        '''This cable's values onto the bundle's copies (its modifier's inputs, its own properties, its material), their
           caps and arrays made to match, when anything changed since last time.'''
        main = self._ob
        if main is None or not self._sibs:
            return
        mod = _cable_mod(main)
        ins = _inputs(mod) if mod is not None else {}
        vals = {n_: s_.value for n_, s_ in ins.items()}
        props_ = {k_: main[k_] for k_ in _SIB_PROPS if k_ in main}
        mats = tuple(main.data.materials)
        lvl = _subsurf_level(main)   # (1 2 3 0 on the whole bundle: each copy its own MW Subdivision)
        sig = (tuple(sorted((n_, _sig_of(v_)) for n_, v_ in vals.items())),
               tuple(sorted((k_, _sig_of(v_)) for k_, v_ in props_.items())),
               tuple(m_.name if m_ is not None else None for m_ in mats), lvl)
        if not force and sig == self._sib_sig:
            return
        self._sib_sig = sig
        main_parts = parts(main)
        for sib in self._sibs:
            smod = _cable_mod(sib)
            sins = _inputs(smod) if smod is not None else {}
            for n_, v_ in vals.items():
                s_ = sins.get(n_)
                if n_ in ('Roll A', 'Roll B'):
                    v_ = _sib_roll(main, sib, v_)   # (in its own axes: the cable's way in the world)
                if s_ is not None and _sig_of(s_.value) != _sig_of(v_):
                    try:
                        s_.value = v_
                    except (AttributeError, TypeError, ValueError):
                        pass
            for k_ in _SIB_PROPS:
                if k_ in props_:
                    sib[k_] = props_[k_]
                elif k_ in sib:
                    del sib[k_]
            if tuple(sib.data.materials) != mats:
                sib.data.materials.clear()
                for m_ in mats:
                    sib.data.materials.append(m_)
            _subsurf_set(sib, lvl)
            sib.update_tag()
            parts_sync(sib, context, defer=True)
            # (the same materials on its caps and arrays as on this cable's)
            for role, p_ in parts(sib).items():
                q_ = main_parts.get(role)
                if q_ is None or q_.data is None or p_.data is None:
                    continue
                want_m = tuple(q_.data.materials)
                if any(m_ is not None for m_ in want_m) and tuple(p_.data.materials) != want_m:
                    p_.data.materials.clear()
                    for m_ in want_m:
                        p_.data.materials.append(m_)
            _parts_place(sib)

    def _bundle_store(self):
        '''The bundle kept on this cable as it's done or put back (M): how many, the spacing, its copies; each copy
           knows its cable and goes with it (never by its own ends' objects). A single cable keeps none.'''
        ob = self._ob
        if ob is None:
            return
        if self._multi_n <= 1 or not self._sibs:
            if _BUNDLE_KEY in ob:
                del ob[_BUNDLE_KEY]
            return
        ob[_BUNDLE_KEY] = {'n': self._multi_n, 'gap': self._multi_gap, 'd': self._multi_space(),
                           'sibs': {str(k): s for k, s in enumerate(self._sibs, 1)}}
        for k, s in enumerate(self._sibs, 1):
            s['mw_cable_bundle_of'] = ob
            s['mw_cable_bundle_k'] = k
            s['mw_cable_follow'] = int(ob.get('mw_cable_follow', 1))   # (so a load never gives it ends of its own)
            for key in _END_KEYS:
                if key in s:
                    del s[key]

    def _bundle_finish(self, context):
        '''The bundle as the cable is done: the copies given its last values and laid round it as it settled, their
           handles tidied, the bundle kept on it, all selected.'''
        if not self._sibs:
            self._bundle_store()   # (taken down to one this run: none kept)
            return
        self._bundle_values(context, force=True)
        self._bundle_shape(context)
        for sib in self._sibs:
            _tidy_handles(sib, self._gravity)
            _parts_place(sib)
            _queue_base_fix(sib)
            try:
                sib.select_set(True)
            except RuntimeError:
                pass
        self._bundle_store()

    def _rmin(self):
        '''The cable's tightest bend: a little over its radius (its half width, a flat one's), whatever the profile —
           tighter and the inside of the bend folds into itself (Ryuu, 2026-11-04, the ribbon's inner wire kinking:
           "you cannot bend this first cable so rapidly. It's going to break"); a bundle (M): as a whole, so the
           copies on the inside of a bend never fold'''
        return 1.15 * self._r + self._bundle_ext()

    def _col_r(self):
        '''How far it keeps off the meshes as it drops: its radius; a flat one's its thin side's, give or take (its
           roll isn't steered yet, so not the thinnest).'''
        return self._r * (0.35 if self._prof in _FLAT else 1.0) + self._bundle_ext()   # (a bundle: as a whole)

    def _rope_len(self):
        '''(lead, length): how far each end runs straight out of its face (the stiff part, D while dropped), and the
           rope's length: the straight path between those, plus the slack Tension leaves it (X).'''
        return _rope_len_of(self._A, self._nA, self._B, self._nB, self._r, self._cap_h(), self._lead, self._slack)

    def _current_pts(self):
        '''The cable as it is now, as points (world): the arc, or the curve's own points.'''
        ob = self._ob
        sp = ob.data.splines[0] if len(ob.data.splines) else None
        if sp is None or sp.type != 'BEZIER' or len(sp.bezier_points) < 3:
            return _arc(self._A, self._nA, self._B, self._nB, self._L)
        mw = ob.matrix_world
        bps = sp.bezier_points
        out = []
        for i in range(len(bps) - 1):
            a, b = bps[i], bps[i + 1]
            for k in range(8):
                out.append(mw @ _bez(a.co, a.handle_right, b.handle_left, b.co, k / 8.0))
        out.append(mw @ bps[-1].co)
        return out

    def _bvh_for(self, context, length):
        pts = _arc(self._A, self._nA, self._B, self._nB, self._L, 16)
        lo = Vector([min(p[k] for p in pts) for k in range(3)]) - Vector((length, length, length))
        hi = Vector([max(p[k] for p in pts) for k in range(3)]) + Vector((length, length, length))
        return _colliders(context, lo, hi)

    def _apply_r(self):
        mod = _cable_mod(self._ob)
        ins = _inputs(mod) if mod is not None else {}
        if 'Radius' in ins:
            ins['Radius'].value = self._r
        self._ob['mw_cable_r'] = self._r
        self._ob.update_tag()
        _parts_place(self._ob)   # (its caps and arrays grow with it)

    def _apply_ends(self, context, reshape=True):
        '''The cap (C) and its size, the ends filled or not (F), the subdivision (1 / 2 / 3), onto the cable; a cap
           of another height reshapes it (it runs straight out through the cap: reshape False when it's put back)'''
        if self._ob is None:
            return
        mod = _cable_mod(self._ob)
        ins = _inputs(mod) if mod is not None else {}
        if 'Cap' in ins:
            cap, k = self._cap, 1.0
            if isinstance(cap, str):
                ins['Cap'].value = cap_object(context, cap) if cap else None
            else:
                # a model of yours, as it is: as big as you made it when it went on (Cap Base), with the cable after
                ins['Cap'].value = cap
                k = self._scene_k.setdefault(cap, 1.0 / max(self._r, 1e-9))
            if 'Cap Base' in ins:
                ins['Cap Base'].value = k
        if 'Cap Scale' in ins:
            ins['Cap Scale'].value = self._cap_s
        if 'Cap Flip' in ins:
            ins['Cap Flip'].value = self._flip
        if 'Fill Caps' in ins:
            ins['Fill Caps'].value = self._fill
        if 'Subdivisions' in ins and ins['Subdivisions'].value:
            ins['Subdivisions'].value = 0   # (14: the level is MW Subdivision's)
        _subsurf_set(self._ob, self._subd)   # (a new cable's made here: there, off)
        self._ob.update_tag()
        parts_sync(self._ob, context, defer=True)   # (the caps as objects of their own, on the ends)
        if (reshape and self._A is not None and self._B is not None and self._L is not None
                and abs(self._cap_h() - getattr(self, '_cap_h_was', 0.0)) > 1e-9):
            self._shape(context)

    def _apply_parts(self, context):
        '''The array (A) onto the cable: its part (the library's appended once, or a model of yours as it is), how
           many, their gap, where the row sits, their size.'''
        if self._ob is None:
            return
        mod = _cable_mod(self._ob)
        ins = _inputs(mod) if mod is not None else {}
        pn = _PN[getattr(self, '_ai', 0)]
        if pn['obj'] not in ins:
            return
        part, k = self._part, 1.0
        on = bool(part) and self._part_n > 0
        if not on:
            ins[pn['obj']].value = None   # (no array: nothing appended for it, nothing kept)
        elif isinstance(part, str):
            ins[pn['obj']].value = cap_object(context, part, 'arrays')   # (My Arrays' since 2026-12-01)
        else:
            # a model of yours, or an old scene's cap kept as it is
            ins[pn['obj']].value = part
            k = self._part_k.setdefault(part, self._part_k0(part))
        ins[pn['base']].value = k
        ins[pn['n']].value = self._part_n if on else 0
        ins[pn['gap']].value = self._part_gap
        ins[pn['slide']].value = self._part_slide
        ins[pn['s']].value = self._part_s
        if pn['spread'] in ins:
            ins[pn['spread']].value = self._part_spread
        if pn['span'] in ins:
            ins[pn['span']].value = self._part_span
        if pn['turn'] in ins:
            ins[pn['turn']].value = getattr(self, '_part_turn', _NO_TURN)
        self._ob.update_tag()
        parts_sync(self._ob, context, defer=True)   # (each array an object of its own)

    def _arr_state(self):
        return {'part': self._part, 'n': self._part_n, 'gap': self._part_gap, 'slide': self._part_slide,
                's': self._part_s, 'spread': self._part_spread, 'span': self._part_span,
                'turn': getattr(self, '_part_turn', _NO_TURN)}

    def _arr_load(self, st):
        self._part, self._part_n, self._part_gap = st['part'], st['n'], st['gap']
        self._part_slide, self._part_s, self._part_spread = st['slide'], st['s'], st['spread']
        self._part_span = st.get('span', 1.0)
        self._part_turn = tuple(st.get('turn', _NO_TURN))

    def _arr_select(self, context, i):
        '''Array i (0: A, 1: Shift + A) the one up: the other's state kept.'''
        if i == getattr(self, '_ai', 0):
            return
        self._arrays[self._ai] = self._arr_state()
        self._ai = i
        self._arr_load(self._arrays[i])

    def _apply_prof(self):
        if self._ob is None:
            return
        mod = _cable_mod(self._ob)
        ins = _inputs(mod) if mod is not None else {}
        if 'Profile' in ins:
            ins['Profile'].value = self._prof
        self._ob['mw_cable_p'] = self._prof
        self._ob.update_tag()

    def _gravity_off(self, context):
        self._gravity = False
        self._shape(context)

    def _timer_start(self, context):
        if self._timer is None:
            self._timer = context.window_manager.event_timer_add(_TICK, window=context.window)

    def _timer_stop(self, context):
        if getattr(self, '_timer', None) is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None

    # ── values ──
    def _edit_start(self, context, key, event, which=0):
        self._edit = key
        self._cap_drag = False
        self._strip_hover = None
        self._acc = 0.0
        self._last_x, self._last_y = event.mouse_x, event.mouse_y
        self._was = {'r': self._r, 'L': self._L, 'lead': self._lead, 'g': self._gravity, 'slack': self._slack,
                     'cap': self._cap, 'cap_s': self._cap_s}
        if key == 'X' and not self._gravity:
            self._gravity = True   # Tension on a cable that isn't dropped drops it first
            self._shape(context)
        if key in ('C', 'A'):
            # (My Caps made the first time, A's My Arrays: the strip lists what it'll hold meanwhile)
            lib_ensure(*_k('arrays' if key == 'A' else 'caps'))
            self._caps_refresh(context, force=True)
        if key == 'C' and not self._cap and len(self._caps) > 1:
            self._cap = self._caps[1]   # no cap yet: C puts the first one on, to scroll on from
            self._apply_ends(context)
        if key == 'M':
            self._was['multi'] = (self._multi_n, self._multi_gap)
            if self._multi_n < 2:
                self._multi_n = 2   # a second one straight away, to scroll on from
            self._bundle_apply(context)
        if key == 'A':
            # the array: as it is, or a first row of 5 in the middle, end to end (My Arrays' Ring when it's there; till
            # 2026-12-01 the cap Sleeve); the second (Shift + A) a first 3 Hex (My Arrays') spread over the cable, so
            # it doesn't sit on the first
            self._arr_select(context, which)
            self._was['ai'] = which
            self._was['part'] = (self._part, self._part_n, self._part_gap, self._part_slide, self._part_s,
                                 self._part_spread, self._part_span, getattr(self, '_part_turn', _NO_TURN))
            tiles = self._arr_tiles()
            if not self._part and len(tiles) > 1:
                first = ('Ring', 'Hex') if which == 0 else ('Hex', 'Ring')
                self._part = next((c for c in first if c in tiles), tiles[1])
                self._part_turn = _NO_TURN
            if self._part and self._part_n <= 0:
                if which == 0:
                    self._part_n, self._part_slide = 5, 0.5
                else:
                    self._part_n, self._part_slide, self._part_spread = 3, 0.5, True
            self._part_sizing = False
            self._part_spreading = False
            self._slide_base = self._part_slide
            self._apply_parts(context)
        if key in ('C', 'A'):
            # pictures for the caps that have none yet (yours, your models): made in the background, shown as they land
            # (A: the arrays' parts)
            try:
                _pictures_for(context, self._tiles(), self._pics_done, self._strip_kind())
            except Exception as e:
                print(F'MeshWorks: cap pictures not made: {e}')
    def _turn_end(self, context, event):
        '''R: the end by the mouse (the nearer one on screen when neither is by it) a quarter turn round its face's
           normal, clockwise as you see it, over the way it lies square to the face; its cap with it.'''
        if self._ob is None or self._A is None or self._B is None:
            return
        end = self._end_at(context, event) or self._nearer_end(context, event)
        n = self._nA if end == 'A' else self._nB
        view = self._rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
        sign = 1.0 if n.dot(view) < 0.0 else -1.0   # (its face towards you: clockwise is round -n)
        a = self._roll_off(end) - sign * math.pi * 0.5
        a = math.atan2(math.sin(a), math.cos(a))
        if abs(a) < 1e-9:
            a = 0.0
        self._ob['mw_cable_roll_' + end.lower()] = a
        self._apply_roll(context)
        self._ob.update_tag()
        _parts_place(self._ob)
        self._rot_end = end
        self._note = (F'End {end} turned {math.degrees(a):.0f}° from square', time.monotonic() + 3.0)

    def _roll_off(self, end):
        '''How far end ('A' / 'B') is turned (R) from the way it lies square to its face, in radians.'''
        return float(self._ob.get('mw_cable_roll_' + end.lower(), 0.0)) if self._ob is not None else 0.0

    def _nearer_end(self, context, event):
        region, rv3d = self._region, self._rv3d
        mx, my = event.mouse_x - region.x, event.mouse_y - region.y
        best, best_d2 = 'B', None
        for name, p in (('A', self._A), ('B', self._B)):
            s = view3d_utils.location_3d_to_region_2d(region, rv3d, p) if p is not None else None
            if s is not None:
                d2 = (s.x - mx) ** 2 + (s.y - my) ** 2
                if best_d2 is None or d2 < best_d2:
                    best, best_d2 = name, d2
        return best

    def _edit_back(self, context):
        '''A right-click while a value is dragged: that value (and gravity, X's) back as the key found them.'''
        w = self._was
        key, self._edit = self._edit, None
        self._r, self._L, self._lead, self._slack = w['r'], w['L'], w['lead'], w['slack']
        self._apply_r()
        if key == 'M':
            self._multi_n, self._multi_gap = w.get('multi', (self._multi_n, self._multi_gap))
            self._bundle_apply(context)
            return
        if key == 'C':
            self._cap, self._cap_s = w['cap'], w['cap_s']
            self._apply_ends(context)
            return
        if key == 'K':
            self._cap_s = w['cap_s']
            self._apply_ends(context)
            return
        if key == 'A':
            self._arr_select(context, w.get('ai', 0))
            (self._part, self._part_n, self._part_gap, self._part_slide, self._part_s,
             self._part_spread, self._part_span) = w['part'][:7]
            self._part_turn = tuple(w['part'][7]) if len(w['part']) > 7 else _NO_TURN
            self._apply_parts(context)
            return
        changed = w['g'] != self._gravity
        self._gravity = w['g']
        if changed or key in ('D', 'X') or self._gravity:
            self._shape(context)

    def _drag(self, context, event):
        dx = event.mouse_x - self._last_x
        self._last_x, self._last_y = event.mouse_x, event.mouse_y
        f = 0.1 if event.shift else 1.0
        self._acc += dx * f   # left / right only (Tension: right pulls it tight); the wheel has the stiff parts
        self._wrap(context, event)
        self._set_from(self._acc, event.ctrl)
        self._shape_value(context)

    def _wheel(self, step, fine=False):
        if self._edit == 'M':
            # how many side by side, 1 to 10; Shift: their spacing, a tenth more or less a notch
            if fine:
                self._multi_gap = max(0.5, min(10.0, self._multi_gap * 1.1 ** step))
            else:
                self._multi_n = max(1, min(_MULTI_MAX, self._multi_n + step))
            self._bundle_apply(bpy.context)
            return
        if self._edit == 'A':
            # how many (Ryuu: "scroll your mouse to adjust the amount of number of iterations"); fine (Alt + Scroll
            # since 2026-12-07, Shift + Scroll steps the parts): the gap, a tenth of a part's length a notch (1: end to end)
            if fine:
                self._part_gap = max(0.05, round(self._part_gap + 0.1 * step, 3))
            else:
                self._part_n = max(1, min(1000, self._part_n + step))
            if getattr(self, '_part_sizing', False):
                self._size_ref = self._size_hold()   # (S goes on holding the copies from here)
            self._apply_parts(bpy.context)
            return
        if self._edit == 'C':
            # the caps on the wheel (none among them) while the mouse has their size
            i = self._caps.index(self._cap) if self._cap in self._caps else 0
            self._cap = self._caps[(i + step) % len(self._caps)]
            self._apply_ends(bpy.context)
            return
        if self._edit == 'X':
            # the stiff parts on the wheel while the mouse has the tension: up longer, down shorter
            chord = (self._B - self._A).length
            self._lead = max(self._r, min(0.45 * chord,
                                          self._rope_len()[0] * (_LEAD_STEP_FINE if fine else _LEAD_STEP) ** step))
            if chord > 1e-12:
                self._lk = self._lead / chord
            self._shape(bpy.context)
            return
        self._acc += step * 25.0
        self._set_from(self._acc, False)
        self._shape_value(bpy.context)

    def _set_from(self, acc, rounded):
        w = self._was
        if self._edit == 'S':
            r = w['r'] * 2.0 ** (acc / 250.0)
            self._r = max(1e-5, _round2(r) if rounded else r)
        elif self._edit == 'D' and self._gravity:
            # dropped: the stiff part, how far each end comes out straight before it hangs (Ryuu, 2026-11-04: "what's
            # the length of the stiff part? ... what if I want to make them shorter")
            chord = (self._B - self._A).length
            lead = w['lead'] * 2.0 ** (acc / 250.0)
            self._lead = max(self._r, min(0.45 * chord, _round2(lead) if rounded else lead))
        elif self._edit == 'D':
            L = w['L'] * 2.0 ** (acc / 250.0)
            self._L = max(1e-5, _round2(L) if rounded else L)
        elif self._edit == 'X':
            t = 1.0 - w['slack'] + acc * 0.002   # Tension: 100% tight, 0% as loose as it goes (twice the length)
            if rounded:
                t = round(t / 0.05) * 0.05
            self._slack = 1.0 - max(0.0, min(1.0, t))
        elif self._edit == 'C':
            s = getattr(self, '_cap_base', w['cap_s']) * 2.0 ** (acc / 250.0)
            self._cap_s = max(self._cap_min_scale(), min(20.0, round(s / 0.05) * 0.05 if rounded else s))
        elif self._edit == 'K':
            # Ctrl + S: the caps' size, twice as big for 250 px right, never below the cable's fit
            s = w['cap_s'] * 2.0 ** (acc / 250.0)
            self._cap_s = max(self._cap_min_scale(), min(20.0, round(s / 0.05) * 0.05 if rounded else s))
        elif self._edit == 'A' and getattr(self, '_part_spreading', False):
            # E: half the view's width from end to end to the whole cable
            self._part_span = max(0.0, min(1.0, self._spread_base + acc / max(1.0, 0.5 * float(self._region.width))))
            if rounded:
                self._part_span = round(self._part_span * 20.0) / 20.0
        elif self._edit == 'A' and getattr(self, '_part_sizing', False):
            # S: the parts' size, twice as big for 250 px right; Ctrl: in twentieths. Each copy stays where it is
            sz = self._size_base * 2.0 ** (acc / 250.0)
            self._part_s = max(0.05, min(20.0, round(sz / 0.05) * 0.05 if rounded else sz))
            self._size_keep()
        elif self._edit == 'A':
            # the row slid along: the mouse across the whole view, the row the whole way along the cable — 0 to 1, the
            # cable's own length: the row stops at the caps there (MW Cable holds it between them, VERSION 12), so past
            # the ends was only a dead stretch to come back through
            self._part_slide = getattr(self, '_slide_base', w['part'][3]) + acc / max(1.0, float(self._region.width))
            if rounded:
                self._part_slide = round(self._part_slide * 20.0) / 20.0
            self._part_slide = max(0.0, min(1.0, self._part_slide))

    def _shape_value(self, context):
        if self._edit in ('C', 'K'):
            self._apply_ends(context)
            return
        if self._edit == 'A':
            self._apply_parts(context)
            return
        if self._edit == 'S':
            self._apply_r()
            self._shape(context)   # its tightest bend goes with its size; dropped, it keeps the new radius off the meshes
        else:
            chord = (self._B - self._A).length
            if self._edit == 'D' and chord > 1e-12:
                if self._gravity:
                    self._lk = self._lead / chord
                else:
                    self._dk = self._L / chord
            self._shape(context)

    def _wrap(self, context, event):
        '''A drag that reaches the window's side carries on from the other one.'''
        win = context.window
        if win is None:
            return
        m = 3
        x = event.mouse_x
        if x <= m:
            x = win.width - m - 1
        elif x >= win.width - m:
            x = m + 1
        if x != event.mouse_x:
            win.cursor_warp(int(x), int(event.mouse_y))
            self._last_x = x

    # ── done / back ──
    def _finish(self, context):
        '''The cable as it stands: its handles tidied (Auto in the middle, Aligned at the ends) and its values kept
           for the next one.'''
        self._finished = True
        ob = self._ob
        if ob is not None and self._rope is not None and self._timer is not None:
            # still dropping: let it settle first (a few hundred steps at most)
            for _ in range(900):
                if self._rope.step():
                    break
            _write_rope(ob, self._rope.P, self._nA, self._nB)
        self._timer_stop(context)
        if ob is not None:
            _tidy_handles(ob, self._gravity)
            # parented (W, on by default): each end follows the object it's on from here
            self._keep_ends(ob)
            _parts_place(ob)
            _queue_base_fix(ob)
            self._bundle_finish(context)   # (M's copies done the same way)
            _mods_done()   # (an end's modifiers in the cap it's a copy of now, a saved one's: gone)
            sc = context.scene
            sc.meshworks_cable_radius = self._r
            sc.meshworks_cable_d = self._dk
            sc.meshworks_cable_lead = self._lk
            sc.meshworks_cable_profile = self._prof
            # (a model of yours by its name: the next cable gets it too while it's in the file)
            sc.meshworks_cable_cap = self._cap if isinstance(self._cap, str) else 'obj:' + cap_label(self._cap)
            sc.meshworks_cable_cap_s = self._cap_s
            sc.meshworks_cable_cap_flip = self._flip
            sc.meshworks_cable_fill = self._fill
            sc.meshworks_cable_subd = self._subd
            sc.meshworks_cable_gravity = self._gravity
            sc.meshworks_cable_slack = self._slack
            # the array's part, gap and size for the next one (not how many: a new cable has none till A)
            self._arr_select(context, 0)   # (the first array's part, gap, size and spread for the next one)
            if not _old_cap(self._part):
                # (My Arrays' name, or a model of yours; an old scene's cap isn't one of My Arrays': not remembered)
                sc.meshworks_cable_part = (self._part if isinstance(self._part, str)
                                           else 'obj:' + cap_label(self._part))
            sc.meshworks_cable_part_gap = self._part_gap
            sc.meshworks_cable_part_s = self._part_s
            sc.meshworks_cable_part_spread = self._part_spread
            sc.meshworks_cable_part_turn = getattr(self, '_part_turn', _NO_TURN)
        self._cleanup(context)

    def _take_back(self, context):
        '''A right-click on a cable just made: gone (M's copies with it), the selection as it was.'''
        self._timer_stop(context)
        self._bundle_drop()
        ob, self._ob = self._ob, None
        self._rope = None
        self._bvh = None   # (the next cable gathers its own — 2026-11-19: it kept the one taken back's)
        self._made = False
        self._edit = None
        if ob is not None:
            for role, p in parts(ob).items():   # (its caps and arrays with it)
                _part_remove(ob, role, p)
            cu = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if cu is not None and cu.users == 0:
                bpy.data.curves.remove(cu)
        sel, act = self._sel
        for o in sel:
            try:
                o.select_set(True)
            except (ReferenceError, RuntimeError):
                pass
        try:
            context.view_layer.objects.active = act
        except (ReferenceError, RuntimeError):
            pass

    def _restore(self, context):
        '''A right-click on a cable picked to adjust: back as it was (its bundle too).'''
        o = self._orig
        ob = self._ob
        if o is None or ob is None:
            return
        self._restored = True
        try:
            _run_back_meshes()   # (the cap copies' shapes first: the bundle's spacing goes by them)
        except Exception as e:
            print(F'MeshWorks: cap copies not put back: {e}')
        self._timer_stop(context)
        self._rope = None
        self._r = o['r']
        self._apply_r()
        self._prof = o['prof']
        self._apply_prof()
        self._cap, self._cap_s, self._fill, self._subd = o['cap'], o['cap_s'], o['fill'], o['subd']
        self._flip = o.get('flip', False)
        self._apply_ends(context, reshape=False)
        if 'subsurf' in o:
            _subsurf_put(ob, o['subsurf'])   # (MW Subdivision exactly as it was: none, its levels, on or off)
        if 'part2' in o:
            self._arr_select(context, 1)
            self._arr_load(o['part2'])
            self._apply_parts(context)
        self._arr_select(context, 0)
        if 'part' in o:
            (self._part, self._part_n, self._part_gap, self._part_slide, self._part_s,
             self._part_spread, self._part_span) = o['part'][:7]
            self._part_turn = tuple(o['part'][7]) if len(o['part']) > 7 else _NO_TURN
            self._apply_parts(context)
        mod = _cable_mod(ob)
        ins = _inputs(mod) if mod is not None else {}
        for n_, v_ in o.get('roll', {}).items():
            if n_ in ins:
                ins[n_].value = v_
        for k_ in ('mw_cable_roll_a', 'mw_cable_roll_b'):   # (R's turns as they were)
            if k_ in o.get('turn', {}):
                ob[k_] = o['turn'][k_]
            elif k_ in ob:
                del ob[k_]
        if o['pts'] is not None:
            sp = _spline(ob, len(o['pts']))
            for bp, (co, hl, hr, tl, tr) in zip(sp.bezier_points, o['pts']):
                bp.co, bp.handle_left, bp.handle_right = co, hl, hr
                bp.handle_left_type, bp.handle_right_type = tl, tr
        ob.data.resolution_u = o['res']
        ob['mw_cable_d'] = o['L']
        ob['mw_cable_lead'] = o['lead']
        ob['mw_cable_g'] = int(o['g'])
        ob['mw_cable_slack'] = o['slack']
        ob.data.update_tag()
        # its caps and arrays: the very ones it had, with your edits and materials (a cap picked meanwhile made new
        # copies; one taken off is back)
        now = parts(ob)
        exact = set()
        for role in _PART_ROLES:
            cur, was = now.get(role), self._parts_was.get(role)
            if was is None or not _alive(was[0]):
                if cur is not None and was is None:
                    _part_remove(ob, role, cur)
                continue
            p_ob, p_me, p_src = was
            if cur is not None and cur != p_ob:
                _part_remove(ob, role, cur)
            _part_link(ob, role, p_ob)
            try:
                if p_me is not None and p_ob.data != p_me:
                    _mesh_gone(p_ob.data, True)
                    p_ob.data = p_me
            except ReferenceError:
                pass
            p_ob['mw_cable_src'] = p_src if _alive(p_src) else None   # (2026-11-22: a removed one crashed Blender)
            exact.add(p_ob.session_uid)   # (its own mesh back: the modifiers the run switched off as he had them)
            self._part_off_again(p_ob)
        _parts_place(ob)
        _queue_base_fix(ob)
        # its bundle (M) as it was: the count and spacing back (copies made this run gone, any taken off made again),
        # laid round the cable as it's put back
        self._multi_n, self._multi_gap = getattr(self, '_orig_multi', (1, 1.0))
        self._bundle_apply(context, reshape=False)
        for sib in self._sibs:
            _tidy_handles(sib, bool(o['g']))
        self._sibs_back(exact)   # (after: the sync above made their parts again from the cable's)
        self._bundle_store()
        was = getattr(self, '_bundle_was', None)
        if was is not None:
            # (exactly as it was: a copy you deleted still on it — 2026-11-22; a removed one left out, it crashes)
            sibs = {k_: s_ for k_, s_ in (was.get('sibs') or {}).items() if _alive(s_)}
            ob[_BUNDLE_KEY] = dict(was, sibs=sibs)
        _mods_back(exact)   # (last: the syncs above can switch them again)

    def _sibs_back(self, exact):
        '''A right-click: the bundle's copies' caps and arrays the very ones they had, as the cable's are (exact: their
           session ids added). A part the cable's values no longer want, or a copy made or dropped this run: as synced.'''
        for sib, was in getattr(self, '_sib_was', ()):
            if not _alive(sib) or not any(s_ == sib for s_ in self._sibs):
                continue
            now = parts(sib)
            for role, (p_ob, p_me, p_src) in was.items():
                cur = now.get(role)
                if cur is None or not _alive(p_ob):
                    continue
                if cur != p_ob:
                    _part_remove(sib, role, cur)
                    _part_link(sib, role, p_ob)
                try:
                    if p_me is not None and p_ob.data != p_me:
                        _mesh_gone(p_ob.data, True)
                        p_ob.data = p_me
                except ReferenceError:
                    pass
                p_ob['mw_cable_src'] = p_src if _alive(p_src) else None
                exact.add(p_ob.session_uid)
                self._part_off_again(p_ob)
            _parts_place(sib)
            _queue_base_fix(sib)

    def _part_off_again(self, p):
        '''A part you had deleted (in no collection, still its cable's) out of the scene again on a right-click.'''
        if p.session_uid in getattr(self, '_parts_off', ()):
            for coll in list(p.users_collection):
                coll.objects.unlink(p)

    # ── drawing ──
    def _draw(self):
        context = bpy.context
        region = context.region
        if region is None or getattr(self, '_region', None) is None:
            return
        try:
            if region.as_pointer() != self._region.as_pointer():
                return
        except ReferenceError:
            return
        rv3d = context.region_data
        import gpu
        from gpu_extras.batch import batch_for_shader
        from . import _boolsnap_add_disc, _BOOLSNAP_DOT_COLOR
        from .ot import _bool_cursor_color, _draw_wide, _draw_hud_box, _draw_shortcuts_box
        lit_col = (*_bool_cursor_color(), 0.95)
        to2d = lambda p: view3d_utils.location_3d_to_region_2d(region, rv3d, p)
        h = self._hover if self._edit in (None, 'G') else None
        if self._edit is None and self._near_end is not None:
            h = None   # over an end: a press grabs it, so no next cable's spot under it
        gpu.state.blend_set('ALPHA')
        sh = gpu.shader.from_builtin('UNIFORM_COLOR')
        # the path the cable would take
        if self._state == 'B' and self._A is not None and h is not None:
            chord = (h['p'] - self._A).length
            pts = [to2d(p) for p in _arc(self._A, self._nA, h['p'], h['n'], self._dk * chord, 40)]
            pts = [(s.x, s.y, 0.0) for s in pts if s is not None]
            if len(pts) > 1:
                _draw_wide('LINE_STRIP', pts, 2.0, lit_col)
        if h is not None and h['dots']:
            main, sub = [], []
            for p, is_main in h['dots']:
                s = to2d(p)
                if s is not None:
                    (main if is_main else sub).append((s.x, s.y))
            sh.bind()
            for pts2, r, alpha in ((sub, 2.5, 0.85), (main, 4.0, 0.95)):
                if pts2:
                    pos, tris = [], []
                    for cx, cy in pts2:
                        _boolsnap_add_disc(pos, tris, cx, cy, r)
                    sh.uniform_float('color', (*_BOOLSNAP_DOT_COLOR, alpha))
                    batch_for_shader(sh, 'TRIS', {'pos': pos}, indices=tris).draw(sh)
        # the cable's ends, its anchors (a press grabs one): white-ringed, in the snap dots' highlight colour (Ryuu,
        # 2026-11-04: "make them yellow just like snapping dots, the same color"); the one under the mouse or held
        # drawn bigger
        if self._state == 'ADJ' and self._ob is not None and self._A is not None:
            hot = self._grab if self._edit == 'G' else self._near_end
            for name, p in (('A', self._A), ('B', self._B)):
                s = to2d(p)
                if s is None:
                    continue
                sh.bind()
                k = 1.3 if name == hot else 1.0
                for r, r_in, col in ((9.0 * k, 7.0 * k, (1.0, 1.0, 1.0, 0.95)), (6.0 * k, 0.0, lit_col)):
                    pos, tris = [], []
                    _boolsnap_add_disc(pos, tris, s.x, s.y, r, r_in)
                    sh.uniform_float('color', col)
                    batch_for_shader(sh, 'TRIS', {'pos': pos}, indices=tris).draw(sh)
        # where the ends are / would land: ringed white, lit in the highlight colour
        lit = []
        if self._state == 'B' and self._A is not None:
            lit.append((self._A, True))
        if h is not None and self._edit is None:
            lit.append((h['p'], h['snapped']))
        for p, big in lit:
            s = to2d(p)
            if s is None:
                continue
            ring, inner, core = (8.25, 6.75, 5.5) if big else (6.0, 4.75, 3.5)
            sh.bind()
            for r, r_in, col in ((ring, inner, (1.0, 1.0, 1.0, 0.9)), (core, 0.0, lit_col)):
                pos, tris = [], []
                _boolsnap_add_disc(pos, tris, s.x, s.y, r, r_in)
                sh.uniform_float('color', col)
                batch_for_shader(sh, 'TRIS', {'pos': pos}, indices=tris).draw(sh)
        gpu.state.blend_set('NONE')
        if self._edit in ('C', 'A'):
            try:
                self._draw_strip(context, lit_col)
            except Exception as e:
                print(F'MeshWorks: the cap strip not drawn: {e}')
        _draw_hud_box(context, self._hud_lines(context))
        title, keys = self._keys_now()
        _draw_shortcuts_box(context, title, keys, self._show_keys)
        if self._edit == 'M':
            # the counter by the mouse, over everything (Ryuu: "a counter on the screen when you can scroll up and
            # down")
            from .ot import _draw_size_tags
            ui = context.preferences.system.ui_scale
            mx, my = self._last_x - region.x, self._last_y - region.y
            n = self._multi_n
            _draw_size_tags(context, [((mx + 70.0 * ui, my + 28.0 * ui), None,
                                       F'{n} cable' + ('' if n == 1 else 's'))], size=20)

    def _hud_lines(self, context):
        '''The bottom box: the cable's values, the mode the tool is in and a short note (Saved: ...); the keys are in
           the panel on the right (H). Rows of items (ot._hud_runs): the title and the mode orange, each name blue.'''
        from .ot import _length_str
        note = getattr(self, '_note', None)
        note = note[0] if note is not None and time.monotonic() < note[1] else None
        tail = [(None, note)] if note else []
        if self._state in ('A', 'B'):
            return [[('title', 'Cable'), (None, 'first end' if self._state == 'A' else 'second end')] + tail]
        size = 'Width' if self._prof in _FLAT else 'Thickness'   # S: a flat one's width
        vals = [('title', 'Cable'), (None, PROFILES[self._prof]), (size, _length_str(context, 2.0 * self._r))]
        if self._gravity:
            # dropped: D is the stiff part, X how tight it hangs
            vals += [('Stiff part', _length_str(context, self._rope_len()[0])),
                     ('Tension', F'{(1.0 - self._slack) * 100.0:.0f}%'), ('Droop', 'on')]
        else:
            L = getattr(self, '_L_eff', None) or self._L or 0.0   # (longer than D's where it'd bend too tight)
            vals += [('Displacement', _length_str(context, L)), ('Droop', 'off')]
        if self._multi_n > 1:
            vals.append(('Cables', str(self._multi_n)))
        if self._cap:
            vals.append(('Cap', F'{cap_label(self._cap)} x{self._cap_s:.2f}' + (', flipped' if self._flip else '')))
        else:
            vals.append(('Ends', 'filled' if self._fill else 'hollow'))
        arrs = list(self._arrays)
        arrs[self._ai] = self._arr_state()
        for i_, st in enumerate(arrs):
            if st and st['part'] and st['n'] > 0:
                how = (('spread over the cable' if st.get('span', 1.0) >= 0.999 else
                        F'spread {st.get("span", 1.0) * 100.0:.0f}%') if st['spread'] else F'gap {st["gap"]:.1f}')
                vals.append(('Array' if i_ == 0 else 'Array 2', F'{cap_label(st["part"])} x{st["n"]}, {how}'
                             + (F', size x{st["s"]:.2f}' if abs(st['s'] - 1.0) > 1e-6 else '')
                             + ('' if _turn_none(st.get('turn', _NO_TURN)) else ', turned')))
        if self._subd:
            vals.append(('Subdivision', str(self._subd)))
        vals.append((None, 'Parented' if getattr(self, '_follow', True) else 'Not parented'))   # (W)
        mode = self._mode_name()
        line = ([('title', mode)] if mode else []) + tail
        return [vals] + ([line] if line else [])

    def _mode_name(self):
        '''The mode the tool is in, as the bottom box names it (None: none).'''
        e = self._edit
        if e == 'A':
            name = 'Array 2' if self._ai else 'Array'
            if getattr(self, '_part_sizing', False):
                return name + ': size'
            if getattr(self, '_part_spreading', False):
                return name + ': spread'
            return name
        size = 'Width' if self._prof in _FLAT else 'Thickness'
        return {'G': F'Moving end {self._grab}', 'C': 'Caps', 'X': 'Droop', 'M': 'Multi-cable', 'S': size,
                'D': 'Stiff part' if self._gravity else 'Displacement', 'K': 'Cap size'}.get(e)

    def _keys_now(self):
        '''The key panel's title and keys for the mode the tool is in: one a row, key first.'''
        hide = ('H', 'Hide this panel')
        if self._state == 'A':
            return 'CABLE', [('Click a face', 'First end'), ('Ctrl+Scroll', 'Dot density'), ('Right-click', 'Out'),
                             ('Click empty space', 'Out'), hide]
        if self._state == 'B':
            return 'CABLE', [('Click a face', 'Second end'), ('Ctrl+Scroll', 'Dot density'),
                             ('Right-click', 'Back a step'), ('Click empty space', 'Out'), hide]
        e = self._edit
        flat = self._prof in _FLAT
        if e == 'G':
            return 'CABLE · MOVE END', [('Mouse', 'Over the faces (the dots snap)'), ('Let go', 'Set'),
                                        ('Right-click', 'Back'), hide]
        if e == 'C':
            # (Ryuu, 2026-12-09: "click a cap, add it to cable"; "control scroll, cable, change cable profile" — Ctrl +
            # Scroll steps the profile here too: "You need to add it to this menu as well"; "Click and drag a cap. Change
            # cap size"; "Double click rename cap"; "F should be F, flip a cap" (F turns both ends' caps at once: "Flip
            # caps", as the Cable panel says); "C, close cap menu"; "right click and escape, cancel" (both put the cap
            # and its size back as they were before C)
            return 'CABLE · CAPS', [('Click a cap', 'Add to cable'), ('Scroll', 'Next cap'),
                                    ('Ctrl+Scroll', 'Change cable profile'), ('Click and drag a cap', 'Change cap size'),
                                    ('Double-click', 'Rename cap'), ('Click ×', 'Delete'), ('Click Save', 'Save the cap'),
                                    ('Click My Caps', 'Edit them in Blender'), ('F', 'Flip caps'), ('C', 'Close cap menu'),
                                    ('Right-click or Esc', 'Cancel'), hide]
        if e == 'A':
            if getattr(self, '_part_sizing', False):
                return 'CABLE · ARRAY SIZE', [('Mouse', 'Right bigger, left smaller'), ('Ctrl', 'Round'),
                                              ('Click or S', 'Set'), ('Right-click or Esc', 'Cancel'), hide]
            if getattr(self, '_part_spreading', False):
                return 'CABLE · SPREAD', [('Mouse', 'Right wider, left tighter'), ('Ctrl', 'Round'),
                                          ('Click or E', 'Set'), ('Right-click or Esc', 'Cancel'), hide]
            mine, other = (('Shift+A', 'A'), 'First array') if self._ai else (('A', 'Shift+A'), 'Second array')
            # (the arrays' own library since 2026-12-01: My Arrays)
            # (Shift + Scroll the parts, Alt + Scroll the gap: Ryuu, 2026-12-07, "you will gonna need to update the H
            # menu for this one as well")
            # (12-09, Ryuu's "Yes, please" to the caps panel's wording here too: Add to cable, Change cable profile
            # (Ctrl + Scroll steps the profile in A as well), Change part size, Rename part, Close array menu, Right-click
            # or Esc: Cancel — both put the array back as it was before A, as in C)
            return 'CABLE · ARRAY 2' if self._ai else 'CABLE · ARRAY', [
                ('Scroll', 'How many'), ('Shift+Scroll', 'Next part'), ('Alt+Scroll', 'Gap'),
                ('Ctrl+Scroll', 'Change cable profile'), ('Mouse', 'Slide along'), ('S', 'Change part size'),
                ('E', 'Spread with the mouse'), ('Y', 'Turn the part 90°'), ('Click a part', 'Add to cable'),
                ('Double-click', 'Rename part'), ('Click ×', 'Delete'), ('Click Save', 'Save the part'),
                ('Click My Arrays', 'Edit them in Blender'), (mine[1], other), (mine[0], 'Close array menu'),
                ('Right-click or Esc', 'Cancel'), hide]
        if e == 'X':
            return 'CABLE · DROOP', [('Mouse', 'Right tighter, left looser'), ('Scroll', 'Stiff parts'),
                                     ('Shift+Scroll', 'Finer'), ('Click', 'Set'), ('X', 'Droop off'),
                                     ('Right-click', 'Back'), hide]
        if e == 'M':
            return 'CABLE · MULTI-CABLE', [('Scroll', F'How many (1 to {_MULTI_MAX})'), ('Shift+Scroll', 'Spacing'),
                                           ('Click or M', 'Set'), ('Right-click', 'Back'), hide]
        if e in ('S', 'D', 'K'):
            what = {'S': 'Width' if flat else 'Thickness', 'D': 'Stiff part' if self._gravity else 'Displacement',
                    'K': 'Cap size'}[e]
            key = 'Ctrl+S' if e == 'K' else e
            return 'CABLE · ' + what.upper(), [('Mouse', 'Right bigger, left smaller'), ('Scroll', 'A step'),
                                               ('Shift', 'Slow'), ('Ctrl', 'Round'), (F'Click or {key}', 'Set'),
                                               ('Right-click', 'Back'), hide]
        keys = [list(k_) for k_ in self._KEYS]
        mine_ = getattr(self, '_mine', None) or {}   # (a model waiting since Alt+C: C or A adds it, _mine_take)
        for k_ in keys:
            if k_[0] == 'C' and mine_.get('C'):
                k_[1] = 'Add your model as caps'
            elif k_[0] == 'A' and mine_.get('A'):
                k_[1] = 'Add your model to the array'
            elif k_[0] == 'S' and flat:
                k_[1] = 'Width'
            elif k_[0] == 'D' and self._gravity:
                k_[1] = 'Stiff part'
            elif k_[0] == 'X' and self._gravity:
                k_[1] = 'Droop off'
            elif k_[0] == 'F' and not self._cap:
                k_[1] = 'Fill ends'
            elif k_[0] == 'Right-click':
                k_[1] = 'Take it back' if self._made else 'Back as it was'
        return 'CABLE', [tuple(k_) for k_ in keys]


def _tightest(pts):
    '''The tightest bend along a polyline, as 1 / its radius (from each three points in a row).'''
    best = 0.0
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        ab, bc, ac = (b - a).length, (c - b).length, (c - a).length
        if ab * bc * ac > 1e-18:
            best = max(best, 2.0 * (b - a).cross(c - b).length / (ab * bc * ac))
    return best


def _arc_kmax(A, nA, B, nB, L, n=64):
    '''The plain cable's tightest bend, 1 / its radius, from the curve itself (|B' x B''| / |B'|^3 at n + 1 points):
       sampled points miss the kink a very short D leaves right at each end.'''
    p0, p1, p2, p3 = A, A + nA * L, B + nB * L, B
    d1, d2, d3 = p1 - p0, p2 - p1, p3 - p2
    a2, b2 = p2 - p1 * 2.0 + p0, p3 - p2 * 2.0 + p1
    best = 0.0
    for i in range(n + 1):
        t = i / n
        u = 1.0 - t
        v1 = d1 * (3.0 * u * u) + d2 * (6.0 * u * t) + d3 * (3.0 * t * t)
        v2 = a2 * (6.0 * u) + b2 * (6.0 * t)
        sp = v1.length
        if sp > 1e-12:
            best = max(best, v1.cross(v2).length / (sp * sp * sp))
    return best


def _arc_L_for(A, nA, B, nB, L, rmin):
    '''The plain cable's displacement: L, or the shortest longer one whose arc bends nowhere tighter than rmin (the
       gentlest of those tried when none quite manages: ends facing away from each other, a short gap).'''
    if rmin <= 0.0 or L <= 0.0:
        return L
    kmax = 1.02 / rmin
    best_k = _arc_kmax(A, nA, B, nB, L)
    if best_k <= kmax:
        return L
    best = (best_k, L)
    hi = max(L * 1.01, 3.0 * (B - A).length, 4.0 * rmin)
    for i in range(1, 33):
        Li = L * (hi / L) ** (i / 32.0)
        k = _arc_kmax(A, nA, B, nB, Li)
        if k <= kmax:
            return Li
        if k < best[0]:
            best = (k, Li)
    return best[1]


def _round2(v):
    '''v to two significant digits (Ctrl while dragging).'''
    if v <= 0.0:
        return v
    e = math.floor(math.log10(v)) - 1
    return round(v / 10.0 ** e) * 10.0 ** e


def _auto_radius(ob):
    '''The first cable's radius: 1% of the object it starts on (its box's diagonal), so it reads at any scale.'''
    try:
        bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        diag = (Vector([max(p[k] for p in bb) for k in range(3)]) - Vector([min(p[k] for p in bb) for k in range(3)])).length
    except Exception:
        diag = 1.0
    return max(5e-4, min(0.5, 0.01 * diag)) if diag > 0.0 else 0.01


def _down(context):
    g = Vector(context.scene.gravity)
    return g.normalized() if g.length > 1e-9 else Vector((0.0, 0.0, -1.0))


def _tag(context):
    area = context.area
    if area is not None:
        area.tag_redraw()
    else:
        for w in context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == 'VIEW_3D':
                    a.tag_redraw()


def _part_edited(context, part):
    '''A cap (or array part) on a cable changed by hand since the cable made it: a modifier on it, or its mesh no longer
       the copy of its source it was made as (read off the source's evaluated mesh, no data-block made for it).'''
    src = part.get('mw_cable_src')
    me = part.data
    if me is None or part.type != 'MESH':
        return False
    if _own_mods(part):
        # (a modifier of yours on it, a bevel or a cut: 2026-11-21, only its mesh was compared; one off changes
        # nothing — a saved end's, in the cap it's a copy of)
        return True
    if src is None:
        return False
    try:
        ev = src.evaluated_get(context.evaluated_depsgraph_get())
        tmp = ev.to_mesh()
    except Exception:
        return False
    try:
        if tmp is None or len(tmp.vertices) != len(me.vertices) or len(tmp.polygons) != len(me.polygons):
            return True
        if not len(me.vertices):
            return False
        a = np.empty(len(tmp.vertices) * 3)
        tmp.vertices.foreach_get('co', a)
        a = a.reshape(-1, 3) * np.array(src.matrix_world.to_scale())
        z = a[:, 2]
        a[:, 2] -= (z.min() + z.max()) * 0.5 if str(part.get('mw_cable_role', '')).startswith('arr') else z.min()
        turn = me.get('mw_cable_turn')
        if turn is not None and len(turn) == 3 and not _turn_none(tuple(turn)):
            # (an array's part turned (Y): its source turned the same way, round its middle, as _turned does)
            mid = (a.min(axis=0) + a.max(axis=0)) * 0.5
            a = (a - mid) @ np.array(_turn_m3(tuple(turn))).T + mid
        a *= float(me.get('mw_cable_size', 1.0))
        b = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', b)
        b = b.reshape(-1, 3)
        return float(np.abs(a - b).max()) > 1e-5 * max(1e-9, float(np.abs(b).max()))
    finally:
        try:
            ev.to_mesh_clear()
        except Exception:
            pass


def _ask(kind, **kw):
    '''The cap dialogs: Save's name, a rename, a delete's OK (lib='arrays': for My Arrays' parts). A background Blender
       has no one to ask: done at once with what it would have asked.'''
    try:
        if kind == 'DELETE':
            return bpy.ops.meshworks.cable_cap_delete('EXEC_DEFAULT' if bpy.app.background else 'INVOKE_DEFAULT', **kw)
        return bpy.ops.meshworks.cable_cap_name('EXEC_DEFAULT' if bpy.app.background else 'INVOKE_DEFAULT',
                                                mode=kind, **kw)
    except Exception as e:
        print(F'MeshWorks: cap dialog not opened: {e}')
        return {'CANCELLED'}


class MESHWORKS_OT_cable_cap_name(types.Operator):
    '''Name the cap'''
    bl_idname = 'meshworks.cable_cap_name'
    bl_label = 'Cap Name'
    bl_options = {'INTERNAL'}

    mode: props.EnumProperty(items=[('SAVE', 'Save', 'Save the cap in My Caps'),
                                    ('RENAME', 'Rename', 'Rename the cap in My Caps')],
                             default='SAVE', options={'HIDDEN', 'SKIP_SAVE'})
    old: props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    name: props.StringProperty(name='Name', description='The cap name', options={'SKIP_SAVE'})
    # the library it's for: 'caps' (My Caps), 'arrays' (My Arrays: A's strip, an array's part)
    lib: props.StringProperty(default='caps', options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        what = 'Part' if getattr(self, 'lib', '') == 'arrays' else 'Cap'   # (A's Save: an array part, into My Arrays)
        wm = context.window_manager
        if self.mode == 'SAVE':
            return wm.invoke_props_dialog(self, width=320, title=F'Save {what}', confirm_text='Save')
        return wm.invoke_props_dialog(self, width=320, title=F'Rename {what}', confirm_text='Rename')

    def draw(self, context):
        kind = getattr(self, 'lib', 'caps') or 'caps'
        K = _KINDS.get(kind, _KINDS['caps'])
        col = self.layout.column()
        col.activate_init = True
        col.prop(self, 'name', text='')
        n = _cap_name_ok(self.name)
        have = _lib_find(n, kind=K.key) if n else None
        if self.mode == 'SAVE' and not have and n and _copy_here(n, _save_own(), K.key):
            col.label(text=F'{n} is taken', icon='ERROR')   # (deleted from My Caps, still on a cable here)
        elif self.mode == 'SAVE':
            # (the same name overwrites: Ryuu, 2026-11-21)
            col.label(text=F'{have} is in {K.title}: Save overwrites it' if have else F'A new {K.noun} in {K.title}',
                      icon='ERROR' if have else 'NONE')
        elif have is not None and have != _lib_find(self.old, kind=K.key):
            col.label(text=F'{have} is taken', icon='ERROR')

    def execute(self, context):
        kind = getattr(self, 'lib', '') if getattr(self, 'lib', '') in _KINDS else 'caps'
        if not _cap_name_ok(self.name):
            self.report({'WARNING'}, 'Give it a name')
            return {'CANCELLED'}
        if self.mode == 'SAVE':
            if lib_held(kind=kind):
                self.report({'WARNING'}, _held_msg(kind))
                return {'CANCELLED'}
            n = _cap_name_ok(self.name)
            if _lib_find(n, kind=kind) is None and _copy_here(n, _save_own(), kind):
                self.report({'WARNING'}, F'{n} is taken')
                return {'CANCELLED'}
            got = lib_save(context, self.name)
            if got is None:
                self.report({'WARNING'}, 'Not saved: the console says why')
                return {'CANCELLED'}
            return {'FINISHED'}
        why = lib_rename(context, self.old, self.name, kind)
        if why:
            self.report({'WARNING'}, why)
            return {'CANCELLED'}
        return {'FINISHED'}


class MESHWORKS_OT_cable_cap_delete(types.Operator):
    '''Delete the cap from My Caps for good'''
    bl_idname = 'meshworks.cable_cap_delete'
    bl_label = 'Delete Cap'
    bl_options = {'INTERNAL'}

    name: props.StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    lib: props.StringProperty(default='caps', options={'HIDDEN', 'SKIP_SAVE'})   # ('arrays': from My Arrays)

    def invoke(self, context, event):
        # (Ryuu, 2026-11-21: "maybe a confirmation message, are you sure you want to delete it")
        return context.window_manager.invoke_confirm(self, event, title=F'Delete {self.name} permanently?',
                                                     message='', confirm_text='OK', icon='WARNING')

    def execute(self, context):
        kind = getattr(self, 'lib', '')
        why = lib_delete(context, self.name, kind if kind in _KINDS else 'caps')
        if why:
            self.report({'WARNING'}, why)
            return {'CANCELLED'}
        return {'FINISHED'}


def _report_names(names, most=4):
    names = list(names)
    return ', '.join(names[:most]) + (F' and {len(names) - most} more' if len(names) > most else '')


class MESHWORKS_OT_cable_caps_export(types.Operator):
    '''Save all your caps to a .blend file'''
    bl_idname = 'meshworks.cable_caps_export'
    bl_label = 'Export Caps'
    bl_options = {'INTERNAL'}

    filepath: props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: props.StringProperty(default='*.blend', options={'HIDDEN'})
    check_existing: props.BoolProperty(default=True, options={'HIDDEN'})

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = os.path.join(os.path.dirname(parts_dir()), 'My Caps Export.blend')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), '.blend')
        res = caps_export(path)
        if not res.get('ok'):
            self.report({'WARNING'}, F"Caps not exported: {res.get('error', '')}"[:120])
            return {'CANCELLED'}
        self.report({'INFO'}, F"{len(res.get('names', []))} caps exported to {os.path.basename(path)}")
        return {'FINISHED'}


class MESHWORKS_OT_cable_caps_import(types.Operator):
    '''Add the caps from a .blend file to My Caps'''
    bl_idname = 'meshworks.cable_caps_import'
    bl_label = 'Import Caps'
    bl_options = {'INTERNAL'}

    filepath: props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: props.StringProperty(default='*.blend', options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        path = bpy.path.abspath(self.filepath)
        if not os.path.isfile(path):
            self.report({'WARNING'}, 'Pick a .blend file')
            return {'CANCELLED'}
        res = caps_import(path)
        if not res.get('ok'):
            self.report({'WARNING'}, F"Caps not imported: {res.get('error', '')}"[:120])
            return {'CANCELLED'}
        got, ren = res.get('imported', []), res.get('renamed', [])
        msg = F'{len(got)} caps imported' if got else 'No new caps in it'
        if ren:
            # (a name My Caps has already: both kept, the new one numbered — reported)
            msg += '; renamed: ' + _report_names(F'{a} to {b}' for a, b in ren)
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class MESHWORKS_OT_cable_caps_restore(types.Operator):
    '''Put back the MeshWorks caps you deleted'''
    bl_idname = 'meshworks.cable_caps_restore'
    bl_label = 'Restore Presets'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        res = caps_restore()
        if not res.get('ok'):
            self.report({'WARNING'}, F"Presets not restored: {res.get('error', '')}"[:120])
            return {'CANCELLED'}
        got = res.get('restored', []) + res.get('seeded', [])
        self.report({'INFO'}, 'Restored: ' + _report_names(got) if got else 'Every preset is in My Caps')
        return {'FINISHED'}


# My Arrays the same way (Ryuu, 2026-12-01: "remember to make them editable, just like you did with caps"): Export /
# Import / Restore Presets in the Preferences' Arrays row and the Tool Settings (Ctrl+`)
class MESHWORKS_OT_cable_arrays_export(types.Operator):
    '''Save all your array parts to a .blend file'''
    bl_idname = 'meshworks.cable_arrays_export'
    bl_label = 'Export Arrays'
    bl_options = {'INTERNAL'}

    filepath: props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: props.StringProperty(default='*.blend', options={'HIDDEN'})
    check_existing: props.BoolProperty(default=True, options={'HIDDEN'})

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = os.path.join(os.path.dirname(parts_dir()), 'My Arrays Export.blend')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        path = bpy.path.ensure_ext(bpy.path.abspath(self.filepath), '.blend')
        res = arrays_export(path)
        if not res.get('ok'):
            self.report({'WARNING'}, F"Arrays not exported: {res.get('error', '')}"[:120])
            return {'CANCELLED'}
        self.report({'INFO'}, F"{len(res.get('names', []))} array parts exported to {os.path.basename(path)}")
        return {'FINISHED'}


class MESHWORKS_OT_cable_arrays_import(types.Operator):
    '''Add the array parts from a .blend file to My Arrays'''
    bl_idname = 'meshworks.cable_arrays_import'
    bl_label = 'Import Arrays'
    bl_options = {'INTERNAL'}

    filepath: props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: props.StringProperty(default='*.blend', options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        path = bpy.path.abspath(self.filepath)
        if not os.path.isfile(path):
            self.report({'WARNING'}, 'Pick a .blend file')
            return {'CANCELLED'}
        res = arrays_import(path)
        if not res.get('ok'):
            self.report({'WARNING'}, F"Arrays not imported: {res.get('error', '')}"[:120])
            return {'CANCELLED'}
        got, ren = res.get('imported', []), res.get('renamed', [])
        msg = F'{len(got)} array parts imported' if got else 'No new array parts in it'
        if ren:
            # (a name My Arrays has already: both kept, the new one numbered — reported)
            msg += '; renamed: ' + _report_names(F'{a} to {b}' for a, b in ren)
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class MESHWORKS_OT_cable_arrays_restore(types.Operator):
    '''Put back the MeshWorks array parts you deleted'''
    bl_idname = 'meshworks.cable_arrays_restore'
    bl_label = 'Restore Presets'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        res = arrays_restore()
        if not res.get('ok'):
            self.report({'WARNING'}, F"Presets not restored: {res.get('error', '')}"[:120])
            return {'CANCELLED'}
        got = res.get('restored', []) + res.get('seeded', [])
        self.report({'INFO'}, 'Restored: ' + _report_names(got) if got else 'Every preset is in My Arrays')
        return {'FINISHED'}


class MESHWORKS_OT_cable_parts_open(types.Operator):
    '''Open your Cable folder (My Caps, My Arrays)'''
    bl_idname = 'meshworks.cable_parts_open'
    bl_label = 'Open Cable Folder'
    bl_options = {'INTERNAL'}

    def execute(self, context):
        _open_folder(parts_dir())   # (My Caps.blend and the Caps folder in it — 2026-11-21; My Arrays too)
        return {'FINISHED'}


_CLASSES = (MESHWORKS_OT_cable, MESHWORKS_OT_cable_parts_open, MESHWORKS_OT_cable_cap_name,
            MESHWORKS_OT_cable_cap_delete, MESHWORKS_OT_cable_caps_export, MESHWORKS_OT_cable_caps_import,
            MESHWORKS_OT_cable_caps_restore, MESHWORKS_OT_cable_arrays_export, MESHWORKS_OT_cable_arrays_import,
            MESHWORKS_OT_cable_arrays_restore)


def register():
    sc = bpy.types.Scene
    sc.meshworks_cable_radius = props.FloatProperty(default=0.0, min=0.0, options={'HIDDEN'})
    sc.meshworks_cable_d = props.FloatProperty(default=0.5, min=0.0, options={'HIDDEN'})
    sc.meshworks_cable_lead = props.FloatProperty(default=0.125, min=0.0, options={'HIDDEN'})
    sc.meshworks_cable_profile = props.IntProperty(default=0, min=0, options={'HIDDEN'})
    sc.meshworks_cable_cap = props.StringProperty(default='', options={'HIDDEN'})
    sc.meshworks_cable_cap_s = props.FloatProperty(default=1.0, min=0.05, options={'HIDDEN'})
    sc.meshworks_cable_cap_flip = props.BoolProperty(default=False, options={'HIDDEN'})
    sc.meshworks_cable_part = props.StringProperty(default='', options={'HIDDEN'})
    sc.meshworks_cable_part_gap = props.FloatProperty(default=1.0, min=0.05, options={'HIDDEN'})
    sc.meshworks_cable_part_s = props.FloatProperty(default=1.0, min=0.05, options={'HIDDEN'})
    sc.meshworks_cable_part_spread = props.BoolProperty(default=False, options={'HIDDEN'})
    sc.meshworks_cable_part_turn = props.FloatVectorProperty(size=3, default=(0.0, 0.0, 0.0), options={'HIDDEN'})
    sc.meshworks_cable_fill = props.BoolProperty(default=False, options={'HIDDEN'})
    sc.meshworks_cable_subd = props.IntProperty(default=0, min=0, max=4, options={'HIDDEN'})
    sc.meshworks_cable_gravity = props.BoolProperty(default=False, options={'HIDDEN'})
    sc.meshworks_cable_slack = props.FloatProperty(default=0.2, min=0.0, options={'HIDDEN'})
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    # parented: the cables follow the objects their ends are on (and the open file's older cables get parented, once
    # it has been evaluated)
    for hl, fn in _follow_handlers() + _lib_handlers():
        if fn not in hl:
            hl.append(fn)
    atexit.register(_hold_off)   # (My Caps' (My Arrays') window closed: its hold gone with it)
    _mode_watch()
    if not bpy.app.timers.is_registered(_follow_after_reset):
        bpy.app.timers.register(_follow_after_reset, first_interval=0.5)
    if not bpy.app.timers.is_registered(_hold_again):
        bpy.app.timers.register(_hold_again, first_interval=0.0)
    if not bpy.app.timers.is_registered(_move_old_folder):
        bpy.app.timers.register(_move_old_folder, first_interval=2.0, persistent=True)


def _follow_handlers():
    h = bpy.app.handlers
    saved = tuple((hl, _on_follow_saved) for hl in (h.save_post, getattr(h, 'save_post_fail', None)) if hl is not None)
    return ((h.depsgraph_update_post, _on_follow_update), (h.undo_post, _on_follow_reset),
            (h.redo_post, _on_follow_reset), (h.load_post, _on_cable_load), (h.load_post, _on_follow_reset),
            (h.blend_import_post, _on_cable_import), (h.blend_import_post, _on_follow_reset),
            (h.save_pre, _on_follow_save)) + saved


def _lib_handlers():
    h = bpy.app.handlers
    return ((h.load_post, _on_lib_load), (h.save_pre, _on_lib_save), (h.save_post, _on_lib_saved))


def unregister():
    for hl, fn in _follow_handlers() + _lib_handlers():
        while fn in hl:
            hl.remove(fn)
    _hold_off()
    atexit.unregister(_hold_off)
    bpy.msgbus.clear_by_owner(_MSG_OWNER)
    for fn in (_follow_tick, _follow_after_reset, _base_fix_tick, _parts_check_tick, _drain_mesh_removes, _lib_poll,
               _hold_tick, _hold_again, _move_old_folder):
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
    _PENDING_MESH_REMOVES.clear()
    _run_end()
    _PARTS['dup'] = None
    _SAVE_KEPT.clear()
    _FOLLOW['ropes'].clear()
    _FOLLOW['active'].clear()
    _FOLLOW['bvh'].clear()
    _FOLLOW['tool'].clear()
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    sc = bpy.types.Scene
    for name in ('meshworks_cable_radius', 'meshworks_cable_d', 'meshworks_cable_lead', 'meshworks_cable_profile',
                 'meshworks_cable_gravity', 'meshworks_cable_slack', 'meshworks_cable_cap', 'meshworks_cable_cap_s',
                 'meshworks_cable_fill', 'meshworks_cable_subd', 'meshworks_cable_cap_flip', 'meshworks_cable_part',
                 'meshworks_cable_part_gap', 'meshworks_cable_part_s', 'meshworks_cable_part_spread',
                 'meshworks_cable_part_turn'):
        try:
            delattr(sc, name)
        except Exception:
            pass
