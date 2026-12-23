# MeshWorks — Half Bevel guard (Geometry Nodes).
#
# A pad trimmed flush over an edge an earlier bevel rounded brings the corner
# under it back sharp; the Half Bevel rounds it smaller than the round on
# either side, and at each end of the pad it meets a sliver of that round at a
# knife edge (a 3° corner on Ryuu's trimmed outset, 2026-10-31): the two
# offsets meet far away and the bevel shoots fins out. Two steps fix it:
#
#   MW Round Mark, right after every bevel that closes a level with a later
#   one (MW Bevel, each Half Bevel but the newest; that bevel on face strength
#   'All'): the faces the bevel made join the hidden face bool '.mw_round', its
#   corner patches '.mw_round_patch' too (v2: Bool AutoShade tells a strip from
#   a patch by it; 2026-11-23), Blender's own face-strength layer read and
#   dropped again, so MW Weighted Normal never sees it.
#
#   MW Half Guard, right before every MW Half Bevel (limit WEIGHT, reading
#   '.mw_half_w'): 1 on every edge the Half Bevel's own angle test takes, but
#   in a fill face (one no bevel made, meeting a round at a concave edge the
#   Half Bevel would take) that ends in a knife-edge corner, its arc edges and
#   both edges of each such corner stay out. The step left behind is a small
#   flat face between the two rounds. Every other edge is the angle test's
#   own: a stack with no such fill comes out bit for bit as before.
#
# The ot side keeps the stack matching (_ensure_half_guards).

import math

import bpy

MARK = 'MW Round Mark'
GUARD = 'MW Half Guard'
ROUND = '.mw_round'          # face bool: a face an earlier level's bevel made
ROUND_PATCH = '.mw_round_patch'   # face bool: of those, a corner patch (face strength Weak)
WEIGHT = '.mw_half_w'        # edge float the Half Bevel reads (limit WEIGHT)
FACE_STRENGTH = '__mod_weightednormals_faceweight'   # what a bevel on face strength 'All' writes
MADE = 16384                 # the value of every face that bevel didn't make
VERSION = 1                  # a file with an older build gets it rebuilt in place (ensure_*)
_TAGS = {MARK: 'mw_round_mark_version', GUARD: 'mw_half_guard_version'}
# each group's own build (2026-11-23: MW Round Mark 2 keeps the corner patches; MW Half Guard stays 1 — rebuilt, its
# Angle input came back at its default on every part and the Half Bevel took every edge: ot._upgrade_half_guards)
_VERSIONS = {MARK: 2, GUARD: VERSION}
_EPS = 1.75e-7               # Blender's own margin on the angle test: with nothing skipped, limit ANGLE exactly
KNIFE = math.radians(60.0)   # a corner sharper than this, inside a fill face, is a knife edge (3° on his file)


class _Tree:
    '''A small node-tree writer.'''

    def __init__(self, ng):
        self.ng = ng
        self.n = 0

    def node(self, kind, **props):
        nd = self.ng.nodes.new(kind)
        nd.location = (200 * (self.n % 24), -180 * (self.n // 24))
        self.n += 1
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def put(self, sock, val):
        if isinstance(val, bpy.types.NodeSocket):
            self.ng.links.new(val, sock)
        elif val is not None:
            sock.default_value = val

    def attr(self, name, dtype):
        nd = self.node('GeometryNodeInputNamedAttribute', data_type=dtype)
        nd.inputs['Name'].default_value = name
        return nd.outputs['Attribute'], nd.outputs['Exists']

    def math(self, op, a, b=None):
        nd = self.node('ShaderNodeMath', operation=op)
        self.put(nd.inputs[0], a)
        self.put(nd.inputs[1], b)
        return nd.outputs[0]

    def cmp(self, op, a, b, dtype='FLOAT'):
        nd = self.node('FunctionNodeCompare', data_type=dtype, operation=op)
        ins = [s for s in nd.inputs if s.enabled and s.name in ('A', 'B')]
        self.put(ins[0], a)
        self.put(ins[1], b)
        return nd.outputs['Result']

    def bool(self, op, a, b=None):
        nd = self.node('FunctionNodeBooleanMath', operation=op)
        self.put(nd.inputs[0], a)
        if b is not None:
            self.put(nd.inputs[1], b)
        return nd.outputs[0]

    def num(self, cond):
        '''A bool as 0.0 / 1.0.'''
        nd = self.node('GeometryNodeSwitch', input_type='FLOAT')
        self.put(nd.inputs['Switch'], cond)
        self.put(nd.inputs['False'], 0.0)
        self.put(nd.inputs['True'], 1.0)
        return nd.outputs[0]

    def on(self, value, domain):
        '''A float evaluated on `domain`, read in the caller's (Blender's interpolation: the mean).'''
        nd = self.node('GeometryNodeFieldOnDomain', data_type='FLOAT', domain=domain)
        self.put(nd.inputs['Value'], value)
        return nd.outputs[0]

    def at(self, value, index, dtype, domain):
        nd = self.node('GeometryNodeFieldAtIndex', data_type=dtype, domain=domain)
        self.put(nd.inputs['Value'], value)
        self.put(nd.inputs['Index'], index)
        return nd.outputs[0]

    def vec(self, op, a, b):
        nd = self.node('ShaderNodeVectorMath', operation=op)
        self.put(nd.inputs[0], a)
        self.put(nd.inputs[1], b)
        return nd.outputs['Value'] if op == 'DOT_PRODUCT' else nd.outputs['Vector']

    def store(self, geo, name, value, dtype, domain):
        nd = self.node('GeometryNodeStoreNamedAttribute', data_type=dtype, domain=domain)
        self.put(nd.inputs['Geometry'], geo)
        nd.inputs['Name'].default_value = name
        self.put(nd.inputs['Value'], value)
        return nd.outputs[0]

    def drop(self, geo, name):
        nd = self.node('GeometryNodeRemoveAttribute')
        self.put(nd.inputs['Geometry'], geo)
        nd.inputs['Name'].default_value = name
        return nd.outputs[0]


def _fresh(name, ng=None):
    '''Group `name`, new or (an older build) emptied for a rebuild in place, with Geometry in and out.'''
    if ng is None:
        ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    else:
        ng.nodes.clear()
        ng.interface.clear()
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    return ng


def _io(t):
    t.ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    return t.node('NodeGroupInput'), t.node('NodeGroupOutput')


def _build_mark(ng=None):
    '''MW Round Mark: the faces the bevel right before made (face strength not 16384) join ROUND; the layer goes.'''
    ng = _fresh(MARK, ng)
    t = _Tree(ng)
    gi, go = _io(t)
    fw, fw_in = t.attr(FACE_STRENGTH, 'INT')
    made = t.bool('AND', fw_in, t.cmp('NOT_EQUAL', fw, MADE, dtype='INT'))
    old, old_in = t.attr(ROUND, 'BOOLEAN')
    geo = t.store(gi.outputs[0], ROUND, t.bool('OR', made, t.bool('AND', old, old_in)), 'BOOLEAN', 'FACE')
    # (v2) its corner patches: face strength Weak
    patch = t.bool('AND', fw_in, t.cmp('LESS_THAN', fw, -1000, dtype='INT'))
    oldp, oldp_in = t.attr(ROUND_PATCH, 'BOOLEAN')
    geo = t.store(geo, ROUND_PATCH, t.bool('OR', patch, t.bool('AND', oldp, oldp_in)), 'BOOLEAN', 'FACE')
    t.put(go.inputs[0], t.drop(geo, FACE_STRENGTH))
    ng[_TAGS[MARK]] = _VERSIONS[MARK]
    return ng


def _knife_corners(t, gate, arc, fill, knife):
    '''Corner field: a corner of a fill face whose two edges both pass the Half Bevel's test, one of them an arc
       edge, the face's inside angle there under `knife` — the two edges' offsets meet far away.'''
    eoc = t.node('GeometryNodeEdgesOfCorner')          # this corner (its implicit index)
    e_next, e_prev = eoc.outputs['Next Edge Index'], eoc.outputs['Previous Edge Index']

    def vert(offset):
        oc = t.node('GeometryNodeOffsetCornerInFace')
        oc.inputs['Offset'].default_value = offset
        voc = t.node('GeometryNodeVertexOfCorner')
        t.put(voc.inputs['Corner Index'], oc.outputs['Corner Index'])
        pos = t.node('GeometryNodeInputPosition').outputs[0]
        return t.at(pos, voc.outputs['Vertex Index'], 'FLOAT_VECTOR', 'POINT')
    p0, pn, pp = vert(0), vert(1), vert(-1)
    a = t.vec('SUBTRACT', pp, p0)
    b = t.vec('SUBTRACT', pn, p0)
    nd = t.node('GeometryNodeFieldOnDomain', data_type='FLOAT_VECTOR', domain='FACE')
    t.put(nd.inputs['Value'], t.node('GeometryNodeInputNormal').outputs[0])
    angle = t.math('ARCTAN2', t.vec('DOT_PRODUCT', nd.outputs[0], t.vec('CROSS_PRODUCT', b, a)),
                   t.vec('DOT_PRODUCT', b, a))
    sharp = t.bool('AND', t.cmp('GREATER_EQUAL', angle, 0.0), t.cmp('LESS_THAN', angle, knife))

    def edge_is(field, e):
        return t.cmp('GREATER_THAN', t.at(t.num(field), e, 'FLOAT', 'EDGE'), 0.5)
    in_fill = t.cmp('GREATER_THAN', t.on(t.num(fill), 'FACE'), 0.5)
    both = t.bool('AND', edge_is(gate, e_prev), edge_is(gate, e_next))
    one_arc = t.bool('OR', edge_is(arc, e_prev), edge_is(arc, e_next))
    return t.bool('AND', t.bool('AND', in_fill, sharp), t.bool('AND', both, one_arc))


def _build_guard(ng=None):
    '''MW Half Guard: WEIGHT = the Half Bevel's angle test, but a knife-edge fill face's arc edges and both edges
       of each knife-edge corner (_knife_corners) left out. Inputs Angle (its Half Bevel's angle_limit) and Knife.'''
    ng = _fresh(GUARD, ng)
    for name, val in (('Angle', math.radians(60.0)), ('Knife', KNIFE)):
        s = ng.interface.new_socket(name, in_out='INPUT', socket_type='NodeSocketFloat')
        s.default_value = val
        if hasattr(s, 'subtype'):
            s.subtype = 'ANGLE'
    t = _Tree(ng)
    gi, go = _io(t)
    ea = t.node('GeometryNodeInputMeshEdgeAngle')
    gate = t.cmp('GREATER_THAN', ea.outputs['Unsigned Angle'], t.math('ADD', gi.outputs['Angle'], _EPS))
    concave = t.cmp('LESS_THAN', ea.outputs['Signed Angle'], 0.0)
    r, r_in = t.attr(ROUND, 'BOOLEAN')
    round_ = t.bool('AND', r, r_in)
    on_faces = t.on(t.num(round_), 'FACE')            # an edge: the mean over its faces
    touch = t.cmp('GREATER_THAN', on_faces, 0.0)
    both = t.cmp('GREATER_THAN', on_faces, 0.99)
    arc = t.bool('AND', t.bool('AND', gate, touch), t.bool('AND', concave, t.bool('NOT', both)))
    fill = t.bool('AND', t.cmp('GREATER_THAN', t.on(t.num(arc), 'EDGE'), 0.0), t.bool('NOT', round_))   # a face
    knife = _knife_corners(t, gate, arc, fill, gi.outputs['Knife'])
    at_knife = t.cmp('GREATER_THAN', t.on(t.num(knife), 'CORNER'), 0.0)        # an edge at such a corner
    knifed = t.cmp('GREATER_THAN', t.on(t.num(knife), 'CORNER'), 0.0)          # a face with one
    arc_of_knifed = t.bool('AND', arc, t.cmp('GREATER_THAN', t.on(t.num(knifed), 'FACE'), 0.0))
    take = t.bool('AND', gate, t.bool('NOT', t.bool('OR', at_knife, arc_of_knifed)))
    t.put(go.inputs[0], t.store(gi.outputs[0], WEIGHT, t.num(take), 'FLOAT', 'EDGE'))
    ng[_TAGS[GUARD]] = _VERSIONS[GUARD]
    return ng


def _ensure(name, build):
    tag = _TAGS[name]
    ng = next((g for g in bpy.data.node_groups if g.bl_idname == 'GeometryNodeTree' and tag in g
               and g.library is None), None)
    if ng is not None and ng[tag] == _VERSIONS[name]:
        return ng
    return build(ng)


def ensure_mark():
    '''The MW Round Mark group: found by its version tag, built on first use, rebuilt in place when VERSION moves on.'''
    return _ensure(MARK, _build_mark)


def ensure_guard():
    '''The MW Half Guard group (as ensure_mark).'''
    return _ensure(GUARD, _build_guard)
