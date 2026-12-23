"""MW Clean Corners — Auto Clean's last step, after the planar dissolve (Ryuu, 2026-10-31: "keep Manifold and get
the corner solution from Exact"). Manifold rebuilds a flat face it cut a hole into as two faces joined across
the hole's long side to the FAR corners, and MW Bevel then draws strips of them back to front. This finds each such
flat face (a group of coplanar faces joined by edges between them — the joins — round exactly one hole), and builds
it again as two faces joined from two hole corners (next to each other, or opposite) to each one's CLOSEST outer
corner, as Exact does — when a join of Manifold's leaves a hole corner where MW Bevel folds (see section D). Every
vertex stays where it was (positions copied back bit for bit); a face the rebuild can't do cleanly (several holes, a
join leaving the face, a fill that isn't its outline, the area not matching) or doesn't need to (Manifold's joins
clear of the fold) stays as Manifold made it. Each face is laid out flat in its own frame (one turn, round its own
middle), so where it sits in the mesh doesn't change the result. The new faces' verts are welded to their own old ones
only, and every value the old outline and faces carried (vertex groups, creases, bevel weights, every UV map, colours,
any attribute) is put back from the input: Geometry Nodes can't list a mesh's attributes, so MeshWorks lists them into
the group's slots (slot_values, from ot._set_corner_inputs); one it can't fit or write leaves the mesh as Manifold
made it."""
import math

import bpy

GROUP = 'MW Clean Corners'
KNIFE_TAG = '.mw_knife'          # ot._KNIFE_TAG
KNIFE_SEAM = '.mw_knife_seam'    # ot._KNIFE_SEAM
CONNECTOR = '.mw_connector'      # Bool Anchor's lines, tagged: Apply writes them in (ot._bake_anchor), kept as drawn
CONN_SHARP = '.mw_conn_sharp'    # ot._CONN_SHARP: their own sharp state while MW Clean holds them sharp
RING_MARK = '.mw_ring'           # ot._RING_MARK: on a round array's faces (A, then R, in the cut tool; Q > Array) each
RING_BASE = 1024                 # face's copy, RING_BASE x copies + its copy + 1 — on the pocket's walls after the
                                 # cut: how bridges.py tells a round array's face (its ring rule)
VERSION = 12  # the group's build: a file with an older one gets it rebuilt in place (ensure; 4: Bool Anchor in two passes,
              # 5: in one, 6: faces round several cuts too, 7: every face round cuts by bridges.py, circles from their
              # verts nearest the edges, crossing connectors re-planned, 8: the lines' own sharp state put back after
              # MW Clean held them sharp for the planar dissolve, 9: a look-up in an empty set finds nothing — a part's
              # first face (region 0) kept its Bool Anchor lines, 10: a circle's lines straight out from its middle,
              # at 90 deg to the line across the vert, circle to circle the pair the most nearly so at both ends, a
              # side's line that meets a circle turned to come straight in to its vert; and a vert the rebuild leaves
              # in line on one edge merged out — a boolean's own on a circle's rim, where MW Bevel ran a second rail:
              # _strays_out), 11: Bool Anchor's plan without every vert and line copied once per edge of its face
              # (8 x 8 round holes in one face ran Blender out of memory) — every other cut's outline still tried,
              # on a round cut only the run of verts that can face it, none past a third circle squarely between
              # the two; a line's way and a ray's first edge looked for among the outlines it passes near, a line
              # through the middle of a round cut stopped there at once: the same lines as 10 — and each region's
              # face count looked up by one point of it (bridges._faces_group), 12: a round array's face (its holes all
              # one array's copies, RING_MARK): its holes joined round the ring, each to the next copy, and two of them
              # out to the face's outline (bridges._ring_fields, _pick)
ANCHOR = 'Anchor'   # Bool Anchor (ot._bool_connectors_on): every cut joined to its face by two connectors (bridges.py)
MARGIN = 'Margin'   # how near a corner no connector ends (bridges.py): twice the level's bevel (ot._corner_margin)
_BIG = 1.0e30
_BIGI = 1 << 30

# ── What the rebuilt faces keep: every attribute of the mesh, put back from the input after the weld (it averages each
# value with the new copies' blanks: a vertex group's 1.0 came out 0.5 / 0.333, a crease 0.5, and the new faces had
# 0 in every UV map but the one named — review 2026-10-31 #5, #6). Geometry Nodes can't list a mesh's attributes, so
# MeshWorks lists them (slot_values, from ot._set_corner_inputs) into fixed slots: per domain a name and its type.
# The step writes positions, the material and the flat flag itself, and a point's or edge's true/false mark comes
# through the weld (it keeps any copy's true). ──
# (data type, the type Geometry Nodes reads it as): a slot's Type is the place here + 1, 0 none. Written back as another
# type, an attribute becomes that type (5.2), so each its own. Not here: what Geometry Nodes can't write (custom
# normals, 2D integers, text, 4 floats), and rotations and 4x4 matrices — the weld itself rewrites those on the whole
# mesh as soon as it merges anything (5.2: every quaternion renormalized, every matrix re-composed, untouched ones too)
TYPES = (('FLOAT', 'FLOAT'), ('INT', 'INT'), ('INT8', 'INT'), ('BOOLEAN', 'BOOLEAN'), ('FLOAT_VECTOR', 'FLOAT_VECTOR'),
         ('FLOAT2', 'FLOAT_VECTOR'), ('FLOAT_COLOR', 'FLOAT_COLOR'), ('BYTE_COLOR', 'FLOAT_COLOR'))
SLOTS = (('POINT', 'Point', 8), ('EDGE', 'Edge', 8), ('FACE', 'Face', 4), ('CORNER', 'Corner', 8))
UNLISTED = 'Unlisted'
# Blender's own names for what comes later (an unwrap, the first crease or bevel weight): a slot left over gets one,
# so it is kept before MeshWorks lists the mesh again — never '' for a map that isn't there yet (review #6)
SPARE = {'POINT': (('crease_vert', 'FLOAT'), ('bevel_weight_vert', 'FLOAT')),
         'EDGE': (('crease_edge', 'FLOAT'), ('bevel_weight_edge', 'FLOAT')),
         'CORNER': (('UVMap', 'FLOAT2'), ('UVMap.001', 'FLOAT2'), ('UVMap.002', 'FLOAT2'))}
CUSTOM_NORMAL = 'custom_normal'   # Blender's custom normals (2 x 16 bits a corner): Geometry Nodes can't write them
_OWN = {'position', 'material_index', 'sharp_face'}
_INNER = ('.mwcc_', '.select_', '.hide_', '.uv_', '.pn.', '.vs.', '.es.', '.edge_verts', '.corner_vert', '.corner_edge',
          '.mw_nt_', RING_MARK)   # (RING_MARK: on the walls, which the step never builds again)


def _carried(name, domain, dtype):
    '''Does the step need a slot to keep this attribute? Not its own (positions copied back, the region's material
       and flat flag), not Blender's inner ones (selection, hiding, a UV map's pins, the topology), not a point's or an
       edge's true/false mark (the weld keeps any copy's true, and the copies are blank), not Bool AutoShade's side
       marks (nt._SIDE_KEY: a face the step builds again comes out without one, and the look after an Apply gives it
       its side again — 2026-11-19: in a slot of their own, a mesh with 4 face attributes had 'Unlisted' 1 from its
       first Apply on, every later cut's corners left as Manifold made them).'''
    if name in _OWN or name.startswith(_INNER):
        return False
    return not (dtype == 'BOOLEAN' and domain in ('POINT', 'EDGE'))


def slot_values(attrs):
    '''The group's attribute inputs, {input name: value}, for a mesh bringing these attributes into the step:
       (name, domain, data type) each, a vertex group as (name, 'POINT', 'FLOAT'). Each one the step must keep takes a
       slot of its domain, in name order; the slots left over take Blender's own later names (SPARE). 'Unlisted'
       counts what got none — past its domain's slots, a type it can't keep (TYPES: custom normals, 2D integers,
       text, 4 floats, rotations, matrices), one name brought in twice as different types — and above 0 the step
       leaves every face as Manifold made it: it can't put back what it can't read.'''
    kinds = {}
    for name, domain, dtype in attrs:
        kinds.setdefault(name, set()).add((domain, dtype))
    codes = {t[0]: i + 1 for i, t in enumerate(TYPES)}
    per = {d: [] for d, _l, _n in SLOTS}
    unlisted = 0
    for name in sorted(kinds):
        if len(kinds[name]) > 1:   # (the target's and a cutter's, not alike: which one reaches the step?)
            unlisted += 1
            continue
        domain, dtype = next(iter(kinds[name]))
        if not _carried(name, domain, dtype):
            continue
        if domain not in per or dtype not in codes:
            unlisted += 1
            continue
        per[domain].append((name, dtype))
    out = {}
    for domain, label, n in SLOTS:
        got = per[domain]
        if len(got) > n:
            unlisted += len(got) - n
            got = got[:n]
        got = got + [sp for sp in SPARE.get(domain, ()) if sp[0] not in kinds][:n - len(got)]
        for i in range(n):
            name, dtype = got[i] if i < len(got) else ('', None)
            out[F'{label} {i + 1}'] = name
            out[F'{label} {i + 1} Type'] = codes[dtype] if dtype else 0
    out[UNLISTED] = unlisted
    return out


class _T:
    '''A small node-tree writer: nodes in a row, links by socket.'''

    def __init__(self, ng):
        self.ng = ng
        self.n = 0

    def node(self, kind, **props):
        nd = self.ng.nodes.new(kind)
        nd.location = (200 * (self.n % 40), -200 * (self.n // 40))
        self.n += 1
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def put(self, sock, val):
        if val is None:
            return
        if isinstance(val, bpy.types.NodeSocket):
            self.ng.links.new(val, sock)
        else:
            sock.default_value = val

    # ── fields ──
    def index(self):
        return self.node('GeometryNodeInputIndex').outputs[0]

    def position(self):
        return self.node('GeometryNodeInputPosition').outputs[0]

    def attr(self, name, dtype):
        nd = self.node('GeometryNodeInputNamedAttribute', data_type=dtype)
        nd.inputs['Name'].default_value = name
        return nd.outputs['Attribute']

    def math(self, op, a, b=None, c=None):
        nd = self.node('ShaderNodeMath', operation=op)
        for i, v in enumerate((a, b, c)):
            self.put(nd.inputs[i], v)
        return nd.outputs[0]

    def imath(self, op, a, b=None, c=None):
        nd = self.node('FunctionNodeIntegerMath', operation=op)
        for i, v in enumerate((a, b, c)):
            self.put(nd.inputs[i], v)
        return nd.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        nd = self.node('ShaderNodeVectorMath', operation=op)
        self.put(nd.inputs[0], a)
        self.put(nd.inputs[1], b)
        if scale is not None:
            self.put(nd.inputs['Scale'], scale)
        return nd.outputs['Value'] if op in ('DOT_PRODUCT', 'DISTANCE', 'LENGTH') else nd.outputs['Vector']

    def cmp(self, op, a, b, dtype='FLOAT', eps=0.0):
        nd = self.node('FunctionNodeCompare', data_type=dtype, operation=op)
        ins = [s_ for s_ in nd.inputs if s_.enabled and s_.name in ('A', 'B')]
        self.put(ins[0], a)
        self.put(ins[1], b)
        if 'Epsilon' in nd.inputs:
            nd.inputs['Epsilon'].default_value = eps
        return nd.outputs['Result']

    def b_and(self, *xs):
        out = xs[0]
        for x in xs[1:]:
            nd = self.node('FunctionNodeBooleanMath', operation='AND')
            self.put(nd.inputs[0], out)
            self.put(nd.inputs[1], x)
            out = nd.outputs[0]
        return out

    def b_or(self, a, b):
        nd = self.node('FunctionNodeBooleanMath', operation='OR')
        self.put(nd.inputs[0], a)
        self.put(nd.inputs[1], b)
        return nd.outputs[0]

    def b_not(self, a):
        nd = self.node('FunctionNodeBooleanMath', operation='NOT')
        self.put(nd.inputs[0], a)
        return nd.outputs[0]

    def switch(self, kind, cond, f, t):
        nd = self.node('GeometryNodeSwitch', input_type=kind)
        self.put(nd.inputs['Switch'], cond)
        self.put(nd.inputs['False'], f)
        self.put(nd.inputs['True'], t)
        return nd.outputs[0]

    def at(self, value, index, dtype, domain):
        nd = self.node('GeometryNodeFieldAtIndex', data_type=dtype, domain=domain)
        self.put(nd.inputs['Value'], value)
        self.put(nd.inputs['Index'], index)
        return nd.outputs[0]

    def on(self, value, dtype, domain):
        nd = self.node('GeometryNodeFieldOnDomain', data_type=dtype, domain=domain)
        self.put(nd.inputs['Value'], value)
        return nd.outputs[0]

    def acc(self, value, group, dtype, domain, out='Total'):
        nd = self.node('GeometryNodeAccumulateField', data_type=dtype, domain=domain)
        self.put(nd.inputs['Value'], value)
        self.put(nd.inputs['Group ID'], group)
        return nd.outputs[out]

    def minmax(self, value, group, dtype, domain, out='Min'):
        nd = self.node('GeometryNodeFieldMinAndMax', data_type=dtype, domain=domain)
        self.put(nd.inputs['Value'], value)
        self.put(nd.inputs['Group ID'], group)
        return nd.outputs[out]

    def mean(self, value, group, dtype, domain):
        nd = self.node('GeometryNodeFieldAverage', data_type=dtype, domain=domain)
        self.put(nd.inputs['Value'], value)
        self.put(nd.inputs['Group ID'], group)
        return nd.outputs['Mean']

    def sample(self, geo, value, index, dtype, domain):
        nd = self.node('GeometryNodeSampleIndex', data_type=dtype, domain=domain)
        self.put(nd.inputs['Geometry'], geo)
        self.put(nd.inputs['Value'], value)
        self.put(nd.inputs['Index'], index)
        return nd.outputs[0]

    def nearest(self, geo, pos):
        nd = self.node('GeometryNodeSampleNearest', domain='POINT')
        self.put(nd.inputs['Geometry'], geo)
        self.put(nd.inputs['Sample Position'], pos)
        return nd.outputs['Index']

    def xyz(self, x=0.0, y=0.0, z=0.0):
        nd = self.node('ShaderNodeCombineXYZ')
        for i, v in enumerate((x, y, z)):
            self.put(nd.inputs[i], v)
        return nd.outputs[0]

    def sep(self, v):
        nd = self.node('ShaderNodeSeparateXYZ')
        self.put(nd.inputs[0], v)
        return nd.outputs

    # whole-number keys: an index (or a pair) as a point no other one has, every coordinate a whole number float32
    # holds exactly — a merge or a closest-point search then finds just its own
    def key3(self, i):
        '''Index i (< 2^31) as (i mod 4096, i / 4096 mod 4096, i / 4096^2): each coordinate under 4096, where a
           float step is far below 0.5, so the merge's average of a vert's copies rounds back to i (unkey3).'''
        return self.xyz(self.imath('FLOORED_MODULO', i, 4096),
                        self.imath('FLOORED_MODULO', self.imath('DIVIDE_FLOOR', i, 4096), 4096),
                        self.imath('DIVIDE_FLOOR', i, 16777216))

    def unkey3(self, p):
        '''The index a key3 point stands for (each coordinate rounded first: a float linked to an int is cut).'''
        c = self.sep(p)
        r = [self.math('ROUND', c[k]) for k in range(3)]
        return self.imath('ADD', self.imath('ADD', r[0], self.imath('MULTIPLY', r[1], 4096)),
                          self.imath('MULTIPLY', r[2], 16777216))

    def key2(self, a, b):
        '''Two indices (each < 2^31) as (a mod 2^21, b mod 2^21, a / 2^21 x 1024 + b / 2^21).'''
        return self.xyz(self.imath('FLOORED_MODULO', a, 2097152), self.imath('FLOORED_MODULO', b, 2097152),
                        self.imath('ADD', self.imath('MULTIPLY', self.imath('DIVIDE_FLOOR', a, 2097152), 1024),
                                   self.imath('DIVIDE_FLOOR', b, 2097152)))

    # ── geometry ──
    def store(self, geo, name, value, dtype, domain, sel=None):
        nd = self.node('GeometryNodeStoreNamedAttribute', data_type=dtype, domain=domain)
        self.put(nd.inputs['Geometry'], geo)
        self.put(nd.inputs['Selection'], sel)
        nd.inputs['Name'].default_value = name
        self.put(nd.inputs['Value'], value)
        return nd.outputs[0]

    def geo(self, kind, geo, sel=None, **props):
        nd = self.node(kind, **props)
        self.put(nd.inputs[0], geo)
        if sel is not None:
            self.put(nd.inputs['Selection'], sel)
        return nd


def _new_group():
    return bpy.data.node_groups.new(GROUP, 'GeometryNodeTree')


_STRAY_COS = math.cos(math.radians(0.05))   # ot._CLEAN_ANGLE, MW Clean Planar's: a vert bending its edge less is in line
# an edge's values both edges of a vert in line must share before it goes (the merged edge keeps only one's)
_STRAY_ALIKE = (('sharp_edge', 'BOOLEAN'), ('uv_seam', 'BOOLEAN'), ('crease_edge', 'FLOAT'),
                ('bevel_weight_edge', 'FLOAT'), ('.mw_cutter_bevel', 'FLOAT'), (CONNECTOR, 'BOOLEAN'),
                (CONN_SHARP, 'BOOLEAN'))


def _strays_out(T, geo):
    '''geo with every vert that is only a point in line on one edge gone: two edges and two faces, its edges in one
       line (within 0.05 deg, as MW Clean Planar takes them) and alike (_STRAY_ALIKE), neither a Knife line's — moved
       onto its nearer neighbour that is no such vert (none moves when both are) and merged there: the shape doesn't
       change. The booleans leave one on a circle's rim where their own triangle line met it; MW Clean Planar, before
       this step, keeps it while that line is on it, the rebuild here takes the line, and MW Bevel ran a second rail
       from the vert left — Ryuu's double edge (2026-11-04: "going not from a vert, but ... from a middle between two
       verts"; Apply's Clean Mesh took it: "the line is gone").'''
    A = T.attr
    me = T.index()
    vn = T.node('GeometryNodeInputMeshVertexNeighbors')
    ev = T.node('GeometryNodeInputMeshEdgeVertices')
    v1, v2 = ev.outputs['Vertex Index 1'], ev.outputs['Vertex Index 2']

    def edge_k(k):
        nd = T.node('GeometryNodeEdgesOfVertex')
        nd.inputs['Sort Index'].default_value = k
        return nd.outputs['Edge Index']

    def other(e):
        a = T.at(v1, e, 'INT', 'EDGE')
        return T.switch('INT', T.cmp('EQUAL', a, me, 'INT'), a, T.at(v2, e, 'INT', 'EDGE'))
    ea, eb = edge_k(0), edge_k(1)
    oa, ob = other(ea), other(eb)
    pos = T.position()
    da = T.vmath('SUBTRACT', T.at(pos, oa, 'FLOAT_VECTOR', 'POINT'), pos)
    db = T.vmath('SUBTRACT', T.at(pos, ob, 'FLOAT_VECTOR', 'POINT'), pos)

    def same(nm, dt):
        a, b = T.at(A(nm, dt), ea, dt, 'EDGE'), T.at(A(nm, dt), eb, dt, 'EDGE')
        if dt == 'BOOLEAN':
            nd = T.node('FunctionNodeBooleanMath', operation='XNOR')
            T.put(nd.inputs[0], a)
            T.put(nd.inputs[1], b)
            return nd.outputs[0]
        return T.cmp('EQUAL', a, b, 'FLOAT', eps=1e-6)
    knife = T.b_or(T.at(A(KNIFE_TAG, 'BOOLEAN'), ea, 'BOOLEAN', 'EDGE'), T.at(A(KNIFE_TAG, 'BOOLEAN'), eb, 'BOOLEAN', 'EDGE'))
    cand = T.b_and(T.cmp('EQUAL', vn.outputs['Vertex Count'], 2, 'INT'), T.cmp('EQUAL', vn.outputs['Face Count'], 2, 'INT'),
                   T.cmp('LESS_EQUAL', T.vmath('DOT_PRODUCT', T.vmath('NORMALIZE', da), T.vmath('NORMALIZE', db)),
                         -_STRAY_COS),
                   T.b_not(knife), T.b_not(A(KNIFE_SEAM, 'BOOLEAN')), *[same(nm, dt) for nm, dt in _STRAY_ALIKE])
    G = T.store(geo, '.mwcc_sc', cand, 'BOOLEAN', 'POINT')
    sa = T.at(A('.mwcc_sc', 'BOOLEAN'), oa, 'BOOLEAN', 'POINT')
    sb = T.at(A('.mwcc_sc', 'BOOLEAN'), ob, 'BOOLEAN', 'POINT')
    to_b = T.b_or(sa, T.b_and(T.b_not(sb), T.cmp('LESS_THAN', T.vmath('LENGTH', db), T.vmath('LENGTH', da))))
    G = T.store(G, '.mwcc_sg', T.switch('INT', to_b, oa, ob), 'INT', 'POINT')
    G = T.store(G, '.mwcc_sv', T.b_and(A('.mwcc_sc', 'BOOLEAN'), T.b_not(T.b_and(sa, sb))), 'BOOLEAN', 'POINT')
    go, tg = A('.mwcc_sv', 'BOOLEAN'), A('.mwcc_sg', 'INT')
    # (the edge each goes along, its two ends the merge's only ones: nothing else there merges, a Mirror's open seam
    # never)
    along = T.b_or(T.b_and(T.at(go, v1, 'BOOLEAN', 'POINT'), T.cmp('EQUAL', T.at(tg, v1, 'INT', 'POINT'), v2, 'INT')),
                   T.b_and(T.at(go, v2, 'BOOLEAN', 'POINT'), T.cmp('EQUAL', T.at(tg, v2, 'INT', 'POINT'), v1, 'INT')))
    G = T.store(G, '.mwcc_se', along, 'BOOLEAN', 'EDGE')
    sp = T.node('GeometryNodeSetPosition')
    T.put(sp.inputs['Geometry'], G)
    T.put(sp.inputs['Selection'], go)
    T.put(sp.inputs['Position'], T.at(T.position(), tg, 'FLOAT_VECTOR', 'POINT'))
    mbd = T.node('GeometryNodeMergeByDistance')
    T.put(mbd.inputs['Geometry'], sp.outputs[0])
    T.put(mbd.inputs['Selection'], T.cmp('GREATER_THAN', T.on(T.switch('FLOAT', A('.mwcc_se', 'BOOLEAN'), 0.0, 1.0),
                                                              'FLOAT', 'POINT'), 0.0))
    mbd.inputs['Mode'].default_value = 'Connected'
    mbd.inputs['Distance'].default_value = 1e-9   # (on its neighbour bit for bit: only those edges are this short)
    return mbd.outputs[0]


def _slot_sockets(s, parent=None, unlisted=True, domains=None):
    '''The attribute slots (slot_values' names; `domains`' only, when given): a name and its type each, defaults as
       for a mesh nothing was listed from (Blender's own later names).'''
    vals = slot_values(())
    if unlisted:
        u = s.new_socket(UNLISTED, in_out='INPUT', socket_type='NodeSocketInt', parent=parent)
        u.default_value = 0
        u.description = ('Attributes MeshWorks found no slot for, or the step cannot write: above 0, every face '
                         'stays as Manifold made it')
    for _d, label, n in SLOTS:
        if domains is not None and _d not in domains:
            continue
        for i in range(n):
            nm = s.new_socket(F'{label} {i + 1}', in_out='INPUT', socket_type='NodeSocketString', parent=parent)
            nm.default_value = vals[nm.name]
            nm.description = 'An attribute the rebuilt faces keep (MeshWorks sets this)'
            ty = s.new_socket(F'{label} {i + 1} Type', in_out='INPUT', socket_type='NodeSocketInt', parent=parent)
            ty.default_value = vals[ty.name]
            ty.min_value, ty.max_value = 0, len(TYPES)
            ty.description = 'Its data type (MeshWorks sets this; 0: none)'


def _sockets(ng):
    '''Geometry in / out, and in a closed panel the attribute slots MeshWorks fills (slot_values). Built fresh each
       time: an older build's inputs (its one UV Map) go, and the new ones get new identifiers (5.2 never hands one
       out twice), so no old value lands in a slot.'''
    s = ng.interface
    s.clear()
    s.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    s.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    an = s.new_socket(ANCHOR, in_out='INPUT', socket_type='NodeSocketBool')
    an.default_value = True
    an.description = ("Bool Anchor: each cut joined to its flat face by two straight connectors from two opposite "
                      "sides (a circle's straight out from one of its verts), never from a corner (MeshWorks sets this)")
    mg = s.new_socket(MARGIN, in_out='INPUT', socket_type='NodeSocketFloat')
    mg.default_value = 0.05
    mg.min_value = 0.0
    mg.description = ("Bool Anchor on a face round several cuts: how near a corner no connector starts or ends "
                      "(MeshWorks sets this: twice the bevel)")
    _slot_sockets(s, s.new_panel('Attributes', default_closed=True))


def _sub(tag):
    '''A new helper group of the step's (named with a dot first: Blender's lists leave it out; tagged), one per build:
       found and filled again in place, a second build (an appended part's older group) cut every link the first
       group had into it, and its output came out empty.'''
    ng = bpy.data.node_groups.new(F'.{GROUP} {tag}', 'GeometryNodeTree')
    ng['mw_corners_sub'] = tag
    return ng


def _subs_of(ng, found=None):
    '''The helper groups ng's nodes use, theirs too.'''
    found = set() if found is None else found
    for nd in ng.nodes:
        sub_ = getattr(nd, 'node_tree', None) if nd.bl_idname == 'GeometryNodeGroup' else None
        if sub_ is not None and 'mw_corners_sub' in sub_ and sub_ not in found:
            found.add(sub_)
            _subs_of(sub_, found)
    return found


_CARRY = {}   # this build's carry groups, one a domain (build() starts it empty): every helper group's slots go through it


def _carry_group(domain):
    '''One attribute put back on the selected elements of `domain`, each from Source's element at Index: by its slot's
       name and type (TYPES: read as Geometry Nodes reads it, written back as the type it is). A slot with no name, a
       name Source hasn't got (written, it would be made) or a type out of range: the geometry as it came, nothing
       asked past the name. Built once a build (anchors' faces carry the same slots as sections F / H: a copy each left
       four groups twice over in the shipped file).'''
    got = _CARRY.get(domain)
    try:
        if got is not None and got.name:   # (a removed group's reference raises)
            return got
    except ReferenceError:
        pass
    ng = _CARRY[domain] = _sub(F'carry {domain.lower()}')
    s = ng.interface
    for nm, kind in (('Geometry', 'Geometry'), ('Source', 'Geometry'), ('Name', 'String'), ('Type', 'Int'),
                     ('Index', 'Int'), ('Selection', 'Bool')):
        s.new_socket(nm, in_out='INPUT', socket_type=F'NodeSocket{kind}')
    s.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = _T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    src, name, kind = gin.outputs['Source'], gin.outputs['Name'], gin.outputs['Type']
    probe = T.node('GeometryNodeInputNamedAttribute', data_type='FLOAT')
    T.put(probe.inputs['Name'], name)
    ok = T.b_and(T.sample(src, probe.outputs['Exists'], 0, 'BOOLEAN', domain),
                 T.cmp('GREATER_EQUAL', kind, 1, 'INT'), T.cmp('LESS_EQUAL', kind, len(TYPES), 'INT'))
    # one branch per type, only the slot's evaluated (0: the geometry as it came)
    sw = T.node('GeometryNodeIndexSwitch', data_type='GEOMETRY')
    while len(sw.index_switch_items) < len(TYPES) + 1:
        sw.index_switch_items.new()
    T.put(sw.inputs['Index'], T.switch('INT', T.cmp('EQUAL', name, '', 'STRING'), T.switch('INT', ok, 0, kind), 0))
    T.put(sw.inputs[1], gin.outputs['Geometry'])
    reads = {}
    for code, (dtype, rtype) in enumerate(TYPES, 1):
        if rtype not in reads:
            na = T.node('GeometryNodeInputNamedAttribute', data_type=rtype)
            T.put(na.inputs['Name'], name)
            reads[rtype] = T.sample(src, na.outputs['Attribute'], gin.outputs['Index'], rtype, domain)
        st = T.node('GeometryNodeStoreNamedAttribute', data_type=dtype, domain=domain)
        T.put(st.inputs['Geometry'], gin.outputs['Geometry'])
        T.put(st.inputs['Selection'], gin.outputs['Selection'])
        T.put(st.inputs['Name'], name)
        T.put(st.inputs['Value'], reads[rtype])
        T.put(sw.inputs[code + 1], st.outputs[0])
    T.put(gout.inputs[0], sw.outputs[0])
    return ng


def _look(T, K, key):
    '''At `key`, the index + 1 of K's point there (0: no point of K is exactly there). An empty K has none: Sample
       Index reads every value there as 0, so its "position" (0, 0, 0) matched the key (0, 0, 0) — region 0's, index
       0's — and a part's first face lost all its Bool Anchor lines (bridges.py's twin-end check: Ryuu, 2026-11-03,
       a cube's -X face, "sometimes it ... stops working and starts creating these weird connections").'''
    near = T.nearest(K, key)
    there = T.b_and(T.cmp('GREATER_THAN', T.sample(K, T.imath('ADD', T.index(), 1), near, 'INT', 'POINT'), 0, 'INT'),
                    T.cmp('EQUAL', T.sample(K, T.position(), near, 'FLOAT_VECTOR', 'POINT'), key, 'VECTOR'))
    return T.switch('INT', there, 0, T.imath('ADD', near, 1))


def _slot_nodes(T, gin, geo, domains, how):
    '''Each slot of `domains` in turn on geo: its carry group (not entered for a slot with no name), with (Source,
       Index, Selection) from how[domain].'''
    for domain, label, n in SLOTS:
        if domain not in domains:
            continue
        sub_ = _carry_group(domain)
        src, index, select = how[domain]
        for i in range(n):
            nd = T.node('GeometryNodeGroup')
            nd.node_tree = sub_
            T.put(nd.inputs['Geometry'], geo)
            T.put(nd.inputs['Source'], src)
            T.put(nd.inputs['Name'], gin.outputs[F'{label} {i + 1}'])
            T.put(nd.inputs['Type'], gin.outputs[F'{label} {i + 1} Type'])
            T.put(nd.inputs['Index'], index)
            T.put(nd.inputs['Selection'], select)
            # (a slot with no name never enters its group: 28 calls of it cost 0.7 ms a step on a 12-face mesh)
            geo = T.switch('GEOMETRY', T.cmp('EQUAL', gin.outputs[F'{label} {i + 1}'], '', 'STRING'), nd.outputs[0], geo)
    return geo


def _faces_group():
    '''The new faces' face and corner values, on the fill itself before the join (all of it is new, and it is small):
       a new face's corner from its region's old corner at the same vert, a new face from the old face of its first
       corner's — looked up in the region's old faces (Region: the input's own values, separated), keyed by vert and
       region. On the whole welded mesh this was two more passes over it: 6 ms more on 400 parts + a 100k sphere.'''
    ng = _sub('carry faces')
    s = ng.interface
    for nm in ('Geometry', 'Region'):
        s.new_socket(nm, in_out='INPUT', socket_type='NodeSocketGeometry')
    _slot_sockets(s, unlisted=False, domains=('FACE', 'CORNER'))
    s.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = _T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    F, S = gin.outputs['Geometry'], gin.outputs['Region']
    ovi = T.attr('.mwcc_ovi', 'INT')
    # the old corners, a point each (point i = corner i) at (its vert's index in the input, its region)
    vc = T.node('GeometryNodeVertexOfCorner')
    T.put(vc.inputs['Corner Index'], T.index())
    fc = T.node('GeometryNodeFaceOfCorner')
    T.put(fc.inputs['Corner Index'], T.index())
    ck = T.node('GeometryNodeMeshToPoints', mode='CORNERS')
    T.put(ck.inputs['Mesh'], S)
    T.put(ck.inputs['Position'], T.key2(T.at(ovi, vc.outputs['Vertex Index'], 'INT', 'POINT'),
                                        T.at(T.attr('.mwcc_g', 'INT'), fc.outputs['Face Index'], 'INT', 'FACE')))
    vc2 = T.node('GeometryNodeVertexOfCorner')
    T.put(vc2.inputs['Corner Index'], T.index())
    F = T.store(F, '.mwcc_rc', _look(T, ck.outputs[0], T.key2(T.at(ovi, vc2.outputs['Vertex Index'], 'INT', 'POINT'),
                                                             T.on(T.attr('.mwcc_fg', 'INT'), 'INT', 'CORNER'))),
                'INT', 'CORNER')
    rc_ = T.attr('.mwcc_rc', 'INT')
    cof = T.node('GeometryNodeCornersOfFace')
    T.put(cof.inputs['Face Index'], T.index())
    cof.inputs['Sort Index'].default_value = 0
    first = T.at(rc_, cof.outputs['Corner Index'], 'INT', 'CORNER')   # its first corner's old corner + 1
    foc = T.node('GeometryNodeFaceOfCorner')
    T.put(foc.inputs['Corner Index'], T.index())
    how = {'FACE': (S, T.sample(S, foc.outputs['Face Index'], T.imath('SUBTRACT', first, 1), 'INT', 'CORNER'),
                    T.cmp('GREATER_THAN', first, 0, 'INT')),
           'CORNER': (S, T.imath('SUBTRACT', rc_, 1), T.cmp('GREATER_THAN', rc_, 0, 'INT'))}
    T.put(gout.inputs[0], _slot_nodes(T, gin, F, ('FACE', 'CORNER'), how))
    return ng


def _welded_group():
    '''The welded verts' and edges' values, after the weld: a vert from its own old vert (by its index in the input), an
       edge between two welded verts from the region's old edge between the same two (none: a new join). The edge
       search is a pass over the whole mesh, so it runs only when an edge slot names an attribute the input has.'''
    ng = _sub('carry welded')
    s = ng.interface
    for nm in ('Geometry', 'Source', 'Region'):
        s.new_socket(nm, in_out='INPUT', socket_type='NodeSocketGeometry')
    _slot_sockets(s, unlisted=False, domains=('POINT', 'EDGE'))
    s.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    T = _T(ng)
    gin, gout = T.node('NodeGroupInput'), T.node('NodeGroupOutput')
    R, src, S = gin.outputs['Geometry'], gin.outputs['Source'], gin.outputs['Region']
    ovi, ovr = T.attr('.mwcc_ovi', 'INT'), T.attr('.mwcc_ovr', 'INT')

    def pair(a, b):
        return T.key2(T.imath('MINIMUM', a, b), T.imath('MAXIMUM', a, b))
    # the region's old edges, a point each (point i = edge i) at its two verts' indices in the input
    ev = T.node('GeometryNodeInputMeshEdgeVertices')
    ek = T.node('GeometryNodeMeshToPoints', mode='EDGES')
    T.put(ek.inputs['Mesh'], S)
    T.put(ek.inputs['Position'], pair(T.at(ovi, ev.outputs['Vertex Index 1'], 'INT', 'POINT'),
                                      T.at(ovi, ev.outputs['Vertex Index 2'], 'INT', 'POINT')))
    welded = T.b_or(T.attr('.mwcc_new', 'BOOLEAN'), T.attr('.mwcc_vrb', 'BOOLEAN'))
    ev2 = T.node('GeometryNodeInputMeshEdgeVertices')
    r1, r2 = ev2.outputs['Vertex Index 1'], ev2.outputs['Vertex Index 2']
    R_e = T.store(R, '.mwcc_re', _look(T, ek.outputs[0], pair(T.at(ovr, r1, 'INT', 'POINT'),
                                                            T.at(ovr, r2, 'INT', 'POINT'))),
                  'INT', 'EDGE', sel=T.b_and(T.at(welded, r1, 'BOOLEAN', 'POINT'), T.at(welded, r2, 'BOOLEAN', 'POINT')))
    used = None
    for _d, label, n in SLOTS:
        if _d != 'EDGE':
            continue
        for i in range(n):
            nm = gin.outputs[F'{label} {i + 1}']
            probe = T.node('GeometryNodeInputNamedAttribute', data_type='FLOAT')
            T.put(probe.inputs['Name'], nm)
            u = T.switch('BOOLEAN', T.cmp('EQUAL', nm, '', 'STRING'),
                         T.sample(S, probe.outputs['Exists'], 0, 'BOOLEAN', 'EDGE'), False)
            used = u if used is None else T.b_or(used, u)
    R = T.switch('GEOMETRY', used, R, R_e)
    re_ = T.attr('.mwcc_re', 'INT')
    how = {'POINT': (src, ovr, welded),
           'EDGE': (S, T.imath('SUBTRACT', re_, 1), T.cmp('GREATER_THAN', re_, 0, 'INT'))}
    T.put(gout.inputs[0], _slot_nodes(T, gin, R, ('POINT', 'EDGE'), how))
    return ng


def build(ng=None):
    '''The MW Clean Corners group: built fresh (into ng's place when given).'''
    if ng is None:
        ng = _new_group()
    old = _subs_of(ng)   # (its last build's helper groups: gone below once nothing uses them)
    _CARRY.clear()
    _sockets(ng)
    ng.nodes.clear()
    T = _T(ng)
    gin = T.node('NodeGroupInput')
    gout = T.node('NodeGroupOutput')
    # the mesh alone: instances, curves and the rest go round the step and back in at the end (an instanced copy
    # fell onto the mesh, an instances-only input to the origin — review 2026-10-31 #15)
    parts = T.node('GeometryNodeSeparateComponents')
    T.put(parts.inputs[0], gin.outputs[0])
    M0 = parts.outputs['Mesh']
    # section H's carries, made first: a link costs more the bigger the tree is (5.2: 2.9 ms each at 560 nodes, 0.1 ms
    # in a small one), and they take every slot's two
    carry_f, carry = T.node('GeometryNodeGroup'), T.node('GeometryNodeGroup')
    carry_f.node_tree, carry.node_tree = _faces_group(), _welded_group()
    for d_, label, n in SLOTS:
        for i in range(n):
            for nm in (F'{label} {i + 1}', F'{label} {i + 1} Type'):
                T.put((carry_f if d_ in ('FACE', 'CORNER') else carry).inputs[nm], gin.outputs[nm])

    def curve_fields():
        cop = T.node('GeometryNodeCurveOfPoint')
        T.put(cop.inputs['Point Index'], T.index())
        return cop.outputs['Curve Index'], cop.outputs['Index in Curve']

    def outlines(M, multi=False):
        '''Sections A-D's layout on mesh M: (M with its marks, the joined faces, their outlines laid flat, the
           layout's turn back, each edge's first face). multi: the faces round several holes too (pass 1's Bool
           Anchor, bridges.py), their outlines marked .mwcc_mh.'''
        # ── A. the joins: an edge between two coplanar faces of one material (not a Knife Lock line) ──
        idx = T.index()
        c0 = T.node('GeometryNodeCornersOfEdge')
        T.put(c0.inputs['Edge Index'], idx)
        c0.inputs['Sort Index'].default_value = 0
        c1 = T.node('GeometryNodeCornersOfEdge')
        T.put(c1.inputs['Edge Index'], idx)
        c1.inputs['Sort Index'].default_value = 1
        f0n = T.node('GeometryNodeFaceOfCorner')
        T.put(f0n.inputs['Corner Index'], c0.outputs['Corner Index'])
        f1n = T.node('GeometryNodeFaceOfCorner')
        T.put(f1n.inputs['Corner Index'], c1.outputs['Corner Index'])
        f0, f1 = f0n.outputs['Face Index'], f1n.outputs['Face Index']
        mat = T.attr('material_index', 'INT')
        same_mat = T.cmp('EQUAL', T.at(mat, f0, 'INT', 'FACE'), T.at(mat, f1, 'INT', 'FACE'), 'INT')
        flat = T.cmp('LESS_THAN', T.node('GeometryNodeInputMeshEdgeAngle').outputs['Unsigned Angle'], 1e-5)
        two = T.cmp('EQUAL', T.node('GeometryNodeInputMeshEdgeNeighbors').outputs['Face Count'], 2, 'INT')
        kept = T.b_or(T.b_or(T.attr('sharp_edge', 'BOOLEAN'), T.attr('uv_seam', 'BOOLEAN')),
                      T.b_or(T.b_or(T.attr(KNIFE_TAG, 'BOOLEAN'), T.attr(KNIFE_SEAM, 'BOOLEAN')),
                             T.attr(CONNECTOR, 'BOOLEAN')))
        join = T.b_and(flat, two, same_mat, T.b_not(kept))
        M = T.store(M, '.mwcc_b', join, 'BOOLEAN', 'EDGE')
        grp = T.node('GeometryNodeEdgesToFaceGroups')
        T.put(grp.inputs['Boundary Edges'], T.b_not(T.attr('.mwcc_b', 'BOOLEAN')))
        M = T.store(M, '.mwcc_g', grp.outputs['Face Group ID'], 'INT', 'FACE')
        g_face = T.attr('.mwcc_g', 'INT')
        gsize = T.acc(1, g_face, 'INT', 'FACE')
        # Only Manifold's own split of a face round one hole: two faces, two joins. A bigger group is the user's (the
        # edges kept on a flat face with MW Clean Planar hidden), and one with a join marked (seam, sharp, knife,
        # connector) keeps it — rebuilt, the grid went and the mark stayed as a loose edge (review 2026-10-31 #10)
        jedge = T.on(T.switch('FLOAT', T.attr('.mwcc_b', 'BOOLEAN'), 0.0, 1.0), 'FLOAT', 'EDGE')   # 1 on a join, per edge
        fjoin = T.math('MULTIPLY', T.on(jedge, 'FLOAT', 'FACE'),   # the face's edges' mean, times its edge count
                       T.node('GeometryNodeInputMeshFaceNeighbors').outputs['Vertex Count'])
        gjoin = T.acc(fjoin, g_face, 'FLOAT', 'FACE')   # each join counted from both its faces
        one = T.b_and(T.cmp('EQUAL', gsize, 2, 'INT'), T.cmp('EQUAL', gjoin, 4.0, 'FLOAT', eps=0.25))
        if multi:
            # Bool Anchor's faces round several holes (bridges.py): as many holes as joins - faces + 1 when no vert is
            # inside the face (section C checks it against the outlines found)
            M = T.store(M, '.mwcc_he', T.math('ADD', T.math('SUBTRACT', T.math('MULTIPLY', gjoin, 0.5), gsize), 1.0),
                        'FLOAT', 'FACE')
            one = T.b_or(one, T.cmp('GREATER_THAN', T.attr('.mwcc_he', 'FLOAT'), 1.5))
        M = T.store(M, '.mwcc_r', one, 'BOOLEAN', 'FACE')
        M = T.store(M, '.mwcc_n', T.node('GeometryNodeInputNormal').outputs['Normal'], 'FLOAT_VECTOR', 'FACE')
        M = T.store(M, '.mwcc_ovi', T.index(), 'INT', 'POINT')
        M = T.store(M, '.mwcc_p', T.position(), 'FLOAT_VECTOR', 'POINT')
        if multi:
            # a round array's copy (RING_MARK, on the pocket's walls): each vert the highest its faces carry, 0 off a
            # ring (bridges._ring_fields)
            voc = T.node('GeometryNodeVertexOfCorner')
            T.put(voc.inputs['Corner Index'], T.index())
            M = T.store(M, '.mwcc_rg', T.minmax(T.attr(RING_MARK, 'INT'), voc.outputs['Vertex Index'], 'INT', 'CORNER',
                                                'Max'), 'INT', 'POINT')

        # ── B. the joined faces alone, each group with verts of its own; their outlines as curves ──
        S = S_old = T.geo('GeometryNodeSeparateGeometry', M, T.attr('.mwcc_r', 'BOOLEAN'), domain='FACE').outputs['Selection']
        gA = T.at(T.attr('.mwcc_g', 'INT'), f0, 'INT', 'FACE')
        gB = T.at(T.attr('.mwcc_g', 'INT'), f1, 'INT', 'FACE')
        between = T.b_and(two, T.cmp('NOT_EQUAL', gA, gB, 'INT'))
        S = T.geo('GeometryNodeSplitEdges', S, between).outputs[0]
        S = T.store(S, '.mwcc_gp', T.on(T.attr('.mwcc_g', 'INT'), 'INT', 'POINT'), 'INT', 'POINT')
        if multi:
            S = T.store(S, '.mwcc_hp', T.on(T.attr('.mwcc_he', 'FLOAT'), 'FLOAT', 'POINT'), 'FLOAT', 'POINT')
        S = T.store(S, '.mwcc_np', T.on(T.attr('.mwcc_n', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
        S = T.store(S, '.mwcc_mp', T.on(mat, 'INT', 'POINT'), 'INT', 'POINT')
        S = T.store(S, '.mwcc_sp', T.on(T.switch('FLOAT', T.attr('sharp_face', 'BOOLEAN'), 0.0, 1.0), 'FLOAT', 'POINT'),
                    'FLOAT', 'POINT')
        # Manifold's own joins: on a vert with one, its far end (a region's two joins never share a vert: 2 faces round
        # a hole need 4 ends) — section D tests them as it tests the new ones, and a region whose joins pass stays as
        # Manifold made it (review #3)
        ev_ = T.node('GeometryNodeInputMeshEdgeVertices')
        eov = T.node('GeometryNodeEdgesOfVertex')
        T.put(eov.inputs['Weights'], T.switch('FLOAT', T.attr('.mwcc_b', 'BOOLEAN'), 1.0, 0.0))   # a join sorts first
        e_ = eov.outputs['Edge Index']
        v1 = T.at(ev_.outputs['Vertex Index 1'], e_, 'INT', 'EDGE')
        far = T.switch('INT', T.cmp('EQUAL', v1, T.index(), 'INT'), v1,
                       T.at(ev_.outputs['Vertex Index 2'], e_, 'INT', 'EDGE'))
        S = T.store(S, '.mwcc_j0', T.at(T.position(), far, 'FLOAT_VECTOR', 'POINT'), 'FLOAT_VECTOR', 'POINT')
        S = T.store(S, '.mwcc_j0h', T.at(T.attr('.mwcc_b', 'BOOLEAN'), e_, 'BOOLEAN', 'EDGE'), 'BOOLEAN', 'POINT')
        rim = T.cmp('EQUAL', T.node('GeometryNodeInputMeshEdgeNeighbors').outputs['Face Count'], 1, 'INT')
        C = T.geo('GeometryNodeMeshToCurve', S, rim, mode='EDGES').outputs[0]

        # ── C. per outline: its area round the region's normal (outer: the larger); outer counter-clockwise, hole
        # clockwise; the region's own area ──
        ci, kin = curve_fields()
        gp = T.attr('.mwcc_gp', 'INT')
        # the region's normal, one for all its points: each point's own (its faces' mean) differs in the last bits, and
        # near -Z the turn onto it swings round with them — a down-facing face's layout came out twisted, corners up to
        # 1.9 m out on a 2 m face, and the face stayed as Manifold made it (review 2026-10-31 #8)
        C = T.store(C, '.mwcc_nr', T.vmath('NORMALIZE', T.mean(T.attr('.mwcc_np', 'FLOAT_VECTOR'), gp, 'FLOAT_VECTOR',
                                                               'POINT')), 'FLOAT_VECTOR', 'POINT')
        nrm = T.attr('.mwcc_nr', 'FLOAT_VECTOR')
        cen = T.mean(T.position(), ci, 'FLOAT_VECTOR', 'POINT')
        off = T.node('GeometryNodeOffsetPointInCurve')
        T.put(off.inputs['Point Index'], T.index())
        off.inputs['Offset'].default_value = 1
        pnext = T.at(T.position(), off.outputs['Point Index'], 'FLOAT_VECTOR', 'POINT')
        term = T.math('MULTIPLY', T.vmath('DOT_PRODUCT', T.vmath('CROSS_PRODUCT', T.vmath('SUBTRACT', T.position(), cen),
                                                                 T.vmath('SUBTRACT', pnext, cen)), nrm), 0.5)
        A = T.acc(term, ci, 'FLOAT', 'POINT')
        absA = T.math('ABSOLUTE', A)
        amax = T.minmax(absA, gp, 'FLOAT', 'POINT', 'Max')
        outer = T.cmp('GREATER_THAN', absA, T.math('MULTIPLY', amax, 0.999999))
        first = T.cmp('EQUAL', kin, 0, 'INT')
        ncur = T.acc(T.switch('INT', first, 0, 1), gp, 'INT', 'POINT')
        flip = T.switch('BOOLEAN', outer, T.cmp('GREATER_THAN', A, 0.0), T.cmp('LESS_THAN', A, 0.0))
        C = T.store(C, '.mwcc_outer', outer, 'BOOLEAN', 'POINT')
        C = T.store(C, '.mwcc_two', T.cmp('EQUAL', ncur, 2, 'INT'), 'BOOLEAN', 'POINT')
        if multi:   # round its holes: as many outlines as section A counted holes, + 1 (no vert inside)
            C = T.store(C, '.mwcc_mh', T.b_and(T.cmp('GREATER_EQUAL', ncur, 2, 'INT'), T.cmp('LESS_THAN', T.math(
                'ABSOLUTE', T.math('SUBTRACT', T.math('SUBTRACT', ncur, 1.0), T.attr('.mwcc_hp', 'FLOAT'))), 0.5)),
                'BOOLEAN', 'POINT')
        # the region's own area (its outer outline's less its hole's), each outline round its own middle: section F
        # checks the new faces against it in the region's own frame. The faces' float32 areas at the mesh's coordinates
        # drifted apart by 1e-5 and more on a 4 cm face 20 m out, and it fell back (review #12)
        a_sgn = T.switch('FLOAT', outer, T.math('MULTIPLY', absA, -1.0), absA)   # (once per outline: at its first point)
        C = T.store(C, '.mwcc_ap', T.acc(T.switch('FLOAT', first, 0.0, a_sgn), gp, 'FLOAT', 'POINT'), 'FLOAT', 'POINT')
        rev = T.node('GeometryNodeReverseCurve')
        T.put(rev.inputs['Curve'], C)
        T.put(rev.inputs['Selection'], T.on(flip, 'BOOLEAN', 'CURVE'))
        C = rev.outputs[0]

        # ── D. a flat layout per region (its plane turned onto XY by the one turn, round its own middle: every region at
        # 0), for the closest-corner search and the fill. Side by side (x = region id x span) a small hole late in a big
        # mesh sat 5.5e4 out, where float32 steps 3.9 mm, and wasn't rebuilt (review 2026-10-31 #8) ──
        ci, kin = curve_fields()
        gp = T.attr('.mwcc_gp', 'INT')
        rot = T.node('FunctionNodeAlignRotationToVector', axis='Z')
        T.put(rot.inputs['Vector'], T.attr('.mwcc_nr', 'FLOAT_VECTOR'))
        inv = T.node('FunctionNodeInvertRotation')
        T.put(inv.inputs['Rotation'], rot.outputs[0])
        gcen = T.mean(T.position(), gp, 'FLOAT_VECTOR', 'POINT')
        rv = T.node('FunctionNodeRotateVector')
        T.put(rv.inputs['Vector'], T.vmath('SUBTRACT', T.position(), gcen))
        T.put(rv.inputs['Rotation'], inv.outputs[0])
        lx = T.sep(rv.outputs[0])
        C = T.store(C, '.mwcc_lay', T.xyz(lx[0], lx[1], 0.0), 'FLOAT_VECTOR', 'POINT')
        C = T.store(C, '.mwcc_cpi', T.index(), 'INT', 'POINT')
        # the closest-corner search kept to each region by a key in z: its first outline's index x span, further apart
        # than any two points of one region and never added to an x or y. (Geometry Proximity keeps groups apart but
        # gives no index, and the place it gives isn't the point's own: 5.2, 166 of 6,000 bit for bit)
        lay_a = T.attr('.mwcc_lay', 'FLOAT_VECTOR')
        la = T.sep(lay_a)
        span = T.math('ADD', T.math('MULTIPLY', T.minmax(T.vmath('LENGTH', lay_a), 0, 'FLOAT', 'POINT', 'Max'), 4.0), 1.0)
        C = T.store(C, '.mwcc_lk', T.xyz(la[0], la[1], T.math('MULTIPLY', T.minmax(ci, gp, 'INT', 'POINT', 'Min'), span)),
                    'FLOAT_VECTOR', 'POINT')

        return M, S_old, C, inv, f0

    anchor = gin.outputs[ANCHOR]
    from . import anchors
    # ── pass 1 (Bool Anchor): every region's connectors (bridges.py: two a cut, from opposite sides, a circle's from
    # its verts), its faces built at once with every face its new verts touch (a pocket's walls, the part's sides) —
    # the mesh finished, the pass below skipped when every region got its connectors. (anchors._anchor_group, one
    # line through a one-hole region's middle, takes only a region bridges doesn't: none it can plan) ──
    from . import bridges
    M1, S1, C1, _i1, _f1 = outlines(M0, multi=True)

    def nothing():
        return T.node('GeometryNodeJoinGeometry').outputs[0]

    def any_curve(C_):
        n_ = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
        T.put(n_.inputs['Geometry'], C_)
        return T.cmp('GREATER_THAN', n_.outputs['Point Count'], 0, 'INT')
    # (each kind planned only where there is one: a single value, so the other's groups never run)
    mh = T.on(T.attr('.mwcc_mh', 'BOOLEAN'), 'BOOLEAN', 'CURVE')
    C1o = T.geo('GeometryNodeSeparateGeometry', C1, T.b_not(mh), domain='CURVE').outputs['Selection']
    C1m = T.geo('GeometryNodeSeparateGeometry', C1, mh, domain='CURVE').outputs['Selection']
    has_o, has_m = any_curve(C1o), any_curve(C1m)
    ga = T.node('GeometryNodeGroup')
    ga.node_tree = anchors._anchor_group()
    T.put(ga.inputs[0], C1o)
    gq = T.node('GeometryNodeGroup')
    gq.node_tree = anchors._points_group()
    T.put(gq.inputs[0], ga.outputs[0])
    gm = T.node('GeometryNodeGroup')
    gm.node_tree = bridges._plan_group()
    T.put(gm.inputs['Curve'], C1m)
    T.put(gm.inputs['Margin'], gin.outputs[MARGIN])
    gf = T.node('GeometryNodeGroup')
    gf.node_tree = bridges._faces_group()
    T.put(gf.inputs['Curve'], C1m)
    T.put(gf.inputs['Points'], gm.outputs['Points'])
    T.put(gf.inputs['Ends'], gm.outputs['Ends'])
    qj = T.node('GeometryNodeJoinGeometry')
    T.put(qj.inputs[0], T.switch('GEOMETRY', has_m, nothing(), gf.outputs['Points']))
    T.put(qj.inputs[0], T.switch('GEOMETRY', has_o, nothing(), gq.outputs[0]))
    gi = T.node('GeometryNodeGroup')
    gi.node_tree = anchors._insert_group()
    T.put(gi.inputs['Geometry'], M1)
    T.put(gi.inputs['Points'], qj.outputs[0])
    T.put(gi.inputs['Plan'], T.switch('GEOMETRY', has_o, nothing(), ga.outputs[0]))
    T.put(gi.inputs['Multi'], T.switch('GEOMETRY', has_m, nothing(), gf.outputs['Faces']))
    T.put(gi.inputs['Region'], S1)
    _c1, kin1 = curve_fields()   # (the regions pass 1 took: an outer outline each)
    T.put(gi.inputs['Regions'], T.sample(C1, T.acc(T.switch('INT', T.b_and(
        T.attr('.mwcc_outer', 'BOOLEAN'), T.cmp('EQUAL', kin1, 0, 'INT')), 0, 1), 0, 'INT', 'POINT'), 0, 'INT', 'POINT'))
    for d_, label, n in SLOTS:
        for i in range(n):
            for nm in (F'{label} {i + 1}', F'{label} {i + 1} Type'):
                T.put(gi.inputs[nm], gin.outputs[nm])
    # (only where some face is split round one hole: its outlines there. A single value, so with none the anchor
    # groups never run — each node runs even on nothing, ~4 ms a step on a cube cut at its edge)
    n1 = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
    T.put(n1.inputs['Geometry'], C1)
    run1 = T.cmp('GREATER_THAN', n1.outputs['Point Count'], 0, 'INT')

    def after1(off, on):
        '''on where pass 1 ran, else off (switches one inside the other: an AND of the two would read the outlines
           with Anchor off too).'''
        return T.switch('GEOMETRY', anchor, off, T.switch('GEOMETRY', run1, off, on))
    # ── pass 2 (v3): the faces as pass 1 left them (with Anchor off: the input) — its lines are Apply's now, and stay ──
    M0 = after1(M0, gi.outputs['Geometry'])
    M, S_old, C, inv, f0 = outlines(M0)

    # outer points alone, at their key, for the closest-corner search
    P = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(P.inputs['Curve'], C)
    O = T.geo('GeometryNodeSeparateGeometry', P.outputs['Points'], T.attr('.mwcc_outer', 'BOOLEAN'),
              domain='POINT').outputs['Selection']
    sp = T.node('GeometryNodeSetPosition')
    T.put(sp.inputs['Geometry'], O)
    T.put(sp.inputs['Position'], T.attr('.mwcc_lk', 'FLOAT_VECTOR'))
    O = sp.outputs[0]

    # on the outlines: each hole point's closest outer point (of its own region) and how far
    near = T.nearest(O, T.attr('.mwcc_lk', 'FLOAT_VECTOR'))
    oi = T.sample(O, T.attr('.mwcc_cpi', 'INT'), near, 'INT', 'POINT')
    # the ways out of this point, from the real positions turned by the region's turn into its plane
    def flat_dir(to_pos):
        rj = T.node('FunctionNodeRotateVector')
        T.put(rj.inputs['Vector'], T.vmath('SUBTRACT', to_pos, T.position()))
        T.put(rj.inputs['Rotation'], inv.outputs[0])
        sj = T.sep(rj.outputs[0])
        return T.xyz(sj[0], sj[1], 0.0)
    pos_o = T.at(T.position(), oi, 'FLOAT_VECTOR', 'POINT')
    d = T.vmath('DISTANCE', pos_o, T.position())
    # the join must leave the hole into the face: counter-clockwise from the outline's way on, short of its way back
    o_prev = T.node('GeometryNodeOffsetPointInCurve')
    T.put(o_prev.inputs['Point Index'], T.index())
    o_prev.inputs['Offset'].default_value = -1
    o_next = T.node('GeometryNodeOffsetPointInCurve')
    T.put(o_next.inputs['Point Index'], T.index())
    o_next.inputs['Offset'].default_value = 1
    e_out = flat_dir(T.at(T.position(), o_next.outputs['Point Index'], 'FLOAT_VECTOR', 'POINT'))
    e_in = flat_dir(T.at(T.position(), o_prev.outputs['Point Index'], 'FLOAT_VECTOR', 'POINT'))
    to_o = flat_dir(pos_o)

    def ccw(a, b):
        '''The counter-clockwise angle from a to b, 0..2pi.'''
        cz = T.sep(T.vmath('CROSS_PRODUCT', a, b))[2]
        return T.math('FLOORED_MODULO', T.math('ARCTAN2', cz, T.vmath('DOT_PRODUCT', a, b)), 6.283185307179586)
    a_in = ccw(e_out, e_in)
    # MW Bevel (arc miter) rounds a hole corner with an arc over the middle of the face's angle there — all of it
    # but (angle - 180)/2 at each side. A join leaving within that much of the hole's way back (+5 deg) folds the
    # bevel: of 5,240 box splits, every one with a join inside the arc end or up to half a degree past it folded
    # (877 of 877), 1 deg past 16 of 20, 2-5 deg past 1 of 55. On the way-on side only a near-parallel join folds:
    # within 8 deg at a 22 mm bevel on a 2-6 m cube (a bevel 2x as wide folds to ~13 deg, 4x to ~20; 10 deg here
    # made one sweep case worse). No such join is built, and Manifold's own are tested the same way: a region whose
    # joins pass stays as Manifold made it (review 2026-10-31 #3)
    room = T.math('ADD', T.math('MAXIMUM', T.math('MULTIPLY', T.math('SUBTRACT', a_in, 3.141592653589793), 0.5), 0.0),
                  0.08726646259971647)

    def leaves(to):
        '''A join along `to` leaves this hole point into the face, clear of the bevel's fold on both sides.'''
        a_ = ccw(e_out, to)
        return T.b_and(T.cmp('GREATER_EQUAL', a_, 0.13962634015954636),
                       T.cmp('LESS_THAN', a_, T.math('SUBTRACT', a_in, 1e-4)),
                       T.cmp('GREATER_EQUAL', T.math('SUBTRACT', a_in, a_), room))
    # Manifold's join from here (section B's far end), tested the same way
    man_ok = T.b_or(T.b_not(T.attr('.mwcc_j0h', 'BOOLEAN')), leaves(flat_dir(T.attr('.mwcc_j0', 'FLOAT_VECTOR'))))
    C = T.store(C, '.mwcc_oi', oi, 'INT', 'POINT')
    C = T.store(C, '.mwcc_d', d, 'FLOAT', 'POINT')
    C = T.store(C, '.mwcc_ok', leaves(to_o), 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwcc_mok', man_ok, 'BOOLEAN', 'POINT')

    # ── E. the pair: two hole points — next to each other, or opposite — each to its closest outer point (two
    # different ones), both clear of the bevel's arc (section D); the shortest. Opposite alone swapped Manifold's
    # clean split at two adjacent corners for one that folds (review #3); a region whose own joins pass stays ──
    ci, kin = curve_fields()
    gp = T.attr('.mwcc_gp', 'INT')
    poc = T.node('GeometryNodePointsOfCurve')
    T.put(poc.inputs['Curve Index'], ci)
    ncnt = poc.outputs['Total']
    half = T.imath('DIVIDE_FLOOR', ncnt, 2)
    hole = T.b_not(T.attr('.mwcc_outer', 'BOOLEAN'))
    oi_a = T.attr('.mwcc_oi', 'INT')
    ok_a = T.attr('.mwcc_ok', 'BOOLEAN')
    d_a = T.attr('.mwcc_d', 'FLOAT')
    base = T.b_and(hole, T.attr('.mwcc_two', 'BOOLEAN'), ok_a, T.cmp('GREATER_EQUAL', ncnt, 3, 'INT'))
    cost, cop_p = [], []
    for off in (1, half):   # 0: the next hole point, 1: the opposite one
        pn = T.node('GeometryNodeOffsetPointInCurve')
        T.put(pn.inputs['Point Index'], T.index())
        T.put(pn.inputs['Offset'], off)
        p_ = pn.outputs['Point Index']
        good = T.b_and(base, T.at(ok_a, p_, 'BOOLEAN', 'POINT'),
                       T.cmp('NOT_EQUAL', oi_a, T.at(oi_a, p_, 'INT', 'POINT'), 'INT'))
        cost.append(T.switch('FLOAT', good, _BIG, T.math('ADD', d_a, T.at(d_a, p_, 'FLOAT', 'POINT'))))
        cq = T.node('GeometryNodeCurveOfPoint')
        T.put(cq.inputs['Point Index'], T.at(oi_a, p_, 'INT', 'POINT'))
        cop_p.append(cq.outputs['Index in Curve'])
    cmin = T.minmax(T.math('MINIMUM', cost[0], cost[1]), gp, 'FLOAT', 'POINT', 'Min')
    # ties (a mirrored pocket's two pairs cost the same) broken by an integer — the hole point's place, then the
    # kind: a float tie-break (cost + kin x 1e-7) is lost from a cost of 2 up, every tied point was 'chosen' and each
    # pick() below took its own minimum, mixing points: a far join, or k1 == k2 and the region skipped (review #4)
    key = T.imath('MINIMUM',
                  T.switch('INT', T.b_and(T.cmp('LESS_THAN', cost[0], _BIG * 0.5), T.cmp('EQUAL', cost[0], cmin)),
                           _BIGI, T.imath('MULTIPLY', kin, 2)),
                  T.switch('INT', T.b_and(T.cmp('LESS_THAN', cost[1], _BIG * 0.5), T.cmp('EQUAL', cost[1], cmin)),
                           _BIGI, T.imath('ADD', T.imath('MULTIPLY', kin, 2), 1)))
    kmin = T.minmax(key, gp, 'INT', 'POINT', 'Min')
    m1 = T.imath('DIVIDE_FLOOR', kmin, 2)
    opp_t = T.cmp('EQUAL', T.imath('FLOORED_MODULO', kmin, 2), 1, 'INT')
    chosen = T.b_and(hole, T.cmp('EQUAL', kin, m1, 'INT'))   # the one point every pick reads
    man_bad = T.minmax(T.switch('INT', T.b_and(hole, T.b_not(T.attr('.mwcc_mok', 'BOOLEAN'))), 0, 1), gp, 'INT',
                       'POINT', 'Max')
    redo = T.b_and(T.cmp('LESS_THAN', cmin, _BIG * 0.5), T.cmp('GREATER_THAN', man_bad, 0, 'INT'))

    def pick(v):
        '''v at the region's chosen hole point, on every point of the region.'''
        return T.minmax(T.switch('INT', chosen, _BIGI, v), gp, 'INT', 'POINT', 'Min')
    cop_o = T.node('GeometryNodeCurveOfPoint')
    T.put(cop_o.inputs['Point Index'], oi_a)
    poc_o = T.node('GeometryNodePointsOfCurve')
    T.put(poc_o.inputs['Curve Index'], cop_o.outputs['Curve Index'])
    nh = pick(ncnt)
    k1 = pick(cop_o.outputs['Index in Curve'])
    k2 = pick(T.switch('INT', opp_t, cop_p[0], cop_p[1]))
    no = pick(poc_o.outputs['Total'])
    m2 = T.imath('FLOORED_MODULO', T.imath('ADD', m1, T.switch('INT', opp_t, 1, T.imath('DIVIDE_FLOOR', nh, 2))), nh)
    C = T.store(C, '.mwcc_redo', redo, 'BOOLEAN', 'POINT')
    for name, v in (('.mwcc_m1', m1), ('.mwcc_m2', m2), ('.mwcc_k1', k1), ('.mwcc_k2', k2), ('.mwcc_nh', nh),
                    ('.mwcc_no', no)):
        C = T.store(C, name, v, 'INT', 'POINT')

    # ── F. the two new faces: outer arc k1 → k2 then hole arc m2 → m1; outer k2 → k1 then hole m1 → m2 ──
    ci, kin = curve_fields()
    gp = T.attr('.mwcc_gp', 'INT')
    I = lambda n: T.attr(n, 'INT')
    outer_a = T.attr('.mwcc_outer', 'BOOLEAN')

    def fmod(a, n):
        return T.imath('FLOORED_MODULO', a, n)
    no_, nh_ = I('.mwcc_no'), I('.mwcc_nh')
    t1 = fmod(T.imath('SUBTRACT', kin, I('.mwcc_k1')), no_)
    L1 = fmod(T.imath('SUBTRACT', I('.mwcc_k2'), I('.mwcc_k1')), no_)
    t2 = fmod(T.imath('SUBTRACT', kin, I('.mwcc_k2')), no_)
    L2 = fmod(T.imath('SUBTRACT', I('.mwcc_k1'), I('.mwcc_k2')), no_)
    u1 = fmod(T.imath('SUBTRACT', kin, I('.mwcc_m2')), nh_)
    H1 = fmod(T.imath('SUBTRACT', I('.mwcc_m1'), I('.mwcc_m2')), nh_)
    u2 = fmod(T.imath('SUBTRACT', kin, I('.mwcc_m1')), nh_)
    H2 = fmod(T.imath('SUBTRACT', I('.mwcc_m2'), I('.mwcc_m1')), nh_)
    redo_a = T.attr('.mwcc_redo', 'BOOLEAN')
    in1 = T.b_and(redo_a, T.switch('BOOLEAN', outer_a, T.cmp('LESS_EQUAL', u1, H1, 'INT'),
                                    T.cmp('LESS_EQUAL', t1, L1, 'INT')))
    in2 = T.b_and(redo_a, T.switch('BOOLEAN', outer_a, T.cmp('LESS_EQUAL', u2, H2, 'INT'),
                                    T.cmp('LESS_EQUAL', t2, L2, 'INT')))
    w1 = T.switch('INT', outer_a, T.imath('ADD', T.imath('ADD', L1, 1), u1), t1)
    w2 = T.switch('INT', outer_a, T.imath('ADD', T.imath('ADD', L2, 1), u2), t2)
    C = T.store(C, '.mwcc_in1', in1, 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwcc_in2', in2, 'BOOLEAN', 'POINT')
    C = T.store(C, '.mwcc_w1', w1, 'INT', 'POINT')
    C = T.store(C, '.mwcc_w2', w2, 'INT', 'POINT')
    P2 = T.node('GeometryNodeCurveToPoints', mode='EVALUATED')
    T.put(P2.inputs['Curve'], C)
    in1a, in2a = T.attr('.mwcc_in1', 'BOOLEAN'), T.attr('.mwcc_in2', 'BOOLEAN')
    both = T.b_and(in1a, in2a)
    dup = T.node('GeometryNodeDuplicateElements', domain='POINT')
    T.put(dup.inputs['Geometry'], P2.outputs['Points'])
    T.put(dup.inputs['Selection'], T.b_or(in1a, in2a))
    T.put(dup.inputs['Amount'], T.switch('INT', both, 1, 2))
    D = dup.outputs['Geometry']
    second = T.switch('BOOLEAN', both, T.b_not(in1a), T.cmp('EQUAL', dup.outputs['Duplicate Index'], 1, 'INT'))
    D = T.store(D, '.mwcc_f2', second, 'BOOLEAN', 'POINT')
    f2a = T.attr('.mwcc_f2', 'BOOLEAN')
    fid = T.imath('ADD', T.imath('MULTIPLY', T.attr('.mwcc_gp', 'INT'), 2), T.switch('INT', f2a, 0, 1))
    wgt = T.switch('INT', f2a, T.attr('.mwcc_w1', 'INT'), T.attr('.mwcc_w2', 'INT'))
    D = T.store(D, '.mwcc_fid', fid, 'INT', 'POINT')
    p2c = T.node('GeometryNodePointsToCurves')
    T.put(p2c.inputs['Points'], D)
    T.put(p2c.inputs['Curve Group ID'], T.attr('.mwcc_fid', 'INT'))
    T.put(p2c.inputs['Weight'], wgt)
    cyc = T.node('GeometryNodeSetSplineCyclic')
    T.put(cyc.inputs['Curve'], p2c.outputs['Curves'])
    cyc.inputs['Cyclic'].default_value = True
    L = cyc.outputs[0]
    spl = T.node('GeometryNodeSetPosition')
    T.put(spl.inputs['Geometry'], L)
    T.put(spl.inputs['Position'], T.attr('.mwcc_lay', 'FLOAT_VECTOR'))
    L = spl.outputs[0]
    fill = T.node('GeometryNodeFillCurve')
    T.put(fill.inputs['Curve'], L)
    T.put(fill.inputs['Group ID'], T.on(T.attr('.mwcc_fid', 'INT'), 'INT', 'CURVE'))
    fill.inputs['Mode'].default_value = 'N-gons'
    F = fill.outputs['Mesh']
    # each new vertex's own curve point. Fill Curve fills curve by curve (a Group ID each: the layouts all sit at 0)
    # in the curves' order, each one piece — its outline's edges hold it together, a bad fill's too (5.2: crossing,
    # spike, doubled point, no area, pinch) — with its curve's points first, in order: piece i is curve i, its
    # vertex j point j. One index over them all (vertex v = point v) read every region after a fill that gained or
    # lost a point from the wrong points (review 2026-10-31 #7)
    isl = T.node('GeometryNodeInputMeshIsland')
    piece = isl.outputs['Island Index']
    poc_l = T.node('GeometryNodePointsOfCurve')
    T.put(poc_l.inputs['Curve Index'], T.index())
    npts = T.sample(L, poc_l.outputs['Total'], piece, 'INT', 'CURVE')   # its curve's points
    first_v = T.minmax(T.index(), piece, 'INT', 'POINT', 'Min')   # the piece's first vertex
    F = T.store(F, '.mwcc_li', T.imath('ADD', T.sample(L, poc_l.outputs['Point Index'], piece, 'INT', 'CURVE'),
                                       T.imath('SUBTRACT', T.index(), first_v)), 'INT', 'POINT')
    li_a = T.attr('.mwcc_li', 'INT')
    # a piece that isn't just its curve's outline goes, alone, before anything is read from it: one piece per curve,
    # as many vertices as points, each exactly where its point is, one face through all of them (a crossing gains a
    # point and splits the face, a doubled point merges, a spike leaves a loose edge)
    ncv = T.node('GeometryNodeAttributeDomainSize', component='CURVE')
    T.put(ncv.inputs['Geometry'], L)
    F = T.store(F, '.mwcc_okv', T.b_and(T.cmp('EQUAL', isl.outputs['Island Count'], ncv.outputs['Spline Count'], 'INT'),
                                        T.cmp('EQUAL', T.acc(1, piece, 'INT', 'POINT'), npts, 'INT'),
                                        T.cmp('EQUAL', T.position(), T.sample(L, T.position(), li_a, 'FLOAT_VECTOR',
                                                                              'POINT'), 'VECTOR')), 'BOOLEAN', 'POINT')
    okp = T.b_and(T.on(T.attr('.mwcc_okv', 'BOOLEAN'), 'BOOLEAN', 'FACE'),   # (every vertex of the face)
                  T.cmp('EQUAL', T.node('GeometryNodeInputMeshFaceNeighbors').outputs['Vertex Count'], npts, 'INT'))
    F = T.store(F, '.mwcc_okp', okp, 'BOOLEAN', 'FACE')
    on_ok = T.on(T.switch('FLOAT', T.attr('.mwcc_okp', 'BOOLEAN'), 0.0, 1.0), 'FLOAT', 'POINT')   # 0: on no good face
    F = T.geo('GeometryNodeDeleteGeometry', F, T.cmp('LESS_THAN', on_ok, 0.5), domain='POINT', mode='ALL').outputs[0]
    for name, dt in (('.mwcc_gp', 'INT'), ('.mwcc_np', 'FLOAT_VECTOR'), ('.mwcc_mp', 'INT'), ('.mwcc_ap', 'FLOAT'),
                     ('.mwcc_sp', 'FLOAT'), ('.mwcc_ovi', 'INT'), ('.mwcc_p', 'FLOAT_VECTOR')):
        F = T.store(F, name, T.sample(L, T.attr(name, dt), li_a, dt, 'POINT'), dt, 'POINT')
    # a region's two new faces must cover just its area — else it stays as Manifold made it. Measured here, still at
    # the layout (round the region's own middle), against section C's area: at the mesh's coordinates float32 alone
    # failed a 4 cm face 20 m out (review #12)
    fg = T.on(T.attr('.mwcc_gp', 'INT'), 'INT', 'FACE')
    newa = T.acc(T.node('GeometryNodeInputMeshFaceArea').outputs['Area'], fg, 'FLOAT', 'FACE')
    olda = T.on(T.attr('.mwcc_ap', 'FLOAT'), 'FLOAT', 'FACE')
    okf = T.cmp('LESS_EQUAL', T.math('ABSOLUTE', T.math('SUBTRACT', newa, olda)),
                T.math('ADD', T.math('MULTIPLY', olda, 1e-5), 1e-10))
    F = T.store(F, '.mwcc_fok', okf, 'BOOLEAN', 'FACE')
    # every new vertex where its own was, bit for bit
    back = T.node('GeometryNodeSetPosition')
    T.put(back.inputs['Geometry'], F)
    T.put(back.inputs['Position'], T.attr('.mwcc_p', 'FLOAT_VECTOR'))
    F = back.outputs[0]
    # faces: the region's material (its slot written after the join, from the mesh's own list — set here it pointed
    # into the new faces' empty one: no material, and every slot after one up, review 2026-10-31 #1) and smooth flag
    # (sharp where the region was: review #11 had it the other way round); turned to the region's normal
    F = T.store(F, '.mwcc_mat', T.on(T.attr('.mwcc_mp', 'INT'), 'INT', 'FACE'), 'INT', 'FACE')
    F = T.store(F, '.mwcc_newf', True, 'BOOLEAN', 'FACE')
    F = T.store(F, '.mwcc_fg', fg, 'INT', 'FACE')   # its region: section H finds its old corners by it
    F = T.store(F, 'sharp_face', T.cmp('GREATER_THAN', T.on(T.attr('.mwcc_sp', 'FLOAT'), 'FLOAT', 'FACE'), 0.5),
                'BOOLEAN', 'FACE')
    # a mesh smooth all over has no flag at all, and its new faces get none either: Fill Curve's own come out flat, so
    # the flag goes rather than isn't written (written, the step added the attribute to the mesh: rev/r2_attrset.py)
    sf = T.node('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    sf.inputs['Name'].default_value = 'sharp_face'
    no_sf = T.node('GeometryNodeRemoveAttribute')
    T.put(no_sf.inputs['Geometry'], F)
    no_sf.inputs['Name'].default_value = 'sharp_face'
    F = T.switch('GEOMETRY', T.sample(M0, sf.outputs['Exists'], 0, 'BOOLEAN', 'FACE'), no_sf.outputs[0], F)
    wrong = T.cmp('LESS_THAN', T.vmath('DOT_PRODUCT', T.node('GeometryNodeInputNormal').outputs['Normal'],
                                       T.on(T.attr('.mwcc_np', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', 'FACE')), 0.0)
    F = T.geo('GeometryNodeFlipFaces', F, wrong).outputs[0]
    F = T.geo('GeometryNodeDeleteGeometry', F, T.b_not(T.attr('.mwcc_fok', 'BOOLEAN')), domain='FACE',
              mode='ALL').outputs[0]
    F = T.store(F, '.mwcc_new', True, 'BOOLEAN', 'POINT')

    # ── G. the rebuilt regions (a 1-D lookup: a point at x = region) and their old verts ──
    lk = T.node('GeometryNodeMeshToPoints', mode='FACES')
    T.put(lk.inputs['Mesh'], F)
    T.put(lk.inputs['Position'], T.xyz(T.on(T.attr('.mwcc_gp', 'INT'), 'INT', 'FACE'), 0.0, 0.0))
    LK = lk.outputs[0]
    LK = T.store(LK, '.mwcc_lg', T.sep(T.position())[0], 'FLOAT', 'POINT')
    dsz = T.node('GeometryNodeAttributeDomainSize', component='POINTCLOUD')
    T.put(dsz.inputs['Geometry'], LK)
    has = T.cmp('GREATER_THAN', dsz.outputs['Point Count'], 0, 'INT')

    def rebuilt(gval):
        hit = T.sample(LK, T.attr('.mwcc_lg', 'FLOAT'), T.nearest(LK, T.xyz(gval, 0.0, 0.0)), 'FLOAT', 'POINT')
        return T.b_and(has, T.cmp('EQUAL', hit, gval))
    face_rb = T.b_and(T.attr('.mwcc_r', 'BOOLEAN'), rebuilt(T.attr('.mwcc_g', 'INT')))
    M = T.store(M, '.mwcc_frb', face_rb, 'BOOLEAN', 'FACE')
    edge_rb = T.b_and(T.attr('.mwcc_b', 'BOOLEAN'), T.at(T.attr('.mwcc_frb', 'BOOLEAN'), f0, 'BOOLEAN', 'FACE'))
    M = T.store(M, '.mwcc_erb', edge_rb, 'BOOLEAN', 'EDGE')
    M = T.store(M, '.mwcc_vrb', T.cmp('GREATER_THAN', T.on(T.switch('FLOAT', T.attr('.mwcc_frb', 'BOOLEAN'), 0.0, 1.0),
                                                       'FLOAT', 'POINT'), 0.0), 'BOOLEAN', 'POINT')
    M = T.geo('GeometryNodeDeleteGeometry', M, T.attr('.mwcc_frb', 'BOOLEAN'), domain='FACE', mode='ONLY_FACE').outputs[0]
    M = T.geo('GeometryNodeDeleteGeometry', M, T.attr('.mwcc_erb', 'BOOLEAN'), domain='EDGE', mode='EDGE_FACE').outputs[0]

    # ── H. stitched in: each new vert welded onto its own old one, and what the old ones carried put back ──
    # the new faces' face and corner values first, from their region's old faces (_faces_group: every UV map and
    # colour — one map was carried, the rest came out 0: review #6)
    T.put(carry_f.inputs['Geometry'], F)
    T.put(carry_f.inputs['Region'], S_old)
    J = T.node('GeometryNodeJoinGeometry')
    # the mesh first: the joined mesh keeps its material list (a multi-input takes the last link first)
    T.put(J.inputs[0], carry_f.outputs[0])
    T.put(J.inputs[0], M)
    # Every copy of one vert of the input put at a point of its own — its index there, in whole numbers (key3) — and
    # merged there. Merged where they sat, two shells touching along an edge became one vert and MW Bevel tore holes
    # in them (32 verts -> 31, 13 open edges), and beside a Mirror's unmerged seam a welded vert took the average of
    # two indices and jumped to a third vert's place (review 2026-10-31 #9). (Far out, coincident verts weren't even
    # found: 5.2, a pair at x 60 stayed apart at 1e-6. Whole numbers under 4096 are exact wherever the mesh sits)
    sel = T.b_or(T.attr('.mwcc_new', 'BOOLEAN'), T.attr('.mwcc_vrb', 'BOOLEAN'))
    inn = T.node('GeometryNodeSetPosition')
    T.put(inn.inputs['Geometry'], J.outputs[0])
    T.put(inn.inputs['Selection'], sel)
    T.put(inn.inputs['Position'], T.key3(T.attr('.mwcc_ovi', 'INT')))
    mbd = T.node('GeometryNodeMergeByDistance')
    T.put(mbd.inputs['Geometry'], inn.outputs[0])
    T.put(mbd.inputs['Selection'], sel)
    mbd.inputs['Mode'].default_value = 'All'
    mbd.inputs['Distance'].default_value = 0.25
    # The merge averages what it joins — the point, and every value, with the new copies' blanks (a vertex group's 1.0
    # came out 0.5 / 0.333, a crease 0.5, review #5): each welded vert's index read back off its point, its position
    # from the input by it, and the rest after the material
    R = T.store(mbd.outputs[0], '.mwcc_ovr', T.unkey3(T.position()), 'INT', 'POINT', sel=sel)
    back2 = T.node('GeometryNodeSetPosition')
    T.put(back2.inputs['Geometry'], R)
    T.put(back2.inputs['Selection'], sel)
    T.put(back2.inputs['Position'], T.sample(M0, T.position(), T.attr('.mwcc_ovr', 'INT'), 'FLOAT_VECTOR', 'POINT'))
    R = back2.outputs[0]
    # the region's material on its new faces — where the input has the attribute: written, a mesh with one material
    # and none got one
    mi = T.node('GeometryNodeInputNamedAttribute', data_type='INT')
    mi.inputs['Name'].default_value = 'material_index'
    mi_in = T.sample(M0, mi.outputs['Exists'], 0, 'BOOLEAN', 'FACE')
    mi_now = T.sample(R, mi.outputs['Exists'], 0, 'BOOLEAN', 'FACE')
    mst = T.node('GeometryNodeStoreNamedAttribute', data_type='INT', domain='FACE')
    T.put(mst.inputs['Geometry'], R)
    T.put(mst.inputs['Selection'], T.attr('.mwcc_newf', 'BOOLEAN'))
    T.put(mst.inputs['Name'], T.switch('STRING', mi_in, '', 'material_index'))
    T.put(mst.inputs['Value'], T.attr('.mwcc_mat', 'INT'))
    # None in the input (every face on its first slot) but the join made one: the fill's material list is empty, so
    # it put the new faces on a slot of their own, with no material — a mesh with material slots and no material_index
    # (one material, or all on the first) had its rebuilt faces come out with none (review 2026-10-31,
    # rev/r3_material.py). That one goes: every face back on the first slot
    no_mi = T.node('GeometryNodeRemoveAttribute')
    T.put(no_mi.inputs['Geometry'], mst.outputs[0])
    no_mi.inputs['Name'].default_value = 'material_index'
    R = T.switch('GEOMETRY', T.b_and(T.b_not(mi_in), mi_now), mst.outputs[0], no_mi.outputs[0])
    # the welded verts' and edges' values from the input's own (_welded_group): vertex groups, creases, bevel weights
    T.put(carry.inputs['Geometry'], R)
    T.put(carry.inputs['Source'], M0)
    T.put(carry.inputs['Region'], S_old)
    rm = T.node('GeometryNodeRemoveAttribute')
    T.put(rm.inputs['Geometry'], _strays_out(T, carry.outputs[0]))   # (a vert the rebuild left in line: out)
    rm.inputs['Pattern Mode'].default_value = 'Wildcard'
    rm.inputs['Name'].default_value = '.mwcc_*'
    def rejoin(mesh):
        '''mesh with the input's other parts back in.'''
        jn = T.node('GeometryNodeJoinGeometry')
        for comp in reversed(('Curve', 'Grease Pencil', 'Point Cloud', 'Volume', 'Instances')):
            if comp in parts.outputs:
                T.put(jn.inputs[0], parts.outputs[comp])
        T.put(jn.inputs[0], mesh)   # linked last: first in the join
        return jn.outputs[0]
    back = rejoin(rm.outputs[0])
    # pass 1's mesh, its marks gone: out as it is when every region got its line (pass 2 never run)
    rm1 = T.node('GeometryNodeRemoveAttribute')
    T.put(rm1.inputs['Geometry'], _strays_out(T, gi.outputs['Geometry']))   # (a vert Bool Anchor's faces left in line)
    rm1.inputs['Pattern Mode'].default_value = 'Wildcard'
    rm1.inputs['Name'].default_value = '.mwcc_*'
    back1 = rejoin(rm1.outputs[0])
    # Nothing rebuilt: the input as it came (as pass 1 left it, when it built). Out altogether (every face as Manifold
    # made it, nothing past the separate evaluated): an attribute MeshWorks found no slot for (Unlisted), or custom
    # normals reaching the step (Geometry Nodes can't write them: the new corners would lose theirs)
    done = T.switch('GEOMETRY', has, after1(gin.outputs[0], T.switch('GEOMETRY', gi.outputs['Changed'], gin.outputs[0],
                                                                    back1)), back)
    done = after1(done, T.switch('GEOMETRY', gi.outputs['Done'], done, back1))
    cn = T.node('GeometryNodeInputNamedAttribute', data_type='FLOAT')
    cn.inputs['Name'].default_value = CUSTOM_NORMAL
    stop = T.b_or(T.cmp('GREATER_THAN', gin.outputs[UNLISTED], 0, 'INT'),
                  T.sample(M0, cn.outputs['Exists'], 0, 'BOOLEAN', 'CORNER'))
    back_in = T.node('GeometryNodeSwitch', input_type='GEOMETRY')
    T.put(back_in.inputs['Switch'], stop)
    T.put(back_in.inputs['False'], done)
    T.put(back_in.inputs['True'], gin.outputs[0])
    # Bool Anchor's lines as they were: MW Clean held them sharp for the planar dissolve before this (ot.py), each one's
    # own state in CONN_SHARP — put back, the note gone; the mesh and the result never carry the hold
    out = back_in.outputs[0]
    kept = T.node('GeometryNodeInputNamedAttribute', data_type='BOOLEAN')
    kept.inputs['Name'].default_value = CONN_SHARP
    unheld = T.store(out, 'sharp_edge', kept.outputs['Attribute'], 'BOOLEAN', 'EDGE', sel=T.attr(CONNECTOR, 'BOOLEAN'))
    drop = T.node('GeometryNodeRemoveAttribute')
    T.put(drop.inputs['Geometry'], unheld)
    drop.inputs['Name'].default_value = CONN_SHARP
    held = T.sample(out, kept.outputs['Exists'], 0, 'BOOLEAN', 'EDGE')
    T.put(gout.inputs[0], T.switch('GEOMETRY', held, out, drop.outputs[0]))
    if hasattr(ng, 'is_modifier'):
        ng.is_modifier = True
    ng['mw_corners_version'] = VERSION
    _drop_unused(old)
    _users_to_defaults(ng)
    return ng


def _drop_unused(groups):
    '''The helper groups in `groups` nothing uses any more, removed (one a removed one used comes free next round).'''
    while True:
        free = [g for g in groups if g.users == 0]
        if not free:
            break
        for g in free:
            groups.discard(g)
            bpy.data.node_groups.remove(g)


def _users_to_defaults(ng):
    '''Every modifier on the group back on its slot defaults: an input made while the group is in use comes out
       '' / 0 in its users (5.2), not the default. MeshWorks then lists each mesh into them (ot._set_corner_inputs).'''
    vals = dict(slot_values(()), **{ANCHOR: True, MARGIN: 0.05})
    items = [(it.identifier, vals[it.name]) for it in ng.interface.items_tree
             if getattr(it, 'in_out', None) == 'INPUT' and it.name in vals]
    for o in bpy.data.objects:
        for m in getattr(o, 'modifiers', ()):
            ins = getattr(getattr(m, 'properties', None), 'inputs', None) if m.type == 'NODES' else None
            if ins is None or m.node_group is not ng:
                continue
            for ident, v in items:
                sock = getattr(ins, ident, None)
                if sock is not None and sock.value != v:
                    sock.value = v


_renewed = False   # ensure() put a new build on the file's modifiers: their inputs back on the defaults (renewed())


def ensure():
    '''The group: found by its version tag, the shipped one appended on first use. When VERSION moves on, the shipped
       one takes the older one's place (every modifier on it moved over, the old one and its helpers gone) — built in
       place, that held up the first cut in an older file 7 s; built only when there's no shipped one to take.'''
    global _renewed
    ng = next((g for g in bpy.data.node_groups if g.bl_idname == 'GeometryNodeTree'
               and 'mw_corners_version' in g and g.library is None), None)
    if ng is not None and ng['mw_corners_version'] == VERSION:
        return ng
    from . import bundled
    got = bundled.append(GROUP, 'mw_corners_version', VERSION)   # shipped built: its build took 1.45 s
    if got is None:
        _renewed = ng is not None
        return build(ng)
    if ng is not None:
        old, name = _subs_of(ng), ng.name
        ng.user_remap(got)
        bpy.data.node_groups.remove(ng)
        got.name = name
        _drop_unused(old)
        _users_to_defaults(got)
        _renewed = True
    return got


def drop_copy(ng):
    '''ng, a copy of the group nothing uses any more, removed with the helper groups only it used: an appended part's
       own ("MW Clean Corners.001", maybe an older build), its modifiers moved onto the file's group
       (ot._ensure_clean_corners) — 2026-12-04: left in, each File > Append of a cut part into a file with cuts of its
       own left 16 groups nothing needed (0.5 MB a saved file) till three saves later; MW Clean's copy already went
       (ot._merge_clean_groups). One still in use, or not one of ours, stays.'''
    if ng is None or ng.users or ng.library is not None or 'mw_corners_version' not in ng:
        return
    old = _subs_of(ng)
    bpy.data.node_groups.remove(ng)
    _drop_unused(old)


def renewed():
    '''Did ensure() just put a new build on the file's modifiers (their inputs on the defaults: MeshWorks lists
       every mesh into them again, ot._anchor_sync)? Asked once: the answer is cleared.'''
    global _renewed
    was, _renewed = _renewed, False
    return was
