'''Smart Rim (Ryuu, 2026-11-13, his two unioned spheres with a wonky seam): straighten a cut's rim loop. Laplacian pull
toward each vert's two loop-neighbours + plane pull toward the loop's own local plane (SVD fit through its verts),
capped per pass to a fraction of the shortest adjacent edge so the sphere shading doesn't tear. Several passes.

Works on anything the user has edge-selected: a boolean seam between two shapes (two unioned spheres), a circular cut's
rim in a sphere (where Alt+A Align is view-based and inaccurate, his 11-13), or any other wobbly ring. Handles several
disconnected rim loops in one go, and open arcs (endpoints kept fixed).

Separate from Smart Offset by design — Ryuu, 2026-11-13: "Straighten is one thing, cannot be combined, because you may
want to straighten it by yourself".'''
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector


def _walk_loops(sel_verts, sel_edges):
    '''Walk the selected edges into ordered loops. One loop = one ordered list of verts;
       a closed loop ends where it started (not listed twice), an open arc runs from one
       endpoint to the other. Returns (loops, closed_flags).'''
    sv = set(sel_verts)
    se = set(sel_edges)
    adj = {}
    for e in se:
        for v in e.verts:
            if v in sv:
                adj.setdefault(v, []).append(e)

    loops = []
    closed = []
    visited_edges = set()

    def walk_from(start, start_edge):
        ordered = [start]
        came = start_edge
        current = start_edge.other_vert(start)
        while True:
            ordered.append(current)
            next_edge = None
            for e in adj.get(current, ()):
                if e is came or e in visited_edges:
                    continue
                next_edge = e
                break
            if next_edge is None:
                return ordered, False
            visited_edges.add(came)
            if next_edge.other_vert(current) is ordered[0]:
                visited_edges.add(next_edge)
                return ordered, True
            came = next_edge
            current = next_edge.other_vert(current)
            if len(ordered) > len(sv) * 2:
                return ordered, False

    endpoints = [v for v in sv if len(adj.get(v, ())) == 1]
    for v0 in endpoints:
        starts = [e for e in adj[v0] if e not in visited_edges]
        if not starts:
            continue
        ordered, is_closed = walk_from(v0, starts[0])
        loops.append(ordered)
        closed.append(is_closed)

    for v0 in sv:
        if any(e not in visited_edges for e in adj.get(v0, ())):
            start_edge = next(e for e in adj[v0] if e not in visited_edges)
            ordered, is_closed = walk_from(v0, start_edge)
            loops.append(ordered)
            closed.append(is_closed)

    return loops, closed


def _fit_plane(coords_np):
    '''SVD plane fit through 3D points. Returns (centroid, normal).'''
    centroid = coords_np.mean(axis=0)
    centered = coords_np - centroid
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[np.argmin(s)]
    n = np.linalg.norm(normal)
    if n > 0:
        normal = normal / n
    return Vector(centroid.tolist()), Vector(normal.tolist())


def _relax_loop(loop, closed, passes, lap_w, plane_w, cap_frac):
    '''In-place relax of one loop: Laplacian pull toward neighbour midpoints + plane pull
       toward the loop's SVD plane, capped per vert to a fraction of its shortest adjacent
       edge. Open arcs keep their endpoints fixed.'''
    n = len(loop)
    if n < 3:
        return
    for _ in range(passes):
        coords = np.array([v.co for v in loop])
        centroid, normal = _fit_plane(coords)
        new_cos = []
        for i, v in enumerate(loop):
            if not closed and (i == 0 or i == n - 1):
                new_cos.append(v.co.copy())
                continue
            vn = loop[(i - 1) % n]
            vp = loop[(i + 1) % n]
            lap = (vn.co + vp.co) * 0.5
            d = (v.co - centroid).dot(normal)
            plane = v.co - d * normal
            target = v.co + lap_w * (lap - v.co) + plane_w * (plane - v.co)
            delta = target - v.co
            cap = cap_frac * min((vn.co - v.co).length, (vp.co - v.co).length)
            if cap > 0 and delta.length > cap:
                delta = delta.normalized() * cap
            new_cos.append(v.co + delta)
        for i, v in enumerate(loop):
            v.co = new_cos[i]


class MESHWORKS_OT_smart_rim(bpy.types.Operator):
    '''Straighten the picked rim: relax its edges'''
    # (Laplacian + plane relax on the picked edges)
    bl_idname = 'meshworks.smart_rim'
    bl_label = 'Smart Rim'
    bl_options = {'REGISTER', 'UNDO'}

    passes: bpy.props.IntProperty(name='Passes', default=20, min=1, max=80,
                                   description='How many relax passes to run')
    strength: bpy.props.FloatProperty(name='Strength', default=1.0, min=0.0, max=1.0,
                                       description='Overall relax strength (0 = no change, 1 = full)')
    # The four below are off by default: each can pull verts off a curved (sphere) surface, Match Density can also
    # break a later offset. (Their tooltips ran past the 60-character line: 0.4 round 1.)
    match_density: bpy.props.BoolProperty(name='Match Density', default=False,
                                           description='Drop extra rim verts (can pull verts off a curved surface)')
    flatten: bpy.props.BoolProperty(name='Flatten', default=False,
                                     description='Snap the verts onto the best-fit plane')
    even_space: bpy.props.BoolProperty(name='Even Space', default=False,
                                        description='Space the verts evenly along the loop')
    fit_circle: bpy.props.BoolProperty(name='Fit Circle', default=False,
                                        description='Fit the verts onto the best-fit circle')

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return (context.mode == 'EDIT_MESH' and o is not None and o.type == 'MESH'
                and o.data.total_edge_sel > 0)

    def execute(self, context):
        obj = context.edit_object
        bm = bmesh.from_edit_mesh(obj.data)
        sel_verts = [v for v in bm.verts if v.select]
        sel_edges = [e for e in bm.edges if e.select]
        if not sel_edges:
            self.report({'WARNING'}, 'Smart Rim: pick the rim edges first')
            return {'CANCELLED'}
        loops, closed = _walk_loops(sel_verts, sel_edges)
        if not loops:
            self.report({'WARNING'}, 'Smart Rim: the selection is not a rim')
            return {'CANCELLED'}

        # MINIMAL mode: just project each vert onto the fitted circle at the MAX radius (the real seam
        # size — mean shrinks because of outliers), at evenly spaced angles. No smoothing, no
        # unsubdivide, no LoopTools — nothing that pulls the diameter in. Done in one pass.
        if self.fit_circle:
            n_loops_done = 0
            for loop, is_closed in zip(loops, closed):
                if not is_closed or len(loop) < 3:
                    continue
                coords = np.array([v.co for v in loop])
                centroid, normal = _fit_plane(coords)
                nx = Vector((1, 0, 0)) if abs(normal.x) < 0.9 else Vector((0, 1, 0))
                u = normal.cross(nx).normalized()
                v_axis = normal.cross(u).normalized()
                # Keep the ACTUAL seam size — use the max distance, not the mean
                radius = max((v.co - centroid).length for v in loop)
                n = len(loop)
                if self.even_space:
                    d0 = loop[0].co - centroid
                    a0 = math.atan2(d0.dot(v_axis), d0.dot(u))
                    angles = [a0 + 2.0 * math.pi * i / n for i in range(n)]
                else:
                    angles = []
                    for v in loop:
                        d = v.co - centroid
                        angles.append(math.atan2(d.dot(v_axis), d.dot(u)))
                for v, ang in zip(loop, angles):
                    v.co = centroid + u * (math.cos(ang) * radius) + v_axis * (math.sin(ang) * radius)
                n_loops_done += 1
            bmesh.update_edit_mesh(obj.data)
            self.report({'INFO'}, F'Smart Rim: projected {n_loops_done} loop(s) onto circle (radius preserved)')
            return {'FINISHED'}

        # Legacy path (fit_circle off): keep the Laplacian + Flatten + LoopTools chain below

        # Measure each loop's ORIGINAL radius (before any pass touches it) so Pass 2 can project
        # verts back onto a circle of the real sphere-intersection size. Laplacian pass shrinks
        # closed loops, so a radius measured afterwards would already be too small.
        original_radius = {}
        for i, (loop, is_closed) in enumerate(zip(loops, closed)):
            if is_closed and len(loop) >= 3:
                coords = np.array([v.co for v in loop])
                cen, nrm = _fit_plane(coords)
                # Max radius — the real intersection circle, not the shrunken mean after outliers
                original_radius[i] = max((v.co - cen).length for v in loop)

        # Pass 0: match density — drop excess rim verts so they roughly match the sphere's edge density.
        # Target = circumference / avg adjacent-face edge length. Reduce via unsubdivide iterations.
        reduced_from = reduced_to = 0
        if self.match_density:
            for loop, is_closed in zip(loops, closed):
                if not is_closed or len(loop) < 8:
                    continue
                # Circumference along the loop
                n = len(loop)
                circ = sum((loop[(i + 1) % n].co - loop[i].co).length for i in range(n))
                # Avg edge length on faces adjacent to the loop (excluding loop edges themselves)
                loop_verts = set(loop)
                loop_edges = set()
                for i in range(n):
                    v0, v1 = loop[i], loop[(i + 1) % n]
                    for e in v0.link_edges:
                        if e.other_vert(v0) is v1:
                            loop_edges.add(e)
                            break
                adj_edges = set()
                for v in loop_verts:
                    for e in v.link_edges:
                        if e not in loop_edges:
                            adj_edges.add(e)
                if not adj_edges:
                    continue
                avg_adj = sum(e.calc_length() for e in adj_edges) / len(adj_edges)
                if avg_adj <= 0:
                    continue
                target = max(8, int(circ / avg_adj))
                if target < n:
                    iters = int(math.log2(n / target))
                    if iters > 0:
                        reduced_from += n
                        # Select only this loop for unsubdivide
                        for e in bm.edges: e.select = False
                        for v in bm.verts: v.select = False
                        for e in loop_edges:
                            e.select = True
                        for v in loop_verts:
                            v.select = True
                        bmesh.update_edit_mesh(obj.data)
                        try:
                            bpy.ops.mesh.unsubdivide(iterations=iters)
                        except Exception as e:
                            print(F'MeshWorks Smart Rim: unsubdivide failed: {e}')
                        # Re-walk the loop (verts changed)
                        bm = bmesh.from_edit_mesh(obj.data)
                        new_sel_verts = [v for v in bm.verts if v.select]
                        new_sel_edges = [e for e in bm.edges if e.select]
                        new_loops, new_closed = _walk_loops(new_sel_verts, new_sel_edges)
                        if new_loops:
                            loops, closed = new_loops, new_closed
                            reduced_to += sum(len(l) for l in new_loops)
                        break  # (only one loop handled per unsubdivide call)

        # Pass 1: Laplacian + plane relax (own code)
        lap_w = 0.5 * self.strength
        plane_w = 0.3 * self.strength
        for loop, is_closed in zip(loops, closed):
            _relax_loop(loop, is_closed, self.passes, lap_w, plane_w, cap_frac=0.5)

        # Pass 1b: hard snap every vert to its loop's SVD plane — edge-on side view should read as a single line
        if self.flatten:
            for loop, is_closed in zip(loops, closed):
                if len(loop) < 3:
                    continue
                coords = np.array([v.co for v in loop])
                centroid, normal = _fit_plane(coords)
                for v in loop:
                    d = (v.co - centroid).dot(normal)
                    v.co = v.co - d * normal
        bmesh.update_edit_mesh(obj.data)

        # Pass 2: LoopTools Circle (projects to best-fit circle, flatten) — only on CLOSED loops
        # Pass 3: LoopTools Space (even spacing along the loop), else Blender's own Space Edge Loops Evenly
        # Pass 2: direct circle projection — preserves the MEAN radius so the sphere's seam diameter
        # doesn't shrink (Laplacian + LoopTools Circle both shrink closed loops, which distorts the
        # sphere's shading at the seam). Verts land at even angles around the fitted circle.
        spaced = False
        if self.fit_circle:
            # Re-fetch loops after unsubdivide changed indices
            bm = bmesh.from_edit_mesh(obj.data)
            sv = [v for v in bm.verts if v.select]
            se = [e for e in bm.edges if e.select]
            loops_now, closed_now = _walk_loops(sv, se)
            for i, (loop, is_closed) in enumerate(zip(loops_now, closed_now)):
                if not is_closed or len(loop) < 3:
                    continue
                coords = np.array([v.co for v in loop])
                centroid, normal = _fit_plane(coords)
                # Plane basis
                nx = Vector((1, 0, 0)) if abs(normal.x) < 0.9 else Vector((0, 1, 0))
                u = normal.cross(nx).normalized()
                v_axis = normal.cross(u).normalized()
                # Use the ORIGINAL radius measured before any pass shrank the loop
                radius = original_radius.get(i)
                if radius is None:
                    radius = max((v.co - centroid).length for v in loop)
                # Keep each vert's existing angle around the circle, just project to constant radius
                # (If even_space is on, override with equal-angle spacing)
                n = len(loop)
                if self.even_space:
                    # Equal angles starting from the first vert's current angle
                    d0 = loop[0].co - centroid
                    a0 = math.atan2(d0.dot(v_axis), d0.dot(u))
                    angles = [a0 + 2.0 * math.pi * i / n for i in range(n)]
                else:
                    angles = []
                    for v in loop:
                        d = v.co - centroid
                        angles.append(math.atan2(d.dot(v_axis), d.dot(u)))
                for v, ang in zip(loop, angles):
                    v.co = centroid + u * (math.cos(ang) * radius) + v_axis * (math.sin(ang) * radius)
            bmesh.update_edit_mesh(obj.data)
            spaced = self.even_space   # (the equal angles above)
        elif self.even_space and any(closed):
            # No circle fit but even spacing requested — LoopTools Space when it's on, else Blender's own Space Edge
            # Loops Evenly (5.2 and 5.3). — 2026-11-19: without LoopTools Even Space did nothing yet the report said
            # Space (hasattr(bpy.ops.mesh, ...) is True for any name)
            mesh_ops = dir(bpy.ops.mesh)
            if 'looptools_space' in mesh_ops:
                try:
                    spaced = 'FINISHED' in bpy.ops.mesh.looptools_space(input='selected', interpolation='cubic',
                                                                         influence=100.0 * self.strength)
                except Exception as e:
                    print(F'MeshWorks Smart Rim: looptools_space failed: {e}')
            if not spaced and 'space_edge_loops_evenly' in mesh_ops:
                try:
                    spaced = 'FINISHED' in bpy.ops.mesh.space_edge_loops_evenly(factor=self.strength)
                except Exception as e:
                    print(F'MeshWorks Smart Rim: space_edge_loops_evenly failed: {e}')

        n_loops = len(loops)
        n_verts = sum(len(l) for l in loops)
        if self.even_space and not spaced:
            self.report({'WARNING'}, 'Smart Rim: Even Space could not run' if any(closed)
                        else 'Smart Rim: Even Space needs a closed rim')
            return {'FINISHED'}
        bits = []
        if self.match_density and reduced_from: bits.append(F'Density ({reduced_from}→{reduced_to})')
        if self.flatten: bits.append('Flatten')
        if self.fit_circle: bits.append('Circle')
        if spaced: bits.append('Space')
        tag = ' + ' + ' + '.join(bits) if bits else ''
        self.report({'INFO'}, F'Smart Rim{tag}: {n_verts} verts in {n_loops} loop(s)')
        return {'FINISHED'}


def register():
    bpy.utils.register_class(MESHWORKS_OT_smart_rim)


def unregister():
    bpy.utils.unregister_class(MESHWORKS_OT_smart_rim)
