"""Laser-cut birch plywood snowflake ornament.
Construction: one 3 mm Baltic-birch plywood blank, 6-fold symmetric outline (hex hub with hex cut-out,
six arms each with two pairs of 60-degree side branches and a diamond tip), sharp laser-cut walls with the
characteristic dark charred kerf, a 3 mm hanging hole in a ring at the top arm and a natural jute twine loop."""
import math, bpy, bmesh
import numpy as np
import xk
from mathutils import Matrix, Vector

META = dict(name="Wooden Snowflake Ornament", category="Tree Ornaments", real_size="90 mm across the points, 3 mm thick (plus ~35 mm twine loop)",
            description="Six-fold laser-cut birch plywood snowflake with charred cut edges, branched arms, hexagonal hub "
                        "and a jute twine hanger through a 3 mm hole.",
            reference="Laser-cut 3 mm Baltic birch plywood snowflake ornaments (typically 3-4 in / 75-100 mm), e.g. Epilog Sample Club plywood snowflakes")

mm = 0.001
T = 3.0 * mm

def birch_tex(n=512):
    rng = np.random.default_rng(5)
    y = np.linspace(0, 1, n)[:, None]
    x = np.linspace(0, 1, n)[None, :]
    warp = 0.012 * np.sin(x * 9 + 1.3) + 0.006 * np.sin(x * 23 + 0.4)
    g = np.sin((y + warp) * 2 * math.pi * 38) * 0.5 + 0.5
    g2 = np.sin((y + warp * 1.7) * 2 * math.pi * 97 + 2) * 0.5 + 0.5
    streak = rng.normal(0, 1, (n, 1))
    streak = np.convolve(streak[:, 0], np.ones(9) / 9, mode="same")[:, None]
    shade = 1 - 0.045 * g ** 3 - 0.025 * g2 + 0.03 * streak + 0.015 * rng.normal(0, 1, (n, n))
    base = np.array([0.80, 0.66, 0.48])
    img = np.ones((n, n, 4), np.float32)
    for c in range(3):
        img[..., c] = np.clip(base[c] * shade, 0, 1)
    return img

def box(name, cx, cy, length, width, ang, h=T):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, h / 2))
    o = bpy.context.active_object; o.name = name
    o.scale = (length, width, h)
    bpy.ops.object.transform_apply(scale=True)
    M = Matrix.Rotation(ang, 4, 'Z')
    for v in o.data.vertices:
        v.co = M @ (v.co + Vector((cx, cy, 0)))
    return o

def ngon(name, cx, cy, r, sides, rot, h=T, z0=0.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=r, depth=h, location=(0, 0, z0 + h / 2), rotation=(0, 0, rot))
    o = bpy.context.active_object; o.name = name
    bpy.ops.object.transform_apply(rotation=True)
    for v in o.data.vertices:
        v.co.x += cx; v.co.y += cy
    return o

def boolean(base, others, op):
    for o in others:
        md = base.modifiers.new("B", 'BOOLEAN'); md.operation = op; md.object = o; md.solver = 'EXACT'
        bpy.context.view_layer.objects.active = base
        bpy.ops.object.modifier_apply(modifier=md.name)
        bpy.data.objects.remove(o, do_unlink=True)

def build():
    birch = xk.image_mat("Birch plywood face", birch_tex(), rough=0.7)
    char = xk.mat("Laser charred edge", (0.075, 0.042, 0.022), rough=0.85)
    jute = xk.mat("Jute twine", (0.50, 0.37, 0.21), rough=0.95, sheen=0.4)

    parts = []
    hub = ngon("Hub", 0, 0, 13 * mm, 6, 0)
    for k in range(6):
        a = math.pi / 2 + k * math.pi / 3            # arm direction (first arm points +Y = hanging arm)
        # main arm: local x along the arm, rotated by a
        parts.append(box(f"Arm{k}", 22 * mm, 0, 30 * mm, 4.4 * mm, a))
        # side branches at +-60 deg, two pairs
        for (r0, ln, wd) in ((17 * mm, 12 * mm, 3.4 * mm), (28 * mm, 8.5 * mm, 3.0 * mm)):
            for s in (1, -1):
                b = math.radians(55) * s
                cx = r0 + math.cos(b) * ln / 2
                cy = math.sin(b) * ln / 2
                parts.append(box(f"Br{k}_{r0}_{s}", 0, 0, ln, wd, 0))
                o = parts[-1]
                M = Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(b, 4, 'Z')
                for v in o.data.vertices: v.co = M @ v.co
                # small diamond bud at each branch end
                ex, ey = r0 + math.cos(b) * ln, math.sin(b) * ln
                d = ngon(f"Bud{k}_{r0}_{s}", 0, 0, 2.4 * mm, 4, 0)
                M = Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation((ex, ey, 0)) @ Matrix.Rotation(b, 4, 'Z')
                for v in d.data.vertices: v.co = M @ v.co
                parts.append(d)
        # tip: ring with hanging hole on the top arm, diamond on the others
        if k == 0:
            parts.append(ngon("TipRing", 0, 40.5 * mm, 4.5 * mm, 40, 0))
        else:
            d = ngon(f"Tip{k}", 0, 0, 5.2 * mm, 4, 0)
            M = Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation((39.5 * mm, 0, 0)) @ Matrix.Scale(1.0, 4)
            for v in d.data.vertices: v.co = M @ v.co
            # elongate along arm
            parts.append(d)
        # small hexagonal dot between arms near the hub
        b = a + math.pi / 6
        parts.append(ngon(f"Dot{k}", 15.5 * mm * math.cos(b), 15.5 * mm * math.sin(b), 2.6 * mm, 6, b))
    boolean(hub, parts, 'UNION')
    # cut-outs: hexagonal window in the hub, six small triangles around it, hanging hole
    cuts = [ngon("HubHole", 0, 0, 6.5 * mm, 6, math.pi / 6, h=T * 3, z0=-T)]
    for k in range(6):
        a = math.pi / 2 + k * math.pi / 3
        cuts.append(ngon(f"Tri{k}", 10.0 * mm * math.cos(a), 10.0 * mm * math.sin(a), 1.6 * mm, 3, a + math.pi, h=T * 3, z0=-T))
    cuts.append(ngon("HangHole", 0, 40.5 * mm, 1.6 * mm, 24, 0, h=T * 3, z0=-T))
    boolean(hub, cuts, 'DIFFERENCE')
    sf = hub; sf.name = "Snowflake"
    # dissolve coplanar fragments for clean topology
    bm = bmesh.new(); bm.from_mesh(sf.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1), verts=bm.verts, edges=bm.edges)
    bm.to_mesh(sf.data); bm.free()
    # materials by face orientation + planar UVs for the faces
    sf.data.materials.clear(); sf.data.materials.append(birch); sf.data.materials.append(char)
    uv = sf.data.uv_layers.new(name="UVMap")
    for p in sf.data.polygons:
        p.material_index = 0 if abs(p.normal.z) > 0.9 else 1
        p.use_smooth = False
        for li in p.loop_indices:
            v = sf.data.vertices[sf.data.loops[li].vertex_index].co
            if p.material_index == 0:
                uv.data[li].uv = ((v.x + 0.046) / 0.092, (v.y + 0.046) / 0.092)
            else:
                uv.data[li].uv = (0.5, 0.5)
    # triangulate n-gons for clean export
    bm = bmesh.new(); bm.from_mesh(sf.data)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.to_mesh(sf.data); bm.free()

    # jute twine loop through the hanging hole (two plies twisted), knot and short tails above
    zc = T / 2
    hy = 40.5 * mm
    path = [(0, hy + 30 * mm, zc), (0, hy + 20 * mm, zc + 2.4 * mm), (0, hy + 6.5 * mm, zc + 2.5 * mm), (0, hy + 3.2 * mm, zc + 2.4 * mm),
            (0, hy + 0.6 * mm, zc + 1.6 * mm), (0, hy, zc), (0, hy + 0.6 * mm, zc - 1.6 * mm), (0, hy + 3.2 * mm, zc - 2.4 * mm),
            (0, hy + 6.5 * mm, zc - 2.5 * mm), (0, hy + 20 * mm, zc - 2.4 * mm), (0, hy + 30 * mm, zc)]
    # densify path with simple Catmull-Rom so the ply twist can follow it
    P = [Vector(p) for p in path]
    dense = []
    for i in range(len(P) - 1):
        p0 = P[max(i - 1, 0)]; p1 = P[i]; p2 = P[i + 1]; p3 = P[min(i + 2, len(P) - 1)]
        for j in range(12):
            t = j / 12
            dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    dense.append(P[-1])
    for ply in range(2):
        pts = []
        for i, c in enumerate(dense):
            tan = (dense[min(i + 1, len(dense) - 1)] - dense[max(i - 1, 0)]).normalized()
            side = Vector((1, 0, 0))
            nrm = tan.cross(side).normalized()
            ph = ply * math.pi + i * 0.55
            pts.append(tuple(c + (side * math.cos(ph) + nrm * math.sin(ph)) * 0.38 * mm))
        xk.tube(f"Jute_{ply}", pts, 0.5 * mm, jute, res=2, bevel_res=2)
    xk.prim("uv_sphere", "JuteKnot", jute, loc=(0, hy + 30.5 * mm, zc), radius=1.8 * mm, scale=(1, 1.2, 1), segments=14, ring_count=8)
    for s in (1, -1):
        xk.tube(f"JuteTail_{s}", [(0, hy + 31.5 * mm, zc), (s * 1.5 * mm, hy + 34 * mm, zc + s * 0.5 * mm), (s * 2.5 * mm, hy + 37 * mm, zc)],
                0.75 * mm, jute, res=4, bevel_res=2)

    # hang upright: snowflake plane -> XZ, bottom point on Z=0
    root = xk.parent_all("WoodenSnowflake")
    root.rotation_euler = (math.pi / 2, 0, 0)
    bpy.context.view_layer.update()
    mn = min((o.matrix_world @ v.co).z for o in [sf] for v in o.data.vertices)
    root.location = (0, T / 2, -mn)
