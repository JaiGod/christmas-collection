"""Standing reindeer figurine on a turned wooden base.
Reference: tabletop reindeer figurines (~10 in tall incl. antlers) sculpted to real caribou proportions:
stocky barrel body, legs ~half the shoulder height, short tail, pale neck mane / rump patch, broad cloven
hooves, and asymmetric antlers with a forward brow tine ("shovel"), bez tine, back tine and palmate top tines."""
import math, bmesh
from mathutils import Vector, Matrix, Quaternion
import bpy
import xk

META = dict(name="Reindeer Figurine", category="Figurines",
            real_size="approx. 26 cm tall x 20 cm long (10 in), on 18 x 9 cm base",
            description="Hand-painted resin reindeer standing on an oval walnut plinth: caribou proportions, cream neck mane "
                        "and rump patch, cloven hooves, branching antlers with brow tines.",
            reference="Tabletop resin/wood reindeer figurines (~10 in) modelled on caribou (Rangifer tarandus) anatomy")

BASE_H = 0.022


def ellipsoid(bm, c, r, rot=None, seg=16, rings=10):
    g = bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=1.0)
    vs = g["verts"]
    M = Matrix.Diagonal((r[0], r[1], r[2], 1.0))
    if rot is not None: M = rot.to_matrix().to_4x4() @ M
    M = Matrix.Translation(c) @ M
    bmesh.ops.transform(bm, matrix=M, verts=vs)


def capsule(bm, a, b, ra, rb=None, n=8):
    """Chain of spheres from a to b (tapered radius) - fused later by voxel remesh."""
    rb = ra if rb is None else rb
    a = Vector(a); b = Vector(b)
    L = (b - a).length
    k = max(2, int(L / (min(ra, rb) * 0.5)) + 1)
    for i in range(k + 1):
        t = i / k
        r = ra + (rb - ra) * t
        ellipsoid(bm, a.lerp(b, t), (r, r, r), seg=12, rings=8)


def taper_tube(name, pts, radii, m, res=8):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = 1.0; cu.bevel_resolution = 3; cu.resolution_u = res; cu.use_fill_caps = True
    sp = cu.splines.new('BEZIER'); sp.bezier_points.add(len(pts) - 1)
    for bp, p, r in zip(sp.bezier_points, pts, radii):
        bp.co = p; bp.radius = r; bp.handle_left_type = bp.handle_right_type = 'AUTO'
    o = xk.link(bpy.data.objects.new(name, cu)); o.data.materials.append(m)
    return xk.to_mesh(o)


def build():
    hide_m = bpy.data.materials.new("Reindeer coat")
    hide_m.use_nodes = True
    nt = hide_m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65
    hoof = xk.mat("Hoof", (0.025, 0.02, 0.018), rough=0.35, coat=0.3)
    eye = xk.mat("Eye", (0.01, 0.008, 0.006), rough=0.05, coat=1.0)
    nose = xk.mat("Nose leather", (0.04, 0.03, 0.028), rough=0.45)
    antler_m = xk.mat("Antler", (0.15, 0.095, 0.055), rough=0.6)
    wood = xk.mat("Walnut base", (0.09, 0.045, 0.022), rough=0.35, coat=0.4)

    z = BASE_H
    bm = bmesh.new()
    # body barrel + chest + rump (x forward)
    ellipsoid(bm, Vector((0.0, 0, z + 0.088)), (0.064, 0.034, 0.033))
    ellipsoid(bm, Vector((0.045, 0, z + 0.088)), (0.032, 0.030, 0.036))          # chest/shoulder
    ellipsoid(bm, Vector((-0.050, 0, z + 0.093)), (0.030, 0.031, 0.030))         # rump
    ellipsoid(bm, Vector((0.040, 0, z + 0.108)), (0.026, 0.022, 0.020))          # withers hump
    # neck sloping up and forward
    capsule(bm, (0.055, 0, z + 0.100), (0.092, 0, z + 0.148), 0.026, 0.018)
    # neck mane / dewlap hanging under the throat
    ellipsoid(bm, Vector((0.075, 0, z + 0.100)), (0.020, 0.016, 0.022),
              rot=Quaternion((0, 1, 0), math.radians(-35)))
    # head: cranium + long muzzle angled down
    ellipsoid(bm, Vector((0.100, 0, z + 0.158)), (0.023, 0.017, 0.018))
    capsule(bm, (0.104, 0, z + 0.154), (0.137, 0, z + 0.140), 0.0145, 0.0115)
    # ears
    for s in (-1, 1):
        ellipsoid(bm, Vector((0.093, s * 0.020, z + 0.170)), (0.010, 0.0035, 0.005),
                  rot=Quaternion((1, 0, 0), s * math.radians(-30)))
    # tail
    ellipsoid(bm, Vector((-0.080, 0, z + 0.104)), (0.010, 0.007, 0.006), rot=Quaternion((0, 1, 0), math.radians(30)))
    # legs: front (straight, knee) and hind (hock bends back)
    legs = []
    for s in (-1, 1):
        y = s * 0.017
        # front leg: upper arm -> knee -> fetlock -> pastern
        capsule(bm, (0.048, y, z + 0.080), (0.050, y, z + 0.045), 0.014, 0.0072)
        capsule(bm, (0.050, y, z + 0.045), (0.052, y, z + 0.012), 0.0068, 0.0055)
        capsule(bm, (0.052, y, z + 0.012), (0.056, y, z + 0.005), 0.0052, 0.0050)
        legs.append((0.058, y))
        # hind leg: thigh -> hock -> cannon -> pastern
        capsule(bm, (-0.050, y, z + 0.088), (-0.058, y, z + 0.052), 0.017, 0.009)
        capsule(bm, (-0.058, y, z + 0.052), (-0.068, y, z + 0.040), 0.0085, 0.0068)
        capsule(bm, (-0.068, y, z + 0.040), (-0.062, y, z + 0.012), 0.0064, 0.0055)
        capsule(bm, (-0.062, y, z + 0.012), (-0.058, y, z + 0.005), 0.0052, 0.0050)
        legs.append((-0.056, y))
    body = xk.from_bmesh("Reindeer", bm, hide_m)
    md = body.modifiers.new("Remesh", 'REMESH'); md.mode = 'VOXEL'; md.voxel_size = 0.0016
    md2 = body.modifiers.new("Smooth", 'SMOOTH'); md2.iterations = 6; md2.factor = 0.6
    xk.apply_mods(body)
    xk.shade_smooth(body)
    # vertex colours: brown back, darker legs, cream belly/mane/rump patch
    me = body.data
    ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    brown = Vector((0.16, 0.085, 0.040)); dark = Vector((0.07, 0.040, 0.022)); cream = Vector((0.62, 0.55, 0.44))
    for v in me.vertices:
        x, yv, zz = v.co
        h = zz - z
        c = brown.copy()
        if h < 0.055: c = dark.lerp(brown, max(0.0, min(1.0, (h - 0.03) / 0.025)))       # legs darker
        belly = max(0.0, min(1.0, (z + 0.070 - zz) / 0.012)) if -0.06 < x < 0.04 and abs(yv) < 0.022 and h > 0.058 else 0.0
        mane = 0.0
        if 0.055 < x < 0.10 and 0.075 < h < 0.140:
            # underside / front of neck -> cream
            mane = max(0.0, min(1.0, ((x - 0.055) * 1.2 - (h - 0.075) * 0.55 + 0.004) / 0.012))
        rump = max(0.0, min(1.0, (-0.070 - x) / 0.010)) if h > 0.07 else 0.0
        muzzle = max(0.0, min(1.0, (x - 0.122) / 0.008)) * 0.5
        sock = 1.0 if 0.004 < h < 0.013 else 0.0
        k = max(belly, mane, rump, muzzle, sock)
        c = c.lerp(cream, k)
        ca.data[v.index].color = (c.x, c.y, c.z, 1.0)
    me.color_attributes.active_color = ca

    # cloven hooves: two toes per foot
    for (hx, hy) in legs:
        for t in (-1, 1):
            o = xk.prim("uv_sphere", "Hoof", hoof, loc=(hx + 0.003, hy + t * 0.0032, z + 0.004), radius=1.0,
                        segments=16, ring_count=8, scale=(0.0070, 0.0036, 0.0045))
    # eyes + nose
    for s in (-1, 1):
        xk.prim("uv_sphere", "Eye", eye, loc=(0.109, s * 0.0155, z + 0.163), radius=0.0028, segments=12, ring_count=8)
    xk.prim("uv_sphere", "Nose", nose, loc=(0.1475, 0, z + 0.1385), radius=1.0, segments=16, ring_count=8,
            scale=(0.0045, 0.0085, 0.0060))

    # antlers: main beam sweeps back-up-out then forward at the top; tines branch off
    for s in (-1, 1):
        def P(x, y, zz): return (x, s * y, z + zz)
        base = P(0.098, 0.012, 0.172)
        beam = [base, P(0.092, 0.020, 0.188), P(0.078, 0.034, 0.205), P(0.070, 0.044, 0.222),
                P(0.074, 0.050, 0.238), P(0.088, 0.050, 0.248), P(0.100, 0.046, 0.252)]
        taper_tube("AntlerBeam", beam, [0.0042, 0.0038, 0.0034, 0.0030, 0.0026, 0.0022, 0.0012], antler_m)
        # burr (pedicle ring)
        xk.prim("torus", "Burr", antler_m, loc=base, major_radius=0.0048, minor_radius=0.0016,
                major_segments=16, minor_segments=6)
        # brow tine reaching forward over the face (larger on one side, like real caribou "shovel")
        big = s > 0
        brow = [P(0.094, 0.017, 0.182), P(0.106, 0.017, 0.188), P(0.120, 0.012 if big else 0.016, 0.186),
                P(0.130, 0.008 if big else 0.014, 0.180)]
        taper_tube("BrowTine", brow, [0.0026, 0.0022, 0.0016 if big else 0.0012, 0.0006], antler_m)
        if big:  # palmate shovel: short side prongs
            taper_tube("Shovel", [P(0.118, 0.012, 0.186), P(0.126, 0.002, 0.184)], [0.0012, 0.0005], antler_m)
        # bez tine
        taper_tube("BezTine", [P(0.082, 0.030, 0.200), P(0.096, 0.034, 0.210), P(0.108, 0.034, 0.212)],
                   [0.0022, 0.0016, 0.0006], antler_m)
        # back tine
        taper_tube("BackTine", [P(0.071, 0.042, 0.220), P(0.060, 0.046, 0.230), P(0.054, 0.048, 0.240)],
                   [0.0020, 0.0014, 0.0006], antler_m)
        # top palm tines
        for (dx, dy, dz) in ((0.000, 0.006, 0.018), (0.008, 0.000, 0.016), (0.014, -0.004, 0.010)):
            st = Vector(P(0.082 + dx * 0.4, 0.050, 0.246))
            en = Vector(P(0.082 + dx, 0.050 + dy, 0.246 + dz))
            mid = st.lerp(en, 0.5) + Vector((0, 0, 0.002))
            taper_tube("TopTine", [tuple(st), tuple(mid), tuple(en)], [0.0018, 0.0013, 0.0005], antler_m)

    # oval walnut plinth with ogee edge
    prof = [(0, 0), (0.090, 0), (0.092, 0.003), (0.092, 0.008), (0.088, 0.012), (0.085, 0.016),
            (0.084, 0.020), (0.082, BASE_H), (0, BASE_H)]
    pl = xk.lathe("Plinth", prof, wood, segments=96)
    pl.data.transform(Matrix.Diagonal((1.0, 0.52, 1.0, 1.0)))

    # centre the bounding box on X/Y (resting on Z=0 already)
    xs = []; ys = []
    for o in bpy.context.scene.objects:
        if o.type == 'MESH':
            for v in o.data.vertices:
                w = o.matrix_world @ v.co; xs.append(w.x); ys.append(w.y)
    cx = (min(xs) + max(xs)) / 2; cy = (min(ys) + max(ys)) / 2
    for o in bpy.context.scene.objects:
        if o.type == 'MESH' and o.parent is None:
            o.location.x -= cx; o.location.y -= cy
