"""Glass mug of mulled wine: 300 ml straight-sided heat-resistant glass mug with D handle,
dark red wine with meniscus, floating orange wheel (peel / pith / segment texture), star anise pods, cinnamon quill."""
import math, random, bmesh
import numpy as np
from mathutils import Matrix, Vector
import xk

META = dict(name="Mug of Mulled Wine", category="Food & Drink", real_size="80 mm dia x 95 mm glass mug (~300 ml), 115 mm wide with handle",
            description="Heat-resistant glass mug of mulled wine (Gluehwein) with a floating orange wheel, star anise and a cinnamon quill.",
            reference="Typical 10 oz borosilicate / Irish-style glass mug (~80 mm dia, ~95 mm tall, 2.5 mm walls, solid glass D handle); "
                      "navel orange ~65 mm dia, 5 mm slice; star anise ~30 mm across with 8 boat-shaped carpels; Ceylon cinnamon quill")

H, RO, WALL, BASE = 0.095, 0.040, 0.0025, 0.008
FILL = 0.076
RI = RO - WALL

def cinnamon_stick(name, length, radius, m, turns=2.3, seed=1):
    rnd = random.Random(seed)
    t_bark, n, nz = 0.0007, 90, 14
    ph = [rnd.uniform(0, 6.28) for _ in range(2)]
    outer, inner = [], []
    for i in range(n + 1):
        f = i / n; th = f * turns * 2 * math.pi
        r = radius * (0.35 + 0.65 * f) + 0.00012 * math.sin(th * 9 + ph[0])
        outer.append((r, th)); inner.append((r - t_bark, th))
    bm = bmesh.new(); rings = []
    for k in range(nz + 1):
        z = length * k / nz; wob = 1 + 0.03 * math.sin(z * 90 + ph[1])
        rings.append([bm.verts.new((r * wob * math.cos(th), r * wob * math.sin(th), z)) for (r, th) in outer + inner[::-1]])
    m_ = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for i in range(m_):
            j = (i + 1) % m_; bm.faces.new((a[i], a[j], b[j], b[i]))
    for row, flip in ((rings[0], True), (rings[-1], False)):
        for i in range(n):
            q = (row[i], row[i + 1], row[m_ - 2 - i], row[m_ - 1 - i]); bm.faces.new(q[::-1] if flip else q)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def orange_texture(n=512, segs=11):
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2 - 1; v = (y + 0.5) / n * 2 - 1
    r = np.hypot(u, v); a = np.arctan2(v, u)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    rng = np.random.default_rng(3)
    # flesh: juicy orange with radial juice-vesicle streaks
    streak = 0.88 + 0.12 * np.sin(a * 220 + 9 * np.sin(r * 23)) * (0.6 + 0.4 * rng.random((n, n)))
    flesh = np.stack([0.85 * streak, 0.2 * streak, 0.012 * streak], -1)
    img[..., :3] = flesh
    # white segment membranes and central core
    seg = np.abs(((a / (2 * np.pi) * segs) % 1) - 0.5)       # 0.5 at membrane
    memb = (seg > 0.47) & (r > 0.12)
    pith_c = (0.82, 0.72, 0.48)
    img[memb, :3] = pith_c
    img[r < 0.13, :3] = pith_c
    img[(r > 0.84) & (r <= 0.93), :3] = pith_c                  # albedo (white pith)
    img[r > 0.93, :3] = (0.80, 0.14, 0.00)                       # zest
    img[(r > 0.83) & (r <= 0.845), :3] = (0.8, 0.3, 0.05)       # translucent rim of flesh
    return img

def orange_wheel(name, R, T, m):
    o = xk.prim("cylinder", name, m, vertices=96, radius=R, depth=T)
    me = o.data
    uv = me.uv_layers[0] if len(me.uv_layers) else me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = (co.x / R * 0.5 + 0.5, co.y / R * 0.5 + 0.5)
    xk.bevel(o, 0.0008, 2, 40)
    return o

def star_anise(name, m_pod, m_seed, size=0.03, seed=0):
    """8 boat-shaped carpels radiating from a woody centre, each split open on top showing a glossy seed."""
    rnd = random.Random(seed)
    L = size / 2 * 0.78
    bm = bmesh.new(); bs = bmesh.new()
    n = 8
    for i in range(n):
        ang = 2 * math.pi * i / n + rnd.uniform(-0.06, 0.06)
        tmp = bmesh.new()
        bmesh.ops.create_uvsphere(tmp, u_segments=16, v_segments=10, radius=1.0)
        for v in tmp.verts:
            x, y, z = v.co
            xx = (x + 1) / 2                                   # 0 at centre end, 1 at tip
            taper = 1 - 0.85 * xx ** 1.6
            y *= taper; z *= taper * (0.9 if z > 0 else 1.0)
            if z > 0: z -= 0.75 * z * math.exp(-(y / 0.32) ** 2)   # open seam along the top
            v.co = (xx * L + 0.0022, y * 0.0032, z * 0.0034 + 0.0034 + 0.0012 * xx ** 2)  # tips curl up slightly
        bmesh.ops.transform(tmp, matrix=Matrix.Rotation(ang, 4, 'Z'), verts=tmp.verts)
        me = bpy_tmp_mesh(tmp)
        bm.from_mesh(me); _rm(me)
        sm = (Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((L * 0.40 + 0.0022, 0, 0.0047))
              @ Matrix.Diagonal((0.0022, 0.0014, 0.0009, 1)))
        bmesh.ops.create_uvsphere(bs, u_segments=12, v_segments=8, radius=1.0, matrix=sm)
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0,
                              matrix=Matrix.Translation((0, 0, 0.0034)) @ Matrix.Diagonal((0.0032, 0.0032, 0.0028, 1)))
    pod = xk.from_bmesh(name, bm, m_pod)
    sd = xk.from_bmesh(name + " seeds", bs, m_seed)
    sd.parent = pod
    return pod

import bpy
def bpy_tmp_mesh(b):
    me = bpy.data.meshes.new("_t"); b.to_mesh(me); b.free(); return me
def _rm(me): bpy.data.meshes.remove(me)

def build():
    glass = xk.mat("Glass clear", (0.97, 0.99, 0.98), rough=0.02, trans=1.0, ior=1.5)
    wine = xk.mat("Mulled wine", (0.42, 0.02, 0.05), rough=0.04, trans=1.0, ior=1.34)
    orange = xk.image_mat("Orange slice", orange_texture(), rough=0.35)
    pod = xk.mat("Star anise pod", (0.19, 0.07, 0.03), rough=0.78)
    seedm = xk.mat("Star anise seed", (0.33, 0.14, 0.05), rough=0.2, coat=0.5)
    bark = xk.mat("Cinnamon bark", (0.15, 0.055, 0.02), rough=0.82)

    # --- mug body
    prof = [(0, 0.0004), (RO - 0.004, 0.0), (RO - 0.001, 0.001), (RO, 0.004), (RO, H - 0.0012),
            (RO - 0.0004, H - 0.0001), (RO - WALL / 2, H), (RI + 0.0004, H - 0.0001), (RI, H - 0.0012),
            (RI, BASE + 0.004), (RI - 0.0012, BASE + 0.0009), (RI - 0.004, BASE), (0, BASE - 0.0004)]
    xk.lathe("Mug", prof, glass, segments=96)
    # --- solid glass D handle, ends fused into the wall
    pts = [(RO - 0.002, 0, 0.081), (RO + 0.014, 0, 0.084), (RO + 0.027, 0, 0.072), (RO + 0.030, 0, 0.052),
           (RO + 0.025, 0, 0.032), (RO + 0.012, 0, 0.023), (RO - 0.002, 0, 0.024)]
    h = xk.tube("Handle", pts, 0.0055, glass, res=10, bevel_res=5)
    xk.shade_smooth(h)

    # --- wine with meniscus
    g = 0.0002
    lp = [(0, BASE - 0.0002), (RI - 0.004, BASE + g), (RI - 0.0012 - g, BASE + 0.0009), (RI - g, BASE + 0.004),
          (RI - g, FILL + 0.001), (RI - 0.0015, FILL + 0.0002), (0, FILL)]
    xk.lathe("Wine", lp, wine, segments=96)

    # --- orange wheel floating, ~1/3 above the surface
    ow = orange_wheel("Orange slice", 0.028, 0.005, orange)
    ow.location = (0.006, 0.006, FILL + 0.0008); ow.rotation_euler = (math.radians(4), math.radians(-3), 0.4)

    # --- star anise resting on the orange wheel
    s1 = star_anise("Star anise", pod, seedm, 0.030, seed=1)
    s1.location = (0.004, 0.007, FILL + 0.0033 - 0.0006); s1.rotation_euler = (math.radians(4), math.radians(-3), 0.3)

    # --- cinnamon quill leaning on the rim, opposite the handle side
    L, R = 0.11, 0.005
    bottom = Vector((-0.008, -0.008, BASE + 0.006))
    top = Vector((-(RI - R - 0.0003) * 0.7071, -(RI - R - 0.0003) * 0.7071, H + 0.0005))
    d = (top - bottom).normalized()
    st = cinnamon_stick("Cinnamon stick", L, R, bark)
    st.rotation_mode = 'QUATERNION'
    st.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
    st.location = bottom
