"""Long-handled cast-iron chestnut roasting pan with scored, roasted chestnuts.
Reference: traditional open-fire chestnut pans — ~24-26 cm shallow iron pan with a perforated base
(~12 mm holes) so flames reach the nuts, a long iron handle with a wooden grip (overall ~70-90 cm),
plus European sweet chestnuts (Castanea sativa, ~25-35 mm) scored with an X before roasting."""
import math, random, bmesh
import numpy as np
import bpy
import xk
from mathutils import Vector, Matrix

META = dict(name="Chestnut Roasting Pan", category="Fireplace & Hearth",
            real_size="Pan 250 mm dia x 55 mm deep, 12 mm holes; overall length ~820 mm; chestnuts ~30 mm",
            description="Black cast-iron chestnut pan with a perforated base, cast rim lug and helper lug, long iron handle with a turned beech grip and hanging ring, holding a batch of X-scored sweet chestnuts whose roasted shells have curled open to show the golden kernel.",
            reference="Traditional long-handled perforated chestnut roasting pans (open-fire / hearth type); Castanea sativa nuts")

PR = 0.125      # rim outer radius
PH = 0.055      # pan height
T = 0.004       # wall thickness
TB = 0.005      # base thickness

def rest_and_centre():
    bpy.context.view_layer.update()
    obs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    for o in obs:
        if o.data.users > 1: o.data = o.data.copy()
        o.data.transform(o.matrix_world); o.data.update(); o.matrix_world = Matrix.Identity(4)
    vs = [o.matrix_world @ v.co for o in obs for v in o.data.vertices]
    mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
    mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    off = Matrix.Translation(Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z)))
    for o in obs: o.data.transform(off); o.data.update()

def build_pan(m_iron):
    rb = 0.108   # base outer radius (walls flare out to PR)
    prof = [(0, 0), (rb - 0.006, 0), (rb - 0.001, 0.0015), (rb + 0.001, 0.005),
            (PR - 0.002, PH - 0.003), (PR + 0.001, PH - 0.001), (PR + 0.001, PH + 0.001), (PR - 0.002, PH + 0.003),
            (PR - T - 0.001, PH + 0.002), (PR - T - 0.002, PH - 0.002),
            (rb - T + 0.001, TB + 0.003), (rb - T - 0.004, TB), (0, TB)]
    pan = xk.lathe("Pan", prof, m_iron, segments=96)
    # perforations: hex grid of 12 mm holes inside r < 0.088
    holes = []
    s = 0.026
    for i in range(-5, 6):
        for j in range(-5, 6):
            x = s * (i + 0.5 * (j % 2)); y = s * j * math.sqrt(3) / 2
            if math.hypot(x, y) < 0.088:
                holes.append((x, y))
    bm = bmesh.new()
    for (x, y) in holes:
        ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=0.006, radius2=0.006, depth=0.03)
        bmesh.ops.translate(bm, verts=ret["verts"], vec=(x, y, 0))
    cut = xk.from_bmesh("HoleCutter", bm, m_iron, smooth=False)
    md = pan.modifiers.new("Holes", 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.object = cut; md.solver = 'EXACT'
    xk.apply_mods(pan)
    bpy.data.objects.remove(cut)
    for p in pan.data.polygons: p.use_smooth = abs(p.normal.z) < 0.9   # flat faces stay crisp
    return pan, len(holes)

def grip_tex(n=256):
    rng = np.random.default_rng(7)
    u = np.linspace(0, 1, n)[None, :]; v = np.linspace(0, 1, n)[:, None]
    g = 0.5 + 0.5 * np.sin((u * 3 + 0.03 * np.sin(v * 20)) * 2 * math.pi * 6)
    base = np.array([0.42, 0.25, 0.12]); dark = np.array([0.30, 0.17, 0.08])
    col = base * (1 - g[..., None] * 0.5) + dark * g[..., None] * 0.5
    col *= (0.95 + 0.08 * rng.random((n, n, 1)))
    # soot darkening toward the pan end (u=0)
    col *= (0.7 + 0.3 * np.clip(u * 3, 0, 1))[..., None]
    rgba = np.ones((n, n, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return rgba

def build_handle(m_iron, m_wood):
    ang = math.radians(9)
    d = Vector((math.cos(ang), 0, math.sin(ang)))
    # cast socket lug on the rim: tapered, slightly rising
    z0 = PH - 0.012
    bm = bmesh.new()
    def box(c0, c1, w0, h0, w1, h1):
        vs = []
        for c, w, h in ((c0, w0, h0), (c1, w1, h1)):
            for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vs.append(bm.verts.new(c + Vector((0, a * w / 2, 0)) + Vector((-d.z, 0, d.x)) * b * h / 2))
        for k in range(4):
            bm.faces.new((vs[k], vs[(k + 1) % 4], vs[4 + (k + 1) % 4], vs[4 + k]))
        bm.faces.new(vs[3::-1]); bm.faces.new(vs[4:])
    c0 = Vector((PR - 0.012, 0, z0)); c1 = c0 + d * 0.075
    box(c0, c1, 0.05, 0.022, 0.024, 0.02)
    lug = xk.from_bmesh("RimLug", bm, m_iron, smooth=False)
    xk.bevel(lug, 0.003, 2)
    # iron rod handle (round, 13 mm) from the lug socket out to the grip
    r0 = c1 - d * 0.01; r1 = c1 + d * 0.30
    rod = xk.prim("cylinder", "HandleRod", m_iron, loc=tuple((r0 + r1) / 2), radius=0.0065, depth=(r1 - r0).length, vertices=20)
    rod.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    # ferrule + turned beech grip + end cap with hanging ring
    g0 = r1 - d * 0.005
    ferr = xk.lathe("GripFerrule", [(0, 0), (0.0105, 0), (0.0115, 0.002), (0.0115, 0.018), (0.0105, 0.020), (0, 0.020)], m_iron, segments=32)
    ferr.matrix_world = Matrix.Translation(g0) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    gp = [(0, 0)]
    for k in range(13):
        t = k / 12
        rr = 0.0110 + 0.0040 * math.sin(math.pi * t * 0.9) - 0.0012 * math.exp(-((t - 0.12) / 0.04) ** 2) - 0.0012 * math.exp(-((t - 0.86) / 0.04) ** 2)
        gp.append((rr, 0.018 + t * 0.13))
    gp += [(0.0085, 0.152), (0.006, 0.156), (0, 0.157)]
    # lathe with UVs for the wood texture
    grip = xk.lathe("Grip", gp, m_wood, segments=32)
    me = grip.data
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uvl.data[li].uv = (co.z / 0.16, (math.atan2(co.y, co.x) / (2 * math.pi)) % 1.0)
    grip.matrix_world = Matrix.Translation(g0) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    # hanging ring through a screw eye at the grip end
    end = g0 + d * 0.157
    xk.prim("cylinder", "EyeShank", m_iron, loc=tuple(end + d * 0.004), radius=0.0022, depth=0.01).rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    ring = xk.prim("torus", "HangRing", m_iron, loc=tuple(end + d * 0.022), major_radius=0.013, minor_radius=0.0022, major_segments=32, minor_segments=8)
    ring.rotation_euler = (math.pi / 2, 0, 0)
    ring.rotation_euler = (math.pi / 2, -ang, 0)
    # small cast helper lug opposite the handle (lifting with a cloth)
    bm = bmesh.new()
    hd = Vector((-1, 0, 0.12)).normalized()
    c0 = Vector((-PR + 0.008, 0, PH - 0.01)); c1 = c0 + hd * 0.03
    vs = []
    for c, w, h in ((c0, 0.06, 0.016), (c1, 0.045, 0.012)):
        for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            vs.append(bm.verts.new(c + Vector((0, a * w / 2, b * h / 2))))
    for k in range(4):
        bm.faces.new((vs[k], vs[(k + 1) % 4], vs[4 + (k + 1) % 4], vs[4 + k]))
    bm.faces.new(vs[3::-1]); bm.faces.new(vs[4:])
    hl = xk.from_bmesh("HelperLug", bm, m_iron, smooth=False)
    xk.bevel(hl, 0.003, 2)

# ---------------------------------------------------------------- chestnuts
def chestnut(name, m_shell, m_hilum, m_kernel, m_tuft, rng, W=0.031, H=0.026, D=0.021, cut_open=0.004):
    """Built in local frame: rounded face +Y (scored X), flatter face -Y, pointed tip +Z, hilum scar -Z."""
    bm = bmesh.new()
    US = 40
    bmesh.ops.create_uvsphere(bm, u_segments=US, v_segments=18, radius=1.0)
    # turn the pole onto +Y so the four score lines of the X follow meridians from the pole (clean straight slits)
    for v in bm.verts:
        x, y, z = v.co
        v.co = Vector((x, z, -y))
    bm.faces.ensure_lookup_table()
    slit = []
    for f in bm.faces:
        c = f.calc_center_median().normalized()
        if c.y > math.cos(math.radians(62)):
            phi = math.degrees(math.atan2(c.z, c.x)) % 90.0
            if abs(phi - 45.0) < 360.0 / US * 0.75 or c.y > 0.985:
                slit.append(f)
    edge_verts = set(v for f in slit for v in f.verts)
    pre = {v: v.co.copy() for v in bm.verts}
    for v in bm.verts:
        x, y, z = v.co
        y = y * (0.55 if y < 0 else 1.0)          # flat side
        k = 1 - 0.45 * max(0, z) ** 2              # narrows to the tip
        x *= k; y *= k
        if z < -0.55: z = -0.55 - (z + 0.55) * 0.35   # broad flattened hilum base
        z += 0.10 * max(0, z) ** 6                  # little point
        v.co = Vector((x * W / 2, y * D / 2 * 1.3, z * H / 2))
    for f in bm.faces:
        c = f.calc_center_median()
        if c.z < -0.55 * H / 2 + 0.0005:
            f.material_index = 1
    # open the scored shell: remove slit faces, curl the cut edges outward/upward (more at the centre of the X)
    for v in edge_verts:
        pc = pre[v]
        open_k = (pc.y - 0.47) / 0.53
        n = v.co.normalized()
        v.co += (n * 0.6 + Vector((0, 0.8, 0))).normalized() * cut_open * max(0.2, open_k) * rng.uniform(0.7, 1.0)
    bmesh.ops.delete(bm, geom=slit, context='FACES')
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=-0.0008)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    o.data.materials.append(m_shell); o.data.materials.append(m_hilum)
    # kernel inside, showing through the split X
    k = xk.prim("uv_sphere", name + "_kernel", m_kernel, segments=24, ring_count=14, radius=1.0)
    for v in k.data.vertices:
        x, y, z = v.co
        y = y * (0.55 if y < 0 else 1.0); kk = 1 - 0.45 * max(0, z) ** 2
        v.co = Vector((x * kk * W / 2 * 0.9, y * kk * D / 2 * 1.3 * 0.88 + 0.0006, max(z, -0.55) * H / 2 * 0.88))
    # tuft of styles at the tip
    tz = H / 2 * 1.1
    t = xk.prim("cone", name + "_tuft", m_tuft, loc=(0, 0, tz), radius1=0.0016, radius2=0.0004, depth=0.005, vertices=8)
    return [o, k, t]

def build():
    rng = random.Random(21)
    m_iron = xk.mat("Seasoned cast iron", (0.028, 0.026, 0.025), rough=0.6, metal=0.55)
    m_wood = xk.image_mat("Beech grip", grip_tex(), rough=0.55)
    pan, nh = build_pan(m_iron)
    build_handle(m_iron, m_wood)
    shells = [xk.mat("Chestnut shell", (0.20, 0.075, 0.03), rough=0.38, coat=0.3),
              xk.mat("Chestnut shell roasted", (0.12, 0.045, 0.02), rough=0.4, coat=0.2),
              xk.mat("Chestnut shell charred", (0.065, 0.03, 0.018), rough=0.6)]
    m_hilum = xk.mat("Chestnut hilum", (0.42, 0.30, 0.17), rough=0.85)
    m_kernel = xk.mat("Roasted kernel", (0.62, 0.40, 0.12), rough=0.65)
    m_tuft = xk.mat("Chestnut tuft", (0.50, 0.40, 0.26), rough=0.9)
    # scatter chestnuts in a single layer on the pan floor, scored face up
    placed = []
    tries = 0
    while len(placed) < 22 and tries < 4000:
        tries += 1
        r = 0.084 * math.sqrt(rng.random()); a = rng.uniform(0, 2 * math.pi)
        p = (r * math.cos(a), r * math.sin(a))
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.0275 for q in placed):
            placed.append(p)
    layer2 = []
    for _ in range(6):
        r = 0.06 * math.sqrt(rng.random()); a = rng.uniform(0, 2 * math.pi)
        layer2.append((r * math.cos(a), r * math.sin(a)))
    allp = [(x, y, 0.0) for x, y in placed] + [(x, y, 0.016) for x, y in layer2]
    for i, (x, y, dz) in enumerate(allp):
        sc = rng.uniform(0.9, 1.08)
        parts = chestnut(f"Chestnut{i}", shells[i % 3], m_hilum, m_kernel, m_tuft, rng,
                         W=0.031 * sc, H=0.026 * sc, D=0.021 * sc, cut_open=rng.uniform(0.002, 0.005))
        # lie on the flat face (-Y local -> down), random spin, slight tilt
        R = (Matrix.Translation((x, y, dz + TB + 0.021 * sc * 0.5 * 0.55 * 1.3 * 0.98)) @ Matrix.Rotation(rng.uniform(0, 2 * math.pi), 4, 'Z')
             @ Matrix.Rotation(rng.uniform(-0.12, 0.12) + (rng.uniform(-0.5, 0.5) if dz else 0), 4, 'Y') @ Matrix.Rotation(math.pi / 2, 4, 'X'))
        for o in parts:
            o.matrix_world = R @ o.matrix_world
    rest_and_centre()
