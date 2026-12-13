"""Roast turkey on an oval serving platter, garnished with rosemary, sage and fresh cranberries.
Reference: a whole roasted 12-14 lb (5.5-6.5 kg) turkey is roughly 33-38 cm long, 25 cm wide, 17-18 cm tall,
served breast-up with drumsticks trussed together over the cavity and wing tips tucked under the back.
Served on a 22 in (56 cm) oval porcelain platter. Fresh cranberries are 10-15 mm."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy import ndimage
import xk

META = dict(name="Roast Turkey Platter", category="Christmas Food",
            real_size="Turkey approx. 38 x 25 x 17 cm (12-14 lb bird) on a 56 x 42 cm oval platter",
            description="Golden roast turkey, breast up, with crisp mottled skin, a shallow breastbone groove, "
                        "plump thighs, drumsticks trussed with butcher's twine over the cavity, wings tucked, "
                        "on a white porcelain platter garnished with rosemary, sage and cranberries.",
            reference="Whole roast turkey (12-14 lb) trussed for roasting; 22 in oval porcelain turkey platter")

rng = np.random.default_rng(11)
random.seed(11)

# ---------------------------------------------------------------- helpers
def fbm(h, w, scales=(4, 8, 16, 48), amps=(1, .6, .35, .2), seed=0):
    r = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = r.standard_normal((s, s * w // h + 1)).astype(np.float32)
        z = ndimage.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3, mode='grid-wrap')[:h, :w]
        out += a * z
    out -= out.min(); out /= out.max()
    return out

def skin_material():
    H, W = 512, 1024
    n1 = fbm(H, W, (6, 14, 40), (1, .5, .25), seed=1)
    n2 = fbm(H, W, (24, 60, 160), (1, .6, .5), seed=2)
    light = np.array([0.50, 0.17, 0.035]); mid = np.array([0.28, 0.075, 0.014]); dark = np.array([0.095, 0.024, 0.006])
    t = np.clip((n1 - 0.30) / 0.45, 0, 1)[..., None]
    col = light * (1 - t) + mid * t
    d = np.clip((n2 - 0.55) / 0.25, 0, 1)[..., None] ** 1.2      # browned blisters
    col = col * (1 - 0.8 * d) + dark * 0.8 * d
    pep = (rng.random((H, W)) > 0.9965)                           # cracked pepper / herb flecks
    pep = ndimage.binary_dilation(pep, iterations=1)
    col[pep] = col[pep] * 0.35
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((H, W, 1))], 2).astype(np.float32)
    m = xk.image_mat("Turkey skin", rgba, rough=0.42, coat=0.18)
    return m

def bumpy(x, y, z, k=1.0):
    """smooth pseudo-noise (sum of sines) for blistered skin"""
    return k * (0.5 * math.sin(91 * x + 2.1) * math.sin(83 * y + 0.4) * math.sin(77 * z + 1.3)
                + 0.3 * math.sin(173 * x + 5 * y) * math.sin(161 * z + 0.7)
                + 0.2 * math.sin(301 * y - 2) * math.sin(287 * x + 4 * z))

def sphere_obj(name, m, segs=64, rings=40):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=segs, ring_count=rings)
    o = bpy.context.active_object; o.name = name
    xk.shade_smooth(o)
    if m: xk.assign(o, m)
    return o

def lathe_uv(name, profile, m, seg=48):
    """lathe along +Z with UVs (u=angle, v=profile index). profile (r,z); r==0 -> pole."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    n = len(profile)
    for k, (r, z) in enumerate(profile):
        if r <= 1e-7:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z)) for i in range(seg)])
    for k in range(n - 1):
        a, b = rings[k], rings[k + 1]
        v0, v1 = k / (n - 1), (k + 1) / (n - 1)
        for i in range(seg):
            u0, u1 = i / seg, (i + 1) / seg
            if len(a) == 1:
                f = bm.faces.new((a[0], b[i], b[(i + 1) % seg])); uvs = [(u0 + .5 / seg, v0), (u0, v1), (u1, v1)]
            elif len(b) == 1:
                f = bm.faces.new((a[i], a[(i + 1) % seg], b[0])); uvs = [(u0, v0), (u1, v0), (u0 + .5 / seg, v1)]
            else:
                f = bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i])); uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for lp, uv in zip(f.loops, uvs): lp[uvl].uv = uv
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def place_along(o, a, b, roll=0.0):
    a, b = Vector(a), Vector(b); d = (b - a).normalized()
    q = d.to_track_quat('Z', 'Y')
    M = q.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, 'Z')
    M.translation = a
    o.matrix_world = M
    return o

def add_ellipsoid(bm, center, radii, rot=Matrix.Identity(3), u=8, v=5):
    M = Matrix.Translation(Vector(center)) @ rot.to_4x4() @ Matrix.Diagonal(Vector(radii)).to_4x4()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0, matrix=M)

def frame(d, up=Vector((0, 0, 1))):
    d = Vector(d).normalized(); s = up.cross(d)
    if s.length < 1e-6: s = Vector((0, 1, 0)).cross(d)
    s.normalize(); n = d.cross(s)
    return Matrix((d, s, n)).transposed()

# ---------------------------------------------------------------- garnish builders
def rosemary(bm_stem_pts, bm, base, direction, length, z, seed):
    """sprig of rosemary lying flat: woody stem + linear needles in alternating pairs"""
    r = random.Random(seed)
    d = Vector(direction).normalized(); side = Vector((-d.y, d.x, 0))
    bend = r.uniform(-0.15, 0.15)
    pts = []
    for i in range(5):
        t = i / 4
        p = Vector(base) + d * length * t + side * bend * length * t * t
        pts.append((p.x, p.y, z + 0.0018 + 0.003 * math.sin(math.pi * t)))
    bm_stem_pts.append(pts)
    n = int(length / 0.0032)
    for i in range(n):
        t = 0.06 + 0.94 * i / n
        p = Vector(base) + d * length * t + side * bend * length * t * t
        p.z = z + 0.0018 + 0.003 * math.sin(math.pi * t)
        for sgn in (1, -1):
            ang = sgn * math.radians(r.uniform(35, 70)) + (math.pi / 2 if i % 2 else 0) * 0
            az = math.atan2(d.y, d.x) + ang
            el = math.radians(r.uniform(10, 45)) * (1 if (i + (sgn > 0)) % 2 else 0.4)
            nd = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
            L = r.uniform(0.013, 0.021) * (1 - 0.4 * t)
            add_ellipsoid(bm, p + nd * L * 0.5, (L * 0.5, 0.0011, 0.0006), frame(nd), u=6, v=4)

def sage_leaf(bm, center, ang, L, z, tilt=0.15):
    d = Vector((math.cos(ang), math.sin(ang), tilt)).normalized()
    add_ellipsoid(bm, (center[0], center[1], z), (L * 0.5, L * 0.21, 0.0008), frame(d), u=14, v=6)

# ---------------------------------------------------------------- build
def build():
    skin = skin_material()
    bone = xk.mat("Roasted bone tip", (0.55, 0.36, 0.18), rough=0.55)
    twine = xk.mat("Butcher's twine", (0.72, 0.62, 0.48), rough=0.9, sheen=0.4)
    porcelain = xk.mat("Platter porcelain", (0.86, 0.85, 0.80), rough=0.12, coat=0.6)
    gold = xk.mat("Platter gold band", (0.78, 0.60, 0.30), rough=0.25, metal=1.0)
    cran = xk.mat("Cranberry", (0.33, 0.012, 0.02), rough=0.18, coat=0.6, sss=0.05)
    cran_dark = xk.mat("Cranberry dark", (0.17, 0.008, 0.015), rough=0.2, coat=0.6)
    rose_m = xk.mat("Rosemary needle", (0.055, 0.12, 0.05), rough=0.45)
    stem_m = xk.mat("Rosemary stem", (0.12, 0.10, 0.05), rough=0.7)
    sage_m = xk.mat("Sage leaf", (0.17, 0.22, 0.13), rough=0.75, sheen=0.6)
    juice = xk.mat("Pan juices", (0.16, 0.06, 0.015), rough=0.05, coat=1.0)

    # ---------------- platter: 56 x 42 cm oval, flat well, raised rim, gold edge band
    SY = 0.77; PS = 1.0
    prof = [(0.0, 0.0), (0.17, 0.0), (0.172, 0.006), (0.205, 0.008), (0.22, 0.012), (0.255, 0.024),
            (0.275, 0.030), (0.2795, 0.0325), (0.278, 0.0350), (0.272, 0.0345), (0.252, 0.0290),
            (0.218, 0.0175), (0.20, 0.0140), (0.0, 0.0140)]
    pl = xk.lathe("Platter", prof, porcelain, segments=128, cap=False)
    pl.scale = (PS, PS * SY, 1)
    band = xk.lathe("Platter gold edge", [(0.2775, 0.0336), (0.2800, 0.0326), (0.2803, 0.0329), (0.2785, 0.0352)],
                    gold, segments=128, cap=False)
    band.scale = (PS, PS * SY, 1)
    zw = 0.014  # top of well

    # thin pool of pan juices around the base of the bird (real thickness)
    pool = xk.lathe("Juices", [(0, zw), (0.165, zw), (0.168, zw + 0.0008), (0.163, zw + 0.0015), (0, zw + 0.0015)], juice, segments=64)
    pool.scale = (1, 0.82, 1)

    # ---------------- body (breast up, neck toward +X, cavity toward -X)
    body = sphere_obj("Turkey body", skin, 96, 64)
    a, b = 0.145, 0.108
    for v in body.data.vertices:
        u, s, w = v.co.z, v.co.y, -v.co.x   # poles at neck/tail ends, hidden by flap & tail
        x = a * u
        y = b * s * (1 - 0.22 * max(0, -u) ** 2) * (1 - 0.10 * max(0, u) ** 3)
        if w >= 0:
            z = 0.068 + 0.095 * w * (1 + 0.10 * u - 0.12 * max(0, -u) ** 2)
            # breastbone (keel) groove between the two breast lobes
            z -= 0.009 * math.exp(-(y / 0.016) ** 2) * w ** 2 * (1 - max(0, -u) ** 2)
        else:
            z = 0.068 + 0.066 * w
            z = max(z, 0.006 + 0.004 * (1 + w))
        nrm = Vector((x / a, y / b, (z - 0.068) / 0.095)).normalized()
        d = 0.0012 * bumpy(x, y, z)
        v.co = Vector((x, y, z)) + nrm * d
    # parson's nose (tail) at the rear
    tail = sphere_obj("Turkey tail", skin, 24, 16)
    tail.scale = (0.022, 0.026, 0.018); tail.location = (-0.142, 0, 0.065); tail.rotation_euler = (0, math.radians(-35), 0)
    # neck skin flap folded under at the front
    neck = sphere_obj("Neck skin flap", skin, 24, 16)
    neck.scale = (0.03, 0.05, 0.03); neck.location = (0.132, 0, 0.042)

    for sg in (1, -1):
        # thigh: big rounded muscle mass on the rear flank
        th = sphere_obj(f"Thigh {'L' if sg > 0 else 'R'}", skin, 48, 32)
        th.scale = (0.072, 0.045, 0.055)
        th.location = (-0.045, sg * 0.088, 0.072)
        th.rotation_euler = (sg * math.radians(-18), math.radians(10), sg * math.radians(-12))
        # drumstick: from knee joint back and up toward the cavity, tips crossed & tied
        knee = Vector((-0.035, sg * 0.100, 0.090))
        tip = Vector((-0.200, -sg * 0.004, 0.128))
        L = (tip - knee).length
        meat = [(0.0, 0.0), (0.020, 0.002), (0.032, 0.012), (0.039, 0.028), (0.041, 0.046), (0.038, 0.066),
                (0.031, 0.086), (0.023, 0.104), (0.017, 0.118), (0.0125, L * 0.80), (0.011, L * 0.86), (0.0, L * 0.86)]
        dr = lathe_uv(f"Drumstick {'L' if sg > 0 else 'R'}", meat, skin, seg=40)
        for v in dr.data.vertices:
            v.co += Vector((v.co.x, v.co.y, 0)).normalized() * 0.0008 * bumpy(v.co.x, v.co.y, v.co.z) if v.co.xy.length > 1e-6 else Vector()
        place_along(dr, knee, tip)
        # exposed knuckle of the drumstick bone (skin shrinks back during roasting)
        bt = [(0.0, L * 0.84), (0.0085, L * 0.845), (0.0075, L * 0.90), (0.0095, L * 0.95), (0.0105, L * 0.98),
              (0.008, L * 1.0), (0.0, L * 1.005)]
        bo = xk.lathe(f"Bone tip {'L' if sg > 0 else 'R'}", bt, bone, segments=24)
        place_along(bo, knee, tip)
        # tucked wing: upper (drumette) against the shoulder, flat segment folded back, tip under the back
        w1 = sphere_obj("Wing upper", skin, 32, 20)
        w1.scale = (0.052, 0.020, 0.026); w1.location = (0.070, sg * 0.094, 0.046)
        w1.rotation_euler = (sg * math.radians(-20), math.radians(-8), sg * math.radians(18))
        w2 = sphere_obj("Wing flat", skin, 32, 20)
        w2.scale = (0.046, 0.013, 0.020); w2.location = (0.034, sg * 0.100, 0.028)
        w2.rotation_euler = (sg * math.radians(-30), math.radians(12), sg * math.radians(-8))

    # butcher's twine: figure-eight loop binding the two knuckles, with knot and cut ends
    c = Vector((-0.186, 0, 0.123))
    loop = []
    for i in range(16):
        t = 2 * math.pi * i / 16
        loop.append((c.x + 0.010 * math.cos(t) * 0.4, c.y + 0.019 * math.sin(t), c.z + 0.012 * math.cos(t)))
    xk.tube("Twine loop", loop, 0.0011, twine, res=6, closed=True, bevel_res=2)
    loop2 = [(c.x + 0.004 + 0.009 * math.cos(2 * math.pi * i / 16) * 0.4, c.y + 0.017 * math.sin(2 * math.pi * i / 16),
              c.z + 0.011 * math.cos(2 * math.pi * i / 16)) for i in range(16)]
    xk.tube("Twine loop 2", loop2, 0.0011, twine, res=6, closed=True, bevel_res=2)
    xk.prim("uv_sphere", "Twine knot", twine, loc=(c.x, c.y, c.z + 0.013), radius=0.0026, segments=12, ring_count=8)
    xk.tube("Twine end a", [(c.x, c.y, c.z + 0.014), (c.x + 0.006, c.y + 0.004, c.z + 0.02), (c.x + 0.010, c.y + 0.010, c.z + 0.019)], 0.0009, twine, res=6, bevel_res=2)
    xk.tube("Twine end b", [(c.x, c.y, c.z + 0.014), (c.x - 0.004, c.y - 0.006, c.z + 0.021), (c.x - 0.003, c.y - 0.013, c.z + 0.018)], 0.0009, twine, res=6, bevel_res=2)

    # lift bird onto the platter well
    for o in list(bpy.context.scene.objects):
        if o.type == 'MESH' and not o.name.startswith(("Platter", "Juices")):
            o.location.z += zw - 0.004

    # ---------------- garnish: rosemary, sage, cranberries around the bird
    EX, EY = 0.198, 0.198 * SY   # flat well
    def on_well(th, f):
        return Vector((EX * f * math.cos(th), EY * f * math.sin(th), 0))
    def tang(th):
        return Vector((-EX * math.sin(th), EY * math.cos(th), 0)).normalized()
    bm_n = bmesh.new(); stems = []
    for k, (deg, f, L, sgn) in enumerate([(-8, 0.86, 0.085, 1), (30, 0.84, 0.08, 1), (-38, 0.84, 0.08, -1),
                                           (150, 0.85, 0.08, -1), (205, 0.84, 0.085, 1), (172, 0.87, 0.07, 1),
                                           (62, 0.9, 0.07, 1), (-118, 0.9, 0.07, -1)]):
        th = math.radians(deg)
        rosemary(stems, bm_n, on_well(th, f), tang(th) * sgn, L, zw, k)
    xk.from_bmesh("Rosemary needles", bm_n, rose_m)
    for k, pts in enumerate(stems):
        xk.tube(f"Rosemary stem {k}", pts, 0.0011, stem_m, res=8, bevel_res=2)

    bm_s = bmesh.new()
    for deg in (10, -22, 45, -50, 160, 195, 140, 222):
        th = math.radians(deg + random.uniform(-4, 4)); p = on_well(th, 0.83)
        sage_leaf(bm_s, p, math.atan2(tang(th).y, tang(th).x) + random.uniform(-0.6, 0.6), random.uniform(0.045, 0.06), zw + 0.0035)
    xk.from_bmesh("Sage leaves", bm_s, sage_m)

    bm_c = bmesh.new(); bm_cd = bmesh.new()
    placed = []
    def blocked(x, y):
        # keep clear of the bird's footprint
        return (x / 0.158) ** 2 + (y / 0.128) ** 2 < 1 or (x < -0.12 and abs(y) < 0.05 and (x / 0.175) ** 2 + (y / 0.06) ** 2 < 1)
    for deg, n in [(0, 12), (22, 8), (-22, 8), (48, 8), (-48, 8), (180, 12), (158, 8), (-158, 8), (132, 8), (-132, 8)]:
        th = math.radians(deg); cc = on_well(th, 0.9)
        for i in range(n):
            for _ in range(40):
                r = random.uniform(0.0055, 0.0075)
                x = cc.x + random.gauss(0, 0.012); y = cc.y + random.gauss(0, 0.012)
                if (x / (EX - 0.008)) ** 2 + (y / (EY - 0.008)) ** 2 > 1 or blocked(x, y): continue
                if all((Vector((x, y)) - Vector(p[:2])).length > r + p[2] + 0.0005 for p in placed):
                    placed.append((x, y, r)); break
    for (x, y, r) in placed:
        tgt = bm_cd if random.random() < 0.3 else bm_c
        sq = random.uniform(0.88, 0.97)
        add_ellipsoid(tgt, (x, y, zw + 0.0015 + r * sq), (r, r, r * sq), Matrix.Rotation(random.uniform(0, 3), 3, 'Z'), u=16, v=10)
    xk.from_bmesh("Cranberries", bm_c, cran)
    xk.from_bmesh("Cranberries dark", bm_cd, cran_dark)
