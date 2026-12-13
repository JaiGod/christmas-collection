"""British Christmas pudding, turned out of a 2-pint (1.1 L) pudding basin onto a plate, with poured
white brandy-butter sauce running down the sides and a sprig of holly on top.
Reference: a 2 pt basin is about 16-17 cm across the rim and 9-10 cm deep, so the turned-out pudding is
about 16 cm across the base, ~9 cm across the flat top and ~9.5 cm tall. Steamed pudding is very dark
brown, dense, studded with raisins, currants, sultanas, candied peel, glace cherries and almonds."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy import ndimage
import xk

META = dict(name="Christmas Pudding", category="Christmas Food",
            real_size="Pudding 16 cm base x 9.5 cm tall (2-pint basin), on a 27 cm plate",
            description="Dark steamed Christmas pudding with the basin-moulded dome shape, studded with raisins, "
                        "currants, candied peel, glace cherries and almonds, topped with poured brandy-butter sauce "
                        "drips and a holly sprig with red berries, on a cream porcelain plate.",
            reference="Traditional British Christmas pudding steamed in a 2-pint (1.1 L) pudding basin")

random.seed(5)
rng = np.random.default_rng(5)

def fbm(h, w, scales, amps, seed=0):
    r = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = r.standard_normal((s, s * w // h + 1)).astype(np.float32)
        out += a * ndimage.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3, mode='grid-wrap')[:h, :w]
    out -= out.min(); out /= out.max(); return out

def lathe_uv(name, profile, m, seg=48):
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []; n = len(profile)
    for (r, z) in profile:
        if r <= 1e-7: rings.append([bm.verts.new((0, 0, z))])
        else: rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z)) for i in range(seg)])
    for k in range(n - 1):
        a, b = rings[k], rings[k + 1]; v0, v1 = k / (n - 1), (k + 1) / (n - 1)
        for i in range(seg):
            u0, u1 = i / seg, (i + 1) / seg
            if len(a) == 1: f = bm.faces.new((a[0], b[i], b[(i + 1) % seg])); uvs = [(u0, v0), (u0, v1), (u1, v1)]
            elif len(b) == 1: f = bm.faces.new((a[i], a[(i + 1) % seg], b[0])); uvs = [(u0, v0), (u1, v0), (u0, v1)]
            else: f = bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i])); uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for lp, uv in zip(f.loops, uvs): lp[uvl].uv = uv
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def frame(d, up=Vector((0, 0, 1))):
    d = Vector(d).normalized(); s = up.cross(d)
    if s.length < 1e-6: s = Vector((0, 1, 0)).cross(d)
    s.normalize(); n = d.cross(s)
    return Matrix((d, s, n)).transposed()

def add_ellipsoid(bm, center, radii, rot=Matrix.Identity(3), u=8, v=5):
    M = Matrix.Translation(Vector(center)) @ rot.to_4x4() @ Matrix.Diagonal(Vector(radii)).to_4x4()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0, matrix=M)

def add_box(bm, center, size, rot):
    M = Matrix.Translation(Vector(center)) @ rot.to_4x4() @ Matrix.Diagonal(Vector(size)).to_4x4()
    bmesh.ops.create_cube(bm, size=1.0, matrix=M)

# ---------------------------------------------------------------- pudding surface (profile from top centre down to base edge)
Z0 = 0.0125       # plate well height
PROF = [(0.0, 0.0955), (0.025, 0.0952), (0.040, 0.0942), (0.047, 0.0925), (0.052, 0.0895), (0.056, 0.0850),
        (0.060, 0.0780), (0.066, 0.0640), (0.071, 0.0480), (0.075, 0.0320), (0.078, 0.0170), (0.0800, 0.0060),
        (0.0790, 0.0010), (0.0770, 0.0)]
def _arclen():
    L = [0.0]
    for a, b in zip(PROF, PROF[1:]): L.append(L[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return L
_L = _arclen()
def surf(s):
    """point (r,z) and outward normal at fraction s of profile arc length"""
    t = s * _L[-1]
    for i in range(len(PROF) - 1):
        if t <= _L[i + 1] or i == len(PROF) - 2:
            f = (t - _L[i]) / max(1e-9, _L[i + 1] - _L[i])
            a, b = PROF[i], PROF[i + 1]
            r = a[0] + (b[0] - a[0]) * f; z = a[1] + (b[1] - a[1]) * f
            tr, tz = b[0] - a[0], b[1] - a[1]; ln = math.hypot(tr, tz)
            # tangent goes outward/down; outward normal = (tz, -tr) rotated so it points away from axis/up
            nr, nz = -tz / ln, tr / ln
            if nr < 0 or (nr == 0 and nz < 0): nr, nz = -nr, -nz
            return r, z, nr, nz
    return PROF[-1][0], PROF[-1][1], 1, 0

def smooth_profile(n=60):
    pts = []
    for k in range(n + 1):
        r, z, _, _ = surf(k / n); pts.append((r, z))
    return pts

def bump(x, y, z):
    return (0.55 * math.sin(150 * x + 1.3) * math.sin(140 * y + 0.2) * math.sin(160 * z + 2.0)
            + 0.45 * math.sin(310 * x - 210 * z) * math.sin(290 * y + 0.5))

# ---------------------------------------------------------------- holly
def holly_leaf(name, L, W, m, spines=3, seed=0, thick=0.0005):
    r = random.Random(seed)
    nu, nv = 54, 8
    bm = bmesh.new(); grid = []
    for i in range(nu + 1):
        t = i / nu; row = []
        env = math.sin(math.pi * t) ** 0.7 if 0 < t < 1 else 0.0
        for j in range(nv + 1):
            sv = -1 + 2 * j / nv
            ph = spines * t + (0.5 if sv < 0 else 0.0)
            scal = 1 - 0.38 * abs(math.sin(math.pi * ph)) ** 0.8 if 0.12 < t < 0.95 else 1.0
            hw = 0.5 * W * env * scal
            z = 0.12 * abs(sv) * hw + 0.0035 * abs(sv) ** 2 * math.cos(2 * math.pi * ph) * min(1, t * 4) - 0.05 * L * t * t
            row.append(bm.verts.new((t * L, sv * hw, z)))
        grid.append(row)
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-7)
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m)

def place(o, base, d, up=(0, 0, 1)):
    M = frame(d, Vector(up)).to_4x4(); M.translation = Vector(base); o.matrix_world = M; return o

# ---------------------------------------------------------------- build
def build():
    # --- materials
    H, W = 512, 1024
    n1 = fbm(H, W, (8, 24, 80), (1, .6, .4), seed=1)
    base = np.array([0.085, 0.027, 0.007]); lite = np.array([0.19, 0.066, 0.018])
    col = base * (1 - n1[..., None]) + lite * n1[..., None]
    sp = rng.random((H, W))
    col[sp > 0.985] *= 0.35                    # currants / dark crumbs
    crumbs = ndimage.binary_dilation(sp < 0.004, iterations=1)
    col[crumbs] = [0.17, 0.075, 0.025]          # sultana / suet flecks
    pud_m = xk.image_mat("Pudding crumb", np.concatenate([col, np.ones((H, W, 1))], 2).astype(np.float32), rough=0.45, coat=0.3)
    raisin = xk.mat("Raisin", (0.035, 0.010, 0.005), rough=0.3, coat=0.5)
    sultana = xk.mat("Sultana", (0.12, 0.045, 0.012), rough=0.3, coat=0.5)
    cherry = xk.mat("Glace cherry", (0.16, 0.012, 0.008), rough=0.2, coat=0.7)
    peel = xk.mat("Candied peel", (0.22, 0.08, 0.012), rough=0.3, coat=0.5, sss=0.2)
    almond = xk.mat("Almond", (0.28, 0.16, 0.07), rough=0.55)
    sauce = xk.mat("Brandy butter sauce", (0.82, 0.74, 0.55), rough=0.28, coat=0.3, sss=0.15)
    leaf_m = xk.mat("Holly leaf", (0.012, 0.06, 0.016), rough=0.22, coat=0.7)
    berry_m = xk.mat("Holly berry", (0.40, 0.004, 0.005), rough=0.22, coat=0.4)
    dot_m = xk.mat("Berry stigma", (0.02, 0.012, 0.01), rough=0.6)
    twig_m = xk.mat("Holly twig", (0.06, 0.08, 0.03), rough=0.55)
    porcelain = xk.mat("Plate porcelain", (0.86, 0.84, 0.78), rough=0.12, coat=0.6)
    gold = xk.mat("Plate gold rim", (0.78, 0.60, 0.30), rough=0.25, metal=1.0)

    # --- plate 27 cm: foot ring, flat well, sloping rim, gold line on the edge
    plate = [(0.0, 0.0015), (0.085, 0.0015), (0.086, 0.0), (0.092, 0.0), (0.094, 0.003), (0.104, 0.0045),
             (0.125, 0.0115), (0.1348, 0.0150), (0.1352, 0.0168), (0.1335, 0.0180), (0.122, 0.0155),
             (0.100, 0.0128), (0.090, 0.0125), (0.0, 0.0125)]
    xk.lathe("Plate", plate, porcelain, segments=128, cap=False)
    xk.lathe("Plate gold rim", [(0.1336, 0.0176), (0.1352, 0.0166), (0.1355, 0.0169), (0.1342, 0.0183)], gold, segments=128, cap=False)

    # --- poured brandy-butter sauce: cap over the top, drips of varying length down the sides
    SEG = 144
    drips = [(random.uniform(0, 2 * math.pi), random.uniform(0.10, 0.32), random.uniform(0.07, 0.13)) for _ in range(11)]
    def s_end(th):
        e = 0.40 + 0.025 * math.sin(3 * th + 1) + 0.02 * math.sin(7 * th)
        for (c, ln, wd) in drips:
            d = math.atan2(math.sin(th - c), math.cos(th - c))
            e = max(e, 0.40 + ln * math.exp(-(d / wd) ** 2 * 1.6) ** 0.5 * (1 if abs(d) < 2.2 * wd else 0))
        return min(e, 0.86)
    # --- pudding body with fruit-studded surface relief
    pts = [(0.0, 0.0)] + list(reversed(smooth_profile(70)))
    pud = lathe_uv("Christmas pudding", [(r, z + Z0) for (r, z) in pts], pud_m, seg=128)
    fruit = []
    while len(fruit) < 320:
        s_ = random.uniform(0.02, 0.96) ** 0.8; th = random.uniform(0, 2 * math.pi)
        if s_ < s_end(th) + 0.015: continue           # hidden under the sauce
        fruit.append((s_, th, random.random()))
    centres = []
    for (s_, th, k) in fruit:
        r, z, nr, nz = surf(s_); centres.append(Vector((r * math.cos(th), r * math.sin(th), z + Z0)))
    from mathutils import kdtree
    kd = kdtree.KDTree(len(centres))
    for i, c in enumerate(centres): kd.insert(c, i)
    kd.balance()
    for v in pud.data.vertices:
        rr = v.co.xy.length
        if rr > 1e-6 and v.co.z > Z0 + 0.003:
            lump = sum(math.exp(-(d / 0.0042) ** 2) for (_, _, d) in kd.find_range(v.co, 0.01))
            v.co += Vector((v.co.x, v.co.y, 0)).normalized() * 0.0016 * min(1.3, lump)
        if rr < 1e-6 or v.co.z < Z0 + 0.003: continue
        nrm = Vector((v.co.x, v.co.y, 0)).normalized() * 0.7 + Vector((0, 0, 0.3 if v.co.z > Z0 + 0.085 else 0))
        v.co += nrm.normalized() * 0.0016 * bump(v.co.x, v.co.y, v.co.z)

    # --- fruit & nuts embedded in the surface (half sunk)
    bms = {k: bmesh.new() for k in ("raisin", "sultana", "cherry", "peel", "almond")}
    for (s, th, k) in fruit:
        r, z, nr, nz = surf(s)
        p = Vector((r * math.cos(th), r * math.sin(th), z + Z0))
        n = Vector((nr * math.cos(th), nr * math.sin(th), nz)).normalized()
        rot = frame(Vector((random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1))).normalized() + Vector((0, 0, 0.001)))
        if k < 0.60:
            sz = random.uniform(0.0035, 0.0055)
            add_ellipsoid(bms["raisin"], p + n * 0.0002, (sz, sz * 0.75, sz * 0.45), rot, 8, 6)
        elif k < 0.80:
            sz = random.uniform(0.004, 0.0055)
            add_ellipsoid(bms["sultana"], p + n * 0.0001, (sz, sz * 0.7, sz * 0.45), rot, 8, 6)
        elif k < 0.84:
            sz = random.uniform(0.006, 0.0075)
            add_ellipsoid(bms["cherry"], p - n * sz * 0.55, (sz, sz, sz * 0.9), rot, 12, 8)
        elif k < 0.94:
            sz = random.uniform(0.0025, 0.0038)
            add_box(bms["peel"], p - n * sz * 0.4, (sz * 2, sz * 1.6, sz * 1.2), rot)
        else:
            L = random.uniform(0.008, 0.011)
            add_ellipsoid(bms["almond"], p, (L * 0.5, L * 0.3, 0.0012), frame(Vector((-n.y, n.x, 0.3)), n), 10, 6)
    mats = dict(raisin=raisin, sultana=sultana, cherry=cherry, peel=peel, almond=almond)
    for k, bm in bms.items():
        if k == "peel":
            bmesh.ops.bevel(bm, geom=bm.edges[:] + bm.verts[:], offset=0.0007, segments=1, affect='EDGES')
        xk.from_bmesh("Fruit " + k, bm, mats[k], smooth=(k != "peel"))

    def thick(s, se):
        tt = 0.0032 * (1 - 0.35 * min(1, s / 0.4))
        tip = math.exp(-((se - s) / 0.03) ** 2)        # drips bulge at their ends
        return tt + 0.0018 * tip
    K = 34
    bm = bmesh.new(); grid = []
    for i in range(SEG):
        th = 2 * math.pi * i / SEG; ct, st = math.cos(th), math.sin(th)
        se = s_end(th); col_ = []
        outer = []
        for k in range(1, K):
            s = se * k / (K - 1)
            r, z, nr, nz = surf(s); t = thick(s, se)
            outer.append((r + nr * t, z + nz * t))
        r, z, nr, nz = surf(se); tr, tz = -nz, nr
        lip = [(r + nr * 0.6 * thick(se, se) - tr * 0.0012 * (1 if nz < 0.9 else 1), z + nz * 0.6 * thick(se, se) - tz * 0.0012)]
        inner = []
        for k in range(K - 1, 0, -1):
            s = se * k / (K - 1)
            r, z, nr, nz = surf(s); inner.append((r - nr * 0.0015, z - nz * 0.0015))
        for (r, z) in outer + lip + inner:
            col_.append(bm.verts.new((r * ct, r * st, z + Z0)))
        grid.append(col_)
    top = bm.verts.new((0, 0, PROF[0][1] + thick(0, 1) + Z0)); bot = bm.verts.new((0, 0, PROF[0][1] - 0.0015 + Z0))
    M = len(grid[0])
    for i in range(SEG):
        a, b = grid[i], grid[(i + 1) % SEG]
        bm.faces.new((top, b[0], a[0]))
        bm.faces.new((bot, a[-1], b[-1]))
        for k in range(M - 1):
            bm.faces.new((a[k], b[k], b[k + 1], a[k + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sauce_o = xk.from_bmesh("Brandy butter sauce", bm, sauce)
    xk.subsurf(sauce_o, 1)

    # --- holly sprig on top: three leaves, cluster of berries
    ztop = PROF[0][1] + Z0 + 0.0042
    lv = []
    for k, (ang, L, W, el) in enumerate([(20, 0.066, 0.030, 0.06), (150, 0.062, 0.028, 0.08), (262, 0.056, 0.026, 0.10)]):
        o = holly_leaf(f"Holly leaf {k}", L, W, leaf_m, spines=3 if L > 0.052 else 2, seed=k)
        a = math.radians(ang)
        place(o, (0.006 * math.cos(a), 0.006 * math.sin(a), ztop + 0.002), (math.cos(a), math.sin(a), el))
        lv.append(o)
    for k, (dx, dy) in enumerate([(0.0, 0.0), (0.0098, 0.004), (0.002, -0.0102), (-0.008, 0.007)]):
        rB = 0.0052
        c = (dx - 0.001, dy, ztop + 0.0055 + rB)
        xk.prim("uv_sphere", f"Holly berry {k}", berry_m, loc=c, radius=rB, segments=20, ring_count=12)
        xk.prim("uv_sphere", f"Berry stigma {k}", dot_m, loc=(c[0], c[1], c[2] + rB * 0.97), radius=0.0008,
                segments=8, ring_count=6, scale=(1, 1, 0.5))
    xk.tube("Holly twig", [(-0.004, -0.003, ztop + 0.003), (-0.010, -0.010, ztop + 0.005), (-0.018, -0.014, ztop + 0.006)], 0.0011, twig_m, res=6, bevel_res=2)
