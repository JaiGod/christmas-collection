"""Pair of white leather figure skates.
Boot: lofted from horizontal 'last' sections (heel counter, ankle, instep, toe box), open collar with padded roll,
tongue, lacing facings with metal eyelets and speed hooks, criss-cross laces and a bow.
Blade: 4 mm steel runner with a ~2.2 m rocker, toe pick teeth (drag pick lowest), front & rear stanchions,
sole and heel mounting plates with screws, leather sole and stacked leather heel."""
import math, bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import xk

META = dict(name="Ice Skates", category="Winter Fun",
            real_size="each skate ~0.27 m long x 0.10 m wide x 0.29 m tall (women's size 7, 9.5 in blade)",
            description="Pair of white leather figure skates: lofted boot with padded collar, tongue, 7 pairs of eyelets "
                        "and 3 pairs of speed hooks, criss-cross laces with bow, leather sole, stacked heel, and chrome "
                        "steel blades with a rocker profile, toe pick teeth and two stanchions.",
            reference="Typical recreational/beginner figure skate (Riedell/Jackson style white boot, ~24 cm blade, "
                      "~1 in heel, 4 mm blade, 7 ft rocker radius)")

# ---------------------------------------------------------------- boot shape functions (metres)
H = 0.205                          # boot shaft height above the sole
XF = [(0.000, 0.135), (0.020, 0.137), (0.035, 0.132), (0.045, 0.118), (0.052, 0.095), (0.062, 0.066),
      (0.078, 0.036), (0.098, 0.010), (0.120, -0.008), (0.150, -0.019), (0.180, -0.024), (0.230, -0.028)]
XB = [(0.000, -0.127), (0.025, -0.131), (0.060, -0.128), (0.095, -0.120), (0.140, -0.119), (0.180, -0.122), (0.230, -0.126)]
BW = [(-0.135, 0.032), (-0.09, 0.034), (-0.04, 0.035), (0.02, 0.040), (0.06, 0.0455), (0.10, 0.044), (0.14, 0.038)]
WH = [(0.0, 1.0), (0.03, 1.05), (0.09, 1.0), (0.13, 0.95), (0.23, 1.0)]

def interp(tab, v):
    a = np.array(tab); return float(np.interp(v, a[:, 0], a[:, 1]))

def x_front(h): return interp(XF, h)
def x_back(h): return interp(XB, h)

def top_of(x):
    """height of the upper surface above the sole at plan position x (inverse of x_front for h>=0.02)"""
    hs = np.array([p[0] for p in XF if p[0] >= 0.02]); xs = np.array([p[1] for p in XF if p[0] >= 0.02])
    if x > xs[0]: return 0.02
    if x < xs[-1]: return 9.0
    return float(np.interp(x, xs[::-1], hs[::-1]))

def sole_z(x):
    """underside of the boot upper (top of the leather sole): flat forefoot, ramp through the arch to the heel"""
    t = min(1.0, max(0.0, (x - (-0.045)) / 0.050))
    t = t * t * (3 - 2 * t)
    return 0.078 * (1 - t) + 0.059 * t

def half_width(x, h, side):
    xf, xb = x_front(h), x_back(h)
    Lf, Lb, D = 0.040, 0.034, 0.024
    ef = math.sqrt(max(0.0, 1 - (max(0.0, x - (xf - Lf)) / Lf) ** 2))
    eb = math.sqrt(max(0.0, 1 - (max(0.0, (xb + Lb) - x) / Lb) ** 2))
    d = top_of(x) - h
    g = math.sqrt(max(0.0, 1 - (1 - min(1.0, max(0.0, d) / D)) ** 2)) if d < D else 1.0
    return interp(BW, x) * interp(WH, h) * ef * eb * max(g, 0.0)

def y_shift(x, h, side):
    # big-toe side of the forefoot is straighter: shift the toe box medially
    return side * 0.006 * max(0.0, min(1.0, (x - 0.02) / 0.1)) * max(0.0, 1 - h / 0.08)

def collar_lift(x, h):
    if h <= 0.12: return 0.0
    return -0.36 * (x + 0.07) * ((h - 0.12) / (H - 0.12)) ** 2

def boot_point(x, y, h):
    return Vector((x, y, sole_z(x) + h + collar_lift(x, h)))

# ---------------------------------------------------------------- generic helpers
def rot_to(n):
    return Vector((0, 0, 1)).rotation_difference(Vector(n).normalized()).to_euler()

def slab_from_grid(name, outer, inner, m):
    """outer/inner: lists of rows (same shape). Builds a closed slab."""
    bm = bmesh.new()
    R, C = len(outer), len(outer[0])
    vo = [[bm.verts.new(p) for p in row] for row in outer]
    vi = [[bm.verts.new(p) for p in row] for row in inner]
    for r in range(R - 1):
        for c in range(C - 1):
            bm.faces.new((vo[r][c], vo[r][c + 1], vo[r + 1][c + 1], vo[r + 1][c]))
            bm.faces.new((vi[r][c], vi[r + 1][c], vi[r + 1][c + 1], vi[r][c + 1]))
    for r in range(R - 1):
        for c in (0, C - 1):
            bm.faces.new((vo[r][c], vo[r + 1][c], vi[r + 1][c], vi[r][c]))
    for r in (0, R - 1):
        for c in range(C - 1):
            bm.faces.new((vo[r][c], vi[r][c], vi[r][c + 1], vo[r][c + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=True)

def extrude_xz(name, poly, y0, y1, m, bev=0.0006):
    bm = bmesh.new()
    vs = [bm.verts.new((x, y0, z)) for x, z in poly]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    for v in ext["geom"]:
        if isinstance(v, bmesh.types.BMVert): v.co.y = y1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2, 30)
    return o

def plan_slab(name, outline, z0, z1, m, bev=0.0008):
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, z0)) for x, y in outline]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    for v in ext["geom"]:
        if isinstance(v, bmesh.types.BMVert): v.co.z = z1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    if bev: xk.bevel(o, bev, 2, 30)
    return o

def footprint(h, side, M=40, xmin=-1, xmax=1, grow=0.0):
    xf, xb = x_front(h), x_back(h)
    xs = [xb + (xf - xb) * (1 - math.cos(math.pi * i / (M - 1))) / 2 for i in range(M)]
    right = [(x, y_shift(x, h, side) + half_width(x, h, side) + grow) for x in xs]
    left = [(x, y_shift(x, h, side) - half_width(x, h, side) - grow) for x in reversed(xs[1:-1])]
    pts = right + left
    return [(x, y) for x, y in pts if xmin <= x <= xmax]

# ---------------------------------------------------------------- one skate
def build_skate(tag, side, mats):
    leather, inner_l, sole_m, heel_m, steel, lace_m, eyelet_m, pad_m = mats
    created = []
    def keep(o): created.append(o); return o

    # ---- boot upper: horizontal sections lofted
    hs = list(np.arange(0.0, 0.1, 0.0032)) + list(np.arange(0.1, H + 1e-6, 0.0065))
    M = 48
    bm = bmesh.new(); rings = []
    for h in hs:
        xf, xb = x_front(h), x_back(h)
        xs = [xb + (xf - xb) * (1 - math.cos(math.pi * i / (M - 1))) / 2 for i in range(M)]
        ring = [(x, y_shift(x, h, side) + half_width(x, h, side)) for x in xs]
        ring += [(x, y_shift(x, h, side) - half_width(x, h, side)) for x in reversed(xs[1:-1])]
        rings.append([bm.verts.new(boot_point(x, y, h)) for x, y in ring])
    N = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for k in range(N):
            bm.faces.new((a[k], a[(k + 1) % N], b[(k + 1) % N], b[k]))
    bm.faces.new(list(reversed(rings[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    top_ring = [v.co.copy() for v in rings[-1]]
    boot = keep(xk.from_bmesh(f"Boot{tag}", bm, leather, smooth=True))
    sd = boot.modifiers.new("Shell", 'SOLIDIFY'); sd.thickness = 0.0035; sd.offset = -1
    sd.material_offset = 1; boot.data.materials.append(inner_l)

    # padded collar roll around the opening
    keep(xk.tube(f"CollarPad{tag}", top_ring + [top_ring[0]], 0.0058, pad_m, res=2, bevel_res=3))

    # ---- front centre-line of the boot (in XZ) and its outward normal
    def centre(h):
        x = x_front(h) if h <= H else x_front(H) - 0.004 * (h - H) / 0.02
        hh = min(h, H)
        return boot_point(x, y_shift(x, hh, side), hh) + Vector((0, 0, max(0.0, h - H)))
    def normal(h):
        e = 0.002
        t = (centre(h + e) - centre(h - e)).normalized()
        return Vector((t.z, 0, -t.x)).normalized()
    def surf(h, lat, lift):
        """point on the boot at height-param h, lateral offset lat, lifted `lift` along surface normal"""
        c, n = centre(min(h, H - 0.004)), normal(min(h, H - 0.004))
        o = c + n * 0.06 + Vector((0, lat, 0))
        hit, hn, _, _ = bvh.ray_cast(o, -n)
        if hit is None: hit, hn = c + Vector((0, lat, 0)), n
        if h > H - 0.004: hit = hit + (centre(h) - centre(H - 0.004))
        return hit + hn * lift, hn

    # ---- tongue (padded, rises ~3 cm above collar front)
    th = list(np.linspace(0.050, H + 0.030, 26))
    lats = np.linspace(-0.023, 0.023, 9)
    outer, inner = [], []
    for i, h in enumerate(th):
        taper = 1.0 if h < H + 0.012 else math.sqrt(max(0.05, 1 - ((h - H - 0.012) / 0.019) ** 2))
        ro, ri = [], []
        for la in lats:
            p, n = surf(h, la * taper, 0.0045); q, _ = surf(h, la * taper, 0.0012)
            ro.append(p); ri.append(q)
        outer.append(ro); inner.append(ri)
    keep(slab_from_grid(f"Tongue{tag}", outer, inner, pad_m))

    # ---- lacing facings (quarters' edges) on both sides of the tongue
    fh = list(np.linspace(0.056, H - 0.004, 22))
    for s in (1, -1):
        la = [s * v for v in np.linspace(0.016, 0.034, 5)]
        outer = [[surf(h, l, 0.0072 - 0.0025 * abs(abs(l) - 0.016) / 0.018)[0] for l in la] for h in fh]
        inner = [[surf(h, l, 0.0005)[0] for l in la] for h in fh]
        keep(slab_from_grid(f"Facing{tag}{s}", outer, inner, leather))

    # ---- eyelets and speed hooks
    eh = list(np.linspace(0.062, 0.135, 7)); hh = [0.153, 0.172, 0.191]
    anchors = {1: [], -1: []}
    for s in (1, -1):
        for h in eh:
            p, n = surf(h, s * 0.024, 0.0072)
            keep(xk.prim("torus", "Eyelet", eyelet_m, loc=p, rot=rot_to(n), major_radius=0.0030,
                         minor_radius=0.0011, major_segments=16, minor_segments=6))
            anchors[s].append(p)
        for h in hh:
            p, n = surf(h, s * 0.026, 0.0068)
            up = (centre(h + 0.01) - centre(h)).normalized()
            pts = [p - n * 0.001, p + n * 0.004, p + n * 0.0062 - up * 0.0018, p + n * 0.0058 - up * 0.0042]
            keep(xk.tube("Hook", pts, 0.0010, eyelet_m, res=4, bevel_res=2))
            keep(xk.prim("cylinder", "HookRivet", eyelet_m, loc=p, rot=rot_to(n), radius=0.0026, depth=0.0012, vertices=12))
            anchors[s].append(p + n * 0.0045 - up * 0.0035)

    # ---- laces: straight bar at the bottom, then criss-cross; over/under alternates
    def mid(a, b, h_lo, h_hi, over):
        hm = (h_lo + h_hi) / 2
        c, n = surf(hm, 0.0, 0.0045 + (0.0028 if over else 0.0010))
        return c
    allh = eh + hh
    lace_pts_r = [anchors[1][0], surf(allh[0], 0, 0.0055)[0], anchors[-1][0]]
    keep(xk.tube("LaceBar", lace_pts_r, 0.0015, lace_m, res=6, bevel_res=2))
    for i in range(len(allh) - 1):
        for s in (1, -1):
            a, b = anchors[s][i], anchors[-s][i + 1]
            over = (s == 1) == (i % 2 == 0)
            m_ = mid(a, b, allh[i], allh[i + 1], over)
            keep(xk.tube("Lace", [a, (a + m_) / 2 + (surf(allh[i], 0, 0.006)[1]) * 0.0012, m_, (m_ + b) / 2, b],
                         0.0015, lace_m, res=5, bevel_res=2))
    # bow knot at the top
    k, kn = surf(hh[-1] + 0.006, 0.0, 0.0085)
    up = (centre(H) - centre(H - 0.02)).normalized()
    for s in (1, -1):
        lat = Vector((0, s, 0))
        loop = [k, k + lat * 0.014 + up * 0.010 + kn * 0.004, k + lat * 0.030 + up * 0.006 + kn * 0.006,
                k + lat * 0.032 - up * 0.004 + kn * 0.005, k + lat * 0.014 - up * 0.004 + kn * 0.003, k]
        keep(xk.tube("BowLoop", loop, 0.0015, lace_m, res=6, bevel_res=2))
        tail = [k, k + lat * 0.010 - up * 0.012 + kn * 0.004, k + lat * 0.018 - up * 0.030 + kn * 0.010,
                k + lat * 0.024 - up * 0.050 + kn * 0.014]
        keep(xk.tube("LaceTail", tail, 0.0015, lace_m, res=6, bevel_res=2))
        keep(xk.prim("cylinder", "Aglet", eyelet_m, loc=tail[-1] + (tail[-1] - tail[-2]).normalized() * 0.006,
                     rot=rot_to(tail[-1] - tail[-2]), radius=0.0017, depth=0.012, vertices=10))
    keep(xk.prim("uv_sphere", "BowKnot", lace_m, loc=k, radius=0.0042, segments=12, ring_count=8, scale=(1.3, 1.0, 0.8)))

    # ---- back stay: raised vertical leather strip over the heel seam
    bh = list(np.linspace(0.004, H - 0.002, 30))
    back = []
    for h in bh:
        x = x_back(h); c = boot_point(x, y_shift(x, h, side), h)
        hit, hn, _, _ = bvh.ray_cast(c + Vector((-0.05, 0, 0)), Vector((1, 0, 0)))
        if hit: back.append(hit + hn * 0.0012)
    keep(xk.tube(f"BackStay{tag}", back, 0.0035, leather, res=2, bevel_res=2)).scale = (1, 1, 1)

    # ---- leather sole (follows the arch) and stacked heel
    S_T = 0.006
    fp = footprint(0.0, side, M=60, grow=0.0015)
    bm = bmesh.new()
    top = [bm.verts.new((x, y, sole_z(x))) for x, y in fp]
    bot = [bm.verts.new((x, y, sole_z(x) - S_T)) for x, y in fp]
    n = len(fp)
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    for i in range(n):
        bm.faces.new((bot[i], bot[(i + 1) % n], top[(i + 1) % n], top[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sole = keep(xk.from_bmesh(f"Sole{tag}", bm, sole_m, smooth=False)); xk.bevel(sole, 0.0012, 2, 30)
    heel_fp = [(x, y) for x, y in footprint(0.0, side, M=60, grow=0.0005)]
    heel_fp = [(x, y) for x, y in heel_fp if x <= -0.048]
    z0, z1 = 0.040, 0.078 - S_T
    nl = 4
    for i in range(nl):
        za = z0 + (z1 - z0) * i / nl; zb = z0 + (z1 - z0) * (i + 1) / nl - 0.0004
        keep(plan_slab("HeelLift", heel_fp, za, zb, heel_m if i % 2 == 0 else sole_m, 0.0006))

    # ---- blade (4 mm steel), rocker radius 2.2 m, toe pick teeth
    R, xc = 2.2, -0.010
    poly = []
    # tail top -> tail bottom (rounded)
    for k in range(7):
        a = math.pi / 2 + math.pi / 2 * k / 6
        poly.append((-0.118 + 0.007 * math.cos(a), 0.010 + 0.007 * math.sin(a) * 1.25 - 0.001))
    for k in range(40):
        x = -0.118 + (0.088 + 0.118) * k / 39
        poly.append((x, R - math.sqrt(R * R - (x - xc) ** 2)))
    # toe picks along an elliptical arc, drag pick lowest & largest
    cx_, cz_, rx, rz = 0.088, 0.050, 0.038, 0.046
    nt = 6
    for i in range(nt):
        a0 = -math.pi / 2 + (math.pi / 2) * i / nt; a1 = -math.pi / 2 + (math.pi / 2) * (i + 1) / nt
        depth = 0.0075 if i == 0 else 0.0055 - 0.0004 * i
        inner = 1 - depth / rx
        poly.append((cx_ + rx * inner * math.cos(a0 + 0.05), cz_ + rz * inner * math.sin(a0 + 0.05)))
        am = a0 + (a1 - a0) * 0.25
        poly.append((cx_ + rx * 1.02 * math.cos(am) + 0.0015, cz_ + rz * 1.02 * math.sin(am) - 0.0035))
    poly.append((0.124, 0.050))
    # underside of the sole plate back to the front stanchion, then the bridge and rear stanchion
    poly += [(0.100, 0.050), (0.030, 0.050), (0.012, 0.047), (0.000, 0.036), (-0.010, 0.026), (-0.022, 0.0215),
             (-0.040, 0.021), (-0.052, 0.025), (-0.060, 0.034), (-0.064, 0.040), (-0.108, 0.040), (-0.114, 0.030),
             (-0.117, 0.020)]
    by = y_shift(0.0, 0.0, side) * 0.5
    blade = keep(extrude_xz(f"Blade{tag}", poly, by - 0.002, by + 0.002, steel, 0.0004))
    # mounting plates and screws
    def plate(name, x0, x1, w0, w1, z):
        out = []
        for k in range(10):
            a = -math.pi / 2 + math.pi * k / 9
            out.append((x1 - w1 * 0.3 + w1 * 0.3 * math.cos(a), by + w1 * math.sin(a)))
        for k in range(10):
            a = math.pi / 2 + math.pi * k / 9
            out.append((x0 + w0 * 0.3 + w0 * 0.3 * math.cos(a), by + w0 * math.sin(a)))
        keep(plan_slab(name, out, z - 0.0028, z, steel, 0.0006))
        for (sx, sw) in ((x0 + 0.012, w0), (x1 - 0.012, w1), ((x0 + x1) / 2, (w0 + w1) / 2)):
            for s in (1, -1):
                keep(xk.prim("uv_sphere", "Screw", steel, loc=(sx, by + s * sw * 0.7, z - 0.0028), radius=0.0026,
                             segments=10, ring_count=6, scale=(1, 1, 0.5)))
    plate("SolePlate", 0.004, 0.124, 0.024, 0.030, 0.053)
    plate("HeelPlate", -0.118, -0.058, 0.025, 0.026, 0.040)
    return created

# ---------------------------------------------------------------- build
def build():
    leather = xk.mat("White boot leather", (0.84, 0.82, 0.78), rough=0.42, coat=0.35, sheen=0.2)
    inner_l = xk.mat("Lining", (0.70, 0.66, 0.60), rough=0.85, sheen=0.5)
    pad = xk.mat("Padded collar leather", (0.86, 0.84, 0.80), rough=0.5, sheen=0.3)
    sole_m = xk.mat("Sole leather", (0.20, 0.10, 0.045), rough=0.6, coat=0.2)
    heel_m = xk.mat("Heel leather dark", (0.13, 0.065, 0.03), rough=0.6, coat=0.2)
    steel = xk.mat("Chrome blade steel", (0.86, 0.86, 0.88), rough=0.12, metal=1.0)
    lace = xk.mat("Cotton lace", (0.88, 0.87, 0.84), rough=0.9, sheen=0.6)
    eyelet = xk.mat("Nickel eyelets", (0.80, 0.80, 0.80), rough=0.25, metal=1.0)
    mats = (leather, inner_l, sole_m, heel_m, steel, lace, eyelet, pad)
    for tag, side, loc, rz in (("L", -1, (0.012, 0.068, 0), math.radians(5)), ("R", 1, (-0.012, -0.068, 0), math.radians(-3))):
        objs = build_skate(tag, side, mats)
        root = xk.link(__import__("bpy").data.objects.new(f"Skate{tag}", None))
        for o in objs:
            if o.parent is None: o.parent = root
        root.location = loc; root.rotation_euler = (0, 0, rz)
