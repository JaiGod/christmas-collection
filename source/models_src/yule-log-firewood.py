"""Birch yule log centrepiece: a half-split white-birch log (flat split face down so it cannot roll),
three 7/8 in (22 mm) holes drilled into the bark top holding red taper candles, dressed with fir sprigs,
holly leaves, red berries and a small cone.
Reference: typical handmade birch-log candle holders ~16 in long x 4 in dia, 3 x 7/8 in drilled taper holes ~1 in deep;
standard 7/8 in taper candles; Betula papyrifera bark (white, dark horizontal lenticels, black branch scars)."""
import math, random, bmesh
import numpy as np
import bpy
import xk
from mathutils import Vector, Matrix

META = dict(name="Birch Yule Log Centerpiece", category="Candles & Lights",
            real_size="Log 410 mm long x 105 mm dia (split flat, 75 mm tall); 3 holes 23 mm dia x 25 mm deep; tapers 22 mm x 200 mm",
            description="White-birch log split flat on the underside, three drilled holes holding red taper candles with flames, dressed with Fraser-fir sprigs, holly leaves, red berries and a cone.",
            reference="Handmade birch-log taper/tealight centrepieces (~16 x 4 in, 7/8 in drilled holes); paper-birch bark appearance; standard 7/8 in dinner tapers")

L = 0.41          # log length (X)
R = 0.0525        # mean radius
FLAT = -0.30      # split plane at z = FLAT*R relative to log axis -> log height = 1.3 R
ZC = -FLAT * R    # axis height above floor

def rnoise(x, a):
    """Deterministic irregularity of the log radius (bulges, slight taper, ovality)."""
    t = x / L
    return (1 + 0.035 * math.sin(a * 2 + 0.7) + 0.02 * math.sin(a * 3 + t * 5) + 0.025 * math.sin(t * 7.3 + 1.1)
            - 0.04 * t + 0.015 * math.sin(t * 19 + a))

def surf_top(x):
    return ZC + R * rnoise(x, math.pi / 2)

# ---------------------------------------------------------------- textures
def bark_tex(W=1024, H=512, seed=4):
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, W)[None, :]; v = np.linspace(0, 1, H)[:, None]
    base = np.array([0.80, 0.78, 0.72], np.float32)
    col = np.ones((H, W, 3), np.float32) * base
    # soft creamy / grey-pink mottling
    mot = (0.5 + 0.5 * np.sin(u * 13 + np.sin(v * 9) * 2) * np.sin(v * 17 + u * 4))
    col *= (0.93 + 0.07 * mot)[..., None]
    col[..., 2] *= (0.95 + 0.05 * np.sin(u * 7 + v * 3))
    # lenticels: dark horizontal dashes running around the trunk (along v)
    img = np.zeros((H, W), np.float32)
    for _ in range(420):
        cu = rng.integers(0, W); cv = rng.integers(0, H)
        ln = rng.integers(8, 70); th = int(rng.choice([1, 2, 2, 3, 4, 5]))
        v0 = cv; v1 = min(H, cv + ln)
        img[v0:v1, max(0, cu - th // 2):cu + th // 2 + 1] = np.maximum(img[v0:v1, max(0, cu - th // 2):cu + th // 2 + 1], rng.uniform(0.5, 1))
    # black branch-scar "chevrons" and rough patches
    U, V = np.meshgrid(np.arange(W), np.arange(H))
    for _ in range(7):
        cu = rng.integers(40, W - 40); cv = rng.integers(30, H - 30); s = rng.uniform(10, 26)
        du = (U - cu) / s; dv = (V - cv) / (s * 1.6)
        chev = np.exp(-((du - 0.6 * np.abs(dv)) ** 2) * 6) * np.exp(-dv ** 2 * 0.8)
        img = np.maximum(img, np.clip(chev * 1.3, 0, 1))
    for _ in range(10):
        cu = rng.integers(0, W); cv = rng.integers(0, H); s = rng.uniform(15, 40)
        d = ((U - cu) ** 2 + ((V - cv) * 0.6) ** 2) / s ** 2
        img = np.maximum(img, 0.35 * np.exp(-d) * (rng.random((H, W)) > 0.45))
    dark = np.array([0.07, 0.06, 0.05], np.float32)
    col = col * (1 - img[..., None]) + dark * img[..., None]
    # inner orange bark where outer layer has peeled
    for _ in range(4):
        cu = rng.integers(0, W); cv = rng.integers(0, H)
        ang = np.arctan2(V - cv, U - cu)
        edge = 1 + 0.35 * np.sin(ang * 3 + rng.uniform(0, 6)) + 0.2 * np.sin(ang * 7 + rng.uniform(0, 6))
        d = (((U - cu) / 34.0) ** 2 + ((V - cv) / 16.0) ** 2) / edge ** 2
        m = np.clip((1 - d) * 4, 0, 1) * (0.75 + 0.25 * rng.random((H, W)))
        col = col * (1 - m[..., None] * 0.85) + np.array([0.55, 0.30, 0.16]) * m[..., None] * 0.85
    col *= (0.97 + 0.06 * rng.random((H, W, 1)))
    rgba = np.ones((H, W, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return rgba

def endgrain_tex(n=512, seed=2):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n * 2 - 1
    r = np.sqrt(x ** 2 + y ** 2); a = np.arctan2(y, x)
    rr = r * (1 + 0.04 * np.sin(a * 3 + 1) + 0.02 * np.sin(a * 7))
    rings = 0.5 + 0.5 * np.sin(rr * 2 * math.pi * 16)
    base = np.array([0.78, 0.66, 0.48]); late = np.array([0.66, 0.52, 0.35])
    col = base * (1 - rings[..., None] * 0.5) + late * rings[..., None] * 0.5
    # darker heart, radial checks (drying cracks), saw marks
    col *= (0.86 + 0.14 * np.clip(rr, 0, 1))[..., None]
    for k in range(5):
        ang = rng.uniform(-math.pi, math.pi)
        da = np.angle(np.exp(1j * (a - ang)))
        crack = np.exp(-(da * r * 160) ** 2) * (r < rng.uniform(0.4, 0.8))
        col *= (1 - 0.6 * crack)[..., None]
    col *= (0.96 + 0.04 * np.sin(x * 90 + y * 6))[..., None]
    col *= (0.97 + 0.05 * rng.random((n, n, 1)))
    rgba = np.ones((n, n, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return rgba

def longgrain_tex(W=1024, H=256, seed=5):
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, W)[None, :]; v = np.linspace(0, 1, H)[:, None]
    warp = 0.03 * np.sin(u * 6 + 1) + 0.01 * np.sin(u * 23)
    g = 0.5 + 0.5 * np.sin((v + warp) * 2 * math.pi * 14)
    base = np.array([0.80, 0.68, 0.50]); dark = np.array([0.62, 0.48, 0.32])
    col = base * (1 - g[..., None] * 0.55) + dark * g[..., None] * 0.55
    col *= (0.93 + 0.1 * rng.random((H, 1, 1)))      # split fibres
    col *= (0.97 + 0.05 * rng.random((H, W, 1)))
    rgba = np.ones((H, W, 4), np.float32); rgba[..., :3] = np.clip(col, 0, 1)
    return rgba

# ---------------------------------------------------------------- log
def build_log():
    m_bark = xk.image_mat("Birch bark", bark_tex(), rough=0.75)
    m_end = xk.image_mat("Birch end grain", endgrain_tex(), rough=0.85)
    m_split = xk.image_mat("Birch split face", longgrain_tex(), rough=0.9)
    nx, na = 60, 72
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    zflat = FLAT * R
    for i in range(nx + 1):
        x = -L / 2 + L * i / nx
        ring = []
        for j in range(na):
            a = 2 * math.pi * j / na
            r = R * rnoise(x + L / 2, a)
            y = r * math.cos(a); z = r * math.sin(a)
            # sawn ends are slightly out of square
            xx = x + (0.004 * z / R if i == 0 else (-0.003 * y / R if i == nx else 0))
            ring.append(bm.verts.new((xx, y, max(z, zflat))))
        rings.append(ring)
    def flatq(f): return all(abs(v.co.z - zflat) < 1e-7 for v in f.verts)
    for i in range(nx):
        for j in range(na):
            j2 = (j + 1) % na
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][j2], rings[i][j2]))
            if flatq(f):
                f.material_index = 2
                for lp in f.loops:
                    c = lp.vert.co; lp[uvl].uv = ((c.x + L / 2) / L, (c.y + R) / (2 * R))
            else:
                for lp, (ii, jj) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                    lp[uvl].uv = (ii / nx, jj / na)
    for ring, rev in ((rings[0], True), (rings[-1], False)):
        f = bm.faces.new(list(reversed(ring)) if rev else ring)
        f.material_index = 1
        for lp in f.loops:
            c = lp.vert.co; lp[uvl].uv = (0.5 + c.y / (2.3 * R), 0.5 + c.z / (2.3 * R))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    log = xk.from_bmesh("Log", bm, None)
    for m in (m_bark, m_end, m_split): log.data.materials.append(m)
    # the split face is flat: mark those faces flat-shaded
    for p in log.data.polygons:
        if p.material_index != 0: p.use_smooth = False
    log.location.z = ZC
    return log

def drill(log, xs, hole_r=0.0115, depth=0.025):
    m_bore = xk.mat("Drilled bore", (0.70, 0.58, 0.40), rough=0.9)
    cutters = []
    for x in xs:
        zt = surf_top(x)
        c = xk.prim("cylinder", "cut", m_bore, loc=(x, 0, zt - depth + 0.02), radius=hole_r, depth=0.04, vertices=32)
        cutters.append(c)
    for c in cutters:
        md = log.modifiers.new("Drill", 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.object = c; md.solver = 'EXACT'
        md.material_mode = 'TRANSFER'
        xk.apply_mods(log)
        bpy.data.objects.remove(c)
    return log

# ---------------------------------------------------------------- candles
def candle(name, x, zbot, h, m_wax, m_wick, m_flame, m_glow, rng):
    r0, r1 = 0.011, 0.0092
    prof = [(0, zbot), (r0 - 0.0006, zbot), (r0, zbot + 0.0008)]
    for k in range(1, 9):
        t = k / 9
        prof.append((r0 + (r1 - r0) * t ** 1.3, zbot + h * 0.93 * t))
    zt = zbot + h
    prof += [(r1 * 0.97, zt - 0.002), (r1 * 0.85, zt - 0.0003), (r1 * 0.55, zt - 0.0014), (r1 * 0.3, zt - 0.0022), (0, zt - 0.0024)]
    c = xk.lathe(name, prof, m_wax, segments=40)
    c.location.x = x
    # drip running down one side
    a = rng.uniform(0, 2 * math.pi)
    pts = []
    for k in range(6):
        t = k / 5
        z = zt - 0.001 - t * h * rng.uniform(0.16, 0.24)
        rr = r1 + (r0 - r1) * (1 - (z - zbot) / h) + 0.0004
        pts.append((x + rr * math.cos(a + 0.02 * k), rr * math.sin(a + 0.02 * k), z))
    xk.tube(name + "_drip", pts, 0.0013, m_wax, res=6, bevel_res=2)
    xk.prim("uv_sphere", name + "_dripend", m_wax, loc=pts[-1], radius=0.0017, segments=12, ring_count=8)
    # wick: slightly curled, charred
    wz = zt - 0.0024
    xk.tube(name + "_wick", [(x, 0, wz - 0.001), (x + 0.0004, 0, wz + 0.004), (x + 0.0016, 0.0003, wz + 0.0085)], 0.0006, m_wick, res=6, bevel_res=1)
    xk.prim("uv_sphere", name + "_ember", m_glow, loc=(x + 0.0017, 0.0003, wz + 0.0088), radius=0.0008, segments=8, ring_count=6)
    # flame (teardrop), bluish base
    fz = wz + 0.003
    fp = [(0, fz), (0.0028, fz + 0.002), (0.0045, fz + 0.007), (0.0042, fz + 0.012), (0.0028, fz + 0.019), (0.0010, fz + 0.026), (0, fz + 0.029)]
    f = xk.lathe(name + "_flame", fp, m_flame, segments=24)
    f.location.x = x + 0.0006

# ---------------------------------------------------------------- greenery
def needle(bm, base, d, side, L, w=0.0013, th=0.0006):
    d = d.normalized(); side = (side - d * side.dot(d)).normalized(); up = d.cross(side)
    vs = [bm.verts.new(base + side * w / 2), bm.verts.new(base + up * th / 2),
          bm.verts.new(base - side * w / 2), bm.verts.new(base - up * th / 2)]
    tip = bm.verts.new(base + d * L)
    for i in range(4): bm.faces.new((vs[i], vs[(i + 1) % 4], tip))
    bm.faces.new(list(reversed(vs)))

def surface_z(x, y):
    """Top of the bark at (x, y) — so greenery rests on the log."""
    a = math.acos(max(-1, min(1, y / R)))
    return ZC + R * rnoise(x + L / 2, a) * math.sin(a)

def fir_sprig(name, start, direction, length, m_stem, m_needle, rng, droop=0.0):
    bm = bmesh.new()
    d0 = Vector(direction).normalized()
    n = 20
    pts = []
    for i in range(n + 1):
        t = i / n
        p = Vector(start) + d0 * length * t
        p.z = max(surface_z(p.x, max(-R, min(R, p.y))) + 0.003, 0.003) if abs(p.y) < R * 0.98 else 0.003 + droop * 0
        pts.append(p)
    # smooth z along the run, lying on the log and drooping over its side
    stems = [(pts, 0.0015)]
    for k in range(1, 7):
        i = int(n * k / 7.5)
        p = pts[i]; tang = (pts[i + 1] - pts[i]).normalized()
        sg = 1 if k % 2 else -1
        sd = (tang + Vector((-tang.y, tang.x, 0)).normalized() * sg * 0.9).normalized()
        L2 = length * rng.uniform(0.28, 0.4) * (1 - k / 7)
        sp = [p + sd * L2 * j / 8 for j in range(9)]
        for q in sp:
            if abs(q.y) < R * 0.97: q.z = max(q.z, surface_z(q.x, q.y) + 0.003)
        stems.append((sp, 0.0009))
    for sp, r in stems:
        for i in range(len(sp) - 1):
            tang = (sp[i + 1] - sp[i]).normalized()
            seg = (sp[i + 1] - sp[i]).length
            m = max(1, int(seg / 0.0019))
            side = Vector((-tang.y, tang.x, 0))
            if side.length < 1e-6: side = Vector((1, 0, 0))
            side.normalize()
            nrm = tang.cross(side).normalized()
            if nrm.z < 0: nrm = -nrm
            for j in range(m):
                p = sp[i].lerp(sp[i + 1], j / m)
                for sg in (1, -1):
                    dd = (side * sg * 0.85 + tang * 0.45 + nrm * rng.uniform(0.05, 0.3)).normalized()
                    needle(bm, p, dd, tang, rng.uniform(0.013, 0.019))
                if rng.random() < 0.6:
                    dd = (tang * 0.6 + nrm * 0.9 + side * rng.uniform(-0.4, 0.4)).normalized()
                    needle(bm, p, dd, side, rng.uniform(0.009, 0.013))
    xk.from_bmesh(name + "_needles", bm, m_needle, smooth=False)
    for k, (sp, r) in enumerate(stems):
        xk.tube(f"{name}_stem{k}", [tuple(p) for p in sp], r, m_stem, res=4, bevel_res=1)

def holly_leaf(name, base, d, m, L=0.06, W=0.028, roll=0.0, tilt=0.15):
    """Holly blade with 4 spines per side, wavy margin, V-fold, real thickness."""
    nu, nv = 28, 6
    bm = bmesh.new()
    spines = [0.18, 0.4, 0.62, 0.84]
    grid = []
    for i in range(nu + 1):
        t = i / nu
        env = math.sin(math.pi * min(1, t * 1.05)) ** 0.8
        bump = 0
        for s in spines: bump = max(bump, math.exp(-((t - s) / 0.04) ** 2))
        hw = 0.5 * W * env * (0.78 + 0.32 * bump)
        row = []
        for j in range(nv + 1):
            s = -1 + 2 * j / nv
            z = 0.22 * abs(s) * hw + 0.0025 * abs(s) * math.sin(t * 22 + (s > 0) * 1.6) * (abs(s) ** 2)
            row.append(bm.verts.new((t * L, s * hw, z)))
        grid.append(row)
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.0004)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m)
    dv = Vector(d).normalized()
    y = Vector((0, 0, 1)).cross(dv).normalized(); z = dv.cross(y)
    M = (Matrix.Rotation(roll, 3, dv) @ Matrix((dv, y, z)).transposed())
    M = Matrix.Rotation(tilt, 3, y) @ M
    M4 = M.to_4x4(); M4.translation = Vector(base)
    o.matrix_world = M4
    return o

def build():
    rng = random.Random(11)
    log = build_log()
    xs = [-0.12, 0.0, 0.12]
    drill(log, xs)
    m_wax = xk.mat("Taper wax red", (0.36, 0.008, 0.012), rough=0.35, sss=0.15)
    m_wick = xk.mat("Wick charred", (0.03, 0.025, 0.02), rough=0.9)
    m_flame = xk.mat("Flame", (1.0, 0.6, 0.2), rough=0.5, emit=(1.0, 0.55, 0.15), emit_strength=12.0)
    m_glow = xk.mat("Wick ember", (1.0, 0.3, 0.05), emit=(1.0, 0.3, 0.05), emit_strength=6.0)
    hs = [0.20, 0.23, 0.20]
    for i, (x, h) in enumerate(zip(xs, hs)):
        zbot = surf_top(x) - 0.025 + 0.0005
        candle(f"Taper{i}", x, zbot, h, m_wax, m_wick, m_flame, m_glow, rng)
    # greenery
    m_needle = xk.mat("Fir needles", (0.035, 0.11, 0.05), rough=0.55)
    m_stem = xk.mat("Fir stem", (0.18, 0.11, 0.05), rough=0.8)
    nr = random.Random(5)
    fir_sprig("FirA", (-0.205, 0.035, 0), (1, -0.18, 0), 0.17, m_stem, m_needle, nr)
    fir_sprig("FirB", (0.205, -0.03, 0), (-1, 0.15, 0), 0.17, m_stem, m_needle, nr)
    fir_sprig("FirC", (-0.04, -0.05, 0), (1, 0.55, 0), 0.10, m_stem, m_needle, nr)
    fir_sprig("FirD", (0.05, 0.045, 0), (-1, -0.6, 0), 0.09, m_stem, m_needle, nr)
    fir_sprig("FirE", (-0.17, -0.03, 0), (1, 0.3, 0), 0.11, m_stem, m_needle, nr)
    fir_sprig("FirF", (0.17, 0.035, 0), (-1, -0.35, 0), 0.10, m_stem, m_needle, nr)
    m_holly = xk.mat("Holly leaf", (0.02, 0.09, 0.03), rough=0.25, coat=0.6)
    m_berry = xk.mat("Holly berry", (0.55, 0.01, 0.015), rough=0.2, coat=0.8)
    m_calyx = xk.mat("Berry calyx", (0.04, 0.03, 0.02), rough=0.7)
    for k, (cx, sgn) in enumerate(((-0.06, 1), (0.06, -1))):
        for j, ang in enumerate((0.5, 1.4, -0.4)):
            d = (math.cos(ang) * sgn, math.sin(ang) * 0.8, 0)
            bx, by = cx + 0.004 * j, 0.008 * sgn
            holly_leaf(f"Holly{k}{j}", (bx, by, surface_z(bx, by) + 0.003), d, m_holly, L=rng.uniform(0.05, 0.062), tilt=0.12 + 0.05 * j, roll=0.2 * (j - 1))
        for b in range(5):
            a = b * 2.4
            px, py = cx + 0.006 * math.cos(a) * 1.3, 0.008 * sgn + 0.006 * math.sin(a)
            z = surface_z(px, py) + 0.008 + 0.002 * (b % 2)
            xk.prim("uv_sphere", f"Berry{k}{b}", m_berry, loc=(px, py, z), radius=0.0045, segments=14, ring_count=10)
            xk.prim("uv_sphere", f"BerryDot{k}{b}", m_calyx, loc=(px, py, z + 0.0043), radius=0.0009, segments=6, ring_count=4)
    # small cone tucked between candles at the far end (spiral of scales)
    m_cone = xk.mat("Cone scales", (0.23, 0.12, 0.05), rough=0.8)
    cx, cy = 0.17, 0.03
    cz = surface_z(cx, cy) + 0.013
    bm = bmesh.new()
    n = 55
    for i in range(n):
        t = i / n
        a = i * 2.39996
        rr = 0.013 * math.sin(math.pi * (0.15 + 0.8 * t)) + 0.002
        p = Vector((rr * math.cos(a), rr * math.sin(a), t * 0.042))
        dv = Vector((math.cos(a), math.sin(a), 0.6 - t)).normalized()
        sz = 0.006 * math.sin(math.pi * (0.1 + 0.85 * t)) + 0.002
        ret = bmesh.ops.create_cube(bm, size=1.0)
        vs = ret["verts"]
        M = Matrix.Translation(p) @ (Matrix((dv, Vector((0, 0, 1)).cross(dv).normalized(), dv.cross(Vector((0, 0, 1)).cross(dv).normalized())))).transposed().to_4x4() @ Matrix.Diagonal((sz * 1.4, sz * 1.6, sz * 0.35, 1))
        bmesh.ops.transform(bm, matrix=M, verts=vs)
    cone = xk.from_bmesh("Cone", bm, m_cone, smooth=False)
    xk.bevel(cone, 0.0006, 1)
    cone.matrix_world = Matrix.Translation((cx, cy, cz)) @ Matrix.Rotation(math.radians(80), 4, 'Y') @ Matrix.Rotation(0.4, 4, 'Z')
