"""Lauscha-style clip-on blown-glass bird with spun-glass tail.
Reference: traditional Lauscha (Thuringia) glass birds sold by Manufactum / Kaethe Wohlfahrt and vintage
West-German clip birds: ~9-10 cm silvered, hand-lacquered glass body, painted eyes and glitter wings,
a fanned brush of white spun-glass fibres (~6-7 cm) in the open tail stem, and a stamped tin spring clip
crimped to a small glass nub under the belly."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Clip-on Glass Bird Ornament", category="Tree Ornaments",
            real_size="~178 mm long incl. spun-glass tail (glass body ~100 mm incl. beak), 33 mm body width (tail fan 84 mm), 54 mm tall incl. clip",
            description="Mouth-blown, silvered Lauscha-style bird hand-painted red with a white belly, glitter-gold wings "
                        "and painted eyes, a fanned spun-glass fibre tail and a stamped tin spring clip with coil spring.",
            reference="Traditional Lauscha clip-on glass birds (Manufactum, Kaethe Wohlfahrt) and vintage West-German spun-glass-tail clip birds")

# centre-line control points along X (tail stem -> head): x, zc, ry (half width), rz (half height)
CTRL = [(-0.046, 0.0060, 0.0030, 0.0030), (-0.043, 0.0055, 0.0032, 0.0032), (-0.040, 0.0048, 0.0045, 0.0042),
        (-0.032, 0.0030, 0.0085, 0.0080), (-0.020, 0.0012, 0.0130, 0.0122), (-0.008, 0.0002, 0.0160, 0.0150),
        (0.004, 0.0000, 0.0165, 0.0158), (0.016, 0.0010, 0.0150, 0.0145), (0.026, 0.0040, 0.0115, 0.0115),
        (0.032, 0.0075, 0.0095, 0.0098), (0.037, 0.0100, 0.0098, 0.0100), (0.043, 0.0118, 0.0105, 0.0105)]
HEAD_C, HEAD_R = 0.043, 0.0105


def centreline(n=150):
    xs = np.linspace(CTRL[0][0], CTRL[-1][0], n)
    c = np.array(CTRL)
    zc = np.interp(xs, c[:, 0], c[:, 1]); ry = np.interp(xs, c[:, 0], c[:, 2]); rz = np.interp(xs, c[:, 0], c[:, 3])
    k = np.exp(-0.5 * (np.arange(-7, 8) / 3.0) ** 2); k /= k.sum()
    sm = lambda a: np.convolve(np.pad(a, 7, mode="edge"), k, mode="valid")
    zc, ry, rz = sm(zc), sm(ry), sm(rz)
    # spherical head cap
    t = np.linspace(0, math.pi / 2, 22)[1:]
    hx = HEAD_C + HEAD_R * np.sin(t); hr = HEAD_R * np.cos(t)
    xs = np.concatenate([xs, hx]); zc = np.concatenate([zc, np.full_like(hx, zc[-1])])
    ry = np.concatenate([ry, hr * ry[-1] / HEAD_R]); rz = np.concatenate([rz, hr * rz[-1] / HEAD_R])
    ry[-1] = rz[-1] = 0.0
    return xs, zc, ry, rz


def paint_texture(xs, ry, W=1024, H=512):
    """u along body length, v = angle around X axis (0 = back/top, 0.5 = belly)."""
    L = xs[-1] - xs[0]
    uu = (np.arange(W) + 0.5) / W
    vv = (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(uu, vv)
    X = xs[0] + U * L
    R = np.interp(X, xs, ry) + 1e-4
    th = (V - 0.5) * 2 * math.pi            # -pi..pi, 0 = belly
    th = np.where(th >= 0, math.pi - th, -math.pi - th)  # remap so 0 = back, +-pi = belly
    S = th * R                               # arc length from back line (m)
    rng = np.random.default_rng(7)
    red = np.array([0.66, 0.07, 0.08]); white = np.array([0.93, 0.92, 0.88]); gold = np.array([0.95, 0.74, 0.30])
    blk = np.array([0.03, 0.03, 0.03])
    # belly blend: |th| > 1.9 rad white
    b = np.clip((np.abs(th) - 1.75) / 0.35, 0, 1)[..., None]
    col = red * (1 - b) + white * b
    # wing: ellipse on each side centred at th=+-1.25 rad, x -0.030..0.012
    for sgn in (1, -1):
        cx, cw = -0.010, 0.024
        a = (X - cx) / cw
        t = (th - sgn * 1.15) / 0.55
        # teardrop wing pointing back
        wing = (a ** 2 + (t * (1 + 0.6 * np.clip(-a, 0, 1))) ** 2) < 1.0
        feathers = (np.sin(t * math.pi * 5.0 + 2.2 * np.clip(-a, 0, 2) ** 2) > 0.72) & (a < 0.45)   # feather lines sweeping to the wing tip
        edge = (a ** 2 + (t * (1 + 0.6 * np.clip(-a, 0, 1))) ** 2) > 0.80
        w = wing[..., None]
        wc = np.where((feathers | edge)[..., None], gold * 0.55, gold)
        col = np.where(w, wc, col)
        # painted eye: black dot with white ring
        ex, eth = 0.047, sgn * 1.05
        d = np.sqrt((X - ex) ** 2 + ((th - eth) * R) ** 2)
        col = np.where((d < 0.0022)[..., None], white, col)
        col = np.where((d < 0.0015)[..., None], blk, col)
    # glitter speckle on red back
    spark = (rng.random((H, W)) > 0.985)[..., None] & (b < 0.5)
    col = np.where(spark, np.minimum(col + 0.35, 1.0), col)
    img = np.ones((H, W, 4), np.float32); img[..., :3] = col
    return img


def body_mesh(xs, zc, ry, rz, nseg=56):
    bm = bmesh.new(); uv = bm.loops.layers.uv.new("UVMap")
    L = xs[-1] - xs[0]
    rings = []
    for i in range(len(xs) - 1):
        ring = []
        for j in range(nseg):
            a = 2 * math.pi * j / nseg                     # 0 = top (+Z)
            ring.append(bm.verts.new((xs[i], ry[i] * math.sin(a), zc[i] + rz[i] * math.cos(a))))
        rings.append(ring)
    tip = bm.verts.new((xs[-1], 0, zc[-1]))
    def setuv(f, uvs):
        for lp, t in zip(f.loops, uvs): lp[uv].uv = t
    for i in range(len(rings) - 1):
        u0 = (xs[i] - xs[0]) / L; u1 = (xs[i + 1] - xs[0]) / L
        for j in range(nseg):
            j1 = (j + 1) % nseg
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][j1], rings[i][j1]))
            v0 = j / nseg; v1 = (j + 1) / nseg
            setuv(f, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    for j in range(nseg):
        f = bm.faces.new((rings[-1][j], tip, rings[-1][(j + 1) % nseg]))
        u0 = (xs[-2] - xs[0]) / L
        setuv(f, [(u0, j / nseg), (1.0, (j + 0.5) / nseg), (u0, (j + 1) / nseg)])
    # open tail stem: a short inner wall (glass thickness 0.5 mm) then closed inside
    inner = [bm.verts.new((xs[0], ry[0] * 0.8 * math.sin(2 * math.pi * j / nseg), zc[0] + rz[0] * 0.8 * math.cos(2 * math.pi * j / nseg))) for j in range(nseg)]
    deep = [bm.verts.new((xs[0] + 0.004, ry[0] * 0.75 * math.sin(2 * math.pi * j / nseg), zc[0] + rz[0] * 0.75 * math.cos(2 * math.pi * j / nseg))) for j in range(nseg)]
    for j in range(nseg):
        j1 = (j + 1) % nseg
        f = bm.faces.new((rings[0][j1], inner[j1], inner[j], rings[0][j])); setuv(f, [(0.001, 0.25)] * 4)
        f = bm.faces.new((inner[j1], deep[j1], deep[j], inner[j])); setuv(f, [(0.001, 0.25)] * 4)
    f = bm.faces.new(deep); setuv(f, [(0.001, 0.25)] * len(deep))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def fibre_tail(x0, z0, n=360, seed=3):
    bm = bmesh.new()
    rng = np.random.default_rng(seed)
    r = 0.00011
    for _ in range(n):
        yaw = rng.normal(0, 0.30)            # horizontal fan
        pitch = math.radians(9) + rng.normal(0, 0.07)
        length = rng.uniform(0.055, 0.072) * (1 - 0.25 * min(1, abs(yaw)))
        sy, sz = rng.normal(0, 0.0009), rng.normal(0, 0.0008)
        d = np.array([-math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        start = np.array([x0 + 0.0025, sy, z0 + sz])
        pts = []
        for k in range(9):
            t = k / 8
            p = start + d * length * t
            p[2] -= 0.006 * t * t * (0.6 + 0.4 * rng.random())   # slight droop of the long fibres
            p[1] += 0.0006 * math.sin(t * 5 + rng.random() * 6) * t
            pts.append(p)
        rings = []
        for k, p in enumerate(pts):
            tang = pts[min(k + 1, 8)] - pts[max(k - 1, 0)]; tang /= np.linalg.norm(tang)
            a = np.cross(tang, [0, 0, 1.0]); a /= np.linalg.norm(a); b = np.cross(tang, a)
            rk = r * (1 - 0.6 * k / 8)
            rings.append([bm.verts.new(tuple(p + rk * (math.cos(q) * a + math.sin(q) * b))) for q in (0, 2.094, 4.189)])
        for r0, r1 in zip(rings, rings[1:]):
            for j in range(3):
                bm.faces.new((r0[j], r0[(j + 1) % 3], r1[(j + 1) % 3], r1[j]))
        bm.faces.new(list(reversed(rings[0]))); bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def strip(name, prof, width, thick, m, y0=0.0):
    """Sheet-metal strip: side profile prof [(x,z)] extruded across Y, real thickness (offset downward along normal)."""
    bm = bmesh.new()
    P = np.array(prof, float)
    top, bot = [], []
    for i, p in enumerate(P):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; t /= np.linalg.norm(t)
        nrm = np.array([-t[1], t[0]])
        q = p - nrm * thick
        top.append(p); bot.append(q)
    loop = top + bot[::-1]
    v1 = [bm.verts.new((x, y0 - width / 2, z)) for x, z in loop]
    v2 = [bm.verts.new((x, y0 + width / 2, z)) for x, z in loop]
    n = len(loop)
    for i in range(n):
        bm.faces.new((v1[i], v1[(i + 1) % n], v2[(i + 1) % n], v2[i]))
    bm.faces.new(v1[::-1]); bm.faces.new(v2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, m, smooth=False)
    return o


def build():
    xs, zc, ry, rz = centreline()
    paint = xk.image_mat("Lacquered silvered glass", paint_texture(xs, ry), rough=0.16, metal=0.45, coat=1.0)
    body = xk.from_bmesh("Glass bird body", body_mesh(xs, zc, ry, rz), paint)

    goldp = xk.mat("Gold paint", (0.90, 0.66, 0.25), rough=0.3, metal=0.9)
    fibre = xk.mat("Spun glass fibre", (0.92, 0.92, 0.94), rough=0.22, coat=0.6)
    tin = xk.mat("Tinplate clip", (0.80, 0.79, 0.76), rough=0.32, metal=1.0)
    clearglass = xk.mat("Silvered glass nub", (0.85, 0.84, 0.82), rough=0.1, metal=0.8, coat=1.0)

    # beak: short gold-painted cone continuing from the head
    hz = zc[-1]
    bx = HEAD_C + HEAD_R * 0.86
    xk.lathe("Beak", [(0.0, 0.0), (0.0026, 0.0012), (0.0028, 0.002), (0.0017, 0.0055), (0.0, 0.0105)], goldp, segments=24)
    bk = [o for o in __import__("bpy").context.scene.objects if o.name.startswith("Beak")][0]
    bk.rotation_euler = (0, math.radians(90 + 6), 0); bk.location = (bx, 0, hz - 0.0005)

    # spun-glass tail fibres in the open tail stem
    xk.from_bmesh("Spun glass tail", fibre_tail(xs[0], zc[0]), fibre)

    # belly nub (blow-pipe stub) and crimped metal ferrule
    xn = 0.002
    zb = zc[np.searchsorted(xs, xn)] - rz[np.searchsorted(xs, xn)]
    nub = xk.lathe("Belly nub", [(0.0028, zb + 0.002), (0.0026, zb - 0.002), (0.0024, zb - 0.0055), (0.0, zb - 0.0058)], clearglass, segments=32)
    fz = zb - 0.0015
    fer = xk.lathe("Clip ferrule", [(0.0, fz - 0.0062), (0.0031, fz - 0.0062), (0.0033, fz - 0.003), (0.0034, fz), (0.0029, fz + 0.0003),
                                     (0.0029, fz - 0.0002), (0.0, fz - 0.0002)], tin, segments=48)
    for v in fer.data.vertices:   # crimp tabs
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.002 and v.co.z > fz - 0.004:
            k = 1 - 0.08 * max(0, math.cos(a * 6))
            v.co.x *= k; v.co.y *= k

    # clothes-pin style spring clip under the belly (pivot at clip origin)
    ox, oz = xn - 0.0035, fz - 0.0062 - 0.0026
    T = 0.00045
    top = [(-0.016, 0.0040), (-0.010, 0.0033), (-0.004, 0.0026), (0.0035, 0.0026), (0.012, 0.0012), (0.019, 0.00035)]
    bot = [(x, -z) for x, z in top]
    for nm, prof, sgn in (("Clip upper jaw", top, 1), ("Clip lower jaw", bot, -1)):
        p = [(ox + x, oz + z) for x, z in prof]
        if sgn < 0: p = [(x, z + T) for x, z in p]   # keep metal on the inside of the pair
        o = strip(nm, p, 0.0058, T, tin)
        xk.bevel(o, 0.00015, 2, 40)
        # side flanges (stamped channel) on the rear lever part
        for yy in (-0.0029, 0.0029):
            fl = [(ox + x, oz + z - (0.0012 if sgn > 0 else -0.0012 - T)) for x, z in prof[:4]]
            f = strip(nm + " flange", [(x, z) for x, z in fl], 0.0004, 0.0012, tin, y0=yy - math.copysign(0.0002, yy))
        # serrated grip teeth at the jaw tip
        for k in range(4):
            tx = ox + 0.0135 + k * 0.0013
            tz_top = oz + np.interp(tx - ox, [q[0] for q in prof], [q[1] for q in prof])
            tz = tz_top - T if sgn > 0 else tz_top + T - 2 * (tz_top - oz)
            tooth = xk.prim("cube", nm + " tooth", tin, loc=(tx, 0, (oz + (np.interp(tx - ox, [q[0] for q in top], [q[1] for q in top]) - T) * sgn) if False else 0), scale=(0.00035, 0.0026, 0.00028))
            zt = oz + sgn * (np.interp(tx - ox, [q[0] for q in top], [q[1] for q in top]) - T - 0.00018)
            tooth.location = (tx, 0, zt); tooth.rotation_euler = (0, math.radians(45), 0)
    # coil spring around the pivot axle (along Y) with legs bearing on each jaw
    pts = []
    turns, rc = 3.0, 0.0017
    for i in range(int(turns * 16) + 1):
        a = 2 * math.pi * i / 16
        pts.append((ox - 0.004 + rc * math.cos(a), -0.0024 + 0.0048 * i / (turns * 16), oz + rc * math.sin(a)))
    xk.tube("Clip coil spring", pts, 0.00036, tin, res=4, bevel_res=2)
    for nm, sgn, yy in (("Spring leg upper", 1, 0.0024), ("Spring leg lower", -1, -0.0024)):
        xk.tube(nm, [(ox - 0.004, yy, oz + sgn * rc), (ox - 0.0085, yy * 0.6, oz + sgn * 0.0026), (ox - 0.013, 0.0, oz + sgn * (0.0034 - T - 0.0004))],
                0.00036, tin, res=6, bevel_res=2)
    # stalk joining ferrule to upper jaw (soldered tab)
    xk.prim("cylinder", "Clip stalk", tin, loc=(xn, 0, (fz - 0.0062 + oz + 0.0026) / 2), radius=0.0011,
            depth=abs((fz - 0.0062) - (oz + 0.0026)) + 0.0003, vertices=16)

    # rest on Z=0, centred on X/Y
    import bpy
    from mathutils import Vector
    bpy.context.view_layer.update()
    mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    dg = bpy.context.evaluated_depsgraph_get()
    for o in bpy.context.scene.objects:
        if o.type != 'MESH': continue
        for c in o.evaluated_get(dg).bound_box:
            w = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    off = Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))
    for o in bpy.context.scene.objects:
        if o.type == 'MESH': o.location += off
