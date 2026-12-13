"""Milanese panettone (1 kg) baked in its paper mould, one wedge cut out and lying beside it.
Reference: a 1 kg panettone is baked in a free-standing corrugated paper mould ~180 mm in diameter and
~110 mm high (e.g. Novacart-type 1 kg 'alto' moulds). The dough rises 50-60 mm above the paper into a dome
that mushrooms slightly over the paper edge. Before baking the top is scored with a cross ("scarpatura");
the four corners peel back in the oven and the split opens into raised golden ridges. The crust is a thin,
dark mahogany skin on top and only lightly coloured where it touched the paper. The crumb is pale yellow,
very airy, with vertically stretched alveoli, sultanas and cubes of candied orange peel and citron."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy import ndimage
import xk

META = dict(name="Panettone", category="Christmas Food",
            real_size="1 kg panettone: paper mould 180 mm dia x 110 mm, overall height approx. 170 mm",
            description="Italian panettone in its tall corrugated paper baking mould with a printed border band. "
                        "The domed top shows the opened cross score and a dark cracked crust; one 42-degree wedge "
                        "has been cut through bread and paper and lies beside it, showing the airy yellow crumb "
                        "with sultanas, candied orange peel and citron.",
            reference="Traditional Milanese panettone, 1 kg size, in a 180 x 110 mm paper baking mould")

random.seed(11)
rng = np.random.default_rng(11)

RP = 0.090          # paper wall centre radius
HP = 0.110          # paper height
PT = 0.00035        # paper thickness
CA = 0.0006         # corrugation amplitude
NPLEAT = 188        # ~3 mm pleat pitch
RB = RP - CA - PT / 2 - 0.0003     # bread radius inside the paper
ZB = 0.0007         # bread bottom (paper floor top is 0.0004)
HTOP = 0.167
A0, A1 = math.radians(-24), math.radians(18)   # the removed wedge
ARMS = [45.0, 135.0, 225.0, 315.0]                  # cross score directions (deg)
RW, ZH = 0.100, 0.175                             # cut-face texture window


def dome_z(r):
    rd = RB + 0.0035
    t = min(1.0, r / rd)
    return HP + 0.012 + (HTOP - HP - 0.012) * (1 - t ** 2.2) ** 0.55


def profile():
    """(r, z) from bottom axis -> out -> up the side -> mushroom -> dome -> top axis."""
    P = [(0.0, ZB)]
    for i in range(1, 16):
        P.append((RB * 0.97 * i / 15, ZB))
    for i in range(1, 7):                    # rounded bottom corner
        a = -math.pi / 2 + math.pi / 2 * i / 6
        P.append((RB - 0.003 + 0.003 * math.cos(a), ZB + 0.003 + 0.003 * math.sin(a)))
    for z in np.linspace(ZB + 0.006, HP + 0.002, 12):
        P.append((RB, float(z)))
    # bulge over the paper rim
    P += [(RB + 0.0015, HP + 0.0045), (RB + 0.0032, HP + 0.008), (RB + 0.0040, HP + 0.0115)]
    rd = RB + 0.0035
    for i in range(1, 72):
        r = rd * (1 - i / 72) ** 1.15
        P.append((r, dome_z(r)))
    P.append((0.0, HTOP))
    return P


def arm_field(x, y):
    """distance to the nearest arm of the cross score and the arm taper (0..1)."""
    best = (1.0, 0.0)
    r = math.hypot(x, y)
    for a in ARMS:
        ax, ay = math.cos(math.radians(a)), math.sin(math.radians(a))
        s = x * ax + y * ay
        if s < -0.004: continue
        d = abs(-x * ay + y * ax) if s > 0 else r
        taper = max(0.0, 1 - max(0.0, s - 0.055) / 0.012)
        if d < best[0]: best = (d, taper)
    return best


def top_relief(x, y, z):
    r = math.hypot(x, y)
    if z < HP + 0.006: return 0.0
    d, tp = arm_field(x, y)
    w = 0.0040 * (0.8 + 0.4 * hmap(x * 1.7 + 0.03, y * 1.7))      # irregular torn width
    ridge = 0.0032 * math.exp(-(d / w) ** 2) * tp
    lip = 0.0014 * math.exp(-((d - w - 0.003) / 0.0018) ** 2) * tp      # peeled-back flap edges
    n = 0.0011 * (hmap(x, y) - 0.5) + 0.0004 * (hmap(x * 3.1 + 0.05, y * 3.1) - 0.5)
    edge = min(1.0, (z - HP - 0.006) / 0.01)
    return (ridge + lip + n) * edge


_H = None
def hmap(x, y):
    """smooth random height field 0..1 over a 0.2 m square (bilinear lookup), no regular pattern."""
    global _H
    if _H is None: _H = fbm(256, 256, (10, 28, 70), (1, .6, .35), seed=12)
    u = ((x + 0.1) / 0.2 % 1.0) * 255; v = ((y + 0.1) / 0.2 % 1.0) * 255
    i, j = int(v), int(u); fy, fx = v - i, u - j; i1, j1 = min(i + 1, 255), min(j + 1, 255)
    return float(_H[i, j] * (1 - fx) * (1 - fy) + _H[i, j1] * fx * (1 - fy) + _H[i1, j] * (1 - fx) * fy + _H[i1, j1] * fx * fy)


def fbm(h, w, scales, amps, seed=0, aniso=1.0):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = r.standard_normal((max(2, int(s / aniso)), max(2, s * w // h + 1))).astype(np.float32)
        out += a * ndimage.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3, mode='grid-wrap')[:h, :w]
    out -= out.min(); out /= out.max(); return out


# ---------------------------------------------------------------- textures
def crumb_texture(name, seed):
    W, H = 512, 896
    rs = (np.arange(W) + 0.5) / W * RW
    zs = (np.arange(H) + 0.5) / H * ZH
    R, Z = np.meshgrid(rs, zs)
    prof = profile()
    # inside mask of the (mirrored) section
    poly = [(-r, z) for (r, z) in reversed(prof)] + prof
    Rm = np.concatenate([-R[:, ::-1], R], 1); Zm = np.concatenate([Z, Z], 1)
    inside = np.zeros_like(Rm, bool)
    for i in range(len(poly)):
        (r1, z1), (r2, z2) = poly[i], poly[(i + 1) % len(poly)]
        c = ((z1 > Zm) != (z2 > Zm)) & (Rm < (r2 - r1) * (Zm - z1) / (z2 - z1 + 1e-12) + r1)
        inside ^= c
    px = RW / W
    dist = (ndimage.distance_transform_edt(inside) * px)[:, W:]
    rr = np.random.default_rng(seed)
    # airy crumb: vertical strands + irregular stretched holes
    strands = fbm(H, W, (12, 40, 140), (1, .6, .5), seed=seed, aniso=3.0)
    fine = fbm(H, W, (60, 220), (1, 1), seed=seed + 1, aniso=2.5)
    base = np.array([0.98, 0.80, 0.34]); shade = np.array([0.84, 0.62, 0.22])
    t = (strands * 0.55 + fine * 0.45)[..., None]
    col = base * (1 - t * 0.55) + shade * (t * 0.55)
    holes = fbm(H, W, (30, 90), (1, .7), seed=seed + 2, aniso=2.2)
    hole_m = holes > 0.64
    depth = np.clip((holes - 0.64) / 0.14, 0, 1)[..., None]
    hole_c = np.array([0.80, 0.58, 0.26]) * (1 - 0.35 * depth)
    col = np.where(hole_m[..., None], col * (1 - 0.8 * np.sqrt(depth)) + hole_c * 0.8 * np.sqrt(depth), col)
    rim = (holes > 0.60) & ~hole_m
    col[rim] = np.minimum(col[rim] * 1.04, 1)

    def blob(cr, cz, a_r, a_z, ang, c, wob=0.2, edge_dark=0.25):
        ca, sa = math.cos(ang), math.sin(ang)
        u = ((R - cr) * ca + (Z - cz) * sa) / a_r; v = (-(R - cr) * sa + (Z - cz) * ca) / a_z
        th = np.arctan2(v, u); q = np.sqrt(u * u + v * v) * (1 + wob * np.sin(3 * th + cr * 700) * 0.5)
        mk = q < 1
        col[mk] = c * (1 - edge_dark * q[mk] ** 3)[..., None]

    def cube(cr, cz, s, ang, c):
        ca, sa = math.cos(ang), math.sin(ang)
        u = np.abs((R - cr) * ca + (Z - cz) * sa) / s; v = np.abs(-(R - cr) * sa + (Z - cz) * ca) / s
        q = np.maximum(u, v) ** 4 + 0.15 * (u ** 2 + v ** 2)
        mk = q < 1
        col[mk] = c * (0.92 + 0.08 * (1 - q[mk]))[..., None]

    n = 0
    while n < 70:
        r = rr.uniform(0.003, 0.092); z = rr.uniform(0.006, 0.16)
        ir = int(r / RW * W); iz = int(z / ZH * H)
        if not (0 <= ir < W and 0 <= iz < H) or dist[iz, ir] < 0.006: continue
        k = rr.random(); a = rr.uniform(0, math.pi)
        if k < 0.55:      # sultanas, plump, amber to dark brown
            c = np.array([0.36, 0.17, 0.05]) if rr.random() < 0.6 else np.array([0.20, 0.08, 0.03])
            blob(r, z, rr.uniform(0.0042, 0.0065), rr.uniform(0.0030, 0.0045), a, c)
        elif k < 0.82:    # candied orange peel cubes
            cube(r, z, rr.uniform(0.0030, 0.0045), a, np.array([0.95, 0.52, 0.05]))
        else:             # candied citron cubes
            cube(r, z, rr.uniform(0.0028, 0.0040), a, np.array([0.80, 0.80, 0.46]))
        n += 1
    # crust: thin and dark on the dome, pale golden where the dough touched the paper
    on_top = (Z > HP + 0.004)
    tk = np.where(on_top, 0.0028, 0.0012)
    cr = np.clip(1 - (dist - tk * 0.4) / tk, 0, 1)[..., None]
    crust_c = np.where(on_top[..., None], np.array([0.36, 0.16, 0.05]), np.array([0.78, 0.55, 0.24]))
    col = col * (1 - cr) + crust_c * cr
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((H, W, 1))], 2).astype(np.float32)
    return xk.image_mat(name, rgba, rough=0.85)


def crust_texture():
    """top-down planar texture for the dome: mahogany crust, opened cross, fine cracks."""
    N = 1024; E = 0.1
    xs = (np.arange(N) + 0.5) / N * 2 * E - E
    X, Y = np.meshgrid(xs, xs)
    Rr = np.hypot(X, Y)
    mott = fbm(N, N, (8, 30, 120), (1, .6, .5), seed=5)
    dark = np.array([0.20, 0.08, 0.025]); mid = np.array([0.34, 0.15, 0.045]); light = np.array([0.74, 0.48, 0.16])
    edge = np.clip((Rr - 0.072) / 0.022, 0, 1)[..., None]          # lower dome bakes lighter
    col = dark * (1 - edge) + mid * edge
    col = col * (0.85 + 0.3 * mott[..., None])
    # opened cross: golden exposed crumb with stretch lines, darker lips
    D = np.full_like(X, 1.0); TP = np.zeros_like(X); S = np.zeros_like(X)
    for a in ARMS:
        ax, ay = math.cos(math.radians(a)), math.sin(math.radians(a))
        s = X * ax + Y * ay
        d = np.where(s > 0, np.abs(-X * ay + Y * ax), Rr)
        tp = np.clip(1 - np.maximum(0, s - 0.055) / 0.012, 0, 1) * (s > -0.004)
        better = d < D
        D = np.where(better, d, D); TP = np.where(better, tp, TP); S = np.where(better, s, S)
    open_w = 0.0034 * TP * (0.8 + 0.4 * fbm(N, N, (12, 30), (1, .5), seed=13))
    streak = fbm(N, N, (20, 160), (1, .8), seed=6)
    inner = np.clip(1 - D / np.maximum(open_w, 1e-5), 0, 1)[..., None]
    split = light * (0.85 + 0.25 * streak[..., None])
    col = col * (1 - inner) + split * inner
    lip = (np.exp(-((D - 0.0068) / 0.0016) ** 2) * TP)[..., None]
    col = col * (1 - 0.35 * lip)
    # fine cracks in the skin (random short dark/light lines)
    crack = np.zeros((N, N), np.float32)
    rr = np.random.default_rng(7)
    for _ in range(260):
        x, y = rr.uniform(-0.09, 0.09, 2)
        if math.hypot(x, y) > 0.092: continue
        ang = rr.uniform(0, math.pi * 2)
        for _ in range(rr.integers(6, 20)):
            ang += rr.normal(0, 0.5)
            x += 0.0007 * math.cos(ang); y += 0.0007 * math.sin(ang)
            i = int((y + E) / (2 * E) * N); j = int((x + E) / (2 * E) * N)
            if 0 <= i < N and 0 <= j < N: crack[i, j] = 1
    crack = ndimage.gaussian_filter(crack, 0.7)
    crack = np.clip(crack * 2.5, 0, 1)[..., None] * (1 - inner)
    col = col * (1 - 0.55 * crack) + np.array([0.70, 0.45, 0.16]) * 0.25 * crack
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((N, N, 1))], 2).astype(np.float32)
    return xk.image_mat("Panettone crust", rgba, rough=0.68)


def paper_texture():
    """outer print of the mould: warm brown paper with a gold diamond border near the top and gold lines."""
    H, W = 256, 2048
    v = (np.arange(H) + 0.5) / H            # 0 bottom .. 1 top (z / HP)
    u = (np.arange(W) + 0.5) / W
    U, V = np.meshgrid(u, v)
    fib = fbm(H, W, (16, 64), (1, .6), seed=8)
    brown = np.array([0.42, 0.24, 0.11]); gold = np.array([0.86, 0.68, 0.34])
    col = brown * (0.9 + 0.2 * fib[..., None])
    zmm = V * HP * 1000
    def line(z0, w): return (np.abs(zmm - z0) < w)[..., None]
    for z0, w in ((4, 0.6), (101, 0.5), (85, 0.5)):
        col = np.where(line(z0, w), gold, col)
    # diamond / lozenge band between 86 and 100 mm
    per = 1.0 / 96
    fu = (U % per) / per - 0.5
    fv = (zmm - 93) / 7
    dia = (np.abs(fu) * 2 + np.abs(fv)) < 0.75
    dot = (np.abs(fu) * 2 + np.abs(fv)) < 0.28
    col = np.where((dia & ~dot & (np.abs(fv) < 1))[..., None], gold * 0.95, col)
    rgba = np.concatenate([np.clip(col, 0, 1), np.ones((H, W, 1))], 2).astype(np.float32)
    return xk.image_mat("Mould paper print", rgba, rough=0.5)


# ---------------------------------------------------------------- geometry
def bread_sector(name, t0, t1, mats, faceA_mat, faceB_mat):
    """faceA = the plane at t0, faceB = plane at t1 (material indices)."""
    prof = profile()
    nseg = max(8, int(abs(t1 - t0) / math.radians(1.3)))
    ths = [t0 + (t1 - t0) * i / nseg for i in range(nseg + 1)]
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    for (r, z) in prof:
        if r < 1e-7:
            rings.append([bm.verts.new((0, 0, z))] * len(ths)); continue
        ring = []
        for th in ths:
            x, y = r * math.cos(th), r * math.sin(th)
            dz = top_relief(x, y, z)
            # relief along the outward surface normal of the dome (mostly vertical)
            k = 1 + 0.35 * dz / max(r, 1e-3) if z > HP + 0.006 else 1
            ring.append(bm.verts.new((x * k, y * k, z + dz)))
        rings.append(ring)
    E = 0.1
    def topuv(v): return ((v.co.x + E) / (2 * E), (v.co.y + E) / (2 * E))
    for a, b in zip(rings, rings[1:]):
        for i in range(len(ths) - 1):
            vs = [a[i], a[i + 1], b[i + 1], b[i]]
            uniq = []
            for v in vs:
                if v not in uniq: uniq.append(v)
            if len(uniq) < 3: continue
            f = bm.faces.new(uniq)
            for lp in f.loops: lp[uvl].uv = topuv(lp.vert)
    def cut_face(idx, mi):
        vs = []
        for ring in rings:
            if not vs or ring[idx] is not vs[-1]: vs.append(ring[idx])
        if vs[0] is vs[-1]: vs.pop()
        f = bm.faces.new(vs); f.material_index = mi; f.smooth = False
        for lp in f.loops:
            lp[uvl].uv = (math.hypot(lp.vert.co.x, lp.vert.co.y) / RW, lp.vert.co.z / ZH)
    cut_face(0, faceA_mat); cut_face(len(ths) - 1, faceB_mat)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    for m in mats: o.data.materials.append(m)
    for p in o.data.polygons: p.use_smooth = p.material_index == 0
    return o


def paper_sector(name, t0, t1, m_out, m_in):
    per_pleat = 6
    nseg = max(12, int(abs(t1 - t0) / (2 * math.pi) * NPLEAT * per_pleat))
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    zl = [0.0, HP * 0.33, HP * 0.66, HP]
    cols = []
    for i in range(nseg + 1):
        th = t0 + (t1 - t0) * i / nseg
        flare = 1.0
        rc = RP + CA * math.sin(NPLEAT * th)
        col = []
        for z in zl:
            fl = 1 + 0.012 * (z / HP) ** 2                  # the wall is pushed out slightly by the rising dough
            ro, ri = (rc + PT / 2) * fl, (rc - PT / 2) * fl
            col.append((bm.verts.new((ro * math.cos(th), ro * math.sin(th), z)),
                        bm.verts.new((ri * math.cos(th), ri * math.sin(th), z)), th))
        cols.append(col)
    def u_of(th): return (th % (2 * math.pi)) / (2 * math.pi)
    for c0, c1 in zip(cols, cols[1:]):
        for j in range(len(zl) - 1):
            f = bm.faces.new((c0[j][0], c1[j][0], c1[j + 1][0], c0[j + 1][0]))
            u0, u1 = u_of(c0[j][2]), u_of(c1[j][2])
            if u1 < u0: u1 += 1
            for lp, uv in zip(f.loops, [(u0, zl[j] / HP), (u1, zl[j] / HP), (u1, zl[j + 1] / HP), (u0, zl[j + 1] / HP)]):
                lp[uvl].uv = uv
            f2 = bm.faces.new((c0[j][1], c0[j + 1][1], c1[j + 1][1], c1[j][1])); f2.material_index = 1
        # top and bottom edges
        bm.faces.new((c0[-1][0], c1[-1][0], c1[-1][1], c0[-1][1])).material_index = 1
        bm.faces.new((c0[0][0], c0[0][1], c1[0][1], c1[0][0])).material_index = 1
    for col in (cols[0], cols[-1]):
        for j in range(len(zl) - 1):
            bm.faces.new((col[j][0], col[j + 1][0], col[j + 1][1], col[j][1])).material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    o.data.materials.append(m_out); o.data.materials.append(m_in)
    return o


def paper_floor(name, t0, t1, m_in):
    nseg = max(8, int(abs(t1 - t0) / math.radians(2)))
    r = RP - CA - PT / 2 - 0.0001
    bm = bmesh.new()
    c = [bm.verts.new((0, 0, 0)), bm.verts.new((0, 0, 0.0004))]
    rim = []
    for i in range(nseg + 1):
        th = t0 + (t1 - t0) * i / nseg
        rim.append((bm.verts.new((r * math.cos(th), r * math.sin(th), 0)), bm.verts.new((r * math.cos(th), r * math.sin(th), 0.0004))))
    for a, b in zip(rim, rim[1:]):
        bm.faces.new((c[0], b[0], a[0])); bm.faces.new((c[1], a[1], b[1]))
        bm.faces.new((a[0], b[0], b[1], a[1]))
    for e in (rim[0], rim[-1]):
        bm.faces.new((c[0], e[0], e[1], c[1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m_in, smooth=False)


def build():
    m_crust = crust_texture()
    m_cA = crumb_texture("Panettone crumb A", 21)
    m_cB = crumb_texture("Panettone crumb B", 34)
    m_pout = paper_texture()
    m_pin = xk.mat("Mould paper inside", (0.46, 0.30, 0.16), rough=0.85)
    mats = [m_crust, m_cA, m_cB]

    # main panettone: everything except the wedge A0..A1
    bread_sector("Panettone", A1, A0 + 2 * math.pi, mats, 2, 1)
    paper_sector("Paper mould", A1, A0 + 2 * math.pi, m_pout, m_pin)
    paper_floor("Paper mould base", A1, A0 + 2 * math.pi, m_pin)

    # the cut wedge (bread + its strip of paper), laid on its A-face beside the cake
    wedge = [bread_sector("Panettone wedge", A0, A1, mats, 1, 2),
             paper_sector("Wedge paper", A0, A1, m_pout, m_pin),
             paper_floor("Wedge paper base", A0, A1, m_pin)]
    M = (Matrix.Translation((0.207, -0.06, 0.0)) @ Matrix.Rotation(math.radians(180), 4, 'Z')
         @ Matrix.Rotation(math.radians(90), 4, 'X') @ Matrix.Rotation(-A0, 4, 'Z'))
    for o in wedge:
        o.data.transform(M)
    # rest exactly on the floor and centre the composition
    wz = min(min(v.co.z for v in o.data.vertices) for o in wedge)
    for o in wedge:
        o.data.transform(Matrix.Translation((0, 0, -wz)))
    mn, mx = xk._bounds()
    c = (mn + mx) / 2
    for o in bpy.context.scene.objects:
        o.location.x -= c.x; o.location.y -= c.y
