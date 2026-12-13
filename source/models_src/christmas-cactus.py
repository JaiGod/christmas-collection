"""Christmas cactus (Schlumbergera x buckleyi) in a clay pot.
Reference: true holiday Christmas cactus: flattened stem segments (phylloclades) ~3.5 cm long x 2 cm wide x 3 mm
thick with rounded scalloped (crenate) margins and a faint midrib, joined end-to-end through areoles at the truncate
tips; arching, branching chains that cascade over the pot rim. Flowers (~6.5 cm long) emerge from terminal areoles:
small pericarpel, a narrow floral tube of stacked tepals whose inner tepals flare and reflex backward, a white
stamen column and a longer magenta style. Planted in a 13 cm terracotta pot."""
import math, random, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Christmas Cactus in Clay Pot", category="Christmas Plants", real_size="approx. 30 cm tall x 42 cm wide, 13 cm pot",
            description="Schlumbergera x buckleyi with branching chains of scalloped phylloclade segments joined at areoles, "
                        "cascading over a 13 cm terracotta pot, with pink tubular flowers of reflexed tepals, white stamens and a magenta style.",
            reference="Schlumbergera x buckleyi (NC State Extension / RHS plant profiles)")

def smooth(a, b, x):
    t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

def seg_texture():
    H, W = 64, 32
    img = np.zeros((H, W, 4), np.float32); img[..., 3] = 1
    green = np.array([0.06, 0.19, 0.035]); dark = np.array([0.035, 0.12, 0.025]); red = np.array([0.20, 0.05, 0.06])
    x = (np.arange(W) + 0.5) / W
    for i in range(H):
        s = (i + 0.5) / H
        e = np.clip((np.abs(x - 0.5) - 0.36) / 0.14, 0, 1)[:, None]          # margin flush
        mid = np.exp(-((x - 0.5) / 0.05) ** 2)[:, None]                         # midrib slightly darker
        c = green * (1 - e * 0.6) + red * e * 0.6
        c = c * (1 - mid * 0.25) + dark * mid * 0.25
        img[i, :, :3] = c * (0.9 + 0.1 * s)
    return img

def flower_texture():
    H, W = 128, 16
    img = np.zeros((H, W, 4), np.float32); img[..., 3] = 1
    white = np.array([0.85, 0.70, 0.78]); pink = np.array([0.80, 0.08, 0.30]); deep = np.array([0.60, 0.02, 0.20])
    for i in range(H):
        s = (i + 0.5) / H
        k = smooth(0.15, 0.5, s)
        c = white * (1 - k) + pink * k
        k2 = 0.5 * smooth(0.8, 1.0, s)
        c = c * (1 - k2) + deep * k2
        img[i, :, :3] = c
    return img

def add_segment(bm, uvl, M, L, W, T):
    """One phylloclade at frame M (local X = length, Y = width, Z = face normal)."""
    NU, NV = 14, 6
    def hw(s):
        h = 0.32 + 0.68 * smooth(0.0, 0.42, s)
        # 2 rounded crenations per side + truncate shoulders at the tip
        h *= 1 - 0.20 * (math.exp(-((s - 0.42) / 0.07) ** 2) + math.exp(-((s - 0.68) / 0.07) ** 2))   # crenate notches
        if s > 0.84: h *= math.sqrt(max(0.0, 1 - ((s - 0.84) / 0.19) ** 2)) * 0.6 + 0.4
        return W * h
    def P(s, w, side):
        z = side * (T * 0.5 * (1 - w * w) ** 0.6 * (0.55 + 0.45 * smooth(0, 0.3, s)) + 0.00015)
        z += side * 0.0003 * math.exp(-(w / 0.12) ** 2)   # midrib
        if s > 0.97: z *= 0.6
        return M @ Vector((s * L, w * hw(s), z))
    top = [[bm.verts.new(P(i / NU, -1 + 2 * j / NV, 1)) for j in range(NV + 1)] for i in range(NU + 1)]
    bot = [[bm.verts.new(P(i / NU, -1 + 2 * j / NV, -1)) for j in range(NV + 1)] for i in range(NU + 1)]
    for i in range(NU):
        for j in range(NV):
            for grid, order in ((top, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))),
                                (bot, ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)))):
                f = bm.faces.new([grid[a][b] for a, b in order])
                for lp, (a, b) in zip(f.loops, order): lp[uvl].uv = (b / NV, a / NU)
    edge = [(i, 0) for i in range(NU)] + [(NU, j) for j in range(NV)] + \
           [(i, NV) for i in range(NU, 0, -1)] + [(0, j) for j in range(NV, 0, -1)]
    for k in range(len(edge)):
        a = edge[k]; b = edge[(k + 1) % len(edge)]
        f = bm.faces.new((top[a[0]][a[1]], bot[a[0]][a[1]], bot[b[0]][b[1]], top[b[0]][b[1]]))
        for lp, (aa, bb) in zip(f.loops, (a, a, b, b)): lp[uvl].uv = (bb / NV, aa / NU)

def frame(origin, d, up_hint):
    X = d.normalized()
    Z = (up_hint - X * up_hint.dot(X))
    if Z.length < 1e-4: Z = Vector((1, 0, 0)) - X * X.x
    Z.normalize(); Y = Z.cross(X)
    M = Matrix((X, Y, Z)).transposed().to_4x4(); M.translation = origin
    return M, X, Y, Z

def build():
    rnd = random.Random(11)
    clay = xk.mat("Terracotta", (0.42, 0.15, 0.065), rough=0.85)
    soil = xk.mat("Potting soil", (0.045, 0.028, 0.018), rough=0.95)
    seg_m = xk.image_mat("Phylloclade", seg_texture(), rough=0.5)
    fl_m = xk.image_mat("Cactus flower", flower_texture(), rough=0.45)
    peri_m = xk.mat("Pericarpel", (0.25, 0.20, 0.06), rough=0.5)
    areole_m = xk.mat("Areole", (0.12, 0.07, 0.04), rough=0.9)
    stamen_m = xk.mat("Stamen white", (0.85, 0.82, 0.75), rough=0.6)
    anther_m = xk.mat("Anther", (0.85, 0.75, 0.55), rough=0.7)
    style_m = xk.mat("Style magenta", (0.65, 0.03, 0.25), rough=0.5)

    # ---------------- 13 cm terracotta pot, hollow, with rim band; soil
    H = 0.115
    xk.lathe("Pot", [(0.0, 0.0), (0.046, 0.0), (0.048, 0.002), (0.060, 0.090), (0.0645, 0.091), (0.0655, 0.094),
                     (0.0655, 0.112), (0.0645, H), (0.058, H), (0.0572, 0.094), (0.044, 0.008), (0.0, 0.008)],
             clay, segments=72, cap=False)
    zs = 0.101
    bm = bmesh.new(); rings = [[bm.verts.new((0, 0, zs))]]
    for k in range(1, 9):
        r = 0.0573 * k / 8; ring = []
        for i in range(48):
            a = 2 * math.pi * i / 48
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), zs + (rnd.uniform(-0.0012, 0.0012) if k < 8 else 0) + 0.002 * (k / 8) ** 3)))
        rings.append(ring)
    for i in range(48): bm.faces.new((rings[0][0], rings[1][i], rings[1][(i + 1) % 48]))
    for r0, r1 in zip(rings[1:], rings[2:]):
        for i in range(48): bm.faces.new((r0[i], r0[(i + 1) % 48], r1[(i + 1) % 48], r1[i]))
    xk.from_bmesh("Soil", bm, soil)

    # ---------------- branching phylloclade chains
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    tips = []          # (position, direction, frame Z) of terminal segments
    areoles = []
    count = [0]
    def grow(origin, d, up, depth):
        L = 0.034 * rnd.uniform(0.85, 1.12) * (0.85 if depth == 0 else 1.0)
        W = 0.0095 * rnd.uniform(0.9, 1.1)
        M, X, Y, Z = frame(origin, d, up)
        add_segment(bm, uvl, M, L, W, 0.0032)
        count[0] += 1
        tip = origin + X * L
        maxd = 5
        if depth >= maxd or tip.z < 0.03 or (depth >= 3 and rnd.random() < 0.22):
            tips.append((tip, X, Z)); return
        areoles.append((tip, X))
        nkids = 2 if (rnd.random() < (0.55 if depth < 3 else 0.35)) else 1
        for c in range(nkids):
            fork = 0.0 if nkids == 1 else (-1 if c == 0 else 1) * rnd.uniform(0.35, 0.6)
            fork += rnd.uniform(-0.18, 0.18)
            nd = (X * math.cos(fork) + Y * math.sin(fork))
            nd += Vector((0, 0, -0.10 - 0.07 * depth))           # chains arch over and droop under their weight
            # successive segments twist about the joint
            tw = rnd.uniform(-0.9, 0.9)
            nz = (Z * math.cos(tw) + Y * math.sin(tw))
            grow(tip + X * 0.0006, nd.normalized(), nz, depth + 1)
    NB = 9
    for b in range(NB):
        az = 2 * math.pi * b / NB + rnd.uniform(-0.2, 0.2)
        r0 = rnd.uniform(0.004, 0.02)
        o = Vector((math.cos(az) * r0, math.sin(az) * r0, zs - 0.004))
        el = math.radians(rnd.uniform(40, 70))
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        up = Vector((-math.sin(az), math.cos(az), 0)) if rnd.random() < 0.5 else Vector((math.cos(az + 1.57), math.sin(az + 1.57), 0.3))
        grow(o, d, up, 0)
    xk.from_bmesh("Phylloclades", bm, seg_m)

    # areole joints: small woolly brown pads where segments meet
    bm = bmesh.new()
    for p, X in areoles:
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.0016, matrix=Matrix.Translation(p))
    xk.from_bmesh("Areoles", bm, areole_m)

    # ---------------- flowers on terminal areoles
    fl_bm = bmesh.new(); fuv = fl_bm.loops.layers.uv.new("UVMap")
    rnd.shuffle(tips)
    nflow = 0
    for (p, X, Z) in tips:
        if nflow >= 16: break
        if p.z < 0.06: continue
        nflow += 1
        D = (X + Vector((0, 0, 0.25))).normalized()       # flowers held out horizontally, slightly ascending
        M, Dx, Dy, Dz = frame(p, D, Z)
        # pericarpel (ovary)
        peri = xk.prim("uv_sphere", "Pericarpel_%d" % nflow, peri_m, loc=p + D * 0.004, radius=1.0, segments=12, ring_count=8,
                       scale=(0.005, 0.0033, 0.0033))
        peri.rotation_mode = 'QUATERNION'; peri.rotation_quaternion = D.to_track_quat('X', 'Z')
        B = p + D * 0.008
        tiers = [(5, 0.016, 0.0035, 0.55, 0.0), (6, 0.040, 0.0055, 0.85, 0.4), (7, 0.056, 0.0065, 1.25, 0.9)]
        for (n, Lt, hwm, reflex, off) in tiers:
            for t in range(n):
                ang = 2 * math.pi * (t + off) / n + rnd.uniform(-0.1, 0.1)
                R = Dy * math.cos(ang) + Dz * math.sin(ang)
                Lk = Lt * rnd.uniform(0.92, 1.08)
                def tep(s, w, R=R, Lk=Lk, hwm=hwm, reflex=reflex):
                    tube = 0.0032 + 0.0012 * s
                    k = smooth(0.38, 1.0, s)
                    ax = Lk * (s - reflex * 0.42 * k * k)
                    rad = tube + Lk * reflex * 0.55 * k ** 1.3
                    hw = hwm * (0.45 + 0.55 * math.sin(math.pi * min(1.0, s * 0.95)) ** 0.7) * (1 - s ** 8)
                    T = D.cross(R).normalized()
                    return B + D * ax + R * (rad - 0.25 * hw * w * w) + T * (w * hw)
                NU, NV = 9, 4
                vs = [[fl_bm.verts.new(tep(i / NU, -1 + 2 * j / NV)) for j in range(NV + 1)] for i in range(NU + 1)]
                for i in range(NU):
                    for j in range(NV):
                        order = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
                        f = fl_bm.faces.new([vs[a][b] for a, b in order])
                        for lp, (a, b) in zip(f.loops, order): lp[fuv].uv = (b / NV, a / NU)
        # stamen column (white filaments in a bundle) + anthers, and the longer magenta style
        for j in range(6):
            a = 2 * math.pi * j / 6
            off = (Dy * math.cos(a) + Dz * math.sin(a)) * 0.0012
            end = B + D * (0.060 + 0.004 * (j % 3)) + off * 3 + Dz * 0.003
            xk.tube("Filament_%d_%d" % (nflow, j), [B + D * 0.01 + off, B + D * 0.04 + off * 1.5, end], 0.00035, stamen_m, res=4, bevel_res=1)
            an = xk.prim("uv_sphere", "Anther_%d_%d" % (nflow, j), anther_m, loc=end, radius=0.0009, segments=6, ring_count=4)
        se = B + D * 0.074 + Dz * 0.006
        xk.tube("Style_%d" % nflow, [B + D * 0.01, B + D * 0.045 + Dz * 0.001, se], 0.0005, style_m, res=4, bevel_res=1)
        for j in range(5):
            a = 2 * math.pi * j / 5
            xk.tube("Stigma_%d_%d" % (nflow, j), [se, se + (Dy * math.cos(a) + Dz * math.sin(a)) * 0.0022 + D * 0.0015],
                    0.0004, style_m, res=3, bevel_res=1)
    o = xk.from_bmesh("Flowers", fl_bm, fl_m)
    md = o.modifiers.new("Solid", 'SOLIDIFY'); md.thickness = 0.0005; md.offset = 0
    print("segments", count[0], "flowers", nflow)
