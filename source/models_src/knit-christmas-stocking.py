"""Chunky knit Christmas stocking: red/white Nordic stranded-colourwork body (Selbu stars, peerie bands,
lice dots), cream ribbed fold-over cuff, twisted i-cord hanging loop. Filled & slightly sagging shape.
Reference: L.L.Bean / Dibor-style chunky knit stockings (~51 cm long, ~20 cm wide leg, ~13 cm cuff, ~28 cm foot)."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Chunky Knit Christmas Stocking", category="Stockings & Mantel",
            real_size="approx. 53 cm tall (incl. cuff) x 37 cm heel-to-toe x 10 cm deep when filled; loop 7 cm",
            description="Chunky stranded-knit stocking in red and cream with Nordic star and peerie bands, a ribbed fold-over cuff and twisted cord loop; modelled stuffed, with a fuller, slightly sagging lower leg and foot.",
            reference="Classic chunky Nordic/Fair Isle knit stockings (e.g. L.L.Bean Chunky Knit, Dibor chunky knitted stocking): ~20 in long, 8 in wide leg, 5-6 in folded cuff, ~1 cm chunky stitches")
# ---- local loft helper (grid mesh with UVs) ----
def loft(name, rows, uvs, m=None, close_u=True, close_v=False, pole_end=None, pole_uv=None, smooth=True):
    """rows: list of lists of 3-tuples (same length). uvs: same shape list of (u,v).
    close_u: wrap around each row. close_v: connect last row to first. pole_end: point closing the last row."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    nr = len(rows); nc = len(rows[0])
    V = [[bm.verts.new(p) for p in r] for r in rows]
    ncu = nc if close_u else nc - 1
    nrv = nr if close_v else nr - 1
    for i in range(nrv):
        i2 = (i + 1) % nr
        for j in range(ncu):
            j2 = (j + 1) % nc
            f = bm.faces.new((V[i][j], V[i][j2], V[i2][j2], V[i2][j]))
            uj2 = uvs[i][j2][0]; uj = uvs[i][j][0]
            if close_u and j2 == 0: uj2 = uvs[i][nc - 1][0] + (uvs[i][nc - 1][0] - uvs[i][nc - 2][0])
            vi2 = uvs[i2][j][1]
            if close_v and i2 == 0: vi2 = uvs[nr - 1][j][1] + (uvs[nr - 1][j][1] - uvs[nr - 2][j][1])
            for lp, uv in zip(f.loops, ((uj, uvs[i][j][1]), (uj2, uvs[i][j2][1]), (uj2, vi2), (uj, vi2))):
                lp[uvl].uv = uv
    if pole_end is not None:
        pv = bm.verts.new(pole_end); last = V[-1]
        for j in range(ncu):
            j2 = (j + 1) % nc
            f = bm.faces.new((last[j], last[j2], pv))
            uj2 = uvs[-1][j2][0] if not (close_u and j2 == 0) else uvs[-1][nc-1][0] + (uvs[-1][nc-1][0] - uvs[-1][nc-2][0])
            for lp, uv in zip(f.loops, ((uvs[-1][j][0], uvs[-1][j][1]), (uj2, uvs[-1][j][1]), ((uvs[-1][j][0] + uj2) / 2, pole_uv))):
                lp[uvl].uv = uv
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth)

ST_W = 40          # stitches around (chunky ~1.1 cm)
ROW_H = 0.0095     # stitch row height (m)
CELL = 16          # px per stitch

def stitch_tiles():
    """16x16 brightness templates: knit V and purl bump."""
    y, x = np.mgrid[0:CELL, 0:CELL].astype(np.float32)
    x = (x + 0.5) / CELL; y = (y + 0.5) / CELL      # y=0 top
    def seg_d(px, py, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        return np.hypot(px - (ax + t * vx), py - (ay + t * vy))
    dl = seg_d(x, y, 0.12, -0.05, 0.47, 1.0)
    dr = seg_d(x, y, 0.88, -0.05, 0.53, 1.0)
    knit = np.maximum(np.exp(-(dl / 0.16) ** 2), np.exp(-(dr / 0.16) ** 2))
    knit = 0.38 + 0.62 * knit * (0.85 + 0.15 * np.sin(y * math.pi))
    purl = np.exp(-((y - 0.5) / 0.24) ** 2) * (0.75 + 0.25 * np.cos((x - 0.5) * math.pi))
    purl = 0.3 + 0.55 * purl
    return knit, purl

STAR = ["....X....",
        ".X..X..X.",
        "..XXXXX..",
        "..XX.XX..",
        "XXX.X.XXX",
        "..XX.XX..",
        "..XXXXX..",
        ".X..X..X.",
        "....X...."]

def body_chart(nrows):
    """0 = red, 1 = cream. row 0 = top of leg (hidden under cuff)."""
    c = np.zeros((nrows, ST_W), np.int8)
    cols = np.arange(ST_W)
    def band(r, arr):
        if 0 <= r < nrows: c[r] = arr
    r = 15
    band(r, 1); band(r + 1, (cols % 2 == 0)); band(r + 2, 1)
    # sawtooth band
    for k in range(3):
        band(r + 4 + k, (np.abs((cols % 6) - 2.5) <= 0.5 + k))
    # star band: 4 stars around (repeat 10)
    s0 = r + 8
    for i in range(9):
        row = np.zeros(ST_W, np.int8)
        for j in range(ST_W):
            jj = j % 10
            if 0 < jj <= 9 and STAR[i][jj - 1] == "X": row[j] = 1
        band(s0 + i, row)
    # mirrored sawtooth + peerie
    for k in range(3):
        band(s0 + 10 + k, (np.abs((cols % 6) - 2.5) <= 2.5 - k))
    band(s0 + 14, 1); band(s0 + 15, (cols % 2 == 1)); band(s0 + 16, 1)
    # lice (scattered dots) on the rest
    for rr in range(s0 + 19, nrows - 10, 3):
        band(rr, ((cols + (rr // 3) * 2) % 4 == 0))
    # cream toe with red lice
    for rr in range(nrows - 9, nrows):
        band(rr, np.where((cols + rr) % 4 == 0 if rr % 2 == 0 else np.zeros(ST_W, bool), 0, 1))
    band(nrows - 10, 0)
    return c

def chart_image(chart, colors, purl_cols=None, seed=0):
    knit, purl = stitch_tiles()
    nr, nc = chart.shape
    rng = np.random.default_rng(seed)
    img = np.zeros((nr * CELL, nc * CELL, 4), np.float32)
    for i in range(nr):
        for j in range(nc):
            tile = purl if (purl_cols is not None and purl_cols[j]) else knit
            col = np.array(colors[chart[i, j]], np.float32) * (0.94 + 0.12 * rng.random())
            img[i * CELL:(i + 1) * CELL, j * CELL:(j + 1) * CELL, :3] = tile[..., None] * col
    # fine fibre noise
    img[..., :3] *= (0.93 + 0.07 * rng.random(img.shape[:2]))[..., None]
    img[..., 3] = 1
    return np.flipud(img)

RED = (0.34, 0.012, 0.018)
CREAM = (0.80, 0.74, 0.62)

def build():
    pe = 2.4  # superellipse exponent: stuffed two-panel cross-section
    def sec(t):
        c, s = math.cos(t), math.sin(t)
        return (math.copysign(abs(c) ** (2 / pe), c), math.copysign(abs(s) ** (2 / pe), s))
    # ---- spine: leg (down), heel bend, foot (+X), toe cap
    Z_TOP = 0.50; R = 0.11; A_LEG = 0.095; A_FOOT = 0.076; Z_C = R + A_FOOT
    L_LEG = Z_TOP - Z_C; L_BEND = math.pi / 2 * R; L_FOOT = 0.065; L_TOE = 0.095
    L = L_LEG + L_BEND + L_FOOT + L_TOE
    nrows = int(round(L / ROW_H))
    def frame(s):
        if s <= L_LEG:
            return (0, 0, Z_TOP - s), (0, 0, -1), (-1, 0, 0)
        s -= L_LEG
        if s <= L_BEND:
            th = s / R
            return (R - R * math.cos(th), 0, Z_C - R * math.sin(th)), (math.sin(th), 0, -math.cos(th)), (-math.cos(th), 0, -math.sin(th))
        s -= L_BEND
        return (R + s, 0, Z_C - R), (1, 0, 0), (0, 0, -1)
    def sizes(s):
        # a: half-width in N (heel-toe plane), b: half-depth (Y). Fuller & sagging toward the foot.
        k = min(1, max(0, (s - 0.13) / (L_LEG - 0.13 + L_BEND * 0.5)))
        a = A_LEG + 0.006 * math.sin(math.pi * k) * (1 - k) + (A_FOOT - A_LEG) * max(0, (s - L_LEG) / (L_BEND)) ** 1.2 if s < L_LEG + L_BEND else A_FOOT
        b = 0.032 + 0.020 * (k ** 0.8)
        f = 1.0
        if s > L - L_TOE:
            q = (s - (L - L_TOE)) / L_TOE
            f = (1 - q ** 2.3) ** (1 / 2.3)
        return a * f, b * (0.35 + 0.65 * f) if f < 1 else b, f
    NU = 120; NV = int(L / (ROW_H / 3))
    rows, uvs = [], []
    for i in range(NV):
        s = L * i / NV
        P, T, N = frame(s); a, b, f = sizes(s)
        row, uvr = [], []
        for j in range(NU):
            u = j / NU; t = 2 * math.pi * u
            cx, cy = sec(t)
            # knit relief: stitch-column ribs + row ridges, plus soft stuffing lumps
            d = 0.0011 * (0.5 - 0.5 * math.cos(2 * math.pi * u * ST_W)) + 0.0004 * math.cos(2 * math.pi * s / ROW_H)
            d += 0.0025 * math.sin(s * 23 + 1.3) * math.sin(t * 2 + s * 9) * (s > 0.15)
            d *= f
            ax, by = (a + d) * cx, (b + d) * cy
            p = (P[0] + N[0] * ax, by, P[2] + N[2] * ax)
            row.append(p); uvr.append((u, 1 - s / L))
        rows.append(row); uvs.append(uvr)
    Pend, T, _ = frame(L)
    chart = body_chart(nrows)
    body_m = xk.image_mat("Knit body", chart_image(chart, [RED, CREAM], seed=3), rough=0.92)
    body_m.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.25
    loft("Stocking body", rows, uvs, body_m, pole_end=(Pend[0], 0, Pend[2]), pole_uv=0.0)

    # ---- fold-over ribbed cuff (closed profile swept round the leg top)
    a0, b0 = A_LEG, 0.032
    prof = [(-0.007, 0.468), (-0.007, 0.496)]
    for k in range(1, 12):
        ang = math.pi - math.pi * k / 12
        prof.append((0.0055 + 0.0125 * math.cos(ang), 0.498 + 0.013 * math.sin(ang)))
    prof += [(0.018, 0.496), (0.0195, 0.46), (0.020, 0.42), (0.0195, 0.385), (0.0175, 0.370), (0.013, 0.3635),
             (0.008, 0.366), (0.0055, 0.375), (0.0045, 0.42), (0.003, 0.462), (-0.002, 0.466)]
    # arc-length param for UVs
    plen = [0]
    for p, q in zip(prof, prof[1:] + prof[:1]): plen.append(plen[-1] + math.dist(p, q))
    PL = plen[-1]; crow = max(8, int(round(PL / ROW_H)))
    rows, uvs = [], []
    for (d0, z), lv in zip(prof, plen):
        row, uvr = [], []
        for j in range(NU):
            u = j / NU; t = 2 * math.pi * u; cx, cy = sec(t)
            d = d0
            if d0 > 0.012:  # k2p2 rib relief on outer face
                d += 0.0016 * (0.5 + 0.5 * math.cos(2 * math.pi * (u * ST_W / 4 - 0.125)))
            row.append((-(a0 + d) * cx, (b0 + d) * cy, z)); uvr.append((u, lv / PL))
        rows.append(row); uvs.append(uvr)
    cchart = np.zeros((crow, ST_W), np.int8)
    purl = np.array([(j % 4) in (2, 3) for j in range(ST_W)])
    cuff_m = xk.image_mat("Knit cuff", chart_image(cchart, [CREAM, CREAM], purl_cols=purl, seed=7), rough=0.95)
    cuff_m.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.35
    loft("Cuff", rows, uvs, cuff_m, close_v=True)

    # ---- twisted two-ply cord loop, sewn inside the cuff on the heel side
    path = [(-0.092, 0, 0.47), (-0.097, 0, 0.505), (-0.1, 0, 0.54), (-0.088, 0, 0.568), (-0.066, 0, 0.568), (-0.058, 0, 0.54), (-0.07, 0, 0.505), (-0.082, 0, 0.47)]
    # resample a smooth catmull-rom path
    import mathutils
    pts = [mathutils.Vector(p) for p in path]
    sm = []
    for i in range(len(pts) - 1):
        p0 = pts[max(i - 1, 0)]; p1 = pts[i]; p2 = pts[i + 1]; p3 = pts[min(i + 2, len(pts) - 1)]
        for k in range(16):
            t = k / 16
            sm.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    sm.append(pts[-1])
    red_cord = xk.mat("Cord red", RED, rough=0.9, sheen=0.25)
    cream_cord = xk.mat("Cord cream", CREAM, rough=0.9, sheen=0.25)
    acc = 0
    for ply, m in ((0, red_cord), (1, cream_cord)):
        strand = []; acc = 0
        for i, p in enumerate(sm):
            if i: acc += (p - sm[i - 1]).length
            tg = (sm[min(i + 1, len(sm) - 1)] - sm[max(i - 1, 0)]).normalized()
            n1 = tg.cross(mathutils.Vector((0, 1, 0))).normalized(); n2 = tg.cross(n1)
            ph = acc / 0.012 * 2 * math.pi + ply * math.pi
            strand.append(tuple(p + (n1 * math.cos(ph) + n2 * math.sin(ph)) * 0.0024))
        xk.tube("Loop ply %d" % ply, strand, 0.0027, m, res=2, bevel_res=2)
