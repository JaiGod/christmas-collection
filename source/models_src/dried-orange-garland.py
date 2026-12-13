"""Dried orange slice garland with bay leaves on jute twine.

Construction notes used:
- Oranges cut into ~6 mm rounds and oven-dried at low heat shrink to ~3-4 mm thick; a navel orange round of
  ~75-80 mm dries to ~64-74 mm. The flesh shrinks more than the rind, so the rind ring stands proud, the segments
  sink between raised membranes, the outline goes slightly scalloped and the round warps a little.
- Face: thin dark-orange zest ring with oil-gland dots, pale golden pith (albedo) ring, 10-12 translucent amber
  segments of juice vesicles separated by pale membranes, and a pithy core.
- Stringing: the twine is stitched through each slice twice near the top (in from the back, across the front,
  out to the back) so the slice hangs flat and faces forward.
- Bay leaves (Laurus nobilis, dried): 55-75 mm x 20-28 mm, elliptic with an acute tip, dull grey-olive with a pale
  midrib; three leaves are pierced through the midrib between slices and fan downward.
- Twine: natural 2-ply jute, ~2.5 mm, tied off in a hanging loop at each end.
"""
import math, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Dried Orange & Bay Leaf Garland", category="Garlands & Decor",
            real_size="9 slices (64-73 mm, ~3.6 mm thick) + 8 fans of 3 bay leaves (56-74 mm) on ~0.9 m of 2.5 mm jute, hung as a ~0.78 m wide x 0.33 m deep swag",
            description="Oven-dried orange rounds showing zest, pith ring, translucent segments and membranes, stitched "
                        "twice through the top onto 2-ply jute twine, with fans of three dried bay leaves between them.",
            reference="Homemade dried-citrus garland (oranges sliced ~6 mm, dried at ~90-120 C); dried Laurus nobilis "
                      "leaves; 2-ply natural jute garden twine")

R_TW = 0.00125           # jute twine radius (2.5 mm)


# ------------------------------------------------------------------ textures
def smooth_noise(rng, h, w, cell, it=3):
    a = rng.normal(0, 1, (max(2, h // cell), max(2, w // cell)))
    a = np.kron(a, np.ones((cell, cell)))[:h, :w]
    if a.shape != (h, w):
        a = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])), mode='edge')
    for _ in range(it):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5
    return a / (a.std() + 1e-6)


def orange_tex(nseg, seed, n=512):
    """Face texture in planar UV (disc of radius 1 fills the square)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    X = (x + 0.5) / n * 2 - 1; Y = (y + 0.5) / n * 2 - 1
    r = np.hypot(X, Y); th = np.arctan2(Y, X) % (2 * np.pi)
    img = np.zeros((n, n, 4), np.float32); img[..., 3] = 1
    # segments: angular position within segment
    seg_w = 2 * np.pi / nseg
    phase = (th / seg_w) % 1.0
    mem_d = np.minimum(phase, 1 - phase) * seg_w * np.maximum(r, 0.05)   # distance to membrane (in radius units)
    # juice vesicles: radially elongated cells
    # irregular cells: each radial row of vesicles gets its own angular offset and cell count jitter
    nrow = 34
    rowf = r * nrow / 0.86
    ri = np.clip(rowf.astype(int), 0, nrow - 1)
    row_off = rng.random(nrow)[ri]
    ncell = (np.array([max(24, int(360 * (k + 0.5) / nrow)) for k in range(nrow)]))[ri]
    ang = th / (2 * np.pi) * ncell + row_off * 7.3
    cj = ang.astype(int)
    cell_v = rng.random((nrow, 400))[ri, cj % 400]
    fr = rowf % 1.0; fa = ang % 1.0
    edge = np.minimum(np.minimum(fr, 1 - fr) * 2.0, np.minimum(fa, 1 - fa) * 2.0)
    edge = np.clip(edge * 2.2, 0, 1) ** 0.7
    nz = smooth_noise(rng, n, n, 16, 4)
    flesh = np.stack([0.48 + 0.12 * cell_v, 0.13 + 0.06 * cell_v, 0.008 + 0.008 * cell_v], -1)
    flesh *= (0.62 + 0.38 * edge)[..., None]
    flesh *= (1 + 0.10 * nz)[..., None]
    # caramelised: darker toward the core and in the middle of each segment (thinnest, most translucent)
    seg_mid = np.clip(mem_d / 0.06, 0, 1)
    flesh *= (0.80 + 0.20 * np.clip((r - 0.12) / 0.3, 0, 1))[..., None]
    flesh *= (1 - 0.12 * seg_mid)[..., None]
    col = flesh
    # membranes
    mem = np.clip(1 - mem_d / 0.008, 0, 1) * (r < 0.86)
    mem_c = np.array([0.70, 0.42, 0.13])
    col = col * (1 - mem[..., None]) + mem_c * mem[..., None]
    # pith ring and core
    pith_c = np.array([0.72, 0.45, 0.14]) * (1 + 0.05 * nz)[..., None]
    pith = np.clip((r - 0.855) / 0.015, 0, 1)
    col = col * (1 - pith[..., None]) + pith_c * pith[..., None]
    core = np.clip((0.09 - r) / 0.03, 0, 1)
    col = col * (1 - core[..., None]) + pith_c * core[..., None]
    # zest ring with oil glands
    zest_c = np.array([0.50, 0.13, 0.008]) * (1 + 0.1 * nz)[..., None]
    gl = (rng.random((n, n)) > 0.985)
    zest_c = np.where(gl[..., None], zest_c * 0.7, zest_c)
    zest = np.clip((r - 0.935) / 0.012, 0, 1)
    col = col * (1 - zest[..., None]) + zest_c * zest[..., None]
    img[..., :3] = np.clip(col, 0, 1)
    return img


def rind_tex(seed, n=64):
    rng = np.random.default_rng(seed)
    img = np.ones((n, n * 8, 4), np.float32)
    nz = smooth_noise(rng, n, n * 8, 4, 2)
    base = np.array([0.50, 0.14, 0.01])
    img[..., :3] = base * (1 + 0.12 * nz)[..., None]
    gl = rng.random((n, n * 8)) > 0.97
    img[..., :3] = np.where(gl[..., None], img[..., :3] * 0.72, img[..., :3])
    # pale pith band visible on the cut edge (inner half of the wall height is face colour; this is the outer skin)
    return np.clip(img, 0, 1)


def leaf_tex(seed, n=256):
    """u (x) along the leaf base->tip, v (y) across."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n * 2]
    U = (x + 0.5) / (n * 2); V = (y + 0.5) / n * 2 - 1
    nz = smooth_noise(rng, n, n * 2, 8, 3)
    base = np.array([0.20, 0.22, 0.10]) * (1 + 0.10 * nz)[..., None]
    # dried leaves: browner patches toward the edges
    brown = np.clip(np.abs(V) - 0.6, 0, 1) * 1.5
    base = base * (1 - brown[..., None] * 0.4) + np.array([0.30, 0.24, 0.10]) * brown[..., None] * 0.4
    col = base
    mid = np.clip(1 - np.abs(V) / 0.035, 0, 1)
    # lateral veins: ~9 per side, running forward at ~50 deg
    lat = np.abs(np.sin(np.pi * (U * 9 - np.abs(V) * 0.9))) ** 14 * (np.abs(V) < 0.85) * (U > 0.05)
    vein_c = np.array([0.40, 0.40, 0.22])
    col = col * (1 - 0.22 * lat[..., None]) + vein_c * 0.22 * lat[..., None]
    col = col * (1 - mid[..., None]) + np.array([0.42, 0.40, 0.24]) * mid[..., None]
    img = np.ones((n, n * 2, 4), np.float32); img[..., :3] = np.clip(col, 0, 1)
    return img


def jute_tex(seed, n=64):
    rng = np.random.default_rng(seed)
    w = 256
    img = np.ones((n, w, 4), np.float32)
    # streaks along the fibre (fibres follow the ply twist: diagonal in u/v)
    y, x = np.mgrid[0:n, 0:w]
    st = rng.normal(0, 1, w * 2)
    for _ in range(2): st = (st + np.roll(st, 1) + np.roll(st, -1)) / 3
    idx = (x + y * 2) % (w * 2)
    s = st[idx]
    base = np.array([0.42, 0.30, 0.15])
    img[..., :3] = base * (1 + 0.16 * s / (st.std() + 1e-6))[..., None]
    return np.clip(img, 0, 1)


# ------------------------------------------------------------------ geometry helpers
def catenary(L, S):
    lo, hi = 0.05, 20.0
    for _ in range(80):
        a = (lo + hi) / 2
        if 2 * a * math.sinh(S / (2 * a)) > L: lo = a
        else: hi = a
    a = (lo + hi) / 2

    def pt(s):
        x = a * math.asinh(s / a)
        p = Vector((x, 0, a * math.cosh(x / a) - a))
        t = Vector((1, 0, math.sinh(x / a))).normalized()
        return p, t
    return pt


def frame_at(pt, s):
    p, t = pt(s)
    side = Vector((0, 1, 0))
    nrm = t.cross(side).normalized()
    if nrm.z < 0: nrm = -nrm
    return p, t, side, nrm


def catmull(ctrl, per=6):
    out = []
    P = [ctrl[0]] + ctrl + [ctrl[-1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(per):
            t = k / per
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(ctrl[-1])
    return out


def resample(pts, step):
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        d = (b - a).length
        if d < 1e-9: continue
        while acc + d >= step:
            f = (step - acc) / d
            a = a + (b - a) * f
            d = (b - a).length
            out.append(a.copy()); acc = 0.0
        acc += d
    if (out[-1] - pts[-1]).length > step * 0.3: out.append(pts[-1])
    return out


def ply_sweep(bm, uvl, pts, r0, ring=10, pitch=0.009, lobe=0.18, mat_idx=0):
    """2-ply twine: oval cross-section that rotates along the length (reads as two twisted plies)."""
    nrm = Vector((0, 0, 1))
    rings = []
    s = 0.0
    for i, p in enumerate(pts):
        if i: s += (pts[i] - pts[i - 1]).length
        if i == 0: t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1: t = (pts[-1] - pts[-2]).normalized()
        else: t = (pts[i + 1] - pts[i - 1]).normalized()
        nrm = nrm - t * nrm.dot(t)
        if nrm.length < 1e-6: nrm = t.orthogonal()
        nrm.normalize(); b = t.cross(nrm)
        ph = 2 * math.pi * s / pitch
        rr = []
        for k in range(ring):
            a = 2 * math.pi * k / ring
            rad = r0 * (1 + lobe * math.cos(2 * (a - ph)) - 0.06)
            rr.append(bm.verts.new(p + (nrm * math.cos(a) + b * math.sin(a)) * rad))
        rings.append((rr, s))
    for (r0_, s0), (r1_, s1) in zip(rings, rings[1:]):
        for k in range(ring):
            f = bm.faces.new((r0_[k], r0_[(k + 1) % ring], r1_[(k + 1) % ring], r1_[k]))
            f.material_index = mat_idx; f.smooth = True
            uvs = ((k / ring, s0 / 0.02), ((k + 1) / ring, s0 / 0.02), ((k + 1) / ring, s1 / 0.02), (k / ring, s1 / 0.02))
            for lp, uv in zip(f.loops, uvs): lp[uvl].uv = uv
    for rr, rev in ((rings[0][0], True), (rings[-1][0], False)):
        f = bm.faces.new(list(reversed(rr)) if rev else rr); f.material_index = mat_idx


def orange_slice(rng, Rr, nseg, T=0.0036):
    """Returns bmesh in local frame: disc in XZ plane (face normal -Y = front), centred at origin.
    mat 0 = face texture, 1 = rind edge."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    ncol = nseg * 7
    radii = [0.0, 0.05, 0.09, 0.14, 0.22, 0.32, 0.42, 0.52, 0.62, 0.70, 0.77, 0.82, 0.845, 0.87, 0.90, 0.935, 0.965, 1.0]
    rot = 0.0   # membranes at k*360/nseg, matching the face texture
    warp_a, warp_ph = rng.uniform(0.0006, 0.0016), rng.uniform(0, math.pi)
    scal = rng.uniform(0.010, 0.02)
    jag = [rng.uniform(-1, 1) for _ in range(ncol)]

    def outline(th):
        ph = ((th - rot) / (2 * math.pi / nseg)) % 1.0
        # rind pulls in slightly at each membrane as the flesh shrinks
        return 1 - scal * (1 - math.sin(math.pi * ph)) ** 3

    def height(rn, th, side):
        ph = ((th - rot) / (2 * math.pi / nseg)) % 1.0
        md = min(ph, 1 - ph) * (2 * math.pi / nseg) * max(rn, 0.08)
        h = T * 0.30
        if rn < 0.845:
            seg_sink = 0.00045 * math.sin(math.pi * min(1, rn / 0.845)) * (1 - math.exp(-(md / 0.05) ** 2))
            h -= seg_sink
            h += 0.00012 * math.exp(-(md / 0.012) ** 2)    # membrane ridge
        else:
            h = T * 0.5 - 0.0002 * max(0, (rn - 0.96) / 0.04) ** 2
        if rn < 0.1: h += 0.0002 * (1 - rn / 0.1)          # pithy core
        return h * (1 if side > 0 else 0.85)

    def warp(rn, th):
        return warp_a * rn * rn * math.cos(2 * th + warp_ph)

    layers = {}
    for side in (1, -1):
        grid = []
        for ri, rn in enumerate(radii):
            row = []
            if rn == 0:
                y = -side * height(0, 0, side) + warp(0, 0)
                v = bm.verts.new((0, y, 0)); row = [v] * ncol
            else:
                for c in range(ncol):
                    th = rot + 2 * math.pi * c / ncol
                    rr = rn * Rr * outline(th)
                    y = -side * height(rn, th, side) + warp(rn, th)
                    row.append(bm.verts.new((rr * math.cos(th), y, rr * math.sin(th))))
            grid.append(row)
        layers[side] = grid
        for ri in range(len(radii) - 1):
            for c in range(ncol):
                c1 = (c + 1) % ncol
                if ri == 0:
                    q = [grid[0][0], grid[1][c], grid[1][c1]]
                else:
                    q = [grid[ri][c], grid[ri + 1][c], grid[ri + 1][c1], grid[ri][c1]]
                if side < 0: q = q[::-1]
                f = bm.faces.new(q); f.material_index = 0; f.smooth = True
                for lp in f.loops:
                    co = lp.vert.co
                    u = 0.5 + 0.5 * co.x / Rr
                    lp[uvl].uv = (u, 0.5 + 0.5 * co.z / Rr)
    # rind edge wall
    top, bot = layers[1][-1], layers[-1][-1]
    for c in range(ncol):
        c1 = (c + 1) % ncol
        f = bm.faces.new((top[c], top[c1], bot[c1], bot[c])); f.material_index = 1; f.smooth = True
        for lp, uv in zip(f.loops, ((c / ncol, 1), ((c + 1) / ncol, 1), ((c + 1) / ncol, 0), (c / ncol, 0))):
            lp[uvl].uv = uv
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-8)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def bay_leaf(rng, L, W, thick=0.00032):
    """Leaf along +X from base (x=0) with petiole, blade width along Y, normal Z. mat 0. UV u along, v across."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    nu, nv = 22, 8
    pet = 0.07                     # petiole fraction
    fold = rng.uniform(0.10, 0.18); curl = rng.uniform(-0.04, 0.06); twist = rng.uniform(-0.15, 0.15)
    grid = []
    for i in range(nu + 1):
        t = i / nu
        if t < pet:
            hw = 0.0009 + 0.0004 * t / pet
        else:
            tb = (t - pet) / (1 - pet)
            # elliptic-lanceolate: widest ~45% along, acute tip, cuneate base
            hw = 0.5 * W * (math.sin(math.pi * tb ** 0.85) ** 0.9) + 0.0009 * (1 - tb)
            hw *= 1 + 0.03 * math.sin(tb * 23 + W * 900)      # slightly wavy margin
        row = []
        for j in range(nv + 1):
            s = -1 + 2 * j / nv
            y = s * hw
            z = fold * abs(s) * hw - curl * L * t * t + twist * s * hw * t
            row.append((bm.verts.new((t * L, y, z)), (t, (s + 1) / 2)))
        grid.append(row)
    for i in range(nu):
        for j in range(nv):
            q = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
            f = bm.faces.new([a[0] for a in q]); f.smooth = True
            for lp, a in zip(f.loops, q): lp[uvl].uv = a[1]
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def add_bm(dst, src, M, mat_idx):
    import bpy
    bmesh.ops.transform(src, matrix=M, verts=src.verts)
    me = bpy.data.meshes.new("_t"); src.to_mesh(me); src.free()
    i0 = len(dst.faces)
    dst.from_mesh(me)
    dst.faces.ensure_lookup_table()
    for f in dst.faces[i0:]:
        f.material_index = f.material_index + mat_idx
    bpy.data.meshes.remove(me)


# ------------------------------------------------------------------ build
def build():
    rng = np.random.default_rng(2412)
    face_ms = [xk.image_mat(f"Dried orange face {i}", orange_tex(n, 50 + i), rough=0.45, coat=0.25)
               for i, n in enumerate((10, 11, 12))]
    for m in face_ms:
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Subsurface Weight"].default_value = 0.25
        b.inputs["Subsurface Radius"].default_value = (0.004, 0.0015, 0.0006)
    rind_m = xk.image_mat("Dried orange rind", rind_tex(7), rough=0.55, coat=0.1)
    leaf_m = xk.image_mat("Dried bay leaf", leaf_tex(9), rough=0.7)
    jute_m = xk.image_mat("Jute twine", jute_tex(3), rough=0.95)

    NS = 9
    slices = []
    for i in range(NS):
        Rr = rng.uniform(0.032, 0.0365)
        nseg = int(rng.choice([10, 11, 12]))
        slices.append((Rr, nseg))
    gap = 0.017
    cluster = 0.006
    # arc positions: slice, gap, leaves, gap, slice ...
    s_pos = []; leaf_pos = []
    s = 0.0
    for i, (Rr, _) in enumerate(slices):
        s += Rr * 0.86 if i == 0 else Rr * 0.86
        s_pos.append(s)
        s += Rr * 0.86
        if i < NS - 1:
            s += gap + cluster / 2; leaf_pos.append(s); s += cluster / 2 + gap
    lead = 0.03
    total = s + 2 * lead
    S = total * 0.80
    pt = catenary(total, S)
    off = -total / 2 + lead
    s_pos = [x + off for x in s_pos]; leaf_pos = [x + off for x in leaf_pos]

    # ---- slices ----
    sbm = bmesh.new(); sbm.loops.layers.uv.new("UVMap")
    slice_frames = []
    for (Rr, nseg), sc in zip(slices, s_pos):
        p, t, side, nrm = frame_at(pt, sc)
        hole_r, hole_a = 0.70, math.radians(rng.uniform(22, 27))
        drop = hole_r * Rr * math.cos(hole_a)
        bmS = orange_slice(rng, Rr, nseg)
        F = Matrix((t, side, nrm)).transposed().to_4x4()
        M = Matrix.Translation(p - nrm * drop) @ F @ Matrix.Rotation(rng.uniform(0, 2 * math.pi), 4, 'Y')
        mi = (10, 11, 12).index(nseg)
        # face materials 0..2, rind 3  -> encode via offset: face idx 0 -> mi, rind idx 1 -> 3
        for f in bmS.faces:
            f.material_index = mi if f.material_index == 0 else 3
        add_bm(sbm, bmS, M, 0)
        slice_frames.append((sc, Rr, hole_r, hole_a))
    so = xk.from_bmesh("OrangeSlices", sbm, smooth=False)
    for m in (*face_ms, rind_m): so.data.materials.append(m)

    # ---- bay leaf fans ----
    lbm = bmesh.new(); lbm.loops.layers.uv.new("UVMap")
    for lc in leaf_pos:
        angles = [-58, 0, 58]
        rng.shuffle(angles)
        for k, ang in enumerate(angles):
            L = rng.uniform(0.056, 0.074); W = L * rng.uniform(0.32, 0.38)
            bl = bay_leaf(rng, L, W)
            pierce = L * rng.uniform(0.36, 0.42)
            sk = lc + (k - 1) * 0.0022
            p, t, side, nrm = frame_at(pt, sk)
            psi = math.radians(ang + rng.uniform(-12, 12))
            down = -nrm
            d = (down * math.cos(psi) + side * math.sin(psi)).normalized()   # leaf length direction (base -> tip)
            # leaf normal ~ along twine (pierced through the blade), small tilt
            beta = math.radians(rng.uniform(42, 58))      # pierced obliquely: leaves lean like scales
            ln = (t * math.cos(beta) + d.cross(t).normalized() * math.sin(beta)).normalized()
            ln = (ln - d * ln.dot(d)).normalized()
            wdir = ln.cross(d)
            R = Matrix((d, wdir, ln)).transposed().to_4x4()
            M = Matrix.Translation(p) @ R @ Matrix.Translation((-pierce, 0, 0))
            add_bm(lbm, bl, M, 0)
    lo = xk.from_bmesh("BayLeaves", lbm, smooth=False)
    lo.data.materials.append(leaf_m)

    # ---- twine path: catenary, stitched through two holes at the top of every slice ----
    ctrl = []
    sp = -total / 2
    def cat_pts(a, b, step=0.012):
        n = max(1, int((b - a) / step))
        return [pt(a + (b - a) * k / n)[0] for k in range(n + 1)]
    yoff = 0.0018 + R_TW + 0.0012
    cur = -total / 2
    for (sc, Rr, hr, ha) in slice_frames:
        ex = 0.86 * Rr
        ctrl += cat_pts(cur, sc - ex - 0.004)[:-1] if ctrl else cat_pts(cur, sc - ex - 0.004)[:-1]
        p, t, side, nrm = frame_at(pt, sc)
        hx = hr * Rr * math.sin(ha)
        loc = [(-ex - 0.004, 0.0), (-ex + 0.006, yoff), (-hx - 0.006, yoff), (-hx, 0.0), (-hx + 0.006, -yoff),
               (hx - 0.006, -yoff), (hx, 0.0), (hx + 0.006, yoff), (ex - 0.006, yoff), (ex + 0.004, 0.0)]
        for (lx, ly) in loc:
            q, _ = pt(sc + lx)
            ctrl.append(q + side * ly)
        cur = sc + ex + 0.004
    ctrl += cat_pts(cur, total / 2)[1:]
    # knotted hanging loops at the ends
    loops = []
    for sign in (-1, 1):
        p_end, t_end = pt(sign * total / 2)
        tdir = t_end * sign
        perp = tdir.cross(Vector((0, 1, 0))).normalized()
        knot = p_end
        lp = []
        for j in range(41):
            a = 2 * math.pi * j / 40
            along = 0.05 * (1 - math.cos(a)) / 2
            across = 0.009 * math.sin(a) * (0.6 + 0.4 * (1 - math.cos(a)) / 2)
            lp.append(knot + tdir * along + perp * across + Vector((0, 0.002 * math.sin(2 * a), 0)))
        tail = [knot, knot - perp * 0.004 + tdir * 0.004, knot - perp * 0.009 - tdir * 0.010 + Vector((0, 0.003, 0))]
        loops.append((knot, lp, tail))
    tbm = bmesh.new(); uvl = tbm.loops.layers.uv.new("UVMap")
    path = resample(catmull(ctrl, 6), 0.0011)
    ply_sweep(tbm, uvl, path, R_TW)
    for knot, lp, tail in loops:
        ply_sweep(tbm, uvl, resample(catmull(lp, 4), 0.0011), R_TW)
        ply_sweep(tbm, uvl, resample(catmull(tail, 6), 0.0011), R_TW * 0.95)
        kb = bmesh.new()
        bmesh.ops.create_icosphere(kb, subdivisions=2, radius=R_TW * 2.2)
        bmesh.ops.scale(kb, vec=(1.3, 1.0, 0.95), verts=kb.verts)
        for f in kb.faces: f.smooth = True
        add_bm(tbm, kb, Matrix.Translation(knot), 0)
    to = xk.from_bmesh("JuteTwine", tbm, smooth=False)
    to.data.materials.append(jute_m)

    # rest lowest point on Z=0, centred on X/Y
    objs = (so, lo, to)
    vs = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    mnz = min(v.z for v in vs)
    cx = (min(v.x for v in vs) + max(v.x for v in vs)) / 2
    cy = (min(v.y for v in vs) + max(v.y for v in vs)) / 2
    for o in objs:
        for v in o.data.vertices:
            v.co.x -= cx; v.co.y -= cy; v.co.z -= mnz
    print("ARC_LENGTH_M", round(total, 3))
