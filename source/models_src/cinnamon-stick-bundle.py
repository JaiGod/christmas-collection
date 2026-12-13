"""Cinnamon stick bundle tied with red-and-white baker's twine, finished with a bow and a star anise.

Construction notes used:
- Decor bundles use cassia cinnamon quills: ~100 mm (4 in) long, 11-13 mm across. The thick (1-1.5 mm) bark curls
  in from BOTH edges as it dries, so the cut end shows a round shell with two inward-rolled scroll lips
  (Ceylon cinnamon is instead many thin papery layers). Outside: rough, matte, reddish-brown with long striations;
  inside: smoother and darker.
- Five quills packed 3 + 2, wrapped three times with 12-ply cotton baker's twine (~1.6 mm, barber-pole red/white
  twist), tied on top in a bow.
- Star anise (Illicium verum): ~30 mm star of 8 boat-shaped carpels, each split open along the top to show a single
  glossy, flattened, oval seed; rusty brown, wrinkled outside, paler and smoother inside, small central column.
"""
import math, bmesh
import numpy as np
from mathutils import Vector, Matrix
import xk

META = dict(name="Cinnamon Stick Bundle", category="Natural Decor",
            real_size="5 cassia quills ~100 mm long x 12 mm; bundle ~104 x 43 x 38 mm (L x W x H) incl. bow and star anise; star anise ~30 mm",
            description="Five cassia cinnamon quills with double-scroll cut ends, bound with three wraps of red-and-white "
                        "baker's twine tied in a bow, topped with an 8-pointed star anise showing its seeds.",
            reference="Cassia (Cinnamomum cassia) quills sold as 4-inch decor sticks; 12-ply cotton baker's twine; "
                      "Illicium verum star anise pods (~2.5-3.5 cm, 8 carpels, one seed each)")

R_TW = 0.0008     # baker's twine radius (1.6 mm)


# ------------------------------------------------------------------ textures
def smooth_noise(rng, h, w, ch, cw, it=2):
    from scipy.ndimage import zoom
    gh, gw = max(2, -(-h // ch)) + 1, max(2, -(-w // cw)) + 1
    a = rng.normal(0, 1, (gh, gw))
    a = zoom(a, (h / gh * 1.0001, w / gw * 1.0001), order=3, mode='grid-wrap')[:h, :w]
    for _ in range(it):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5
    return a / (a.std() + 1e-6)


def bark_tex(seed, base, n=512, w=128, stri=0.22, patch=0.16):
    """rows (v) run along the quill, columns (u) around it: striations are long in v."""
    rng = np.random.default_rng(seed)
    img = np.ones((n, w, 4), np.float32)
    s1 = smooth_noise(rng, n, w, 48, 1, 1) + 0.6 * smooth_noise(rng, n, w, 12, 1, 0)   # long thin striations
    s2 = smooth_noise(rng, n, w, 64, 16, 3)      # broad patches (grey-brown scraped outer bark)
    cr = rng.random((n, w)) > 0.995              # tiny pits / transverse cracks
    cr = cr | np.roll(cr, 1, 1) | np.roll(cr, 2, 1)
    col = np.array(base)[None, None, :] * (1 + stri * s1 + patch * s2)[..., None]
    grey = np.clip(s2 - 1.0, 0, 1)[..., None]
    col = col * (1 - 0.35 * grey) + np.array([0.20, 0.13, 0.08]) * 0.35 * grey
    col = np.where(cr[..., None], col * 0.6, col)
    img[..., :3] = np.clip(col, 0, 1)
    return img


def twine_tex(n=64):
    """Barber-pole: 4 plies, alternating red / white, along the helix u - v."""
    img = np.ones((n, n, 4), np.float32)
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n; v = (y + 0.5) / n
    k = np.floor(4 * ((u - v) % 1.0)).astype(int) % 2
    f = (4 * ((u - v) % 1.0)) % 1.0
    shade = 0.80 + 0.20 * np.sin(np.pi * f)          # each ply rounder in the middle
    red = np.array([0.55, 0.02, 0.03]); wht = np.array([0.85, 0.84, 0.80])
    col = np.where(k[..., None] == 0, red, wht) * shade[..., None]
    img[..., :3] = col
    return img


def anise_tex(seed, n=128):
    rng = np.random.default_rng(seed)
    img = np.ones((n, n * 2, 4), np.float32)
    s = smooth_noise(rng, n, n * 2, 4, 8, 1)
    w = smooth_noise(rng, n, n * 2, 2, 12, 1)       # wrinkles across the carpel
    col = np.array([0.14, 0.048, 0.016])[None, None, :] * (1 + 0.20 * s + 0.22 * np.tanh(w))[..., None]
    img[..., :3] = np.clip(col, 0, 1)
    return img


# ------------------------------------------------------------------ cassia quill
def section(R, T, rng, n=70):
    """Centreline of the bark strip: shell from the bottom round to ~150 deg each side, then rolled in."""
    halves = []
    for sgn in (1, -1):
        ths = math.radians(150 + rng.uniform(-8, 8))
        rc = 0.30 * rng.uniform(0.92, 1.08)
        ct = math.radians(230 + rng.uniform(-25, 20))
        s1 = R * ths; L2 = rc * R * ct * 0.82; S = s1 + L2
        ss = np.linspace(0, S, n)
        f = np.clip((ss - s1) / L2, 0, 1)
        kc = 1 / (rc * R * (1 - 0.40 * f))
        b = np.clip((ss - s1) / 0.0006, 0, 1)
        k = (1 - b) / R + b * kc
        th = np.concatenate([[0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(ss))])
        x = np.concatenate([[0], np.cumsum(np.cos(th[:-1]) * np.diff(ss))])
        y = np.concatenate([[0], np.cumsum(np.sin(th[:-1]) * np.diff(ss))])
        halves.append(np.stack([sgn * x, y - R], 1))
    c = np.concatenate([halves[1][::-1], halves[0][1:]])
    # offsets
    t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nl = np.stack([-t[:, 1], t[:, 0]], 1)                       # left normal = toward shell centre
    taper = np.ones(len(c))
    m = len(c)
    for i in range(m):                                          # lips thin out toward the free edges
        e = min(i, m - 1 - i) / 6.0
        taper[i] = 0.55 + 0.45 * min(1.0, e)
    outer = c - nl * (T / 2 * taper)[:, None]
    inner = c + nl * (T / 2 * taper)[:, None]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    return outer, inner, arc


def quill(rng, L, R, T, nl=18):
    """Quill along X centred at origin. mats: 0 outer bark, 1 inner bark, 2 cut ends / lip edges."""
    outer, inner, arc = section(R, T, rng)
    m = len(outer)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    roll = rng.uniform(0, 2 * math.pi)
    cr, sr = math.cos(roll), math.sin(roll)
    bend_y, bend_z = rng.uniform(-0.0012, 0.0012), rng.uniform(-0.0012, 0.0012)
    taper = rng.uniform(-0.05, 0.05)
    sl0, sl1 = (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)), (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08))
    ridge = rng.normal(0, 1, m)
    ridge = np.convolve(ridge, np.ones(3) / 3, mode='same') * 0.0001
    wob = rng.normal(0, 1, nl) * 0.012

    def P(i, j, layer):
        f = j / (nl - 1)
        x = (f - 0.5) * L
        sc = (1 + taper * (f - 0.5) * 2) * (1 + wob[j])
        q = (outer if layer == 0 else inner)[i] * sc
        if layer == 0:
            nrm = q / (np.linalg.norm(q) + 1e-9)
            q = q + nrm * ridge[i]
        y = q[0] * cr - q[1] * sr; z = q[0] * sr + q[1] * cr
        bb = 1 - (2 * f - 1) ** 2
        y += bend_y * bb; z += bend_z * bb
        sl = sl0 if f < 0.5 else sl1
        x += abs(2 * f - 1) * (sl[0] * y + sl[1] * z)       # slightly oblique cut ends
        return (x, y, z)

    V = [[[bm.verts.new(P(i, j, ly)) for i in range(m)] for j in range(nl)] for ly in (0, 1)]
    circ = 2 * math.pi * R
    for j in range(nl - 1):
        v0, v1 = j / (nl - 1) * L / 0.06, (j + 1) / (nl - 1) * L / 0.06
        for i in range(m - 1):
            u0, u1 = arc[i] / circ, arc[i + 1] / circ
            for ly in (0, 1):
                q = [V[ly][j][i], V[ly][j][i + 1], V[ly][j + 1][i + 1], V[ly][j + 1][i]]
                uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                if ly == 1: q, uv = q[::-1], uv[::-1]
                fc = bm.faces.new(q); fc.material_index = ly; fc.smooth = True
                for lp, a in zip(fc.loops, uv): lp[uvl].uv = a
        # lip edges along the length
        for i in (0, m - 1):
            q = [V[0][j][i], V[0][j + 1][i], V[1][j + 1][i], V[1][j][i]]
            if i == m - 1: q = q[::-1]
            fc = bm.faces.new(q); fc.material_index = 2
    # cut ends: quad strip between outer and inner curves
    for j, rev in ((0, False), (nl - 1, True)):
        for i in range(m - 1):
            q = [V[0][j][i], V[1][j][i], V[1][j][i + 1], V[0][j][i + 1]]
            if rev: q = q[::-1]
            fc = bm.faces.new(q); fc.material_index = 2
            for lp, a in zip(fc.loops, ((0.1, i * 0.01), (0.12, i * 0.01), (0.12, i * 0.01 + 0.01), (0.1, i * 0.01 + 0.01))):
                lp[uvl].uv = a
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ------------------------------------------------------------------ star anise
def carpel(rng, L, W, H, Tw=0.0005, nu=16, nc=16):
    """Boat-shaped carpel along +X from x=0, open along the top (z=0). mats: 0 outside, 1 inside, 2 seed."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    gape = rng.uniform(0.30, 0.42)              # half-angle of the split suture (rad)                 # how far the suture has split open
    rows_o, rows_i = [], []
    for a in range(nu + 1):
        u = a / nu
        w = W * (1 - u ** 3.0) ** 0.45 * (0.80 + 0.20 * math.sin(math.pi * min(1, u * 1.6)))
        h = H * (1 - u ** 2.2) ** 0.55
        ztop = 0.0012 * max(0, (u - 0.7) / 0.3) ** 2     # beak tip turns up a little
        w = max(w, 0.0002); h = max(h, 0.0002)
        ro, ri = [], []
        zc = -h / 2 + ztop
        for b in range(nc + 1):
            t = b / nc
            psi = gape + (2 * math.pi - 2 * gape) * t      # 0 = top suture; the pod is split open there
            flare = 1 + 0.18 * math.exp(-((min(psi, 2 * math.pi - psi) - gape) / 0.35) ** 2)
            cy, cz = math.sin(psi) * flare, math.cos(psi)
            ro.append(Vector((u * L, w / 2 * cy, zc + h / 2 * cz)))
            kw = max(0.0, 1 - Tw / max(w / 2, 1e-4)); kh = max(0.0, 1 - Tw / max(h / 2, 1e-4))
            ri.append(Vector((u * L, w / 2 * cy * kw, zc + h / 2 * cz * kh)))
        rows_o.append([bm.verts.new(p) for p in ro]); rows_i.append([bm.verts.new(p) for p in ri])
    for a in range(nu):
        for b in range(nc):
            q = [rows_o[a][b], rows_o[a + 1][b], rows_o[a + 1][b + 1], rows_o[a][b + 1]]
            f = bm.faces.new(q[::-1]); f.material_index = 0; f.smooth = True
            for lp, uv in zip(f.loops, [((a) / nu, (b + 1) / nc), ((a + 1) / nu, (b + 1) / nc), ((a + 1) / nu, b / nc), (a / nu, b / nc)]):
                lp[uvl].uv = uv
            q = [rows_i[a][b], rows_i[a + 1][b], rows_i[a + 1][b + 1], rows_i[a][b + 1]]
            f = bm.faces.new(q); f.material_index = 1; f.smooth = True
        for b in (0, nc):
            q = [rows_o[a][b], rows_o[a + 1][b], rows_i[a + 1][b], rows_i[a][b]]
            f = bm.faces.new(q if b == 0 else q[::-1]); f.material_index = 0
    # closed root end (sits against the central column)
    for b in range(nc):
        f = bm.faces.new([rows_o[0][b], rows_o[0][b + 1], rows_i[0][b + 1], rows_i[0][b]]); f.material_index = 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # seed: flattened glossy oval inside, its back just below the split
    sd = bmesh.new()
    bmesh.ops.create_uvsphere(sd, u_segments=14, v_segments=9, radius=1.0)
    sx, sy, sz = 0.0029, min(0.0011, W * 0.24), min(0.0019, H * 0.36)
    bmesh.ops.scale(sd, vec=(sx, sy, sz), verts=sd.verts)
    bmesh.ops.translate(sd, vec=(L * 0.38, 0, -H * 0.42), verts=sd.verts)
    for f in sd.faces: f.material_index = 2; f.smooth = True
    me = _mesh(sd); bm.from_mesh(me); _rm(me)
    return bm


def star_anise(rng, D=0.030):
    bm = bmesh.new(); bm.loops.layers.uv.new("UVMap")
    n = 8
    r0 = 0.0016
    for k in range(n):
        ang = 2 * math.pi * k / n + rng.uniform(-0.08, 0.08)
        L = D / 2 - r0 + rng.uniform(-0.0015, 0.0008)
        c = carpel(rng, L, rng.uniform(0.0050, 0.0060), rng.uniform(0.0046, 0.0056))
        M = Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((r0, 0, 0)) @ Matrix.Rotation(rng.uniform(-0.12, 0.05), 4, 'Y')
        bmesh.ops.transform(c, matrix=M, verts=c.verts)
        me = _mesh(c); bm.from_mesh(me); _rm(me)
    # central column + stub of the stalk underneath
    col = bmesh.new()
    bmesh.ops.create_cone(col, cap_ends=True, segments=12, radius1=0.0021, radius2=0.0014, depth=0.0038)
    bmesh.ops.translate(col, vec=(0, 0, -0.0016), verts=col.verts)
    st = bmesh.new()
    bmesh.ops.create_cone(st, cap_ends=True, segments=8, radius1=0.0007, radius2=0.0008, depth=0.004)
    bmesh.ops.transform(st, matrix=Matrix.Translation((0.0008, 0, -0.0052)) @ Matrix.Rotation(0.35, 4, 'Y'), verts=st.verts)
    for b_ in (col, st):
        for f in b_.faces: f.material_index = 0; f.smooth = True
        me = _mesh(b_); bm.from_mesh(me); _rm(me)
    return bm


def _mesh(b_):
    import bpy
    me = bpy.data.meshes.new("_t"); b_.to_mesh(me); b_.free(); return me


def _rm(me):
    import bpy
    bpy.data.meshes.remove(me)


# ------------------------------------------------------------------ twine
def twine_sweep(bm, uvl, pts, r0, ring=10, pitch=0.006, mat_idx=0):
    nrm = Vector((0, 0, 1)); rings = []; s = 0.0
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
            rad = r0 * (1 + 0.07 * math.cos(4 * (a - ph) - math.pi))
            rr.append(bm.verts.new(p + (nrm * math.cos(a) + b * math.sin(a)) * rad))
        rings.append((rr, s))
    for (r0_, s0), (r1_, s1) in zip(rings, rings[1:]):
        for k in range(ring):
            f = bm.faces.new((r0_[k], r0_[(k + 1) % ring], r1_[(k + 1) % ring], r1_[k]))
            f.material_index = mat_idx; f.smooth = True
            uvs = ((k / ring, s0 / pitch), ((k + 1) / ring, s0 / pitch), ((k + 1) / ring, s1 / pitch), (k / ring, s1 / pitch))
            for lp, uv in zip(f.loops, uvs): lp[uvl].uv = uv
    for rr, rev in ((rings[0][0], True), (rings[-1][0], False)):
        f = bm.faces.new(list(reversed(rr)) if rev else rr); f.material_index = mat_idx


def catmull(ctrl, per=6):
    out = []
    P = [ctrl[0]] + ctrl + [ctrl[-1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(per):
            t = k / per; t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(ctrl[-1])
    return out


def resample(pts, step):
    out = [pts[0]]; acc = 0.0
    for a, b in zip(pts, pts[1:]):
        d = (b - a).length
        if d < 1e-9: continue
        while acc + d >= step:
            f = (step - acc) / d; a = a + (b - a) * f; d = (b - a).length
            out.append(a.copy()); acc = 0.0
        acc += d
    if (out[-1] - pts[-1]).length > step * 0.3: out.append(pts[-1])
    return out


# ------------------------------------------------------------------ build
def build():
    rng = np.random.default_rng(1224)
    outer_m = xk.image_mat("Cassia bark outer", bark_tex(1, (0.20, 0.072, 0.026)), rough=0.85)
    inner_m = xk.image_mat("Cassia bark inner", bark_tex(2, (0.13, 0.042, 0.016), stri=0.10, patch=0.05), rough=0.6)
    cut_m = xk.mat("Cassia cut end", (0.24, 0.10, 0.040), rough=0.85)
    twine_m = xk.image_mat("Baker's twine red-white", twine_tex(), rough=0.9)
    an_out = xk.image_mat("Star anise outer", anise_tex(5), rough=0.75)
    an_in = xk.mat("Star anise inner", (0.30, 0.15, 0.06), rough=0.35, coat=0.3)
    an_seed = xk.mat("Star anise seed", (0.22, 0.09, 0.03), rough=0.15, coat=0.8)

    # ---- quills, packed 3 + 2 ----
    T = 0.0013
    Rs = [rng.uniform(0.0050, 0.0058) for _ in range(5)]
    Rp = max(Rs) + T / 2 + 0.0001
    zb = 2 * R_TW * 0.75 + Rp
    centres = [(-2 * Rp, zb), (0, zb), (2 * Rp, zb), (-Rp, zb + math.sqrt(3) * Rp), (Rp, zb + math.sqrt(3) * Rp)]
    qbm = bmesh.new(); qbm.loops.layers.uv.new("UVMap")
    for (cy, cz), R in zip(centres, Rs):
        L = rng.uniform(0.097, 0.104)
        b_ = quill(rng, L, R, T)
        M = Matrix.Translation((rng.uniform(-0.002, 0.002), cy, cz - (Rp - R - T / 2) * 0.7))
        bmesh.ops.transform(b_, matrix=M, verts=b_.verts)
        me = _mesh(b_); qbm.from_mesh(me); _rm(me)
    qo = xk.from_bmesh("CinnamonQuills", qbm, smooth=False)
    for m in (outer_m, inner_m, cut_m): qo.data.materials.append(m)

    # ---- twine: three wraps round the bundle, tied in a bow on top ----
    circles = [(Vector((0, cy, cz)), Rp) for (cy, cz) in centres]

    def hull(phi, off):
        u = Vector((0, math.cos(phi), math.sin(phi)))
        best = max(circles, key=lambda c: c[0].dot(u) + c[1])
        return best[0] + u * (best[1] + off)

    off = R_TW * 0.85                      # pulled tight: slightly bedded into the bark
    wraps = []
    turns = 3
    nstep = 360 * turns
    x0, x1 = -0.0026, 0.0026
    for k in range(nstep + 1):
        f = k / nstep
        phi = math.pi / 2 - 2 * math.pi * turns * f + 0.18
        p = hull(phi, off)
        p.x = x0 + (x1 - x0) * f
        wraps.append(p)
    top_z = zb + math.sqrt(3) * Rp + Rp + off
    knot = Vector((0.0, 0.0006, top_z + R_TW * 1.6))
    path = [knot + Vector((-0.0035, 0.0005, 0.0))] + wraps[4:-4] + [knot + Vector((0.0035, -0.0005, 0.0))]
    tbm = bmesh.new(); uvl = tbm.loops.layers.uv.new("UVMap")
    twine_sweep(tbm, uvl, resample(catmull(path, 3), 0.0007), R_TW)

    # bow: two loops lying along the quills, two tails draping over the front
    for sgn in (-1, 1):
        lp = []
        Lb, Wb = rng.uniform(0.019, 0.023), 0.0075
        for j in range(49):
            a = 2 * math.pi * j / 48
            along = Lb * (1 - math.cos(a)) / 2
            across = Wb / 2 * math.sin(a) * (0.5 + 0.5 * (1 - math.cos(a)) / 2)
            lift = 0.0016 * math.sin(a / 2) ** 2 * (1 - (1 - math.cos(a)) / 2 * 0.6)
            lp.append(knot + Vector((sgn * (0.0015 + along), across * sgn, lift - 0.0006 * (1 - math.cos(a)) / 2)))
        twine_sweep(tbm, uvl, resample(catmull(lp, 3), 0.0007), R_TW)
        # tail: from the knot over the top-front quill and down its front face
        ctrl = [knot + Vector((sgn * 0.002, -0.0015, -0.0002))]
        for k in range(1, 9):
            f = k / 8
            phi = math.pi / 2 + 0.25 + f * 1.55
            q = hull(phi, off + R_TW * 1.05)
            q.x = sgn * (0.004 + 0.010 * f)
            ctrl.append(q)
        twine_sweep(tbm, uvl, resample(catmull(ctrl, 4), 0.0007), R_TW)
    # knot: a short tight wrap round the bow centre
    kp = []
    for j in range(41):
        a = 2 * math.pi * 1.6 * j / 40
        kp.append(knot + Vector((0.0009 * (j / 40 - 0.5) * 2, 0.0018 * math.cos(a), 0.0013 * math.sin(a))))
    twine_sweep(tbm, uvl, resample(catmull(kp, 3), 0.0006), R_TW * 0.95)
    to = xk.from_bmesh("BakersTwine", tbm, smooth=False)
    to.data.materials.append(twine_m)

    # ---- star anise tucked on the knot ----
    sa = star_anise(rng)
    me = _mesh(sa)
    ao = xk.link(__import__("bpy").data.objects.new("StarAnise", me))
    for m in (an_out, an_in, an_seed): ao.data.materials.append(m)
    ao.location = (0.0, 0.0, knot.z + R_TW * 1.3 + 0.0034)
    ao.rotation_euler = (math.radians(rng.uniform(4, 8)), math.radians(rng.uniform(-6, 6)), math.radians(rng.uniform(0, 45)))

    # rest on Z=0, centre X/Y
    import bpy
    bpy.context.view_layer.update()
    objs = (qo, to, ao)
    vs = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    mnz = min(v.z for v in vs)
    cx = (min(v.x for v in vs) + max(v.x for v in vs)) / 2
    cy = (min(v.y for v in vs) + max(v.y for v in vs)) / 2
    for o in objs:
        o.location.x -= cx; o.location.y -= cy; o.location.z -= mnz
