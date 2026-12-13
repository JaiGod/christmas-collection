"""Round printed cookie tin (no brand), lid off and leaning against it, packed with Linzer sandwich cookies.
Reference: round biscuit tins of the Danish-butter-cookie type are ~210 mm across and 60-80 mm tall: drawn
tinplate body with a double-seamed base bead, a stepped neck with a rolled top bead that the lid's skirt
slides over, printed lithographed outside and gold-lacquered inside. Linzer cookies (Linzer Augen): two
fluted 55-60 mm almond shortbread rounds ~4 mm thick sandwiched with raspberry jam; the top one has a cut-out
window (circle, heart or star) and is dusted with icing sugar before assembly, so the jam window stays glossy."""
import math, random
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy import ndimage
import xk

META = dict(name="Linzer Cookies in a Tin", category="Christmas Food",
            real_size="Tin 210 mm dia (213 mm at base seam) x 60 mm; lid 211 mm dia x 17.5 mm; cookies 58 mm dia x 10 mm; overall 207 mm tall with the lid leaning",
            description="Round lithographed cookie tin with seamed base, stepped neck, rolled bead and gold-lacquered "
                        "interior, its lid leaning against the back. Inside, four stacked layers of Linzer sandwich "
                        "cookies with fluted edges, icing-sugar-dusted tops and glossy raspberry jam showing through "
                        "circle, heart and star windows; two more cookies sit beside the tin.",
            reference="Generic Danish-style 210 mm round biscuit tin; Austrian Linzer Augen sandwich cookies")

random.seed(9)
rng = np.random.default_rng(9)

T = 0.0003          # tinplate thickness
RO = 0.1050         # body outer radius
RN = 0.1025         # neck outer radius
H = 0.060           # body height incl. bead
ZPAN = 0.0021       # top of the recessed base panel (inside floor)
RL = 0.1052         # lid skirt inner radius
CR = 0.029          # cookie radius (58 mm)
CT = 0.0042         # single cookie thickness
JT = 0.0012         # jam layer


def fbm(h, w, scales, amps, seed=0):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = r.standard_normal((s, max(2, s * w // h + 1))).astype(np.float32)
        out += a * ndimage.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3, mode='grid-wrap')[:h, :w]
    out -= out.min(); out /= out.max(); return out


def rgba(col):
    h, w = col.shape[:2]
    return np.concatenate([np.clip(col, 0, 1), np.ones((h, w, 1))], 2).astype(np.float32)


# ---------------------------------------------------------------- print textures
RED = np.array([0.60, 0.06, 0.08]); GOLD = np.array([0.88, 0.70, 0.32]); WHITE = np.array([0.95, 0.94, 0.90])
GREEN = np.array([0.08, 0.30, 0.18])

def snowflake(mask_px, X, Y, cx, cy, s, w):
    """draw a 6-arm snowflake (arms + side branches) into a boolean array, using metric coords X, Y."""
    sel = (np.abs(X - cx) < s * 1.1) & (np.abs(Y - cy) < s * 1.1)
    if not sel.any(): return
    x, y = X[sel] - cx, Y[sel] - cy
    hit = np.zeros(x.shape, bool)
    def seg(ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        return np.hypot(x - ax - t * dx, y - ay - t * dy) < w
    for k in range(6):
        a = math.pi / 3 * k + math.pi / 2
        ex, ey = s * math.cos(a), s * math.sin(a)
        hit |= seg(0, 0, ex, ey)
        for f, L in ((0.45, 0.32), (0.72, 0.22)):
            px, py = ex * f, ey * f
            for side in (-1, 1):
                b = a + side * math.radians(55)
                hit |= seg(px, py, px + s * L * math.cos(b), py + s * L * math.sin(b))
    hit |= np.hypot(x, y) < w * 1.8
    mask_px[sel] |= hit


def body_texture():
    Hh, W = 256, 2048
    circ = 2 * math.pi * RO
    xs = (np.arange(W) + 0.5) / W * circ
    zs = (np.arange(Hh) + 0.5) / Hh * H
    X, Z = np.meshgrid(xs, zs)
    n = fbm(Hh, W, (6, 24), (1, .5), seed=3)
    col = RED * (0.92 + 0.12 * n[..., None])
    zmm = Z * 1000
    # bottom and top printed borders (gold lines with a green band) - the body print stops below the neck
    for lo, hi, c in ((4.5, 7.5, GOLD), (7.5, 10.5, GREEN), (10.5, 11.5, GOLD),
                      (35.5, 36.5, GOLD), (36.5, 39.5, GREEN), (39.5, 44.5, GOLD)):
        col[(zmm >= lo) & (zmm < hi)] = c
    # dotted line in the green bands
    for zc in (9.0, 38.0):
        per = 0.006
        d = np.hypot((X % per) - per / 2, (Z - zc / 1000))
        col[d < 0.0008] = WHITE
    # snowflakes in two staggered rows
    m = np.zeros(X.shape, bool)
    nflk = 22
    for i in range(nflk):
        x = (i + 0.5) * circ / nflk
        snowflake(m, X, Z, x, 0.0205, 0.0072, 0.00050)
        snowflake(m, X, Z, x + circ / nflk / 2, 0.0285, 0.0045, 0.00040)
    col[m] = WHITE
    # small scattered dots (falling snow)
    rr = np.random.default_rng(4)
    for _ in range(260):
        x, z = rr.uniform(0, circ), rr.uniform(0.013, 0.034)
        col[np.hypot(X - x, Z - z) < 0.0007] = WHITE
    return xk.image_mat("Tin body print", rgba(col), rough=0.28, coat=0.6)


def lid_texture():
    N = 1024
    E = 0.106
    xs = (np.arange(N) + 0.5) / N * 2 * E - E
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y)
    n = fbm(N, N, (6, 24), (1, .5), seed=5)
    col = RED * (0.92 + 0.12 * n[..., None])
    for lo, hi, c in ((0.0975, 0.106, GOLD), (0.0905, 0.0975, GREEN), (0.0895, 0.0905, GOLD), (0.052, 0.0535, GOLD)):
        col[(R >= lo) & (R < hi)] = c
    th = np.arctan2(Y, X)
    dots = (np.abs(R - 0.094) < 0.0009) & (np.cos(th * 72) > 0.6)
    col[dots] = WHITE
    m = np.zeros(X.shape, bool)
    snowflake(m, X, Y, 0, 0, 0.040, 0.0016)               # large centre snowflake
    for k in range(12):                                     # ring of small snowflakes
        a = 2 * math.pi * k / 12
        s = 0.0095 if k % 2 == 0 else 0.0062
        snowflake(m, X, Y, 0.071 * math.cos(a), 0.071 * math.sin(a), s, 0.0006)
    col[m] = WHITE
    return xk.image_mat("Tin lid print", rgba(col), rough=0.28, coat=0.6)


def cookie_textures():
    """(dusted top, plain dough) - planar, 0.12 m square so each cookie can take a different patch."""
    N = 768
    n = fbm(N, N, (8, 40, 160), (1, .6, .5), seed=21)
    dough = np.array([0.90, 0.72, 0.44]); toasted = np.array([0.78, 0.55, 0.28])
    t = np.clip(n * 1.2 - 0.25, 0, 1)[..., None]
    base = dough * (1 - t * 0.6) + toasted * (t * 0.6)
    nut = ndimage.gaussian_filter((rng.random((N, N)) > 0.985).astype(np.float32), 0.7)
    base *= (1 - np.clip(nut * 2.5, 0, 0.35))[..., None]              # ground almond / hazelnut flecks
    plain = base.copy()
    veil = fbm(N, N, (6, 24), (1, .5), seed=22)
    grains = ndimage.gaussian_filter((rng.random((N, N)) < 0.55).astype(np.float32), 0.6)
    w = np.clip(0.62 + 0.3 * veil + 0.15 * grains, 0, 0.97)[..., None]
    dusted = base * (1 - w) + np.array([0.98, 0.97, 0.95]) * w
    return (xk.image_mat("Linzer top, icing sugar", rgba(dusted), rough=0.92),
            xk.image_mat("Linzer dough", rgba(plain), rough=0.8))


# ---------------------------------------------------------------- tin
def lathe_parts(name, prof, mats, seg=160, uvmode=None):
    """prof: list of (r, z, mat_index_of_segment_to_next). uvmode(mi) -> 'cyl' | 'top'."""
    clean = [prof[0]]
    for p in prof[1:]:
        if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-6: clean.append(p)
        else: clean[-1] = (clean[-1][0], clean[-1][1], p[2])
    prof = clean
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    for (r, z, _) in prof:
        if r < 1e-7: rings.append([bm.verts.new((0, 0, z))] * seg); continue
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z)) for i in range(seg)])
    for k in range(len(prof) - 1):
        a, b = rings[k], rings[k + 1]
        mi = prof[k][2]
        for i in range(seg):
            vs = []
            for v in (a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]):
                if v not in vs: vs.append(v)
            if len(vs) < 3: continue
            f = bm.faces.new(vs); f.material_index = mi
            mode = uvmode(mi) if uvmode else 'cyl'
            for lp, (ii, kk) in zip(f.loops, [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)][:len(vs)]):
                co = lp.vert.co
                if mode == 'top': lp[uvl].uv = (co.x / 0.212 + 0.5, co.y / 0.212 + 0.5)
                else: lp[uvl].uv = (ii / seg, co.z / H)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-8)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    for m in mats: o.data.materials.append(m)
    return o


def arc(cx, cz, r, a0, a1, n, mi):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cz + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)), mi) for i in range(n + 1)]


def build_tin(m_print, m_gold):
    P, G = 0, 1
    zs, zn = 0.0440, 0.0462            # shoulder start / neck start
    prof = [(0.0, 0.0016, G), (0.0985, 0.0016, G)]
    prof += arc(0.0985, 0.0036, 0.002, -90, -35, 3, G)              # base panel rises to the seam
    prof += [(0.1032, 0.0, G), (0.1048, 0.0, G)]
    prof += arc(0.1048, 0.0016, 0.0016, -90, 0, 4, G)                 # double-seam bead
    prof += [(0.1064, 0.0030, G)]
    prof += arc(0.1050, 0.0030, 0.0014, 0, 60, 3, P)
    prof += [(RO, 0.0055, P), (RO, zs, G)]
    prof += arc(RO - 0.0025, zs, 0.0025, 0, 60, 4, G)                 # shoulder rolls in to the neck
    prof += [(RN, zn, G), (RN, H - 0.0024, G)]
    prof += arc(RN + 0.0002, H - 0.0012, 0.0012, -90, 180, 10, G)    # rolled top bead
    ri = RN - T
    prof += [(ri, H - 0.0024, G), (ri, zn, G), (RO - T - 0.002, zs + 0.0012, G), (RO - T, zs, G),
             (RO - T, 0.0055, G), (RO - T - 0.0012, 0.0035, G), (0.1000, ZPAN, G), (0.0, ZPAN, G)]
    return lathe_parts("Cookie tin", prof, [m_print, m_gold], seg=180, uvmode=lambda mi: 'cyl')


def build_lid(m_print, m_gold):
    """lid in local coords: open side down at z=0, top panel at z~0.0165-0.0175."""
    P, G, TP = 0, 1, 2
    hs = 0.0150
    prof = [(0.0, 0.0175, TP), (0.0880, 0.0175, TP)]
    prof += arc(0.0880, 0.0165, 0.001, 90, 0, 3, TP)                 # embossed panel step
    prof += [(0.0890, 0.0165, TP), (RL + T - 0.0022, 0.0165, TP)]
    prof += arc(RL + T - 0.0022, 0.0143, 0.0022, 90, 0, 4, P)        # rounded top corner
    prof += [(RL + T, 0.0015, P)]
    prof += arc(RL + T - 0.0010, 0.0010, 0.0010, 0, -180, 8, G)       # curled-in skirt edge
    prof += [(RL - 0.0010, 0.0024, G), (RL, 0.0030, G), (RL, 0.0143, G)]
    prof += arc(RL - 0.0022, 0.0143, 0.0022, 0, 90, 4, G)
    prof += [(0.0890, 0.0162, G), (0.0880, 0.0172, G), (0.0, 0.0172, G)]
    mats = [m_print, m_gold, None]
    o = lathe_parts("Tin lid", prof, [m_print, m_gold], seg=180, uvmode=lambda mi: 'top' if mi == 2 else 'cyl')
    return o


# ---------------------------------------------------------------- cookies
def scallop_r(th):
    """fluted Linzer cutter outline: 12 rounded scallops."""
    return CR * (1 - 0.045 * (1 - abs(math.cos(6 * th))) ** 1.5)

def window_poly(kind):
    if kind == 'circle':
        return [(0.0095 * math.cos(2 * math.pi * i / 48), 0.0095 * math.sin(2 * math.pi * i / 48)) for i in range(48)]
    if kind == 'heart':
        pts = []
        for i in range(64):
            t = 2 * math.pi * i / 64
            x = 16 * math.sin(t) ** 3
            y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            pts.append((x * 0.00062, (y + 2.0) * 0.00062))
        return pts
    pts = []                                                   # 5-point star
    for i in range(10):
        a = math.pi / 2 + math.pi * i / 5
        r = 0.0115 if i % 2 == 0 else 0.0052
        pts.append((r * math.cos(a), r * math.sin(a)))
    return pts

def ray_r(poly, th):
    """distance from origin to the polygon edge along direction th (largest hit)."""
    dx, dy = math.cos(th), math.sin(th); best = 0.0
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-12: continue
        t = (x1 * ey - y1 * ex) / den
        u = (x1 * dy - y1 * dx) / den
        if t > 0 and -1e-9 <= u <= 1 + 1e-9: best = max(best, t)
    return best

SEG = 60

def cookie_disc(bm, uvl, z0, window, mat_top, mat_side, off):
    """one shortbread round with rounded edges, optional window. Faces get material + planar/cyl UV."""
    ths = [2 * math.pi * i / SEG for i in range(SEG)]
    ro = [scallop_r(t) for t in ths]
    rw = [ray_r(window, t) for t in ths] if window else None
    edge = [(-0.0007, 0.0), (-0.0001, 0.0005), (0.0, 0.0010), (0.0, CT - 0.0012), (-0.0002, CT - 0.0004), (-0.0009, CT)]
    def ring(rs, d, z, sgn=1):
        return [bm.verts.new(((r + sgn * d) * math.cos(t), (r + sgn * d) * math.sin(t), z0 + z)) for r, t in zip(rs, ths)]
    outer = [ring(ro, d, z) for d, z in edge]
    if window:
        inner = [ring(rw, d, z, -1) for d, z in edge]
    def strip(a, b, mi, flip=False):
        for i in range(SEG):
            j = (i + 1) % SEG
            vs = (a[i], a[j], b[j], b[i]) if not flip else (a[i], b[i], b[j], a[j])
            f = bm.faces.new(vs); f.material_index = mi
    for a, b in zip(outer, outer[1:]): strip(a, b, mat_side)
    if window:
        for a, b in zip(inner, inner[1:]): strip(a, b, mat_side, True)
        strip(outer[-1], inner[-1], mat_top, True)                    # top face between rim and window
        strip(outer[0], inner[0], mat_side)                           # underside
    else:
        ct = bm.verts.new((0, 0, z0 + CT)); cb = bm.verts.new((0, 0, z0))
        mid_t = ring([r * 0.5 for r in ro], 0, CT); mid_b = ring([r * 0.5 for r in ro], 0, 0.0)
        strip(outer[-1], mid_t, mat_top, True); strip(outer[0], mid_b, mat_side)
        for i in range(SEG):
            j = (i + 1) % SEG
            bm.faces.new((mid_t[i], mid_t[j], ct)).material_index = mat_top
            bm.faces.new((mid_b[j], mid_b[i], cb)).material_index = mat_side


def jam_layer(bm, z0, window, mat):
    """raspberry jam spread between the rounds, bulging up into the window of the top round."""
    ths = [2 * math.pi * i / SEG for i in range(SEG)]
    rw = [ray_r(window, t) for t in ths]
    nr = 5
    rings = [[bm.verts.new((0, 0, z0 + JT + 0.0021))] * SEG]
    for k in range(1, nr + 1):
        ring = []
        for t, w in zip(ths, rw):
            ro = scallop_r(t) - 0.0009
            f = k / nr
            r = f * ro
            q = r / max(w, 1e-4)
            bulge = 0.0021 * max(0.0, 1 - q ** 4) if q < 1 else 0.0
            # jam squeezed out slightly at the rim: a soft rounded edge
            zz = z0 + JT * (1 if k < nr else 0.55) + bulge
            ring.append(bm.verts.new((r * math.cos(t), r * math.sin(t), zz)))
        rings.append(ring)
    bot = [bm.verts.new((v.co.x * 0.98, v.co.y * 0.98, z0 + 0.00005)) for v in rings[-1]]
    rings.append(bot)
    for a, b in zip(rings, rings[1:]):
        for i in range(SEG):
            j = (i + 1) % SEG
            vs = []
            for v in (a[i], a[j], b[j], b[i]):
                if v not in vs: vs.append(v)
            if len(vs) >= 3: bm.faces.new(vs).material_index = mat
    c = bm.verts.new((0, 0, z0 + 0.00005))
    for i in range(SEG):
        bm.faces.new((bot[(i + 1) % SEG], bot[i], c)).material_index = mat


def linzer(name, kind, mats, uv_off):
    """complete sandwich, base on z=0. Height = 2*CT + JT + 2 small gaps."""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    win = window_poly(kind)
    cookie_disc(bm, uvl, 0.0, None, 1, 1, uv_off)                       # base round (top hidden by jam)
    jam_layer(bm, CT + 0.00005, win, 2)
    cookie_disc(bm, uvl, CT + JT + 0.00015, win, 0, 1, uv_off)          # dusted top round with window
    S = 0.12
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            if f.material_index == 1 and abs(f.normal.z) < 0.7:
                lp[uvl].uv = (math.atan2(co.y, co.x) / (2 * math.pi) * 0.6 + uv_off[0], co.z / S + uv_off[1])
            else:
                lp[uvl].uv = (co.x / S + 0.25 + uv_off[0], co.y / S + 0.25 + uv_off[1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = xk.from_bmesh(name, bm, None)
    for m in mats: o.data.materials.append(m)
    return o

COOKIE_H = 2 * CT + JT + 0.00015


def build():
    m_print = body_texture(); m_lidp = lid_texture()
    m_gold = xk.mat("Gold lacquered tinplate", (0.80, 0.58, 0.26), rough=0.25, metal=1.0)
    m_top, m_dough = cookie_textures()
    m_jam = xk.mat("Raspberry jam", (0.30, 0.008, 0.02), rough=0.1, coat=0.6, sss=0.1)
    cmats = [m_top, m_dough, m_jam]

    build_tin(m_print, m_gold)

    # lid leaning forward against the back of the tin, printed top facing the tin
    lid = build_lid(m_lidp, m_gold)
    lid.data.materials[0] = m_print
    lid.data.materials.append(m_lidp)
    beta = math.radians(16)
    lid.data.transform(Matrix.Rotation(math.radians(90) + beta, 4, 'X'))
    dz = -min(v.co.z for v in lid.data.vertices)
    lid.data.transform(Matrix.Translation((0, 0, dz)))
    zc = H - 0.0001                                   # contact height: the rolled bead
    yl = (zc - dz + 0.0175 * math.sin(beta)) / math.cos(beta)
    y_front = -yl * math.sin(beta) - 0.0175 * math.cos(beta)
    lid.data.transform(Matrix.Translation((0, (RN + 0.0016) - y_front + 0.0004, 0)))

    # four packed layers of cookies (centre + ring of six), each cookie spun at random
    kinds = ['circle', 'heart', 'star']
    k = 0
    for layer in range(4):
        z = ZPAN + 0.0002 + layer * (COOKIE_H + 0.0002)
        pos = [(0.0, 0.0)] + [(0.0605 * math.cos(math.radians(30 + 60 * i)), 0.0605 * math.sin(math.radians(30 + 60 * i))) for i in range(6)]
        for (x, y) in pos:
            o = linzer(f"Linzer cookie {k + 1}", kinds[k % 3], cmats, (random.uniform(0, 0.5), random.uniform(0, 0.5)))
            o.data.transform(Matrix.Translation((x + random.uniform(-0.0015, 0.0015), y + random.uniform(-0.0015, 0.0015), z))
                             @ Matrix.Rotation(random.uniform(0, 6.283), 4, 'Z'))
            k += 1
    # two cookies on the table in front
    for (x, y, kind) in ((0.085, -0.125, 'heart'), (0.150, -0.075, 'star')):
        o = linzer(f"Linzer cookie {k + 1}", kind, cmats, (random.uniform(0, 0.5), random.uniform(0, 0.5)))
        o.data.transform(Matrix.Translation((x, y, 0.0)) @ Matrix.Rotation(random.uniform(-0.4, 0.4), 4, 'Z'))
        k += 1

    mn, mx = xk._bounds()
    c = (mn + mx) / 2
    for o in bpy.context.scene.objects:
        o.location.x -= c.x; o.location.y -= c.y
