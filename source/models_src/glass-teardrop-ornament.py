"""Mouth-blown glass teardrop ornament with a hand-painted indent ("reflector").
Reference: vintage West-German / Poland mercury-glass teardrop indents, 4.5-5 in (115-127 mm) tall with cap,
~60 mm wide; one deep concave dish pushed into the side while the glass is hot, silvered inside, the dish
painted with radiating coloured rays and concentric rings, crimped metal cap and wire loop."""
import math, bmesh
import numpy as np
import xk

META = dict(name="Glass Teardrop Indent Ornament", category="Tree Ornaments",
            real_size="~123 mm tall incl. cap and loop (glass 113 mm), 60 mm max diameter",
            description="Mouth-blown, silvered teardrop pointing down, lacquered turquoise, with a deep concave reflector "
                        "indent painted with pink/white/gold rays and rings, crimped fluted cap and spring-wire hanger.",
            reference="Vintage West-German teardrop reflector-indent glass ornaments (4.5-5 in) sold as 'Träne Reflektor Einzug'")

# (z, r): pointed tip at the bottom -> wide shoulder -> neck
CTRL = [(0.000, 0.0006), (0.004, 0.0016), (0.012, 0.0040), (0.025, 0.0092), (0.040, 0.0165), (0.055, 0.0235),
        (0.068, 0.0282), (0.078, 0.0300), (0.086, 0.0296), (0.094, 0.0270), (0.101, 0.0222), (0.106, 0.0160),
        (0.109, 0.0105), (0.1105, 0.0072), (0.113, 0.0066)]
ZI, RI, DEPTH = 0.071, 0.0215, 0.018      # indent centre height, radius on the surface, depth


def profile(n):
    c = np.array(CTRL)
    zs = np.linspace(0, c[-1, 0], n)
    r = np.interp(zs, c[:, 0], c[:, 1])
    k = np.exp(-0.5 * (np.arange(-5, 6) / 2.2) ** 2); k /= k.sum()
    rs = np.convolve(np.pad(r, 5, mode="edge"), k, mode="valid"); rs[0] = 0.0006; rs[-1] = 0.0066
    return zs, rs


def reflector_texture(N=1024):
    """Painted dish, image spans 2*RI x 2*RI centred on the indent axis."""
    u = (np.arange(N) + 0.5) / N * 2 - 1
    X, Y = np.meshgrid(u, u)
    rr = np.hypot(X, Y); th = np.arctan2(Y, X)
    pink = np.array([0.90, 0.36, 0.55]); white = np.array([0.96, 0.95, 0.92]); gold = np.array([0.93, 0.72, 0.32])
    teal = np.array([0.10, 0.55, 0.58]); silver = np.array([0.88, 0.88, 0.86])
    ray = (np.floor((th + math.pi) / (2 * math.pi) * 16) % 2).astype(bool)
    col = np.where(ray[..., None], pink, white)
    col = np.where((rr < 0.30)[..., None], gold, col)                      # gold centre
    col = np.where(((rr > 0.30) & (rr < 0.36))[..., None], teal, col)        # thin ring
    col = np.where(((rr > 0.62) & (rr < 0.67))[..., None], gold, col)        # mid ring
    col = np.where((rr > 0.93)[..., None], silver, col)                      # silvered rim lip
    rng = np.random.default_rng(5)
    spark = (rng.random((N, N)) > 0.988)[..., None]                          # mica / glitter fleck
    col = np.where(spark, np.minimum(col + 0.25, 1), col)
    img = np.ones((N, N, 4), np.float32); img[..., :3] = col
    return img


def build():
    body = xk.mat("Turquoise lacquer over silver", (0.03, 0.30, 0.34), rough=0.1, metal=0.55, coat=1.0)
    dish = xk.image_mat("Painted reflector", reflector_texture(), rough=0.14, metal=0.5, coat=1.0)
    capm = xk.mat("Cap silver", (0.82, 0.80, 0.74), rough=0.3, metal=1.0)

    nz, nseg = 220, 144
    zs, rs = profile(nz)
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    tip = bm.verts.new((0, 0, 0))
    rings = []
    for j in range(1, nz):
        ring = []
        for i in range(nseg):
            a = 2 * math.pi * i / nseg
            ring.append(bm.verts.new((rs[j] * math.cos(a), rs[j] * math.sin(a), zs[j])))
        rings.append(ring)
    for i in range(nseg):
        bm.faces.new((tip, rings[0][i], rings[0][(i + 1) % nseg]))
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(nseg):
            bm.faces.new((r0[i], r0[(i + 1) % nseg], r1[(i + 1) % nseg], r1[i]))
    bm.faces.new(rings[-1])
    # push the indent in along +Y from the -Y side (dish blends smoothly into the surface)
    for v in bm.verts:
        if v.co.y >= 0: continue
        s = math.hypot(v.co.x, v.co.z - ZI)
        if s < RI * 1.12:
            q = min(1.0, s / (RI * 1.12))
            push = DEPTH * (1 - q * q) ** 2
            v.co.y = min(v.co.y + push, -0.0015)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        c = f.calc_center_median()
        inside = c.y < 0 and math.hypot(c.x, c.z - ZI) < RI * 0.98
        f.material_index = 1 if inside else 0
        for lp in f.loops:
            p = lp.vert.co
            lp[uvl].uv = ((p.x / RI + 1) / 2, (-(p.z - ZI) / RI + 1) / 2)
    from mathutils import Matrix
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(38), 3, 'Z'))  # indent toward viewer
    o = xk.from_bmesh("Teardrop glass", bm)
    o.data.materials.append(body); o.data.materials.append(dish)

    # crimped fluted cap + rim + spring-wire loop
    z0 = zs[-1] - 0.0045
    cap = xk.lathe("Cap", [(0.0074, z0), (0.0072, z0 + 0.0058), (0.0064, z0 + 0.0085), (0.0026, z0 + 0.0098), (0, z0 + 0.0098)], capm, segments=96)
    for v in cap.data.vertices:
        a = math.atan2(v.co.y, v.co.x); r = math.hypot(v.co.x, v.co.y)
        if r > 0.0035:
            k = 1 + 0.07 * max(0, math.cos(a * 12)) * max(0.0, 1 - (v.co.z - z0) / 0.0085)
            v.co.x *= k; v.co.y *= k
    xk.lathe("Cap rim", [(0.0068, z0), (0.0077, z0), (0.0077, z0 + 0.0005), (0.0068, z0 + 0.0005)], capm, segments=96)
    zt = z0 + 0.0098
    xk.tube("Cap loop", [(-0.0022, 0, zt - 0.0014), (-0.0029, 0, zt + 0.0028), (0, 0, zt + 0.0062),
                         (0.0029, 0, zt + 0.0028), (0.0022, 0, zt - 0.0014)], 0.0005, capm)
