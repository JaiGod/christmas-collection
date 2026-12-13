"""Pair of Nordic (Selbu-style) stranded-colourwork mittens lying flat, palm down.
Hand: lofted flattened tube with the classic pointed-round mitten top decrease; back of hand carries two
eight-petal Selbu stars and peerie bands, palm carries 'lice' dots, side seams show a checker ladder.
Cuff: k2p2 ribbing modelled as real ribs. Thumb: gusset-flared tube in lice pattern.
Texture is rendered stitch-by-stitch (knit 'V's / purl bumps) at ~8 st x 8.5 rows per inch."""
import math, bmesh
import numpy as np
from mathutils import Vector
import xk

META = dict(name="Nordic Knit Mittens", category="Winter Wear",
            real_size="each mitten ~0.27 m long x 0.105 m wide (0.145 m incl. thumb) x 0.025 m thick, adult medium",
            description="Pair of red-and-cream stranded-colourwork wool mittens with eight-petal Selbu stars, "
                        "peerie bands, lice-pattern palms and thumbs, side checker ladders and k2p2 ribbed cuffs.",
            reference="Traditional Selbu / Norwegian stranded mittens (adult M: 8 in hand circumference, "
                      "7.5 in hand length, 2.75 in cuff; fingering wool at 8 sts/in)")

RED = np.array([0.30, 0.012, 0.018])
CREAM = np.array([0.80, 0.74, 0.60])
RNG = np.random.default_rng(3)

# ---------------------------------------------------------------- charts
def selbu_star(size=15):
    c = size // 2
    g = np.zeros((size, size), bool)
    for i in range(size):
        for j in range(size):
            dx, dy = abs(j - c), abs(i - c)
            a, b = min(dx, dy), max(dx, dy)
            if 1 <= a <= 3 and 1 <= b - a <= 4: g[i, j] = True
    g[c, c] = True
    return g

def hand_chart(W=64, R=68):
    ch = np.zeros((R, W), bool)               # True = cream
    # palm (cols 33..63): lice dots
    for r in range(R):
        for c in range(33, 64):
            if r % 4 == 1 and (c + (r // 4) * 2) % 4 == 0: ch[r, c] = True
    # back (cols 1..31): peerie bands + two stars + lice
    def band(r0):
        for c in range(1, 32):
            ch[r0, c] = (c % 2 == 0)
            ch[r0 + 1, c] = (c % 2 == 1)
    for r in range(R):
        for c in range(1, 32):
            if r % 4 == 1 and (c + (r // 4) * 2) % 4 == 2: ch[r, c] = True
    for r in range(2, 7):                      # clear area for bottom border
        ch[r, 1:32] = False
    for r in (2, 3):                           # small diamond border
        pass
    for c in range(1, 32):
        k = (c - 1) % 6
        ch[2, c] = k == 2
        ch[3, c] = k in (1, 2, 3)
        ch[4, c] = k in (0, 1, 2, 3, 4)
        ch[5, c] = k in (1, 2, 3)
        ch[6, c] = k == 2
    star = selbu_star(15)
    for r0 in (10, 35):
        ch[r0 - 1:r0 + 16, 1:32] = False
        ch[r0:r0 + 15, 9:24] = star
        # framing dots either side of the star
        for r in range(r0 + 2, r0 + 13, 4):
            ch[r, 3] = ch[r, 29] = True
            ch[r + 2, 5] = ch[r + 2, 27] = True
    for r0 in (27, 52):
        ch[r0 - 1:r0 + 4, 1:32] = False
        band(r0); ch[r0 + 2, 1:32] = False
    # side ladders (cols 0 and 32): 1x1 checker
    for r in range(R):
        ch[r, 0] = ch[r, 32] = (r % 2 == 0)
    # top decrease zone: lice all round
    return ch

def stitch_image(chart, px=12, purl_cols=None, colors=(RED, CREAM)):
    """Render a chart (rows x cols, bool) to RGBA with knit V stitches (purl bumps on purl columns)."""
    R, W = chart.shape
    v, u = np.mgrid[0:px, 0:px] / px + 0.5 / px          # cell-local coords
    # knit V: two legs from top corners to bottom centre
    dl = np.abs((u - 0.5) + (v - 1.0) * 0.45) - 0.21  # signed distance-ish to leg centre
    left = np.exp(-(((u - 0.27) - (v - 0.5) * 0.42) / 0.17) ** 2)
    right = np.exp(-(((u - 0.73) + (v - 0.5) * 0.42) / 0.17) ** 2)
    knit = 0.55 + 0.45 * np.clip(left + right, 0, 1) * (0.75 + 0.25 * np.sin(np.pi * v))
    purl = 0.50 + 0.50 * np.exp(-((v - 0.5) / 0.22) ** 2) * (0.7 + 0.3 * np.cos((u - 0.5) * np.pi))
    img = np.zeros((R * px, W * px, 3), np.float32)
    for r in range(R):
        for c in range(W):
            col = colors[1] if chart[r, c] else colors[0]
            sh = purl if (purl_cols is not None and purl_cols[c]) else knit
            jitter = 1 + (RNG.random() - 0.5) * 0.08
            img[r * px:(r + 1) * px, c * px:(c + 1) * px] = col[None, None, :] * (sh * jitter)[..., None]
    fuzz = 1 + (RNG.random(img.shape[:2]) - 0.5) * 0.10
    img *= fuzz[..., None]
    out = np.ones((img.shape[0], img.shape[1], 4), np.float32); out[..., :3] = np.clip(img, 0, 1)
    return out

def wool(name, rgba):
    m = xk.image_mat(name, rgba, rough=0.95)
    b = m.node_tree.nodes.get("Principled BSDF")
    try: b.inputs["Sheen Weight"].default_value = 0.15; b.inputs["Sheen Roughness"].default_value = 0.5
    except Exception: pass
    return m

# ---------------------------------------------------------------- lofting
def ring_pts(a, b, N, p=2.6, flat=0.72, rib=0.0, nrib=0):
    pts = []
    for i in range(N):
        t = 2 * math.pi * i / N
        c, s = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(c) ** (2 / p), c)
        z = b * math.copysign(abs(s) ** (2 / p), s)
        if z < 0: z *= flat
        if nrib:
            k = 1 + rib * (1.0 if math.cos(nrib * t) > 0 else -0.4) * min(1.0, abs(math.cos(nrib * t)) * 3)
            x *= k; z = z * k if abs(z) > 1e-6 else z
        pts.append((x, z))
    return pts

def loft(name, sections, N, m, mirror, uv_v, close_end=True, apex=None):
    """sections: list of (centre Vector, axis-x Vector (width dir), axis-z Vector, list of (x,z) N pts, v coord)."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("UVMap")
    rings = []
    for (c, ex, ez, pts, v) in sections:
        rings.append(([bm.verts.new(c + ex * (x * mirror) + ez * z) for x, z in pts], v))
    def setuv(f, uvs):
        for l, uv in zip(f.loops, uvs): l[uvl].uv = uv
    for (ra, va), (rb, vb) in zip(rings, rings[1:]):
        for k in range(N):
            k1 = (k + 1) % N
            u0, u1 = k / N, (k + 1) / N
            f = bm.faces.new((ra[k], ra[k1], rb[k1], rb[k]))
            setuv(f, [(u0, va), (u1, va), (u1, vb), (u0, vb)])
    if apex is not None:
        rl, vl = rings[-1]
        av = bm.verts.new(apex)
        for k in range(N):
            k1 = (k + 1) % N
            f = bm.faces.new((rl[k], rl[k1], av))
            setuv(f, [(k / N, vl), ((k + 1) / N, vl), ((k + 0.5) / N, vl + 0.01)])
    if mirror < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return xk.from_bmesh(name, bm, m, smooth=True)

# ---------------------------------------------------------------- one mitten
def build_mitten(tag, mirror, mats):
    hand_m, cuff_m, thumb_m, lining_m = mats
    objs = []
    N = 128
    # --- hand: y 0 (top of cuff) .. 0.200 (tip)
    L = 0.200; Bh = 0.0155
    def a_of(y):
        if y < 0.020: return 0.047 + 0.005 * math.sin(y / 0.020 * math.pi / 2)
        if y < 0.135: return 0.052
        t = (y - 0.135) / (L - 0.135)
        return 0.052 * max(0.0, 1 - t ** 2.3) ** 0.5
    def b_of(y):
        base = 0.0125 + 0.003 * min(1.0, y / 0.04)
        if y < 0.135: return base
        t = (y - 0.135) / (L - 0.135)
        return max(0.002, base * (max(0.0, 1 - t ** 3.0) ** 0.5))
    ys = list(np.linspace(-0.004, 0.135, 36)) + list(0.135 + (L - 0.135) * np.sin(np.linspace(0, 1, 22)[1:-1] * math.pi / 2))
    secs = []
    for y in ys:
        a, b = a_of(y), b_of(y)
        secs.append((Vector((0, y, 0.72 * b)), Vector((1, 0, 0)), Vector((0, 0, 1)),
                     ring_pts(a, b, N), max(0.0, y) / L))
    apex = Vector((0, L, 0.72 * 0.002))
    objs.append(loft(f"Hand{tag}", secs, N, hand_m, mirror, None, apex=apex))

    # --- cuff: k2p2 rib, y -0.070 .. +0.004, open at the wrist with a visible inner wall
    secs = []
    for y in np.linspace(-0.070, 0.004, 14):
        a, b = 0.0468, 0.0118
        secs.append((Vector((0, y, 0.72 * b)), Vector((1, 0, 0)), Vector((0, 0, 1)),
                     ring_pts(a, b, N, rib=0.035, nrib=16), (y + 0.070) / 0.074))
    cuff = loft(f"Cuff{tag}", secs, N, cuff_m, mirror, None)
    sd = cuff.modifiers.new("Wall", 'SOLIDIFY'); sd.thickness = 0.0032; sd.offset = -1
    sd.material_offset = 1; cuff.data.materials.append(lining_m)
    objs.append(cuff)
    # cast-on edge roll: slightly fuller rim at the wrist
    rim = [Vector((x * mirror, -0.0698, 0.72 * 0.0118 + z)) for x, z in ring_pts(0.0474, 0.0122, 64)]
    objs.append(xk.tube(f"CastOn{tag}", rim + [rim[0]], 0.0019, cuff_m, res=1, bevel_res=2))

    # --- thumb: curved axis from inside the palm out past the hand edge (thumb points toward the tip)
    ctrl = [Vector((0.026, 0.008, 0)), Vector((0.049, 0.040, 0)), Vector((0.066, 0.071, 0)),
            Vector((0.075, 0.100, 0)), Vector((0.078, 0.116, 0))]
    from_s = lambda s: _bez(ctrl, s)
    secs = []; Nt = 64
    ss = np.linspace(0, 1, 26)
    for s in ss[:-1]:
        c = from_s(s); t = (from_s(min(1, s + 0.01)) - from_s(max(0, s - 0.01))).normalized()
        ex = Vector((t.y, -t.x, 0))
        tip = max(0.0, (s - 0.78) / 0.22)
        a = (0.0245 - 0.0095 * min(1, s / 0.5)) * max(0.0, 1 - tip ** 2.2) ** 0.5
        b = (0.0105 - 0.0012 * min(1, s / 0.45)) * max(0.0, 1 - tip ** 3) ** 0.5
        a, b = max(a, 0.0015), max(b, 0.0015)
        c = Vector((c.x * mirror, c.y, 0.72 * b))
        secs.append((c, Vector((ex.x * mirror, ex.y, 0)), Vector((0, 0, 1)), ring_pts(a, b, Nt), s))
    end = from_s(1.0)
    objs.append(loft(f"Thumb{tag}", secs, Nt, thumb_m, 1, None, apex=Vector((end.x * mirror, end.y, 0.72 * 0.0015))))
    return objs

def _bez(ctrl, s):
    # Catmull-Rom through control points, s in 0..1
    n = len(ctrl) - 1
    f = min(n - 1e-6, s * n); i = int(f); t = f - i
    P = [ctrl[0] * 2 - ctrl[1]] + ctrl + [ctrl[-1] * 2 - ctrl[-2]]
    p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)

# ---------------------------------------------------------------- build
def build():
    import bpy
    hand_img = stitch_image(hand_chart(64, 68), px=12)
    # cuff: 64 sts k2p2, 24 rows, two cream stripes
    cuff_chart = np.zeros((24, 64), bool); cuff_chart[[7, 8, 14, 15], :] = True
    purl_cols = np.array([(c % 4) >= 2 for c in range(64)])
    cuff_img = stitch_image(cuff_chart, px=12, purl_cols=purl_cols)
    th_chart = np.zeros((26, 32), bool)
    for r in range(26):
        for c in range(32):
            if r % 4 == 1 and (c + (r // 4) * 2) % 4 == 0: th_chart[r, c] = True
        th_chart[r, 0] = th_chart[r, 16] = (r % 2 == 0)
    thumb_img = stitch_image(th_chart, px=12)
    mats = (wool("Mitten hand colourwork", hand_img), wool("Mitten cuff rib", cuff_img),
            wool("Mitten thumb", thumb_img), xk.mat("Mitten inside (floats)", (0.30, 0.03, 0.03), rough=0.95, sheen=0.15))
    layout = (("R", -1, (0.098, 0.018, 0.0), math.radians(-9)),   # right mitten, palm down: thumb on -x
              ("L", 1, (-0.098, -0.022, 0.0), math.radians(7)))   # left mitten: thumb on +x
    for tag, mirror, loc, rz in layout:
        objs = build_mitten(tag, mirror, mats)
        root = xk.link(bpy.data.objects.new(f"Mitten{tag}", None))
        for o in objs: o.parent = root
        root.location = loc; root.rotation_euler = (0, 0, rz)
