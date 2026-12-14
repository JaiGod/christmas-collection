"""Square cable-knit Christmas throw pillow with a stranded Nordic star band.
Reference: 18 x 18 in (45 x 45 cm) knitted cushion covers on a feather insert (e.g. H&M Home / Pottery Barn /
Etsy hand-knit Nordic cushion covers): worsted/chunky wool ~16 sts x 21 rows per 10 cm, rope cables (C6)
separated by reverse-stockinette columns, stockinette back, mattress-stitched side seams; stuffed shape ~15 cm
thick at the centre with the classic pinched corner 'ears'."""
import math
import numpy as np
import bpy
import xk

META = dict(name="Knit Christmas Pillow", category="Cosy Home",
            real_size="45 x 45 cm cover (18 in), approx. 15 cm thick at the centre when stuffed",
            description="Stuffed square cushion in a red wool cable knit: rope cables between purl columns, a cream stranded Nordic star band with peerie borders across the middle, plain stockinette back and a rolled seam. Plump crown with the pinched corner ears a feather insert gives.",
            reference="18 x 18 in knitted cushion covers (Nordic/Fair Isle colourwork + Aran rope cables) on a 45 cm insert; gauge ~16 sts / 21 rows per 10 cm")

RED = np.array((0.36, 0.014, 0.02), np.float32)
CREAM = np.array((0.80, 0.74, 0.62), np.float32)
CELL = 12
NST, NROW = 72, 95

# ---------------------------------------------------------------- texture synthesis
def tiles():
    y, x = np.mgrid[0:CELL, 0:CELL].astype(np.float32)
    x = (x + 0.5) / CELL; y = (y + 0.5) / CELL
    def seg_d(px, py, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        return np.hypot(px - (ax + t * vx), py - (ay + t * vy))
    dl = seg_d(x, y, 0.1, -0.05, 0.48, 1.0); dr = seg_d(x, y, 0.9, -0.05, 0.52, 1.0)
    knit = np.maximum(np.exp(-(dl / 0.17) ** 2), np.exp(-(dr / 0.17) ** 2))
    purl = np.exp(-((y - 0.5) / 0.26) ** 2) * (0.7 + 0.3 * np.cos((x - 0.5) * math.pi))
    return knit, purl

STAR = ["....X....",
        "X..XXX..X",
        ".X..X..X.",
        "..X.X.X..",
        "XXXX.XXXX",
        "..X.X.X..",
        ".X..X..X.",
        "X..XXX..X",
        "....X...."]

def front_charts():
    """returns colour (0 red / 1 cream), kind (0 knit, 1 purl, 2 cable) arrays [row, st], row 0 = bottom."""
    col = np.zeros((NROW, NST), np.int8); kind = np.zeros((NROW, NST), np.int8)
    # column layout: 3 seed | (2 purl, 6 cable) repeated | ... symmetric
    layout = [1, 1, 1] + [1, 1, 2, 2, 2, 2, 2, 2] * 8 + [1, 1, 1, 1, 1]
    lay = np.array(layout[:NST])
    kind[:] = np.where(lay == 2, 2, 1)[None, :]
    # colourwork band (stockinette, cream on red) across the middle
    b0 = NROW // 2 - 10; b1 = b0 + 21
    kind[b0:b1] = 0
    cols = np.arange(NST)
    col[b0] = 1; col[b0 + 1] = (cols % 2 == 0); col[b1 - 1] = 1; col[b1 - 2] = (cols % 2 == 0)
    for k in range(3):
        col[b0 + 3 + k] = (np.abs((cols % 6) - 2.5) <= 0.5 + k)
        col[b1 - 4 - k] = (np.abs((cols % 6) - 2.5) <= 0.5 + k)
    s0 = b0 + 6
    for i in range(9):
        for j in range(NST):
            jj = (j - 1) % 12
            if jj < 9 and STAR[i][jj] == "X": col[s0 + i, j] = 1
    return col, kind, lay

def front_textures():
    knit, purl = tiles()
    col, kind, lay = front_charts()
    H, W = NROW * CELL, NST * CELL
    rgb = np.zeros((H, W, 3), np.float32); h = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(5)
    for i in range(NROW):
        for j in range(NST):
            k = kind[i, j]
            t = purl if k == 1 else knit
            c = (CREAM if col[i, j] else RED) * (0.93 + 0.12 * rng.random())
            sl = (slice(i * CELL, (i + 1) * CELL), slice(j * CELL, (j + 1) * CELL))
            rgb[sl] = (0.55 + 0.45 * t)[..., None] * c
            h[sl] = (0.35 if k != 1 else 0.0) + 0.35 * t
    # rope cables: 6-st columns, cross every 8 rows -> two strands height field
    yy = (np.arange(H) + 0.5) / CELL                 # rows (row 0 at top of array here)
    starts = [j for j in range(NST) if lay[j] == 2 and (j == 0 or lay[j - 1] != 2)]
    xs = (np.arange(W) + 0.5) / CELL
    bandmask = np.ones(H, bool)
    b0 = NROW // 2 - 10; b1 = b0 + 21
    bandmask[b0 * CELL:b1 * CELL] = False
    for s in starts:
        xl = (xs - s) / 6.0
        m = (xl >= 0) & (xl < 1)
        if not m.any(): continue
        X = xl[m][None, :]; Y = yy[:, None]
        ph = (Y % 8) / 8
        c1 = 0.5 + 0.27 * np.cos(ph * math.pi)        # strand A drifts right->left over 8 rows
        c2 = 1.0 - c1
        d1 = np.exp(-((X - c1) / 0.2) ** 2); d2 = np.exp(-((X - c2) / 0.2) ** 2)
        top = np.where((ph < 0.5), d1, d2)            # one strand passes over the other at the cross
        under = np.where((ph < 0.5), d2, d1)
        hh = np.maximum(top * 1.0, under * 0.75) * 1.1 + 0.2
        hh = hh * bandmask[:, None]
        cur = h[:, m]
        knitv = rgb[:, m]
        h[:, m] = np.where(bandmask[:, None], 0.55 * hh + 0.35 * (cur - 0.35), cur)
        shade = (0.55 + 0.5 * np.clip(hh, 0, 1.2))[..., None]
        rgb[:, m] = np.where(bandmask[:, None, None], knitv * shade / 1.05, knitv)
    rgb *= (0.92 + 0.08 * rng.random((H, W)))[..., None]
    rgb = np.flipud(rgb); h = np.flipud(h)
    return rgba(rgb), normal_from_height(h, 3.0)

def back_textures(n=16):
    knit, _ = tiles()
    rng = np.random.default_rng(9)
    H = W = n * CELL
    rgb = np.zeros((H, W, 3), np.float32); h = np.zeros((H, W), np.float32)
    for i in range(n):
        for j in range(n):
            sl = (slice(i * CELL, (i + 1) * CELL), slice(j * CELL, (j + 1) * CELL))
            rgb[sl] = (0.55 + 0.45 * knit)[..., None] * RED * (0.93 + 0.12 * rng.random())
            h[sl] = 0.35 * knit
    rgb *= (0.92 + 0.08 * rng.random((H, W)))[..., None]
    return rgba(np.flipud(rgb)), normal_from_height(np.flipud(h), 3.0)

def rgba(rgb):
    o = np.ones(rgb.shape[:2] + (4,), np.float32); o[..., :3] = rgb; return o

def normal_from_height(h, k):
    gy, gx = np.gradient(h)                        # rows increase = +v (image is bottom-up)
    n = np.dstack([-gx * k, -gy * k, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return rgba(0.5 + 0.5 * n)

def knit_mat(name, col_img, nrm_img, rough=0.93):
    m = xk.image_mat(name, col_img, rough=rough)
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    h, w = nrm_img.shape[:2]
    img = bpy.data.images.new(name + "_nrm", w, h, alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(nrm_img, dtype=np.float32).ravel()); img.pack()
    img.colorspace_settings.name = 'Non-Color'
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
    nt.links.new(t.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Sheen Weight"].default_value = 0.0
    return m

# ---------------------------------------------------------------- mesh
def grid_mesh(name, P, UV, m=None, flip=False):
    nr, nc = P.shape[:2]
    idx = np.arange(nr * nc).reshape(nr, nc)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); d = idx[1:, :-1].ravel()
    f = np.stack([a, d, c, b], 1) if flip else np.stack([a, b, c, d], 1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(P.reshape(-1, 3).tolist(), [], f.tolist())
    uvl = me.uv_layers.new(name="UVMap")
    vi = np.zeros(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    uvl.data.foreach_set("uv", UV.reshape(-1, 2)[vi].ravel().astype(np.float32))
    me.update()
    o = xk.link(bpy.data.objects.new(name, me)); xk.shade_smooth(o)
    if m: xk.assign(o, m)
    return o

A = 0.225; PINCH = 0.075; HT = 0.085; HB = 0.068

def surf(U, V, side):
    x = A * U * (1 - PINCH * (1 - V ** 2))
    y = A * V * (1 - PINCH * (1 - U ** 2))
    f = np.clip(1 - U ** 2, 0, 1) ** 0.6 * np.clip(1 - V ** 2, 0, 1) ** 0.6
    if side > 0:
        # crown with a soft off-centre lump (feather insert), slight sag of the cover between cables
        z = HT * f * (1 + 0.04 * np.sin(U * 2.1 + 0.7) * np.cos(V * 1.7))
    else:
        z = -HB * np.clip(f * 1.35, 0, 1) ** 0.7     # flattened where it sits on the surface
    return np.stack([x, y, z + HB], -1)

def build():
    n = 110
    u = np.linspace(-1, 1, n)
    U, V = np.meshgrid(u, u)           # rows = V (knit rows run up the pillow), cols = U
    UV = np.stack([(U + 1) / 2, (V + 1) / 2], -1)
    fc, fn = front_textures()
    grid_mesh("Pillow_front", surf(U, V, 1), UV, knit_mat("Knit front", fc, fn))
    bc, bn = back_textures()
    grid_mesh("Pillow_back", surf(U, V, -1), UV * (NST / 16), knit_mat("Knit back", bc, bn), flip=True)
    # rolled mattress-stitch seam around the edge (thin knit roll covering the join)
    seam_m = xk.mat("Seam red", tuple(RED * 0.5), rough=1.0)
    t = np.linspace(0, 1, 13)
    pts = []
    for (u0, v0, du, dv) in ((-1, -1, 2, 0), (1, -1, 0, 2), (1, 1, -2, 0), (-1, 1, 0, -2)):
        for tt in t[:-1]:
            uu = u0 + du * tt; vv = v0 + dv * tt
            pts.append(tuple(surf(np.array(uu), np.array(vv), 1).tolist()))
    xk.tube("Seam", pts, 0.0035, seam_m, res=6, bevel_res=2, closed=True)
